import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Dashboard Markov-SVD & Makroekonomi",
    page_icon="📊",
    layout="wide",
)

# =========================================================
# FUNGSI HELPER & KOMPUTASI
# =========================================================
@st.cache_data
def load_table(uploaded_file, sheet_name=None):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file, sheet_name=sheet_name or 0)


def compute_markov_transitions(
    df: pd.DataFrame,
    col_id: str,
    col_time: str,
    col_state: str,
    states: list,
    filter_col: str = None,
    filter_vals: list = None,
):
    work = df.copy()
    if filter_col and filter_vals:
        work = work[work[filter_col].astype(str).isin([str(v) for v in filter_vals])]

    work = work[[col_id, col_time, col_state]].dropna().copy()
    work[col_state] = work[col_state].astype(str).str.strip()
    work = work[work[col_state].isin(states)]

    # Urutkan & buat pasangan t -> t+1
    work = work.sort_values([col_id, col_time])
    work["next_time"] = work.groupby(col_id)[col_time].shift(-1)
    work["next_state"] = work.groupby(col_id)[col_state].shift(-1)

    pairs = work.dropna(subset=["next_state"]).copy()
    pairs = pairs[pairs["next_time"] != pairs[col_time]]

    # Matriks jumlah total
    counts = (
        pd.crosstab(pairs[col_state], pairs["next_state"])
        .reindex(index=states, columns=states, fill_value=0)
    )
    # Matriks probabilitas baris
    row_sums = counts.sum(axis=1).replace(0, np.nan)
    probs = counts.div(row_sums, axis=0).fillna(0.0)

    # Matriks per periode waktu
    per_period = {}
    for t_val, grp in pairs.groupby(col_time):
        c_t = (
            pd.crosstab(grp[col_state], grp["next_state"])
            .reindex(index=states, columns=states, fill_value=0)
        )
        r_t = c_t.sum(axis=1).replace(0, np.nan)
        per_period[t_val] = {
            "counts": c_t,
            "probs": c_t.div(r_t, axis=0).fillna(0.0),
        }

    return pairs, counts, probs, per_period


def compute_svd_analysis(probs_per_period: dict, states: list, absorbing_state: str = None):
    periods = sorted(probs_per_period.keys())
    if len(periods) < 2:
        return None

    rows = []
    for p in periods:
        mat = probs_per_period[p]["probs"].to_numpy(dtype=float)
        rows.append(mat.flatten())

    X = np.vstack(rows)
    mean_vec = X.mean(axis=0)
    Xc = X - mean_vec

    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    total_var = (S ** 2).sum()
    explained_ratio = (S[0] ** 2 / total_var) if total_var > 0 else 0.0

    scores = U[:, 0] * S[0]
    loading = Vt[0]

    # Cek orientasi: positif = memburuk (meningkat ke arah state terakhir/default)
    if loading[-1] < 0:
        scores = -scores
        loading = -loading

    # Batas aman skor agar probabilitas rekonstruksi tetap di [0, 1]
    min_safe, max_safe = -np.inf, np.inf
    n_s = len(states)
    abs_idx = states.index(absorbing_state) if (absorbing_state in states) else None

    for idx in range(len(mean_vec)):
        r = idx // n_s
        if abs_idx is not None and r == abs_idx:
            continue
        m = mean_vec[idx]
        v = loading[idx]
        if abs(v) > 1e-12:
            b0 = (0.0 - m) / v
            b1 = (1.0 - m) / v
            low_b, high_b = min(b0, b1), max(b0, b1)
            min_safe = max(min_safe, low_b)
            max_safe = min(max_safe, high_b)

    return {
        "periods": periods,
        "mean_mat": mean_vec.reshape(n_s, n_s),
        "loading_mat": loading.reshape(n_s, n_s),
        "scores": pd.Series(scores, index=periods, name="skor_svd"),
        "explained_ratio": explained_ratio,
        "safe_bounds": (min_safe, max_safe),
        "singular_values": S,
    }


def reconstruct_matrix(svd_res: dict, score_val: float, states: list, absorbing_state: str = None):
    mat = svd_res["mean_mat"] + score_val * svd_res["loading_mat"]
    mat = np.clip(mat, 0.0, 1.0)
    # Normalisasi baris agar jumlah = 1
    for i in range(len(states)):
        if absorbing_state and states[i] == absorbing_state:
            row = np.zeros(len(states))
            row[i] = 1.0
            mat[i] = row
        else:
            s = mat[i].sum()
            if s > 0:
                mat[i] = mat[i] / s
    return pd.DataFrame(mat, index=states, columns=states)


def to_excel_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31])
    return buf.getvalue()


# =========================================================
# SIDEBAR: SEMUA INPUT DASHBOARD
# =========================================================
st.sidebar.header("1. Upload Data")
file_pinjaman = st.sidebar.file_uploader(
    "Data Pinjaman / Markov (.csv / .xlsx)", type=["csv", "xlsx"]
)
file_makro = st.sidebar.file_uploader(
    "Data Makroekonomi (.xlsx / .csv) — Opsional", type=["xlsx", "csv"]
)

st.sidebar.divider()
st.sidebar.header("2. Parameter Model & Skenario")
HORIZON = st.sidebar.number_input("HORIZON (bulan proyeksi)", min_value=1, max_value=60, value=6)
UJI = st.sidebar.number_input("UJI (jumlah periode uji)", min_value=1, max_value=24, value=3)
Z_VAL = st.sidebar.number_input("Z (faktor guncangan / deviasi)", min_value=-5.0, max_value=5.0, value=1.0, step=0.1)
ARAH = st.sidebar.selectbox("ARAH Skenario", ["memburuk", "membaik", "netral"])

st.title("📊 Dashboard Markov–SVD & Makroekonomi")
st.caption("Semua input file, pemetaan kolom, filter, dan parameter skenario dikendalikan langsung dari panel ini.")

if file_pinjaman is None:
    st.info("Silakan unggah **Data Pinjaman / Markov (CSV atau Excel)** di sidebar sebelah kiri untuk memulai analisis.")
    st.stop()

df_raw = load_table(file_pinjaman)
cols = list(df_raw.columns)

st.sidebar.divider()
st.sidebar.header("3. Pemetaan Kolom Markov")
col_id = st.sidebar.selectbox("Kolom ID Pinjaman", cols, index=0)
col_time = st.sidebar.selectbox("Kolom Waktu / Bulan ke-", cols, index=min(1, len(cols) - 1))
col_state = st.sidebar.selectbox("Kolom Bucket / State", cols, index=min(2, len(cols) - 1))

raw_states_default = ["1", "2", "3", "D"]
unique_states = sorted(df_raw[col_state].dropna().astype(str).str.strip().unique().tolist())
default_sel = [s for s in raw_states_default if s in unique_states] or unique_states[:4]

states_selected = st.sidebar.multiselect(
    "Urutan State / Bucket (dari lancar ke default)",
    options=unique_states,
    default=default_sel,
)
absorbing_opt = st.sidebar.selectbox(
    "Absorbing State (opsional)",
    options=["Tidak ada"] + states_selected,
    index=len(states_selected) if "D" in states_selected else 0,
)
absorbing_state = None if absorbing_opt == "Tidak ada" else absorbing_opt

filter_col_opt = st.sidebar.selectbox(
    "Filter Berdasarkan Kolom (opsional)", options=["Tidak ada"] + cols
)
filter_vals = None
filter_col = None
if filter_col_opt != "Tidak ada":
    filter_col = filter_col_opt
    opts_f = sorted(df_raw[filter_col].dropna().astype(str).unique().tolist())
    filter_vals = st.sidebar.multiselect(f"Pilih nilai {filter_col}", opts_f, default=opts_f)

if len(states_selected) < 2:
    st.warning("Pilih minimal 2 state/bucket di sidebar.")
    st.stop()

# =========================================================
# PROSES MARKOV & SVD
# =========================================================
pairs, counts_all, probs_all, per_period = compute_markov_transitions(
    df_raw, col_id, col_time, col_state, states_selected, filter_col, filter_vals
)
svd_res = compute_svd_analysis(per_period, states_selected, absorbing_state)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Markov Transisi",
    "2. SVD & Rekonstruksi",
    "3. Makro & Deskriptif",
    "4. Proyeksi & Unduh",
])

# ---------------------------------------------------------
# TAB 1: MARKOV TRANSISI
# ---------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Pasangan Transisi", f"{len(pairs):,}")
    c2.metric("Jumlah Periode (t)", len(per_period))
    c3.metric("Jumlah Bucket Aktif", len(states_selected))

    periode_opsi = ["Gabungan Semua Periode"] + [str(p) for p in sorted(per_period.keys())]
    pilih_periode = st.selectbox("Pilih tampilan matriks:", periode_opsi)

    if pilih_periode == "Gabungan Semua Periode":
        m_cnt, m_prb = counts_all, probs_all
    else:
        key_p = [k for k in per_period.keys() if str(k) == pilih_periode][0]
        m_cnt, m_prb = per_period[key_p]["counts"], per_period[key_p]["probs"]

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Matriks Probabilitas Baris")
        fig_p = px.imshow(
            m_prb,
            text_auto=".3f",
            aspect="auto",
            color_continuous_scale="Blues",
            labels=dict(x="State t+1", y="State t", color="Probabilitas"),
        )
        st.plotly_chart(fig_p, use_container_width=True)
    with col_right:
        st.subheader("Matriks Jumlah Perpindahan")
        fig_c = px.imshow(
            m_cnt,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Greens",
            labels=dict(x="State t+1", y="State t", color="Jumlah"),
        )
        st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: SVD & REKONSTRUKSI
# ---------------------------------------------------------
with tab2:
    if svd_res is None:
        st.warning("Minimal diperlukan 2 periode transisi berbeda untuk menjalankan SVD.")
    else:
        s_min, s_max = svd_res["safe_bounds"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Variansi Dijelaskan (PC1)", f"{svd_res['explained_ratio']*100:.1f}%")
        m2.metric("Batas Aman Minimum", f"{s_min:.3f}" if np.isfinite(s_min) else "-∞")
        m3.metric("Batas Aman Maksimum", f"{s_max:.3f}" if np.isfinite(s_max) else "+∞")

        # Plot skor SVD per periode
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=svd_res["scores"].index.astype(str),
                y=svd_res["scores"].values,
                mode="lines+markers",
                name="Skor SVD (positif = memburuk)",
            )
        )
        if np.isfinite(s_min) and np.isfinite(s_max):
            fig_s.add_hrect(
                y0=s_min, y1=s_max, fillcolor="lightgreen", opacity=0.2,
                line_width=0, annotation_text="Zona Aman"
            )
        fig_s.update_layout(
            xaxis_title="Periode (t)",
            yaxis_title="Skor SVD",
            height=380,
        )
        st.plotly_chart(fig_s, use_container_width=True)

        # Slider interaktif uji rekonstruksi skor
        default_skor = float(svd_res["scores"].iloc[-1])
        slider_min = float(min(s_min if np.isfinite(s_min) else -2.0, svd_res["scores"].min()) - 0.1)
        slider_max = float(max(s_max if np.isfinite(s_max) else 2.0, svd_res["scores"].max()) + 0.1)
        skor_uji = st.slider(
            "Uji Nilai Skor SVD untuk Rekonstruksi Matriks",
            min_value=round(slider_min, 3),
            max_value=round(slider_max, 3),
            value=round(default_skor, 3),
            step=0.01,
        )
        if (np.isfinite(s_min) and skor_uji < s_min) or (np.isfinite(s_max) and skor_uji > s_max):
            st.error("Peringatan: Skor yang dipilih berada di luar batas aman (probabilitas mentah bisa keluar dari [0, 1]).")

        mat_rek = reconstruct_matrix(svd_res, skor_uji, states_selected, absorbing_state)
        st.subheader("Matriks Rekonstruksi dari Skor Uji")
        st.dataframe(mat_rek.style.format("{:.4f}"), use_container_width=True)

# ---------------------------------------------------------
# TAB 3: MAKROEKONOMI & DESKRIPTIF
# ---------------------------------------------------------
with tab3:
    if file_makro is None:
        st.info("Unggah file **Data Makroekonomi** di sidebar jika ingin melihat tabel dan grafik makro.")
    else:
        df_makro = load_table(file_makro)
        st.subheader("Pratinjau Data Makroekonomi")
        st.dataframe(df_makro.head(20), use_container_width=True)

        num_cols = df_makro.select_dtypes(include=np.number).columns.tolist()
        if num_cols:
            pilih_ind = st.multiselect("Pilih indikator untuk divisualisasikan:", num_cols, default=num_cols[:2])
            if pilih_ind:
                fig_m = px.line(df_makro, y=pilih_ind, markers=True, title="Tren Indikator Makro")
                st.plotly_chart(fig_m, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: PROYEKSI & UNDUH EXCEL
# ---------------------------------------------------------
with tab4:
    st.subheader("Parameter Skenario Aktif")
    st.write(f"- **HORIZON:** `{HORIZON}` bulan | **UJI:** `{UJI}` | **Z:** `{Z_VAL}` | **ARAH:** `{ARAH}`")

    if svd_res is not None:
        arah_sign = 1.0 if ARAH == "memburuk" else (-1.0 if ARAH == "membaik" else 0.0)
        std_skor = float(svd_res["scores"].std()) if len(svd_res["scores"]) > 1 else 0.0
        skor_skenario = float(svd_res["scores"].iloc[-1]) + arah_sign * Z_VAL * std_skor
        mat_skenario = reconstruct_matrix(svd_res, skor_skenario, states_selected, absorbing_state)

        st.metric("Skor SVD Skenario", f"{skor_skenario:.4f}")
        st.dataframe(mat_skenario.style.format("{:.4f}"), use_container_width=True)

        excel_data = to_excel_bytes({
            "markov_jumlah": counts_all,
            "markov_prob": probs_all,
            "svd_skor": svd_res["scores"].to_frame(),
            "rekonstruksi_skenario": mat_skenario,
        })
        st.download_button(
            label="📥 Unduh Hasil ke Excel (.xlsx)",
            data=excel_data,
            file_name="hasil_markov_svd_dashboard.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
