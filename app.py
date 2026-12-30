import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Dashboard Markov-SVD & Makroekonomi (Bank Jatim)",
    page_icon="📊",
    layout="wide",
)


# =========================================================
# FUNGSI HELPER & KOMPUTASI
# =========================================================
@st.cache_data
def load_table(uploaded_file, sheet_name=None):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    xl = pd.ExcelFile(uploaded_file)
    target_sheet = sheet_name if sheet_name in xl.sheet_names else xl.sheet_names[0]
    return pd.read_excel(uploaded_file, sheet_name=target_sheet)


@st.cache_data
def get_excel_sheets(uploaded_file):
    if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        return pd.ExcelFile(uploaded_file).sheet_names
    return []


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

    # Coba konversi waktu ke numerik bila memungkinkan agar urutan bulan konsisten
    t_num = pd.to_numeric(work[col_time], errors="coerce")
    if t_num.notna().all():
        work["_time_key"] = t_num
    else:
        t_dt = pd.to_datetime(work[col_time], errors="coerce")
        if t_dt.notna().all():
            work["_time_key"] = t_dt
        else:
            work["_time_key"] = work[col_time].astype(str)

    work = work.sort_values([col_id, "_time_key"])
    work["next_time"] = work.groupby(col_id)["_time_key"].shift(-1)
    work["next_time_label"] = work.groupby(col_id)[col_time].shift(-1)
    work["next_state"] = work.groupby(col_id)[col_state].shift(-1)

    pairs = work.dropna(subset=["next_state"]).copy()
    pairs = pairs[pairs["next_time"] != pairs["_time_key"]]

    # Matriks jumlah & probabilitas gabungan
    counts_all = (
        pd.crosstab(pairs[col_state], pairs["next_state"])
        .reindex(index=states, columns=states, fill_value=0)
    )
    row_sums_all = counts_all.sum(axis=1).replace(0, np.nan)
    probs_all = counts_all.div(row_sums_all, axis=0).fillna(0.0)

    # Matriks per transisi (t -> t+1)
    per_transition = {}
    transition_order = []
    for (t_key, next_key), grp in pairs.groupby(["_time_key", "next_time"], sort=True):
        lbl_t = str(grp[col_time].iloc[0])
        lbl_next = str(grp["next_time_label"].iloc[0])
        key_str = f"{lbl_t} -> {lbl_next}"
        c_t = (
            pd.crosstab(grp[col_state], grp["next_state"])
            .reindex(index=states, columns=states, fill_value=0)
        )
        r_t = c_t.sum(axis=1).replace(0, np.nan)
        per_transition[key_str] = {
            "t_key": t_key,
            "next_key": next_key,
            "t_label": lbl_t,
            "next_label": lbl_next,
            "counts": c_t,
            "probs": c_t.div(r_t, axis=0).fillna(0.0),
            "n_pairs": len(grp),
        }
        transition_order.append((t_key, key_str))

    transition_order.sort(key=lambda x: x[0])
    ordered_keys = [k for _, k in transition_order]

    # Ringkasan per periode awal t untuk SVD
    per_period_for_svd = {}
    for k in ordered_keys:
        item = per_transition[k]
        per_period_for_svd[item["t_key"]] = {"probs": item["probs"]}

    return pairs, counts_all, probs_all, per_transition, ordered_keys, per_period_for_svd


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

    if loading[-1] < 0:
        scores = -scores
        loading = -loading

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
        "scores": pd.Series([str(p) for p in periods], index=periods).pipe(
            lambda s: pd.Series(scores, index=[str(p) for p in periods], name="skor_svd")
        ),
        "explained_ratio": explained_ratio,
        "safe_bounds": (min_safe, max_safe),
        "singular_values": S,
    }


def reconstruct_matrix(svd_res: dict, score_val: float, states: list, absorbing_state: str = None):
    mat = svd_res["mean_mat"] + score_val * svd_res["loading_mat"]
    mat = np.clip(mat, 0.0, 1.0)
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


def detect_frequency_and_chow_lin(
    df_makro: pd.DataFrame,
    date_col: str,
    selected_cols: list,
    rho: float = 0.7,
    method: str = "chow_lin_maxlog",
):
    work = df_makro.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt").drop_duplicates("_dt")
    work = work.set_index("_dt")

    # Grid bulanan penuh (akhir bulan / awal bulan sesuai rentang data)
    monthly_idx = pd.date_range(
        start=work.index.min().to_period("M").to_timestamp("M"),
        end=work.index.max().to_period("M").to_timestamp("M"),
        freq="ME",
    )

    freq_rows = []
    monthly_df = pd.DataFrame(index=monthly_idx)
    raw_aligned = pd.DataFrame(index=monthly_idx)

    for col in selected_cols:
        s = pd.to_numeric(work[col], errors="coerce").dropna()
        if len(s) < 2:
            freq_rows.append({
                "Variabel": col,
                "Observasi Valid": len(s),
                "Median Selisih Hari": np.nan,
                "Frekuensi Terdeteksi": "Tidak cukup data",
                "Perlu Chow-Lin": False,
                "Status": "Dilewati",
            })
            continue

        diffs = s.index.to_series().diff().dt.days.dropna()
        med_days = float(diffs.median()) if len(diffs) > 0 else np.nan

        if med_days <= 35:
            freq_lbl = "Bulanan"
            needs_cl = False
        elif med_days <= 105:
            freq_lbl = "Kuartalan"
            needs_cl = True
        elif med_days <= 200:
            freq_lbl = "Semesteran"
            needs_cl = True
        else:
            freq_lbl = "Tahunan / Lainnya"
            needs_cl = True

        # Petakan nilai asli ke akhir bulan terkait
        s_m = s.copy()
        s_m.index = s_m.index.to_period("M").to_timestamp("M")
        s_m = s_m.groupby(level=0).last().reindex(monthly_idx)
        raw_aligned[col] = s_m

        if not needs_cl:
            monthly_df[col] = s_m.interpolate(method="time", limit_direction="both")
            status_lbl = "Sudah Bulanan"
        else:
            # Chow-Lin temporal disaggregation (dengan fallback spline/PCHIP jika statsmodels tidak tersedia)
            cl_series = None
            status_lbl = "Chow-Lin"
            try:
                from statsmodels.tsa.statespace.tools import diff  # noqa: F401
                # Implementasi Chow-Lin GLS berbasis matriks kovarians AR(1)
                y_obs = s_m.dropna()
                n_m = len(monthly_idx)
                # Matriks kovarians AR(1) bulanan V (n_m x n_m)
                idx_arr = np.arange(n_m)
                V = (rho ** np.abs(idx_arr[:, None] - idx_arr[None, :])) / (1.0 - rho ** 2)

                # Indikator X (tren linear + musiman harmonik) untuk regresi GLS
                t_grid = np.linspace(0, 1, n_m)
                X_m = np.column_stack([
                    np.ones(n_m),
                    t_grid,
                    np.sin(2 * np.pi * idx_arr / 12.0),
                    np.cos(2 * np.pi * idx_arr / 12.0),
                ])

                # Matriks agregasi C (k x n_m) memetakan bulan ke periode observasi tersedia
                obs_positions = [monthly_idx.get_loc(dt) for dt in y_obs.index]
                k_obs = len(obs_positions)
                if k_obs >= 3:
                    C = np.zeros((k_obs, n_m))
                    for r_i, pos in enumerate(obs_positions):
                        C[r_i, pos] = 1.0

                    y_vec = y_obs.to_numpy(dtype=float)
                    X_c = C @ X_m
                    V_c = C @ V @ C.T + np.eye(k_obs) * 1e-8
                    V_c_inv = np.linalg.pinv(V_c)

                    XtVinv = X_c.T @ V_c_inv
                    beta = np.linalg.pinv(XtVinv @ X_c) @ (XtVinv @ y_vec)
                    u_c = y_vec - X_c @ beta

                    # Estimasi Chow-Lin: y_hat = X_m @ beta + V @ C.T @ V_c_inv @ u_c
                    y_hat = X_m @ beta + (V @ C.T) @ (V_c_inv @ u_c)
                    # Paksa nilai observasi asli tetap presisi bila diinginkan
                    for r_i, pos in enumerate(obs_positions):
                        y_hat[pos] = y_vec[r_i]
                    cl_series = pd.Series(y_hat, index=monthly_idx)
                    status_lbl = f"Chow-Lin AR(1) ρ={rho:.2f}"
            except Exception:
                cl_series = None

            if cl_series is None:
                # Fallback interpolasi PCHIP/linear bila observasi terlalu sedikit
                cl_series = s_m.interpolate(method="linear", limit_direction="both")
                status_lbl = "Interpolasi Fallback (data < 3 titik)"

            monthly_df[col] = cl_series

        freq_rows.append({
            "Variabel": col,
            "Observasi Valid": int(len(s)),
            "Median Selisih Hari": round(med_days, 1) if pd.notna(med_days) else None,
            "Frekuensi Terdeteksi": freq_lbl,
            "Perlu Chow-Lin": needs_cl,
            "Status": status_lbl,
        })

    monthly_df.index.name = "Periode_Bulanan"
    return pd.DataFrame(freq_rows), monthly_df, raw_aligned


def style_heatmap(fig, text_fmt=".3f", is_int=False):
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    fig.update_traces(
        texttemplate="%{z:d}" if is_int else f"%{{z:{text_fmt}}}",
        textfont_size=12,
    )
    fig.update_layout(height=420, margin=dict(l=40, r=20, t=40, b=40))
    return fig


def to_excel_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31])
    return buf.getvalue()


# =========================================================
# SIDEBAR: INPUT DATA, PARAMETER & PEMETAAN KOLOM
# =========================================================
st.sidebar.header("1. Upload Data")
file_pinjaman = st.sidebar.file_uploader(
    "Data Pinjaman / Markov (.csv / .xlsx)", type=["csv", "xlsx"]
)
sheet_pinjaman = None
if file_pinjaman is not None:
    sheets_p = get_excel_sheets(file_pinjaman)
    if sheets_p:
        sheet_pinjaman = st.sidebar.selectbox("Sheet Data Pinjaman", sheets_p, index=0)

file_makro = st.sidebar.file_uploader(
    "Data Makroekonomi (.xlsx / .csv) — Opsional", type=["xlsx", "csv"]
)
sheet_makro = None
if file_makro is not None:
    sheets_m = get_excel_sheets(file_makro)
    if sheets_m:
        sheet_makro = st.sidebar.selectbox("Sheet Data Makro", sheets_m, index=0)

st.sidebar.divider()
st.sidebar.header("2. Parameter Model & Skenario")
HORIZON = st.sidebar.number_input("HORIZON (bulan proyeksi)", min_value=1, max_value=60, value=6)
UJI = st.sidebar.number_input("UJI (jumlah periode uji)", min_value=1, max_value=24, value=3)
Z_VAL = st.sidebar.number_input("Z (faktor guncangan / deviasi)", min_value=-5.0, max_value=5.0, value=1.0, step=0.1)
ARAH = st.sidebar.selectbox("ARAH Skenario", ["memburuk", "membaik", "netral"])

st.sidebar.divider()
st.sidebar.header("3. Parameter Chow-Lin")
RHO_CL = st.sidebar.slider("Rho AR(1) Chow-Lin", min_value=0.05, max_value=0.95, value=0.70, step=0.05)

st.title("📊 Dashboard Markov–SVD & Makroekonomi")
st.caption("Dilengkapi deskriptif & grafik batang per bucket, pemilih transisi bulan ke-t ke t+1, serta deteksi frekuensi & disaggregasi Chow-Lin.")

if file_pinjaman is None:
    st.info("Silakan unggah **Data Pinjaman / Markov (CSV atau Excel)** di sidebar sebelah kiri untuk memulai.")
    st.stop()

df_raw = load_table(file_pinjaman, sheet_name=sheet_pinjaman)
cols = list(df_raw.columns)

st.sidebar.divider()
st.sidebar.header("4. Pemetaan Kolom Markov")
col_id = st.sidebar.selectbox("Kolom ID Pinjaman", cols, index=0)
col_time = st.sidebar.selectbox("Kolom Waktu / Bulan ke-", cols, index=min(1, len(cols) - 1))
col_state = st.sidebar.selectbox("Kolom Bucket / State", cols, index=min(2, len(cols) - 1))

raw_states_default = ["1", "2", "3", "D"]
unique_states = sorted(df_raw[col_state].dropna().astype(str).str.strip().unique().tolist())
default_sel = [s for s in raw_states_default if s in unique_states] or unique_states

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

# Terapkan filter awal untuk deskriptif
df_filtered = df_raw.copy()
if filter_col and filter_vals:
    df_filtered = df_filtered[df_filtered[filter_col].astype(str).isin([str(v) for v in filter_vals])]
df_filtered["_bucket_clean"] = df_filtered[col_state].astype(str).str.strip()

# Proses Markov & SVD
pairs, counts_all, probs_all, per_transition, ordered_keys, per_period_svd = compute_markov_transitions(
    df_raw, col_id, col_time, col_state, states_selected, filter_col, filter_vals
)
svd_res = compute_svd_analysis(per_period_svd, states_selected, absorbing_state)

tab0, tab1, tab2, tab3, tab4 = st.tabs([
    "0. Deskriptif & Bucket",
    "1. Matriks Markov & Transisi",
    "2. SVD & Rekonstruksi",
    "3. Makro & Chow-Lin",
    "4. Proyeksi & Unduh",
])

# ---------------------------------------------------------
# TAB 0: DESKRIPTIF & GRAFIK BATANG PER BUCKET
# ---------------------------------------------------------
with tab0:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Baris Data", f"{len(df_filtered):,}")
    k2.metric("Jumlah ID Unik", f"{df_filtered[col_id].nunique():,}")
    k3.metric("Jumlah Periode Waktu", f"{df_filtered[col_time].nunique():,}")
    k4.metric("Total Pasangan Transisi", f"{len(pairs):,}")

    st.subheader("Statistik Deskriptif per Bucket")
    bucket_counts = (
        df_filtered[df_filtered["_bucket_clean"].isin(states_selected)]
        .groupby("_bucket_clean", observed=False)
        .agg(
            jumlah_observasi=(col_id, "count"),
            jumlah_id_unik=(col_id, "nunique"),
        )
        .reindex(states_selected, fill_value=0)
    )
    total_obs = bucket_counts["jumlah_observasi"].sum()
    bucket_counts["persentase_observasi"] = (
        (bucket_counts["jumlah_observasi"] / total_obs * 100.0) if total_obs > 0 else 0.0
    )
    bucket_counts.index.name = "Bucket"

    col_tbl, col_bar = st.columns([1, 1.3])
    with col_tbl:
        st.dataframe(
            bucket_counts.style.format({
                "jumlah_observasi": "{:,.0f}",
                "jumlah_id_unik": "{:,.0f}",
                "persentase_observasi": "{:.2f}%",
            }),
            use_container_width=True,
        )
    with col_bar:
        fig_b = px.bar(
            bucket_counts.reset_index(),
            x="Bucket",
            y="jumlah_observasi",
            text="jumlah_observasi",
            color="Bucket",
            title="Grafik Batang Jumlah Observasi per Bucket",
        )
        fig_b.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_b.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_b, use_container_width=True)

    st.subheader("Komposisi Bucket per Periode Waktu")
    comp_df = (
        df_filtered[df_filtered["_bucket_clean"].isin(states_selected)]
        .groupby([col_time, "_bucket_clean"])
        .size()
        .reset_index(name="jumlah")
    )
    if not comp_df.empty:
        fig_comp = px.bar(
            comp_df,
            x=col_time,
            y="jumlah",
            color="_bucket_clean",
            category_orders={"_bucket_clean": states_selected},
            barmode="stack",
            title="Distribusi Bucket Lintas Periode",
        )
        fig_comp.update_xaxes(type="category")
        fig_comp.update_layout(height=380)
        st.plotly_chart(fig_comp, use_container_width=True)

# ---------------------------------------------------------
# TAB 1: MATRIKS MARKOV & TRANSISI BULAN KE-t -> t+1
# ---------------------------------------------------------
with tab1:
    st.subheader("Pemilih Periode Transisi (Bulan ke-t → Bulan Berikutnya)")
    opsi_transisi = ["Gabungan Semua Periode"] + ordered_keys
    pilih_transisi = st.selectbox(
        "Pilih pasangan transisi yang ingin ditampilkan:",
        options=opsi_transisi,
        index=0,
    )

    if pilih_transisi == "Gabungan Semua Periode":
        m_cnt, m_prb = counts_all, probs_all
        n_pairs_lbl = len(pairs)
    else:
        item = per_transition[pilih_transisi]
        m_cnt, m_prb = item["counts"], item["probs"]
        n_pairs_lbl = item["n_pairs"]

    st.caption(f"Menampilkan: **{pilih_transisi}** | Jumlah pasangan transisi: **{n_pairs_lbl:,}**")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Matriks Transisi (Probabilitas Baris)**")
        fig_p = px.imshow(
            m_prb.astype(float),
            x=[str(c) for c in m_prb.columns],
            y=[str(i) for i in m_prb.index],
            text_auto=".3f",
            aspect="auto",
            color_continuous_scale="Blues",
            labels=dict(x="Bucket t+1", y="Bucket t", color="Probabilitas"),
        )
        st.plotly_chart(style_heatmap(fig_p, text_fmt=".3f", is_int=False), use_container_width=True)
        st.dataframe(m_prb.style.format("{:.4f}"), use_container_width=True)

    with col_right:
        st.markdown("**Matriks Markov (Jumlah Perpindahan)**")
        fig_c = px.imshow(
            m_cnt.astype(int),
            x=[str(c) for c in m_cnt.columns],
            y=[str(i) for i in m_cnt.index],
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Greens",
            labels=dict(x="Bucket t+1", y="Bucket t", color="Jumlah"),
        )
        st.plotly_chart(style_heatmap(fig_c, is_int=True), use_container_width=True)
        st.dataframe(m_cnt, use_container_width=True)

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
        fig_s.update_layout(xaxis_title="Periode (t)", yaxis_title="Skor SVD", height=380)
        st.plotly_chart(fig_s, use_container_width=True)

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
            st.error("Peringatan: Skor yang dipilih berada di luar batas aman.")

        mat_rek = reconstruct_matrix(svd_res, skor_uji, states_selected, absorbing_state)
        st.subheader("Matriks Rekonstruksi dari Skor Uji")
        st.dataframe(mat_rek.style.format("{:.4f}"), use_container_width=True)

# ---------------------------------------------------------
# TAB 3: MAKROEKONOMI, FREKUENSI & CHOW-LIN
# ---------------------------------------------------------
with tab3:
    if file_makro is None:
        st.info("Unggah file **Data Makroekonomi** di sidebar untuk mendeteksi frekuensi update dan menjalankan Chow-Lin.")
    else:
        df_makro = load_table(file_makro, sheet_name=sheet_makro)
        m_cols = list(df_makro.columns)

        date_col = st.selectbox("Pilih Kolom Tanggal / Periode Makro", m_cols, index=0)
        num_cols = [c for c in m_cols if c != date_col and pd.to_numeric(df_makro[c], errors="coerce").notna().sum() > 0]
        selected_makro = st.multiselect("Pilih Variabel Makroekonomi", options=num_cols, default=num_cols)

        if selected_makro:
            freq_df, monthly_df, raw_aligned = detect_frequency_and_chow_lin(
                df_makro, date_col, selected_makro, rho=RHO_CL
            )

            st.subheader("Deteksi Frekuensi Update per Variabel")
            st.dataframe(freq_df, use_container_width=True)

            non_monthly = freq_df[freq_df["Perlu Chow-Lin"] == True]["Variabel"].tolist()
            if non_monthly:
                st.success(f"Variabel non-bulanan yang didisagregasi dengan Chow-Lin: **{', '.join(non_monthly)}**")
            else:
                st.info("Semua variabel terpilih sudah berfrekuensi bulanan.")

            pilih_var_cl = st.selectbox("Pilih variabel untuk dibandingkan (Data Asli vs Hasil Chow-Lin Bulanan):", selected_makro)
            fig_cl = go.Figure()
            fig_cl.add_trace(
                go.Scatter(
                    x=monthly_df.index,
                    y=monthly_df[pilih_var_cl],
                    mode="lines",
                    name=f"{pilih_var_cl} (Bulanan / Chow-Lin)",
                )
            )
            obs_pts = raw_aligned[pilih_var_cl].dropna()
            fig_cl.add_trace(
                go.Scatter(
                    x=obs_pts.index,
                    y=obs_pts.values,
                    mode="markers",
                    name=f"{pilih_var_cl} (Observasi Asli)",
                    marker=dict(size=8, symbol="circle-open", line=dict(width=2)),
                )
            )
            fig_cl.update_layout(
                title=f"Disaggregasi Chow-Lin: {pilih_var_cl}",
                xaxis_title="Periode Bulanan",
                yaxis_title="Nilai",
                height=400,
            )
            st.plotly_chart(fig_cl, use_container_width=True)

            st.subheader("Tabel Makroekonomi Bulanan (Hasil Chow-Lin)")
            st.dataframe(monthly_df.tail(24), use_container_width=True)

            st.session_state["monthly_makro_df"] = monthly_df

# ---------------------------------------------------------
# TAB 4: PROYEKSI & UNDUH EXCEL
# ---------------------------------------------------------
with tab4:
    st.subheader("Parameter Skenario Aktif")
    st.write(f"- **HORIZON:** `{HORIZON}` bulan | **UJI:** `{UJI}` | **Z:** `{Z_VAL}` | **ARAH:** `{ARAH}` | **Rho Chow-Lin:** `{RHO_CL}`")

    sheets_export = {
        "deskriptif_bucket": bucket_counts,
        "markov_jumlah_all": counts_all,
        "markov_prob_all": probs_all,
    }

    if svd_res is not None:
        arah_sign = 1.0 if ARAH == "memburuk" else (-1.0 if ARAH == "membaik" else 0.0)
        std_skor = float(svd_res["scores"].std()) if len(svd_res["scores"]) > 1 else 0.0
        skor_skenario = float(svd_res["scores"].iloc[-1]) + arah_sign * Z_VAL * std_skor
        mat_skenario = reconstruct_matrix(svd_res, skor_skenario, states_selected, absorbing_state)

        st.metric("Skor SVD Skenario", f"{skor_skenario:.4f}")
        st.dataframe(mat_skenario.style.format("{:.4f}"), use_container_width=True)

        sheets_export["svd_skor"] = svd_res["scores"].to_frame()
        sheets_export["rekonstruksi_skenario"] = mat_skenario

    if "monthly_makro_df" in st.session_state:
        sheets_export["makro_bulanan_chowlin"] = st.session_state["monthly_makro_df"]

    excel_data = to_excel_bytes(sheets_export)
    st.download_button(
        label="📥 Unduh Semua Hasil ke Excel (.xlsx)",
        data=excel_data,
        file_name="hasil_markov_svd_chowlin.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
