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

    counts_all = (
        pd.crosstab(pairs[col_state], pairs["next_state"])
        .reindex(index=states, columns=states, fill_value=0)
    )
    row_sums_all = counts_all.sum(axis=1).replace(0, np.nan)
    probs_all = counts_all.div(row_sums_all, axis=0).fillna(0.0)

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
    mats = []
    for p in periods:
        mat = probs_per_period[p]["probs"].to_numpy(dtype=float)
        mats.append(mat)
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

    period_labels = [str(p) for p in periods]
    return {
        "periods": periods,
        "period_labels": period_labels,
        "mats": mats,
        "mean_mat": mean_vec.reshape(n_s, n_s),
        "loading_mat": loading.reshape(n_s, n_s),
        "scores": pd.Series(scores, index=period_labels, name="skor_svd"),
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


def matrix_metrics(actual: np.ndarray, pred: np.ndarray):
    diff = actual - pred
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    mask = actual > 1e-9
    mape = float(np.mean(np.abs(diff[mask] / actual[mask])) * 100.0) if np.any(mask) else np.nan
    return rmse, mae, mape


def chow_lin_ar1_estimate(y_vec, X_m, C, rho):
    n_m = X_m.shape[0]
    k_obs = len(y_vec)
    idx_arr = np.arange(n_m)
    V = (rho ** np.abs(idx_arr[:, None] - idx_arr[None, :])) / (1.0 - rho ** 2)

    X_c = C @ X_m
    V_c = C @ V @ C.T + np.eye(k_obs) * 1e-8
    sign, logdet = np.linalg.slogdet(V_c)
    if sign <= 0:
        return None, -np.inf

    V_c_inv = np.linalg.pinv(V_c)
    XtVinv = X_c.T @ V_c_inv
    beta = np.linalg.pinv(XtVinv @ X_c) @ (XtVinv @ y_vec)
    u_c = y_vec - X_c @ beta

    quad = float(u_c.T @ V_c_inv @ u_c)
    if quad <= 0:
        return None, -np.inf

    loglik = -0.5 * (k_obs * np.log(quad / k_obs) + logdet)
    y_hat = X_m @ beta + (V @ C.T) @ (V_c_inv @ u_c)
    return y_hat, loglik


def apply_user_frequency_chow_lin(
    df_makro: pd.DataFrame,
    date_col: str,
    freq_map: dict,
):
    work = df_makro.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt").drop_duplicates("_dt")
    work = work.set_index("_dt")

    monthly_idx = pd.date_range(
        start=work.index.min().to_period("M").to_timestamp("M"),
        end=work.index.max().to_period("M").to_timestamp("M"),
        freq="ME",
    )

    summary_rows = []
    monthly_df = pd.DataFrame(index=monthly_idx)
    raw_aligned = pd.DataFrame(index=monthly_idx)

    for col, freq_choice in freq_map.items():
        s = pd.to_numeric(work[col], errors="coerce").dropna()
        s_m = s.copy()
        s_m.index = s_m.index.to_period("M").to_timestamp("M")
        s_m = s_m.groupby(level=0).last().reindex(monthly_idx)
        raw_aligned[col] = s_m

        best_rho = None
        if freq_choice == "Bulanan":
            monthly_df[col] = s_m.interpolate(method="time", limit_direction="both")
            status_lbl = "Sudah Bulanan (tanpa Chow-Lin)"
        else:
            y_obs = s_m.dropna()
            n_m = len(monthly_idx)
            obs_positions = [monthly_idx.get_loc(dt) for dt in y_obs.index]
            k_obs = len(obs_positions)
            best_y_hat = None
            best_ll = -np.inf

            if k_obs >= 4:
                idx_arr = np.arange(n_m)
                t_grid = np.linspace(0, 1, n_m)
                X_m = np.column_stack([
                    np.ones(n_m),
                    t_grid,
                    np.sin(2 * np.pi * idx_arr / 12.0),
                    np.cos(2 * np.pi * idx_arr / 12.0),
                ])
                C = np.zeros((k_obs, n_m))
                for r_i, pos in enumerate(obs_positions):
                    C[r_i, pos] = 1.0
                y_vec = y_obs.to_numpy(dtype=float)

                for rho_cand in np.arange(0.05, 0.96, 0.05):
                    y_hat, ll = chow_lin_ar1_estimate(y_vec, X_m, C, float(rho_cand))
                    if y_hat is not None and ll > best_ll:
                        best_ll = ll
                        best_rho = round(float(rho_cand), 2)
                        best_y_hat = y_hat.copy()

                if best_y_hat is not None:
                    for r_i, pos in enumerate(obs_positions):
                        best_y_hat[pos] = y_vec[r_i]
                    monthly_df[col] = pd.Series(best_y_hat, index=monthly_idx)
                    status_lbl = f"Chow-Lin Auto (ρ={best_rho:.2f})"

            if best_y_hat is None:
                monthly_df[col] = s_m.interpolate(method="linear", limit_direction="both")
                status_lbl = "Interpolasi Fallback (observasi < 4)"

        summary_rows.append({
            "Variabel": col,
            "Frekuensi (Pilihan User)": freq_choice,
            "Observasi Valid": int(len(s)),
            "Rho Optimal": best_rho,
            "Status": status_lbl,
        })

    monthly_df.index.name = "Periode_Bulanan"
    return pd.DataFrame(summary_rows), monthly_df, raw_aligned


def forecast_series_model(series: pd.Series, model_name: str, horizon: int, test_len: int):
    y = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    n = len(y)
    test_len = min(max(1, int(test_len)), max(1, n // 3))
    train = y.iloc[:-test_len]
    test = y.iloc[-test_len:]

    if model_name == "Holt-Winters":
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            fit = ExponentialSmoothing(train, trend="add", seasonal=None, initialization_method="estimated").fit()
            test_pred = fit.forecast(len(test))
            full_fit = ExponentialSmoothing(y, trend="add", seasonal=None, initialization_method="estimated").fit()
            fc = full_fit.forecast(horizon)
        except Exception:
            test_pred = pd.Series(np.repeat(train.iloc[-1], len(test)), index=test.index)
            fc = pd.Series(np.repeat(y.iloc[-1], horizon))
    elif model_name == "ARIMA":
        try:
            from statsmodels.tsa.arima.model import ARIMA
            fit = ARIMA(train, order=(1, 1, 1)).fit()
            test_pred = fit.forecast(len(test))
            full_fit = ARIMA(y, order=(1, 1, 1)).fit()
            fc = full_fit.forecast(horizon)
        except Exception:
            test_pred = pd.Series(np.repeat(train.iloc[-1], len(test)), index=test.index)
            fc = pd.Series(np.repeat(y.iloc[-1], horizon))
    elif model_name == "ETS":
        try:
            from statsmodels.tsa.exponential_smoothing.ets import ETSModel
            fit = ETSModel(train, error="add", trend="add", damped_trend=True).fit(disp=False)
            test_pred = fit.forecast(len(test))
            full_fit = ETSModel(y, error="add", trend="add", damped_trend=True).fit(disp=False)
            fc = full_fit.forecast(horizon)
        except Exception:
            test_pred = pd.Series(np.repeat(train.iloc[-1], len(test)), index=test.index)
            fc = pd.Series(np.repeat(y.iloc[-1], horizon))
    else:
        test_pred = pd.Series(np.repeat(train.iloc[-1], len(test)), index=test.index)
        fc = pd.Series(np.repeat(y.iloc[-1], horizon))

    err = test.to_numpy() - np.asarray(test_pred)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mask = np.abs(test.to_numpy()) > 1e-9
    mape = float(np.mean(np.abs(err[mask] / test.to_numpy()[mask])) * 100.0) if np.any(mask) else np.nan

    if isinstance(y.index, pd.DatetimeIndex):
        fc_idx = pd.date_range(
            start=y.index[-1] + pd.offsets.MonthEnd(1),
            periods=horizon,
            freq="ME",
        )
    else:
        fc_idx = [f"t+{i}" for i in range(1, horizon + 1)]

    fc_series = pd.Series(np.asarray(fc), index=fc_idx, name="forecast")
    return y, test, pd.Series(np.asarray(test_pred), index=test.index), fc_series, (rmse, mae, mape)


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
# SIDEBAR: INPUT DATA & PARAMETER (TANPA ARAH)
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

st.title("📊 Dashboard Markov–SVD & Makroekonomi")
st.caption("Statistik deskriptif lengkap per bucket, pemilih transisi t -> t+1, SVD dengan skor & matriks awal, frekuensi makro pilihan user + Chow-Lin otomatis, serta forecasting & evaluasi RMS/MAE/MAPE.")

if file_pinjaman is None:
    st.info("Silakan unggah **Data Pinjaman / Markov (CSV atau Excel)** di sidebar sebelah kiri untuk memulai.")
    st.stop()

df_raw = load_table(file_pinjaman, sheet_name=sheet_pinjaman)
cols = list(df_raw.columns)

st.sidebar.divider()
st.sidebar.header("3. Pemetaan Kolom Markov")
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

df_filtered = df_raw.copy()
if filter_col and filter_vals:
    df_filtered = df_filtered[df_filtered[filter_col].astype(str).isin([str(v) for v in filter_vals])]
df_filtered["_bucket_clean"] = df_filtered[col_state].astype(str).str.strip()

pairs, counts_all, probs_all, per_transition, ordered_keys, per_period_svd = compute_markov_transitions(
    df_raw, col_id, col_time, col_state, states_selected, filter_col, filter_vals
)
svd_res = compute_svd_analysis(per_period_svd, states_selected, absorbing_state)

tab0, tab1, tab2, tab3, tab4 = st.tabs([
    "0. Deskriptif & Bucket",
    "1. Matriks Markov & Transisi",
    "2. SVD & Rekonstruksi",
    "3. Makro & Chow-Lin",
    "4. Proyeksi & Evaluasi",
])

with tab0:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Baris Data", f"{len(df_filtered):,}")
    k2.metric("Jumlah ID Unik", f"{df_filtered[col_id].nunique():,}")
    k3.metric("Jumlah Periode Waktu", f"{df_filtered[col_time].nunique():,}")
    k4.metric("Total Pasangan Transisi", f"{len(pairs):,}")

    st.subheader("Statistik Deskriptif per Bucket (per Periode)")
    df_sub = df_filtered[df_filtered["_bucket_clean"].isin(states_selected)].copy()
    per_period_bucket = (
        df_sub.groupby([col_time, "_bucket_clean"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=states_selected, fill_value=0)
    )
    total_obs_all = int(per_period_bucket.to_numpy().sum())

    desc_rows = []
    for b in states_selected:
        s_b = per_period_bucket[b].astype(float)
        id_unik_b = int(df_sub[df_sub["_bucket_clean"] == b][col_id].nunique())
        total_b = int(s_b.sum())
        pct_b = (total_b / total_obs_all * 100.0) if total_obs_all > 0 else 0.0
        desc_rows.append({
            "Bucket": b,
            "Total Observasi": total_b,
            "Persentase (%)": round(pct_b, 2),
            "ID Unik": id_unik_b,
            "Min / Periode": int(s_b.min()) if len(s_b) else 0,
            "Avg / Periode": round(float(s_b.mean()), 2) if len(s_b) else 0.0,
            "Median / Periode": round(float(s_b.median()), 2) if len(s_b) else 0.0,
            "Max / Periode": int(s_b.max()) if len(s_b) else 0,
            "Std / Periode": round(float(s_b.std()), 2) if len(s_b) > 1 else 0.0,
        })
    bucket_desc_df = pd.DataFrame(desc_rows).set_index("Bucket")
    st.dataframe(bucket_desc_df, use_container_width=True)

    st.subheader("Grafik Batang Jumlah Observasi per Bucket")
    fig_b = px.bar(
        bucket_desc_df.reset_index(),
        x="Bucket",
        y="Total Observasi",
        text="Total Observasi",
        color="Bucket",
        category_orders={"Bucket": states_selected},
    )
    fig_b.update_xaxes(type="category")
    fig_b.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_b.update_layout(showlegend=False, height=390)
    st.plotly_chart(fig_b, use_container_width=True)

    st.subheader("Komposisi Bucket per Periode Waktu")
    comp_df = (
        per_period_bucket.reset_index()
        .melt(id_vars=col_time, var_name="Bucket", value_name="jumlah")
    )
    if not comp_df.empty:
        fig_comp = px.bar(
            comp_df,
            x=col_time,
            y="jumlah",
            color="Bucket",
            category_orders={"Bucket": states_selected},
            barmode="stack",
        )
        fig_comp.update_xaxes(type="category")
        fig_comp.update_layout(height=390)
        st.plotly_chart(fig_comp, use_container_width=True)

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

with tab2:
    if svd_res is None:
        st.warning("Minimal diperlukan 2 periode transisi berbeda untuk menjalankan SVD.")
    else:
        s_min, s_max = svd_res["safe_bounds"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Variansi Dijelaskan (PC1)", f"{svd_res['explained_ratio']*100:.1f}%")
        m2.metric("Batas Aman Minimum", f"{s_min:.3f}" if np.isfinite(s_min) else "-∞")
        m3.metric("Batas Aman Maksimum", f"{s_max:.3f}" if np.isfinite(s_max) else "+∞")

        st.subheader("Skor Hasil SVD per Periode")
        scores_df = svd_res["scores"].to_frame(name="Skor_SVD")
        st.dataframe(scores_df.style.format("{:.4f}"), use_container_width=True)

        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=svd_res["scores"].index.astype(str),
                y=svd_res["scores"].values,
                mode="lines+markers",
                name="Skor SVD",
            )
        )
        if np.isfinite(s_min) and np.isfinite(s_max):
            fig_s.add_hrect(
                y0=s_min, y1=s_max, fillcolor="lightgreen", opacity=0.2,
                line_width=0, annotation_text="Zona Aman"
            )
        fig_s.update_layout(xaxis_title="Periode (t)", yaxis_title="Skor SVD", height=360)
        st.plotly_chart(fig_s, use_container_width=True)

        st.subheader("Pilih / Isi Skor SVD untuk Rekonstruksi")
        mode_skor = st.radio(
            "Metode penentuan skor SVD:",
            ["Pilih dari skor SVD hasil periode", "Isi manual nilai skor SVD"],
            horizontal=True,
        )

        period_labels = svd_res["period_labels"]
        if mode_skor == "Pilih dari skor SVD hasil periode":
            idx_pilih = st.selectbox(
                "Pilih periode skor SVD:",
                options=list(range(len(period_labels))),
                index=len(period_labels) - 1,
                format_func=lambda i: f"{period_labels[i]} (Skor = {svd_res['scores'].iloc[i]:.4f})",
            )
            skor_terpilih = float(svd_res["scores"].iloc[idx_pilih])
            mat_awal_df = pd.DataFrame(svd_res["mats"][idx_pilih], index=states_selected, columns=states_selected)
        else:
            skor_terpilih = float(
                st.number_input(
                    "Masukkan nilai skor SVD:",
                    value=float(svd_res["scores"].iloc[-1]),
                    step=0.01,
                    format="%.4f",
                )
            )
            nearest_idx = int(np.argmin(np.abs(svd_res["scores"].to_numpy() - skor_terpilih)))
            mat_awal_df = pd.DataFrame(svd_res["mats"][nearest_idx], index=states_selected, columns=states_selected)

        if (np.isfinite(s_min) and skor_terpilih < s_min) or (np.isfinite(s_max) and skor_terpilih > s_max):
            st.error("Peringatan: Skor yang dipilih berada di luar batas aman.")

        mat_rek_df = reconstruct_matrix(svd_res, skor_terpilih, states_selected, absorbing_state)

        c_awal, c_rek = st.columns(2)
        with c_awal:
            st.markdown("**Matriks Awal (Observasi Terkait Skor Terpilih)**")
            st.dataframe(mat_awal_df.style.format("{:.4f}"), use_container_width=True)
        with c_rek:
            st.markdown("**Matriks Rekonstruksi SVD**")
            st.dataframe(mat_rek_df.style.format("{:.4f}"), use_container_width=True)

        rmse_m, mae_m, mape_m = matrix_metrics(mat_awal_df.to_numpy(), mat_rek_df.to_numpy())
        st.markdown("**Evaluasi Rekonstruksi (Matriks Awal vs Rekonstruksi SVD)**")
        e1, e2, e3 = st.columns(3)
        e1.metric("RMSE", f"{rmse_m:.5f}")
        e2.metric("MAE", f"{mae_m:.5f}")
        e3.metric("MAPE", f"{mape_m:.2f}%" if np.isfinite(mape_m) else "N/A")

with tab3:
    if file_makro is None:
        st.info("Unggah file **Data Makroekonomi** di sidebar untuk mengatur frekuensi variabel dan menjalankan Chow-Lin.")
    else:
        df_makro = load_table(file_makro, sheet_name=sheet_makro)
        m_cols = list(df_makro.columns)

        date_col = st.selectbox("Pilih Kolom Tanggal / Periode Makro", m_cols, index=0)
        num_cols = [c for c in m_cols if c != date_col and pd.to_numeric(df_makro[c], errors="coerce").notna().sum() > 0]
        selected_makro = st.multiselect("Pilih Variabel Makroekonomi", options=num_cols, default=num_cols)

        if selected_makro:
            st.subheader("Tentukan Frekuensi Update per Variabel")
            freq_map = {}
            cols_grid = st.columns(min(3, len(selected_makro)))
            for i, col in enumerate(selected_makro):
                with cols_grid[i % len(cols_grid)]:
                    freq_map[col] = st.selectbox(
                        f"Frekuensi: {col}",
                        options=["Bulanan", "Kuartalan", "Semesteran", "Tahunan"],
                        index=1 if i == 0 else 0,
                        key=f"freq_{col}",
                    )

            summary_df, monthly_df, raw_aligned = apply_user_frequency_chow_lin(
                df_makro, date_col, freq_map
            )
            st.dataframe(summary_df, use_container_width=True)

            pilih_var_cl = st.selectbox(
                "Pilih variabel untuk dibandingkan (Observasi Asli vs Hasil Chow-Lin Bulanan):",
                selected_makro,
            )
            fig_cl = go.Figure()
            fig_cl.add_trace(
                go.Scatter(
                    x=monthly_df.index,
                    y=monthly_df[pilih_var_cl],
                    mode="lines",
                    name=f"{pilih_var_cl} (Bulanan / Chow-Lin Auto)",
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

            st.subheader("Tabel Makroekonomi Bulanan")
            st.dataframe(monthly_df.tail(24), use_container_width=True)

            st.session_state["monthly_makro_df"] = monthly_df

with tab4:
    st.subheader("Forecasting & Evaluasi Model")
    model_choice = st.selectbox(
        "Pilih Model Forecasting (sesuai notebook awal):",
        options=["Holt-Winters", "ARIMA", "ETS", "Naive"],
        index=0,
    )

    series_options = {}
    if svd_res is not None:
        series_options["Skor SVD (per periode)"] = svd_res["scores"]
    if "monthly_makro_df" in st.session_state:
        m_df = st.session_state["monthly_makro_df"]
        for c in m_df.columns:
            series_options[f"Makro Bulanan: {c}"] = m_df[c]

    if not series_options:
        st.info("Belum ada seri yang tersedia untuk forecasting.")
    else:
        target_lbl = st.selectbox("Pilih seri target:", list(series_options.keys()))
        y_hist, y_test, y_test_pred, y_fc, (rmse_f, mae_f, mape_f) = forecast_series_model(
            series_options[target_lbl], model_choice, int(HORIZON), int(UJI)
        )

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("RMSE (RMS)", f"{rmse_f:.4f}")
        m_col2.metric("MAE", f"{mae_f:.4f}")
        m_col3.metric("MAPE", f"{mape_f:.2f}%" if np.isfinite(mape_f) else "N/A")

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=y_hist.index.astype(str),
                y=y_hist.values,
                mode="lines+markers",
                name="Historis",
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=y_test.index.astype(str),
                y=y_test_pred.values,
                mode="lines+markers",
                name=f"Backtest ({model_choice})",
                line=dict(dash="dash"),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=y_fc.index.astype(str),
                y=y_fc.values,
                mode="lines+markers",
                name=f"Forecast {HORIZON} Periode ({model_choice})",
            )
        )
        fig_fc.update_layout(
            title=f"Forecasting {target_lbl} — {model_choice}",
            xaxis_title="Periode",
            yaxis_title="Nilai",
            height=420,
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        st.dataframe(y_fc.to_frame(name="Forecast"), use_container_width=True)

    sheets_export = {
        "deskriptif_bucket": bucket_desc_df,
        "markov_jumlah_all": counts_all,
        "markov_prob_all": probs_all,
    }
    if svd_res is not None:
        sheets_export["svd_skor"] = svd_res["scores"].to_frame()
    if "monthly_makro_df" in st.session_state:
        sheets_export["makro_bulanan_chowlin"] = st.session_state["monthly_makro_df"]

    excel_data = to_excel_bytes(sheets_export)
    st.download_button(
        label="📥 Unduh Semua Hasil ke Excel (.xlsx)",
        data=excel_data,
        file_name="hasil_markov_svd_chowlin.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
