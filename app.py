import io
import itertools
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import statsmodels.api as sm
import streamlit as st
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

BUCKET = ["1", "2", "3", "D"]
ASAL = ["1", "2", "3"]
LABEL = [f"{a}->{b}" for a in ASAL for b in BUCKET]

ARAH_DEFAULT = {
    "GDP": 1,
    "GOLD": -1,
    "INDEX HOUSE": 1,
    "INFLASI": -1,
    "INTEREST RATE": -1,
    "KURS": -1,
    "OIL BRENT": -1,
    "UNEMPLOYMENT": -1,
}


# =====================================================================
# 1. MARKOV & SVD
# =====================================================================
def siapkan_df_pinjaman(df: pd.DataFrame, col_id: str, col_periode: str, col_bucket: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "no_pinjaman": df[col_id],
        "bulan_ke": pd.to_numeric(df[col_periode], errors="coerce"),
        "bucket": df[col_bucket].astype(str).str.strip().str.upper(),
    }).dropna(subset=["no_pinjaman", "bulan_ke"])
    out["bulan_ke"] = out["bulan_ke"].astype(int)
    assert out["bucket"].isin(BUCKET).all(), "Ada nilai bucket di luar 1, 2, 3, D"
    assert not out.duplicated(["no_pinjaman", "bulan_ke"]).any(), "Ada data ganda pada (ID, periode)"
    return out


def bangun_matriks_markov(df_norm: pd.DataFrame):
    nxt = df_norm[["no_pinjaman", "bulan_ke", "bucket"]].copy()
    nxt["bulan_ke"] = nxt["bulan_ke"] - 1
    pair = df_norm.merge(nxt, on=["no_pinjaman", "bulan_ke"], suffixes=("_asal", "_tujuan"))

    bulan = sorted(df_norm["bulan_ke"].unique())[:-1]
    matriks = {}
    for t in bulan:
        p = pair[pair["bulan_ke"] == t]
        matriks[t] = (
            pd.crosstab(p["bucket_asal"], p["bucket_tujuan"])
            .reindex(index=BUCKET, columns=BUCKET, fill_value=0)
        )
    return bulan, matriks


def fit_svd(bulan, matriks):
    jumlah = np.array([matriks[t].loc[ASAL, BUCKET].values for t in bulan], dtype=float)
    total_baris = jumlah.sum(axis=2, keepdims=True)
    assert (total_baris > 0).all(), "Ada bulan dengan bucket asal kosong"

    X = pd.DataFrame((jumlah / total_baris).reshape(len(bulan), -1), index=bulan, columns=LABEL)
    rata = X.mean()
    U, S, Vt = np.linalg.svd(X - rata, full_matrices=False)
    v1 = Vt[0]
    skor = U[:, 0] * S[0]

    if v1[LABEL.index("3->D")] < 0:
        v1, skor = -v1, -skor

    skor_series = pd.Series(skor, index=bulan, name="skor")
    var_ratio = float(S[0] ** 2 / (S ** 2).sum()) if (S ** 2).sum() > 0 else 0.0

    naik, turun = v1 > 1e-12, v1 < -1e-12
    batas_bawah = float(np.max(-rata.values[naik] / v1[naik])) if naik.any() else -np.inf
    batas_atas = float(np.min(-rata.values[turun] / v1[turun])) if turun.any() else np.inf
    return X, rata, v1, skor_series, var_ratio, batas_bawah, batas_atas


def rekonstruksi(s: float, rata: pd.Series, v1: np.ndarray) -> pd.DataFrame:
    P = (rata.values + s * v1).reshape(3, 4)
    P = np.clip(P, 0, None)
    row_sums = P.sum(axis=1, keepdims=True)
    P = np.divide(P, row_sums, out=np.zeros_like(P), where=row_sums > 0)
    out = pd.DataFrame(P, index=ASAL, columns=BUCKET)
    out.loc["D"] = [0.0, 0.0, 0.0, 1.0]
    return out


def evaluasi_rekonstruksi_svd(bulan, matriks, X_svd, rata, v1, skor):
    hasil_prob = np.array([rekonstruksi(float(s), rata, v1).loc[ASAL].values.ravel() for s in skor])
    selisih_prob = pd.DataFrame(np.abs(hasil_prob - X_svd.values), index=bulan, columns=LABEL)
    aktif = X_svd.std() > 0
    rata_selisih_aktif = float(selisih_prob.loc[:, aktif].values.mean()) if aktif.any() else 0.0
    mae_prob = float(selisih_prob.values.mean())
    rmse_prob = float(np.sqrt(np.mean((hasil_prob - X_svd.values) ** 2)))

    err_jml_rows = []
    for t in bulan:
        mat_awal = matriks[t].astype(float)
        P_rec = rekonstruksi(float(skor.loc[t]), rata, v1)
        N_asal = mat_awal.sum(axis=1)
        mat_rec_jml = P_rec.mul(N_asal, axis=0)
        diff_jml = (mat_rec_jml - mat_awal).loc[ASAL, BUCKET].values
        err_jml_rows.append({
            "dari_bulan": int(t),
            "ke_bulan": int(t) + 1,
            "MAE_jumlah": float(np.abs(diff_jml).mean()),
            "RMSE_jumlah": float(np.sqrt(np.mean(diff_jml ** 2))),
            "MAE_prob_aktif": float(selisih_prob.loc[t, aktif].mean()) if aktif.any() else 0.0,
        })
    df_err_periode = pd.DataFrame(err_jml_rows)
    return {
        "rata_selisih_aktif": rata_selisih_aktif,
        "mae_prob": mae_prob,
        "rmse_prob": rmse_prob,
        "selisih_prob": selisih_prob,
        "err_periode": df_err_periode,
    }


# =====================================================================
# 1B. CCI & KORELASI MAKROEKONOMI
# =====================================================================
@st.cache_data(show_spinner=False)
def hitung_cci_dari_svd(X_svd: pd.DataFrame, rata: pd.Series, v1: np.ndarray, data_makro: pd.DataFrame | None = None):
    X_centered = X_svd - rata
    CCI_raw = X_centered.dot(v1)
    std_raw = float(CCI_raw.std(ddof=1)) if len(CCI_raw) > 1 else 1.0
    Z_CCI = (CCI_raw - CCI_raw.mean()) / (std_raw if std_raw > 0 else 1.0)

    df_cci = pd.DataFrame({
        "bulan_ke": [int(x) for x in X_svd.index],
        "CCI_raw": CCI_raw.to_numpy(dtype=float),
        "Z_CCI": Z_CCI.to_numpy(dtype=float),
    })

    if data_makro is not None and len(data_makro) > 0:
        n = min(len(df_cci), len(data_makro))
        df_cci = df_cci.iloc[-n:].copy().reset_index(drop=True)
        df_cci["periode_tujuan"] = pd.to_datetime(data_makro.index[-n:]).to_period("M").to_timestamp()
    else:
        df_cci["periode_tujuan"] = df_cci["bulan_ke"]

    df_loading = pd.DataFrame({
        "variabel": X_svd.columns,
        "loading": v1,
    }).sort_values("loading", ascending=False).reset_index(drop=True)

    return df_cci, df_loading


@st.cache_data(show_spinner=False)
def analisis_korelasi_cci_makro(
    cci_bulanan: pd.DataFrame,
    data_makro: pd.DataFrame,
    gunakan_gdp_unemp: bool = False,
):
    df_makro_t = data_makro.copy()
    df_makro_t = df_makro_t.sort_index()
    df_makro_t["periode_tujuan"] = pd.to_datetime(df_makro_t.index).to_period("M").to_timestamp()
    df_makro_t = df_makro_t.reset_index(drop=True)

    # Transformasi sesuai variabel yang tersedia di data_makro
    waktu = np.arange(len(df_makro_t), dtype=float)
    variabel_makro = []
    if "GDP" in df_makro_t.columns:
        gdp_clean = df_makro_t["GDP"].interpolate(limit_direction="both")
        df_makro_t["GDP_detrended"] = sm.OLS(gdp_clean, sm.add_constant(waktu)).fit().resid
        variabel_makro.append("GDP_detrended")
    if "GOLD" in df_makro_t.columns:
        df_makro_t["GOLD_logdiff"] = np.log(df_makro_t["GOLD"].where(df_makro_t["GOLD"] > 0)).diff()
        variabel_makro.append("GOLD_logdiff")
    if "INDEX HOUSE" in df_makro_t.columns:
        df_makro_t["INDEX HOUSE_diff"] = df_makro_t["INDEX HOUSE"].diff()
        variabel_makro.append("INDEX HOUSE_diff")
    if "INFLASI" in df_makro_t.columns:
        df_makro_t["INFLASI_level"] = df_makro_t["INFLASI"]
        variabel_makro.append("INFLASI_level")
    if "INTEREST RATE" in df_makro_t.columns:
        df_makro_t["INTEREST RATE_diff"] = df_makro_t["INTEREST RATE"].diff()
        variabel_makro.append("INTEREST RATE_diff")
    if "KURS" in df_makro_t.columns:
        df_makro_t["KURS_diff"] = df_makro_t["KURS"].diff()
        variabel_makro.append("KURS_diff")
    if "OIL BRENT" in df_makro_t.columns:
        df_makro_t["OIL BRENT_diff"] = df_makro_t["OIL BRENT"].diff()
        variabel_makro.append("OIL BRENT_diff")
    if "UNEMPLOYMENT" in df_makro_t.columns:
        df_makro_t["UNEMPLOYMENT_diff"] = df_makro_t["UNEMPLOYMENT"].diff()
        variabel_makro.append("UNEMPLOYMENT_diff")

    df_analisis_cci = pd.merge(
        cci_bulanan,
        df_makro_t,
        on="periode_tujuan",
        how="inner",
        suffixes=("", "_makro"),
    ).sort_values("periode_tujuan").reset_index(drop=True)
    df_analisis_cci["Z_CCI_diff"] = df_analisis_cci["Z_CCI"].diff()

    # Uji Stasioneritas ADF & KPSS
    hasil_uji = []
    for nama_u, s_u, reg_u in [
        ("Z_CCI (level)", df_analisis_cci["Z_CCI"].dropna(), "c"),
        ("Z_CCI_diff", df_analisis_cci["Z_CCI_diff"].dropna(), "c"),
    ]:
        try:
            p_adf = float(adfuller(s_u, regression=reg_u, autolag="AIC")[1]) if len(s_u) >= 8 else np.nan
        except Exception:
            p_adf = np.nan
        try:
            p_kpss = float(kpss(s_u, regression=reg_u, nlags="auto")[1]) if len(s_u) >= 8 else np.nan
        except Exception:
            p_kpss = np.nan
        hasil_uji.append({"variabel": nama_u, "ADF_p_value": p_adf, "KPSS_p_value": p_kpss})

    for v in variabel_makro:
        s_u = df_makro_t[v].dropna()
        reg_u = "ct" if v == "GDP_detrended" else "c"
        try:
            p_adf = float(adfuller(s_u, regression=reg_u, autolag="AIC")[1]) if len(s_u) >= 8 else np.nan
        except Exception:
            p_adf = np.nan
        try:
            p_kpss = float(kpss(s_u, regression=reg_u, nlags="auto")[1]) if len(s_u) >= 8 else np.nan
        except Exception:
            p_kpss = np.nan
        hasil_uji.append({"variabel": v, "ADF_p_value": p_adf, "KPSS_p_value": p_kpss})
    df_uji_makro = pd.DataFrame(hasil_uji)

    if gunakan_gdp_unemp:
        var_final = variabel_makro
    else:
        var_final = [v for v in variabel_makro if v not in ("GDP_detrended", "UNEMPLOYMENT_diff")]

    df_korelasi_cci = (
        df_analisis_cci[["periode_tujuan", "Z_CCI_diff"] + var_final]
        .dropna()
        .sort_values("periode_tujuan")
        .reset_index(drop=True)
    )

    # Korelasi Pearson & Spearman + Holm
    rows_kor = []
    for v in var_final:
        x = df_korelasi_cci["Z_CCI_diff"].to_numpy(dtype=float)
        y = df_korelasi_cci[v].to_numpy(dtype=float)
        if len(x) >= 4 and np.std(x) > 0 and np.std(y) > 0:
            p_corr, p_p = pearsonr(x, y)
            s_corr, s_p = spearmanr(x, y)
        else:
            p_corr = p_p = s_corr = s_p = np.nan
        rows_kor.append({
            "variabel": v,
            "Pearson_corr": p_corr,
            "Pearson_p_value": p_p,
            "Spearman_corr": s_corr,
            "Spearman_p_value": s_p,
        })
    df_hasil_korelasi = pd.DataFrame(rows_kor)
    if not df_hasil_korelasi.empty and df_hasil_korelasi["Pearson_p_value"].notna().any():
        mask_p = df_hasil_korelasi["Pearson_p_value"].notna()
        df_hasil_korelasi["Pearson_p_Holm"] = np.nan
        df_hasil_korelasi["Spearman_p_Holm"] = np.nan
        df_hasil_korelasi.loc[mask_p, "Pearson_p_Holm"] = multipletests(
            df_hasil_korelasi.loc[mask_p, "Pearson_p_value"], method="holm"
        )[1]
        df_hasil_korelasi.loc[mask_p, "Spearman_p_Holm"] = multipletests(
            df_hasil_korelasi.loc[mask_p, "Spearman_p_value"], method="holm"
        )[1]

    # Analisis Lag 1-3 bulan + Holm
    rows_lag = []
    for v in var_final:
        for lag in [1, 2, 3]:
            tmp = df_korelasi_cci[["Z_CCI_diff", v]].copy()
            tmp["makro_lag"] = tmp[v].shift(lag)
            tmp = tmp.dropna()
            if len(tmp) >= 4 and tmp["Z_CCI_diff"].std() > 0 and tmp["makro_lag"].std() > 0:
                r, p = pearsonr(tmp["Z_CCI_diff"], tmp["makro_lag"])
            else:
                r = p = np.nan
            rows_lag.append({
                "variabel": v,
                "lag_bulan": lag,
                "Pearson_r": r,
                "p_value": p,
            })
    df_hasil_lag = pd.DataFrame(rows_lag)
    if not df_hasil_lag.empty and df_hasil_lag["p_value"].notna().any():
        mask_l = df_hasil_lag["p_value"].notna()
        df_hasil_lag["p_value_Holm"] = np.nan
        df_hasil_lag.loc[mask_l, "p_value_Holm"] = multipletests(
            df_hasil_lag.loc[mask_l, "p_value"], method="holm"
        )[1]
        df_hasil_lag["kesimpulan"] = np.where(
            df_hasil_lag["p_value_Holm"] < 0.05, "Signifikan", "Tidak signifikan"
        )

    return df_analisis_cci, df_korelasi_cci, df_uji_makro, df_hasil_korelasi, df_hasil_lag


# =====================================================================
# 2. CHOW-LIN DISAGREGASI MAKRO (CACHED)
# =====================================================================
def deteksi_frekuensi_makro(makro: pd.DataFrame) -> pd.DataFrame:
    info = []
    for kolom in makro.columns:
        s = makro[kolom]
        panjang = s.groupby((s != s.shift()).cumsum()).size()
        median, porsi1 = float(panjang.median()), float((panjang == 1).mean())
        rendah = median >= 2 and porsi1 < 0.2
        frek = "bulanan" if not rendah else ("kuartalan" if median <= 3 else "semesteran")
        info.append((kolom, median, porsi1, frek))
    return pd.DataFrame(
        info, columns=["variabel", "median_blok", "porsi_blok_1_bulan", "frekuensi"]
    ).set_index("variabel")


def _chow_lin(y, C, X, grid=np.linspace(0, 0.99, 100)):
    n = len(X)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    Xl, m = C @ X, len(y)
    terbaik = None
    for rho in grid:
        V = rho ** lag / (1 - rho ** 2)
        Vl = C @ V @ C.T
        try:
            iV = np.linalg.inv(Vl)
            beta = np.linalg.solve(Xl.T @ iV @ Xl, Xl.T @ iV @ y)
            u = y - Xl @ beta
            quad = float(u @ iV @ u)
            if quad <= 0:
                continue
            sign, logdet = np.linalg.slogdet(Vl)
            if sign <= 0:
                continue
            loglik = -0.5 * (m * np.log(quad / m) + logdet)
        except np.linalg.LinAlgError:
            continue
        if terbaik is None or loglik > terbaik["loglik"]:
            hasil = X @ beta + V @ C.T @ iV @ u
            terbaik = dict(loglik=loglik, rho=rho, beta=beta, hasil=hasil)
    if terbaik is None:
        beta = np.linalg.lstsq(Xl, y, rcond=None)[0]
        terbaik = dict(loglik=-np.inf, rho=0.0, beta=beta, hasil=X @ beta)
    return terbaik


def _kendala_chow_lin(frek, idx):
    bulan_obs = [3, 6, 9, 12] if frek == "kuartalan" else [2, 8]
    posisi = [i for i, d in enumerate(idx) if d.month in bulan_obs and (frek != "kuartalan" or i >= 2)]
    C = np.zeros((len(posisi), len(idx)))
    for r, i in enumerate(posisi):
        if frek == "kuartalan":
            C[r, i - 2 : i + 1] = 1 / 3
        else:
            C[r, i] = 1
    return C, posisi


@st.cache_data(show_spinner=False)
def jalankan_chow_lin(makro: pd.DataFrame, tanpa_indikator: tuple = ("UNEMPLOYMENT",)):
    info = deteksi_frekuensi_makro(makro)
    kandidat = list(info.index[info.frekuensi == "bulanan"])
    makro_bulanan, ringkasan = makro.copy(), []

    for kolom in info.index[info.frekuensi != "bulanan"]:
        C, posisi = _kendala_chow_lin(info.loc[kolom, "frekuensi"], makro.index)
        if len(posisi) == 0:
            continue
        y = makro[kolom].values[posisi].astype(float)
        if kolom in tanpa_indikator or len(kandidat) == 0:
            ind = "(tanpa indikator)"
            h = _chow_lin(y, C, np.ones((len(makro), 1)), grid=[0.99])
        else:
            model = {}
            for nama in kandidat:
                x = makro[nama].values.astype(float)
                sd = x.std() if x.std() > 0 else 1.0
                Xm = np.column_stack([np.ones(len(x)), (x - x.mean()) / sd])
                model[nama] = _chow_lin(y, C, Xm)
            ind = max(model, key=lambda k: model[k]["loglik"])
            h = model[ind]
        makro_bulanan[kolom] = h["hasil"]
        ringkasan.append((
            kolom,
            info.loc[kolom, "frekuensi"],
            len(y),
            ind,
            h["rho"],
            h["beta"][0],
            h["beta"][1] if len(h["beta"]) > 1 else np.nan,
            float(np.abs(C @ h["hasil"] - y).max()),
        ))

    ringkasan_df = pd.DataFrame(
        ringkasan,
        columns=[
            "variabel", "frekuensi", "jumlah_obs", "indikator", "rho",
            "konstanta", "koef_indikator_terstandar", "error_kendala",
        ],
    )
    return makro_bulanan, info, ringkasan_df


# =====================================================================
# 3. PROYEKSI MAKRO (ARIMA / ARIMAX / SARIMA / SARIMAX / LOGISTIK / NAIVE)
# =====================================================================
def _cari_d(y: pd.Series, max_diff: int = 3):
    D = int(len(y) > 24 and y.diff().dropna().autocorr(12) > 0.3)
    s = y.diff(12).dropna() if D else y
    d = 0
    while len(s) > 15 and adfuller(s, autolag="AIC")[1] >= 0.05 and d + D < max_diff:
        s, d = s.diff().dropna(), d + 1
    return d, D


def _fit_sarimax(y, order, sorder=(0, 0, 0, 0), trend="n", X=None):
    return SARIMAX(
        y, exog=X, order=order, seasonal_order=sorder, trend=trend
    ).fit(disp=False, maxiter=200)


def _tuning(y, musiman, max_p=2, max_q=2, max_sp=1, max_sq=1, max_diff=3):
    d, D = _cari_d(y, max_diff=max_diff)
    if not musiman:
        s, d, D = y, 0, 0
        while len(s) > 15 and adfuller(s, autolag="AIC")[1] >= 0.05 and d < max_diff:
            s, d = s.diff().dropna(), d + 1
    sp = range(max_sp + 1) if musiman else [0]
    sq = range(max_sq + 1) if musiman else [0]
    trends = ["n", "c"] if d + D <= 1 else ["n"]
    terbaik = None
    for p, q, P, Q, tr in itertools.product(range(max_p + 1), range(max_q + 1), sp, sq, trends):
        so = (P, D, Q, 12) if musiman else (0, 0, 0, 0)
        try:
            m = _fit_sarimax(y, (p, d, q), so, tr)
        except Exception:
            continue
        if np.isfinite(m.aicc) and (terbaik is None or m.aicc < terbaik[0].aicc):
            terbaik = (m, (p, d, q), so, tr)
    return terbaik


def _model_univariat(train, h, musiman, **cfg):
    mu = train.mean()
    sd = train.std().replace(0, 1.0)
    z = (train - mu) / sd
    out = {}
    for v in train:
        tuned = _tuning(z[v], musiman, **cfg)
        if tuned is None:
            m = _fit_sarimax(z[v], (1, 0, 0), (0, 0, 0, 0), "c")
            order, so, tr = (1, 0, 0), (0, 0, 0, 0), "c"
        else:
            m, order, so, tr = tuned
        f = m.get_forecast(h)
        out[v] = dict(model=m, order=order, sorder=so, trend=tr, mean=f.predicted_mean, se=f.se_mean)
    return z, mu, sd, out


def _model_eksogen(z, uni, h):
    out = {}
    for v in z:
        u, terbaik = uni[v], None
        for x in z.columns.drop(v):
            Xl = z[[x]].shift(1).iloc[1:]
            try:
                m = _fit_sarimax(z[v].iloc[1:], u["order"], u["sorder"], u["trend"], Xl)
            except Exception:
                continue
            if np.isfinite(m.aicc) and (terbaik is None or m.aicc < terbaik[0].aicc):
                terbaik = (m, x)
        if terbaik is None:
            out[v] = uni[v]
            continue
        m, x = terbaik
        masa_depan = np.r_[z[x].iloc[-1], uni[x]["mean"].values[: h - 1]].reshape(-1, 1)
        f = m.get_forecast(h, exog=masa_depan)
        out[v] = dict(
            model=m, order=u["order"], sorder=u["sorder"], trend=u["trend"],
            x=x, mean=f.predicted_mean, se=f.se_mean
        )
    return out


def _logistik(y, h):
    dy = y.diff().dropna()
    naik = (dy > 0).astype(int)
    skala = dy.std() if dy.std() > 0 else 1.0
    terbaik = None
    for L, C in itertools.product([1, 2, 3, 6, 12], [0.01, 0.1, 1, 10]):
        if len(dy) <= 12 + L:
            continue
        X = pd.concat([dy.shift(i) / skala for i in range(1, L + 1)], axis=1).iloc[12:].values
        t = naik.iloc[12:].values
        skor = []
        n_splits = min(4, max(2, len(X) // 10))
        for a, b in TimeSeriesSplit(n_splits=n_splits).split(X):
            if len(set(t[a])) < 2:
                continue
            m = LogisticRegression(C=C, max_iter=1000).fit(X[a], t[a])
            skor.append(log_loss(t[b], m.predict_proba(X[b])[:, 1], labels=[0, 1]))
        if skor and (terbaik is None or np.mean(skor) < terbaik[0]):
            terbaik = (np.mean(skor), L, C, LogisticRegression(C=C, max_iter=1000).fit(X, t))
    idx = pd.date_range(y.index[-1], periods=h + 1, freq="MS")[1:]
    if terbaik is None:
        s = pd.Series(y.iloc[-1], idx)
        return dict(mean=s, se=pd.Series(skala * np.sqrt(np.arange(1, h + 1)), idx),
                    lag=1, C=1.0, intercept=0.0, koef=np.array([0.0]))
    _, L, C, m = terbaik
    up = dy[dy > 0].mean() if (dy > 0).any() else 0.0
    down = dy[dy <= 0].mean() if (dy <= 0).any() else 0.0
    hist, level, hasil = list(dy.values), y.iloc[-1], []
    for _ in range(h):
        p = m.predict_proba(np.array([hist[-i] / skala for i in range(1, L + 1)]).reshape(1, -1))[0, 1]
        step = p * up + (1 - p) * down
        hist.append(step)
        level += step
        hasil.append(level)
    return dict(mean=pd.Series(hasil, idx), se=pd.Series(skala * np.sqrt(np.arange(1, h + 1)), idx),
                lag=L, C=C, intercept=m.intercept_[0], koef=m.coef_[0])

@st.cache_data(show_spinner=False)
def fit_semua_model_proyeksi(
    data: pd.DataFrame, horizon: int, uji: int,
    max_p: int, max_q: int, max_sp: int, max_sq: int, max_diff: int
):
    cfg = dict(max_p=max_p, max_q=max_q, max_sp=max_sp, max_sq=max_sq, max_diff=max_diff)

    def semua_metode(train, h):
        hasil, detail = {}, {}
        for nama, namax, musiman in [("ARIMA", "ARIMAX", False), ("SARIMA", "SARIMAX", True)]:
            z, mu, sd, uni = _model_univariat(train, h, musiman, **cfg)
            for label, obj in [(nama, uni), (namax, _model_eksogen(z, uni, h))]:
                detail[label] = obj
                hasil[label] = {v: (obj[v]["mean"] * sd[v] + mu[v], obj[v]["se"] * sd[v]) for v in train}
        detail["LOGISTIK"] = {v: _logistik(train[v], h) for v in train}
        hasil["LOGISTIK"] = {v: (d["mean"], d["se"]) for v, d in detail["LOGISTIK"].items()}
        idx = pd.date_range(train.index[-1], periods=h + 1, freq="MS")[1:]
        hasil["NAIVE"] = {
            v: (
                pd.Series(train[v].iloc[-1], idx),
                pd.Series(train[v].diff().std() * np.sqrt(np.arange(1, h + 1)), idx),
            )
            for v in train
        }
        return hasil, detail

    uji_efektif = min(uji, max(1, len(data) // 4))
    h_uji, _ = semua_metode(data.iloc[:-uji_efektif], uji_efektif)
    aktual = data.iloc[-uji_efektif:]

    baris = []
    for met, isi in h_uji.items():
        for v, (f, _) in isi.items():
            e = aktual[v].values - f.values
            denom = np.where(aktual[v].values == 0, np.nan, aktual[v].values)
            mape = float(np.mean(np.abs(e / denom)) * 100)
            baris.append((v, met, float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))), mape))
    evaluasi = pd.DataFrame(baris, columns=["variabel", "metode", "RMSE", "MAE", "MAPE_%"]).sort_values(
        ["variabel", "RMSE"]
    )

    hasil, detail = semua_metode(data, horizon)
    param_rows = []
    for met, isi in detail.items():
        for v, d in isi.items():
            if met == "LOGISTIK":
                info = f"lag={d['lag']}, C={d['C']}"
                prm = [("intercept", d["intercept"], np.nan)] + [
                    (f"d_lag{i + 1}", k, np.nan) for i, k in enumerate(d["koef"])
                ]
            elif met == "NAIVE":
                continue
            else:
                info = f"order={d['order']}, seasonal={d['sorder']}, trend={d['trend']}"
                if "x" in d:
                    info += f", X={d['x']} (lag 1)"
                m = d["model"]
                prm = zip(m.params.index, m.params.values, m.pvalues.values)
            param_rows += [(v, met, info, n, k, p) for n, k, p in prm]

    parameter = pd.DataFrame(param_rows, columns=["variabel", "metode", "spesifikasi", "parameter", "nilai", "p_value"])
    return evaluasi, hasil, parameter


def rakit_skenario_dari_hasil(hasil: dict, z_val: float, arah: dict) -> pd.DataFrame:
    skenario_rows = []
    for met, isi in hasil.items():
        for v, (f, se) in isi.items():
            a = arah.get(v, -1)
            for t, m, s in zip(f.index, f.values, se.values):
                skenario_rows.append((v, met, t, m + a * z_val * s, m, m - a * z_val * s))
    return pd.DataFrame(skenario_rows, columns=["variabel", "metode", "bulan", "optimis", "moderat", "pesimis"])
@st.cache_data(show_spinner=False)
def jalankan_proyeksi_makro(
    data: pd.DataFrame, horizon: int, uji: int, z_val: float,
    max_p: int, max_q: int, max_sp: int, max_sq: int, max_diff: int, arah_tuple: tuple
):
    arah = dict(arah_tuple)
    cfg = dict(max_p=max_p, max_q=max_q, max_sp=max_sp, max_sq=max_sq, max_diff=max_diff)

    def semua_metode(train, h):
        hasil, detail = {}, {}
        for nama, namax, musiman in [("ARIMA", "ARIMAX", False), ("SARIMA", "SARIMAX", True)]:
            z, mu, sd, uni = _model_univariat(train, h, musiman, **cfg)
            for label, obj in [(nama, uni), (namax, _model_eksogen(z, uni, h))]:
                detail[label] = obj
                hasil[label] = {v: (obj[v]["mean"] * sd[v] + mu[v], obj[v]["se"] * sd[v]) for v in train}
        detail["LOGISTIK"] = {v: _logistik(train[v], h) for v in train}
        hasil["LOGISTIK"] = {v: (d["mean"], d["se"]) for v, d in detail["LOGISTIK"].items()}
        idx = pd.date_range(train.index[-1], periods=h + 1, freq="MS")[1:]
        hasil["NAIVE"] = {
            v: (
                pd.Series(train[v].iloc[-1], idx),
                pd.Series(train[v].diff().std() * np.sqrt(np.arange(1, h + 1)), idx),
            )
            for v in train
        }
        return hasil, detail

    uji_efektif = min(uji, max(1, len(data) // 4))
    h_uji, detail_uji = semua_metode(data.iloc[:-uji_efektif], uji_efektif)
    aktual = data.iloc[-uji_efektif:]

    baris = []
    for met, isi in h_uji.items():
        for v, (f, _) in isi.items():
            e = aktual[v].values - f.values
            denom = np.where(aktual[v].values == 0, np.nan, aktual[v].values)
            mape = float(np.mean(np.abs(e / denom)) * 100)
            baris.append((v, met, float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))), mape))
    evaluasi = pd.DataFrame(baris, columns=["variabel", "metode", "RMSE", "MAE", "MAPE_%"]).sort_values(
        ["variabel", "RMSE"]
    )

    hasil, detail = semua_metode(data, horizon)
    skenario_rows, param_rows = [], []
    for met, isi in hasil.items():
        for v, (f, se) in isi.items():
            a = arah.get(v, -1)
            for t, m, s in zip(f.index, f.values, se.values):
                skenario_rows.append((v, met, t, m + a * z_val * s, m, m - a * z_val * s))

    for met, isi in detail.items():
        for v, d in isi.items():
            if met == "LOGISTIK":
                info = f"lag={d['lag']}, C={d['C']}"
                prm = [("intercept", d["intercept"], np.nan)] + [
                    (f"d_lag{i + 1}", k, np.nan) for i, k in enumerate(d["koef"])
                ]
            elif met == "NAIVE":
                continue
            else:
                info = f"order={d['order']}, seasonal={d['sorder']}, trend={d['trend']}"
                if "x" in d:
                    info += f", X={d['x']} (lag 1)"
                m = d["model"]
                prm = zip(m.params.index, m.params.values, m.pvalues.values)
            param_rows += [(v, met, info, n, k, p) for n, k, p in prm]

    skenario = pd.DataFrame(skenario_rows, columns=["variabel", "metode", "bulan", "optimis", "moderat", "pesimis"])
    parameter = pd.DataFrame(param_rows, columns=["variabel", "metode", "spesifikasi", "parameter", "nilai", "p_value"])
    return evaluasi, skenario, parameter


def buat_excel_proyeksi(evaluasi, skenario, parameter, pilihan, df_proyeksi_matriks=None) -> bytes:
    buf = io.BytesIO()
    rumus = pd.DataFrame([
        ("ARIMA", "phi(B)(1-B)^d y_t = c + theta(B) e_t", "Sederhana, cocok data pendek", "Tidak menangkap musiman/eksogen"),
        ("SARIMA", "phi(B)Phi(B^12)(1-B)^d(1-B^12)^D y_t = ...", "Menangkap pola tahunan", "D=1 menghabiskan 12 observasi"),
        ("ARIMAX", "y_t = beta x_(t-1) + u_t", "Memakai variabel eksogen", "Error proyeksi X terbawa"),
        ("SARIMAX", "y_t = beta x_(t-1) + u_t (musiman)", "Paling lengkap", "Mudah overfit pada sampel kecil"),
        ("LOGISTIK", "logit P(naik) = a + sum b_i dy_(t-i)", "Interpretasi peluang naik", "Bukan model level langsung"),
        ("NAIVE", "y_(t+h) = y_t", "Patokan minimal", "Tidak menangkap tren"),
    ], columns=["metode", "model", "kelebihan", "kekurangan"])

    parameter_ringkas = (
        parameter.assign(teks=[
            f"{n}={v:.4f}" + ("" if pd.isna(p) else f" (p={p:.3f})")
            for n, v, p in zip(parameter["parameter"], parameter["nilai"], parameter["p_value"])
        ])
        .groupby(["variabel", "metode", "spesifikasi"], sort=False)["teks"]
        .agg("; ".join)
        .reset_index()
        .rename(columns={"teks": "estimasi_parameter"})
    )

    with pd.ExcelWriter(buf, engine="openpyxl", datetime_format="yyyy-mm") as w:
        rumus.to_excel(w, sheet_name="Metode", index=False)
        evaluasi.to_excel(w, sheet_name="Evaluasi", index=False)
        parameter_ringkas.to_excel(w, sheet_name="Parameter", index=False)
        skenario.to_excel(w, sheet_name="Skenario", index=False)
        if pilihan:
            terpilih = pd.concat([
                skenario[(skenario["variabel"] == v) & (skenario["metode"] == m)]
                for v, m in pilihan.items()
            ], ignore_index=True)
            terpilih.to_excel(w, sheet_name="Terpilih", index=False)
        if df_proyeksi_matriks is not None:
            df_proyeksi_matriks.to_excel(w, sheet_name="Proyeksi_Markov", index=False)
    buf.seek(0)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def baca_excel_makro(file_bytes: bytes, sheet_name: str | None, col_index: str | None) -> pd.DataFrame:
    df_m = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name if sheet_name else 0)
    if col_index and col_index in df_m.columns:
        df_m = df_m.set_index(col_index)
    else:
        df_m = df_m.set_index(df_m.columns[0])
    df_m.index = pd.DatetimeIndex(pd.to_datetime(df_m.index), freq="MS")
    df_m.index.name = "bulan"
    return df_m


# =====================================================================
# 4. APLIKASI STREAMLIT UTAMA
# =====================================================================
def main():
    st.set_page_config(page_title="Markov SVD, Chow-Lin & Proyeksi", layout="wide")
    st.title("Dashboard Markov 4x4, SVD, Chow-Lin & Proyeksi Makro")

    with st.sidebar:
        st.header("1. Upload & Kolom Pinjaman")
        csv_file = st.file_uploader("CSV Pinjaman", type=["csv"])

        df_raw_pinjaman = None
        col_id = col_periode = col_bucket = None
        if csv_file is not None:
            df_raw_pinjaman = pd.read_csv(csv_file)
            cols_csv = list(df_raw_pinjaman.columns)
            default_id = cols_csv.index("no_pinjaman") if "no_pinjaman" in cols_csv else 0
            default_per = cols_csv.index("bulan_ke") if "bulan_ke" in cols_csv else min(1, len(cols_csv) - 1)
            default_bkt = cols_csv.index("bucket") if "bucket" in cols_csv else min(2, len(cols_csv) - 1)

            col_id = st.selectbox("Kolom ID Pinjaman", cols_csv, index=default_id)
            col_periode = st.selectbox("Kolom Periode (t)", cols_csv, index=default_per)
            col_bucket = st.selectbox("Kolom Bucket", cols_csv, index=default_bkt)

        st.header("2. Upload & Indeks Makro")
        makro_raw_file = st.file_uploader("Excel Makro Mentah (makrokonomi.xlsx)", type=["xlsx"])
        makro_bulanan_file = st.file_uploader("Atau Excel Makro Bulanan (makro_bulanan.xlsx)", type=["xlsx"])

        data_makro = None
        info_frek = None
        ringkasan_cl = None

        if makro_bulanan_file is not None:
            raw_bytes_b = makro_bulanan_file.getvalue()
            xl_b = pd.ExcelFile(io.BytesIO(raw_bytes_b))
            sheet_b = st.selectbox(
                "Sheet Makro Bulanan",
                xl_b.sheet_names,
                index=xl_b.sheet_names.index("Data_Bulanan") if "Data_Bulanan" in xl_b.sheet_names else 0,
            )
            preview_b = pd.read_excel(io.BytesIO(raw_bytes_b), sheet_name=sheet_b, nrows=5)
            idx_b = st.selectbox("Kolom Indeks Tanggal (Bulanan)", list(preview_b.columns), index=0)
            data_makro = baca_excel_makro(raw_bytes_b, sheet_b, idx_b)
        elif makro_raw_file is not None:
            raw_bytes_r = makro_raw_file.getvalue()
            xl_r = pd.ExcelFile(io.BytesIO(raw_bytes_r))
            sheet_r = st.selectbox("Sheet Makro Mentah", xl_r.sheet_names, index=0)
            preview_r = pd.read_excel(io.BytesIO(raw_bytes_r), sheet_name=sheet_r, nrows=5)
            idx_r = st.selectbox("Kolom Indeks Tanggal (Mentah)", list(preview_r.columns), index=0)
            makro_raw = baca_excel_makro(raw_bytes_r, sheet_r, idx_r)
            assert makro_raw.notna().all().all(), "Ada data kosong pada file makro mentah"
            data_makro, info_frek, ringkasan_cl = jalankan_chow_lin(makro_raw)

        st.header("3. Parameter Proyeksi")
        horizon = st.slider("HORIZON (bulan)", 1, 24, 12)
        uji = st.slider("UJI backtest (bulan)", 1, 24, 12)
        z_val = st.number_input("Z skenario", 0.5, 3.0, 1.2816, step=0.05)
        max_p = st.selectbox("MAX_P / MAX_Q", [1, 2, 3], index=1)
        max_diff = st.selectbox("MAX_DIFF (max differencing)", [1, 2, 3, 4], index=2)
        max_sp = st.selectbox("MAX_SP (max seasonal p)", [0, 1, 2], index=1)
        max_sq = st.selectbox("MAX_SQ (max seasonal q)", [0, 1, 2], index=1)
        lag_skor = st.selectbox("Lag Makro ke Skor SVD", [0, 1, 2, 3], index=0)

    if df_raw_pinjaman is None:
        st.info("Upload **CSV Pinjaman** di sidebar untuk memulai analisis Markov & SVD.")
        return

    df_pinjaman = siapkan_df_pinjaman(df_raw_pinjaman, col_id, col_periode, col_bucket)
    bulan, matriks = bangun_matriks_markov(df_pinjaman)
    X_svd, rata, v1, skor, var_ratio, batas_bawah, batas_atas = fit_svd(bulan, matriks)

    tab_markov, tab_svd, tab_chowlin, tab_model_skor, tab_proyeksi, tab_cci = st.tabs([
        "1. Markov 4x4",
        "2. SVD",
        "3. Chow-Lin",
        "4. Model Skor",
        "5. Proyeksi",
        "6. CCI & Korelasi",
    ])

    # ---------------- TAB 1: MARKOV 4x4 ----------------
    with tab_markov:
        matriks_total = sum(matriks.values())
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Periode Transisi", len(bulan))
        c2.metric("Total Observasi Transisi", int(matriks_total.values.sum()))
        c3.metric("Variasi SVD Komponen 1", f"{var_ratio:.1%}")

        st.subheader("Bar Chart Jumlah Bucket")
        mode_bar = st.radio(
            "Tampilan Bar Chart",
            ["Total Seluruh Periode", "Per Periode (Stacked)", "Pilih 1 Periode"],
            horizontal=True,
        )
        if mode_bar == "Total Seluruh Periode":
            counts_bucket = df_pinjaman["bucket"].value_counts().reindex(BUCKET, fill_value=0)
            fig_bar = go.Figure(
                data=[go.Bar(x=counts_bucket.index, y=counts_bucket.values, text=counts_bucket.values, textposition="auto")]
            )
            fig_bar.update_layout(xaxis_title="Bucket", yaxis_title="Jumlah Rekening", height=340)
            st.plotly_chart(fig_bar, use_container_width=True)
        elif mode_bar == "Per Periode (Stacked)":
            piv = (
                df_pinjaman.groupby(["bulan_ke", "bucket"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=BUCKET, fill_value=0)
            )
            fig_bar = go.Figure()
            for b in BUCKET:
                fig_bar.add_trace(go.Bar(x=piv.index, y=piv[b], name=f"Bucket {b}"))
            fig_bar.update_layout(
                barmode="stack", xaxis_title=col_periode, yaxis_title="Jumlah Rekening", height=360
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            p_bar = st.selectbox("Pilih Periode Bucket", sorted(df_pinjaman["bulan_ke"].unique()))
            sub_b = df_pinjaman[df_pinjaman["bulan_ke"] == p_bar]["bucket"].value_counts().reindex(BUCKET, fill_value=0)
            fig_bar = go.Figure(
                data=[go.Bar(x=sub_b.index, y=sub_b.values, text=sub_b.values, textposition="auto")]
            )
            fig_bar.update_layout(
                title=f"Jumlah Bucket Periode {p_bar}",
                xaxis_title="Bucket",
                yaxis_title="Jumlah Rekening",
                height=340,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Matriks Gabungan Seluruh Bulan")
        st.dataframe(matriks_total, use_container_width=True)

        t_pilih = st.selectbox("Pilih Periode t -> t+1", options=bulan, index=0)
        st.subheader(f"Matriks Bulan {t_pilih} -> {t_pilih + 1}")
        st.dataframe(matriks[t_pilih], use_container_width=True)

    # ---------------- TAB 2: SVD ----------------
    with tab_svd:
        c1, c2, c3 = st.columns(3)
        c1.metric("Skor Min / Max", f"{skor.min():.3f} / {skor.max():.3f}")
        c2.metric("Batas Bawah Aman", f"{batas_bawah:.3f}" if np.isfinite(batas_bawah) else "-inf")
        c3.metric("Batas Atas Aman", f"{batas_atas:.3f}" if np.isfinite(batas_atas) else "+inf")

        fig_skor = go.Figure()
        fig_skor.add_trace(go.Scatter(x=skor.index, y=skor.values, mode="lines+markers", name="Skor SVD"))
        fig_skor.update_layout(title="Skor SVD per Bulan (positif = memburuk)", height=320)
        st.plotly_chart(fig_skor, use_container_width=True)

        st.subheader("Hasil Skor SVD Keseluruhan")
        df_skor_all = pd.DataFrame({
            "dari_bulan": [int(t) for t in bulan],
            "ke_bulan": [int(t) + 1 for t in bulan],
            "skor_svd": skor.values,
        })
        st.dataframe(df_skor_all.round(4), use_container_width=True)

        st.subheader("Rekonstruksi Matriks Jumlah Bucket (vs Matriks Awal)")
        opsi_skor = {
            f"Bulan {int(t)} -> {int(t) + 1} (skor={float(skor.loc[t]):.4f})": int(t)
            for t in bulan
        }
        label_pilih = st.selectbox("Pilih Skor SVD yang Didapatkan", list(opsi_skor.keys()), index=len(opsi_skor) - 1)
        t_skor = opsi_skor[label_pilih]
        s_pilih = float(skor.loc[t_skor])

        mat_awal = matriks[t_skor].astype(float)
        P_rec = rekonstruksi(s_pilih, rata, v1)
        N_asal = mat_awal.sum(axis=1)
        mat_rec_jumlah = P_rec.mul(N_asal, axis=0)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.caption(f"Matriks Awal (Jumlah Bucket, {t_skor} -> {t_skor + 1})")
            st.dataframe(mat_awal.round(0), use_container_width=True)
        with col_m2:
            st.caption(f"Matriks Rekonstruksi (Jumlah Bucket, skor={s_pilih:.4f})")
            st.dataframe(mat_rec_jumlah.round(1), use_container_width=True)

        st.subheader("Evaluasi Error Rekonstruksi SVD")
        eval_svd = evaluasi_rekonstruksi_svd(bulan, matriks, X_svd, rata, v1, skor)
        e1, e2, e3 = st.columns(3)
        e1.metric("Rata-rata Selisih Prob (Aktif)", f"{eval_svd['rata_selisih_aktif']:.2%}")
        e2.metric("MAE Probabilitas", f"{eval_svd['mae_prob']:.4f}")
        e3.metric("RMSE Probabilitas", f"{eval_svd['rmse_prob']:.4f}")

        st.caption("Error Rekonstruksi per Periode (Jumlah & Probabilitas)")
        st.dataframe(eval_svd["err_periode"].round(4), use_container_width=True)

        st.caption("Selisih Absolut Probabilitas per Sel (t -> t+1)")
        st.dataframe(eval_svd["selisih_prob"].round(4), use_container_width=True)

    # ---------------- TAB 3: CHOW-LIN ----------------
    with tab_chowlin:
        if data_makro is None:
            st.info("Upload `makrokonomi.xlsx` atau `makro_bulanan.xlsx` di sidebar untuk melihat hasil Chow-Lin.")
        else:
            if info_frek is not None:
                st.subheader("Deteksi Frekuensi Variabel")
                st.dataframe(info_frek, use_container_width=True)
            if ringkasan_cl is not None and not ringkasan_cl.empty:
                st.subheader("Ringkasan Model Chow-Lin")
                st.dataframe(ringkasan_cl.round(4), use_container_width=True)
            st.subheader("Data Makro Bulanan (Cuplikan)")
            st.dataframe(data_makro.tail(12).round(3), use_container_width=True)

    # ---------------- TAB 4: MODEL SKOR ----------------
    with tab_model_skor:
        if data_makro is None:
            st.info("Upload data makro terlebih dahulu untuk menghubungkan makro ke skor SVD.")
        else:
            fitur_skor = st.multiselect(
                "Variabel Makro untuk Regresi Skor SVD",
                options=list(data_makro.columns),
                default=list(data_makro.columns[: min(3, len(data_makro.columns))]),
                key="fitur_skor_tab4",
            )
            if fitur_skor:
                n = min(len(skor), len(data_makro))
                y_s = pd.Series(skor.values[-n:], index=data_makro.index[-n:], name="skor")
                X_s = data_makro.iloc[-n:][fitur_skor].copy()
                if lag_skor > 0:
                    X_s = X_s.shift(lag_skor)
                    valid = X_s.notna().all(axis=1)
                    X_s, y_s = X_s.loc[valid], y_s.loc[valid]
                model_s = sm.OLS(y_s, sm.add_constant(X_s, has_constant="add")).fit()
                st.write(f"R²: **{model_s.rsquared:.4f}** | Adj. R²: **{model_s.rsquared_adj:.4f}**")

                fig_fit = go.Figure()
                fig_fit.add_trace(go.Scatter(x=y_s.index, y=y_s.values, name="Aktual Skor SVD"))
                fig_fit.add_trace(go.Scatter(x=y_s.index, y=model_s.fittedvalues, name="Fitted OLS"))
                fig_fit.update_layout(height=340)
                st.plotly_chart(fig_fit, use_container_width=True)

# ---------------- TAB 5: PROYEKSI ----------------
    with tab_proyeksi:
        if data_makro is None:
            st.info("Upload `makro_bulanan.xlsx` atau `makrokonomi.xlsx` di sidebar untuk menjalankan tab Proyeksi.")
        else:
            DEFAULT_MODE_METODE = {
                "GDP": "SARIMAX",
                "INFLATION": "SARIMAX",
                "INTEREST_RATE": "ARIMA",
                "KURS": "ARIMAX",
                "OIL_BRENT": "ARIMA",
                "UNEMPLOYMENT": "SARIMA",
            }
            fallback_default_mode = "SARIMAX"

            st.subheader("Konfigurasi Arah & Pilihan Metode per Variabel")
            arah = {v: ARAH_DEFAULT.get(v, -1) for v in data_makro.columns}
            pilihan = {}
            opsi_met = ["DEFAULT", "AUTO", "ARIMA", "SARIMA", "ARIMAX", "SARIMAX", "LOGISTIK", "NAIVE"]

            cols = st.columns(2)
            for i, v in enumerate(data_makro.columns):
                with cols[i % 2]:
                    arah[v] = st.selectbox(
                        f"ARAH {v}",
                        [1, -1],
                        index=0 if arah[v] == 1 else 1,
                        key=f"arah_{v}",
                    )
                    pilih = st.selectbox(
                        f"Metode {v}",
                        opsi_met,
                        index=0,
                        key=f"met_{v}",
                    )
                    if pilih not in ("DEFAULT", "AUTO"):
                        pilihan[v] = pilih
                    elif pilih == "DEFAULT":
                        pilihan[v] = DEFAULT_MODE_METODE.get(v, fallback_default_mode)

            fit_sig = (
                tuple(data_makro.columns),
                str(data_makro.index[0]),
                str(data_makro.index[-1]),
                len(data_makro),
                int(horizon),
                int(uji),
                int(max_p),
                int(max_sp),
                int(max_sq),
                int(max_diff),
            )
            makro_sig = fit_sig + (float(z_val), tuple(sorted(arah.items())))

            # --- Precompute Offline (Load .parquet / .xlsx) ---
            with st.expander("Precompute Cache (Muat Hasil .parquet / .xlsx)"):
                pre_file = st.file_uploader(
                    "Upload file precompute proyeksi (.parquet atau .xlsx)",
                    type=["parquet", "xlsx"],
                    key="upload_precompute_proyeksi",
                )
                if pre_file is not None and st.button("Terapkan File Precompute", key="btn_use_precompute"):
                    try:
                        prev_state = st.session_state.get("hasil_proyeksi", {})
                        if pre_file.name.endswith(".parquet"):
                            df_pre = pd.read_parquet(pre_file)
                            if "bulan" in df_pre.columns:
                                df_pre["bulan"] = pd.to_datetime(df_pre["bulan"])
                            st.session_state["hasil_proyeksi"] = {
                                "fit_sig": fit_sig,
                                "fit_key": fit_sig + (False,),
                                "sig": makro_sig,
                                "evaluasi": prev_state.get("evaluasi", pd.DataFrame()),
                                "skenario": df_pre,
                                "parameter": prev_state.get("parameter", pd.DataFrame()),
                                "source": f"precompute:{pre_file.name}",
                            }
                        else:
                            xl_pre = pd.ExcelFile(pre_file)
                            ev_pre = (
                                pd.read_excel(pre_file, sheet_name="Evaluasi")
                                if "Evaluasi" in xl_pre.sheet_names
                                else pd.DataFrame()
                            )
                            sk_pre = (
                                pd.read_excel(pre_file, sheet_name="Skenario")
                                if "Skenario" in xl_pre.sheet_names
                                else pd.DataFrame()
                            )
                            pr_pre = (
                                pd.read_excel(pre_file, sheet_name="Parameter")
                                if "Parameter" in xl_pre.sheet_names
                                else pd.DataFrame()
                            )
                            if not sk_pre.empty and "bulan" in sk_pre.columns:
                                sk_pre["bulan"] = pd.to_datetime(sk_pre["bulan"])
                            st.session_state["hasil_proyeksi"] = {
                                "fit_sig": fit_sig,
                                "fit_key": fit_sig + (not ev_pre.empty,),
                                "sig": makro_sig,
                                "evaluasi": ev_pre,
                                "skenario": sk_pre,
                                "parameter": pr_pre,
                                "source": f"precompute:{pre_file.name}",
                            }
                        st.success(f"Hasil precompute dari `{pre_file.name}` berhasil dimuat.")
                    except Exception as e:
                        st.error(f"Gagal memuat file precompute: {e}")

            # --- Kontrol Cache & Backtest ---
            cb_cols = st.columns(2)
            pakai_cache_fit = cb_cols[0].checkbox(
                "Pakai cache fit (jika parameter & data sama)",
                value=True,
                key="cb_cache_fit_proyeksi",
            )
            hitung_backtest = cb_cols[1].checkbox(
                "Hitung backtest semua model",
                value=True,
                key="cb_backtest_proyeksi",
            )

            klik_jalan = st.button("Jalankan Proyeksi", type="primary")
            if klik_jalan:
                try:
                    data_clean = data_makro.select_dtypes(include=[np.number]).dropna(how="all")
                    state_prev = st.session_state.get("hasil_proyeksi")
                    fit_key = fit_sig + (bool(hitung_backtest),)

                    progress_bar = st.progress(0, text="Menyiapkan fitting model...")
                    status_txt = st.empty()

                    if (
                        pakai_cache_fit
                        and state_prev
                        and state_prev.get("fit_key") == fit_key
                        and "hasil_raw" in state_prev
                    ):
                        status_txt.info("Memakai cache fit; merakit ulang skenario ARAH & Z.")
                        evaluasi = state_prev["evaluasi"]
                        hasil_raw = state_prev["hasil_raw"]
                        parameter = state_prev["parameter"]
                        progress_bar.progress(85, text="Merakit skenario...")
                    else:
                        cols_num = list(data_clean.columns)
                        evaluasi_list, parameter_list, hasil_raw = [], [], {}

                        for idx_v, v in enumerate(cols_num):
                            status_txt.text(f"Fitting variabel {idx_v + 1}/{len(cols_num)}: {v}")
                            ev_v, h_v, pr_v = fit_semua_model_proyeksi(
                                data_clean[[v]],
                                int(horizon),
                                int(uji) if hitung_backtest else 0,
                                int(max_p),
                                int(max_p),
                                int(max_sp),
                                int(max_sq),
                                int(max_diff),
                            )
                            if hitung_backtest and ev_v is not None and not ev_v.empty:
                                evaluasi_list.append(ev_v)
                            if pr_v is not None and not pr_v.empty:
                                parameter_list.append(pr_v)
                            for met, isi in h_v.items():
                                hasil_raw.setdefault(met, {}).update(isi)
                            pct = int(((idx_v + 1) / max(1, len(cols_num))) * 85)
                            progress_bar.progress(pct, text=f"Selesai fitting {v} ({pct}%)")

                        evaluasi = (
                            pd.concat(evaluasi_list, ignore_index=True).sort_values(["variabel", "RMSE"])
                            if evaluasi_list
                            else pd.DataFrame(columns=["variabel", "metode", "RMSE", "MAE", "MAPE_%"])
                        )
                        parameter = (
                            pd.concat(parameter_list, ignore_index=True)
                            if parameter_list
                            else pd.DataFrame(
                                columns=["variabel", "metode", "spesifikasi", "parameter", "nilai", "p_value"]
                            )
                        )

                    status_txt.text("Merakit skenario optimis, moderat, dan pesimis...")
                    skenario = rakit_skenario_dari_hasil(hasil_raw, float(z_val), arah)
                    progress_bar.progress(100, text="Proyeksi selesai.")
                    status_txt.empty()

                    st.session_state["hasil_proyeksi"] = {
                        "fit_sig": fit_sig,
                        "fit_key": fit_key,
                        "sig": makro_sig,
                        "hasil_raw": hasil_raw,
                        "evaluasi": evaluasi,
                        "skenario": skenario,
                        "parameter": parameter,
                        "source": "live",
                    }
                except Exception as e:
                    st.error(f"Gagal menjalankan proyeksi: {e}")

            hasil_state = st.session_state.get("hasil_proyeksi")
            if not hasil_state or hasil_state.get("skenario", pd.DataFrame()).empty:
                st.info("Klik **Jalankan Proyeksi** untuk menghitung backtest, skenario, dan matriks Markov.")
            else:
                if hasil_state.get("sig") != makro_sig:
                    if hasil_state.get("fit_sig") == fit_sig and "hasil_raw" in hasil_state:
                        st.info(
                            "ARAH atau Z berubah: klik **Jalankan Proyeksi** untuk merakit ulang skenario secara instan tanpa re-fit model."
                        )
                    else:
                        st.warning(
                            "Parameter atau data makro berubah sejak perhitungan terakhir. Klik **Jalankan Proyeksi** lagi untuk memperbarui."
                        )

                evaluasi = hasil_state.get("evaluasi", pd.DataFrame())
                skenario = hasil_state.get("skenario", pd.DataFrame())
                parameter = hasil_state.get("parameter", pd.DataFrame())

                st.subheader("Evaluasi Backtest (RMSE, MAE, MAPE_%)")
                if evaluasi.empty:
                    st.caption("Backtest dilewati atau tidak tersedia pada file precompute; memakai default mode.")
                else:
                    st.dataframe(evaluasi.round(3), width="stretch")

                st.subheader("Grafik Skenario Historis vs Proyeksi (Pilih Metode per Variabel)")
                daftar_metode = sorted(skenario["metode"].unique())
                fig_cols = st.columns(2)
                met_ref = {}
                for i, v in enumerate(data_makro.columns):
                    sub_ev = (
                        evaluasi[(evaluasi["variabel"] == v) & (evaluasi["metode"] != "NAIVE")]
                        if not evaluasi.empty
                        else pd.DataFrame()
                    )
                    if sub_ev.empty and not evaluasi.empty:
                        sub_ev = evaluasi[evaluasi["variabel"] == v]

                    met_default = pilihan.get(v)
                    if not met_default:
                        met_default = (
                            sub_ev.sort_values("RMSE")["metode"].iloc[0]
                            if not sub_ev.empty
                            else DEFAULT_MODE_METODE.get(v, fallback_default_mode)
                        )
                    if met_default not in daftar_metode:
                        met_default = (
                            DEFAULT_MODE_METODE.get(v, fallback_default_mode)
                            if DEFAULT_MODE_METODE.get(v, fallback_default_mode) in daftar_metode
                            else daftar_metode[0]
                        )
                    idx_def = daftar_metode.index(met_default)

                    with fig_cols[i % 2]:
                        met_grafik = st.selectbox(
                            f"Grafik {v}",
                            daftar_metode,
                            index=idx_def,
                            key=f"grafik_met_{v}",
                        )
                        met_ref[v] = met_grafik

                        s = skenario[(skenario["variabel"] == v) & (skenario["metode"] == met_grafik)]
                        fig = go.Figure()
                        fig.add_trace(
                            go.Scatter(
                                x=data_makro.index,
                                y=data_makro[v],
                                name="Historis",
                                line=dict(color="black"),
                            )
                        )
                        for col, warna in [("optimis", "green"), ("moderat", "blue"), ("pesimis", "red")]:
                            if col in s.columns:
                                fig.add_trace(
                                    go.Scatter(
                                        x=s["bulan"],
                                        y=s[col],
                                        name=col.capitalize(),
                                        line=dict(color=warna),
                                    )
                                )
                        fig.update_layout(
                            title=f"{v} ({met_grafik})",
                            height=300,
                            margin=dict(l=20, r=20, t=40, b=20),
                        )
                        st.plotly_chart(fig, width="stretch")

                st.subheader("Bagan Estimasi Parameter (Pilih Metode Forecast per Variabel)")
                if parameter.empty:
                    st.caption("Estimasi parameter tidak tersedia pada mode/file ini.")
                else:
                    daftar_metode_param = sorted(parameter["metode"].unique())
                    param_cols = st.columns(2)
                    met_param_ref = {}
                    for i, v in enumerate(data_makro.columns):
                        met_def_p = met_ref.get(v, daftar_metode_param[0])
                        idx_p = daftar_metode_param.index(met_def_p) if met_def_p in daftar_metode_param else 0

                        with param_cols[i % 2]:
                            met_p = st.selectbox(
                                f"Parameter {v}",
                                daftar_metode_param,
                                index=idx_p,
                                key=f"param_met_{v}",
                            )
                            met_param_ref[v] = met_p

                            sub_p = parameter[(parameter["variabel"] == v) & (parameter["metode"] == met_p)].copy()
                            if sub_p.empty:
                                st.caption(f"Tidak ada estimasi parameter untuk {v} ({met_p}).")
                            else:
                                spes = sub_p["spesifikasi"].iloc[0]
                                warna_bar = [
                                    "seagreen" if (pd.isna(p) or p < 0.05) else "indianred"
                                    for p in sub_p["p_value"]
                                ]
                                fig_p = go.Figure(
                                    data=[
                                        go.Bar(
                                            x=sub_p["parameter"],
                                            y=sub_p["nilai"],
                                            marker_color=warna_bar,
                                            text=sub_p["nilai"].round(4),
                                            textposition="auto",
                                        )
                                    ]
                                )
                                fig_p.update_layout(
                                    title=f"{v} — {met_p} ({spes})",
                                    xaxis_title="Parameter",
                                    yaxis_title="Estimasi Nilai",
                                    height=300,
                                    margin=dict(l=20, r=20, t=45, b=20),
                                )
                                st.plotly_chart(fig_p, width="stretch")
                                st.dataframe(
                                    sub_p[["parameter", "nilai", "p_value"]].round(4),
                                    width="stretch",
                                    hide_index=True,
                                )

                st.subheader("Tabel Proyeksi Skenario (Optimis, Moderat & Pesimis)")
                sk_tabel = skenario.copy()
                sk_tabel["bulan"] = pd.to_datetime(sk_tabel["bulan"]).dt.strftime("%Y-%m")
                sk_tabel["metode_aktif_grafik"] = sk_tabel["variabel"].map(met_ref)

                f_cols = st.columns(2)
                var_filter = f_cols[0].multiselect(
                    "Filter Variabel Tabel Proyeksi",
                    options=list(data_makro.columns),
                    default=list(data_makro.columns),
                    key="var_filter_proyeksi",
                )
                hanya_grafik = f_cols[1].checkbox(
                    "Tampilkan hanya metode yang dipilih di grafik",
                    value=True,
                    key="hanya_grafik_proyeksi",
                )

                sk_tampil = sk_tabel[sk_tabel["variabel"].isin(var_filter)].copy()
                if hanya_grafik:
                    sk_tampil = sk_tampil[sk_tampil["metode"] == sk_tampil["metode_aktif_grafik"]]

                sk_tampil = sk_tampil[["variabel", "metode", "bulan", "optimis", "moderat", "pesimis"]].sort_values(
                    ["variabel", "metode", "bulan"]
                )
                st.dataframe(sk_tampil.round(4), width="stretch")

                st.subheader("Proyeksi Skor SVD & Matriks Markov 4x4")
                sk_pilih = st.selectbox(
                    "Pilih Skenario Makro untuk Matriks Markov",
                    ["optimis", "moderat", "pesimis"],
                    index=1,
                )
                makro_fut = pd.DataFrame({
                    v: skenario[(skenario["variabel"] == v) & (skenario["metode"] == met_ref[v])]
                    .set_index("bulan")[sk_pilih]
                    for v in data_makro.columns
                })

                n = min(len(skor), len(data_makro))
                y_s = pd.Series(skor.values[-n:], index=data_makro.index[-n:])
                X_hist = data_makro.iloc[-n:].copy()
                if lag_skor > 0:
                    X_hist = X_hist.shift(lag_skor)
                    valid = X_hist.notna().all(axis=1)
                    X_hist, y_s = X_hist.loc[valid], y_s.loc[valid]
                ols_s = sm.OLS(y_s, sm.add_constant(X_hist, has_constant="add")).fit()

                X_fut = sm.add_constant(makro_fut[X_hist.columns], has_constant="add")
                skor_raw_fut = pd.Series(ols_s.predict(X_fut), index=makro_fut.index, name="skor_raw")
                skor_clip_fut = skor_raw_fut.clip(batas_bawah, batas_atas).rename("skor_clip")

                rows_mat = []
                for tgl, s_r, s_c in zip(makro_fut.index, skor_raw_fut, skor_clip_fut):
                    P = rekonstruksi(float(s_c), rata, v1)
                    blok = P.copy()
                    blok.insert(0, "bucket_asal", blok.index)
                    blok.insert(0, "skor_clip", float(s_c))
                    blok.insert(0, "skor_raw", float(s_r))
                    blok.insert(0, "skenario", sk_pilih)
                    blok.insert(0, "periode", tgl.strftime("%Y-%m"))
                    rows_mat.append(blok)
                df_proyeksi_matriks = pd.concat(rows_mat, ignore_index=True)

                st.dataframe(
                    pd.DataFrame({"skor_raw": skor_raw_fut, "skor_clip": skor_clip_fut}).round(4),
                    width="stretch",
                )
                bln_p = st.selectbox(
                    "Pilih Bulan Proyeksi Matriks 4x4",
                    list(makro_fut.index.strftime("%Y-%m")),
                )
                sub_m = df_proyeksi_matriks[df_proyeksi_matriks["periode"] == bln_p].set_index("bucket_asal")[BUCKET]
                st.dataframe(sub_m.round(4), width="stretch")

                excel_bytes = buat_excel_proyeksi(evaluasi, skenario, parameter, pilihan, df_proyeksi_matriks)
                st.download_button(
                    label="Download proyeksi_makro.xlsx",
                    data=excel_bytes,
                    file_name="proyeksi_makro.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
    # ---------------- TAB 6: CCI & KORELASI MAKRO ----------------
    with tab_cci:
        st.subheader("Credit Condition Index (CCI) & Korelasi Makroekonomi")
        cci_bulanan, df_loading = hitung_cci_dari_svd(X_svd, rata, v1, data_makro)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Variasi Komponen 1 (SVD)", f"{var_ratio:.2%}")
        c2.metric("Loading 3->D", f"{v1[LABEL.index('3->D')]:.4f}")
        c3.metric("Z_CCI Min / Max", f"{cci_bulanan['Z_CCI'].min():.3f} / {cci_bulanan['Z_CCI'].max():.3f}")
        c4.metric("Jumlah Observasi CCI", len(cci_bulanan))

        fig_cci = go.Figure()
        fig_cci.add_trace(
            go.Scatter(
                x=cci_bulanan["periode_tujuan"],
                y=cci_bulanan["Z_CCI"],
                mode="lines+markers",
                name="Z_CCI",
            )
        )
        fig_cci.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_cci.update_layout(
            title="Pergerakan Z_CCI Bulanan (Positif = Risiko Kredit Memburuk)",
            xaxis_title="Periode",
            yaxis_title="Z_CCI",
            height=340,
        )
        st.plotly_chart(fig_cci, use_container_width=True)

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            fig_load = px.bar(
                df_loading,
                x="loading",
                y="variabel",
                orientation="h",
                title="Loading SVD Komponen Pertama (v1)",
            )
            fig_load.update_layout(yaxis={"categoryorder": "total ascending"}, height=360)
            st.plotly_chart(fig_load, use_container_width=True)
        with col_r:
            st.caption("Data CCI Bulanan")
            st.dataframe(cci_bulanan.round(4), use_container_width=True, height=360)

        if data_makro is None:
            st.info("Upload `makrokonomi.xlsx` atau `makro_bulanan.xlsx` di sidebar untuk melihat korelasi CCI dengan makroekonomi.")
        else:
            gunakan_extra = st.checkbox(
                "Sertakan GDP_detrended & UNEMPLOYMENT_diff dalam uji korelasi",
                value=False,
                key="cci_extra_var",
            )
            df_analisis_cci, df_korelasi_cci, df_uji_makro, df_hasil_korelasi, df_hasil_lag = (
                analisis_korelasi_cci_makro(cci_bulanan, data_makro, gunakan_gdp_unemp=gunakan_extra)
            )

            with st.expander("Lihat Hasil Uji Stasioneritas (ADF & KPSS)"):
                st.dataframe(df_uji_makro.round(4), use_container_width=True)

            st.subheader("Korelasi Pearson & Spearman (`Z_CCI_diff` vs Makroekonomi)")
            st.dataframe(df_hasil_korelasi.round(4), use_container_width=True)

            st.subheader("Analisis Lag Makroekonomi (1–3 Bulan + Koreksi Holm)")
            if not df_hasil_lag.empty:
                piv_lag = df_hasil_lag.pivot(index="variabel", columns="lag_bulan", values="Pearson_r")
                fig_lag = px.imshow(
                    piv_lag,
                    text_auto=".3f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Heatmap Korelasi Pearson (Lag 1–3 Bulan)",
                )
                st.plotly_chart(fig_lag, use_container_width=True)
                st.dataframe(df_hasil_lag.sort_values("p_value_Holm").round(4), use_container_width=True)

            buf_cci = io.BytesIO()
            with pd.ExcelWriter(buf_cci, engine="openpyxl") as writer:
                df_analisis_cci.to_excel(writer, sheet_name="Data_CCI_Makro", index=False)
                df_korelasi_cci.to_excel(writer, sheet_name="Data_Korelasi", index=False)
                df_hasil_korelasi.to_excel(writer, sheet_name="Korelasi", index=False)
                df_hasil_lag.to_excel(writer, sheet_name="Analisis_Lag", index=False)
                df_uji_makro.to_excel(writer, sheet_name="Uji_Stasioneritas", index=False)
            buf_cci.seek(0)
            st.download_button(
                label="Download hasil_analisis_CCI.xlsx",
                data=buf_cci.getvalue(),
                file_name="hasil_analisis_CCI.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


if __name__ == "__main__":
    main()
