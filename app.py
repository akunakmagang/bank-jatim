import io
import itertools
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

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
            f"{n}={v
