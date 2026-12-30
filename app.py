import io
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Dashboard Bank Jatim - Proyeksi Makro", layout="wide")

METODE_MAKRO = ["ARIMA", "SARIMA", "ARIMAX", "SARIMAX", "LOGISTIK", "NAIVE"]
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


def _normalisasi_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return out


def _data_contoh() -> pd.DataFrame:
    idx = pd.date_range("2019-01-01", periods=84, freq="MS")
    rng = np.random.default_rng(42)
    cols = list(ARAH_DEFAULT.keys())
    data = {}
    for i, c in enumerate(cols):
        base = 100.0 + i * 10.0 + np.cumsum(rng.normal(0.2, 1.0, len(idx)))
        data[c] = base
    return pd.DataFrame(data, index=idx)


def muat_data_makro(uploaded_file) -> tuple[pd.DataFrame, str]:
    if uploaded_file is not None:
        raw = pd.read_excel(uploaded_file, sheet_name="Data_Bulanan", index_col=0)
        return _normalisasi_df(raw), f"Upload: {uploaded_file.name}"
    try:
        raw = pd.read_excel("makro_bulanan.xlsx", sheet_name="Data_Bulanan", index_col=0)
        return _normalisasi_df(raw), "Lokal: makro_bulanan.xlsx"
    except Exception:
        return _data_contoh(), "Fallback contoh (upload makro_bulanan.xlsx untuk data asli)"


def _cari_d(y: pd.Series, max_diff: int = 3):
    s = y.dropna().astype(float)
    D = 0
    if len(s) > 24:
        ac12 = s.diff().dropna().autocorr(12)
        D = int(pd.notna(ac12) and ac12 > 0.3)
    work = s.diff(12).dropna() if D else s
    d = 0
    while len(work) > 12 and adfuller(work, autolag="AIC")[1] >= 0.05 and (d + D) < max_diff:
        work = work.diff().dropna()
        d += 1
    return d, D


def _fit_sarimax(y, order, sorder=(0, 0, 0, 0), trend="n", X=None):
    return SARIMAX(
        y,
        exog=X,
        order=order,
        seasonal_order=sorder,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)


def _tuning(y: pd.Series, musiman: bool, max_p=2, max_q=2, max_sp=1, max_sq=1, max_diff=3):
    d, D = _cari_d(y, max_diff=max_diff)
    if not musiman:
        work, d, D = y.dropna().astype(float), 0, 0
        while len(work) > 12 and adfuller(work, autolag="AIC")[1] >= 0.05 and d < max_diff:
            work = work.diff().dropna()
            d += 1
    sp_range = range(max_sp + 1) if musiman else [0]
    sq_range = range(max_sq + 1) if musiman else [0]
    trends = ["n", "c"] if (d + D) <= 1 else ["n"]
    terbaik = None
    for p, q, P, Q, tr in itertools.product(range(max_p + 1), range(max_q + 1), sp_range, sq_range, trends):
        so = (P, D, Q, 12) if musiman else (0, 0, 0, 0)
        try:
            m = _fit_sarimax(y, (p, d, q), so, tr)
            score = m.aicc if np.isfinite(m.aicc) else m.aic
        except Exception:
            continue
        if np.isfinite(score) and (terbaik is None or score < terbaik[4]):
            terbaik = (m, (p, d, q), so, tr, score)
    return terbaik[:4] if terbaik is not None else None


def _model_univariat(train: pd.DataFrame, h: int, musiman: bool, cfg: dict):
    mu = train.mean()
    sd = train.std().replace(0, 1.0)
    z = (train - mu) / sd
    out = {}
    for v in train.columns:
        tuned = _tuning(
            z[v],
            musiman=musiman,
            max_p=cfg["max_p"],
            max_q=cfg["max_q"],
            max_sp=cfg["max_sp"],
            max_sq=cfg["max_sq"],
            max_diff=cfg["max_diff"],
        )
        if tuned is None:
            idx = pd.date_range(train.index[-1], periods=h + 1, freq="MS")[1:]
            out[v] = dict(
                model=None,
                order=(0, 0, 0),
                sorder=(0, 0, 0, 0),
                trend="n",
                mean=pd.Series(np.repeat(z[v].iloc[-1], h), index=idx),
                se=pd.Series(np.repeat(1.0, h), index=idx),
            )
            continue
        m, order, so, tr = tuned
        f = m.get_forecast(h)
        out[v] = dict(model=m, order=order, sorder=so, trend=tr, mean=f.predicted_mean, se=f.se_mean)
    return z, mu, sd, out


def _model_eksogen(z: pd.DataFrame, uni: dict, h: int):
    out = {}
    for v in z.columns:
        u = uni[v]
        terbaik = None
        for x in z.columns.drop(v):
            Xl = z[[x]].shift(1).iloc[1:]
            try:
                m = _fit_sarimax(z[v].iloc[1:], u["order"], u["sorder"], u["trend"], Xl)
                score = m.aicc if np.isfinite(m.aicc) else m.aic
            except Exception:
                continue
            if np.isfinite(score) and (terbaik is None or score < terbaik[0]):
                terbaik = (score, m, x)
        if terbaik is None:
            out[v] = dict(u, x="-")
            continue
        _, m, x = terbaik
        masa_depan = np.r_[z[x].iloc[-1], uni[x]["mean"].values[: max(h - 1, 0)]][:h].reshape(-1, 1)
        f = m.get_forecast(h, exog=masa_depan)
        out[v] = dict(model=m, order=u["order"], sorder=u["sorder"], trend=u["trend"], x=x, mean=f.predicted_mean, se=f.se_mean)
    return out


def _logistik(y: pd.Series, h: int):
    dy = y.diff().dropna()
    naik = (dy > 0).astype(int)
    skala = float(dy.std()) if float(dy.std()) > 0 else 1.0
    terbaik = None
    for L, C in itertools.product([1, 2, 3, 6, 12], [0.01, 0.1, 1, 10]):
        if len(dy) <= 12 + L:
            continue
        X = pd.concat([dy.shift(i) / skala for i in range(1, L + 1)], axis=1).iloc[12:].values
        t = naik.iloc[12:].values
        skor = []
        for a, b in TimeSeriesSplit(n_splits=min(4, max(2, len(X) // 10))).split(X):
            if len(set(t[a])) < 2 or len(set(t[b])) < 1:
                continue
            m = LogisticRegression(C=C, max_iter=1000).fit(X[a], t[a])
            proba = m.predict_proba(X[b])
            p1 = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(b))
            skor.append(log_loss(t[b], p1, labels=[0, 1]))
        if skor:
            mean_ll = float(np.mean(skor))
            if terbaik is None or mean_ll < terbaik[0]:
                m_full = LogisticRegression(C=C, max_iter=1000).fit(X, t)
                terbaik = (mean_ll, L, C, m_full)
    idx = pd.date_range(y.index[-1], periods=h + 1, freq="MS")[1:]
    if terbaik is None:
        return dict(
            mean=pd.Series(np.repeat(y.iloc[-1], h), index=idx),
            se=pd.Series(skala * np.sqrt(np.arange(1, h + 1)), index=idx),
            lag=1,
            C=1.0,
            intercept=0.0,
            koef=np.array([0.0]),
        )
    _, L, C, m = terbaik
    up = float(dy[dy > 0].mean()) if (dy > 0).any() else 0.0
    down = float(dy[dy <= 0].mean()) if (dy <= 0).any() else 0.0
    hist, level, hasil = list(dy.values), float(y.iloc[-1]), []
    for _ in range(h):
        feat = np.array([hist[-i] / skala for i in range(1, L + 1)]).reshape(1, -1)
        proba = m.predict_proba(feat)[0]
        p = float(proba[1]) if len(proba) > 1 else float(m.classes_[0] == 1)
        step = p * up + (1.0 - p) * down
        hist.append(step)
        level += step
        hasil.append(level)
    return dict(
        mean=pd.Series(hasil, index=idx),
        se=pd.Series(skala * np.sqrt(np.arange(1, h + 1)), index=idx),
        lag=L,
        C=C,
        intercept=float(m.intercept_[0]),
        koef=m.coef_[0],
    )


def _semua_metode(train: pd.DataFrame, h: int, cfg: dict):
    hasil, detail = {}, {}
    for nama, namax, musiman in [("ARIMA", "ARIMAX", False), ("SARIMA", "SARIMAX", True)]:
        z, mu, sd, uni = _model_univariat(train, h, musiman, cfg)
        for label, obj in [(nama, uni), (namax, _model_eksogen(z, uni, h))]:
            detail[label] = obj
            hasil[label] = {v: (obj[v]["mean"] * sd[v] + mu[v], obj[v]["se"] * sd[v]) for v in train.columns}
    detail["LOGISTIK"] = {v: _logistik(train[v], h) for v in train.columns}
    hasil["LOGISTIK"] = {v: (d["mean"], d["se"]) for v, d in detail["LOGISTIK"].items()}
    idx = pd.date_range(train.index[-1], periods=h + 1, freq="MS")[1:]
    hasil["NAIVE"] = {
        v: (
            pd.Series(np.repeat(train[v].iloc[-1], h), index=idx),
            pd.Series(
                (float(train[v].diff().std()) if pd.notna(train[v].diff().std()) else 1.0)
                * np.sqrt(np.arange(1, h + 1)),
                index=idx,
            ),
        )
        for v in train.columns
    }
    return hasil, detail


def jalankan_makro(data: pd.DataFrame, horizon: int, uji: int, z_val: float, arah: dict, cfg: dict):
    uji_eff = min(uji, max(1, len(data) // 4))
    h_uji, detail_uji = _semua_metode(data.iloc[:-uji_eff], uji_eff, cfg)
    aktual = data.iloc[-uji_eff:]

    baris_eval = []
    for met, isi in h_uji.items():
        for v, (f, _) in isi.items():
            y_true = aktual[v].values.astype(float)
            y_pred = f.values.astype(float)
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            mae = float(mean_absolute_error(y_true, y_pred))
            mask = y_true != 0
            mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if mask.any() else np.nan
            baris_eval.append((v, met, rmse, mae, mape))

    evaluasi = pd.DataFrame(baris_eval, columns=["variabel", "metode", "RMSE", "MAE", "MAPE_%"]).sort_values(["variabel", "RMSE"])

    hasil, detail = _semua_metode(data, horizon, cfg)
    skenario_rows, param_rows = [], []
    for met, isi in hasil.items():
        for v, (f, se) in isi.items():
            sgn = arah.get(v, -1)
            for t, m, s in zip(f.index, f.values, se.values):
                skenario_rows.append((v, met, pd.Timestamp(t), m + sgn * z_val * s, m, m - sgn * z_val * s))

    for met, isi in detail.items():
        for v, d in isi.items():
            if met == "LOGISTIK":
                info = f"lag={d['lag']}, C={d['C']}"
                prm = [("intercept", d["intercept"], np.nan)] + [(f"d_lag{i+1}", k, np.nan) for i, k in enumerate(d["koef"])]
            elif met == "NAIVE" or d.get("model") is None:
                info = "y(t+h) = y(t)"
                prm = []
            else:
                info = f"order={d['order']}, seasonal={d['sorder']}, trend={d['trend']}"
                if d.get("x") and d["x"] != "-":
                    info += f", X={d['x']} (lag 1)"
                m = d["model"]
                prm = list(zip(m.params.index, m.params.values, m.pvalues.values))
            for n, k, p in prm:
                param_rows.append((v, met, info, n, float(k), float(p) if pd.notna(p) else np.nan))

    skenario = pd.DataFrame(skenario_rows, columns=["variabel", "metode", "bulan", "optimis", "moderat", "pesimis"])
    parameter = pd.DataFrame(param_rows, columns=["variabel", "metode", "spesifikasi", "parameter", "nilai", "p_value"])
    terpilih = {
        v: evaluasi[(evaluasi["variabel"] == v) & (evaluasi["metode"] != "NAIVE")].sort_values("RMSE")["metode"].iloc[0]
        for v in data.columns
    }
    return evaluasi, skenario, parameter, terpilih


def build_excel_bytes(evaluasi: pd.DataFrame, parameter: pd.DataFrame, skenario: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl", datetime_format="yyyy-mm") as w:
        evaluasi.to_excel(w, sheet_name="Evaluasi", index=False)
        parameter.to_excel(w, sheet_name="Parameter", index=False)
        skenario.to_excel(w, sheet_name="Skenario", index=False)
    buf.seek(0)
    return buf.getvalue()


def main():
    st.title("Dashboard Bank Jatim — Proyeksi Makroekonomi")

    uploaded = st.file_uploader("Upload makro_bulanan.xlsx (sheet Data_Bulanan)", type=["xlsx"])
    data, sumber = muat_data_makro(uploaded)
    st.caption(f"Sumber data aktif: {sumber} | Periode: {data.index.min().strftime('%Y-%m')} s.d. {data.index.max().strftime('%Y-%m')} | Kolom: {len(data.columns)}")

    c1, c2, c3, c4 = st.columns(4)
    horizon = c1.number_input("Horizon (bulan)", min_value=1, max_value=36, value=12)
    uji = c2.number_input("Backtest (bulan)", min_value=3, max_value=24, value=12)
    z_val = c3.number_input("Z skenario (P10/P90)", min_value=0.5, max_value=3.0, value=1.2816, step=0.05)
    max_p = c4.selectbox("Max p/q SARIMAX", [1, 2], index=0)

    if st.button("Jalankan Proyeksi 6 Model", type="primary"):
        arah_cfg = {v: ARAH_DEFAULT.get(v, -1) for v in data.columns}
        cfg = dict(max_p=int(max_p), max_q=int(max_p), max_sp=1, max_sq=1, max_diff=3)
        with st.spinner("Menghitung evaluasi & proyeksi 6 model..."):
            st.session_state["makro_hasil"] = jalankan_makro(data, int(horizon), int(uji), float(z_val), arah_cfg, cfg)

    st.markdown("#### Korelasi Level vs Perubahan Bulanan")
    fig_corr, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, mat, title in zip(
        axes,
        [data.corr(), data.diff().dropna().corr()],
        ["Korelasi nilai asli (level)", "Korelasi perubahan bulanan"],
    ):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(mat.columns)), mat.columns)
        ax.set_title(title)
    fig_corr.colorbar(im, ax=axes, shrink=0.8)
    st.pyplot(fig_corr)
    plt.close(fig_corr)

    if "makro_hasil" not in st.session_state:
        st.info("Klik **Jalankan Proyeksi 6 Model** untuk menghitung evaluasi RMSE/MAE/MAPE_% dan skenario.")
        return

    evaluasi, skenario, parameter, terpilih = st.session_state["makro_hasil"]

    st.markdown("#### Evaluasi Backtest (RMSE, MAE, MAPE_%)")
    st.dataframe(evaluasi.round(3), use_container_width=True)

    st.markdown("#### Grafik Skenario Historis + Proyeksi")
    var_pilih = st.selectbox("Pilih variabel", list(data.columns))
    met_default = terpilih[var_pilih]
    met_pilih = st.selectbox("Metode proyeksi", METODE_MAKRO, index=METODE_MAKRO.index(met_default))

    s_var = skenario[(skenario["variabel"] == var_pilih) & (skenario["metode"] == met_pilih)].sort_values("bulan")
    fig_sc, ax_sc = plt.subplots(figsize=(11, 4.2))
    ax_sc.plot(data.index, data[var_pilih], color="black", label="Historis")
    for kol, warna in [("optimis", "green"), ("moderat", "blue"), ("pesimis", "red")]:
        ax_sc.plot(s_var["bulan"], s_var[kol], color=warna, label=kol.capitalize())
    ax_sc.set_title(f"{var_pilih} ({met_pilih})")
    ax_sc.legend()
    st.pyplot(fig_sc)
    plt.close(fig_sc)

    st.markdown("#### Ringkasan Parameter")
    st.dataframe(
        parameter[(parameter["variabel"] == var_pilih) & (parameter["metode"] == met_pilih)].round(4),
        use_container_width=True,
    )

    st.download_button(
        "Unduh proyeksi_makro.xlsx",
        data=build_excel_bytes(evaluasi, parameter, skenario),
        file_name="proyeksi_makro.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


try:
    main()
except Exception as err:
    st.error("Terjadi error saat menjalankan aplikasi:")
    st.exception(err)
