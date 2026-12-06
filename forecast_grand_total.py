#!/usr/bin/env python3
"""
forecast_grand_total.py
=======================

Data analysis and forecasting of Pakistan's four-wheeler sales ("Grand Total" on the
Summary sheet of Data_Table_Forecast.xlsx) for fiscal years 2026-27 to 2030-31.

What it does
------------
1. Reads the actual years from the "Model Data" sheet (FY2007-08 to FY2025-26).
2. Exploratory analysis: descriptive statistics and correlations of annual sales
   growth with the macro series.
3. Driver regressions (OLS with HC1 robust standard errors): a growth regression and
   an error-correction model (ECM) in which sales revert toward a level set by GDP
   growth and inflation. A CPI-basket dummy tests the 2016-17 CPI rebasing break.
4. Seven forecasting models, compared in a rolling-origin (expanding-window) backtest
   at horizons 1-3 years:
     Naive, Drift, Mean, AR(1), SES, Damped Holt (univariate)
     ECM-macro (drivers held at their last value inside the backtest, so the test is
     ex-ante; for the final forecast the drivers follow IMF WEO projections).
5. Final forecast = inverse-MSE weighted combination of all seven models, with weights
   from the backtest. Prediction intervals come from the combination's own backtest
   errors (log scale, normal approximation, widened with sqrt(h) beyond h = 3).
6. Writes results back into the workbook WITHOUT openpyxl (which would drop the
   workbook's images and text boxes): forecasts in Summary!U25:Y25, 80% interval in
   rows 26-27, and a full "Forecast" sheet. Also writes figures, CSV files and LaTeX
   tables for the paper.

Requirements: Python 3.9+, numpy, scipy, pandas, matplotlib (no statsmodels needed).

Usage
-----
    python forecast_grand_total.py                      # reads and updates Data_Table_Forecast_with_forecast.xlsx
    python forecast_grand_total.py --workbook my.xlsx --out my_forecast.xlsx --outdir forecast_outputs

The workbook must have cached values (save it once in Excel after editing).
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from scipy import optimize, stats

# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------
HORIZON = 5                      # FY2026-27 .. FY2030-31
MIN_TRAIN = 9                    # first backtest origin uses FY2007-08..FY2015-16
BACKTEST_H = 3                   # horizons evaluated in the backtest
FORECAST_COLS = list("UVWXY")    # Summary columns for 2026-27 .. 2030-31

# External scenario inputs for the ECM (fiscal years ending June).
# Source: IMF World Economic Outlook via IMF DataMapper, series NGDP_RPCH (real GDP
# growth, %) and PCPIPCH (average CPI inflation, %), Pakistan, accessed Dec 2026.
IMF_SCENARIO = {
    2027: {"GDP_Growth_pct": 3.5, "Inflation_pct": 9.9},
    2028: {"GDP_Growth_pct": 4.3, "Inflation_pct": 7.0},
    2029: {"GDP_Growth_pct": 4.5, "Inflation_pct": 6.5},
    2030: {"GDP_Growth_pct": 4.5, "Inflation_pct": 6.5},
    2031: {"GDP_Growth_pct": 4.5, "Inflation_pct": 6.5},
}
ECM_DRIVERS = ["GDP_Growth_pct", "Inflation_pct"]

MODEL_ORDER = ["Naive", "Drift", "Mean", "AR(1)", "SES", "Damped Holt", "ECM-macro"]
EXPOST = "ECM (ex-post drivers)"


# ----------------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------------
@dataclass
class OLSResult:
    names: list
    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    r2: float
    adj_r2: float
    sigma: float
    n: int
    resid: np.ndarray

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.coef, "se_hc1": self.se, "t": self.t, "p": self.p},
                            index=self.names)


def ols(y: np.ndarray, X: np.ndarray, names: list, add_const: bool = True) -> OLSResult:
    """OLS with HC1 heteroskedasticity-robust standard errors."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
        names = ["const"] + list(names)
    n, k = X.shape
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    xtx_inv = np.linalg.inv(X.T @ X)
    V = xtx_inv @ (X.T * e ** 2) @ X @ xtx_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / tss
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    return OLSResult(names, b, se, t, p, r2, adj, float(np.sqrt(e @ e / (n - k))), n, e)


# ----------------------------------------------------------------------------------
# Forecasting models (all work on y = log(units); return log forecasts for h=1..H)
# ----------------------------------------------------------------------------------
def f_naive(y, H, **_):
    return np.repeat(y[-1], H)


def f_drift(y, H, **_):
    d = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + d * np.arange(1, H + 1)


def f_mean(y, H, **_):
    return np.repeat(y.mean(), H)


def f_ar1(y, H, **_):
    r = ols(y[1:], y[:-1], ["ylag"])
    c, phi = r.coef
    out, last = [], y[-1]
    for _ in range(H):
        last = c + phi * last
        out.append(last)
    return np.array(out)


def _ses_sse(a, y):
    lvl, sse = y[0], 0.0
    for v in y[1:]:
        sse += (v - lvl) ** 2
        lvl = a * v + (1 - a) * lvl
    return sse, lvl


def f_ses(y, H, **_):
    res = optimize.minimize_scalar(lambda a: _ses_sse(a, y)[0], bounds=(0.01, 1.0), method="bounded")
    _, lvl = _ses_sse(res.x, y)
    return np.repeat(lvl, H)


def _holt_run(params, y):
    a, b, phi = params
    lvl, tr = y[0], y[1] - y[0]
    sse = 0.0
    for v in y[1:]:
        fc = lvl + phi * tr
        sse += (v - fc) ** 2
        new_lvl = a * v + (1 - a) * (lvl + phi * tr)
        tr = b * (new_lvl - lvl) + (1 - b) * phi * tr
        lvl = new_lvl
    return sse, lvl, tr


def f_holt_damped(y, H, **_):
    best = None
    for start in ([0.5, 0.1, 0.9], [0.9, 0.05, 0.85], [0.3, 0.3, 0.95]):
        r = optimize.minimize(lambda p: _holt_run(p, y)[0], start,
                              bounds=[(0.01, 1.0), (0.01, 1.0), (0.80, 0.98)], method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    a, b, phi = best.x
    _, lvl, tr = _holt_run(best.x, y)
    damp = np.cumsum(phi ** np.arange(1, H + 1))
    return lvl + damp * tr


def fit_ecm(y, X):
    """dy_t = c + b'x_t + lam*y_{t-1}.  X rows aligned with y (same length)."""
    dy = np.diff(y)
    reg = np.column_stack([X[1:], y[:-1]])
    return ols(dy, reg, ECM_DRIVERS + ["y_lag"])


def f_ecm(y, H, X=None, X_future=None, **_):
    """ECM forecast. X_future: (H, k) driver path; if None, drivers held at last value."""
    r = fit_ecm(y, X)
    c, betas, lam = r.coef[0], r.coef[1:-1], r.coef[-1]
    path = np.repeat(X[-1:], H, axis=0) if X_future is None else X_future
    out, last = [], y[-1]
    for h in range(H):
        last = last + c + path[h] @ betas + lam * last
        out.append(last)
    return np.array(out)


MODELS = {
    "Naive": f_naive, "Drift": f_drift, "Mean": f_mean, "AR(1)": f_ar1,
    "SES": f_ses, "Damped Holt": f_holt_damped, "ECM-macro": f_ecm,
}


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Model Data")
    df = df[df["Is_Forecast"] == 0].dropna(subset=["Units_Sold"]).reset_index(drop=True)
    if df["Units_Sold"].isna().any() or len(df) < MIN_TRAIN + BACKTEST_H:
        raise SystemExit("Model Data has missing values - open and save the workbook in Excel first.")
    return df


# ----------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------
def exploratory(df: pd.DataFrame) -> dict:
    units = df["Units_Sold"].to_numpy(float)
    dy = np.diff(np.log(units)) * 100
    growth = pd.DataFrame({
        "Sales growth (log %)": dy,
        "GDP growth": df["GDP_Growth_pct"].to_numpy()[1:],
        "Inflation": df["Inflation_pct"].to_numpy()[1:],
        "Policy rate change": np.diff(df["Policy_Rate_TargetEq_pct"].to_numpy()),
        "Real policy rate": df["Real_Policy_Rate_pct"].to_numpy()[1:],
        "PKR depreciation": np.diff(np.log(df["Exchange_Rate_PKR_USD"].to_numpy())) * 100,
        "CPI-basket dummy": df["D_CPI_2015_16_Basket"].to_numpy()[1:],
    })
    corr = []
    for c in growth.columns[1:]:
        r, p = stats.pearsonr(growth.iloc[:, 0], growth[c])
        corr.append({"variable": c, "r": r, "p": p})
    i_min, i_max = int(units.argmin()), int(units.argmax())
    return {
        "n_years": len(df),
        "first_year": df["Fiscal_Year"].iloc[0], "last_year": df["Fiscal_Year"].iloc[-1],
        "mean_units": units.mean(), "sd_units": units.std(ddof=1),
        "min_units": units.min(), "min_year": df["Fiscal_Year"].iloc[i_min],
        "max_units": units.max(), "max_year": df["Fiscal_Year"].iloc[i_max],
        "last_units": units[-1],
        "cagr_pct": ((units[-1] / units[0]) ** (1 / (len(units) - 1)) - 1) * 100,
        "growth_mean": dy.mean(), "growth_sd": dy.std(ddof=1),
        "growth_ac1": np.corrcoef(dy[1:], dy[:-1])[0, 1],
        "level_ac1": np.corrcoef(np.log(units)[1:], np.log(units)[:-1])[0, 1],
        "n_declines": int((dy < 0).sum()),
        "corr": pd.DataFrame(corr),
        "growth_table": growth,
    }


def driver_regressions(df: pd.DataFrame) -> dict:
    y = np.log(df["Units_Sold"].to_numpy(float))
    dy = np.diff(y) * 100
    g = df["GDP_Growth_pct"].to_numpy()[1:]
    dr = np.diff(df["Policy_Rate_TargetEq_pct"].to_numpy())
    D = df["D_CPI_2015_16_Basket"].to_numpy()[1:]
    X = df[ECM_DRIVERS].to_numpy(float)
    m1 = ols(dy, np.column_stack([g, dr]), ["GDP growth", "Policy rate change"])
    m2 = ols(dy, np.column_stack([g, dr, D]), ["GDP growth", "Policy rate change", "CPI-basket dummy"])
    ecm = fit_ecm(y, X)
    ecm_d = ols(np.diff(y), np.column_stack([X[1:], y[:-1], D]), ECM_DRIVERS + ["y_lag", "CPI-basket dummy"])
    # Long-run (equilibrium) effects implied by the ECM: -beta/lambda
    lam = ecm.coef[-1]
    long_run = {nm: -b / lam for nm, b in zip(ECM_DRIVERS, ecm.coef[1:-1])}
    # Durbin-Watson and Jarque-Bera on ECM residuals
    e = ecm.resid
    dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
    jb = stats.jarque_bera(e)
    return {"growth": m1, "growth_dummy": m2, "ecm": ecm, "ecm_dummy": ecm_d,
            "ecm_long_run": long_run, "ecm_half_life": float(np.log(0.5) / np.log(1 + lam)) if -1 < lam < 0 else float("nan"),
            "ecm_dw": dw, "ecm_jb_p": float(jb.pvalue)}


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling-origin, expanding window. Returns one row per (origin, h, model)."""
    y = np.log(df["Units_Sold"].to_numpy(float))
    X = df[ECM_DRIVERS].to_numpy(float)
    years = df["Fiscal_Year"].tolist()
    rows = []
    for end in range(MIN_TRAIN, len(y)):            # training = y[:end]
        H = min(BACKTEST_H, len(y) - end)
        for m in MODEL_ORDER:
            fc = MODELS[m](y[:end], H, X=X[:end], X_future=None)
            for h in range(1, H + 1):
                rows.append({"origin": years[end - 1], "target": years[end + h - 1], "h": h, "model": m,
                             "forecast_log": fc[h - 1], "actual_log": y[end + h - 1]})
        # Conditional (ex-post) check: ECM given the drivers that actually happened.
        # Reported for information only; never used in the combination.
        fc = f_ecm(y[:end], H, X=X[:end], X_future=X[end:end + H])
        for h in range(1, H + 1):
            rows.append({"origin": years[end - 1], "target": years[end + h - 1], "h": h, "model": EXPOST,
                         "forecast_log": fc[h - 1], "actual_log": y[end + h - 1]})
    bt = pd.DataFrame(rows)
    bt["err_log"] = bt["actual_log"] - bt["forecast_log"]
    bt["forecast"] = np.exp(bt["forecast_log"])
    bt["actual"] = np.exp(bt["actual_log"])
    bt["ape"] = np.abs(bt["actual"] - bt["forecast"]) / bt["actual"] * 100
    return bt


def add_realtime_combination(bt: pd.DataFrame) -> pd.DataFrame:
    """Combination whose weights at each origin use only errors from earlier origins."""
    origins = list(dict.fromkeys(bt["origin"]))
    comb_rows = []
    for k, org in enumerate(origins):
        past = bt[(bt["origin"].isin(origins[:k])) & (bt["model"].isin(MODEL_ORDER))]
        # only errors whose target year is already observed at this origin
        past = past[past["target"].map(lambda t: origins.index(t) if t in origins else 10 ** 6) <= k]
        w = weights_from(past)
        cur = bt[(bt["origin"] == org) & (bt["model"].isin(MODEL_ORDER))]
        for (h, tgt), grp in cur.groupby(["h", "target"]):
            fl = sum(w[m] * grp.loc[grp["model"] == m, "forecast_log"].iloc[0] for m in MODEL_ORDER)
            a = grp["actual_log"].iloc[0]
            comb_rows.append({"origin": org, "target": tgt, "h": h, "model": "Combination",
                              "forecast_log": fl, "actual_log": a})
    cb = pd.DataFrame(comb_rows)
    cb["err_log"] = cb["actual_log"] - cb["forecast_log"]
    cb["forecast"] = np.exp(cb["forecast_log"])
    cb["actual"] = np.exp(cb["actual_log"])
    cb["ape"] = np.abs(cb["actual"] - cb["forecast"]) / cb["actual"] * 100
    return pd.concat([bt, cb], ignore_index=True)


def weights_from(errs: pd.DataFrame) -> dict:
    if errs.empty:
        return {m: 1 / len(MODEL_ORDER) for m in MODEL_ORDER}
    mse = errs.groupby("model")["err_log"].apply(lambda e: np.mean(e ** 2))
    inv = {m: 1 / mse.get(m, mse.max()) for m in MODEL_ORDER}
    s = sum(inv.values())
    return {m: v / s for m, v in inv.items()}


def accuracy(bt: pd.DataFrame) -> pd.DataFrame:
    naive = bt[bt["model"] == "Naive"].set_index(["origin", "h"])["err_log"]
    out = []
    for m in MODEL_ORDER + [EXPOST, "Combination"]:
        sub = bt[bt["model"] == m]
        row = {"model": m}
        for h in (1, 2, 3):
            s = sub[sub["h"] == h]
            row[f"MAPE_h{h}"] = s["ape"].mean()
        row["RMSE_log_h1"] = np.sqrt(np.mean(sub.loc[sub["h"] == 1, "err_log"] ** 2))
        row["RMSE_units_h1"] = np.sqrt(np.mean((sub.loc[sub["h"] == 1, "actual"] - sub.loc[sub["h"] == 1, "forecast"]) ** 2))
        s_all = sub.set_index(["origin", "h"])["err_log"]
        common = s_all.index.intersection(naive.index)
        row["Theil_U"] = np.sqrt(np.mean(s_all[common] ** 2)) / np.sqrt(np.mean(naive[common] ** 2))
        row["n_h1"] = int((sub["h"] == 1).sum())
        out.append(row)
    return pd.DataFrame(out)


def final_forecast(df: pd.DataFrame, bt: pd.DataFrame) -> dict:
    y = np.log(df["Units_Sold"].to_numpy(float))
    X = df[ECM_DRIVERS].to_numpy(float)
    last_fy_end = int(df["FY_End_Year"].iloc[-1])
    fut_years = [last_fy_end + h for h in range(1, HORIZON + 1)]
    X_future = np.array([[IMF_SCENARIO[yr][d] for d in ECM_DRIVERS] for yr in fut_years])
    w = weights_from(bt[bt["model"].isin(MODEL_ORDER)])
    paths = {m: MODELS[m](y, HORIZON, X=X, X_future=X_future if m == "ECM-macro" else None)
             for m in MODEL_ORDER}
    comb = sum(w[m] * paths[m] for m in MODEL_ORDER)
    # Interval width from the real-time combination's backtest errors
    ce = bt[bt["model"] == "Combination"]
    sig = {h: float(np.sqrt(np.mean(ce.loc[ce["h"] == h, "err_log"] ** 2))) for h in (1, 2, 3)}
    sig_h = np.array([sig[min(h, 3)] * (np.sqrt(h / 3) if h > 3 else 1.0) for h in range(1, HORIZON + 1)])
    sig_h = np.maximum.accumulate(sig_h)   # uncertainty may not shrink with the horizon
    z80, z95 = stats.norm.ppf(0.90), stats.norm.ppf(0.975)
    labels = [f"{yr - 1}-{str(yr)[2:]}" for yr in fut_years]
    tab = pd.DataFrame({
        "Fiscal_Year": labels,
        "Forecast": np.exp(comb),
        "Lo80": np.exp(comb - z80 * sig_h), "Hi80": np.exp(comb + z80 * sig_h),
        "Lo95": np.exp(comb - z95 * sig_h), "Hi95": np.exp(comb + z95 * sig_h),
        **{m: np.exp(paths[m]) for m in MODEL_ORDER},
        "IMF_GDP_growth": X_future[:, 0], "IMF_inflation": X_future[:, 1],
    })
    return {"table": tab, "weights": w, "sigma_log": sig_h.tolist()}


# ----------------------------------------------------------------------------------
# Figures and LaTeX tables
# ----------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#222222", "#8a8a8a"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def make_figures(df, fc, bt, outdir: Path):
    plt = _style()
    yrs = df["FY_End_Year"].to_numpy()
    units = df["Units_Sold"].to_numpy() / 1000
    t = fc["table"]
    fy = np.arange(yrs[-1] + 1, yrs[-1] + 1 + HORIZON)

    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.fill_between(np.r_[yrs[-1], fy], np.r_[units[-1], t["Lo95"] / 1000], np.r_[units[-1], t["Hi95"] / 1000],
                    color=BLUE, alpha=0.12, lw=0, label="95% interval")
    ax.fill_between(np.r_[yrs[-1], fy], np.r_[units[-1], t["Lo80"] / 1000], np.r_[units[-1], t["Hi80"] / 1000],
                    color=BLUE, alpha=0.25, lw=0, label="80% interval")
    ax.plot(yrs, units, color=INK, marker="o", ms=3, label="Actual")
    ax.plot(np.r_[yrs[-1], fy], np.r_[units[-1], t["Forecast"] / 1000], color=BLUE, marker="s", ms=3,
            label="Combination forecast")
    ax.plot(np.r_[yrs[-1], fy], np.r_[units[-1], t["ECM-macro"] / 1000], color=ORANGE, ls="--", marker="^",
            ms=3, label="ECM-macro (IMF path)")
    ax.axvline(yrs[-1] + 0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("Fiscal year ending June")
    ax.set_ylabel("Units sold (thousands)")
    ax.set_xticks(np.arange(2008, fy[-1] + 1, 3))
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.6, columnspacing=0.8,
              borderaxespad=0.2)
    fig.savefig(outdir / "fig_forecast.pdf"); fig.savefig(outdir / "fig_forecast.png")
    plt.close(fig)

    one = bt[bt["h"] == 1]
    tg = one[one["model"] == "Naive"]["target"].tolist()
    x = np.array([int(s[:4]) + 1 for s in tg])
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    ax.plot(x, one[one["model"] == "Naive"]["actual"] / 1000, color=INK, marker="o", ms=3, label="Actual")
    for m, col, ls, mk in [("Combination", BLUE, "-", "s"), (EXPOST, ORANGE, "--", "^"), ("Naive", AQUA, ":", "D")]:
        s = one[one["model"] == m]
        ax.plot(x, s["forecast"] / 1000, color=col, ls=ls, marker=mk, ms=3, label=m)
    ax.set_xlabel("Target fiscal year (ending June)")
    ax.set_ylabel("Units (thousands)")
    ax.set_xticks(x[::2])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.6, columnspacing=0.8,
              borderaxespad=0.2)
    fig.savefig(outdir / "fig_backtest.pdf"); fig.savefig(outdir / "fig_backtest.png")
    plt.close(fig)


def _p_stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def latex_tables(eda, reg, acc, fc, outdir: Path):
    tex = {}
    # Table: correlations
    lines = [r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Variable & $r$ & $p$ \\", r"\midrule"]
    for _, r in eda["corr"].iterrows():
        ptxt = "$<$0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
        lines.append(f"{r['variable']} & ${r['r']:+.2f}$ & {ptxt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex["tab_corr"] = "\n".join(lines)
    # Table: regressions (growth model and ECM)
    g, e = reg["growth"], reg["ecm"]
    rows = [("Constant", g, "const", e, "const"),
            ("GDP growth $g_t$", g, "GDP growth", e, "GDP_Growth_pct"),
            ("Policy-rate change $\\Delta i_t$", g, "Policy rate change", None, None),
            ("Inflation $\\pi_t$", None, None, e, "Inflation_pct"),
            ("$\\ln S_{t-1}$ ($\\lambda$)", None, None, e, "y_lag")]
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r" & (1) $100\,\Delta\ln S_t$ & (2) $\Delta\ln S_t$ (ECM) \\", r"\midrule"]
    for lab, m1, k1, m2, k2 in rows:
        cells = []
        for m, k, scale in ((m1, k1, 1), (m2, k2, 1)):
            if m is None:
                cells.append("--")
            else:
                i = m.names.index(k)
                cells.append(f"${m.coef[i]:.3f}$" + (f"$^{{{_p_stars(m.p[i])}}}$" if _p_stars(m.p[i]) else "") + f" ({m.se[i]:.3f})")
        lines.append(f"{lab} & {cells[0]} & {cells[1]} \\\\")
    lines += [r"\midrule",
              f"$R^2$ / adj. $R^2$ & {g.r2:.2f} / {g.adj_r2:.2f} & {e.r2:.2f} / {e.adj_r2:.2f} \\\\",
              f"$n$ & {g.n} & {e.n} \\\\", r"\bottomrule", r"\end{tabular}"]
    tex["tab_reg"] = "\n".join(lines)
    # Table: backtest accuracy
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Model & \multicolumn{3}{c}{MAPE (\%)} & Theil & Weight \\",
             r"\cmidrule(lr){2-4}", r" & $h{=}1$ & $h{=}2$ & $h{=}3$ & $U$ & \\", r"\midrule"]
    best = acc[acc["model"].isin(MODEL_ORDER)]["MAPE_h1"].min()
    for _, r in acc.iterrows():
        w = fc["weights"].get(r["model"])
        wtxt = f"{w:.2f}" if w is not None else "--"
        name = r["model"] if r["MAPE_h1"] != best else r"\textbf{" + r["model"] + "}"
        if r["model"] == EXPOST:
            lines.append(r"\midrule")
        lines.append(f"{name} & {r['MAPE_h1']:.1f} & {r['MAPE_h2']:.1f} & {r['MAPE_h3']:.1f} & {r['Theil_U']:.2f} & {wtxt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex["tab_acc"] = "\n".join(lines)
    # Table: forecasts
    t = fc["table"]
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"FY & Forecast & 80\% PI & 95\% PI & ECM-macro \\", r"\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{r['Fiscal_Year']} & {r['Forecast']:,.0f} & {r['Lo80']:,.0f}--{r['Hi80']:,.0f} & "
                     f"{r['Lo95']:,.0f}--{r['Hi95']:,.0f} & {r['ECM-macro']:,.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex["tab_fc"] = "\n".join(lines)
    for k, v in tex.items():
        (outdir / f"{k}.tex").write_text(v.replace(",", "{,}") if k == "tab_fc" else v)


# ----------------------------------------------------------------------------------
# Workbook writer (direct XML edit; keeps images, shapes, pivot tables intact)
# ----------------------------------------------------------------------------------
def _col_idx(col: str) -> int:
    n = 0
    for ch in col:
        n = n * 26 + ord(ch) - 64
    return n


def _col_name(i: int) -> str:
    s = ""
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


class XlsxPatcher:
    def __init__(self, path: Path):
        z = zipfile.ZipFile(path)
        self.infos = z.infolist()
        self.files = {n: z.read(n) for n in z.namelist()}
        wb = self.files["xl/workbook.xml"].decode()
        rels = self.files["xl/_rels/workbook.xml.rels"].decode()
        self.sheet_paths = {}
        for name, rid in re.findall(r'<sheet name="([^"]+)" sheetId="\d+"[^>]*r:id="(rId\d+)"', wb):
            tgt = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels) or re.search(rf'Target="([^"]+)"[^>]*Id="{rid}"', rels)
            self.sheet_paths[name.replace("&amp;", "&")] = "xl/" + tgt.group(1).lstrip("/").replace("xl/", "")
        self._style_cache = {}

    # --- styles: find-or-append so reruns do not pile up duplicates
    def _find_or_add(self, tag: str, item: str) -> int:
        st = self.files["xl/styles.xml"].decode()
        block = re.search(rf"<{tag}s count=\"(\d+)\"[^>]*>(.*?)</{tag}s>", st, re.S)
        inner_tag = "xf" if tag == "cellXf" else tag
        items = re.findall(rf"<{inner_tag}\b(?:[^>]*/>|.*?</{inner_tag}>)", block.group(2), re.S)
        if item in items:
            return items.index(item)
        n = int(block.group(1))
        new_block = block.group(0).replace(f'count="{n}"', f'count="{n + 1}"', 1)
        new_block = new_block[: -len(f"</{tag}s>")] + item + f"</{tag}s>"
        st = st.replace(block.group(0), new_block, 1)
        self.files["xl/styles.xml"] = st.encode()
        return n

    def style(self, key: str) -> int:
        if key in self._style_cache:
            return self._style_cache[key]
        fonts = {
            "plain": '<font><sz val="10"/><name val="Arial"/></font>',
            "bold": '<font><b/><sz val="10"/><name val="Arial"/></font>',
            "italic": '<font><i/><sz val="10"/><name val="Arial"/></font>',
            "title": '<font><b/><sz val="12"/><name val="Arial"/></font>',
        }
        fills = {
            "none": None,
            "gray": '<fill><patternFill patternType="solid"><fgColor rgb="FFD9D9D9"/><bgColor indexed="64"/></patternFill></fill>',
            "fc": '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill>',
        }
        spec = {  # key: (numFmtId, font, fill, wrap)
            "hdr": (0, "bold", "gray", True), "txt": (0, "plain", "none", False), "bold": (0, "bold", "none", False),
            "title": (0, "title", "none", False), "note": (0, "italic", "none", False),
            "int": (3, "plain", "none", False), "dec2": (2, "plain", "none", False), "dec1": (172, "plain", "none", False),
            "dec4": (174, "plain", "none", False),
            "fc_int": (3, "italic", "fc", False), "fc_txt": (0, "italic", "fc", False),
        }[key]
        num, font, fill, wrap = spec
        if num == 172:
            num = self._ensure_numfmt("0.0")
        elif num == 174:
            num = self._ensure_numfmt("0.0000")
        fid = self._find_or_add("font", fonts[font])
        flid = 0 if fills[fill] is None else self._find_or_add("fill", fills[fill])
        al = '<alignment vertical="top" wrapText="1"/>' if wrap else ""
        xf = (f'<xf numFmtId="{num}" fontId="{fid}" fillId="{flid}" borderId="0" xfId="0" applyNumberFormat="1" '
              f'applyFont="1" applyFill="1"' + (f' applyAlignment="1">{al}</xf>' if wrap else "/>"))
        idx = self._find_or_add("cellXf", xf)
        self._style_cache[key] = idx
        return idx

    def _ensure_numfmt(self, code: str) -> int:
        st = self.files["xl/styles.xml"].decode()
        m = re.search(rf'<numFmt numFmtId="(\d+)" formatCode="{re.escape(code)}"/>', st)
        if m:
            return int(m.group(1))
        ids = [int(i) for i in re.findall(r'numFmtId="(\d+)" formatCode', st)] or [163]
        new = max(max(ids), 163) + 1
        if "<numFmts" in st:
            n = int(re.search(r'<numFmts count="(\d+)"', st).group(1))
            st = st.replace(f'<numFmts count="{n}"', f'<numFmts count="{n + 1}"', 1)
            st = st.replace("</numFmts>", f'<numFmt numFmtId="{new}" formatCode="{code}"/></numFmts>', 1)
        else:
            st = st.replace("<fonts", f'<numFmts count="1"><numFmt numFmtId="{new}" formatCode="{code}"/></numFmts><fonts', 1)
        self.files["xl/styles.xml"] = st.encode()
        return new

    # --- cells
    @staticmethod
    def cell_xml(ref: str, value, style: int) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return f'<c r="{ref}" s="{style}"/>'
        if isinstance(value, str):
            return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(value)}</t></is></c>'
        return f'<c r="{ref}" s="{style}"><v>{float(value):.10g}</v></c>'

    def set_cells(self, sheet: str, cells: dict):
        """cells: {ref: (value, style_index)} - overwrites or inserts in order."""
        path = self.sheet_paths[sheet]
        s = self.files[path].decode()
        for ref, (val, sty) in cells.items():
            col, row = re.match(r"([A-Z]+)(\d+)", ref).groups()
            row = int(row)
            new_cell = self.cell_xml(ref, val, sty)
            rm = re.search(rf'<row r="{row}"[^>]*?(?:/>|>(.*?)</row>)', s, re.S)
            if rm is None:  # insert a new row in order
                new_row = f'<row r="{row}">{new_cell}</row>'
                later = [m for m in re.finditer(r'<row r="(\d+)"', s) if int(m.group(1)) > row]
                pos = later[0].start() if later else s.index("</sheetData>")
                s = s[:pos] + new_row + s[pos:]
                continue
            row_xml = rm.group(0)
            if row_xml.endswith("/>"):
                row_xml_new = row_xml[:-2] + ">" + new_cell + "</row>"
            else:
                cm = re.search(rf'<c r="{ref}"(?:[^>]*/>|[^>]*>.*?</c>)', row_xml, re.S)
                if cm:
                    row_xml_new = row_xml[: cm.start()] + new_cell + row_xml[cm.end():]
                else:
                    cells_in = list(re.finditer(r'<c r="([A-Z]+)\d+"', row_xml))
                    after = [c for c in cells_in if _col_idx(c.group(1)) > _col_idx(col)]
                    pos = after[0].start() if after else row_xml.rindex("</row>")
                    row_xml_new = row_xml[:pos] + new_cell + row_xml[pos:]
                # widen the row's spans attribute if present
                row_xml_new = re.sub(r' spans="\d+:\d+"', "", row_xml_new, count=1)
            s = s[: rm.start()] + row_xml_new + s[rm.end():]
        # keep <dimension> covering everything written
        rows = [int(r) for r in re.findall(r'<row r="(\d+)"', s)]
        cols = [_col_idx(c) for c in re.findall(r'<c r="([A-Z]+)\d+"', s)]
        if rows and cols:
            s = re.sub(r'<dimension ref="[^"]*"/>', f'<dimension ref="A1:{_col_name(max(cols))}{max(rows)}"/>', s, count=1)
        self.files[path] = s.encode()

    def put_sheet(self, name: str, rows: dict, widths: dict):
        """Create or replace a values-only sheet. rows: {row: [(col_letter, value, style)]}."""
        body = ""
        for r in sorted(rows):
            body += f'<row r="{r}">' + "".join(self.cell_xml(f"{c}{r}", v, s) for c, v, s in rows[r]) + "</row>"
        maxr = max(rows)
        maxc = max(_col_idx(c) for r in rows.values() for c, _, _ in r)
        cols = "".join(f'<col min="{_col_idx(c)}" max="{_col_idx(c)}" width="{w}" customWidth="1"/>' for c, w in sorted(widths.items(), key=lambda kv: _col_idx(kv[0])))
        xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
               '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
               'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
               f'<dimension ref="A1:{_col_name(maxc)}{maxr}"/><sheetViews><sheetView workbookViewId="0"/></sheetViews>'
               f'<sheetFormatPr defaultRowHeight="13.2"/><cols>{cols}</cols><sheetData>{body}</sheetData>'
               '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/></worksheet>')
        if name in self.sheet_paths:
            self.files[self.sheet_paths[name]] = xml.encode()
            return
        nums = [int(n) for n in re.findall(r"worksheets/sheet(\d+)\.xml", " ".join(self.files))]
        path = f"xl/worksheets/sheet{max(nums) + 1}.xml"
        self.files[path] = xml.encode()
        rels = self.files["xl/_rels/workbook.xml.rels"].decode()
        rid = f"rId{max(int(x) for x in re.findall(r'Id=\"rId(\d+)\"', rels)) + 1}"
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="{path[3:]}"/></Relationships>')
        self.files["xl/_rels/workbook.xml.rels"] = rels.encode()
        wb = self.files["xl/workbook.xml"].decode()
        sid = max(int(x) for x in re.findall(r'sheetId="(\d+)"', wb)) + 1
        wb = wb.replace("</sheets>", f'<sheet name="{escape(name)}" sheetId="{sid}" r:id="{rid}"/></sheets>')
        self.files["xl/workbook.xml"] = wb.encode()
        ct = self.files["[Content_Types].xml"].decode()
        ct = ct.replace("</Types>", f'<Override PartName="/{path}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
        self.files["[Content_Types].xml"] = ct.encode()
        if "docProps/app.xml" in self.files:
            app = self.files["docProps/app.xml"].decode()
            m = re.search(r"<vt:lpstr>Worksheets</vt:lpstr></vt:variant><vt:variant><vt:i4>(\d+)</vt:i4>", app)
            vs = re.search(r'<TitlesOfParts><vt:vector size="(\d+)"', app)
            last_ws = list(self.sheet_paths)[-1]
            if m and vs and f"<vt:lpstr>{escape(last_ws)}</vt:lpstr>" in app:
                app = app.replace(m.group(0), m.group(0).replace(f"<vt:i4>{m.group(1)}</vt:i4>", f"<vt:i4>{int(m.group(1)) + 1}</vt:i4>"))
                app = app.replace(vs.group(0), f'<TitlesOfParts><vt:vector size="{int(vs.group(1)) + 1}"')
                app = app.replace(f"<vt:lpstr>{escape(last_ws)}</vt:lpstr>", f"<vt:lpstr>{escape(last_ws)}</vt:lpstr><vt:lpstr>{escape(name)}</vt:lpstr>", 1)
                self.files["docProps/app.xml"] = app.encode()
        self.sheet_paths[name] = path

    def save(self, out: Path):
        written = set()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for i in self.infos:
                if i.filename in self.files:
                    z.writestr(i, self.files[i.filename], compress_type=zipfile.ZIP_DEFLATED)
                    written.add(i.filename)
            for n, d in self.files.items():
                if n not in written:
                    z.writestr(n, d)


def write_workbook(src: Path, out: Path, df, eda, reg, acc, fc):
    wb = XlsxPatcher(src)
    t = fc["table"]
    # Summary: forecasts in the Grand Total row and an 80% interval underneath
    cells = {"A26": ("Forecast 80% low", wb.style("fc_txt")), "A27": ("Forecast 80% high", wb.style("fc_txt"))}
    for col, (_, r) in zip(FORECAST_COLS, t.iterrows()):
        cells[f"{col}25"] = (round(r["Forecast"]), wb.style("fc_int"))
        cells[f"{col}26"] = (round(r["Lo80"]), wb.style("fc_int"))
        cells[f"{col}27"] = (round(r["Hi80"]), wb.style("fc_int"))
    cells["A38"] = ("Grand Total 2026-27 to 2030-31 (shaded, U25:Y27): model forecasts from forecast_grand_total.py "
                    f"run {date.today():%d %b %Y}; inverse-MSE combination of 7 models with 80% interval. Details on the Forecast sheet.",
                    wb.style("note"))
    wb.set_cells("Summary", cells)

    # Forecast sheet
    rows, r = {}, 1
    S = wb.style
    rows[r] = [("A", "Grand Total forecast: Pakistan four-wheeler sales (units), FY2026-27 to FY2030-31", S("title"))]; r += 1
    rows[r] = [("A", f"Generated by forecast_grand_total.py on {date.today():%d %b %Y}. Trained on {eda['first_year']} to {eda['last_year']} "
                     f"({eda['n_years']} years) from the Model Data sheet. Values only; rerun the program to refresh.", S("note"))]; r += 2
    rows[r] = [("A", "1. Forecasts", S("bold"))]; r += 1
    hdr = ["Fiscal year", "Forecast", "80% low", "80% high", "95% low", "95% high"] + MODEL_ORDER + ["IMF GDP growth %", "IMF inflation %"]
    rows[r] = [(_col_name(i + 1), h, S("hdr")) for i, h in enumerate(hdr)]; r += 1
    for _, row in t.iterrows():
        vals = [row["Fiscal_Year"], row["Forecast"], row["Lo80"], row["Hi80"], row["Lo95"], row["Hi95"]] + [row[m] for m in MODEL_ORDER] + [row["IMF_GDP_growth"], row["IMF_inflation"]]
        rows[r] = [(_col_name(i + 1), v if i == 0 else (round(v) if i <= 12 else v), S("txt") if i == 0 else (S("int") if i <= 12 else S("dec1"))) for i, v in enumerate(vals)]; r += 1
    r += 1
    rows[r] = [("A", "2. Backtest accuracy (rolling origin, expanding window; forecasts of FY2016-17 to FY2025-26)", S("bold"))]; r += 1
    hdr = ["Model", "MAPE h=1 %", "MAPE h=2 %", "MAPE h=3 %", "RMSE h=1 (units)", "Theil U vs Naive", "Combination weight"]
    rows[r] = [(_col_name(i + 1), h, S("hdr")) for i, h in enumerate(hdr)]; r += 1
    for _, a in acc.iterrows():
        w = fc["weights"].get(a["model"])
        vals = [a["model"], a["MAPE_h1"], a["MAPE_h2"], a["MAPE_h3"], a["RMSE_units_h1"], a["Theil_U"], w]
        sty = [S("txt"), S("dec1"), S("dec1"), S("dec1"), S("int"), S("dec2"), S("dec2")]
        rows[r] = [(_col_name(i + 1), v, sty[i]) for i, v in enumerate(vals)]; r += 1
    r += 1
    rows[r] = [("A", "3. Error-correction model: d ln(Sales)_t = c + b1*GDP growth_t + b2*Inflation_t + lambda*ln(Sales)_{t-1}", S("bold"))]; r += 1
    rows[r] = [(_col_name(i + 1), h, S("hdr")) for i, h in enumerate(["Term", "Coefficient", "Robust SE (HC1)", "t", "p"])]; r += 1
    e = reg["ecm"]
    for nm, b, se, tt, p in zip(e.names, e.coef, e.se, e.t, e.p):
        rows[r] = [("A", nm, S("txt")), ("B", b, S("dec4")), ("C", se, S("dec4")), ("D", tt, S("dec2")), ("E", p, S("dec4"))]; r += 1
    rows[r] = [("A", f"R2 = {e.r2:.3f}, adj. R2 = {e.adj_r2:.3f}, n = {e.n}; half-life of a deviation = {reg['ecm_half_life']:.2f} years; "
                     f"CPI-basket dummy p = {reg['ecm_dummy'].p[-1]:.2f} when added.", S("note"))]; r += 2
    rows[r] = [("A", "Sources and method", S("bold"))]; r += 1
    for line in [
        "Sales: Grand Total of the Summary pivot (Sales; Passenger, LCVs, Vans & Jeeps, Trucks, Buses; excludes tractors and two/three-wheelers).",
        "ECM-macro future drivers: IMF World Economic Outlook projections (IMF DataMapper NGDP_RPCH and PCPIPCH, Pakistan, accessed Dec 2026).",
        "Combination weights are inverse mean squared log errors over horizons 1-3 in the backtest. Intervals: combination backtest RMSE (log), normal approximation, scaled by sqrt(h/3) beyond h=3 and never narrower than a shorter horizon.",
        "Inside the backtest the ECM holds GDP growth and inflation at their last observed values, so its accuracy is ex-ante.",
    ]:
        rows[r] = [("A", line, S("txt"))]; r += 1
    widths = {"A": 16, "B": 12, "C": 12, "D": 12, "E": 12, "F": 12, "G": 11, "H": 11, "I": 11, "J": 11, "K": 11, "L": 12, "M": 11, "N": 14, "O": 13}
    wb.put_sheet("Forecast", rows, widths)
    wb.save(out)


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workbook", default="Data_Table_Forecast_with_forecast.xlsx")
    ap.add_argument("--out", default=None, help="output workbook (default: overwrite --workbook)")
    ap.add_argument("--outdir", default="forecast_outputs")
    a = ap.parse_args()
    a.out = a.out or a.workbook
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(a.workbook))
    eda = exploratory(df)
    reg = driver_regressions(df)
    bt = add_realtime_combination(backtest(df))
    acc = accuracy(bt)
    fc = final_forecast(df, bt)

    # Files for the report
    eda["growth_table"].assign(Fiscal_Year=df["Fiscal_Year"].iloc[1:].to_numpy()).to_csv(outdir / "growth_and_drivers.csv", index=False)
    eda["corr"].to_csv(outdir / "correlations.csv", index=False)
    for k in ("growth", "growth_dummy", "ecm", "ecm_dummy"):
        reg[k].table().to_csv(outdir / f"regression_{k}.csv")
    bt.to_csv(outdir / "backtest_forecasts.csv", index=False)
    acc.to_csv(outdir / "backtest_accuracy.csv", index=False)
    fc["table"].to_csv(outdir / "forecast_FY27_FY31.csv", index=False)
    make_figures(df, fc, bt, outdir)
    latex_tables(eda, reg, acc, fc, outdir)
    summary = {
        **{k: v for k, v in eda.items() if k not in ("corr", "growth_table")},
        "growth_model": {"r2": reg["growth"].r2, "adj_r2": reg["growth"].adj_r2, **dict(zip(reg["growth"].names, reg["growth"].coef)),
                         "p": dict(zip(reg["growth"].names, reg["growth"].p))},
        "growth_dummy_p": float(reg["growth_dummy"].p[-1]),
        "ecm": {"r2": reg["ecm"].r2, "adj_r2": reg["ecm"].adj_r2, "sigma": reg["ecm"].sigma, **dict(zip(reg["ecm"].names, reg["ecm"].coef)),
                "p": dict(zip(reg["ecm"].names, reg["ecm"].p)), "long_run": reg["ecm_long_run"],
                "half_life": reg["ecm_half_life"], "dw": reg["ecm_dw"], "jb_p": reg["ecm_jb_p"],
                "dummy_p": float(reg["ecm_dummy"].p[-1])},
        "weights": fc["weights"], "sigma_log": fc["sigma_log"],
        "accuracy": acc.set_index("model").to_dict(orient="index"),
        "forecast": fc["table"].set_index("Fiscal_Year")[["Forecast", "Lo80", "Hi80", "Lo95", "Hi95", "ECM-macro"]].to_dict(orient="index"),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_workbook(Path(a.workbook), Path(a.out), df, eda, reg, acc, fc)

    print(acc.round(3).to_string(index=False))
    print("\nWeights:", {k: round(v, 3) for k, v in fc["weights"].items()})
    print("\n", fc["table"][["Fiscal_Year", "Forecast", "Lo80", "Hi80", "Lo95", "Hi95", "ECM-macro"]].round(0).to_string(index=False))
    print(f"\nWorkbook written to {a.out}; figures and tables in {outdir}/")


if __name__ == "__main__":
    main()
