#!/usr/bin/env python3
"""
SynthFleet-72: Calibrated Open-Source Spatiotemporal Benchmark for Operational Early Warning.

Reproduces all seven operational early-warning pathologies (P1-P7), programmatic TEP-Audit
verification (Stages 1-4 + planted-leak positive controls), and constructive spatiotemporal
findings on a fully open, non-proprietary 72-site longitudinal fleet simulation.

Outputs: paper/code/synthfleet_results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
import torch
import torch.nn as nn

from tep_audit import ReferenceGrid, tep_audit


OUT_JSON = Path(__file__).resolve().parent / "synthfleet_results.json"


def compute_pauc_01_10(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Normalized partial AUROC over FPR in [0.01, 0.10] (random = 0.055)."""
    m = np.isfinite(scores)
    y = y_true[m].astype(int)
    s = scores[m].astype(float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord == 1) / n_pos
    fp = np.cumsum(y_ord == 0) / n_neg
    fpr = np.concatenate([[0.0], fp, [1.0]])
    tpr = np.concatenate([[0.0], tp, [1.0]])
    grid = np.linspace(0.01, 0.10, 901)
    tpr_g = np.interp(grid, fpr, tpr)
    return float(np.trapezoid(tpr_g, grid) / 0.09)


def recall_at_matched_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.05) -> dict:
    m = np.isfinite(scores)
    y = y_true[m].astype(int)
    s = scores[m].astype(float)
    neg_s = np.sort(s[y == 0])[::-1]
    k_fa = max(1, int(round(target_fpr * len(neg_s))))
    thr = float(neg_s[k_fa - 1])
    caught = int(((y == 1) & (s >= thr)).sum())
    fa = int(((y == 0) & (s >= thr)).sum())
    return {"caught": caught, "total": int((y == 1).sum()), "fa": fa, "n_neg": int((y == 0).sum())}


def generate_synthfleet_72(seed: int = 202611) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Generate 72 spatial sites across 5 coastal clusters over 340 weekly steps (years 2020..2026).
    Includes:
      - Seasonal thermal/hypoxia cycle + synoptic weather gales and anomalies
      - True 5 km and 20 km exponential spatial pathogen/bloom contagion
      - Storm-induced skipped diver collections (recording 0 deaths & NaN oxygen at t-1,
        shifting uncollected backlog + acute stress into week t)
      - Reactive emergency interventions triggered during week-t outbreaks
      - Production grow-out cycles (82-week stocked phases + 16-week fallow phases) and
        end-of-cycle harvest shrinkage of week-t closing stock N_{s,t}
    """
    rng = np.random.default_rng(seed)
    n_sites = 72
    n_ti = 340  # ~6.5 years

    cluster_centers = np.array([[15.0, 20.0], [32.0, 28.0], [85.0, 60.0], [145.0, 95.0], [210.0, 140.0]])
    site_clusters = np.repeat(np.arange(5), [16, 15, 15, 14, 12])
    coords = cluster_centers[site_clusters] + rng.normal(0.0, 5.5, size=(n_sites, 2))
    dist_km = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1))

    W5 = np.exp(-dist_km / 5.0)
    np.fill_diagonal(W5, 0.0)
    W5 = W5 / np.maximum(W5.sum(axis=1, keepdims=True), 1e-8)

    W20 = np.exp(-dist_km / 20.0)
    np.fill_diagonal(W20, 0.0)
    W20 = W20 / np.maximum(W20.sum(axis=1, keepdims=True), 1e-8)

    sites = [f"SITE_{i:02d}" for i in range(n_sites)]
    cycle_offsets = rng.integers(0, 98, size=n_sites)

    # Pre-allocate panel arrays [n_sites, n_ti]
    stock_close = np.zeros((n_sites, n_ti), dtype=np.float64)
    pop_open = np.zeros((n_sites, n_ti), dtype=np.float64)
    deaths_rec = np.zeros((n_sites, n_ti), dtype=np.float64)
    true_rate_d = np.zeros((n_sites, n_ti), dtype=np.float64)
    sst_clim = np.zeros((n_sites, n_ti), dtype=np.float64)
    sst_real = np.zeros((n_sites, n_ti), dtype=np.float64)
    prcp_real = np.zeros((n_sites, n_ti), dtype=np.float64)
    gale_wk = np.zeros((n_sites, n_ti), dtype=np.float64)
    o2_obs = np.full((n_sites, n_ti), np.nan, dtype=np.float64)
    tx_reactive = np.zeros((n_sites, n_ti), dtype=np.float64)
    closeout_harvest_wk = np.zeros((n_sites, n_ti), dtype=np.float64)

    latent_stress = np.zeros(n_sites, dtype=np.float64)
    uncollected_deaths = np.zeros(n_sites, dtype=np.float64)
    prev_rate = np.zeros(n_sites, dtype=np.float64)
    prev_prev_rate = np.zeros(n_sites, dtype=np.float64)
    prev_skipped = np.zeros(n_sites, dtype=bool)

    for t in range(n_ti):
        woy = t % 52
        season_phase = 2.0 * np.pi * (woy - 8) / 52.0
        # Climatological SST + regional synoptic anomaly
        reg_anom = rng.normal(0.0, 1.15, size=5)[site_clusters]
        sst_c = 8.5 + 5.5 * np.sin(season_phase) - 0.018 * coords[:, 1]
        sst_r = sst_c + reg_anom + rng.normal(0.0, 0.35, size=n_sites)
        sst_clim[:, t] = sst_c
        sst_real[:, t] = sst_r

        reg_storm = rng.exponential(scale=1.0, size=5)[site_clusters]
        prcp = np.maximum(0.0, 14.0 + 10.0 * reg_storm + rng.normal(0.0, 3.5, size=n_sites))
        gale = ((reg_storm > 1.55) | (prcp > 34.0)).astype(float)
        prcp_real[:, t] = prcp
        gale_wk[:, t] = gale

        cyc_pos = (t + cycle_offsets) % 98
        stocked = cyc_pos < 82

        for s in range(n_sites):
            if not stocked[s]:
                stock_close[s, t] = 0.0
                pop_open[s, t] = 0.0
                latent_stress[s] = 0.0
                uncollected_deaths[s] = 0.0
                prev_skipped[s] = False
                continue
            if cyc_pos[s] == 0 or (t > 0 and stock_close[s, t - 1] <= 0.0):
                pop_open[s, t] = float(rng.uniform(180_000, 420_000))
            else:
                pop_open[s, t] = stock_close[s, t - 1]

        nbr5 = W5 @ prev_rate
        nbr20 = W20 @ (0.6 * prev_rate + 0.4 * prev_prev_rate)

        # True dissolved oxygen drops in warm summer water and high neighbor bloom pressure
        true_o2 = 9.8 - 0.22 * np.maximum(sst_r - 10.0, 0.0) - 2.4 * nbr20 + rng.normal(0.0, 0.45, size=n_sites)

        # Storm/hypoxia skipped diver inspection at week t
        skip_prob = np.where(stocked, np.clip(0.03 + 0.42 * gale + 0.12 * (true_o2 < 7.6), 0.0, 0.75), 0.0)
        skipped_now = rng.random(n_sites) < skip_prob

        # Outbreak hazard driven by: own lagged trajectory, seasonal thermal regime,
        # spatial contagion (nbr5, nbr20), low O2, and post-skipped-dive stress/backlog!
        warm_regime = np.maximum(sst_c - 11.0, 0.0)
        cold_regime = np.maximum(2.8 - sst_c, 0.0)
        hazard = (
            -3.55
            + 3.8 * np.minimum(prev_rate, 0.25)
            + 0.26 * warm_regime
            + 0.35 * cold_regime
            + 6.2 * nbr5
            + 4.5 * nbr20
            + 0.95 * prev_skipped.astype(float)
            + 0.55 * (true_o2 < 7.7).astype(float)
            + 0.35 * latent_stress
        )
        spike_now = stocked & (rng.random(n_sites) < (1.0 / (1.0 + np.exp(-hazard))))
        latent_stress = np.where(stocked, 0.52 * latent_stress + 0.85 * spike_now.astype(float) + 0.35 * skipped_now.astype(float), 0.0)

        base_daily_pct = np.where(
            spike_now,
            rng.lognormal(mean=np.log(0.21), sigma=0.52, size=n_sites),
            rng.lognormal(mean=np.log(0.018), sigma=0.48, size=n_sites),
        )
        # Continue ~58% of prior outbreaks into multi-week episodes
        cont_mask = stocked & (prev_rate >= 0.10) & (rng.random(n_sites) < 0.58)
        base_daily_pct = np.where(cont_mask, np.maximum(base_daily_pct, rng.uniform(0.11, 0.38, size=n_sites)), base_daily_pct)
        base_daily_pct = np.where(stocked, np.clip(base_daily_pct, 0.001, 4.5), 0.0)

        actual_deaths = pop_open[:, t] * (base_daily_pct / 100.0) * 7.0
        # If divers skip week t, reported deaths = 0 and oxygen = NaN; carcasses accumulate into t+1!
        rec_d = np.where(skipped_now, 0.0, actual_deaths + uncollected_deaths)
        uncollected_deaths = np.where(skipped_now, actual_deaths + uncollected_deaths, 0.0)
        o2_obs[:, t] = np.where(stocked & (~skipped_now), true_o2, np.nan)

        deaths_rec[:, t] = np.round(rec_d)
        true_rate_d[:, t] = np.divide(
            100.0 * deaths_rec[:, t],
            pop_open[:, t] * 7.0,
            out=np.zeros(n_sites, dtype=np.float64),
            where=pop_open[:, t] > 0.0,
        )

        # Reactive emergency intervention logged in week t when mortality spikes
        tx_prob = np.where(stocked, np.where(true_rate_d[:, t] >= 0.10, 0.68, 0.03), 0.0)
        tx_reactive[:, t] = (rng.random(n_sites) < tx_prob).astype(float)

        # End-of-cycle harvest-out on cyc_pos in {79, 80, 81} or emergency cull on severe spikes
        harv_frac = np.zeros(n_sites, dtype=np.float64)
        harv_frac = np.where(stocked & (cyc_pos >= 79), rng.uniform(0.65, 0.96, size=n_sites), harv_frac)
        harv_frac = np.where(stocked & (true_rate_d[:, t] >= 0.35), np.maximum(harv_frac, rng.uniform(0.45, 0.80, size=n_sites)), harv_frac)
        closeout_harvest_wk[:, t] = (harv_frac > 0.40).astype(float)

        rem = np.maximum(0.0, pop_open[:, t] - deaths_rec[:, t])
        stock_close[:, t] = np.round(rem * (1.0 - harv_frac))
        stock_close[cyc_pos == 81, t] = 0.0

        prev_prev_rate = prev_rate.copy()
        prev_rate = true_rate_d[:, t].copy()
        prev_skipped = skipped_now.copy()

    rows = []
    for s_i, s_nm in enumerate(sites):
        for t in range(n_ti):
            yr = 2020 + int(t // 52)
            if yr > 2026:
                yr = 2026
            rows.append({
                "site": s_nm,
                "site_id": s_i,
                "cluster": int(site_clusters[s_i]),
                "ti": t,
                "year": yr,
                "woy": t % 52,
                "pop_open": pop_open[s_i, t],
                "stock_close": stock_close[s_i, t],
                "deaths": deaths_rec[s_i, t],
                "rate": true_rate_d[s_i, t],
                "sst_clim": sst_clim[s_i, t],
                "sst_real": sst_real[s_i, t],
                "prcp_real": prcp_real[s_i, t],
                "gale_wk": gale_wk[s_i, t],
                "o2_obs": o2_obs[s_i, t],
                "tx_reactive": tx_reactive[s_i, t],
                "closeout_harvest_wk": closeout_harvest_wk[s_i, t],
            })
    df = pd.DataFrame(rows).sort_values(["site", "ti"]).reset_index(drop=True)
    return df, dist_km


def build_features(
    df_raw: pd.DataFrame,
    dist_km: np.ndarray,
    leaky_mode: bool = False,
    plant_subtle_blend: bool = False,
    cutoff_ti: int | None = None,
) -> pd.DataFrame:
    """Feature builder supporting raw-table cutoff perturbation tests and leaky/clean modes."""
    df = df_raw.copy()
    if cutoff_ti is not None:
        rng_p = np.random.default_rng(999 + int(cutoff_ti))
        m_fut = df["ti"].to_numpy(int) >= int(cutoff_ti)
        for col in ("stock_close", "pop_open", "deaths", "rate", "sst_real", "prcp_real", "tx_reactive", "closeout_harvest_wk"):
            vals = df.loc[m_fut, col].to_numpy(float)
            df.loc[m_fut, col] = rng_p.permutation(vals) * rng_p.uniform(0.6, 1.5, size=len(vals))

    df = df.sort_values(["site_id", "ti"]).reset_index(drop=True)
    grp = df.groupby("site_id", sort=False)

    out = pd.DataFrame({"site": df["site"], "site_id": df["site_id"], "ti": df["ti"], "year": df["year"]})
    out["prev_stock"] = grp["stock_close"].shift(1)
    out["prev_rate"] = grp["rate"].shift(1)

    # 16-week causal lag trajectories
    for k in range(1, 17):
        out[f"rate_lag{k}"] = grp["rate"].shift(k)
    for k in range(1, 5):
        out[f"o2_lag{k}"] = grp["o2_obs"].shift(k)
        out[f"prcp_lag{k}"] = grp["prcp_real"].shift(k)
        out[f"gale_lag{k}"] = grp["gale_wk"].shift(k)
        out[f"tx_lag{k}"] = grp["tx_reactive"].shift(k)

    out["zero_mort_lag1"] = np.where(out["prev_stock"] >= 8000.0, (grp["deaths"].shift(1) == 0.0).astype(float), np.nan)
    out["zero_x_gale_lag1"] = out["zero_mort_lag1"] * out["gale_lag1"]
    out["sst_clim_t"] = df["sst_clim"]
    out["sin_woy"] = np.sin(2.0 * np.pi * df["woy"] / 52.0)
    out["cos_woy"] = np.cos(2.0 * np.pi * df["woy"] / 52.0)

    # Exponential 5 km and 20 km spatial neighbor kernels at t-1 and t-2
    n_sites = int(df["site_id"].max()) + 1
    n_ti = int(df["ti"].max()) + 1
    rate_grid = df["rate"].to_numpy(float).reshape(n_sites, n_ti)
    tx_grid = df["tx_reactive"].to_numpy(float).reshape(n_sites, n_ti)

    W5 = np.exp(-dist_km / 5.0); np.fill_diagonal(W5, 0.0); W5 /= np.maximum(W5.sum(axis=1, keepdims=True), 1e-8)
    W20 = np.exp(-dist_km / 20.0); np.fill_diagonal(W20, 0.0); W20 /= np.maximum(W20.sum(axis=1, keepdims=True), 1e-8)

    nbr5_t = (W5 @ rate_grid)
    nbr20_t = (W20 @ rate_grid)
    nbr20_tx = (W20 @ tx_grid)

    nbr5_l1 = np.hstack([np.full((n_sites, 1), np.nan), nbr5_t[:, :-1]]).reshape(-1)
    nbr20_l1 = np.hstack([np.full((n_sites, 1), np.nan), nbr20_t[:, :-1]]).reshape(-1)
    nbr20_l2 = np.hstack([np.full((n_sites, 2), np.nan), nbr20_t[:, :-2]]).reshape(-1)
    nbr_tx_l1 = np.hstack([np.full((n_sites, 1), np.nan), nbr20_tx[:, :-1]]).reshape(-1)

    out["f14_nbr5_rate_l1"] = nbr5_l1
    out["f14_nbr20_rate_l1"] = nbr20_l1
    out["f14_nbr20_rate_l2"] = nbr20_l2
    out["f14_nbr20_tx_l1"] = nbr_tx_l1

    if leaky_mode:
        # Planted Pathologies P1, P2, P3
        out["p1_stock_denom_t"] = df["stock_close"]
        out["p2_sched_tx_wk_t"] = df["tx_reactive"]
        out["p2_sched_closeout_peek"] = (
            (grp["stock_close"].shift(-1).fillna(0.0) <= 0.0)
            | (grp["stock_close"].shift(-2).fillna(0.0) <= 0.0)
        ).astype(float)
        out["p3_legacy_sst_wk_t"] = df["sst_real"]
        out["p3_legacy_prcp_wk_t"] = df["prcp_real"]

    if plant_subtle_blend:
        # Subtle 5% target-week stock blend (autocorrelation r > 0.99 with prev_stock; requires Stage 4!)
        out["planted_5pct_stock_blend"] = 0.95 * out["prev_stock"] + 0.05 * df["stock_close"]

    return out


class SimpleSeqNet(nn.Module):
    """Compact sequence + RK2 residual block to test Pathology P7 (crippled vs bug-fixed neural)."""
    def __init__(self, in_dim: int, hidden: int = 48, crippled_ode: bool = False):
        super().__init__()
        self.crippled_ode = crippled_ode
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.ode_f = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # If crippled (L=1 bug), feed only final step unsqueezed and run 0 ODE evaluations!
        if self.crippled_ode:
            _, h = self.gru(x_seq[:, -1:, :])
            z = h.squeeze(0)  # ode_f never called -> zero gradient on ode_f!
        else:
            _, h = self.gru(x_seq)
            z = h.squeeze(0)
            for _ in range(4):
                k1 = self.ode_f(z)
                k2 = self.ode_f(z + 0.125 * k1)
                z = z + 0.25 * k2
        return self.head(z).squeeze(-1)


def main() -> None:
    t0 = time.time()
    df_raw, dist_km = generate_synthfleet_72(seed=202611)
    df_raw["fallow_t0"] = (df_raw["stock_close"] <= 0.0).astype(float)

    ref = ReferenceGrid.from_dataframe(
        df_raw,
        unit_col="site",
        time_col="ti",
        state_series=["stock_close", "pop_open", "deaths", "rate"],
        closeout_series=["fallow_t0", "closeout_harvest_wk"],
        intervention_series=["tx_reactive"],
        env_series=["sst_real", "prcp_real", "gale_wk"],
        periods_per_cycle=52,
    )

    # 1. TEP-Audit audit on pre-remediation (leaky + subtle 5% blend) vs clean builder
    df_leaky = build_features(df_raw, dist_km, leaky_mode=True, plant_subtle_blend=True)
    meta_cols = {"site", "site_id", "ti", "year"}
    leaky_cols = [c for c in df_leaky.columns if c not in meta_cols]
    lg_pre = tep_audit(
        df_leaky,
        ref=ref,
        units=df_leaky["site"],
        target_ti=df_leaky["ti"],
        cols=leaky_cols,
        horizon=1,
        builder_fn=lambda cut: build_features(df_raw, dist_km, leaky_mode=True, plant_subtle_blend=True, cutoff_ti=cut),
        cutoff_tis=(130, 260),
        raise_on_fail=False,
    )
    failed_pre = lg_pre[lg_pre["verdict"] == "FAIL"]["column"].tolist()

    df_clean = build_features(df_raw, dist_km, leaky_mode=False, plant_subtle_blend=False)
    clean_cols = [c for c in df_clean.columns if c not in meta_cols]
    lg_post = tep_audit(
        df_clean,
        ref=ref,
        units=df_clean["site"],
        target_ti=df_clean["ti"],
        cols=clean_cols,
        horizon=1,
        builder_fn=lambda cut: build_features(df_raw, dist_km, leaky_mode=False, plant_subtle_blend=False, cutoff_ti=cut),
        cutoff_tis=(130, 260),
        raise_on_fail=True,
    )

    # 2. Evaluate Pathologies P1..P7 and Constructive Findings on SynthFleet-72
    yrs = df_raw["year"].to_numpy(int)
    prev_stk = df_clean["prev_stock"].to_numpy(float)
    prev_r = df_clean["prev_rate"].to_numpy(float)
    rate_true = df_raw["rate"].to_numpy(float)
    deaths_true = df_raw["deaths"].to_numpy(float)
    stock_t = df_raw["stock_close"].to_numpy(float)

    elig_all = np.isfinite(prev_stk) & (prev_stk >= 8000.0) & np.isfinite(prev_r)
    elig_onset = elig_all & (prev_r < 0.10)
    y_bin = (rate_true >= 0.10).astype(int)

    tr_mask = elig_all & (yrs <= 2024)
    cal_mask = elig_onset & (yrs == 2025)
    ho_onset = elig_onset & (yrs == 2026)
    ho_all = elig_all & (yrs == 2026)

    y_cbrt = np.cbrt(deaths_true)

    def eval_pred_rate(pred_r: np.ndarray, use_oracle_ho_line: bool = False) -> dict:
        if use_oracle_ho_line:
            thr = float(np.quantile(pred_r[ho_onset & (y_bin == 0)], 0.95))
        else:
            thr = float(np.quantile(pred_r[cal_mask & (y_bin == 0)], 0.95))
        al = pred_r >= thr
        caught = int((ho_onset & (y_bin == 1) & al).sum())
        tot = int((ho_onset & (y_bin == 1)).sum())
        fa = int((ho_onset & (y_bin == 0) & al).sum())
        n_neg = int((ho_onset & (y_bin == 0)).sum())
        m5 = recall_at_matched_fpr(y_bin[ho_onset], pred_r[ho_onset], 0.05)
        pauc = compute_pauc_01_10(y_bin[ho_onset], pred_r[ho_onset])
        return {
            "prior5fa_caught": caught,
            "total_onsets": tot,
            "prior5fa_recall_pct": round(100.0 * caught / max(tot, 1), 1),
            "realized_fa": fa,
            "n_calm": n_neg,
            "realized_fa_pct": round(100.0 * fa / max(n_neg, 1), 2),
            "matched5fa_caught": m5["caught"],
            "matched5fa_recall_pct": round(100.0 * m5["caught"] / max(tot, 1), 1),
            "pauc_01_10": round(pauc, 3),
        }

    # Baseline: Persistence (unmasked vs onset-masked)
    pers_unmasked_all_caught = int((ho_all & (y_bin == 1) & (prev_r >= 0.10)).sum())
    pers_unmasked_all_tot = int((ho_all & (y_bin == 1)).sum())
    pers_onset = eval_pred_rate(prev_r, use_oracle_ho_line=False)

    # Pre-Audit Leaky GBDT (P1 N_t denom + P2 reactive tx/closeout + P3 wk-t wx + P4 oracle line)
    leaky_feat_cols = [c for c in leaky_cols if c not in ("p1_stock_denom_t", "planted_5pct_stock_blend")]
    X_lk = df_leaky[leaky_feat_cols].to_numpy(np.float32)
    m_lk = xgb.XGBRegressor(n_estimators=220, max_depth=5, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=8)
    m_lk.fit(X_lk[tr_mask], y_cbrt[tr_mask])
    pred_d_lk = np.maximum(m_lk.predict(X_lk), 0.0) ** 3
    pred_r_lk = 100.0 * pred_d_lk / np.maximum(stock_t, 500.0) / 7.0  # P1 leaky week-t stock denom!
    res_pre_audit = eval_pred_rate(pred_r_lk, use_oracle_ho_line=True)

    # Clean Tabular Floor (W=1 lag only, no 16w history, no F14)
    floor_cols = ["prev_stock", "prev_rate", "o2_lag1", "prcp_lag1", "gale_lag1", "tx_lag1", "sst_clim_t", "sin_woy", "cos_woy"]
    X_fl = df_clean[floor_cols].to_numpy(np.float32)
    m_fl = xgb.XGBRegressor(n_estimators=220, max_depth=5, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=8)
    m_fl.fit(X_fl[tr_mask], y_cbrt[tr_mask])
    pred_r_fl = 100.0 * (np.maximum(m_fl.predict(X_fl), 0.0) ** 3) / np.maximum(prev_stk, 1.0) / 7.0
    res_floor = eval_pred_rate(pred_r_fl)

    # Clean Spatiotemporal Panel GBDT (W=16 + Native NaNs + F14 5/20 km Kernels, 5-seed ensemble)
    st_cols = [c for c in clean_cols]
    X_st = df_clean[st_cols].to_numpy(np.float32)
    preds_st = np.zeros(len(df_clean), dtype=np.float64)
    for sd in (11, 12, 13, 14, 15):
        bst = xgb.XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.035, subsample=0.8, colsample_bytree=0.75, random_state=sd, n_jobs=8)
        bst.fit(X_st[tr_mask], y_cbrt[tr_mask])
        preds_st += (np.maximum(bst.predict(X_st), 0.0) ** 3) / 5.0
    pred_r_st = 100.0 * preds_st / np.maximum(prev_stk, 1.0) / 7.0
    res_st_clean = eval_pred_rate(pred_r_st)

    # Ablation A: Zero-Imputed Missingness (destroying native NaN routing on o2_lag*)
    X_zimp = X_st.copy()
    col_medians = np.nanmedian(X_zimp[tr_mask], axis=0)
    inds = np.where(np.isnan(X_zimp))
    X_zimp[inds] = np.take(col_medians, inds[1])
    # Also zero out explicit diver zero flags to test pure missingness/zero-fill conflation
    for zc in ("zero_mort_lag1", "zero_x_gale_lag1"):
        X_zimp[:, st_cols.index(zc)] = 0.0
    preds_zi = np.zeros(len(df_clean), dtype=np.float64)
    for sd in (11, 12, 13, 14, 15):
        bst = xgb.XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.035, subsample=0.8, colsample_bytree=0.75, random_state=sd, n_jobs=8)
        bst.fit(X_zimp[tr_mask], y_cbrt[tr_mask])
        preds_zi += (np.maximum(bst.predict(X_zimp), 0.0) ** 3) / 5.0
    res_zero_imp = eval_pred_rate(100.0 * preds_zi / np.maximum(prev_stk, 1.0) / 7.0)

    # Ablation B: Symmetric Oblivious Trees (CatBoostRegressor on native NaNs)
    preds_cb = np.zeros(len(df_clean), dtype=np.float64)
    for sd in (11, 12, 13):
        cb = CatBoostRegressor(iterations=450, depth=6, learning_rate=0.04, nan_mode="Min", random_seed=sd, thread_count=8, verbose=0)
        cb.fit(X_st[tr_mask], y_cbrt[tr_mask])
        preds_cb += (np.maximum(cb.predict(X_st), 0.0) ** 3) / 3.0
    res_catboost = eval_pred_rate(100.0 * preds_cb / np.maximum(prev_stk, 1.0) / 7.0)

    # Falsification Control 1: Within-Week Spatial Permutation of F14 columns
    df_scram = df_clean.copy()
    rng_sc = np.random.default_rng(77)
    f14_c = [c for c in st_cols if c.startswith("f14_")]
    for t_val, idx_g in df_scram.groupby("ti").groups.items():
        perm = rng_sc.permutation(len(idx_g))
        vals = df_scram.loc[idx_g, f14_c].to_numpy()
        df_scram.loc[idx_g, f14_c] = vals[perm]
    X_sc = df_scram[st_cols].to_numpy(np.float32)
    preds_sc = np.zeros(len(df_clean), dtype=np.float64)
    for sd in (11, 12, 13, 14, 15):
        bst = xgb.XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.035, subsample=0.8, colsample_bytree=0.75, random_state=sd, n_jobs=8)
        bst.fit(X_sc[tr_mask], y_cbrt[tr_mask])
        preds_sc += (np.maximum(bst.predict(X_sc), 0.0) ** 3) / 5.0
    res_spatial_scram = eval_pred_rate(100.0 * preds_sc / np.maximum(prev_stk, 1.0) / 7.0)

    # Falsification Control 2: Oracle Week-t Realized Weather vs Historical Climatology
    df_orwx = df_clean.copy()
    df_orwx["sst_clim_t"] = df_raw["sst_real"]
    X_ow = df_orwx[st_cols].to_numpy(np.float32)
    preds_ow = np.zeros(len(df_clean), dtype=np.float64)
    for sd in (11, 12, 13, 14, 15):
        bst = xgb.XGBRegressor(n_estimators=260, max_depth=5, learning_rate=0.035, subsample=0.8, colsample_bytree=0.75, random_state=sd, n_jobs=8)
        bst.fit(X_ow[tr_mask], y_cbrt[tr_mask])
        preds_ow += (np.maximum(bst.predict(X_ow), 0.0) ** 3) / 5.0
    res_oracle_wx = eval_pred_rate(100.0 * preds_ow / np.maximum(prev_stk, 1.0) / 7.0)

    # Pathology P7: Crippled Neural (L=1 + dead ODE + fallow rows + 7x 2026 precip scale drop) vs Bug-Fixed Neural
    torch.manual_seed(42)
    seq_len = 8
    n_sites = 72
    n_ti = 340
    # Build 6-channel temporal sequence [rate, o2_filled, o2_miss, prcp, sst_clim, nbr20]
    o2_f = np.nan_to_num(df_raw["o2_obs"].to_numpy(float), nan=8.5)
    o2_m = np.isnan(df_raw["o2_obs"].to_numpy(float)).astype(float)
    W20 = np.exp(-dist_km / 20.0); np.fill_diagonal(W20, 0.0); W20 /= np.maximum(W20.sum(axis=1, keepdims=True), 1e-8)
    nbr20_full = (W20 @ df_raw["rate"].to_numpy(float).reshape(n_sites, n_ti)).reshape(-1)

    raw_6 = np.column_stack([
        df_raw["rate"].to_numpy(float),
        o2_f,
        o2_m,
        df_raw["prcp_real"].to_numpy(float),
        df_raw["sst_clim"].to_numpy(float),
        nbr20_full,
    ]).reshape(n_sites, n_ti, 6)
    mu6 = raw_6[:, :240, :].mean(axis=(0, 1), keepdims=True)
    sd6 = np.maximum(raw_6[:, :240, :].std(axis=(0, 1), keepdims=True), 1e-5)
    norm_6 = (raw_6 - mu6) / sd6

    # Crippled copy: divide 2026 prcp by 7.0 before normalization!
    raw_6_crip = raw_6.copy()
    yr_grid = df_raw["year"].to_numpy(int).reshape(n_sites, n_ti)
    raw_6_crip[:, yr_grid[0] == 2026, 3] /= 7.0
    norm_6_crip = (raw_6_crip - mu6) / sd6

    def build_seq_tensors(arr3d: np.ndarray) -> np.ndarray:
        seqs = np.zeros((n_sites, n_ti, seq_len, 6), dtype=np.float32)
        for t in range(seq_len, n_ti):
            seqs[:, t, :, :] = arr3d[:, t - seq_len : t, :]
        return seqs.reshape(-1, seq_len, 6)

    S_clean = build_seq_tensors(norm_6)
    S_crip = build_seq_tensors(norm_6_crip)
    ti_vec = df_raw["ti"].to_numpy(int)

    def fit_eval_seq(crippled: bool) -> dict:
        torch.manual_seed(101)
        net = SimpleSeqNet(in_dim=6, hidden=48, crippled_ode=crippled)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        S_use = S_crip if crippled else S_clean
        # Crippled trains on ALL rows including fallow cages; clean masks to stocked rows!
        tr_m = (ti_vec >= seq_len) & (yrs <= 2024) & (np.ones_like(elig_all) if crippled else elig_all)
        X_t = torch.tensor(S_use[tr_m], dtype=torch.float32)
        y_t = torch.tensor(np.cbrt(rate_true[tr_m]), dtype=torch.float32)
        ode_grad_norm_step0 = 0.0
        for ep in range(35):
            perm = torch.randperm(len(X_t))
            for i in range(0, len(X_t), 256):
                b = perm[i : i + 256]
                opt.zero_grad()
                pred = net(X_t[b])
                loss = torch.nn.functional.huber_loss(pred, y_t[b], delta=0.25)
                loss.backward()
                if ep == 0 and i == 0:
                    ode_grad_norm_step0 = float(sum(
                        (p.grad.norm().item() if p.grad is not None else 0.0) for p in net.ode_f.parameters()
                    ))
                opt.step()
        net.eval()
        with torch.no_grad():
            pr_all = np.maximum(0.0, net(torch.tensor(S_use, dtype=torch.float32)).numpy()) ** 3
        ev = eval_pred_rate(pr_all)
        # Compute holdout WAPE on stocked rows
        ho_m = elig_all & (yrs == 2026)
        pred_deaths_ho = prev_stk[ho_m] * (pr_all[ho_m] / 100.0) * 7.0
        wape_ho = float(np.abs(pred_deaths_ho - deaths_true[ho_m]).sum() / np.maximum(deaths_true[ho_m].sum(), 1.0))
        ev["holdout_wape"] = round(wape_ho, 3)
        ev["ode_grad_norm_step0"] = round(ode_grad_norm_step0, 6)
        return ev

    res_nn_crip = fit_eval_seq(crippled=True)
    res_nn_fixed = fit_eval_seq(crippled=False)

    # Verify zero-mortality storm-skip lift on SynthFleet-72
    m_dev = elig_onset & (yrs <= 2025)
    zm = df_clean["zero_mort_lag1"].to_numpy(float) == 1.0
    zg = df_clean["zero_x_gale_lag1"].to_numpy(float) == 1.0
    p_norm = float(y_bin[m_dev & (~zm)].mean() * 100.0)
    p_zero = float(y_bin[m_dev & zm].mean() * 100.0)
    p_gale_zero = float(y_bin[m_dev & zg].mean() * 100.0)

    summary = {
        "benchmark": "SynthFleet-72",
        "n_sites": 72,
        "n_weeks": 340,
        "n_stocked_site_weeks": int(elig_all.sum()),
        "n_holdout_2026_onsets": int((ho_onset & (y_bin == 1)).sum()),
        "n_holdout_2026_calm": int((ho_onset & (y_bin == 0)).sum()),
        "runtime_seconds": round(time.time() - t0, 2),
        "tep_audit_validation": {
            "n_leaky_cols_planted": 6,
            "n_leaky_cols_caught": len(failed_pre),
            "caught_columns": failed_pre,
            "false_positives_on_clean_cols": int((lg_post["verdict"] == "FAIL").sum()),
            "n_clean_cols_verified": len(lg_post),
        },
        "collection_lag_physics": {
            "normal_calm_onset_pct": round(p_norm, 2),
            "zero_mort_onset_pct": round(p_zero, 2),
            "zero_mort_gale_onset_pct": round(p_gale_zero, 2),
            "gale_skip_lift_x": round(p_gale_zero / max(p_norm, 1e-6), 2),
        },
        "holdout_2026_models": {
            "Persistence_Unmasked_AllSpikes": {
                "all_spikes_caught": pers_unmasked_all_caught,
                "all_spikes_total": pers_unmasked_all_tot,
                "all_spikes_recall_pct": round(100.0 * pers_unmasked_all_caught / max(pers_unmasked_all_tot, 1), 1),
            },
            "Persistence_Onset_Masked": pers_onset,
            "PreAudit_Leaky_GBDT_P1_P4": res_pre_audit,
            "Clean_Tabular_Floor_W1": res_floor,
            "Clean_ST_Panel_GBDT_W16_B1_F14": res_st_clean,
            "Ablation_ZeroImputed_NoNaN": res_zero_imp,
            "Ablation_CatBoost_Oblivious": res_catboost,
            "Control_Spatial_Permutation_F14": res_spatial_scram,
            "Control_Oracle_WeekT_Weather": res_oracle_wx,
            "Neural_Crippled_P7": res_nn_crip,
            "Neural_BugFixed_RK2_Seq": res_nn_fixed,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
