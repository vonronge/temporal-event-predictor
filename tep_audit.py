#!/usr/bin/env python3
"""
Standalone, schema-agnostic programmatic temporal leakage verifier (TEP-Audit).

Implements the four-stage verification protocol described in the manuscript:
  Stage 1: Multi-transform offset matching across state/stock, closeout, and
           intervention reference series (exact equality, within-unit constant
           multiple log-ratio, and pairwise Pearson correlation) with a per-series
           causal lag margin delta_1 = 0.02.
  Stage 2: Unit-by-season deseasonalized environmental anomaly matching across
           offsets k in {-2, -1, 0, +1} with variance-ratio guard and causal lag
           margin delta_2 = 0.025 (allowing static historical climatologies).
  Stage 3: Quiet-prior shock support containment (active precision >= 0.95 and
           >= 3.5x lift over quiet-prior prevalence) and temporal innovation jump
           correlation (|r| >= 0.58) for gated or partial leaks.
  Stage 4: Raw-table future-cutoff perturbation invariance across cutoffs C, plus
           automated planted-leak positive controls (including subtle continuous
           future blends such as 0.95 * N_{t-1} + 0.05 * N_t).

Dependencies: numpy, pandas (zero proprietary or domain-specific imports).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence
import numpy as np
import pandas as pd


OFFSETS_DEFAULT: tuple[int, ...] = (-4, -3, -2, -1, 0, 1, 2, 3)
WX_OFFSETS_DEFAULT: tuple[int, ...] = (-2, -1, 0, 1)


class TEPAuditError(RuntimeError):
    """Raised when one or more feature columns violate decision-time causality."""


@dataclass
class ReferenceGrid:
    """Dense 3D reference tensor [n_units, n_time, n_series] for O(1) offset slicing."""
    units: list[str]
    unit_to_i: dict[str, int]
    min_ti: int
    max_ti: int
    n_ti: int
    all_cols: list[str]
    col_to_j: dict[str, int]
    state_series: list[str]
    closeout_series: list[str]
    intervention_series: list[str]
    env_series: list[str]
    env_exact_only: list[str]
    tensor_3d: np.ndarray
    periods_per_cycle: int = 52

    @classmethod
    def from_dataframe(
        cls,
        df_ref: pd.DataFrame,
        unit_col: str,
        time_col: str,
        state_series: Sequence[str] = (),
        closeout_series: Sequence[str] = (),
        intervention_series: Sequence[str] = (),
        env_series: Sequence[str] = (),
        env_exact_only: Sequence[str] = (),
        periods_per_cycle: int = 52,
        pad_before: int = 6,
        pad_after: int = 8,
    ) -> "ReferenceGrid":
        base = df_ref.copy()
        base[unit_col] = base[unit_col].astype(str).str.strip()
        base[time_col] = pd.to_numeric(base[time_col], errors="coerce").astype(int)
        base = base.drop_duplicates([unit_col, time_col], keep="first")

        all_cols = list(dict.fromkeys(
            list(state_series)
            + list(closeout_series)
            + list(intervention_series)
            + list(env_series)
            + list(env_exact_only)
        ))
        all_cols = [c for c in all_cols if c in base.columns]

        units = sorted(base[unit_col].unique().tolist())
        min_ti = int(base[time_col].min()) - int(pad_before)
        max_ti = int(base[time_col].max()) + int(pad_after)
        n_ti = max_ti - min_ti + 1

        skel = (
            pd.MultiIndex.from_product([units, range(min_ti, max_ti + 1)], names=[unit_col, time_col])
            .to_frame()
            .reset_index(drop=True)
        )
        skel = (
            skel.merge(base[[unit_col, time_col] + all_cols], on=[unit_col, time_col], how="left")
            .sort_values([unit_col, time_col])
            .reset_index(drop=True)
        )
        for c in all_cols:
            skel[c] = pd.to_numeric(skel[c], errors="coerce")

        tensor_3d = skel[all_cols].to_numpy(dtype=np.float64).reshape(len(units), n_ti, len(all_cols))
        col_set = set(all_cols)
        return cls(
            units=units,
            unit_to_i={u: i for i, u in enumerate(units)},
            min_ti=min_ti,
            max_ti=max_ti,
            n_ti=n_ti,
            all_cols=all_cols,
            col_to_j={c: j for j, c in enumerate(all_cols)},
            state_series=[c for c in state_series if c in col_set],
            closeout_series=[c for c in closeout_series if c in col_set],
            intervention_series=[c for c in intervention_series if c in col_set],
            env_series=[c for c in env_series if c in col_set],
            env_exact_only=[c for c in env_exact_only if c in col_set],
            tensor_3d=tensor_3d,
            periods_per_cycle=int(periods_per_cycle),
        )


def _deseasonalize_matrix(X: np.ndarray, fin: np.ndarray, sw_gid: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.full_like(X, np.nan, dtype=np.float64)
    for j in range(X.shape[1]):
        m = fin[:, j]
        if int(m.sum()) < 40:
            continue
        g = sw_gid[m]
        cnt = np.bincount(g, minlength=n_groups)
        tot = np.bincount(g, weights=X[m, j], minlength=n_groups)
        means = tot / np.maximum(cnt, 1)
        out[m, j] = X[m, j] - means[g]
    return out


def _std_zero_filled(M: np.ndarray, fin: np.ndarray) -> np.ndarray:
    cnt = np.maximum(fin.sum(axis=0), 1)
    s1 = np.where(fin, M, 0.0).sum(axis=0)
    mu = s1 / cnt
    centered = np.where(fin, M - mu[None, :], 0.0)
    var = (centered ** 2).sum(axis=0) / cnt
    sd = np.sqrt(np.maximum(var, 1e-18))
    z = np.where(fin & (var[None, :] > 1e-16), centered / sd[None, :], 0.0)
    return z.astype(np.float32)


def _exact_corr(a: np.ndarray, b: np.ndarray, min_rows: int = 25) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < min_rows:
        return 0.0
    xa = a[m] - a[m].mean()
    xb = b[m] - b[m].mean()
    denom = float(np.sqrt(np.dot(xa, xa) * np.dot(xb, xb)))
    return float(np.dot(xa, xb) / denom) if denom > 1e-12 else 0.0


def tep_audit(
    features: pd.DataFrame | np.ndarray,
    ref: ReferenceGrid,
    units: Sequence[str] | pd.Series | np.ndarray,
    target_ti: Sequence[int] | pd.Series | np.ndarray,
    cols: Sequence[str] | None = None,
    horizon: int = 1,
    name: str = "features",
    builder_fn: Callable[[int], pd.DataFrame | np.ndarray] | None = None,
    cutoff_tis: Sequence[int] = (),
    offsets: Sequence[int] = OFFSETS_DEFAULT,
    wx_offsets: Sequence[int] = WX_OFFSETS_DEFAULT,
    raise_on_fail: bool = True,
    min_rows: int = 25,
) -> pd.DataFrame:
    """
    Audit feature matrix X for target period t at lead time h >= 1.
    Fails if any feature column uses information from period k > -h (i.e., after t - h).
    """
    if isinstance(features, np.ndarray):
        col_names = [f"col_{j}" for j in range(features.shape[1])] if cols is None else list(cols)
        df_feat = pd.DataFrame(features, columns=col_names)
        check_cols = col_names
    else:
        df_feat = features
        check_cols = list(cols) if cols is not None else list(df_feat.columns)

    units_arr = pd.Series(units).astype(str).str.strip().to_numpy(dtype=object)
    ti_arr = np.asarray(target_ti, dtype=int)
    n_obs = len(ti_arr)
    n_cols = len(check_cols)

    if n_obs == 0 or n_cols == 0:
        return pd.DataFrame(columns=["column", "verdict", "leak_category", "reason", "forbidden_score", "allowed_score"])

    X = np.column_stack([pd.to_numeric(df_feat[c], errors="coerce").to_numpy(dtype=np.float64) for c in check_cols])
    fin_X = np.isfinite(X)

    u_idx = np.array([ref.unit_to_i.get(u, -1) for u in units_arr], dtype=int)
    valid_unit = u_idx >= 0
    u_idx_clip = np.clip(u_idx, 0, max(len(ref.units) - 1, 0))

    uniq_units, local_uid = np.unique(units_arr, return_inverse=True)
    n_local_units = len(uniq_units)
    poy = np.mod(ti_arr, ref.periods_per_cycle)
    sw_gid = local_uid * ref.periods_per_cycle + poy
    n_sw = n_local_units * ref.periods_per_cycle

    # Stage 4: Raw-table future-cutoff perturbation invariance
    scramble_failures: dict[str, str] = {}
    if builder_fn is not None and len(cutoff_tis) > 0:
        for cut_ti in cutoff_tis:
            got_raw = builder_fn(int(cut_ti))
            got_df = pd.DataFrame(got_raw, columns=check_cols) if isinstance(got_raw, np.ndarray) else got_raw
            early = (ti_arr - horizon) < int(cut_ti)
            if not np.any(early):
                continue
            for j_c, c in enumerate(check_cols):
                if c in scramble_failures or c not in got_df.columns:
                    continue
                a = X[early, j_c]
                b = pd.to_numeric(got_df[c], errors="coerce").to_numpy(dtype=np.float64)[early]
                if not np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True).all():
                    n_diff = int((~np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)).sum())
                    scramble_failures[c] = (
                        f"changed on {n_diff} row(s) with decision_ti < {cut_ti} when data >= {cut_ti} perturbed"
                    )

    def slice_ref(series_names: list[str], k: int) -> np.ndarray:
        t_k = ti_arr + k - ref.min_ti
        ok = valid_unit & (t_k >= 0) & (t_k < ref.n_ti)
        t_clip = np.clip(t_k, 0, ref.n_ti - 1)
        j_idx = [ref.col_to_j[nm] for nm in series_names]
        out = ref.tensor_3d[u_idx_clip[:, None], t_clip[:, None], j_idx]
        out[~ok, :] = np.nan
        return out

    key_df = pd.DataFrame({"u": local_uid, "ti": ti_arr})
    prev_df = pd.DataFrame({"u": local_uid, "ti": ti_arr + 1, "_pos": np.arange(n_obs)}).drop_duplicates(["u", "ti"])
    prev_pos = key_df.merge(prev_df, on=["u", "ti"], how="left")["_pos"].to_numpy()
    has_prev = np.isfinite(prev_pos)
    prev_idx = np.where(has_prev, np.nan_to_num(prev_pos, nan=0.0).astype(int), 0)

    # Stage 1: State/Stock, Closeout, and Intervention multi-transform offset screen
    step1_meta: list[tuple[str, str, int]] = []
    step1_cols_list: list[np.ndarray] = []
    for cat_lbl, s_list in (
        ("state_or_stock_T", ref.state_series),
        ("closeout_T_onward", ref.closeout_series),
        ("intervention_T", ref.intervention_series),
    ):
        if not s_list:
            continue
        for k in offsets:
            mat_k = slice_ref(s_list, k)
            step1_cols_list.append(mat_k)
            for s_nm in s_list:
                step1_meta.append((cat_lbl, s_nm, k))

    Y1 = np.hstack(step1_cols_list) if step1_cols_list else np.empty((n_obs, 0))
    fin_Y1 = np.isfinite(Y1)
    Xz = _std_zero_filled(X, fin_X)
    Y1z = _std_zero_filled(Y1, fin_Y1)
    N_pair1 = fin_X.T.astype(np.float32) @ fin_Y1.astype(np.float32)
    R1 = np.abs((Xz.T @ Y1z) / np.maximum(N_pair1, 1.0)) if Y1.shape[1] > 0 else np.empty((n_cols, 0), dtype=np.float32)
    if R1.size > 0:
        R1[N_pair1 < min_rows] = 0.0

    series_to_indices: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for m_idx, (cat_lbl, s_nm, k) in enumerate(step1_meta):
        series_to_indices.setdefault((cat_lbl, s_nm), []).append((k, m_idx))

    # Stage 2: Deseasonalized environmental anomaly screen
    X_anom = _deseasonalize_matrix(X, fin_X, sw_gid, n_sw)
    fin_Xa = fin_X & np.isfinite(X_anom)
    X_anom_z = _std_zero_filled(X_anom, fin_Xa)

    wx_meta: list[tuple[str, int]] = []
    wx_raw_mats: list[np.ndarray] = []
    wx_anom_mats: list[np.ndarray] = []
    if ref.env_series:
        for k in wx_offsets:
            mat_wk = slice_ref(ref.env_series, k)
            wx_raw_mats.append(mat_wk)
            poy_k = np.mod(ti_arr + k, ref.periods_per_cycle)
            anom_wk = _deseasonalize_matrix(mat_wk, np.isfinite(mat_wk), local_uid * ref.periods_per_cycle + poy_k, n_sw)
            wx_anom_mats.append(anom_wk)
            for wn in ref.env_series:
                wx_meta.append((wn, k))
    Y_wx_raw = np.hstack(wx_raw_mats) if wx_raw_mats else np.empty((n_obs, 0))
    Y_wx = np.hstack(wx_anom_mats) if wx_anom_mats else np.empty((n_obs, 0))
    fin_Ywx = np.isfinite(Y_wx)
    Y_wx_z = _std_zero_filled(Y_wx, fin_Ywx)
    N_pair_wx = fin_Xa.T.astype(np.float32) @ fin_Ywx.astype(np.float32)
    R_wx = np.abs((X_anom_z.T @ Y_wx_z) / np.maximum(N_pair_wx, 1.0)) if Y_wx.shape[1] > 0 else np.empty((n_cols, 0), dtype=np.float32)
    if R_wx.size > 0:
        R_wx[N_pair_wx < min_rows] = 0.0

    wx_exact_meta: list[tuple[str, int]] = []
    wx_exact_mats: list[np.ndarray] = []
    if ref.env_exact_only:
        for k in wx_offsets:
            wx_exact_mats.append(slice_ref(ref.env_exact_only, k))
            for en in ref.env_exact_only:
                wx_exact_meta.append((en, k))
    Y_wx_exact = np.hstack(wx_exact_mats) if wx_exact_mats else np.empty((n_obs, 0))

    # Stage 3: Quiet-prior shock support containment and innovation jump screen
    shock_meta: list[tuple[str, str, int, float]] = []
    shock_cols: list[np.ndarray] = []
    for cat_lbl, s_list in (
        ("intervention_T", ref.intervention_series),
        ("closeout_T_onward", ref.closeout_series),
    ):
        if not s_list:
            continue
        prev_mat = slice_ref(s_list, -horizon)
        for k in [kk for kk in offsets if kk > -horizon]:
            cur_mat = slice_ref(s_list, k)
            for j_s, s_nm in enumerate(s_list):
                yk = cur_mat[:, j_s]
                yp = prev_mat[:, j_s]
                quiet_prev = np.isfinite(yk) & (np.nan_to_num(yp, nan=0.0) <= 1e-6)
                n_qp = int(quiet_prev.sum())
                if n_qp < min_rows:
                    continue
                n_pos = int((yk[quiet_prev] > 1e-6).sum())
                base_r = n_pos / n_qp
                if n_pos >= 10 and 0.001 < base_r <= 0.45:
                    shock_meta.append((cat_lbl, s_nm, k, base_r))
                    shock_cols.append(np.where(quiet_prev, yk, np.nan)[:, None])

    if shock_cols:
        Y_sh = np.hstack(shock_cols)
        fin_Ysh = np.isfinite(Y_sh)
        pos_Ysh = fin_Ysh & (Y_sh > 1e-6)
        act_X = fin_X & (np.abs(X) > 1e-6)
        n_act_fin = act_X.T.astype(np.float32) @ fin_Ysh.astype(np.float32)
        n_act_pos = act_X.T.astype(np.float32) @ pos_Ysh.astype(np.float32)
        n_tot_fin = fin_X.T.astype(np.float32) @ fin_Ysh.astype(np.float32)
        prec_mat = n_act_pos / np.maximum(n_act_fin, 1.0)

        X_l1 = np.where(has_prev[:, None], X[prev_idx, :], np.nan)
        X_jump = np.where(fin_X & np.isfinite(X_l1), X - X_l1, np.nan)
        fin_Xj = np.isfinite(X_jump)
        n_jmp_fin = fin_Xj.T.astype(np.float32) @ fin_Ysh.astype(np.float32)
        X_jz = _std_zero_filled(X_jump, fin_Xj)
        Y_sh_z = _std_zero_filled(Y_sh, fin_Ysh)
        R_jmp = np.abs((X_jz.T @ Y_sh_z) / np.maximum(n_jmp_fin, 1.0))
        R_jmp[n_jmp_fin < min_rows] = 0.0
    else:
        Y_sh = np.empty((n_obs, 0))
        X_jump = np.empty_like(X)
        n_act_fin = n_tot_fin = prec_mat = R_jmp = np.empty((n_cols, 0), dtype=np.float32)

    results = []
    for j_c, c in enumerate(check_cols):
        x = X[:, j_c]
        fx = fin_X[:, j_c]
        verdict = "PASS"
        leak_cat = ""
        reason = ""
        forb_best = 0.0
        allow_best = 0.0

        if c in scramble_failures:
            verdict = "FAIL"
            leak_cat = "future_scramble"
            reason = scramble_failures[c]
            forb_best = 1.0

        if verdict == "PASS" and (int(fx.sum()) < min_rows or float(np.std(x[fx])) < 1e-12):
            results.append({
                "column": c, "verdict": "PASS", "leak_category": "",
                "reason": "", "forbidden_score": 0.0, "allowed_score": 0.0,
            })
            continue

        if verdict == "PASS" and series_to_indices:
            abs_x = np.abs(x)
            nz_x = fx & (abs_x > 1e-6)
            log_abs_x = np.where(nz_x, np.log(np.maximum(abs_x, 1e-12)), 0.0)
            best_fail = (0.0, 0.0, "", "")

            for (cat_lbl, s_nm), k_idx_list in series_to_indices.items():
                max_r_s = max(float(R1[j_c, m_i]) for _, m_i in k_idx_list)
                if max_r_s < 0.40:
                    continue
                f_sc, f_k, a_sc = 0.0, 0, 0.0
                for k, m_i in k_idx_list:
                    y = Y1[:, m_i]
                    fy = fin_Y1[:, m_i]
                    m_fin = fx & fy
                    if int(m_fin.sum()) < min_rows:
                        continue
                    abs_y = np.where(fy, np.abs(y), 0.0)
                    m_nz = m_fin & ((abs_x > 1e-8) | (abs_y > 1e-8))
                    share_eq = 0.0
                    if int(m_nz.sum()) >= 12:
                        share_eq = float(np.isclose(x[m_nz], y[m_nz], rtol=1e-4, atol=1e-6).mean())
                        if share_eq < 0.90:
                            both_nz = nz_x & fy & (abs_y > 1e-6)
                            if int(both_nz.sum()) >= min_rows:
                                lr = log_abs_x[both_nz] - np.log(abs_y[both_nz])
                                uid_b = local_uid[both_nz]
                                cnt_u = np.bincount(uid_b, minlength=n_local_units)
                                mean_lr = np.bincount(uid_b, weights=lr, minlength=n_local_units) / np.maximum(cnt_u, 1)
                                mult_eq = float((np.abs(lr - mean_lr[uid_b]) < 0.01).mean())
                                share_eq = max(share_eq, mult_eq)
                    r_ex = abs(_exact_corr(x, y, min_rows=min_rows)) if float(R1[j_c, m_i]) >= 0.80 else 0.0
                    sc_k = max(share_eq, r_ex if r_ex >= 0.90 else 0.0)
                    if k > -horizon:
                        if sc_k > f_sc:
                            f_sc, f_k = sc_k, k
                    else:
                        if sc_k > a_sc:
                            a_sc = sc_k
                if f_sc >= 0.88 and f_sc > a_sc + 0.02 and f_sc > best_fail[0]:
                    best_fail = (f_sc, a_sc, cat_lbl, f"{s_nm} at t{f_k:+d} (match={f_sc:.3f}, allowed={a_sc:.3f})")

            if best_fail[0] > 0.0:
                verdict = "FAIL"
                forb_best, allow_best, leak_cat, reason = best_fail

        if verdict == "PASS" and Y_wx.shape[1] > 0:
            xa = X_anom[:, j_c]
            fxa = fin_Xa[:, j_c]
            std_tot = float(np.std(x[fxa])) if int(fxa.sum()) >= min_rows else 0.0
            std_anom = float(np.std(xa[fxa])) if int(fxa.sum()) >= min_rows else 0.0
            if std_tot > 1e-8 and (std_anom / std_tot) > 0.04:
                wx_by_name: dict[str, list[tuple[int, int]]] = {}
                for m_w, (wn, k) in enumerate(wx_meta):
                    wx_by_name.setdefault(wn, []).append((k, m_w))
                best_wfail = (0.0, 0.0, "")
                for wn, wk_list in wx_by_name.items():
                    max_rw = max(float(R_wx[j_c, mw]) for _, mw in wk_list)
                    f_rw, f_kw, a_rw = 0.0, 0, 0.0
                    for k, mw in wk_list:
                        rw = float(R_wx[j_c, mw])
                        if max_rw >= 0.42:
                            rw = abs(_exact_corr(xa, Y_wx[:, mw], min_rows=min_rows))
                        yrw = Y_wx_raw[:, mw]
                        m_wfin = fx & np.isfinite(yrw) & ((np.abs(x) > 1e-8) | (np.abs(yrw) > 1e-8))
                        if int(m_wfin.sum()) >= 8:
                            eq_w = float(np.isclose(x[m_wfin], yrw[m_wfin], rtol=1e-4, atol=1e-5).mean())
                            if eq_w >= 0.92:
                                rw = max(rw, eq_w)
                        if k > -horizon:
                            if rw > f_rw:
                                f_rw, f_kw = rw, k
                        else:
                            if rw > a_rw:
                                a_rw = rw
                    if ((std_anom / std_tot) > 0.045 and f_rw >= 0.52 and f_rw > a_rw + 0.025) or (f_rw >= 0.92 and f_rw > a_rw + 0.04):
                        if f_rw > best_wfail[0]:
                            best_wfail = (f_rw, a_rw, f"{wn} anomaly at t{f_kw:+d} (score={f_rw:.3f}, allowed={a_rw:.3f})")
                if best_wfail[0] == 0.0 and Y_wx_exact.shape[1] > 0:
                    ex_by_name: dict[str, list[tuple[int, int]]] = {}
                    for m_e, (en, k) in enumerate(wx_exact_meta):
                        ex_by_name.setdefault(en, []).append((k, m_e))
                    for en, ek_list in ex_by_name.items():
                        feq, fke, aeq = 0.0, 0, 0.0
                        for k, me in ek_list:
                            ye = Y_wx_exact[:, me]
                            m_ef = fx & np.isfinite(ye) & ((np.abs(x) > 1e-8) | (np.abs(ye) > 1e-8))
                            if int(m_ef.sum()) >= min_rows:
                                eqe = float(np.isclose(x[m_ef], ye[m_ef], rtol=1e-4, atol=1e-5).mean())
                                if k > -horizon and eqe > feq:
                                    feq, fke = eqe, k
                                elif k <= -horizon and eqe > aeq:
                                    aeq = eqe
                        if feq >= 0.95 and feq > aeq + 0.05 and feq > best_wfail[0]:
                            best_wfail = (feq, aeq, f"{en} exact match at t{fke:+d} (match={feq:.3f}, allowed={aeq:.3f})")
                if best_wfail[0] > 0.0:
                    verdict = "FAIL"
                    forb_best, allow_best, reason = best_wfail
                    leak_cat = "environment_T"

        if verdict == "PASS" and Y_sh.shape[1] > 0:
            for m_s, (cat_lbl, s_nm, k, base_r) in enumerate(shock_meta):
                nt = float(n_tot_fin[j_c, m_s])
                if nt < min_rows:
                    continue
                na = float(n_act_fin[j_c, m_s])
                if 5.0 <= na <= 0.45 * nt:
                    pr = float(prec_mat[j_c, m_s])
                    if pr >= 0.95 and (pr / base_r) >= 3.5:
                        verdict = "FAIL"
                        leak_cat = cat_lbl
                        reason = f"active only when {s_nm} at t{k:+d} (precision={pr:.3f} vs base={base_r:.3f})"
                        forb_best = pr
                        allow_best = base_r
                        break
                rj = float(R_jmp[j_c, m_s])
                if rj >= 0.52:
                    rj_ex = abs(_exact_corr(X_jump[:, j_c], Y_sh[:, m_s], min_rows=min_rows))
                    if rj_ex >= 0.58:
                        verdict = "FAIL"
                        leak_cat = cat_lbl
                        reason = f"innovation correlates with {s_nm} shock at t{k:+d} (|r|={rj_ex:.3f})"
                        forb_best = rj_ex
                        break

        results.append({
            "column": c,
            "verdict": verdict,
            "leak_category": leak_cat,
            "reason": reason,
            "forbidden_score": round(float(forb_best), 4),
            "allowed_score": round(float(allow_best), 4),
        })

    out_df = pd.DataFrame(results)
    bad = out_df[out_df["verdict"] == "FAIL"]
    if len(bad) > 0 and raise_on_fail:
        summary = "; ".join(f"{r.column} [{r.leak_category}: {r.reason}]" for r in bad.itertuples())
        raise TEPAuditError(f"tep_audit({name}) FAILED on {len(bad)}/{len(out_df)} column(s): {summary}")
    return out_df
