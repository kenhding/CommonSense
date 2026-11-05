"""FOOOF (Fitting Oscillations & One-Over-F) / SpecParam Analyzer for LFP Data.

Pure NumPy/SciPy implementation parameterizing neural power spectra into:
  1. Aperiodic 1/f^chi background (offset b and exponent chi)
  2. Periodic oscillatory Gaussian peaks (Center Frequency CF, Power PW,
     Bandwidth BW)

Reference Note (Code Comment Only — Not Shown in UI):
  Parameterization conventions, hyperparameter definitions (Minimum Peak Height
  in dB = 10 * log10 Bels, Peak Proximity Threshold in SD = BW / 2, Peak Width
  Limits, Aperiodic Fixed vs. Knee modes), and Bayesian Information Criterion
  (BIC) / Bayes Factor (BF_01) model selection follow the Brainstorm FOOOF /
  SpecParam & ms-specparam tutorial specification:
  https://neuroimage.usc.edu/brainstorm/Tutorials/Fooof
  (Donoghue et al., 2020; Wilson et al., 2024).
"""

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import curve_fit
import scipy.signal

from core.config import classify_oscillation_band

# Producer/consumer contract version. Bump whenever a public signature or
# returned key changes. `SignalPrimitivesMixin._load_fooof_analyzer()` reloads
# the module if a running server holds an older copy.
#   v2: extract_canonical_beta_peak / quantify_beta_bursts_and_trends accept
#       `selected_peak_idx`; outputs add `all_beta_peaks[*].peak_index/
#       rank_by_power/is_highest`, `selected_peak_idx`, and
#       `trend_all_t / trend_all_cf / trend_all_pw`.
#   v3: CF(t) locked to the target peak's own territory (Voronoi split between
#       fitted beta peaks); outputs add `target_band` and
#       `trend_locked_to_target`.
#   v4: Multi-band generalization (Delta/Theta/Alpha/Beta/Gamma), auto-expanded
#       fit range, cycle-normalized burst durations (`burst_duration_mode`,
#       `min_burst_cycles`, `prolonged_burst_cycles`), and `burst_stats`.
#   v5: 2D vectorized batch Levenberg-Marquardt & OLS sliding-window FOOOF
#       engine (`_fit_sliding_fooof_batch`) for O(1) Python loop overhead
#       across 120-window recordings on 300+ channel cohorts.
FOOOF_ANALYZER_API_VERSION = 5


def gaussian(f: np.ndarray, amp: float, cf: float, bw: float) -> np.ndarray:
    """Gaussian peak parameterization: amp * exp(-(f-cf)^2 / (2*(bw/2)^2))."""
    sigma = max(bw / 2.0, 1e-4)
    return amp * np.exp(-((f - cf) ** 2) / (2.0 * sigma**2))


def _fast_linreg_1d(
    x_arr: np.ndarray, y_arr: np.ndarray
) -> tuple[float, float]:
    """Exact 1D OLS slope and intercept (identical to np.polyfit(x, y, 1))."""
    xm = float(np.mean(x_arr))
    ym = float(np.mean(y_arr))
    dx = x_arr - xm
    denom = float(np.dot(dx, dx))
    slope = float(np.dot(dx, y_arr - ym)) / denom if denom > 1e-18 else 0.0
    return slope, ym - slope * xm


def _fit_gaussian_lm(
    f_arr: np.ndarray,
    y_arr: np.ndarray,
    p0: list[float],
    bounds: tuple[list[float], list[float]],
    max_iter: int = 20,
) -> tuple[float, float, float]:
    """Bounded Levenberg-Marquardt solver for a 3-parameter Gaussian peak.

    Solves `amp * exp(-(f - cf)^2 / (2 * (bw / 2)^2))` using the exact
    analytical Jacobian and closed-form 3x3 symmetric Cramer solver
    (eliminating `scipy.optimize.curve_fit`'s `inspect.signature`,
    finite-difference, and post-fit SVD covariance overhead).
    """
    lo0, lo1, lo2 = (
        float(bounds[0][0]),
        float(bounds[0][1]),
        float(bounds[0][2]),
    )
    hi0, hi1, hi2 = (
        float(bounds[1][0]),
        float(bounds[1][1]),
        float(bounds[1][2]),
    )
    p0_v = min(max(float(p0[0]), lo0), hi0)
    p1_v = min(max(float(p0[1]), lo1), hi1)
    p2_v = min(max(float(p0[2]), lo2), hi2)

    lam = 1e-3
    sigma = max(p2_v * 0.5, 1e-4)
    u = (f_arr - p1_v) / sigma
    u2 = u * u
    e = np.exp(-0.5 * u2)
    g = p0_v * e
    r = y_arr - g
    cost = float(r @ r)
    need_jac = True
    a00 = a01 = a02 = a11 = a12 = a22 = b0 = b1 = b2 = 0.0

    for _ in range(max_iter):
        if need_jac:
            j0 = e
            j1 = g * (u / sigma)
            j2 = g * (u2 / max(p2_v, 2e-4))

            a00 = float(j0 @ j0)
            a01 = float(j0 @ j1)
            a02 = float(j0 @ j2)
            a11 = float(j1 @ j1)
            a12 = float(j1 @ j2)
            a22 = float(j2 @ j2)

            b0 = float(j0 @ r)
            b1 = float(j1 @ r)
            b2 = float(j2 @ r)
            if max(abs(b0), abs(b1), abs(b2)) < 1e-6:
                break
            need_jac = False

        h00 = a00 + lam * (a00 + 1e-6)
        h11 = a11 + lam * (a11 + 1e-6)
        h22 = a22 + lam * (a22 + 1e-6)

        c00 = h11 * h22 - a12 * a12
        c01 = a02 * a12 - a01 * h22
        c02 = a01 * a12 - a02 * h11
        det = h00 * c00 + a01 * c01 + a02 * c02
        if abs(det) < 1e-18:
            break
        inv_det = 1.0 / det
        c11 = h00 * h22 - a02 * a02
        c12 = a01 * a02 - h00 * a12
        c22 = h00 * h11 - a01 * a01

        d0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        d1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        d2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det

        n0 = min(max(p0_v + d0, lo0), hi0)
        n1 = min(max(p1_v + d1, lo1), hi1)
        n2 = min(max(p2_v + d2, lo2), hi2)
        if max(abs(n0 - p0_v), abs(n1 - p1_v), abs(n2 - p2_v)) < 1e-6:
            break

        s_n = max(n2 * 0.5, 1e-4)
        u_n = (f_arr - n1) / s_n
        u2_n = u_n * u_n
        e_n = np.exp(-0.5 * u2_n)
        g_n = n0 * e_n
        r_n = y_arr - g_n
        cost_n = float(r_n @ r_n)

        if cost_n < cost:
            p0_v, p1_v, p2_v = n0, n1, n2
            sigma, u, u2, e, g, r, cost = s_n, u_n, u2_n, e_n, g_n, r_n, cost_n
            lam = max(lam * 0.3, 1e-7)
            need_jac = True
        else:
            lam *= 5.0
            if lam > 1e5:
                break

    return p0_v, p1_v, p2_v


def _batch_masked_linreg(
    x_1d: np.ndarray, y_2d: np.ndarray, mask_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 1D OLS slope and intercept across W masked rows."""
    w = mask_2d.astype(np.float64)
    n = np.maximum(np.sum(w, axis=1), 1.0)
    mx = (w @ x_1d) / n
    my = np.sum(w * y_2d, axis=1) / n
    dx = x_1d[None, :] - mx[:, None]
    dy = y_2d - my[:, None]
    sxx = np.sum(w * dx * dx, axis=1)
    sxy = np.sum(w * dx * dy, axis=1)
    slope = np.where(sxx > 1e-18, sxy / np.maximum(sxx, 1e-18), 0.0)
    intercept = my - slope * mx
    return slope, intercept


def _fit_gaussian_lm_batch(
    f_arr: np.ndarray,
    y_2d: np.ndarray,
    p0_amp: np.ndarray,
    p0_cf: np.ndarray,
    p0_bw: np.ndarray,
    lo_amp: np.ndarray,
    hi_amp: np.ndarray,
    lo_cf: np.ndarray,
    hi_cf: np.ndarray,
    lo_bw: float,
    hi_bw: float,
    active_mask: np.ndarray,
    max_iter: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 3x3 Cramer Levenberg-Marquardt Gaussian solver over W rows."""
    p0_v = np.clip(p0_amp.astype(np.float64), lo_amp, hi_amp)
    p1_v = np.clip(p0_cf.astype(np.float64), lo_cf, hi_cf)
    p2_v = np.clip(p0_bw.astype(np.float64), lo_bw, hi_bw)
    if not np.any(active_mask):
        return p0_v, p1_v, p2_v

    f_row = f_arr[None, :]
    lam = np.full(p0_v.shape, 1e-3, dtype=np.float64)
    active = active_mask.copy()

    sigma = np.maximum(p2_v * 0.5, 1e-4)
    u = (f_row - p1_v[:, None]) / sigma[:, None]
    u2 = u * u
    e = np.exp(-0.5 * np.minimum(u2, 120.0))
    g = p0_v[:, None] * e
    r = y_2d - g
    cost = np.sum(r * r, axis=1)
    need_jac = active.copy()

    w_len = p0_v.shape[0]
    a00 = np.zeros(w_len, dtype=np.float64)
    a01 = np.zeros(w_len, dtype=np.float64)
    a02 = np.zeros(w_len, dtype=np.float64)
    a11 = np.zeros(w_len, dtype=np.float64)
    a12 = np.zeros(w_len, dtype=np.float64)
    a22 = np.zeros(w_len, dtype=np.float64)
    b0 = np.zeros(w_len, dtype=np.float64)
    b1 = np.zeros(w_len, dtype=np.float64)
    b2 = np.zeros(w_len, dtype=np.float64)

    for _ in range(max_iter):
        if not np.any(active):
            break
        if np.any(need_jac):
            j0 = e
            j1 = g * (u / sigma[:, None])
            j2 = g * (u2 / np.maximum(p2_v[:, None], 2e-4))
            a00_n = np.sum(j0 * j0, axis=1)
            a01_n = np.sum(j0 * j1, axis=1)
            a02_n = np.sum(j0 * j2, axis=1)
            a11_n = np.sum(j1 * j1, axis=1)
            a12_n = np.sum(j1 * j2, axis=1)
            a22_n = np.sum(j2 * j2, axis=1)
            b0_n = np.sum(j0 * r, axis=1)
            b1_n = np.sum(j1 * r, axis=1)
            b2_n = np.sum(j2 * r, axis=1)
            a00 = np.where(need_jac, a00_n, a00)
            a01 = np.where(need_jac, a01_n, a01)
            a02 = np.where(need_jac, a02_n, a02)
            a11 = np.where(need_jac, a11_n, a11)
            a12 = np.where(need_jac, a12_n, a12)
            a22 = np.where(need_jac, a22_n, a22)
            b0 = np.where(need_jac, b0_n, b0)
            b1 = np.where(need_jac, b1_n, b1)
            b2 = np.where(need_jac, b2_n, b2)
            grad_max = np.maximum(
                np.abs(b0), np.maximum(np.abs(b1), np.abs(b2))
            )
            active &= ~(need_jac & (grad_max < 1e-6))
            need_jac[:] = False
            if not np.any(active):
                break

        h00 = a00 + lam * (a00 + 1e-6)
        h11 = a11 + lam * (a11 + 1e-6)
        h22 = a22 + lam * (a22 + 1e-6)
        c00 = h11 * h22 - a12 * a12
        c01 = a02 * a12 - a01 * h22
        c02 = a01 * a12 - a02 * h11
        det = h00 * c00 + a01 * c01 + a02 * c02
        singular = np.abs(det) < 1e-18
        active &= ~singular
        if not np.any(active):
            break

        safe_det = np.where(np.abs(det) >= 1e-18, det, 1.0)
        inv_det = np.where(active, 1.0 / safe_det, 0.0)
        c11 = h00 * h22 - a02 * a02
        c12 = a01 * a02 - h00 * a12
        c22 = h00 * h11 - a01 * a01

        d0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        d1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        d2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det

        n0 = np.clip(p0_v + d0, lo_amp, hi_amp)
        n1 = np.clip(p1_v + d1, lo_cf, hi_cf)
        n2 = np.clip(p2_v + d2, lo_bw, hi_bw)
        step_max = np.maximum(
            np.abs(n0 - p0_v),
            np.maximum(np.abs(n1 - p1_v), np.abs(n2 - p2_v)),
        )
        active &= step_max >= 1e-6
        if not np.any(active):
            break

        s_n = np.maximum(n2 * 0.5, 1e-4)
        u_n = (f_row - n1[:, None]) / s_n[:, None]
        u2_n = u_n * u_n
        e_n = np.exp(-0.5 * np.minimum(u2_n, 120.0))
        g_n = n0[:, None] * e_n
        r_n = y_2d - g_n
        cost_n = np.sum(r_n * r_n, axis=1)

        improved = active & (cost_n < cost)
        rejected = active & ~improved
        if np.any(improved):
            p0_v = np.where(improved, n0, p0_v)
            p1_v = np.where(improved, n1, p1_v)
            p2_v = np.where(improved, n2, p2_v)
            sigma = np.where(improved, s_n, sigma)
            m2 = improved[:, None]
            u = np.where(m2, u_n, u)
            u2 = np.where(m2, u2_n, u2)
            e = np.where(m2, e_n, e)
            g = np.where(m2, g_n, g)
            r = np.where(m2, r_n, r)
            cost = np.where(improved, cost_n, cost)
            lam = np.where(improved, np.maximum(lam * 0.3, 1e-7), lam)
            need_jac = improved.copy()
        if np.any(rejected):
            lam = np.where(rejected, lam * 5.0, lam)
            active &= ~(rejected & (lam > 1e5))

    return p0_v, p1_v, p2_v


def _fit_sliding_fooof_batch(
    f_seg: np.ndarray,
    p_batch: np.ndarray,
    f_range: tuple[float, float],
    max_n_peaks: int,
    min_peak_height: float,
    peak_width_limits: tuple[float, float],
    proximity_threshold: float,
    opt_model: str,
    ignore_line_hz: float | None,
) -> tuple[np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    """Vectorized fixed-aperiodic FOOOF across W sliding-window PSD rows.

    Returns `(exponents_w, flattened_w_n, peaks_per_window)` matching scalar
    `fit_fooof(..., aperiodic_mode="fixed", compute_null_bic=False)` while
    evaluating all W windows simultaneously in 2D NumPy.
    """
    low_f, high_f = float(f_range[0]), float(f_range[1])
    mask = (f_seg >= max(0.5, low_f)) & (f_seg <= high_f) & np.isfinite(f_seg)
    n_win = int(p_batch.shape[0])
    if int(np.sum(mask)) < 10 or n_win == 0:
        return (
            np.zeros(n_win, dtype=np.float64),
            np.zeros((n_win, 0), dtype=np.float64),
            [[] for _ in range(n_win)],
        )

    f = np.asarray(f_seg[mask], dtype=np.float64)
    n_freq = int(f.size)
    log_f = np.log10(f)
    log_p = np.log10(np.maximum(p_batch[:, mask], 1e-12)).astype(
        np.float64, copy=True
    )

    if ignore_line_hz is not None and float(ignore_line_hz) >= 40.0:
        line_base = float(ignore_line_hz)
        for mult in (1, 2, 3):
            c_line = line_base * mult
            if c_line - 2.0 <= high_f and c_line + 2.0 >= low_f:
                l_mask = (f >= c_line - 2.0) & (f <= c_line + 2.0)
                if np.any(l_mask) and np.sum(~l_mask) >= 4:
                    f_keep = f[~l_mask]
                    y_keep = log_p[:, ~l_mask]
                    f_q = f[l_mask]
                    hi_i = np.clip(
                        np.searchsorted(f_keep, f_q), 1, f_keep.size - 1
                    )
                    lo_i = hi_i - 1
                    denom = np.maximum(f_keep[hi_i] - f_keep[lo_i], 1e-12)
                    alpha = (f_q - f_keep[lo_i]) / denom
                    log_p[:, l_mask] = (
                        y_keep[:, lo_i] * (1.0 - alpha[None, :])
                        + y_keep[:, hi_i] * alpha[None, :]
                    )

    pb_mask = np.ones((n_win, n_freq), dtype=bool)
    if n_freq >= 12:
        low_limit = min(12.0, float(f[0]) + 0.35 * float(f[-1] - f[0]))
        low_win = f <= low_limit
        if int(np.sum(low_win)) >= 3:
            low_p = log_p[:, low_win]
            low_f_sub = f[low_win]
            idx_max = np.argmax(low_p, axis=1)
            f_turn = low_f_sub[idx_max]
            max_lp = low_p[np.arange(n_win), idx_max]
            has_roll = (f_turn > float(f[0])) & ((max_lp - log_p[:, 0]) > 0.45)
            cand_m = f[None, :] >= f_turn[:, None]
            use_c = has_roll & (np.sum(cand_m, axis=1) >= 8)
            pb_mask = np.where(use_c[:, None], cand_m, True)

    first_pb_idx = np.argmax(pb_mask, axis=1)
    has_any_pb = np.any(pb_mask, axis=1)
    f_min_peak_w = np.where(has_any_pb, f[first_pb_idx], low_f)

    # 1. Initial 65th-percentile floor aperiodic fit
    s0, b0 = _batch_masked_linreg(log_f, log_p, pb_mask)
    if n_freq >= 10:
        res_init = log_p - (s0[:, None] * log_f[None, :] + b0[:, None])
        res_pb = np.where(pb_mask, res_init, np.nan)
        p65 = np.nanpercentile(res_pb, 65.0, axis=1)
        floor_m = pb_mask & (res_init <= p65[:, None])
        ok_fl = np.sum(floor_m, axis=1) >= 6
        sf, bf = _batch_masked_linreg(log_f, log_p, floor_m)
        s0 = np.where(ok_fl, sf, s0)
        b0 = np.where(ok_fl, bf, b0)

    ap_init = s0[:, None] * log_f[None, :] + b0[:, None]
    residual = np.where(pb_mask, log_p - ap_init, 0.0)

    min_w = max(0.2, float(peak_width_limits[0]))
    max_w = max(min_w + 0.5, float(peak_width_limits[1]))
    min_h = max(0.01, float(min_peak_height))
    prox_sd = max(0.0, float(proximity_threshold))
    max_k = max(1, min(int(max_n_peaks), 8))

    # 2. Vectorized iterative Gaussian extraction across all W windows
    raw_cf = np.zeros((n_win, max_k), dtype=np.float64)
    raw_pw = np.zeros((n_win, max_k), dtype=np.float64)
    raw_bw = np.zeros((n_win, max_k), dtype=np.float64)
    raw_valid = np.zeros((n_win, max_k), dtype=bool)
    still_searching = np.ones(n_win, dtype=bool)
    f_row = f[None, :]

    for k_i in range(max_k):
        pos_res = np.maximum(0.0, residual)
        max_pos = np.max(pos_res, axis=1)
        active_k = still_searching & (max_pos >= min_h)
        if not np.any(active_k):
            break
        cand_idx = np.argmax(pos_res, axis=1)
        cf_init = f[cand_idx]
        amp_init = max_pos
        bw_init = np.full(n_win, float(np.clip(3.0, min_w, max_w)))
        lo_a = np.full(n_win, min_h * 0.5)
        hi_a = amp_init * 2.5 + 0.1
        lo_c = np.maximum(f_min_peak_w, cf_init - 3.5)
        hi_c = np.minimum(high_f, cf_init + 3.5)

        amp_f, cf_f, bw_f = _fit_gaussian_lm_batch(
            f,
            pos_res,
            amp_init,
            cf_init,
            bw_init,
            lo_a,
            hi_a,
            lo_c,
            hi_c,
            min_w,
            max_w,
            active_k,
        )
        ok_k = active_k & (amp_f >= min_h)
        still_searching &= ok_k
        raw_cf[:, k_i] = np.where(ok_k, cf_f, 0.0)
        raw_pw[:, k_i] = np.where(ok_k, amp_f, 0.0)
        raw_bw[:, k_i] = np.where(ok_k, bw_f, min_w)
        raw_valid[:, k_i] = ok_k
        if np.any(ok_k):
            sig_k = np.maximum(bw_f * 0.5, 1e-4)[:, None]
            g_k = amp_f[:, None] * np.exp(
                -0.5 * np.minimum(((f_row - cf_f[:, None]) / sig_k) ** 2, 120.0)
            )
            residual = np.where(ok_k[:, None], residual - g_k, residual)

    # 3. Sort candidate peaks by power & apply proximity deduplication in 2D
    ord_raw = np.argsort(-np.where(raw_valid, raw_pw, -1e9), axis=1)
    k_cf = np.take_along_axis(raw_cf, ord_raw, axis=1)
    k_pw = np.take_along_axis(raw_pw, ord_raw, axis=1)
    k_bw = np.take_along_axis(raw_bw, ord_raw, axis=1)
    k_ok = np.take_along_axis(raw_valid, ord_raw, axis=1)
    if prox_sd > 0.0:
        for j_i in range(1, max_k):
            for p_i in range(j_i):
                too_cl = k_ok[:, p_i] & (
                    np.abs(k_cf[:, j_i] - k_cf[:, p_i])
                    < prox_sd * np.maximum(k_bw[:, p_i] * 0.5, 1e-3)
                )
                k_ok[:, j_i] &= ~too_cl
    comp_ord = np.argsort(~k_ok, axis=1, kind="stable")
    kept_cf = np.take_along_axis(k_cf, comp_ord, axis=1)
    kept_pw = np.take_along_axis(k_pw, comp_ord, axis=1)
    kept_bw = np.take_along_axis(k_bw, comp_ord, axis=1)
    kept_ok = np.take_along_axis(k_ok, comp_ord, axis=1)
    kept_counts = np.sum(kept_ok, axis=1)
    max_kept = int(np.max(kept_counts)) if n_win > 0 else 0

    pb_counts = np.sum(pb_mask, axis=1)
    use_pb_eval = pb_counts >= 8
    n_pts_w = np.where(use_pb_eval, pb_counts, n_freq).astype(np.float64)
    eval_mask = np.where(use_pb_eval[:, None], pb_mask, True)

    def _materialize_peaks(
        cf_2d: np.ndarray,
        pw_2d: np.ndarray,
        bw_2d: np.ndarray,
        ok_2d: np.ndarray,
    ) -> list[list[dict[str, float]]]:
        pks_out: list[list[dict[str, float]]] = []
        for w_i in range(n_win):
            vm = ok_2d[w_i]
            if not np.any(vm):
                pks_out.append([])
                continue
            cfs_r = cf_2d[w_i, vm]
            pws_r = pw_2d[w_i, vm]
            bws_r = bw_2d[w_i, vm]
            ord_f = np.argsort(cfs_r)
            pks_out.append(
                [
                    {
                        "cf": round(float(cfs_r[i_f]), 2),
                        "pw": round(float(pws_r[i_f]), 4),
                        "pw_db": round(10.0 * float(pws_r[i_f]), 2),
                        "bw": round(float(bws_r[i_f]), 2),
                        "sd": round(float(bws_r[i_f]) * 0.5, 2),
                    }
                    for i_f in ord_f
                ]
            )
        return pks_out

    def _eval_k_subset_batch(
        k_cap: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if k_cap <= 0:
            s_sub, b_sub = _batch_masked_linreg(log_f, log_p, pb_mask)
            ap_sub = s_sub[:, None] * log_f[None, :] + b_sub[:, None]
            flat_sub = log_p - ap_sub
            err_m = np.where(eval_mask, flat_sub, 0.0)
            rss = np.sum(err_m * err_m, axis=1)
            mse = np.maximum(rss / np.maximum(n_pts_w, 1.0), 1e-12)
            bic = n_pts_w * np.log(mse) + 2.0 * np.log(np.maximum(n_pts_w, 2.0))
            empty_f = np.zeros((n_win, 0), dtype=np.float64)
            empty_b = np.zeros((n_win, 0), dtype=bool)
            return -s_sub, flat_sub, bic, empty_f, empty_f, empty_f, empty_b

        sub_cf = kept_cf[:, :k_cap]
        sub_pw = kept_pw[:, :k_cap]
        sub_bw = kept_bw[:, :k_cap]
        sub_has = kept_ok[:, :k_cap]
        init_curve = np.zeros((n_win, n_freq), dtype=np.float64)
        for j_i in range(k_cap):
            hm = sub_has[:, j_i]
            if np.any(hm):
                sig_j = np.maximum(sub_bw[:, j_i] * 0.5, 1e-4)[:, None]
                g_j = sub_pw[:, j_i][:, None] * np.exp(
                    -0.5
                    * np.minimum(
                        ((f_row - sub_cf[:, j_i][:, None]) / sig_j) ** 2, 120.0
                    )
                )
                init_curve = np.where(hm[:, None], init_curve + g_j, init_curve)

        s_sub, b_sub = _batch_masked_linreg(log_f, log_p - init_curve, pb_mask)
        ap_sub = s_sub[:, None] * log_f[None, :] + b_sub[:, None]
        flat_sub = log_p - ap_sub
        flat_rem = np.where(pb_mask, flat_sub, 0.0)

        ref_cf = np.zeros((n_win, k_cap), dtype=np.float64)
        ref_pw = np.zeros((n_win, k_cap), dtype=np.float64)
        ref_bw = np.zeros((n_win, k_cap), dtype=np.float64)
        ref_ok = np.zeros((n_win, k_cap), dtype=bool)

        for j_i in range(k_cap):
            hm = sub_has[:, j_i]
            if not np.any(hm):
                continue
            win_half = np.maximum(1.2, 0.5 * sub_bw[:, j_i])
            loc_m = pb_mask & (
                np.abs(f_row - sub_cf[:, j_i][:, None]) <= win_half[:, None]
            )
            has_loc = hm & np.any(loc_m, axis=1)
            loc_vals = np.where(loc_m, flat_rem, -1e9)
            loc_max = np.max(loc_vals, axis=1)
            act_j = has_loc & (loc_max >= min_h * 0.75)
            if not np.any(act_j):
                continue
            loc_idx = np.argmax(loc_vals, axis=1)
            cf_seed = f[loc_idx]
            amp_seed = np.maximum(min_h, loc_max)
            bw_seed = np.clip(sub_bw[:, j_i], min_w, max_w)
            pos_tgt = np.maximum(0.0, flat_rem)
            lo_a = np.full(n_win, min_h * 0.8)
            hi_a = np.maximum(amp_seed * 2.0, min_h + 0.1)
            lo_c = np.maximum(f_min_peak_w, cf_seed - 2.5)
            hi_c = np.minimum(high_f, cf_seed + 2.5)

            amp_r, cf_r, bw_r = _fit_gaussian_lm_batch(
                f,
                pos_tgt,
                amp_seed,
                cf_seed,
                bw_seed,
                lo_a,
                hi_a,
                lo_c,
                hi_c,
                min_w,
                max_w,
                act_j,
            )
            chk_w = np.maximum(0.8, 0.25 * bw_r)
            chk_m = np.abs(f_row - cf_r[:, None]) <= chk_w[:, None]
            emp_v = np.where(
                np.any(chk_m, axis=1),
                np.max(np.where(chk_m, flat_sub, -1e9), axis=1),
                -1.0,
            )
            valid_j = act_j & (amp_r >= min_h) & (emp_v >= min_h * 0.65)
            amp_clamped = np.minimum(amp_r, np.maximum(min_h, emp_v * 1.15))
            ref_cf[:, j_i] = np.where(valid_j, cf_r, 0.0)
            ref_pw[:, j_i] = np.where(valid_j, amp_clamped, 0.0)
            ref_bw[:, j_i] = np.where(valid_j, bw_r, min_w)
            ref_ok[:, j_i] = valid_j
            if np.any(valid_j):
                sig_r = np.maximum(bw_r * 0.5, 1e-4)[:, None]
                g_r = amp_clamped[:, None] * np.exp(
                    -0.5
                    * np.minimum(((f_row - cf_r[:, None]) / sig_r) ** 2, 120.0)
                )
                flat_rem = np.where(valid_j[:, None], flat_rem - g_r, flat_rem)

        ord_r = np.argsort(-np.where(ref_ok, ref_pw, -1e9), axis=1)
        d_cf = np.take_along_axis(ref_cf, ord_r, axis=1)
        d_pw = np.take_along_axis(ref_pw, ord_r, axis=1)
        d_bw = np.take_along_axis(ref_bw, ord_r, axis=1)
        d_ok = np.take_along_axis(ref_ok, ord_r, axis=1)
        pks_curve = np.zeros((n_win, n_freq), dtype=np.float64)
        for j_i in range(k_cap):
            if prox_sd > 0.0 and j_i > 0:
                for p_i in range(j_i):
                    too_c = d_ok[:, p_i] & (
                        np.abs(d_cf[:, j_i] - d_cf[:, p_i])
                        < prox_sd * np.maximum(d_bw[:, p_i] * 0.5, 1e-3)
                    )
                    d_ok[:, j_i] &= ~too_c
            ok_m = d_ok[:, j_i]
            if np.any(ok_m):
                sig_v = np.maximum(d_bw[:, j_i] * 0.5, 1e-4)[:, None]
                g_v = d_pw[:, j_i][:, None] * np.exp(
                    -0.5
                    * np.minimum(
                        ((f_row - d_cf[:, j_i][:, None]) / sig_v) ** 2, 120.0
                    )
                )
                pks_curve = np.where(ok_m[:, None], pks_curve + g_v, pks_curve)

        s_pol, b_pol = _batch_masked_linreg(log_f, log_p - pks_curve, pb_mask)
        ap_pol = s_pol[:, None] * log_f[None, :] + b_pol[:, None]
        flat_final = log_p - ap_pol

        final_pks_curve = np.zeros((n_win, n_freq), dtype=np.float64)
        for j_i in range(k_cap):
            ok_m = d_ok[:, j_i]
            if not np.any(ok_m):
                continue
            chk_w = np.maximum(0.8, 0.25 * d_bw[:, j_i])
            chk_m = np.abs(f_row - d_cf[:, j_i][:, None]) <= chk_w[:, None]
            emp_v = np.where(
                np.any(chk_m, axis=1),
                np.max(np.where(chk_m, flat_final, -1e9), axis=1),
                -1.0,
            )
            ok_f = ok_m & (emp_v >= min_h * 0.60)
            pw_adj = np.clip(emp_v, min_h, np.maximum(min_h, d_pw[:, j_i]))
            d_ok[:, j_i] = ok_f
            d_pw[:, j_i] = np.where(ok_f, pw_adj, 0.0)
            if np.any(ok_f):
                sig_v = np.maximum(d_bw[:, j_i] * 0.5, 1e-4)[:, None]
                g_v = pw_adj[:, None] * np.exp(
                    -0.5
                    * np.minimum(
                        ((f_row - d_cf[:, j_i][:, None]) / sig_v) ** 2, 120.0
                    )
                )
                final_pks_curve = np.where(
                    ok_f[:, None], final_pks_curve + g_v, final_pks_curve
                )

        n_valid_w = np.sum(d_ok, axis=1).astype(np.float64)
        err_vec = flat_final - final_pks_curve
        err_m = np.where(eval_mask, err_vec, 0.0)
        rss = np.sum(err_m * err_m, axis=1)
        mse = np.maximum(rss / np.maximum(n_pts_w, 1.0), 1e-12)
        n_params = 2.0 + 3.0 * n_valid_w
        bic = n_pts_w * np.log(mse) + n_params * np.log(
            np.maximum(n_pts_w, 2.0)
        )
        return -s_pol, flat_final, bic, d_cf, d_pw, d_bw, d_ok

    use_bic_sel = str(opt_model).lower() in (
        "ms-specparam",
        "bic",
        "model_selection",
        "model selection",
    )
    if max_kept == 0:
        exp_0, flat_0, _, _, _, _, _ = _eval_k_subset_batch(0)
        return exp_0, flat_0, [[] for _ in range(n_win)]

    if not use_bic_sel:
        exp_k, flat_k, _, cf_k, pw_k, bw_k, ok_k = _eval_k_subset_batch(
            max_kept
        )
        return exp_k, flat_k, _materialize_peaks(cf_k, pw_k, bw_k, ok_k)

    cand_evals = [_eval_k_subset_batch(k_c) for k_c in range(max_kept + 1)]
    bic_mat = np.column_stack([ev[2] for ev in cand_evals])
    # Match Python `min(candidates, key=...)` tie-break (`<=` keeps first/null)
    best_k = np.zeros(n_win, dtype=int)
    best_bic = bic_mat[:, 0].copy()
    for k_c in range(1, max_kept + 1):
        has_k = kept_counts >= k_c
        better = has_k & (bic_mat[:, k_c] < best_bic)
        best_k = np.where(better, k_c, best_k)
        best_bic = np.where(better, bic_mat[:, k_c], best_bic)

    out_exp = np.empty(n_win, dtype=np.float64)
    out_flat = np.empty((n_win, n_freq), dtype=np.float64)
    sel_cf = np.zeros((n_win, max_kept), dtype=np.float64)
    sel_pw = np.zeros((n_win, max_kept), dtype=np.float64)
    sel_bw = np.zeros((n_win, max_kept), dtype=np.float64)
    sel_ok = np.zeros((n_win, max_kept), dtype=bool)
    for k_c, (exp_c, flat_c, _, cf_c, pw_c, bw_c, ok_c) in enumerate(
        cand_evals
    ):
        sel_m = best_k == k_c
        if np.any(sel_m):
            out_exp[sel_m] = exp_c[sel_m]
            out_flat[sel_m] = flat_c[sel_m]
            if k_c > 0:
                sel_cf[sel_m, :k_c] = cf_c[sel_m]
                sel_pw[sel_m, :k_c] = pw_c[sel_m]
                sel_bw[sel_m, :k_c] = bw_c[sel_m]
                sel_ok[sel_m, :k_c] = ok_c[sel_m]
    return out_exp, out_flat, _materialize_peaks(sel_cf, sel_pw, sel_bw, sel_ok)


def _classify_canonical_band(cf: float) -> str:
    """Assign a peak center frequency (Hz) to its canonical oscillation band."""
    return classify_oscillation_band(cf, short=False)


def _detect_passband_mask(f: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    """Detect low-frequency high-pass filter stopband roll-off bins.

    Detects if the lowest frequencies in `f` lie inside a steep high-pass filter
    stopband roll-off (where log10-power starts deeply negative at `f[0]` and
    rises sharply by >0.45 Bels / 4.5 dB into the passband). Excluding high-pass
    stopband bins prevents low-frequency filter roll-off from pulling down the
    1/f^chi regression line in log10(f) space or flipping chi negative.
    """
    pb_mask = np.ones_like(f, dtype=bool)
    if f.size < 12:
        return pb_mask
    low_limit = min(12.0, float(f[0]) + 0.35 * float(f[-1] - f[0]))
    low_win = f <= low_limit
    if np.sum(low_win) >= 3:
        low_p = log_p[low_win]
        low_f_sub = f[low_win]
        idx_max = int(np.argmax(low_p))
        f_turn = float(low_f_sub[idx_max])
        # If f[0] is attenuated by more than 0.45 log10 Bels (4.5 dB) below the
        # low-frequency turnover, treat f < f_turn as high-pass filter roll-off
        # and anchor the 1/f fit on f >= f_turn.
        if f_turn > float(f[0]) and float(low_p[idx_max] - low_p[0]) > 0.45:
            cand_mask = f >= f_turn
            if np.sum(cand_mask) >= 8:
                pb_mask = cand_mask
    return pb_mask


def _fit_aperiodic_curve(
    f: np.ndarray,
    log_p: np.ndarray,
    aperiodic_mode: str = "fixed",
    passband_mask: np.ndarray | None = None,
    robust_floor: bool = False,
) -> tuple[np.ndarray, float, float, float, float]:
    """Fit aperiodic background in log10-power space.

      - 'fixed': L(f) = b - chi * log10(f)
      - 'knee':  L(f) = b - log10(k + f^chi)
    Evaluates the fitted curve across all `f`, while anchoring parameter
    estimation on `passband_mask` (if provided) and optionally refining on the
    lower 65th-percentile floor (`robust_floor=True`) so narrowband oscillatory
    peaks do not bias the initial 1/f fit.
    Returns `(aperiodic_curve, offset_b, exponent_chi, knee_k, knee_freq_hz)`.
    """
    log_f = np.log10(np.maximum(f, 1e-6))
    if passband_mask is not None and np.sum(passband_mask) >= 6:
        f_fit = f[passband_mask]
        log_f_fit = log_f[passband_mask]
        log_p_fit = log_p[passband_mask]
    else:
        f_fit = f
        log_f_fit = log_f
        log_p_fit = log_p

    s0, b0 = _fast_linreg_1d(log_f_fit, log_p_fit)
    if robust_floor and log_f_fit.size >= 10:
        res_init = log_p_fit - (s0 * log_f_fit + b0)
        floor_mask = res_init <= np.percentile(res_init, 65.0)
        if np.sum(floor_mask) >= 6:
            s0, b0 = _fast_linreg_1d(
                log_f_fit[floor_mask], log_p_fit[floor_mask]
            )

    offset_init = float(b0)
    exp_init = float(-s0)
    ap_fixed = s0 * log_f + b0

    if str(aperiodic_mode).lower() != "knee" or f_fit.size < 8:
        return ap_fixed, offset_init, exp_init, 0.0, 0.0

    def _knee_model(
        freq_arr: np.ndarray, b_val: float, exp_val: float, k_val: float
    ) -> np.ndarray:
        safe_f = np.power(np.maximum(freq_arr, 1e-6), exp_val)
        return b_val - np.log10(np.maximum(1e-12, k_val + safe_f))

    try:
        p0 = [offset_init, float(np.clip(exp_init, 0.1, 5.0)), 1.0]
        bounds = ([offset_init - 5.0, 0.0, 0.0], [offset_init + 5.0, 6.0, 1e5])
        popt, _ = curve_fit(
            _knee_model, f_fit, log_p_fit, p0=p0, bounds=bounds, maxfev=800
        )
        b_fit, exp_fit, k_fit = float(popt[0]), float(popt[1]), float(popt[2])
        ap_knee = _knee_model(f, b_fit, exp_fit, k_fit)
        knee_freq = (
            float(np.power(max(k_fit, 0.0), 1.0 / max(exp_fit, 0.1)))
            if k_fit > 1e-6
            else 0.0
        )
        return ap_knee, b_fit, exp_fit, k_fit, round(knee_freq, 2)
    except (RuntimeError, ValueError, TypeError, FloatingPointError):
        return ap_fixed, offset_init, exp_init, 0.0, 0.0


def fit_fooof(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_range: tuple[float, float] = (2.0, 45.0),
    max_n_peaks: int = 4,
    min_peak_height: float = 0.08,
    peak_width_limits: tuple[float, float] = (1.5, 12.0),
    proximity_threshold: float = 2.0,
    aperiodic_mode: str = "fixed",
    opt_model: str = "default",
    ignore_line_hz: float | None = None,
    sort_peaks_by: str = "frequency",
    compute_null_bic: bool = True,
) -> dict[str, Any]:
    r"""Parameterize neural PSD into $1/f^\chi$ aperiodic and Gaussian peaks.

    Implements FOOOF / SpecParam and `ms-specparam` BIC model selection
    (Donoghue et al., *Nat. Neurosci.* 2020; Wilson et al., 2024) on LFP
    power spectral densities ($\mu\text{V}^2/\text{Hz}$ at `250 Hz` or
    `Percept LFP LSB / a.u.`):
      - Automatically masks low-frequency high-pass filter stopband roll-off so
        hardware `0.5–1.0 Hz` HPFs never bias the $1/f^\chi$ slope.
      - Fits fixed ($b - \chi \log_{10} f$) or knee ($b - \log_{10}(k +
        f^\chi)$) aperiodic backgrounds and iterative bounded Levenberg-
        Marquardt Gaussian peaks (`cf` in `Hz`, `pw` in $\log_{10}$ Bels and
        `pw_db = 10 * pw` in `dB`, `bw` in `Hz`).
      - Reports $R^2$, MSE, MAE, BIC, and Bayes Factor $BF_{01}$ against the
        aperiodic-only null model.

    Args:
        freqs: 1D frequency vector in `Hz`.
        psd: 1D linear power spectral density array ($\mu\text{V}^2/\text{Hz}$).
        f_range: Fitting frequency bounds `(low_hz, high_hz)` in `Hz`
            (default `(2.0, 45.0)`).
        max_n_peaks: Maximum number of periodic Gaussian peaks to extract
            (default `4`).
        min_peak_height: Minimum periodic peak height in $\log_{10}$ Bels
            (`0.08` Bels = `0.8 dB`).
        peak_width_limits: Allowed Gaussian full-width `(min_bw_hz, max_bw_hz)`
            in `Hz` (default `(1.5, 12.0)`).
        proximity_threshold: Minimum peak separation in Gaussian standard
            deviations (`SD = BW / 2`, default `2.0`).
        aperiodic_mode: Aperiodic formulation (`"fixed"` or `"knee"`).
        opt_model: Peak-count selection mode (`"default"` greedy threshold or
            `"ms-specparam"` BIC model selection).
        ignore_line_hz: Optional mains frequency (`50.0` or `60.0 Hz`) whose
            `+/- 2 Hz` harmonics are interpolated in log-PSD before fitting.
        sort_peaks_by: Sort order for returned peaks (`"frequency"` or
            `"power"`).

    Returns:
        Dictionary with `success`, `freqs` (`Hz`), `psd`
        ($\mu\text{V}^2/\text{Hz}$), `offset` ($\log_{10}$ Bels), `exponent`
        ($\chi$), `knee`, `knee_freq` (`Hz`), `aperiodic_curve`, `peaks_curve`,
        `flattened`, `peaks` (`cf` in `Hz`, `pw` in Bels, `pw_db` in `dB`, `bw`
        in `Hz`, `band`), and fit metrics (`r2`, `mse`, `mae`, `bic`, `bf_01`).
    """
    freqs = np.asarray(freqs, dtype=float).ravel()
    psd = np.asarray(psd, dtype=float).ravel()

    low_f = max(0.5, float(f_range[0]))
    high_f = float(f_range[1])
    mask = (freqs >= low_f) & (freqs <= high_f)
    if np.sum(mask) < 10:
        return {
            "success": False,
            "error": "Insufficient frequency points in range",
            "peaks": [],
            "r2": 0.0,
            "mse": 0.0,
            "mae": 0.0,
            "exponent": 0.0,
            "offset": 0.0,
            "knee": 0.0,
            "knee_freq": 0.0,
        }

    f = freqs[mask].copy()
    p = np.maximum(psd[mask].copy(), 1e-12)
    log_f = np.log10(f)
    log_p = np.log10(p)

    # Optional power-line frequency interpolation (e.g. 50±2 or 60±2 Hz)
    if ignore_line_hz is not None and float(ignore_line_hz) >= 40.0:
        line_base = float(ignore_line_hz)
        for mult in (1, 2, 3):
            center_line = line_base * mult
            if center_line - 2.0 <= high_f and center_line + 2.0 >= low_f:
                line_mask = (f >= center_line - 2.0) & (f <= center_line + 2.0)
                if np.any(line_mask) and np.sum(~line_mask) >= 4:
                    log_p[line_mask] = np.interp(
                        f[line_mask], f[~line_mask], log_p[~line_mask]
                    )
                    p = np.power(10.0, log_p)

    # Detect passband mask to prevent low-frequency high-pass roll-off bias
    pb_mask = _detect_passband_mask(f, log_p)
    f_min_peak = float(f[pb_mask][0]) if np.any(pb_mask) else low_f

    # 1. Initial robust aperiodic fit on the unattenuated passband floor
    aperiodic_init, _, _, _, _ = _fit_aperiodic_curve(
        f,
        log_p,
        aperiodic_mode=aperiodic_mode,
        passband_mask=pb_mask,
        robust_floor=True,
    )
    flat_residual = log_p - aperiodic_init

    # 2. Iterative Gaussian peak extraction within the passband
    raw_peaks: list[dict[str, Any]] = []
    residual = np.where(pb_mask, flat_residual, 0.0).copy()
    min_w = max(0.2, float(peak_width_limits[0]))
    max_w = max(min_w + 0.5, float(peak_width_limits[1]))
    min_h = max(0.01, float(min_peak_height))
    prox_sd = max(0.0, float(proximity_threshold))

    for _ in range(max(1, int(max_n_peaks))):
        pos_residual = np.maximum(0.0, residual)
        if np.max(pos_residual) < min_h:
            break

        cand_idx = int(np.argmax(pos_residual))
        cf_init = float(f[cand_idx])
        amp_init = float(pos_residual[cand_idx])
        bw_init = float(np.clip(3.0, min_w, max_w))

        p0 = [amp_init, cf_init, bw_init]
        bounds = (
            [min_h * 0.5, max(f_min_peak, cf_init - 3.5), min_w],
            [amp_init * 2.5 + 0.1, min(high_f, cf_init + 3.5), max_w],
        )

        try:
            amp_fit, cf_fit, bw_fit = _fit_gaussian_lm(
                f, pos_residual, p0=p0, bounds=bounds
            )
        except (RuntimeError, ValueError, TypeError, FloatingPointError):
            amp_fit, cf_fit, bw_fit = amp_init, cf_init, bw_init

        if amp_fit >= min_h:
            raw_peaks.append(
                {
                    "cf": cf_fit,
                    "pw": amp_fit,
                    "bw": bw_fit,
                    "sd": bw_fit / 2.0,
                }
            )
            residual -= gaussian(f, amp_fit, cf_fit, bw_fit)
        else:
            break

    # 3. Apply Proximity Threshold (discard smaller peaks within prox_sd * SD)
    peaks_by_power = sorted(raw_peaks, key=lambda x: x["pw"], reverse=True)
    kept_peaks: list[dict[str, Any]] = []
    for cand in peaks_by_power:
        too_close = False
        if prox_sd > 0.0:
            for larger in kept_peaks:
                if abs(cand["cf"] - larger["cf"]) < prox_sd * max(
                    larger["sd"], 1e-3
                ):
                    too_close = True
                    break
        if not too_close:
            kept_peaks.append(cand)

    # 4. Self-consistent SpecParam Peak-Subtracted Aperiodic Refit & Validation
    #    (Never cuts frequency holes with a boolean mask, and guarantees every
    #     retained Gaussian peak is re-fitted and validated directly against the
    #     final flattened spectrum `log_p - ap_sub`.)
    n_pts = int(np.sum(pb_mask)) if np.sum(pb_mask) >= 8 else int(f.size)
    k_ap = 3 if str(aperiodic_mode).lower() == "knee" else 2

    def _eval_subset(subset_peaks: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset_peaks:
            ap_sub, b_sub, exp_sub, k_sub, kf_sub = _fit_aperiodic_curve(
                f,
                log_p,
                aperiodic_mode=aperiodic_mode,
                passband_mask=pb_mask,
                robust_floor=False,
            )
            peaks_curve_sub = np.zeros_like(f, dtype=float)
            valid_peaks: list[dict[str, Any]] = []
        else:
            # Step A: Subtract candidate Gaussians from log_p and refit 1/f
            init_pks_curve = np.zeros_like(f, dtype=float)
            for pk in subset_peaks:
                init_pks_curve += gaussian(f, pk["pw"], pk["cf"], pk["bw"])
            ap_sub, b_sub, exp_sub, k_sub, kf_sub = _fit_aperiodic_curve(
                f,
                log_p - init_pks_curve,
                aperiodic_mode=aperiodic_mode,
                passband_mask=pb_mask,
                robust_floor=False,
            )

            # Step B: Re-fit & validate each candidate peak against flat_sub
            flat_sub = log_p - ap_sub
            flat_rem = np.where(pb_mask, flat_sub, 0.0).copy()
            valid_peaks = []
            for pk in subset_peaks:
                win_half = max(1.2, 0.5 * float(pk["bw"]))
                loc_mask = pb_mask & (np.abs(f - float(pk["cf"])) <= win_half)
                if not np.any(loc_mask):
                    continue
                loc_max = float(np.max(flat_rem[loc_mask]))
                # Discard candidates where flattened spectrum is below threshold
                if loc_max < min_h * 0.75:
                    continue
                loc_idx = int(np.argmax(np.where(loc_mask, flat_rem, -1e9)))
                cf_seed = float(f[loc_idx])
                amp_seed = max(min_h, loc_max)
                bw_seed = float(np.clip(pk["bw"], min_w, max_w))
                pos_target = np.maximum(0.0, flat_rem)
                try:
                    amp_r, cf_r, bw_r = _fit_gaussian_lm(
                        f,
                        pos_target,
                        p0=[amp_seed, cf_seed, bw_seed],
                        bounds=(
                            [
                                min_h * 0.8,
                                max(f_min_peak, cf_seed - 2.5),
                                min_w,
                            ],
                            [
                                max(amp_seed * 2.0, min_h + 0.1),
                                min(high_f, cf_seed + 2.5),
                                max_w,
                            ],
                        ),
                    )
                except (
                    RuntimeError,
                    ValueError,
                    TypeError,
                    FloatingPointError,
                ):
                    amp_r, cf_r, bw_r = amp_seed, cf_seed, bw_seed

                # Verify empirical flattened spectrum at refitted CF is positive
                chk_mask = np.abs(f - cf_r) <= max(0.8, 0.25 * bw_r)
                emp_peak_val = (
                    float(np.max(flat_sub[chk_mask]))
                    if np.any(chk_mask)
                    else -1.0
                )
                if amp_r >= min_h and emp_peak_val >= min_h * 0.65:
                    # Clamp amplitude so Gaussian never overshoots empirical
                    # peak
                    amp_r = min(amp_r, max(min_h, emp_peak_val * 1.15))
                    valid_peaks.append(
                        {
                            "cf": cf_r,
                            "pw": amp_r,
                            "bw": bw_r,
                            "sd": bw_r / 2.0,
                        }
                    )
                    flat_rem -= gaussian(f, amp_r, cf_r, bw_r)

            # Reapply proximity threshold on validated peaks
            valid_peaks.sort(key=lambda x: x["pw"], reverse=True)
            dedup_peaks: list[dict[str, Any]] = []
            for cand in valid_peaks:
                too_close = False
                if prox_sd > 0.0:
                    for larger in dedup_peaks:
                        if abs(cand["cf"] - larger["cf"]) < prox_sd * max(
                            larger["sd"], 1e-3
                        ):
                            too_close = True
                            break
                if not too_close:
                    dedup_peaks.append(cand)
            valid_peaks = dedup_peaks

            peaks_curve_sub = np.zeros_like(f, dtype=float)
            for pk in valid_peaks:
                peaks_curve_sub += gaussian(f, pk["pw"], pk["cf"], pk["bw"])

            # Final self-consistent aperiodic polish on peak-subtracted spectrum
            ap_sub, b_sub, exp_sub, k_sub, kf_sub = _fit_aperiodic_curve(
                f,
                log_p - peaks_curve_sub,
                aperiodic_mode=aperiodic_mode,
                passband_mask=pb_mask,
                robust_floor=False,
            )
            # Final check that every peak remains above min_h on polished flat
            flat_final = log_p - ap_sub
            final_valid_peaks: list[dict[str, Any]] = []
            peaks_curve_sub = np.zeros_like(f, dtype=float)
            for pk in valid_peaks:
                chk_m = np.abs(f - pk["cf"]) <= max(0.8, 0.25 * pk["bw"])
                emp_v = (
                    float(np.max(flat_final[chk_m])) if np.any(chk_m) else -1.0
                )
                if emp_v >= min_h * 0.60:
                    pk_pw_adj = float(
                        np.clip(emp_v, min_h, max(min_h, pk["pw"]))
                    )
                    pk_clean = {
                        "cf": pk["cf"],
                        "pw": pk_pw_adj,
                        "bw": pk["bw"],
                        "sd": pk["bw"] / 2.0,
                    }
                    final_valid_peaks.append(pk_clean)
                    peaks_curve_sub += gaussian(
                        f, pk_clean["pw"], pk_clean["cf"], pk_clean["bw"]
                    )
            valid_peaks = final_valid_peaks

        mod_sub = ap_sub + peaks_curve_sub
        err_vec = log_p - mod_sub
        err_eval = err_vec[pb_mask] if np.sum(pb_mask) >= 8 else err_vec
        log_p_eval = log_p[pb_mask] if np.sum(pb_mask) >= 8 else log_p
        rss = float(np.sum(err_eval**2))
        mse = max(rss / max(n_pts, 1), 1e-12)
        mae = float(np.mean(np.abs(err_eval)))
        ss_tot = float(np.sum((log_p_eval - np.mean(log_p_eval)) ** 2))
        r2_val = float(1.0 - (rss / ss_tot)) if ss_tot > 0 else 0.0
        n_params = k_ap + 3 * len(valid_peaks)
        bic_val = float(n_pts * np.log(mse) + n_params * np.log(max(n_pts, 2)))
        return {
            "peaks": valid_peaks,
            "ap_curve": ap_sub,
            "peaks_curve": peaks_curve_sub,
            "modeled_log": mod_sub,
            "offset": b_sub,
            "exponent": exp_sub,
            "knee": k_sub,
            "knee_freq": kf_sub,
            "r2": r2_val,
            "mse": float(rss / max(n_pts, 1)),
            "mae": mae,
            "freq_error": np.abs(err_vec),
            "bic": bic_val,
        }

    use_bic_sel = str(opt_model).lower() in (
        "ms-specparam",
        "bic",
        "model_selection",
        "model selection",
    )
    if use_bic_sel:
        null_eval = _eval_subset([])
        bic_null = null_eval["bic"]
        candidates = [null_eval] + [
            _eval_subset(kept_peaks[:k]) for k in range(1, len(kept_peaks) + 1)
        ]
        chosen = min(candidates, key=lambda c: c["bic"])
    elif compute_null_bic:
        null_eval = _eval_subset([])
        bic_null = null_eval["bic"]
        chosen = _eval_subset(kept_peaks)
    else:
        chosen = _eval_subset(kept_peaks)
        bic_null = chosen["bic"]

    # Bayes Factor BF_01 comparing selected model against aperiodic-only null
    # (Wilson et al., 2024): BF_01 < 1 favors periodic oscillations over null;
    # BF_01 > 1 favors the aperiodic-only null model.
    delta_bic = float(chosen["bic"] - bic_null)
    bf_01 = float(np.exp(np.clip(0.5 * delta_bic, -40.0, 40.0)))

    # Format and sort final peaks
    formatted_peaks: list[dict[str, Any]] = []
    for pk in chosen["peaks"]:
        cf_v = float(pk["cf"])
        pw_v = float(pk["pw"])
        bw_v = float(pk["bw"])
        formatted_peaks.append(
            {
                "cf": round(cf_v, 2),
                "pw": round(pw_v, 4),
                "pw_db": round(10.0 * pw_v, 2),
                "bw": round(bw_v, 2),
                "sd": round(bw_v / 2.0, 2),
                "band": _classify_canonical_band(cf_v),
            }
        )

    sort_key = str(sort_peaks_by).lower()
    if "pow" in sort_key or "amp" in sort_key:
        formatted_peaks.sort(key=lambda x: x["pw"], reverse=True)
    else:
        formatted_peaks.sort(key=lambda x: x["cf"])

    flattened = log_p - chosen["ap_curve"]

    return {
        "success": True,
        "freqs": f,
        "psd": p,
        "log_freqs": log_f,
        "log_psd": log_p,
        "offset": float(chosen["offset"]),
        "exponent": float(chosen["exponent"]),
        "knee": float(chosen["knee"]),
        "knee_freq": float(chosen["knee_freq"]),
        "aperiodic_mode": str(aperiodic_mode).lower(),
        "opt_model": str(opt_model).lower(),
        "aperiodic_curve": chosen["ap_curve"],
        "peaks_curve": chosen["peaks_curve"],
        "flattened": flattened,
        "modeled_log": chosen["modeled_log"],
        "freq_error": chosen["freq_error"],
        "peaks": formatted_peaks,
        "r2": float(chosen["r2"]),
        "error": float(chosen["mae"]),
        "mse": float(chosen["mse"]),
        "mae": float(chosen["mae"]),
        "bic": round(float(chosen["bic"]), 2),
        "bic_null": round(float(bic_null), 2),
        "bayes_factor": round(bf_01, 4),
        "toolbox": "specparam",
    }


def compute_robust_welch_psd(
    signal: np.ndarray,
    fs: float = 250.0,
    seg_sec: float = 2.0,
    overlap_frac: float = 0.5,
    average: str = "median",
    run_bounds: list[tuple[int, int]] | None = None,
    concatenate_across_gaps: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute variance-reduced, artifact-resistant segment-averaged Welch PSD.

    Designed for reliable FOOOF / SpecParam parameterization (Donoghue et al.,
    2020). Uses 2.0 s Hann-windowed segments (0.5 Hz bin resolution) with median
    averaging across segments so transient movement pops or isolated bursts do
    not bias the baseline fit. When ``concatenate_across_gaps`` is ``False``,
    Welch frames are extracted strictly within contiguous finite runs (and in
    ``run_bounds`` when given) and pooled across runs without spanning missing
    intervals.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    candidate_slices = (
        [sig[np.isfinite(sig)]]
        if concatenate_across_gaps
        else (
            [sig[int(s0) : int(s1)] for s0, s1 in run_bounds]
            if run_bounds
            else [sig]
        )
    )
    runs: list[np.ndarray] = []
    for cand in candidate_slices:
        fin = np.isfinite(cand)
        padded = np.concatenate(([False], fin, [False]))
        diffs = np.diff(padded.astype(int))
        for r0, r1 in zip(
            np.flatnonzero(diffs == 1), np.flatnonzero(diffs == -1)
        ):
            runs.append(cand[int(r0) : int(r1)])

    max_run_len = max((r.size for r in runs), default=0)
    if max_run_len < 16 or fs <= 0:
        return np.array([]), np.array([])

    target_nperseg = max(16, int(round(seg_sec * fs)))
    nperseg = min(max_run_len, target_nperseg)
    noverlap = min(int(round(overlap_frac * nperseg)), nperseg - 1)
    nfft = max(nperseg, int(round(2.0 * fs)))

    eligible_runs = [r - float(np.mean(r)) for r in runs if r.size >= nperseg]
    total_eligible_samples = sum(r.size for r in eligible_runs)
    avg_mode = (
        average
        if (
            total_eligible_samples >= int(1.5 * nperseg)
            and average in ("median", "mean")
        )
        else "mean"
    )
    if len(eligible_runs) == 1:
        freqs, psd = scipy.signal.welch(
            eligible_runs[0],
            fs=float(fs),
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            scaling="density",
            average=avg_mode,
        )
    else:
        step = max(1, nperseg - noverlap)
        all_wins = np.concatenate(
            [
                np.lib.stride_tricks.sliding_window_view(r, nperseg)[::step]
                for r in eligible_runs
            ],
            axis=0,
        )
        freqs, p_frames = scipy.signal.welch(
            all_wins,
            fs=float(fs),
            window="hann",
            nperseg=nperseg,
            noverlap=0,
            nfft=nfft,
            detrend="constant",
            scaling="density",
            axis=-1,
        )
        n_frames = int(p_frames.shape[0])
        if avg_mode == "median":
            half_n = (n_frames - 1) // 2
            idx = np.arange(1, half_n + 1, dtype=float)
            med_bias = 1.0 + float(
                np.sum(1.0 / (2.0 * idx + 1.0) - 1.0 / (2.0 * idx))
            )
            psd = np.median(p_frames, axis=0) / med_bias
        else:
            psd = np.mean(p_frames, axis=0)
    return (
        np.asarray(freqs, dtype=float),
        np.maximum(np.asarray(psd, dtype=float), 1e-12),
    )


def extract_canonical_beta_peak(
    fooof_res: dict[str, Any],
    beta_range: tuple[float, float] = (13.0, 30.0),
    selected_peak_idx: int | None = None,
    target_band: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Identify the dominant target-band peak from a FOOOF / SpecParam fit.

    By default (`selected_peak_idx=None`), selects the periodic Gaussian peak
    with maximum aperiodic-adjusted prominence (PW) inside `beta_range` (which
    supports canonical Beta 13–30 Hz as well as Delta, Theta, Alpha, Gamma, or
    custom frequency bands). When multiple peaks are fitted inside `beta_range`,
    `selected_peak_idx` (0-indexed in ascending frequency order of
    `all_beta_peaks`) allows switching to any fitted peak. If no Gaussian peak
    exceeds threshold, falls back to the maximum of the 1/f-flattened spectrum
    in `beta_range`.
    """
    eff_band = target_band if target_band is not None else beta_range
    low_b, high_b = float(eff_band[0]), float(eff_band[1])
    peaks = fooof_res.get("peaks", []) if isinstance(fooof_res, dict) else []
    raw_beta_peaks = [
        dict(pk) for pk in peaks if low_b <= float(pk.get("cf", 0.0)) <= high_b
    ]
    # Sort candidate peaks in ascending frequency order for stable UI indexing
    raw_beta_peaks.sort(key=lambda x: float(x.get("cf", 0.0)))

    # Annotate power rank (1 = highest prominence) and subband on each candidate
    power_order = sorted(
        range(len(raw_beta_peaks)),
        key=lambda i: float(raw_beta_peaks[i].get("pw", 0.0)),
        reverse=True,
    )
    rank_map = {orig_i: rank + 1 for rank, orig_i in enumerate(power_order)}
    beta_peaks: list[dict[str, Any]] = []
    for idx_pk, pk in enumerate(raw_beta_peaks):
        pk_cf = float(pk.get("cf", 20.0))
        pk_pw = float(pk.get("pw", 0.0))
        pk_sub = classify_oscillation_band(pk_cf, short=False)
        pk_low = (
            round(max(1.0, pk_cf - 2.5), 2)
            if pk_cf >= 3.5
            else round(max(0.5, pk_cf - 2.5), 2)
        )
        beta_peaks.append(
            {
                **pk,
                "peak_index": idx_pk,
                "rank_by_power": rank_map.get(idx_pk, idx_pk + 1),
                "is_highest": rank_map.get(idx_pk, 99) == 1,
                "pw_db": round(10.0 * pk_pw, 2),
                "subband": pk_sub,
                "percept_band": (pk_low, round(pk_cf + 2.5, 2)),
            }
        )

    is_fallback = False
    active_peak_idx = None
    if beta_peaks:
        if selected_peak_idx is not None and 0 <= int(selected_peak_idx) < len(
            beta_peaks
        ):
            active_peak_idx = int(selected_peak_idx)
            chosen_pk = beta_peaks[active_peak_idx]
        else:
            best_i = power_order[0]
            active_peak_idx = int(best_i)
            chosen_pk = beta_peaks[active_peak_idx]
        cf = float(chosen_pk["cf"])
        pw = float(chosen_pk["pw"])
        bw = float(chosen_pk["bw"])
    else:
        is_fallback = True
        freqs = np.asarray(fooof_res.get("freqs", []), dtype=float)
        flattened = np.asarray(fooof_res.get("flattened", []), dtype=float)
        mask = (freqs >= low_b) & (freqs <= high_b)
        if np.any(mask) and flattened.size == freqs.size:
            f_sub = freqs[mask]
            flat_sub = flattened[mask]
            idx = int(np.argmax(flat_sub))
            cf = float(f_sub[idx])
            pw = float(max(0.0, flat_sub[idx]))
            bw = 5.0
        else:
            cf = (
                20.0
                if (low_b, high_b) == (13.0, 30.0)
                else round(0.5 * (low_b + high_b), 2)
            )
            pw = 0.0
            bw = 5.0

    subband = classify_oscillation_band(cf, short=False)
    percept_low = (
        round(max(1.0, cf - 2.5), 2)
        if cf >= 3.5
        else round(max(0.5, cf - 2.5), 2)
    )
    percept_high = round(cf + 2.5, 2)

    return {
        "cf": round(cf, 2),
        "pw": round(pw, 4),
        "pw_db": round(10.0 * pw, 2),
        "bw": round(bw, 2),
        "subband": subband,
        "percept_band": (percept_low, percept_high),
        "is_fallback": is_fallback,
        "detected": not is_fallback,
        "selected_peak_idx": active_peak_idx,
        "all_beta_peaks": beta_peaks,
    }


def quantify_beta_bursts_and_trends(
    signal: np.ndarray,
    fs: float = 250.0,
    f_range: tuple[float, float] = (1.0, 40.0),
    beta_range: tuple[float, float] = (13.0, 30.0),
    percentile_threshold: float = 75.0,
    min_burst_ms: float = 100.0,
    prolonged_burst_ms: float = 400.0,
    window_sec: float = 4.0,
    step_sec: float = 1.0,
    manual_cf: float | None = None,
    selected_peak_idx: int | None = None,
    max_n_peaks: int = 4,
    min_peak_height: float = 0.08,
    peak_width_limits: tuple[float, float] = (1.5, 12.0),
    proximity_threshold: float = 2.0,
    aperiodic_mode: str = "fixed",
    opt_model: str = "default",
    ignore_line_hz: float | None = None,
    sort_peaks_by: str = "frequency",
    burst_duration_mode: str = "ms",
    min_burst_cycles: float = 2.0,
    prolonged_burst_cycles: float = 8.0,
    target_band: tuple[float, float] | None = None,
    segments: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    gaps: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    concatenate_across_gaps: bool = False,
) -> dict[str, Any]:
    r"""Quantify FOOOF-guided oscillatory bursts and sliding-window trends.

    Implements Tinkhauser burst dynamics (Tinkhauser et al., *Brain* 2017) with
    multi-band and cycle-normalized extensions on 250 Hz TimeDomain LFP (µV):
      1. Computes Median-Welch PSD (µV²/Hz) across the recording and fits
         FOOOF / ms-specparam to isolate the target-band peak center frequency
         (CF, Hz) and Medtronic Percept `[CF - 2.5, CF + 2.5 Hz]` corridor.
      2. Zero-phase SOS Butterworth bandpass filters the 250 Hz LFP (µV) into
         `[CF - 2.5, CF + 2.5 Hz]`, extracts the smoothed Hilbert amplitude
         envelope (µV), and applies `percentile_threshold` (`ms` or `cycles`
         duration mode) to segment short vs. prolonged pathological bursts.
      3. Evaluates sliding-window Median-Welch FOOOF trends for `CF(t)` (Hz),
         `PW(t)` (`log10` power), band power (dB), and 1/f exponent `\chi(t)`.

    Args:
        signal: 1D raw or ECG/artifact-cleaned LFP voltage array in µV.
        fs: Sampling frequency in Hz (nominally 250.0 Hz on Percept PC/RC).
        f_range: Base `(f_min, f_max)` spectral parameterization range in Hz.
        beta_range: Default `(low_hz, high_hz)` target oscillation band in Hz.
        percentile_threshold: Envelope amplitude percentile (`0-100`) defining
            burst onset and offset (75.0 per Tinkhauser et al., *Brain* 2017).
        min_burst_ms: Minimum suprathreshold duration in ms when
            `burst_duration_mode == "ms"`.
        prolonged_burst_ms: Duration cutoff in ms classifying prolonged
            pathological bursts when `burst_duration_mode == "ms"`.
        window_sec: Sliding-window length in seconds for spectral trends.
        step_sec: Sliding-window hop step in seconds for spectral trends.
        manual_cf: Optional clinician-specified center frequency in Hz
            overriding automatic FOOOF peak selection.
        selected_peak_idx: Optional 0-based index selecting a specific
            target-band FOOOF peak.
        max_n_peaks: Maximum Gaussian peaks fitted per FOOOF spectrum.
        min_peak_height: Minimum Gaussian peak height in `log10(µV²/Hz)` above
            the aperiodic 1/f background.
        peak_width_limits: Allowed `(min_bw_hz, max_bw_hz)` Gaussian full-width
            half-maximum bounds in Hz.
        proximity_threshold: Minimum separation in Gaussian standard deviations
            before adjacent peaks are pruned.
        aperiodic_mode: Aperiodic 1/f model mode (`"fixed"` or `"knee"`).
        opt_model: Peak optimization strategy (`"default"` greedy FOOOF or
            `"ms-specparam"` BIC model selection).
        ignore_line_hz: Optional mains line-noise frequency in Hz (`50.0` or
            `60.0`) to mask prior to fitting.
        sort_peaks_by: Ordering rule (`"frequency"` or `"power"`) for candidate
            target-band peaks.
        burst_duration_mode: Duration gating unit (`"ms"` fixed milliseconds or
            `"cycles"` CF-scaled oscillation periods).
        min_burst_cycles: Minimum burst duration in oscillation cycles when
            `burst_duration_mode == "cycles"`.
        prolonged_burst_cycles: Prolonged burst cutoff in oscillation cycles
            when `burst_duration_mode == "cycles"`.
        target_band: Optional `(low_hz, high_hz)` override in Hz superseding
            `beta_range` for multi-band analyses (e.g., Theta-Alpha or Gamma).

    Returns:
        Dictionary containing `success`, `fooof_global`, `beta_peak`,
        `percept_band` (Hz), `threshold_val` (µV), `t` (s), `beta_filtered`
        (µV), `envelope` (µV), `bursts`, `burst_stats` (rate, durations in ms,
        prolonged burst percentage), duration histogram bins, and sliding
        spectral trend arrays (`trend_t`, `trend_cf`, `trend_pw`,
        `trend_exponent`, `trend_band_db`).
    """
    if target_band is not None:
        beta_range = target_band
    sig = np.array(signal, dtype=float, copy=True).ravel()
    if sig.size == 0 or fs <= 0:
        return {"success": False, "error": "Empty signal"}
    if sig.size < 32:
        return {
            "success": False,
            "error": "Signal too short for spectral parameterization",
        }

    finite_mask = np.isfinite(sig)
    if not np.all(finite_mask):
        if int(np.sum(finite_mask)) < 32:
            return {"success": False, "error": "Signal has no finite samples"}
        sig[~finite_mask] = 0.0

    n_samples = sig.size
    duration_sec = float(n_samples) / float(fs)
    base_seg_bounds: list[tuple[int, int, float]] = (
        [
            (
                int(s["sample_start"]),
                int(s["sample_end"]),
                float(s["wall_start_s"]),
            )
            for s in segments
        ]
        if (not concatenate_across_gaps and segments)
        else [(0, n_samples, 0.0)]
    )
    t_axis = np.empty(n_samples, dtype=float)
    seg_bounds: list[tuple[int, int, float]] = []
    nan_gap_windows: list[dict[str, Any]] = []
    for bs0, bs1, bw_start in base_seg_bounds:
        t_axis[bs0:bs1] = bw_start + np.arange(bs1 - bs0, dtype=float) / float(
            fs
        )
        sub_fin = finite_mask[bs0:bs1]
        padded_fin = np.concatenate(([False], sub_fin, [False]))
        fin_diffs = np.diff(padded_fin.astype(int))
        for r0, r1 in zip(
            np.flatnonzero(fin_diffs == 1), np.flatnonzero(fin_diffs == -1)
        ):
            s0, s1 = int(bs0 + r0), int(bs0 + r1)
            sig[s0:s1] = sig[s0:s1] - float(np.mean(sig[s0:s1]))
            seg_bounds.append((s0, s1, float(t_axis[s0])))
        padded_nan = np.concatenate(([False], ~sub_fin, [False]))
        nan_diffs = np.diff(padded_nan.astype(int))
        for g0, g1 in zip(
            np.flatnonzero(nan_diffs == 1), np.flatnonzero(nan_diffs == -1)
        ):
            gs0, gs1 = int(bs0 + g0), int(bs0 + g1)
            w_g0 = round(float(t_axis[gs0]), 3)
            w_g1 = round(float(t_axis[gs1 - 1] + 1.0 / float(fs)), 3)
            miss_s = round(float(gs1 - gs0) / float(fs), 3)
            nan_gap_windows.append(
                {
                    "sample_idx": gs0,
                    "sample_end": gs1,
                    "t_start": w_g0,
                    "t_end": w_g1,
                    "wall_start_s": w_g0,
                    "wall_end_s": w_g1,
                    "missing_s": miss_s,
                    "missing_ms": round(miss_s * 1000.0, 1),
                    "type": "missing_samples",
                }
            )
    sig_finite = sig[finite_mask]
    observed_samples = int(sig_finite.size)
    observed_duration_sec = float(observed_samples) / float(fs)
    is_flat_signal = bool(
        float(np.ptp(sig_finite)) <= 1e-12 or float(np.std(sig_finite)) <= 1e-12
    )
    if is_flat_signal:
        sig.fill(0.0)
        sig_finite = sig[finite_mask]
    wall_duration_sec = float(t_axis[-1] + 1.0 / float(fs))

    # Auto-expand FOOOF fit range when `beta_range` extends outside `f_range`
    eff_f_low = min(float(f_range[0]), max(0.5, float(beta_range[0]) - 2.0))
    eff_f_high = min(
        0.48 * float(fs), max(float(f_range[1]), float(beta_range[1]) + 5.0)
    )
    eff_f_range = (eff_f_low, eff_f_high)

    # 1. Stage 1: Whole-recording Median-Welch PSD + FOOOF Target-Band Peak
    w_freqs, w_psd = compute_robust_welch_psd(
        sig_finite if concatenate_across_gaps else sig,
        fs=fs,
        seg_sec=2.0,
        overlap_frac=0.5,
        average="median",
        run_bounds=(
            None
            if concatenate_across_gaps
            else [(s0, s1) for s0, s1, _ in seg_bounds]
        ),
        concatenate_across_gaps=concatenate_across_gaps,
    )
    if w_freqs.size < 10:
        return {
            "success": False,
            "error": "Signal too short for spectral parameterization",
        }

    fooof_global = fit_fooof(
        w_freqs,
        w_psd,
        f_range=eff_f_range,
        max_n_peaks=max_n_peaks,
        min_peak_height=min_peak_height,
        peak_width_limits=peak_width_limits,
        proximity_threshold=proximity_threshold,
        aperiodic_mode=aperiodic_mode,
        opt_model=opt_model,
        ignore_line_hz=ignore_line_hz,
        sort_peaks_by=sort_peaks_by,
    )
    beta_peak_info = extract_canonical_beta_peak(
        fooof_global, beta_range=beta_range, selected_peak_idx=selected_peak_idx
    )

    max_manual_cf = min(96.0, 0.45 * float(fs))
    if manual_cf is not None and 1.0 <= float(manual_cf) <= max_manual_cf:
        cf = round(float(manual_cf), 2)
        p_low = (
            round(max(1.0, cf - 2.5), 2)
            if cf >= 3.5
            else round(max(0.5, cf - 2.5), 2)
        )
        percept_band = (p_low, round(cf + 2.5, 2))
        beta_peak_info["cf"] = cf
        beta_peak_info["percept_band"] = percept_band
        beta_peak_info["subband"] = classify_oscillation_band(cf, short=False)
        beta_peak_info["is_manual"] = True
    else:
        cf = float(beta_peak_info["cf"])
        percept_band = beta_peak_info["percept_band"]
        beta_peak_info["is_manual"] = False

    # Cycle-normalized vs fixed-ms burst duration & smoothing thresholds
    mode_norm = str(burst_duration_mode).lower()
    if mode_norm == "cycles":
        eff_min_ms = 1000.0 * float(min_burst_cycles) / max(cf, 1.0)
        eff_prolonged_ms = 1000.0 * float(prolonged_burst_cycles) / max(cf, 1.0)
        smooth_sec = float(np.clip(2.0 / max(cf, 1.0), 0.025, 0.500))
    else:
        eff_min_ms = float(min_burst_ms)
        eff_prolonged_ms = float(prolonged_burst_ms)
        smooth_sec = 0.10

    # 2. Stage 2: Instantaneous Envelope in Percept [CF-2.5, CF+2.5 Hz] Corridor
    nyq = 0.5 * float(fs)
    b_low = max(0.5, min(percept_band[0], nyq - 2.0))
    b_high = max(b_low + 1.0, min(percept_band[1], nyq - 0.5))
    sos = scipy.signal.butter(
        4, [b_low / nyq, b_high / nyq], btype="band", output="sos"
    )
    beta_filtered = np.zeros(n_samples, dtype=float)
    envelope = np.zeros(n_samples, dtype=float)
    smooth_len = max(1, int(round(smooth_sec * fs)))
    for s0, s1, _ in seg_bounds:
        seg_sig = sig[s0:s1]
        seg_filt = (
            scipy.signal.sosfiltfilt(
                sos, seg_sig, padlen=min(21, max(0, seg_sig.size - 2))
            )
            if seg_sig.size >= 4
            else np.zeros_like(seg_sig)
        )
        if not np.all(np.isfinite(seg_filt)):
            seg_filt = np.zeros_like(seg_sig)
        beta_filtered[s0:s1] = seg_filt
        env_raw = np.abs(scipy.signal.hilbert(seg_filt))
        if smooth_len > 1 and env_raw.size >= smooth_len:
            kernel = np.ones(smooth_len, dtype=float) / float(smooth_len)
            envelope[s0:s1] = np.convolve(env_raw, kernel, mode="same")
        else:
            envelope[s0:s1] = env_raw.copy()

    thr_pct = float(np.clip(percentile_threshold, 50.0, 95.0))
    min_samples = max(2, int(round((eff_min_ms / 1000.0) * fs)))
    env_finite = envelope[finite_mask]
    env_max = float(np.nanmax(env_finite)) if env_finite.size > 0 else 0.0
    if (
        is_flat_signal
        or not np.isfinite(env_max)
        or env_max <= 1e-12
        or float(np.ptp(env_finite)) <= 1e-12
    ):
        threshold_val = 0.0
        above = np.zeros(n_samples, dtype=bool)
    else:
        threshold_val = float(np.percentile(env_finite, thr_pct))
        if threshold_val <= 1e-12:
            threshold_val = 0.0
            above = (envelope > 1e-12) & finite_mask
        else:
            above = (envelope >= threshold_val) & finite_mask

    bursts: list[dict[str, Any]] = []
    for s0, s1, _ in seg_bounds:
        padded = np.concatenate(([False], above[s0:s1], [False]))
        diffs = np.diff(padded.astype(int))
        starts = s0 + np.flatnonzero(diffs == 1)
        ends = s0 + np.flatnonzero(diffs == -1)
        for s_idx, e_idx in zip(starts, ends):
            seg_len = int(e_idx - s_idx)
            if seg_len >= min_samples:
                dur_ms = float(seg_len) * 1000.0 / float(fs)
                b_env = envelope[s_idx:e_idx]
                peak_idx = int(s_idx + np.argmax(b_env))
                end_sample_idx = min(int(e_idx), s1 - 1)
                bursts.append(
                    {
                        "start_idx": int(s_idx),
                        "end_idx": int(e_idx),
                        "start_sec": float(t_axis[s_idx]),
                        "end_sec": float(t_axis[end_sample_idx]),
                        "peak_sec": float(t_axis[peak_idx]),
                        "start_t": float(t_axis[s_idx]),
                        "end_t": float(t_axis[end_sample_idx]),
                        "peak_t": float(t_axis[peak_idx]),
                        "duration_ms": round(dur_ms, 1),
                        "peak_amp": float(np.max(b_env)),
                        "mean_amp": float(np.mean(b_env)),
                        "auc": float(np.sum(b_env - threshold_val) / float(fs)),
                        "is_prolonged": bool(dur_ms >= eff_prolonged_ms),
                    }
                )

    durations_ms = np.array([b["duration_ms"] for b in bursts], dtype=float)
    n_bursts = len(bursts)
    burst_rate_sec = float(n_bursts) / max(observed_duration_sec, 1e-6)
    burst_rate_min = burst_rate_sec * 60.0

    if n_bursts > 0:
        mean_dur_ms = float(np.mean(durations_ms))
        median_dur_ms = float(np.median(durations_ms))
        max_dur_ms = float(np.max(durations_ms))
        p90_dur_ms = float(np.percentile(durations_ms, 90.0))
        prolonged_mask = durations_ms >= eff_prolonged_ms
        prolonged_burst_pct = (
            100.0 * float(np.sum(prolonged_mask)) / float(n_bursts)
        )
        total_burst_time_ms = float(np.sum(durations_ms))
        prolonged_time_pct = (
            100.0
            * float(np.sum(durations_ms[prolonged_mask]))
            / max(total_burst_time_ms, 1e-6)
        )
    else:
        mean_dur_ms = 0.0
        median_dur_ms = 0.0
        max_dur_ms = 0.0
        p90_dur_ms = 0.0
        prolonged_burst_pct = 0.0
        prolonged_time_pct = 0.0

    # Duration histogram bins (Tinkhauser 100..600 ms, or cycle-scaled when
    # `cycles` mode shifts minimum duration by > 15 ms from 100 ms)
    if mode_norm == "cycles" and abs(eff_min_ms - 100.0) > 15.0:
        u_ms = round(eff_min_ms, 1)
        bin_edges = [
            u_ms,
            round(2.0 * u_ms, 1),
            round(3.0 * u_ms, 1),
            round(4.0 * u_ms, 1),
            round(6.0 * u_ms, 1),
            1e9,
        ]
        bin_labels = [
            f"{int(round(u_ms))}–{int(round(2.0 * u_ms))} ms",
            f"{int(round(2.0 * u_ms))}–{int(round(3.0 * u_ms))} ms",
            f"{int(round(3.0 * u_ms))}–{int(round(4.0 * u_ms))} ms",
            f"{int(round(4.0 * u_ms))}–{int(round(6.0 * u_ms))} ms",
            f">{int(round(6.0 * u_ms))} ms",
        ]
    else:
        bin_edges = [100.0, 200.0, 300.0, 400.0, 600.0, 1e9]
        bin_labels = [
            "100–200 ms",
            "200–300 ms",
            "300–400 ms",
            "400–600 ms",
            ">600 ms",
        ]
    if n_bursts > 0:
        counts, _ = np.histogram(durations_ms, bins=bin_edges)
        bin_counts = [int(c) for c in counts]
        bin_pcts = [
            round(100.0 * float(c) / float(n_bursts), 1) for c in counts
        ]
    else:
        bin_counts = [0, 0, 0, 0, 0]
        bin_pcts = [0.0, 0.0, 0.0, 0.0, 0.0]

    # 3. Stage 3: Sliding-Segment FOOOF Peak Trend (CF, PW, Band Power, Chi)
    eff_win_sec = min(float(window_sec), max(1.5, observed_duration_sec * 0.6))
    eff_step_sec = min(float(step_sec), max(0.25, eff_win_sec * 0.4))
    win_len = max(32, int(round(eff_win_sec * fs)))
    step_len = max(8, int(round(eff_step_sec * fs)))

    trend_t: list[float] = []
    trend_cf: list[float] = []
    trend_pw: list[float] = []
    trend_exponent: list[float] = []
    trend_band_db: list[float] = []
    trend_all_t: list[float] = []
    trend_all_cf: list[float] = []
    trend_all_pw: list[float] = []

    # Target-peak territory for the sliding CF(t) trend. With >= 2 fitted peaks
    # (or a user-selected / manual target), each window is tied to the target
    # peak's OWN frequency territory: the band between the midpoints to its
    # neighbouring fitted peaks, capped at +/-3.5 Hz.
    glob_cfs = sorted(
        float(p["cf"]) for p in beta_peak_info.get("all_beta_peaks", [])
    )
    lock_to_target = (
        (selected_peak_idx is not None)
        or (manual_cf is not None)
        or len(glob_cfs) >= 2
    )
    if manual_cf is not None:
        tgt_lo = max(float(beta_range[0]), cf - 2.5)
        tgt_hi = min(float(beta_range[1]), cf + 2.5)
    else:
        tgt_lo = max(float(beta_range[0]), cf - 3.5)
        tgt_hi = min(float(beta_range[1]), cf + 3.5)
        for g_cf in glob_cfs:
            if abs(g_cf - cf) < 0.3:
                continue
            mid = 0.5 * (g_cf + cf)
            if g_cf < cf:
                tgt_lo = max(tgt_lo, mid)
            else:
                tgt_hi = min(tgt_hi, mid)
    target_band = (round(tgt_lo, 2), round(tgt_hi, 2))

    if max((s1 - s0) for s0, s1, _ in seg_bounds) >= win_len:
        max_trend_windows = 120
        n_raw_wins = (observed_samples - win_len) // step_len + 1
        min_cap_step = int(
            np.ceil((observed_samples - win_len) / max_trend_windows)
        )
        eff_step_len = (
            max(step_len, min_cap_step)
            if n_raw_wins > max_trend_windows
            else step_len
        )
        start_indices = [
            idx
            for s0, s1, _ in seg_bounds
            for idx in range(s0, s1 - win_len + 1, eff_step_len)
        ]
        seg_sec_w = min(1.5, eff_win_sec * 0.6)
        target_nperseg = max(16, int(round(seg_sec_w * fs)))
        nperseg_w = min(win_len, target_nperseg)
        noverlap_w = min(int(round(0.5 * nperseg_w)), nperseg_w - 1)
        nfft_w = max(nperseg_w, int(round(2.0 * fs)))
        avg_mode_w = "median" if win_len >= int(1.5 * nperseg_w) else "mean"

        wins_2d = sliding_window_view(sig, win_len)[start_indices]
        wins_centered = wins_2d - np.mean(wins_2d, axis=1, keepdims=True)
        f_seg, p_batch = scipy.signal.welch(
            wins_centered,
            fs=float(fs),
            window="hann",
            nperseg=nperseg_w,
            noverlap=noverlap_w,
            nfft=nfft_w,
            scaling="density",
            average=avg_mode_w,
            axis=-1,
        )
        f_seg = np.asarray(f_seg, dtype=float)
        p_batch = np.maximum(np.asarray(p_batch, dtype=float), 1e-12)

        if f_seg.size >= 10:
            b_mask = (f_seg >= b_low) & (f_seg <= b_high)
            if np.any(b_mask):
                mean_p_vec = np.mean(p_batch[:, b_mask], axis=1)
                band_db_vec = np.round(
                    10.0 * np.log10(np.maximum(1e-12, mean_p_vec)), 2
                )
            else:
                band_db_vec = np.full(len(start_indices), -120.0)

            use_fast_batch = str(aperiodic_mode).lower() != "knee"
            if use_fast_batch:
                low_f_b, high_f_b = float(eff_f_range[0]), float(eff_f_range[1])
                f_mask_b = (
                    (f_seg >= max(0.5, low_f_b))
                    & (f_seg <= high_f_b)
                    & np.isfinite(f_seg)
                )
                f_arr_b = np.asarray(f_seg[f_mask_b], dtype=float)
                exp_vec, flat_mat, pks_batch = _fit_sliding_fooof_batch(
                    f_seg,
                    p_batch,
                    f_range=eff_f_range,
                    max_n_peaks=max_n_peaks,
                    min_peak_height=min(min_peak_height, 0.06),
                    peak_width_limits=peak_width_limits,
                    proximity_threshold=proximity_threshold,
                    opt_model=opt_model,
                    ignore_line_hz=ignore_line_hz,
                )
                lo_b, hi_b = float(beta_range[0]), float(beta_range[1])
                c_mask_b = (f_arr_b >= tgt_lo) & (f_arr_b <= tgt_hi)
                fb_mask_b = (f_arr_b >= lo_b) & (f_arr_b <= hi_b)
                for w_idx, start_i in enumerate(start_indices):
                    t_center = round(
                        float(t_axis[start_i]) + (0.5 * win_len) / float(fs), 2
                    )
                    win_beta_pks = [
                        p
                        for p in pks_batch[w_idx]
                        if lo_b <= float(p["cf"]) <= hi_b
                    ]
                    flat_w = (
                        flat_mat[w_idx]
                        if flat_mat.shape[1] == f_arr_b.size
                        else np.array([], dtype=float)
                    )
                    if lock_to_target:
                        in_band = [
                            w
                            for w in win_beta_pks
                            if tgt_lo <= float(w["cf"]) <= tgt_hi
                        ]
                        if in_band:
                            best_w = max(in_band, key=lambda w: float(w["pw"]))
                            win_cf = float(best_w["cf"])
                            win_pw = float(best_w["pw"])
                        elif np.any(c_mask_b) and flat_w.size == f_arr_b.size:
                            sub_i = int(np.argmax(flat_w[c_mask_b]))
                            win_cf = float(f_arr_b[c_mask_b][sub_i])
                            win_pw = float(max(0.0, flat_w[c_mask_b][sub_i]))
                        else:
                            win_cf, win_pw = cf, 0.0
                    else:
                        if win_beta_pks:
                            best_b = max(
                                win_beta_pks, key=lambda w: float(w["pw"])
                            )
                            win_cf = round(float(best_b["cf"]), 2)
                            win_pw = round(float(best_b["pw"]), 4)
                        elif np.any(fb_mask_b) and flat_w.size == f_arr_b.size:
                            sub_i = int(np.argmax(flat_w[fb_mask_b]))
                            win_cf = round(float(f_arr_b[fb_mask_b][sub_i]), 2)
                            win_pw = round(
                                float(max(0.0, flat_w[fb_mask_b][sub_i])), 4
                            )
                        else:
                            win_cf = (
                                20.0
                                if (lo_b, hi_b) == (13.0, 30.0)
                                else round(0.5 * (lo_b + hi_b), 2)
                            )
                            win_pw = 0.0

                    for wpk in win_beta_pks:
                        if abs(float(wpk["cf"]) - win_cf) > 0.05:
                            trend_all_t.append(t_center)
                            trend_all_cf.append(float(wpk["cf"]))
                            trend_all_pw.append(float(wpk["pw"]))

                    trend_t.append(t_center)
                    trend_cf.append(round(win_cf, 2))
                    trend_pw.append(round(win_pw, 4))
                    trend_exponent.append(float(exp_vec[w_idx]))
                    trend_band_db.append(float(band_db_vec[w_idx]))
            else:
                for w_idx, start_i in enumerate(start_indices):
                    p_seg = p_batch[w_idx]
                    f_res = fit_fooof(
                        f_seg,
                        p_seg,
                        f_range=eff_f_range,
                        max_n_peaks=max_n_peaks,
                        min_peak_height=min(min_peak_height, 0.06),
                        peak_width_limits=peak_width_limits,
                        proximity_threshold=proximity_threshold,
                        aperiodic_mode=aperiodic_mode,
                        opt_model=opt_model,
                        ignore_line_hz=ignore_line_hz,
                        compute_null_bic=False,
                    )
                    b_pk = extract_canonical_beta_peak(
                        f_res, beta_range=beta_range
                    )
                    t_center = round(
                        float(t_axis[start_i]) + (0.5 * win_len) / float(fs), 2
                    )
                    win_beta_pks = b_pk.get("all_beta_peaks", [])

                    if lock_to_target:
                        in_band = [
                            w
                            for w in win_beta_pks
                            if tgt_lo <= float(w["cf"]) <= tgt_hi
                        ]
                        if in_band:
                            best_w = max(in_band, key=lambda w: float(w["pw"]))
                            win_cf = float(best_w["cf"])
                            win_pw = float(best_w["pw"])
                        else:
                            f_arr_w = np.asarray(
                                f_res.get("freqs", []), dtype=float
                            )
                            flat_w = np.asarray(
                                f_res.get("flattened", []), dtype=float
                            )
                            c_mask = (f_arr_w >= tgt_lo) & (f_arr_w <= tgt_hi)
                            if np.any(c_mask) and flat_w.size == f_arr_w.size:
                                sub_i = int(np.argmax(flat_w[c_mask]))
                                win_cf = float(f_arr_w[c_mask][sub_i])
                                win_pw = float(max(0.0, flat_w[c_mask][sub_i]))
                            else:
                                win_cf, win_pw = cf, 0.0
                    else:
                        win_cf = float(b_pk["cf"])
                        win_pw = float(b_pk["pw"])

                    for wpk in win_beta_pks:
                        if abs(float(wpk["cf"]) - win_cf) > 0.05:
                            trend_all_t.append(t_center)
                            trend_all_cf.append(float(wpk["cf"]))
                            trend_all_pw.append(float(wpk["pw"]))

                    trend_t.append(t_center)
                    trend_cf.append(round(win_cf, 2))
                    trend_pw.append(round(win_pw, 4))
                    trend_exponent.append(float(f_res.get("exponent", 0.0)))
                    trend_band_db.append(float(band_db_vec[w_idx]))

    target_band_hz = (float(beta_range[0]), float(beta_range[1]))
    eff_min_round = round(eff_min_ms, 1)
    eff_prolonged_round = round(eff_prolonged_ms, 1)
    burst_stats = {
        "n_bursts": n_bursts,
        "burst_count": n_bursts,
        "burst_rate_per_sec": round(burst_rate_sec, 3),
        "burst_rate_per_min": round(burst_rate_min, 1),
        "mean_duration_ms": round(mean_dur_ms, 1),
        "median_duration_ms": round(median_dur_ms, 1),
        "max_duration_ms": round(max_dur_ms, 1),
        "p90_duration_ms": round(p90_dur_ms, 1),
        "prolonged_burst_pct": round(prolonged_burst_pct, 1),
        "prolonged_time_pct": round(prolonged_time_pct, 1),
        "target_band_hz": target_band_hz,
        "burst_duration_mode": str(burst_duration_mode),
        "effective_min_burst_ms": eff_min_round,
        "effective_prolonged_burst_ms": eff_prolonged_round,
        "min_burst_cycles": float(min_burst_cycles),
        "prolonged_burst_cycles": float(prolonged_burst_cycles),
    }

    return {
        "success": True,
        "fs": float(fs),
        "duration_sec": round(duration_sec, 2),
        "observed_duration_sec": round(observed_duration_sec, 2),
        "wall_duration_sec": round(wall_duration_sec, 2),
        "concatenate_across_gaps": bool(concatenate_across_gaps),
        "gap_windows": (
            (list(gaps) if (not concatenate_across_gaps and gaps) else [])
            + nan_gap_windows
        ),
        "fooof_global": fooof_global,
        "beta_peak": beta_peak_info,
        "percept_band": percept_band,
        "percentile_threshold": thr_pct,
        "threshold_val": threshold_val,
        "threshold_value": threshold_val,
        "min_burst_ms": float(min_burst_ms),
        "prolonged_burst_ms": float(prolonged_burst_ms),
        "target_band_hz": target_band_hz,
        "burst_duration_mode": str(burst_duration_mode),
        "effective_min_burst_ms": eff_min_round,
        "effective_prolonged_burst_ms": eff_prolonged_round,
        "min_burst_cycles": float(min_burst_cycles),
        "prolonged_burst_cycles": float(prolonged_burst_cycles),
        "t": np.asarray(t_axis, dtype=np.float64),
        "beta_filtered": np.asarray(beta_filtered, dtype=np.float32),
        "envelope": np.asarray(envelope, dtype=np.float32),
        "bursts": bursts,
        "burst_stats": burst_stats,
        "n_bursts": n_bursts,
        "burst_count": n_bursts,
        "burst_rate_per_sec": round(burst_rate_sec, 3),
        "burst_rate_per_min": round(burst_rate_min, 1),
        "mean_duration_ms": round(mean_dur_ms, 1),
        "median_duration_ms": round(median_dur_ms, 1),
        "max_duration_ms": round(max_dur_ms, 1),
        "p90_duration_ms": round(p90_dur_ms, 1),
        "prolonged_burst_pct": round(prolonged_burst_pct, 1),
        "prolonged_time_pct": round(prolonged_time_pct, 1),
        "duration_bins_labels": bin_labels,
        "duration_bins_counts": bin_counts,
        "duration_bins_pcts": bin_pcts,
        "hist_bins": bin_labels,
        "hist_counts": bin_counts,
        "hist_pcts": bin_pcts,
        "trend_t": trend_t,
        "trend_cf": trend_cf,
        "trend_pw": trend_pw,
        "trend_exponent": trend_exponent,
        "trend_exp": trend_exponent,
        "trend_band_db": trend_band_db,
        "trend_all_t": trend_all_t,
        "trend_all_cf": trend_all_cf,
        "trend_all_pw": trend_all_pw,
        "target_band": target_band,
        "trend_locked_to_target": bool(lock_to_target),
    }
