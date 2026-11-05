"""
Probabilistic Adaptive Template Subtraction (PATS) and Pre-Flight Quality Gate
for LFP.
Faithful, optimized Python implementation based on Petersen et al. (*IEEE
Access* 2020; Petersen 2021).
Provides:
  - preflight_ecg_gate: 3-tier validation to prevent false subtraction on clean
    signals.
  - detect_r_peaks_pan_tompkins: Sub-Beta wavelet-like Pan-Tompkins with 400 ms
    refractory period.
  - run_pats: AR(6) whitening + Kalman-RTS time-varying template tracking +
    unwhitened subtraction.
"""

from typing import Any

import numpy as np
import pandas as pd
import scipy.signal
from numpy.lib.stride_tricks import sliding_window_view


def _mround(val: float) -> int:
    """Round half-up matching MATLAB round() for positive values."""
    return int(np.floor(val + 0.5))


def butter_filt_stabilized(
    signal: np.ndarray,
    freq_hz,
    fs: float,
    ftype: str = "high",
    use_filtfilt: bool = True,
    order: int = 4,
) -> np.ndarray:
    """Stabilized Butterworth filter with Hann window edge tapering
    (butter_filt_stabilized.m).
    """
    sig = np.asarray(signal, dtype=float).copy()
    n_samp = len(sig)
    if n_samp == 0:
        return sig

    if np.ndim(freq_hz) == 0:
        min_f = float(freq_hz)
    else:
        min_f = float(np.min(freq_hz))
    min_f = max(min_f, 0.1)

    half_win_len = min(
        int(round(2.0 * fs / min_f)), int(round(fs * 120.0)), n_samp // 2
    )
    half_win_len = max(half_win_len, 4)

    full_hann = np.hanning(half_win_len * 2)
    sig_win = np.ones(n_samp)
    sig_win[:half_win_len] = full_hann[:half_win_len]
    sig_win[-half_win_len:] = full_hann[half_win_len:]
    sig_windowed = sig * sig_win

    btype_map = {"high": "highpass", "low": "lowpass", "stop": "bandstop"}
    btype = "bandpass" if ftype == "pass" else btype_map.get(ftype, ftype)
    sos = scipy.signal.butter(order, freq_hz, btype=btype, fs=fs, output="sos")

    if use_filtfilt:
        sig_filt = scipy.signal.sosfiltfilt(sos, sig_windowed)
    else:
        sig_filt = scipy.signal.sosfilt(sos, sig_windowed)

    return sig_filt


def pd_moving_max(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute centered rolling maximum over `window` samples."""
    s = pd.Series(arr)
    return s.rolling(window, min_periods=1, center=True).max().to_numpy()


def pd_moving_min(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute centered rolling minimum over `window` samples."""
    s = pd.Series(arr)
    return s.rolling(window, min_periods=1, center=True).min().to_numpy()


def pd_moving_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute centered rolling arithmetic mean over `window` samples."""
    s = pd.Series(arr)
    return s.rolling(window, min_periods=1, center=True).mean().to_numpy()


def _detrend_for_qrs(data: np.ndarray, fs: float, fp1: float) -> np.ndarray:
    """Remove slow baseline drift (< fp1 Hz) using a moving median sized to the
    user's fp1 cutoff.
    """
    med_win = max(5, int(round(fs / max(float(fp1), 2.0))))
    if med_win % 2 == 0:
        med_win += 1
    med_win = min(med_win, max(5, (len(data) // 2) * 2 - 1), 101)
    if med_win < 3:
        return data - np.mean(data)
    return data - scipy.signal.medfilt(data, kernel_size=med_win)


def _prepare_qrs_detection_signals(
    data: np.ndarray,
    fs: float,
    winlen: float = 0.150,
    fp1: float = 5.0,
    fp2: float = 12.0,
    thr: float = 0.20,
    refractory_sec: float = 0.40,
) -> dict[str, Any]:
    """
    Single authoritative preprocessing state shared across ALL detection stages
    (Pre-Flight Gate, Stage 1 Pan-Tompkins, Stage 2 Re-alignment, Stage 3
    Template Refinement)
    so user parameters (fp1, fp2, thr, refractory_sec) govern every stage
    identically.
    """
    raw = np.asarray(data, dtype=float).ravel()
    lo_f = max(1.0, min(float(fp1), float(fp2) - 1.0))
    hi_f = min(fs * 0.45, max(lo_f + 1.0, float(fp2)))
    min_rr = max(1, int(round(float(refractory_sec) * fs)))

    # 1. Baseline detrend sized to fp1
    x0 = _detrend_for_qrs(raw, fs, lo_f)

    # 2. Bandpass filter in user-specified [fp1, fp2] Hz
    sos_bp = scipy.signal.butter(
        2, [lo_f, hi_f], btype="bandpass", fs=fs, output="sos"
    )
    y_bp = scipy.signal.sosfiltfilt(sos_bp, x0)

    # 3. Pan-Tompkins derivative-squared energy envelope v and thr-scaled
    #    adaptive threshold v_thresh
    z = np.diff(np.pad(y_bp, (1, 0), mode="edge"))
    w = z**2
    l3_win = max(3, int(round(fs * winlen)))
    v = np.convolve(w, np.ones(l3_win) / l3_win, mode="same")
    v_movmax = pd_moving_max(v, max(3, int(round(fs * 1.5))))
    v_thresh = pd_moving_mean(v_movmax, max(3, int(round(fs * 3.0)))) * float(
        thr
    )

    return {
        "raw": raw,
        "x0": x0,
        "y_bp": y_bp,
        "v": v,
        "v_thresh": v_thresh,
        "lo_f": lo_f,
        "hi_f": hi_f,
        "thr": float(thr),
        "refractory_sec": float(refractory_sec),
        "min_rr": min_rr,
        "winlen": float(winlen),
    }


# pylint: disable=invalid-name
def detect_r_peaks_pan_tompkins(
    signal: np.ndarray,
    fs: float,
    winlen: float = 0.150,
    fp1: float = 5.0,
    fp2: float = 12.0,
    thr: float = 0.2,
    polarity: int | None = None,
    refractory_sec: float = 0.40,
    refine: bool = True,
    _prep: dict[str, Any] | None = None,
) -> np.ndarray:
    """
    Three-stage QRS detector for LFP recordings governed consistently by user
    parameters (fp1, fp2, thr, refractory_sec):
      Stage 1: Sub-beta ([fp1, fp2] Hz) Pan-Tompkins energy envelope & adaptive
      moving threshold (thr)
               with minimum inter-beat interval (refractory_sec).
      Stage 2: Cross-correlation re-alignment with the empirical average QRS
      template + local extremum snap.
      Stage 3 (refine=True): Amplitude-regularized matched-filter refinement
      sharing the exact same
               [fp1, fp2] passband, thr energy threshold, and refractory_sec
               interval.
    When `polarity` is None, both polarities are evaluated and the one giving
    the most coherent, regular
    beat train is kept.
    """
    # pylint: enable=invalid-name
    data = np.asarray(signal, dtype=float).ravel()
    if len(data) < int(fs):
        return np.array([], dtype=int)

    prep = (
        _prep
        if _prep is not None
        else _prepare_qrs_detection_signals(
            data,
            fs,
            winlen=winlen,
            fp1=fp1,
            fp2=fp2,
            thr=thr,
            refractory_sec=refractory_sec,
        )
    )

    if not refine and polarity is None:
        flag = prep.get("_polarity_flag") if isinstance(prep, dict) else None
        if flag is None:
            win_2s = int(round(2.0 * fs))
            flag = bool(
                np.sum(
                    pd_moving_max(data, win_2s)
                    > np.abs(pd_moving_min(data, win_2s))
                )
                > (len(data) / 2.0)
            )
            if isinstance(prep, dict):
                prep["_polarity_flag"] = flag
        return _detect_r_peaks_core(
            data,
            fs,
            winlen,
            fp1,
            fp2,
            thr,
            1.0 if flag else -1.0,
            refractory_sec,
            _prep=prep,
        )

    signs = (
        [1.0 if polarity > 0 else -1.0] if polarity is not None else [-1.0, 1.0]
    )
    best_peaks, best_score = np.array([], dtype=int), -np.inf
    for sgn in signs:
        pk = _detect_r_peaks_core(
            data, fs, winlen, fp1, fp2, thr, sgn, refractory_sec, _prep=prep
        )
        score = 0.0
        if refine:
            pk, score = refine_r_peaks_with_template(
                data,
                fs,
                pk,
                sgn,
                fp1=fp1,
                fp2=fp2,
                thr=thr,
                refractory_sec=refractory_sec,
                winlen=winlen,
                _prep=prep,
            )
            if score > 0.0:
                # Second pass: template rebuilt from the cleaned beat train
                pk2, score2 = refine_r_peaks_with_template(
                    data,
                    fs,
                    pk,
                    sgn,
                    fp1=fp1,
                    fp2=fp2,
                    thr=thr,
                    refractory_sec=refractory_sec,
                    winlen=winlen,
                    _prep=prep,
                )
                if score2 >= score:
                    pk, score = pk2, score2
        if len(signs) == 1:
            return pk
        if score > best_score:
            best_peaks, best_score = pk, score
    if best_score <= 0.0 and polarity is None:
        # Template evidence inconclusive (e.g. no cardiac artifact): fall back
        # to the amplitude heuristic
        flag = prep.get("_polarity_flag") if isinstance(prep, dict) else None
        if flag is None:
            win_2s = int(round(2.0 * fs))
            flag = bool(
                np.sum(
                    pd_moving_max(data, win_2s)
                    > np.abs(pd_moving_min(data, win_2s))
                )
                > (len(data) / 2.0)
            )
            if isinstance(prep, dict):
                prep["_polarity_flag"] = flag
        return _detect_r_peaks_core(
            data,
            fs,
            winlen,
            fp1,
            fp2,
            thr,
            1.0 if flag else -1.0,
            refractory_sec,
            _prep=prep,
        )
    return best_peaks


# pylint: disable=invalid-name
def refine_r_peaks_with_template(
    data: np.ndarray,
    fs: float,
    peaks: np.ndarray,
    peak_sign: float,
    fp1: float = 5.0,
    fp2: float = 12.0,
    thr: float = 0.20,
    refractory_sec: float = 0.40,
    winlen: float = 0.150,
    min_template_coherence: float = 0.50,
    _prep: dict[str, Any] | None = None,
) -> tuple:
    """
    Stage 3 amplitude-regularized matched-filter refinement governed by user
    inputs (fp1, fp2, thr, refractory_sec).
    Returns (refined_peaks, score).
    """
    # pylint: enable=invalid-name
    prep = (
        _prep
        if _prep is not None
        else _prepare_qrs_detection_signals(
            data,
            fs,
            winlen=winlen,
            fp1=fp1,
            fp2=fp2,
            thr=thr,
            refractory_sec=refractory_sec,
        )
    )
    raw = prep["raw"]
    x = prep["x0"]
    v = prep["v"]
    v_thresh = prep["v_thresh"]
    lo_f = prep["lo_f"]
    hi_f = prep["hi_f"]
    min_rr = prep["min_rr"]

    n_samp = len(raw)
    pk = np.asarray(peaks, dtype=int)
    if len(pk) < 5:
        return pk, 0.0

    # Bandpass signal anchored to user's [fp1, fp2] for QRS template morphology
    # (cached across polarities & passes)
    h = max(3, int(round(0.09 * fs)))
    l_win = 2 * h + 1
    morph_cache = (
        prep.setdefault("_qrs_morph_cache", {})
        if isinstance(prep, dict)
        else {}
    )
    morph_key = (h, round(float(lo_f), 4), round(float(hi_f), 4))
    if morph_key in morph_cache:
        x_qrs, local_ssq = morph_cache[morph_key]
    else:
        qrs_hi = min(fs * 0.45, max(lo_f + 2.0, hi_f * 2.0))
        sos_qrs = scipy.signal.butter(
            2,
            [max(1.0, 0.5 * lo_f), qrs_hi],
            btype="bandpass",
            fs=fs,
            output="sos",
        )
        x_qrs = scipy.signal.sosfiltfilt(sos_qrs, raw - np.mean(raw))
        c1 = np.concatenate([[0.0], np.cumsum(x_qrs)])
        c2 = np.concatenate([[0.0], np.cumsum(x_qrs * x_qrs)])
        s1 = c1[l_win:] - c1[:-l_win]
        s2 = c2[l_win:] - c2[:-l_win]
        local_ssq = np.maximum(s2 - s1 * s1 / l_win, 0.0)
        morph_cache[morph_key] = (x_qrs, local_ssq)

    beats = np.array(
        [x_qrs[p - h : p + h + 1] for p in pk if p - h >= 0 and p + h < n_samp]
    )
    if len(beats) < 4:
        return pk, 0.0
    beats = beats - beats.mean(axis=1, keepdims=True)
    tmpl = np.median(beats, axis=0)
    tmpl = tmpl - tmpl.mean()
    tn = float(np.linalg.norm(tmpl))
    if tn < 1e-9 or peak_sign * tmpl[h] <= 0:
        return pk, 0.0

    # Amplitude-regularized normalized cross-correlation (prevents tiny
    # diastolic ripples from getting high NCC)
    num = np.correlate(x_qrs, tmpl, mode="valid")
    reg_ssq = (0.45 * tn) ** 2
    ncc = np.full(n_samp, -1.0)
    ncc[h : n_samp - h] = num / (np.sqrt(local_ssq + reg_ssq) * tn)

    valid_pk = pk[(pk >= h) & (pk < n_samp - h)]
    stage_ncc = ncc[valid_pk]
    coherence = float(np.median(stage_ncc)) if stage_ncc.size else 0.0
    if coherence < min_template_coherence:
        return pk, 0.0

    rr = np.diff(pk)
    rr_phys = rr[(rr >= min_rr) & (rr <= int(round(1.8 * fs)))]
    if rr_phys.size < 3:
        return pk, 0.0
    med_rr = float(np.median(rr_phys))

    # Scale NCC threshold with the user's `thr` slider (default thr = 0.20 ->
    # thr_scale = 1.0)
    thr_scale = float(np.clip(float(thr) / 0.20, 0.40, 2.20))
    thr_ncc = float(
        np.clip(
            max(0.32, 0.58 * coherence) * (0.55 + 0.45 * thr_scale), 0.22, 0.88
        )
    )

    # Candidates must pass BOTH the template match threshold AND the user's
    # [fp1, fp2] energy threshold (v_thresh)
    cand_all, _ = scipy.signal.find_peaks(
        ncc, distance=max(1, min(min_rr, int(round(0.18 * fs)))), height=thr_ncc
    )
    energy_ok = v[cand_all] >= (0.55 * v_thresh[cand_all])
    med_peak_amp = max(
        float(np.median(np.maximum(peak_sign * x_qrs[valid_pk], 0.0))), 1e-9
    )
    amp_ok = (peak_sign * x_qrs[cand_all]) >= (
        0.28 * med_peak_amp * min(1.2, thr_scale)
    )
    cand = cand_all[energy_ok & amp_ok]
    if cand.size < 4:
        return pk, 0.0

    out = _select_beat_train_dp(
        cand, ncc, med_rr, min_rr=min_rr, base_thr=thr_ncc
    )

    # Search back for missed beats in long gaps (> 1.55 x median RR), strictly
    # respecting refractory_sec (min_rr)
    for _ in range(3):
        added = []
        for a, b in zip(out[:-1], out[1:]):
            if b - a > max(1.55 * med_rr, 2.0 * min_rr):
                step_clear = max(min_rr, int(round(0.55 * med_rr)))
                lo = int(a + step_clear)
                hi = int(b - step_clear)
                if hi > lo:
                    sub_ncc = ncc[lo:hi]
                    j = lo + int(np.argmax(sub_ncc))
                    if (
                        ncc[j] >= max(0.25, 0.72 * thr_ncc)
                        and v[j] >= 0.35 * v_thresh[j]
                        and (peak_sign * x_qrs[j]) >= 0.22 * med_peak_amp
                    ):
                        added.append(j)
        if not added:
            break
        out = sorted(out + added)

    # Snap to local QRS extremum on detrended signal first, then exact raw
    # sample extremum within +-16 ms
    snap_qrs = max(1, int(round(0.028 * fs)))
    snap_raw = max(1, int(round(0.016 * fs)))
    snapped_list: list[int] = []
    for p in out:
        a0, a1 = max(0, p - snap_qrs), min(n_samp, p + snap_qrs + 1)
        p_qrs = a0 + int(np.argmax(peak_sign * x[a0:a1]))
        b0, b1 = max(0, p_qrs - snap_raw), min(n_samp, p_qrs + snap_raw + 1)
        snapped_list.append(b0 + int(np.argmax(peak_sign * raw[b0:b1])))

    # Enforce user's refractory_sec (min_rr) strictly after snapping
    snapped: np.ndarray = np.unique(np.asarray(snapped_list, dtype=int))
    if snapped.size > 1:
        filtered = [int(snapped[0])]
        for p_int in map(int, snapped[1:]):
            if p_int - filtered[-1] >= min_rr:
                filtered.append(p_int)
            elif peak_sign * x[p_int] > peak_sign * x[filtered[-1]]:
                filtered[-1] = p_int
        final = np.asarray(filtered, dtype=int)
    else:
        final = snapped

    if final.size < 4:
        return pk, 0.0
    rr_f = np.diff(final) / fs
    cv = float(np.std(rr_f) / np.mean(rr_f)) if np.mean(rr_f) > 0 else 1.0
    valid_f = final[(final >= h) & (final < n_samp - h)]
    score = (
        float(np.median(ncc[valid_f])) * max(0.0, 1.0 - min(cv, 1.0))
        if valid_f.size
        else 0.0
    )
    return final, score


def _select_beat_train_dp(
    cand,
    ncc: np.ndarray,
    med_rr: float,
    min_rr: int = 1,
    base_thr: float = 0.35,
    rhythm_weight: float = 0.55,
) -> list:
    """
    Globally optimal (Viterbi-style) beat-train selection that respects:
      - User's hard minimum refractory interval `min_rr` (`refractory_sec * fs`)
      - Natural sinus arrhythmia deadband (`r in [0.72, 1.35]` incurs zero
        penalty so a real QRS spike
        is never passed over in favor of an earlier noise bump)
      - Sub-cycle splitting prevention (`ncc - 0.55 * base_thr` excess gain +
        steep penalty for r < 0.72).
    """
    c = np.asarray(cand, dtype=int)
    k_cnt = c.size
    if k_cnt == 0:
        return []
    gain = ncc[c].astype(float) - 0.55 * float(base_thr)
    best = gain.copy()
    prev = np.full(k_cnt, -1, dtype=int)
    # Enforce user's min_rr strictly; also prevent splitting a single cardiac
    # cycle into two sub-cycles
    lo_r = max(float(min_rr), 0.58 * float(med_rr))
    hi_r = 2.6 * float(med_rr)
    gap_cost = 0.85
    start = 0
    far_best, far_idx = -np.inf, -1

    def _rhythm_cost(r: float) -> float:
        if 0.72 <= r <= 1.35:
            c1 = 0.0
        elif r < 0.72:
            c1 = 2.2 * (0.72 - r)
        else:
            c1 = 0.85 * (r - 1.35)
        c2 = abs(r - 2.0) + 0.35
        return min(c1, c2)

    for j in range(1, k_cnt):
        while start < j and c[j] - c[start] > hi_r:
            if best[start] > far_best:
                far_best, far_idx = best[start], start
            start += 1
        if (
            far_idx >= 0
            and far_best + gain[j] - rhythm_weight * gap_cost > best[j]
        ):
            best[j] = far_best + gain[j] - rhythm_weight * gap_cost
            prev[j] = far_idx
        for i in range(start, j):
            d = float(c[j] - c[i])
            if d < lo_r:
                continue
            cost = _rhythm_cost(d / med_rr)
            val = best[i] + gain[j] - rhythm_weight * cost
            if val > best[j]:
                best[j] = val
                prev[j] = i
    j = int(np.argmax(best))
    path = []
    while j >= 0:
        path.append(int(c[j]))
        j = int(prev[j])
    return path[::-1]


# pylint: disable=invalid-name
def _detect_r_peaks_core(
    data: np.ndarray,
    fs: float,
    winlen: float,
    fp1: float,
    fp2: float,
    thr: float,
    peak_sign: float,
    refractory_sec: float,
    _prep: dict[str, Any] | None = None,
) -> np.ndarray:
    """Stages 1-2 of the Pan-Tompkins LFP detector sharing `_prep` with Stage 3
    and the Quality Gate.
    """
    # pylint: enable=invalid-name
    prep = (
        _prep
        if _prep is not None
        else _prepare_qrs_detection_signals(
            data,
            fs,
            winlen=winlen,
            fp1=fp1,
            fp2=fp2,
            thr=thr,
            refractory_sec=refractory_sec,
        )
    )
    core_cache = (
        prep.setdefault("_core_peaks_cache", {})
        if isinstance(prep, dict)
        else {}
    )
    sgn_key = 1 if peak_sign > 0 else -1
    if sgn_key in core_cache:
        return core_cache[sgn_key].copy()

    raw = prep["raw"]
    x0 = prep["x0"]
    v = prep["v"]
    v_thresh = prep["v_thresh"]
    min_dist = prep["min_rr"]
    n_samp = len(raw)

    vpeakloc = prep.get("_vpeakloc") if isinstance(prep, dict) else None
    if vpeakloc is None:
        cand_peaks, _ = scipy.signal.find_peaks(v, distance=min_dist)
        valid_mask = v[cand_peaks] > v_thresh[cand_peaks]
        vpeakloc = cand_peaks[valid_mask]
        if isinstance(prep, dict):
            prep["_vpeakloc"] = vpeakloc

    # Map back to QRS local extrema using baseline-detrended x0 first, then snap
    # within +-16 ms to raw data
    r_peaks_list: list[int] = []
    half_search = int(round(0.10 * fs))
    snap_raw = max(1, int(round(0.016 * fs)))
    sx0 = x0 if peak_sign > 0 else -x0
    sraw = raw if peak_sign > 0 else -raw
    for p_idx in vpeakloc:
        s_start = max(0, int(p_idx) - half_search)
        s_end = min(n_samp, int(p_idx) + half_search)
        if s_end > s_start:
            p_qrs = s_start + int(np.argmax(sx0[s_start:s_end]))
            b0 = max(0, p_qrs - snap_raw)
            b1 = min(n_samp, p_qrs + snap_raw + 1)
            local_ext = b0 + int(np.argmax(sraw[b0:b1]))
            r_peaks_list.append(local_ext)

    r_peaks: np.ndarray = np.unique(r_peaks_list)

    # Stage 2: Vectorized cross-correlation re-alignment with average QRS peak +
    # local extremum snap
    if len(r_peaks) >= 4:
        align_half = max(3, int(round(0.10 * fs)))
        max_lag = max(1, int(round(0.05 * fs)))
        snap_radius = max(1, int(round(0.016 * fs)))
        win_w = 2 * align_half + 1

        valid_p = r_peaks[
            (r_peaks >= align_half) & (r_peaks < n_samp - align_half)
        ]
        if len(valid_p) >= 3 and n_samp >= win_w:
            x0_wins = sliding_window_view(x0, win_w)
            vb_mat = x0_wins[valid_p - align_half]
            vb_centered = vb_mat - np.mean(vb_mat, axis=1, keepdims=True)
            avg_peak = np.mean(vb_centered, axis=0)
            avg_norm = float(np.linalg.norm(avg_peak))
            if avg_norm > 1e-8:
                avg_unit = avg_peak / avg_norm
                lags = np.arange(-max_lag, max_lag + 1, dtype=int)
                realigned = [int(r_peaks[0])]
                interior_p = r_peaks[1:-1]
                in_bounds = (interior_p - align_half - max_lag >= 0) & (
                    interior_p + align_half + max_lag < n_samp
                )
                ib_peaks = interior_p[in_bounds]
                best_lags_list = []
                if len(ib_peaks) > 0:
                    start_idx = (ib_peaks[:, None] + lags[None, :]) - align_half
                    segs = x0_wins[start_idx]
                    segs_c = segs - np.mean(segs, axis=2, keepdims=True)
                    segs_norm = np.linalg.norm(segs_c, axis=2)
                    dots = segs_c @ avg_unit
                    corrs = np.where(
                        segs_norm > 1e-8,
                        dots / np.maximum(segs_norm, 1e-12),
                        -np.inf,
                    )
                    best_lags_list = lags[np.argmax(corrs, axis=1)].tolist()
                ib_iter = iter(best_lags_list)
                for ii in range(1, len(r_peaks) - 1):
                    p_curr = int(r_peaks[ii])
                    if in_bounds[ii - 1]:
                        p_corr = p_curr + next(ib_iter)
                        n0 = max(0, p_corr - snap_radius)
                        n1 = min(n_samp, p_corr + snap_radius + 1)
                        p_opt = n0 + int(np.argmax(sraw[n0:n1]))
                        realigned.append(p_opt)
                    else:
                        realigned.append(p_curr)
                realigned.append(int(r_peaks[-1]))
                r_peaks = np.unique(realigned)

    # Enforce physiological refractory period (min_dist = refractory_sec * fs)
    # using detrended QRS amplitude
    if len(r_peaks) > 1:
        filtered = [int(r_peaks[0])]
        for p in r_peaks[1:]:
            p_int = int(p)
            if p_int - filtered[-1] >= min_dist:
                filtered.append(p_int)
            else:
                if sx0[p_int] > sx0[filtered[-1]]:
                    filtered[-1] = p_int
        r_peaks = np.array(filtered, dtype=int)

    core_cache[sgn_key] = r_peaks.copy()
    return r_peaks


def _kf_rts_1d_batch(
    y_mat: np.ndarray,
    a_val: float,
    q_vec: np.ndarray,
    r_mat: np.ndarray,
    x0_vec: np.ndarray,
    bu_mat: np.ndarray,
    qmean_vec: np.ndarray,
    compute_energy: bool = False,
) -> dict[str, Any]:
    """
    Vectorized Joseph-stabilized 1D Kalman Filter & Rauch-Tung-Striebel Smoother
    across M parallel
    cardiac phases (rows) over N heartbeats (columns). Mathematically and
    numerically identical
    (to <1e-14 IEEE-754 precision) to calling `kf_rts` M times with 1x1 state
    matrices.
    """
    m_rows, n_samp = y_mat.shape
    x_filt = np.zeros((m_rows, n_samp), dtype=float)
    x_minus_mat = np.zeros((m_rows, n_samp), dtype=float)
    p_filt = np.zeros((m_rows, n_samp), dtype=float)
    p_minus_mat = np.zeros((m_rows, n_samp), dtype=float)
    innovations = np.zeros((m_rows, n_samp), dtype=float)
    energy = np.zeros(m_rows, dtype=float)

    x_minus = np.asarray(x0_vec, dtype=float).copy()
    p_minus = np.full(m_rows, 1e10, dtype=float)
    a_sq = float(a_val) * float(a_val)
    log_2pi = float(np.log(2.0 * np.pi))

    for k in range(n_samp):
        x_minus_mat[:, k] = x_minus
        p_minus_mat[:, k] = p_minus

        y_k = y_mat[:, k]
        r_k = r_mat[:, k]
        valid = ~np.isnan(y_k)

        s_k = np.where(valid, p_minus + r_k, 1.0)
        k_gain = np.where(valid, p_minus / s_k, 0.0)
        v_k = np.where(valid, y_k - x_minus, 0.0)
        innovations[:, k] = v_k

        x_plus = np.where(valid, x_minus + k_gain * v_k, x_minus)
        i_kc = 1.0 - k_gain
        p_plus = np.where(
            valid, (i_kc * i_kc) * p_minus + (k_gain * k_gain) * r_k, p_minus
        )

        if compute_energy:
            pos_s = valid & (s_k > 0.0)
            if np.any(pos_s):
                s_safe = np.where(pos_s, s_k, 1.0)
                energy[pos_s] += 0.5 * (
                    np.log(s_safe[pos_s])
                    + (v_k[pos_s] * v_k[pos_s]) / s_safe[pos_s]
                    + log_2pi
                )

        x_filt[:, k] = x_plus
        p_filt[:, k] = p_plus

        if k < n_samp - 1:
            x_minus = a_val * x_plus + bu_mat[:, k] + qmean_vec
            p_minus = a_sq * p_plus + q_vec

    x_smooth = np.zeros((m_rows, n_samp), dtype=float)
    p_smooth = np.zeros((m_rows, n_samp), dtype=float)
    x_smooth[:, n_samp - 1] = x_filt[:, n_samp - 1]
    p_smooth[:, n_samp - 1] = p_filt[:, n_samp - 1]

    for k in range(n_samp - 2, -1, -1):
        p_m_next = p_minus_mat[:, k + 1]
        g_k = np.where(p_m_next != 0.0, (p_filt[:, k] * a_val) / p_m_next, 0.0)
        x_smooth[:, k] = x_filt[:, k] + g_k * (
            x_smooth[:, k + 1] - x_minus_mat[:, k + 1]
        )
        p_smooth[:, k] = p_filt[:, k] + (g_k * g_k) * (
            p_smooth[:, k + 1] - p_m_next
        )

    return {
        "X_smooth": x_smooth,
        "P_smooth": p_smooth,
        "X_filt": x_filt,
        "innovations": innovations,
        "energy": energy,
    }


# pylint: disable=invalid-name
def kf_rts(
    Y: np.ndarray,
    A: np.ndarray,
    C: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
    B: np.ndarray | None = None,
    u: np.ndarray | None = None,
    Qmean: np.ndarray | None = None,
    compute_energy: bool = False,
) -> dict[str, Any]:
    """Sequential Joseph-stabilized linear Kalman Filter & Rauch-Tung-Striebel
    Smoother.
    """
    # pylint: enable=invalid-name
    y_in = np.atleast_2d(Y)
    r, n_samp = y_in.shape
    m = A.shape[0]

    # Fast scalar specialization when m == 1 and r == 1
    if m == 1 and r == 1 and P0 is None:
        a_val = float(A[0, 0])
        c_val = float(C[0, 0])
        if c_val == 1.0:
            x0_v = np.array(
                [0.0 if x0 is None else float(np.asarray(x0).ravel()[0])],
                dtype=float,
            )
            q_v = np.array([float(np.asarray(Q).ravel()[0])], dtype=float)
            qm_v = np.array(
                [0.0 if Qmean is None else float(np.asarray(Qmean).ravel()[0])],
                dtype=float,
            )
            r_row = np.asarray(R, dtype=float).ravel()
            if r_row.size != n_samp:
                r_row = np.full(n_samp, float(r_row[0]), dtype=float)
            if B is not None and u is not None:
                bu_row = (
                    np.asarray(u, dtype=float)
                    @ np.asarray(B, dtype=float).ravel()
                ).reshape(1, n_samp)
            else:
                bu_row = np.zeros((1, n_samp), dtype=float)
            res_1d = _kf_rts_1d_batch(
                y_mat=y_in.astype(float),
                a_val=a_val,
                q_vec=q_v,
                r_mat=r_row.reshape((1, n_samp)),
                x0_vec=x0_v,
                bu_mat=bu_row,
                qmean_vec=qm_v,
                compute_energy=compute_energy,
            )
            return {
                "X_smooth": res_1d["X_smooth"],
                "P_smooth": res_1d["P_smooth"].reshape((1, 1, n_samp)),
                "X_filt": res_1d["X_filt"],
                "innovations": res_1d["innovations"],
                "energy": float(res_1d["energy"][0]),
            }

    x0_in = np.zeros(m) if x0 is None else np.asarray(x0, dtype=float).ravel()
    p0_mat = 1e10 * np.eye(m) if P0 is None else np.asarray(P0, dtype=float)
    qmean_in = (
        np.zeros(m) if Qmean is None else np.asarray(Qmean, dtype=float).ravel()
    )

    x_filt = np.zeros((m, n_samp))
    x_minus_mat = np.zeros((m, n_samp))
    p_filt = np.zeros((m, m, n_samp))
    p_minus_mat = np.zeros((m, m, n_samp))
    innovations = np.zeros((r, n_samp))

    energy = 0.0
    x_minus = x0_in.copy()
    p_minus_k = p0_mat.copy()
    eye_m = np.eye(m)

    if np.ndim(R) == 0:
        r_arr = np.full((n_samp, r), float(R))
    elif np.ndim(R) == 1:
        if len(R) == n_samp and r == 1:
            r_arr = R.reshape(n_samp, 1)
        elif len(R) == r:
            r_arr = np.tile(R, (n_samp, 1))
        else:
            r_arr = np.full((n_samp, r), float(R[0]))
    else:
        r_arr = np.asarray(R, dtype=float)

    for k in range(n_samp):
        x_minus_mat[:, k] = x_minus
        p_minus_mat[:, :, k] = p_minus_k

        y_k = y_in[:, k]
        r_k = np.diag(r_arr[k, :])

        if np.any(np.isnan(y_k)):
            x_plus = x_minus.copy()
            p_plus = p_minus_k.copy()
            innovations[:, k] = 0.0
        else:
            s_k = C @ p_minus_k @ C.T + r_k
            try:
                k_gain = p_minus_k @ C.T @ np.linalg.inv(s_k)
            except np.linalg.LinAlgError:
                k_gain = p_minus_k @ C.T @ np.linalg.pinv(s_k)

            v_k = y_k - C @ x_minus
            innovations[:, k] = v_k
            x_plus = x_minus + k_gain @ v_k

            # Joseph stabilized covariance update
            i_kc = eye_m - k_gain @ C
            p_plus = i_kc @ p_minus_k @ i_kc.T + k_gain @ r_k @ k_gain.T

            if compute_energy:
                try:
                    _, logdet = np.linalg.slogdet(s_k)
                    energy += 0.5 * (
                        logdet
                        + v_k.T @ np.linalg.inv(s_k) @ v_k
                        + r * np.log(2.0 * np.pi)
                    )
                except (np.linalg.LinAlgError, ValueError):
                    pass

        x_filt[:, k] = x_plus
        p_filt[:, :, k] = p_plus

        if k < n_samp - 1:
            bu_k = (
                (B @ u[k, :])
                if (B is not None and u is not None)
                else np.zeros(m)
            )
            x_minus = A @ x_plus + bu_k + qmean_in
            p_minus_k = A @ p_plus @ A.T + Q

    # RTS Smoother (backward pass)
    x_smooth = np.zeros((m, n_samp))
    p_smooth = np.zeros((m, m, n_samp))

    x_smooth[:, n_samp - 1] = x_filt[:, n_samp - 1]
    p_smooth[:, :, n_samp - 1] = p_filt[:, :, n_samp - 1]

    for k in range(n_samp - 2, -1, -1):
        try:
            g_k = (
                p_filt[:, :, k] @ A.T @ np.linalg.inv(p_minus_mat[:, :, k + 1])
            )
        except np.linalg.LinAlgError:
            g_k = (
                p_filt[:, :, k] @ A.T @ np.linalg.pinv(p_minus_mat[:, :, k + 1])
            )

        x_smooth[:, k] = x_filt[:, k] + g_k @ (
            x_smooth[:, k + 1] - x_minus_mat[:, k + 1]
        )
        p_smooth[:, :, k] = (
            p_filt[:, :, k]
            + g_k @ (p_smooth[:, :, k + 1] - p_minus_mat[:, :, k + 1]) @ g_k.T
        )

    return {
        "X_smooth": x_smooth,
        "P_smooth": p_smooth,
        "X_filt": x_filt,
        "innovations": innovations,
        "energy": float(energy),
    }


def fit_ar_burg(x: np.ndarray, order: int = 6) -> np.ndarray:
    """Fit Autoregressive (AR) model coefficients using Burg's lattice method
    (exact match to MATLAB arburg).
    """
    x = np.asarray(x, dtype=float).ravel()
    n_samp = len(x)
    if n_samp <= order:
        return np.pad([1.0], (0, order), mode="constant")

    ef = x.copy()
    eb = x.copy()
    a = np.array([1.0])

    for _ in range(order):
        ef_m = ef[1:]
        eb_m = eb[:-1]
        denom = float(np.dot(ef_m, ef_m) + np.dot(eb_m, eb_m))
        if denom < 1e-12:
            break
        k_m = -2.0 * float(np.dot(eb_m, ef_m)) / denom
        a = np.append(a, 0.0) + k_m * np.append(0.0, a[::-1])
        ef, eb = ef_m + k_m * eb_m, eb_m + k_m * ef_m

    return a


def snr_measured(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float,
    bl_filt_cutoff: float | None = 30.0,
) -> dict[str, Any]:
    """
    Exact Python counterpart to SNRmeasured.m + extractQRS.m.
    Returns activity_only_mask, signal_bl_removed, and SNR (background-to-QRS
    power ratio in a.u.).
    """
    sig = np.asarray(signal, dtype=float).ravel()
    n_samp = len(sig)

    w_qrs = int(np.ceil(0.15 * fs))
    qrs_mask = np.zeros(n_samp, dtype=bool)
    for r in np.asarray(r_peaks, dtype=int).ravel():
        if 0 <= r < n_samp:
            qrs_mask[max(0, r - w_qrs) : min(n_samp, r + w_qrs + 1)] = True

    activity_only_mask = ~qrs_mask
    qrs_only = sig[qrs_mask]

    if (
        bl_filt_cutoff is not None
        and bl_filt_cutoff > 0.0
        and fs > 2.0 * bl_filt_cutoff
    ):
        signal_bl_removed = butter_filt_stabilized(
            sig, bl_filt_cutoff, fs, ftype="high", use_filtfilt=True, order=6
        )
    else:
        signal_bl_removed = sig.copy()

    act_vals = np.abs(signal_bl_removed[activity_only_mask])
    if len(act_vals) > 0:
        try:
            outlier_cutoff = float(np.quantile(act_vals, 0.999, method="hazen"))
        except TypeError:
            outlier_cutoff = float(np.quantile(act_vals, 0.999))
        twenty_ms_samples = max(1, _mround(0.01 * fs))
        outlier_mask = (
            pd.Series(np.abs(signal_bl_removed) > outlier_cutoff)
            .rolling(twenty_ms_samples, min_periods=1, center=True)
            .max()
            .to_numpy()
            .astype(bool)
        )
        activity_only_mask = activity_only_mask & (~outlier_mask)

    activity_only = signal_bl_removed[activity_only_mask]
    qrs_power = float(np.mean(qrs_only**2)) if len(qrs_only) > 0 else 1e-12
    act_power = (
        float(np.mean(activity_only**2)) if len(activity_only) > 0 else 0.0
    )
    snr_val = act_power / max(qrs_power, 1e-12)

    return {
        "SNR": snr_val,
        "activity_only": activity_only,
        "activity_only_mask": activity_only_mask,
        "signal_bl_removed": signal_bl_removed,
    }


def preflight_ecg_gate(
    signal: np.ndarray,
    fs: float = 250.0,
    fp1: float = 5.0,
    fp2: float = 12.0,
    thr: float = 0.20,
    refractory_sec: float = 0.40,
) -> dict[str, Any]:
    """Run automated 3-Tier Pre-Flight Gate for cardiac ECG contamination.

    Screens a `250 Hz µV` LFP channel for volume-conducted cardiac QRS/P-T
    artifacts before PATS subtraction so clean neural recordings are never
    over-subtracted (Stam et al., *Clin. Neurophysiol.* 2023; Petersen et al.,
    *IEEE Access* 2020):
      - **Tier 1 (Autocorrelation):** Normalized peak `r_max >= 0.15` within
        the cardiac lag window `[refractory_sec, 1500 ms]` (`40–150 bpm`).
      - **Tier 2 (RR Regularity):** Unrefined Pan-Tompkins inter-beat `CV_RR
        <= 0.35` within physiological heart-rate bounds.
      - **Tier 3 (Spike Sharpness):** First-derivative kurtosis `>= 4.0`
        (`>= 3.2` when paired with Tiers 1–2) for leptokurtic QRS spikes.

    Args:
        signal: 1D time-domain LFP signal array (`250 Hz µV`).
        fs: Sampling frequency in `Hz` (default `250.0`).
        fp1: Lower Pan-Tompkins QRS bandpass cutoff in `Hz` (default `5.0`).
        fp2: Upper Pan-Tompkins QRS bandpass cutoff in `Hz` (default `12.0`).
        thr: Adaptive moving-maximum energy threshold multiplier (default
            `0.20`).
        refractory_sec: Minimum physiological RR interval in seconds (default
            `0.40`).

    Returns:
        Dictionary with `gate_passed`, `ecg_detected`, `heart_rate_bpm`,
        `autocorr_max`, `rr_cv`, `kurtosis`, `num_peaks`, refined `r_peaks`
        (sample indices), `r_peaks_stage1`, `recommendation`, and per-tier pass
        flags.
    """
    data = np.asarray(signal, dtype=float).ravel()
    n_samp = len(data)
    if n_samp < int(fs * 2.0):
        return {
            "gate_passed": False,
            "ecg_detected": False,
            "heart_rate_bpm": 0.0,
            "autocorr_max": 0.0,
            "rr_cv": 1.0,
            "kurtosis": 0.0,
            "num_peaks": 0,
            "r_peaks": np.array([], dtype=int),
            "recommendation": (
                "Recording too short (< 2s) — Raw Retention Recommended"
            ),
            "tier1_autocorr": False,
            "tier2_regularity": False,
            "tier3_kurtosis": False,
        }

    # Shared preprocessing governed by user inputs (fp1, fp2, thr,
    # refractory_sec)
    prep = _prepare_qrs_detection_signals(
        data, fs, fp1=fp1, fp2=fp2, thr=thr, refractory_sec=refractory_sec
    )
    y_cardiac = prep["y_bp"]

    # Tier 1: Autocorrelation in cardiac lag window [refractory_sec, 1500 ms]
    lag_min = prep["min_rr"]
    lag_max = min(int(round(1.50 * fs)), n_samp // 2)

    var_y = np.var(y_cardiac)
    if var_y > 1e-12 and lag_max > lag_min:
        autocorr_full = scipy.signal.correlate(
            y_cardiac, y_cardiac, mode="full", method="fft"
        )[n_samp - 1 :]
        autocorr_norm = autocorr_full / (n_samp * var_y + 1e-12)
        cardiac_window = autocorr_norm[lag_min:lag_max]
        r_max = (
            float(np.max(cardiac_window)) if len(cardiac_window) > 0 else 0.0
        )
    else:
        r_max = 0.0

    tier1_pass = r_max >= 0.15

    # Tier 2: Peak detection and RR Regularity.
    # Regularity is judged on the UNREFINED Pan-Tompkins beats so the
    # RR-consistency cleanup of the
    # matched-filter stage cannot make non-cardiac activity look regular (no
    # gate bias).
    max_hr_bpm = max(150.0, 60.0 / max(float(refractory_sec), 0.20))
    peaks = detect_r_peaks_pan_tompkins(
        data,
        fs=fs,
        fp1=fp1,
        fp2=fp2,
        thr=thr,
        refractory_sec=refractory_sec,
        refine=False,
        _prep=prep,
    )
    num_peaks = len(peaks)
    if num_peaks >= 4:
        rr_sec = np.diff(peaks) / fs
        mean_rr = float(np.mean(rr_sec))
        std_rr = float(np.std(rr_sec))
        cv_rr = float(std_rr / mean_rr) if mean_rr > 0 else 1.0
        hr_bpm = float(60.0 / mean_rr) if mean_rr > 0 else 0.0
        tier2_pass = (cv_rr <= 0.35) and (40.0 <= hr_bpm <= max_hr_bpm)
    else:
        cv_rr = 1.0
        hr_bpm = 0.0
        tier2_pass = False

    # Tier 3: Kurtosis of the first derivative (spike sharpness)
    diff_data = np.diff(y_cardiac)
    std_diff = np.std(diff_data)
    if std_diff > 1e-12:
        kurtosis = float(
            np.mean(((diff_data - np.mean(diff_data)) / std_diff) ** 4)
        )
    else:
        kurtosis = 0.0

    tier1_pass = r_max >= 0.15
    tier3_pass = kurtosis >= 4.0

    # Overall 3-Tier Advisory Decision:
    # Requires cardiac periodicity/regularity alongside spike morphology so
    # non-periodic step transients
    # (e.g., r_max < 0.10, RR CV > 35%) are not falsely flagged by kurtosis
    # alone.
    c_kurt = (
        (kurtosis >= 4.0)
        and (r_max >= 0.15 or cv_rr <= 0.30)
        and (num_peaks >= 4)
        and (40.0 <= hr_bpm <= max(160.0, max_hr_bpm))
    )
    c_autocorr = (
        (r_max >= 0.20)
        and (cv_rr <= 0.38)
        and (num_peaks >= 4)
        and (40.0 <= hr_bpm <= max(160.0, max_hr_bpm))
    )
    c_regular = (
        (cv_rr <= 0.25)
        and (r_max >= 0.12 or kurtosis >= 3.5)
        and (num_peaks >= 4)
        and (40.0 <= hr_bpm <= max(160.0, max_hr_bpm))
    )
    c_combo = (
        (tier1_pass and tier2_pass and kurtosis >= 3.2)
        or (tier3_pass and tier2_pass)
        or (r_max >= 0.20 and tier3_pass)
    )

    ecg_detected = bool(c_kurt or c_autocorr or c_regular or c_combo)

    if ecg_detected:
        rec = (
            f"ECG Artifact Detected ({hr_bpm:.1f} bpm, "
            f"Kurtosis: {kurtosis:.1f}) — Subtraction Recommended"
        )
    else:
        rec = (
            f"Low ECG Contamination (Kurtosis: {kurtosis:.1f}, "
            f"Autocorr: {r_max:.2f}) — Raw Retention Recommended"
        )

    # Beats used for template subtraction & plot markers: Stage-3 matched-filter
    # refined detection
    # (polarity chosen by template coherence, spurious beats removed, missed
    # beats recovered, snapped to QRS extremum).
    r_peaks_refined = detect_r_peaks_pan_tompkins(
        data,
        fs=fs,
        fp1=fp1,
        fp2=fp2,
        thr=thr,
        refractory_sec=refractory_sec,
        refine=True,
        _prep=prep,
    )
    if len(r_peaks_refined) < 3:
        r_peaks_refined = peaks
    if len(r_peaks_refined) >= 4:
        rr_ref = np.diff(r_peaks_refined) / fs
        hr_bpm = (
            float(60.0 / np.mean(rr_ref)) if np.mean(rr_ref) > 0 else hr_bpm
        )

    return {
        "gate_passed": bool(ecg_detected),
        "ecg_detected": bool(ecg_detected),
        "heart_rate_bpm": float(hr_bpm),
        "autocorr_max": float(r_max),
        "rr_cv": float(cv_rr),
        "kurtosis": float(kurtosis),
        "num_peaks": len(r_peaks_refined),
        "r_peaks": r_peaks_refined,
        "r_peaks_stage1": peaks,
        "recommendation": rec,
        "tier1_autocorr": bool(tier1_pass),
        "tier2_regularity": bool(tier2_pass),
        "tier3_kurtosis": bool(tier3_pass),
    }


def run_pats(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float = 250.0,
    variant: int = 4,
    fpl: float = 50.0,
    fast_mode: bool = True,
    template_mode: str = "continuous",
    template_gain: float = 1.0,
    matlab_exact: bool = False,
    use_poly: bool = False,
    delays: int = 0,
) -> dict[str, Any]:
    """Run PATS state-space Kalman-RTS cardiac template subtraction on LFP.

    Estimates and subtracts beat-by-beat time-varying cardiac P-QRS-T volume
    conduction from `250 Hz µV` LFP signals via `AR(6)` background neural
    whitening, PCA/RR beat-shape subspace regression, Joseph-stabilized
    Kalman-Filter & Rauch-Tung-Striebel (Kalman-RTS) template smoothing, and
    LFP-safe unwhitening (Petersen et al., *IEEE Access* 2020; Stam et al.,
    *Clin. Neurophysiol.* 2023).

    Args:
        signal: 1D time-domain LFP signal array (`250 Hz µV` or `a.u.`).
        r_peaks: 1D integer array of detected R-peak sample indices.
        fs: Sampling frequency in `Hz` (default `250.0`).
        variant: Exogenous beat-shape feature variant (`0`: none, `1`: RR,
            `2`: peak amplitude, `3`: RR + amplitude, `4`: 3-PC SVD subspace,
            `5`: 3-PC SVD + RR; default `4`).
        fpl: Mains powerline notch frequency in `Hz` (default `50.0`).
        fast_mode: If True, use single-pass vectorized 1D Kalman-RTS smoothing;
            if False, run 1-step EM process-noise refinement.
        template_mode: Subtraction envelope mode (`"continuous"` full-cycle
            cross-faded PATS, `"bounded"` `[-100, +180] ms` QRS window,
            `"aggressive"` hybrid PATS + Bayesian per-beat OLS scaling, or
            `"matlab"` exact 1:1 `PATS.m` counterpart).
        template_gain: Scalar multiplier on subtracted cardiac template
            amplitude (default `1.0`).
        matlab_exact: If True, execute the exact 1:1 `PATS.m` reference port.
        use_poly: Expand shape features with polynomial interactions in
            `matlab_exact` mode.
        delays: Number of delayed-beat shape feature lags in `matlab_exact`
            mode (default `0`).

    Returns:
        Dictionary with `clean_signal` (`µV`), `ecg_estimate` (`µV`),
        `signal_white`, `subtraction_white`, `ar_coeffs`, `template_est`
        (`(n_beats, template_len)`), `noise_variance`, and `r_peaks`.
    """
    sig = np.asarray(signal, dtype=float).ravel()
    n_samp = len(sig)
    r_peaks = np.sort(np.asarray(r_peaks, dtype=int).ravel())
    r_peaks = r_peaks[(r_peaks >= 0) & (r_peaks < n_samp)]
    num_qrs = len(r_peaks)

    if num_qrs < 3:
        return {
            "clean_signal": sig.copy(),
            "ecg_estimate": np.zeros(n_samp),
            "signal_white": sig.copy(),
            "subtraction_white": np.zeros(n_samp),
            "ar_coeffs": np.array([1.0]),
            "template_est": np.zeros((num_qrs, 1)),
            "noise_variance": np.ones(n_samp),
            "r_peaks": r_peaks,
        }

    mode_str = str(template_mode).strip().lower()
    if matlab_exact or mode_str == "matlab":
        distance = np.diff(r_peaks)
        center = np.concatenate(
            [[0], np.ceil(distance / 2.0).astype(int) + r_peaks[:-1], [n_samp]]
        )

        template_len = _mround(1.2 * float(np.mean(distance)))
        if template_len % 2 == 0:
            template_len += 1
        template_r_peak_loc = (template_len + 1) // 2 - 1
        template_half_len = template_len // 2

        length_left = r_peaks - center[:-1]
        length_right = center[1:] - 1 - r_peaks
        max_length_left = int(np.max(length_left))
        max_length_right = int(np.max(length_right))
        max_length = max_length_left + max_length_right + 1
        beat_mat_r_peak_idx = max_length_left

        beats = np.zeros((num_qrs, max_length))
        if variant > 1:
            for ii in range(num_qrs):
                ldiff = int(r_peaks[ii]) - max_length_left
                rdiff = n_samp - 1 - (int(r_peaks[ii]) + max_length_right)
                if ldiff < 0:
                    beats[ii, -ldiff:] = sig[
                        : int(r_peaks[ii]) + max_length_right + 1
                    ]
                elif rdiff < 0:
                    beats[ii, : max_length + rdiff] = sig[
                        int(r_peaks[ii]) - max_length_left :
                    ]
                else:
                    beats[ii, :] = sig[
                        int(r_peaks[ii]) - max_length_left : int(r_peaks[ii])
                        + max_length_right
                        + 1
                    ]

        if variant == 0:
            input_signals = np.zeros((num_qrs, 0))
            n_features = 0
        else:
            dist_col = (
                np.concatenate([[distance[0]], distance])
                .astype(float)
                .reshape(-1, 1)
            )
            if variant == 1:
                shape_sig_raw = dist_col
            elif variant == 2:
                shape_sig_raw = np.max(np.abs(beats), axis=1, keepdims=True)
            elif variant == 3:
                shape_sig_raw = np.column_stack(
                    [dist_col, np.max(np.abs(beats), axis=1, keepdims=True)]
                )
            elif variant in (4, 5):
                qrs_hw = _mround(0.1 * fs)
                qrs_complexes = beats[
                    :,
                    beat_mat_r_peak_idx - qrs_hw : beat_mat_r_peak_idx
                    + qrs_hw
                    + 1,
                ]
                sub_qrs = (
                    qrs_complexes[5:-5, :] if num_qrs > 12 else qrs_complexes
                )
                _, _, v_t = np.linalg.svd(sub_qrs, full_matrices=False)
                v_mat = v_t.T
                pcs = qrs_complexes @ v_mat[:, :3]
                shape_sig_raw = (
                    pcs if variant == 4 else np.column_stack([pcs, dist_col])
                )
            else:
                shape_sig_raw = np.zeros((num_qrs, 0))

            ref_slice = (
                shape_sig_raw[5:-5, :] if num_qrs > 12 else shape_sig_raw
            )
            shape_sig = (
                shape_sig_raw - np.mean(ref_slice, axis=0, keepdims=True)
            ) / np.std(ref_slice, axis=0, ddof=1, keepdims=True)

            if use_poly:
                ndim_s = shape_sig.shape[1]
                ones_col = np.ones((num_qrs, 1))
                if ndim_s == 1:
                    feat_base = np.column_stack(
                        [
                            shape_sig**5,
                            shape_sig**4,
                            shape_sig**3,
                            shape_sig**2,
                            shape_sig,
                            ones_col,
                        ]
                    )
                elif ndim_s == 2:
                    feat_base = np.column_stack(
                        [
                            np.prod(shape_sig, axis=1, keepdims=True),
                            shape_sig[:, 0:1],
                            shape_sig[:, 1:2],
                            ones_col,
                        ]
                    )
                elif ndim_s == 3:
                    feat_base = np.column_stack(
                        [
                            np.prod(shape_sig, axis=1, keepdims=True),
                            np.prod(
                                shape_sig[:, [0, 1]], axis=1, keepdims=True
                            ),
                            np.prod(
                                shape_sig[:, [0, 2]], axis=1, keepdims=True
                            ),
                            np.prod(
                                shape_sig[:, [1, 2]], axis=1, keepdims=True
                            ),
                            shape_sig[:, 0:1],
                            shape_sig[:, 1:2],
                            shape_sig[:, 2:3],
                            ones_col,
                        ]
                    )
                else:
                    feat_base = shape_sig
            else:
                feat_base = shape_sig

            nin = shape_sig.shape[1]
            n_base = feat_base.shape[1]
            if delays > 0 and nin > 0:
                input_signals = np.zeros((num_qrs, n_base + delays * nin))
                input_signals[:, :n_base] = feat_base
                for d_idx in range(1, delays + 1):
                    delayed_block = np.vstack(
                        [
                            np.tile(shape_sig[0:1, :], (d_idx, 1)),
                            shape_sig[:-d_idx, :],
                        ]
                    )
                    input_signals[
                        :, n_base + (d_idx - 1) * nin : n_base + d_idx * nin
                    ] = delayed_block
            else:
                input_signals = feat_base
            n_features = input_signals.shape[1]

        # Step 1 in PATS.m: Whitening using SNRmeasured (30 Hz highpass + 99.9%
        # Hazen quantile + 5s edge mask)
        snr1 = snr_measured(sig, r_peaks, fs, bl_filt_cutoff=30.0)
        act_sig = snr1["signal_bl_removed"].copy()
        act_sig[~snr1["activity_only_mask"]] = np.nan
        edge5 = _mround(5.0 * fs)
        if n_samp > 2 * edge5:
            act_sig[:edge5] = np.nan
            act_sig[n_samp - edge5 - 1 :] = np.nan
        valid_act = act_sig[~np.isnan(act_sig)]
        if len(valid_act) <= 6:
            valid_act = sig[~np.isnan(sig)]
        ar_coeffs = fit_ar_burg(valid_act, order=6)
        signal_white = scipy.signal.lfilter(ar_coeffs, [1.0], sig)

        # Step 2 in PATS.m: Moving variance R(t) on whitened signal
        snr2 = snr_measured(signal_white, r_peaks, fs, bl_filt_cutoff=30.0)
        not_first_last_5s = np.zeros(n_samp, dtype=bool)
        if n_samp > 2 * edge5:
            not_first_last_5s[edge5 - 1 : n_samp - edge5] = True
        else:
            not_first_last_5s[:] = True
        mask_var = snr2["activity_only_mask"] & not_first_last_5s
        noise_variance = np.full(n_samp, np.nan)
        win_var_m = max(3, _mround(0.3 * fs))
        if np.any(mask_var):
            noise_variance[mask_var] = (
                pd.Series(snr2["signal_bl_removed"][mask_var])
                .rolling(win_var_m, min_periods=1, center=True)
                .var(ddof=1)
                .to_numpy()
            )
        noise_variance = (
            pd.Series(noise_variance)
            .interpolate(method="linear")
            .bfill()
            .ffill()
            .to_numpy()
        )

        # Step 3 in PATS.m: 3-state companion Kalman-RTS template tracking
        template_est = np.zeros((num_qrs, template_len))
        p0_vec = 0.1 * np.ones(5 + n_features)
        a_mat = np.array(
            [
                [p0_vec[0], p0_vec[1], p0_vec[2]],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        c_mat = np.array([[1.0, 0.0, 0.0]])
        q_mat = np.zeros((3, 3))
        q_mat[0, 0] = p0_vec[4 + n_features] ** 2
        qmean_vec = np.full(3, p0_vec[3 + n_features])
        b_mat_3 = (
            np.vstack(
                [
                    p0_vec[3 : 3 + n_features].reshape(1, -1),
                    np.zeros((2, n_features)),
                ]
            )
            if n_features > 0
            else None
        )

        for ii in range(template_len):
            offset = ii - template_r_peak_loc
            sig_idces = r_peaks + offset
            valid_idces = sig_idces[(sig_idces >= 0) & (sig_idces < n_samp)]
            meas_sig = signal_white[valid_idces].astype(float)
            emg_var_loc = noise_variance[valid_idces].astype(float)
            if r_peaks[0] + offset < 0:
                meas_sig = np.concatenate([[np.nan], meas_sig])
                emg_var_loc = np.concatenate([[np.nan], emg_var_loc])
            if r_peaks[-1] + offset >= n_samp:
                meas_sig = np.concatenate([meas_sig, [np.nan]])
                emg_var_loc = np.concatenate([emg_var_loc, [np.nan]])

            res_kf = kf_rts(
                Y=meas_sig.reshape(1, -1),
                A=a_mat,
                C=c_mat,
                Q=q_mat,
                R=emg_var_loc,
                B=b_mat_3,
                u=input_signals if n_features > 0 else None,
                Qmean=qmean_vec,
                compute_energy=not fast_mode,
            )
            template_est[:, ii] = res_kf["X_smooth"][0, :]

        # Step 4 in PATS.m: Combine identified time courses into
        # subtractionSignal
        subtraction_white = np.zeros(n_samp)
        for ii in range(num_qrs):
            template_loc = template_est[ii, :]
            r_1b = int(r_peaks[ii]) + 1
            t_r_1b = template_r_peak_loc + 1

            if ii > 0:
                overlap_left = template_len - int(r_peaks[ii] - r_peaks[ii - 1])
            else:
                overlap_left = template_half_len - r_1b + 1

            if overlap_left < 0:
                s_idx = np.arange(r_1b - template_half_len, r_1b + 1) - 1
                subtraction_white[s_idx] = template_loc[:t_r_1b]
                stepsize = 1.0 / (abs(overlap_left) + 1.0)
                weights = np.arange(1, abs(overlap_left) + 1) * stepsize
                idces_gap = np.arange(
                    r_1b - template_half_len + overlap_left,
                    r_1b - template_half_len,
                )
                valid_g = (idces_gap > 0) & (idces_gap <= n_samp)
                subtraction_white[idces_gap[valid_g] - 1] += (
                    weights[valid_g] * template_loc[0]
                )
            elif overlap_left > 0:
                ov_l = min(overlap_left, max(1, template_half_len - 50))
                weights = np.ones(template_half_len + 1)
                stepsize = 1.0 / (ov_l + 1.0)
                weights[:ov_l] = np.arange(1, ov_l + 1) * stepsize
                idces_ov = np.arange(r_1b - template_half_len, r_1b + 1)
                valid_o = (idces_ov > 0) & (idces_ov <= n_samp)
                t_idces = np.arange(t_r_1b)[valid_o]
                subtraction_white[idces_ov[valid_o] - 1] += (
                    weights[t_idces] * template_loc[t_idces]
                )
            else:
                subtraction_white[center[ii] : r_1b] = template_loc[:t_r_1b]

            if ii < num_qrs - 1:
                overlap_right = template_len - int(
                    r_peaks[ii + 1] - r_peaks[ii]
                )
            else:
                overlap_right = template_half_len - (n_samp - r_1b)

            if overlap_right < 0:
                s_idx = np.arange(r_1b + 1, r_1b + template_half_len + 1) - 1
                subtraction_white[s_idx] = template_loc[t_r_1b:]
                stepsize = 1.0 / (abs(overlap_right) + 1.0)
                weights = np.arange(abs(overlap_right), 0, -1) * stepsize
                idces_gap = np.arange(
                    r_1b + template_half_len + 1,
                    r_1b + template_half_len - overlap_right + 1,
                )
                valid_g = (idces_gap > 0) & (idces_gap <= n_samp)
                subtraction_white[idces_gap[valid_g] - 1] = (
                    weights[valid_g] * template_loc[-1]
                )
            elif overlap_right > 0:
                ov_r = min(
                    overlap_right,
                    max(1, template_half_len - _mround(0.05 * fs)),
                )
                weights = np.ones(template_half_len)
                stepsize = 1.0 / (ov_r + 1.0)
                weights[template_half_len - ov_r :] = (
                    np.arange(ov_r, 0, -1) * stepsize
                )
                idces_ov = np.arange(r_1b + 1, r_1b + template_half_len + 1)
                valid_o = (idces_ov > 0) & (idces_ov <= n_samp)
                t_idces = np.arange(t_r_1b, template_len)[valid_o]
                w_idces = t_idces - t_r_1b
                subtraction_white[idces_ov[valid_o] - 1] = (
                    weights[w_idces] * template_loc[t_idces]
                )
            else:
                subtraction_white[r_1b : center[ii + 1]] = template_loc[t_r_1b:]

        # Step 5 in PATS.m: Estimate clean signal and un-whiten (PATS.m lines
        # 413-421)
        rem_white = signal_white - subtraction_white
        if fs > 2.0 * (fpl + 1.0):
            rem_white_plr = butter_filt_stabilized(
                rem_white,
                [fpl - 1.0, fpl + 1.0],
                fs,
                ftype="stop",
                use_filtfilt=True,
                order=2,
            )
        else:
            rem_white_plr = rem_white
        rem_white_hp = butter_filt_stabilized(
            rem_white_plr, 20.0, fs, ftype="high", use_filtfilt=True, order=2
        )
        clean_signal = scipy.signal.lfilter(
            [1.0], ar_coeffs, rem_white_hp
        ) * float(template_gain)
        ecg_estimate = sig - clean_signal

        return {
            "clean_signal": clean_signal,
            "ecg_estimate": ecg_estimate,
            "signal_white": signal_white,
            "subtraction_white": subtraction_white,
            "ar_coeffs": ar_coeffs,
            "template_est": template_est,
            "noise_variance": noise_variance,
            "r_peaks": r_peaks,
        }

    mode_is_bounded = mode_str == "bounded"
    mode_is_aggressive = "aggressive" in mode_str

    if mode_is_bounded:
        # Physiological cardiac artifact window around R-peak:
        # 100 ms prior (P/Q onset) to 180 ms post (S/T wave completion) = 280 ms
        # total (~71 samples at 250 Hz)
        qrs_pre = max(2, int(round(0.10 * fs)))
        qrs_post = max(2, int(round(0.18 * fs)))
        template_len = qrs_pre + qrs_post + 1
        template_r_peak_loc = qrs_pre
        template_half_len = template_len // 2
        taper = scipy.signal.windows.tukey(template_len, alpha=0.25)
    else:
        # Continuous Full-Cycle PATS (1.2 * RR interval with linear
        # cross-fading)
        distances = np.diff(r_peaks)
        mean_rr = float(np.mean(distances)) if len(distances) > 0 else 0.8 * fs
        template_len = int(round(1.2 * mean_rr))
        if template_len % 2 == 0:
            template_len += 1
        template_r_peak_loc = (template_len + 1) // 2 - 1
        template_half_len = template_len // 2
        qrs_pre = template_r_peak_loc
        qrs_post = template_len - 1 - template_r_peak_loc
        taper = np.ones(template_len)

    # Step 1: QRS Slicing & Shape Information Features (PATS.m lines 118-167,
    # variants 0-5)
    qrs_half = max(2, int(round(0.10 * fs)))
    qrs_matrix_list: list[np.ndarray] = []
    for r in r_peaks:
        left = max(0, r - qrs_half)
        right = min(n_samp, r + qrs_half + 1)
        slice_beat = sig[left:right]
        if len(slice_beat) < 2 * qrs_half + 1:
            pad_left = qrs_half - (r - left)
            pad_right = 2 * qrs_half + 1 - len(slice_beat) - pad_left
            slice_beat = np.pad(slice_beat, (pad_left, pad_right), mode="edge")
        qrs_matrix_list.append(slice_beat)
    qrs_matrix: np.ndarray = np.array(qrs_matrix_list)

    valid_start = (
        min(5, max(1, num_qrs // 4)) if num_qrs >= 12 else min(2, num_qrs - 1)
    )
    valid_end = max(valid_start + 1, num_qrs - valid_start)

    rr_diff = np.diff(r_peaks).astype(float)
    rr_sig = (
        np.concatenate([[rr_diff[0]], rr_diff]).reshape(-1, 1)
        if len(rr_diff) > 0
        else np.ones((num_qrs, 1))
    )
    amp_sig = np.max(np.abs(qrs_matrix), axis=1, keepdims=True)

    pca_proj = np.zeros((num_qrs, 0))
    if variant in (4, 5):
        qrs_sub = qrs_matrix[valid_start:valid_end]
        if len(qrs_sub) >= 3:
            _, _, v_t = np.linalg.svd(
                qrs_sub - np.mean(qrs_sub, axis=0, keepdims=True),
                full_matrices=False,
            )
            n_pcs = min(3, v_t.shape[0])
            pca_proj = qrs_matrix @ v_t[:n_pcs, :].T

    if variant == 1:
        raw_u = rr_sig
    elif variant == 2:
        raw_u = amp_sig
    elif variant == 3:
        raw_u = np.column_stack([rr_sig, amp_sig])
    elif variant == 4:
        raw_u = pca_proj
    elif variant == 5:
        raw_u = (
            np.column_stack([pca_proj, rr_sig])
            if pca_proj.shape[1] > 0
            else rr_sig
        )
    else:
        raw_u = np.zeros((num_qrs, 0))

    if raw_u.shape[1] > 0:
        u_ref = (
            raw_u[valid_start:valid_end]
            if (valid_end - valid_start) >= 2
            else raw_u
        )
        u_mean = np.mean(u_ref, axis=0, keepdims=True)
        u_std = np.std(u_ref, axis=0, keepdims=True) + 1e-8
        u_features = (raw_u - u_mean) / u_std
    else:
        u_features = np.zeros((num_qrs, 0))

    # Step 2: Background Neural Noise Whitening (PATS.m lines 205-233 &
    # SNRmeasured.m lines 58-74)
    cardiac_mask = np.zeros(n_samp, dtype=bool)
    cardiac_pre = max(2, int(round(0.10 * fs)))
    cardiac_post = max(2, int(round(0.20 * fs)))
    for r in r_peaks:
        s0 = max(0, r - cardiac_pre)
        s1 = min(n_samp, r + cardiac_post + 1)
        cardiac_mask[s0:s1] = True

    # Reject >99.9% amplitude artifacts from noise mask (SNRmeasured.m line 70)
    non_cardiac_vals = np.abs(sig[~cardiac_mask])
    if len(non_cardiac_vals) > 20:
        outlier_thresh = float(np.quantile(non_cardiac_vals, 0.999))
        cardiac_mask |= np.abs(sig) > outlier_thresh

    quiet_indices = np.where(~cardiac_mask)[0]
    # Exclude first & last 5s when recording is sufficiently long (PATS.m lines
    # 217-218)
    edge_guard = int(round(5.0 * fs))
    if n_samp > 3 * edge_guard:
        interior_quiet = quiet_indices[
            (quiet_indices >= edge_guard)
            & (quiet_indices < n_samp - edge_guard)
        ]
        if len(interior_quiet) > 50:
            quiet_indices = interior_quiet

    if len(quiet_indices) > 50:
        quiet_signal = sig[quiet_indices]
        ar_coeffs = fit_ar_burg(quiet_signal, order=6)
    else:
        ar_coeffs = np.array([1.0])

    signal_white = scipy.signal.lfilter(ar_coeffs, [1.0], sig)

    # Step 3: Time-Varying Noise Variance R(t) (PATS.m lines 235-244)
    win_var = max(5, int(round(0.30 * fs)))
    var_raw = np.full(n_samp, np.nan)
    all_quiet_indices = np.where(~cardiac_mask)[0]
    if len(all_quiet_indices) > win_var:
        s_quiet_series = pd.Series(
            index=all_quiet_indices, data=signal_white[all_quiet_indices]
        )
        roll_v = s_quiet_series.rolling(
            win_var, min_periods=max(3, win_var // 4), center=True
        ).var()
        var_raw[all_quiet_indices] = roll_v.to_numpy()

    df_var = pd.Series(var_raw).interpolate(
        method="linear", limit_direction="both"
    )
    noise_variance = df_var.bfill().ffill().to_numpy()
    noise_variance = np.clip(noise_variance, 1e-6, None)

    # Step 4: Template Tracking via Shape Subspace + Kalman-RTS Smoothing
    # (PATS.m lines 247-317, 428-453)
    template_est = np.zeros((num_qrs, template_len))
    has_shape_features = u_features.shape[1] > 0

    # Construct physiological QRS-T phase confidence profile gamma(tau):
    # Full adaptivity (1.0) inside active cardiac complex [-100 ms, +180 ms],
    # tapering smoothly to stationary baseline (PATS.m p0^2 = 0.01) during
    # diastole
    # so the state-space model never overfits background neural LFP oscillations
    # between beats.
    active_pre = max(2, int(round(0.10 * fs)))
    active_post = max(2, int(round(0.18 * fs)))
    gamma_profile = np.full(template_len, 0.02)
    g0 = max(0, template_r_peak_loc - active_pre)
    g1 = min(template_len, template_r_peak_loc + active_post + 1)
    if g1 > g0:
        gamma_profile[g0:g1] = 0.02 + 0.98 * scipy.signal.windows.tukey(
            g1 - g0, alpha=0.35
        )

    # Extended P-QRS-T window (P-wave onset ~ -250 ms to T-wave end ~ +450 ms,
    # capped by the RR interval).
    # The beat-locked MEAN template is subtracted at full weight across this
    # window: neural activity is not phase-locked to the R-peak and averages
    # out across beats, whereas the P and T waves of the cardiac field are.
    mean_rr_s = float(np.mean(np.diff(r_peaks))) / fs if num_qrs > 1 else 0.8
    ext_pre = max(active_pre, int(round(min(0.25, 0.30 * mean_rr_s) * fs)))
    ext_post = max(active_post, int(round(min(0.45, 0.55 * mean_rr_s) * fs)))
    pqrst_profile = np.zeros(template_len)
    e0 = max(0, template_r_peak_loc - ext_pre)
    e1 = min(template_len, template_r_peak_loc + ext_post + 1)
    if e1 > e0:
        pqrst_profile[e0:e1] = scipy.signal.windows.tukey(e1 - e0, alpha=0.20)

    if mode_is_bounded:
        mean_weight_profile = np.ones(template_len)
    elif mode_is_aggressive:
        mean_weight_profile = np.ones(template_len)
        # Allow moderate beat-to-beat adaptivity of P/T-wave amplitude
        # (respiration-modulated cardiac field)
        gamma_profile = np.maximum(gamma_profile, 0.35 * pqrst_profile)
    else:
        mean_weight_profile = 0.25 + 0.75 * np.maximum(
            gamma_profile, pqrst_profile
        )

    a_val = 0.95
    if has_shape_features:
        # State-transition input delta_u[k] = u[k+1] - A * u[k] so x_{k+1} = A
        # x_k + B delta_u[k] + Qmean
        u_next = np.vstack([u_features[1:, :], u_features[-1:, :]])
        u_transition = u_next - a_val * u_features
    else:
        u_transition = None

    # Vectorized 2D index grid across all cardiac phases (template_len) and
    # beats (num_qrs)
    offsets = np.arange(template_len, dtype=int) - int(template_r_peak_loc)
    sample_idx_mat = (
        offsets[:, None] + r_peaks[None, :]
    )  # (template_len, num_qrs)
    in_bounds_mat = (sample_idx_mat >= 0) & (sample_idx_mat < n_samp)
    clipped_idx_mat = np.clip(sample_idx_mat, 0, n_samp - 1)

    meas_mat = np.where(in_bounds_mat, signal_white[clipped_idx_mat], np.nan)
    r_mat = np.where(in_bounds_mat, noise_variance[clipped_idx_mat], np.nan)

    y_batch = np.zeros((template_len, num_qrs), dtype=float)
    q_batch = np.zeros(template_len, dtype=float)
    x0_batch = np.zeros(template_len, dtype=float)
    qmean_batch = np.zeros(template_len, dtype=float)
    bu_batch = np.zeros((template_len, num_qrs), dtype=float)
    mean_val_batch = np.zeros(template_len, dtype=float)
    pca_contrib_batch = np.zeros((template_len, num_qrs), dtype=float)
    meas_var_batch = np.ones(template_len, dtype=float)
    n_valid_batch = np.zeros(template_len, dtype=int)

    for tau in range(template_len):
        gamma_tau = float(gamma_profile[tau])
        meas_arr = meas_mat[tau]
        valid = in_bounds_mat[tau]
        n_valid = int(np.sum(valid))
        n_valid_batch[tau] = n_valid
        mean_val = float(np.mean(meas_arr[valid])) if n_valid > 0 else 0.0
        mean_val_batch[tau] = mean_val
        meas_centered = meas_arr - mean_val

        # Estimate exogenous shape gain B (PATS.m sample_time_course_est lines
        # 444-446)
        has_b = False
        pca_contrib = np.zeros(num_qrs)
        if (
            has_shape_features
            and n_valid > u_features.shape[1] + 2
            and gamma_tau > 0.05
        ):
            u_val = u_features[valid, :]
            y_val = meas_centered[valid]
            reg_lambda = (
                0.15 * n_valid
                if (mode_is_aggressive or not fast_mode)
                else 0.50 * n_valid
            )
            try:
                xtx_mat = u_val.T @ u_val + reg_lambda * np.eye(u_val.shape[1])
                beta_u = np.linalg.solve(xtx_mat, u_val.T @ y_val)
                b_vec = beta_u * gamma_tau
                pca_contrib = u_features @ b_vec
                bu_batch[tau, :] = u_transition @ b_vec
                has_b = True
            except np.linalg.LinAlgError:
                has_b = False

        pca_contrib_batch[tau, :] = pca_contrib
        residual_meas = meas_centered - pca_contrib
        meas_var = float(np.var(residual_meas[valid])) if n_valid > 1 else 1.0
        meas_var_batch[tau] = meas_var

        mean_weight = float(mean_weight_profile[tau])
        qmean_batch[tau] = (1.0 - a_val) * mean_val * mean_weight
        x0_batch[tau] = mean_val * mean_weight + (
            pca_contrib[0] if has_b else 0.0
        )
        y_batch[tau, :] = (
            mean_val * mean_weight + pca_contrib + residual_meas * gamma_tau
        )

        if mode_is_aggressive:
            q_batch[tau] = max(1e-4, (0.65 * (gamma_tau**3)) * meas_var)
        else:
            q_batch[tau] = max(1e-4, (0.22 * (gamma_tau**3)) * meas_var)

    res_kf_batch = _kf_rts_1d_batch(
        y_mat=y_batch,
        a_val=a_val,
        q_vec=q_batch,
        r_mat=r_mat,
        x0_vec=x0_batch,
        bu_mat=bu_batch,
        qmean_vec=qmean_batch,
        compute_energy=not fast_mode,
    )
    x_smooth_batch = res_kf_batch["X_smooth"]

    # If offline full precision mode (fast_mode=False), perform 1-step EM
    # refinement of Q
    if not fast_mode:
        em_mask = (n_valid_batch > 4) & (gamma_profile > 0.10)
        if np.any(em_mask):
            idx_em = np.flatnonzero(em_mask)
            eta_est = x_smooth_batch[idx_em, :] - (
                (mean_val_batch[idx_em] * mean_weight_profile[idx_em])[:, None]
                + pca_contrib_batch[idx_em, :]
            )
            innov_dx = eta_est[:, 1:] - a_val * eta_est[:, :-1]
            q_em = np.mean(innov_dx**2, axis=1)
            q_max = (
                1.20 * (gamma_profile[idx_em] ** 2) * meas_var_batch[idx_em]
                + 1e-3
            )
            q_ref_vec = np.clip(q_em, 1e-4, q_max)
            res_em_batch = _kf_rts_1d_batch(
                y_mat=y_batch[idx_em, :],
                a_val=a_val,
                q_vec=q_ref_vec,
                r_mat=r_mat[idx_em, :],
                x0_vec=x0_batch[idx_em],
                bu_mat=bu_batch[idx_em, :],
                qmean_vec=qmean_batch[idx_em],
                compute_energy=True,
            )
            improved = (
                res_em_batch["energy"] <= res_kf_batch["energy"][idx_em] * 1.02
            )
            for j_loc, is_imp in enumerate(improved):
                if is_imp:
                    x_smooth_batch[idx_em[j_loc], :] = res_em_batch["X_smooth"][
                        j_loc, :
                    ]

    template_est[:, :] = x_smooth_batch.T * taper[None, :]

    # Step 5: Cardiac Artifact Reconstruction (Partition-of-Unity Cross-Fading &
    # Gap Interpolation)
    subtraction_white = np.zeros(n_samp)
    if mode_is_bounded:
        for ii, r_curr in enumerate(r_peaks):
            s0 = max(0, r_curr - qrs_pre)
            s1 = min(n_samp, r_curr + qrs_post + 1)
            t0 = s0 - (r_curr - qrs_pre)
            t1 = t0 + (s1 - s0)
            subtraction_white[s0:s1] += template_est[ii, t0:t1]
    else:
        for ii in range(num_qrs):
            r_curr = r_peaks[ii]
            beat_template = template_est[ii, :]

            # Left half of beat: [left_s, r_curr]
            if ii > 0:
                r_prev = r_peaks[ii - 1]
                overlap_left = template_len - (r_curr - r_prev)
                left_bound = max(0, r_prev + 1)
            else:
                overlap_left = 0
                left_bound = 0

            left_s = max(left_bound, r_curr - template_half_len)
            left_len = r_curr - left_s + 1

            if left_len > 0:
                idx_range = np.arange(left_s, r_curr + 1)
                t_sub = beat_template[
                    template_r_peak_loc - left_len + 1 : template_r_peak_loc + 1
                ]
                if overlap_left <= 0:
                    subtraction_white[idx_range] = t_sub
                    # Linear gap interpolation between previous template end and
                    # current template start (PATS.m lines 332-345)
                    if ii > 0:
                        prev_right_end = min(
                            n_samp - 1, r_peaks[ii - 1] + template_half_len
                        )
                        gap_start = prev_right_end + 1
                        gap_end = left_s - 1
                        if gap_end >= gap_start and prev_right_end >= 0:
                            gap_len = gap_end - gap_start + 1
                            v_start = subtraction_white[prev_right_end]
                            v_end = float(t_sub[0])
                            subtraction_white[gap_start : gap_end + 1] = (
                                np.linspace(v_start, v_end, gap_len + 2)[1:-1]
                            )
                else:
                    fade_len = min(overlap_left, left_len)
                    weights = np.ones(left_len)
                    if fade_len > 0:
                        weights[:fade_len] = np.linspace(
                            0.0, 1.0, fade_len + 2
                        )[1:-1]
                    subtraction_white[idx_range] += weights * t_sub

            # Right half of beat: [r_curr + 1, right_end)
            if ii < num_qrs - 1:
                r_next = r_peaks[ii + 1]
                overlap_right = template_len - (r_next - r_curr)
                right_bound = min(n_samp, r_next)
            else:
                overlap_right = 0
                right_bound = n_samp

            right_end = min(right_bound, r_curr + template_half_len + 1)
            right_len = right_end - (r_curr + 1)
            if right_len > 0:
                idx_range_r = np.arange(r_curr + 1, right_end)
                t_sub_r = beat_template[
                    template_r_peak_loc + 1 : template_r_peak_loc
                    + 1
                    + right_len
                ]
                if overlap_right <= 0:
                    subtraction_white[idx_range_r] = t_sub_r
                else:
                    fade_len_r = min(overlap_right, right_len)
                    weights_r = np.ones(right_len)
                    if fade_len_r > 0:
                        weights_r[-fade_len_r:] = np.linspace(
                            1.0, 0.0, fade_len_r + 2
                        )[1:-1]
                    subtraction_white[idx_range_r] += weights_r * t_sub_r

    # Step 6: Subtraction & De-whitening
    # De-whiten the cardiac artifact directly back to arbitrary units (a.u.)
    ecg_estimate = scipy.signal.lfilter([1.0], ar_coeffs, subtraction_white)

    # Stabilize all-pole 1/A(z) near-DC integration drift (LFP-safe replacement
    # for PATS.m line 420 20 Hz HPF):
    # A 0.85 Hz zero-phase high-pass filter removes sub-cardiac (<0.85 Hz)
    # pole-integration wander
    # while preserving 100% of cardiac fundamental (~1.0-1.6 Hz), harmonics, and
    # edge beats (without a 2.35s Hann taper).
    if n_samp > int(fs * 2.0):
        try:
            sos_hp = scipy.signal.butter(
                2, 0.85, btype="highpass", fs=fs, output="sos"
            )
            ecg_estimate = scipy.signal.sosfiltfilt(sos_hp, ecg_estimate)
        except (ValueError, RuntimeError):
            ecg_estimate = ecg_estimate - np.median(ecg_estimate)

    # Notch powerline if applicable
    if fs > 2 * fpl:
        try:
            sos_stop = scipy.signal.butter(
                2, [fpl - 1.5, fpl + 1.5], btype="bandstop", fs=fs, output="sos"
            )
            ecg_estimate = scipy.signal.sosfiltfilt(sos_stop, ecg_estimate)
        except (ValueError, RuntimeError):
            pass

    if mode_is_bounded:
        # Enforce strict zero-diastole in the a.u. signal domain (eliminating
        # causal IIR de-whitening tails outside QRS)
        ecg_bounded = np.zeros(n_samp)
        for r_curr in r_peaks:
            s0 = max(0, r_curr - qrs_pre)
            s1 = min(n_samp, r_curr + qrs_post + 1)
            seg = ecg_estimate[s0:s1].copy()
            if len(seg) > 4:
                w_tukey = scipy.signal.windows.tukey(len(seg), alpha=0.30)
                ecg_bounded[s0:s1] = seg * w_tukey
            else:
                ecg_bounded[s0:s1] = seg
        ecg_estimate = ecg_bounded * float(template_gain)
    elif mode_is_aggressive:
        # Hybrid PATS + Adaptive Template Subtraction
        # (adaptive_template_subtraction.m):
        # Phase-locked per-beat ordinary least-squares (OLS) amplitude scaling
        # over QRS core [-80 ms, +80 ms]
        # with local baseline removal ([1, template] \ signal), applied smoothly
        # across the full QRS-T envelope [-140 ms, +220 ms].
        qrs_core_half = max(3, int(round(0.08 * fs)))
        env_pre = max(4, int(round(0.14 * fs)))
        env_post = max(4, int(round(0.22 * fs)))
        ecg_adapted = ecg_estimate.copy()
        # Background (non-cardiac) noise variance for the per-beat amplitude
        # posterior
        bg_mask = np.ones(n_samp, dtype=bool)
        for r_curr in r_peaks:
            bg_mask[
                max(0, r_curr - env_pre) : min(n_samp, r_curr + env_post + 1)
            ] = False
        resid_bg = (sig - ecg_estimate)[bg_mask]
        noise_var = (
            float(np.var(resid_bg))
            if resid_bg.size > 20
            else float(np.var(sig))
        )
        # Expected beat-to-beat cardiac amplitude variation
        # (~respiration/posture)
        prior_sd = 0.20
        for r_curr in r_peaks:
            c0 = max(0, r_curr - qrs_core_half)
            c1 = min(n_samp, r_curr + qrs_core_half + 1)
            seg_raw = sig[c0:c1]
            seg_ecg_core = ecg_estimate[c0:c1]
            raw_c = seg_raw - np.mean(seg_raw)
            ecg_c = seg_ecg_core - np.mean(seg_ecg_core)
            denom = float(np.dot(ecg_c, ecg_c))
            if denom > 1e-4:
                alpha_ols = float(np.dot(raw_c, ecg_c) / denom)
                # Gaussian posterior: prior N(1, prior_sd^2), OLS likelihood
                # variance noise_var / ||ecg_c||^2.
                # Shrinks noisy per-beat fits toward 1 so noise can never drive
                # systematic over-subtraction
                # (the previous asymmetric clip [0.70, 1.55] biased the mean
                # factor above 1).
                var_ols = max(noise_var / denom, 1e-9)
                w_ols = (1.0 / var_ols) / (1.0 / var_ols + 1.0 / prior_sd**2)
                alpha = float(
                    np.clip(1.0 + w_ols * (alpha_ols - 1.0), 0.6, 1.4)
                )
            else:
                alpha = 1.0

            effective_scale = alpha * float(template_gain)

            e0 = max(0, r_curr - env_pre)
            e1 = min(n_samp, r_curr + env_post + 1)
            seg_orig = ecg_estimate[e0:e1]
            w_env = scipy.signal.windows.tukey(len(seg_orig), alpha=0.40)
            ecg_adapted[e0:e1] = seg_orig * (
                1.0 + w_env * (effective_scale - 1.0)
            )

        # Remove any remaining phase-locked ensemble average residual across
        # beats in [-qrs_pre, +qrs_post]
        valid_qrs_pks = [
            int(r)
            for r in r_peaks
            if (r - qrs_pre >= 0 and r + qrs_post < n_samp)
        ]
        if len(valid_qrs_pks) >= 3:
            prelim_clean = sig - ecg_adapted
            med_prelim = float(np.median(prelim_clean))
            locked_mat = np.stack(
                [
                    prelim_clean[r - qrs_pre : r + qrs_post + 1] - med_prelim
                    for r in valid_qrs_pks
                ]
            )
            locked_resid = np.mean(
                locked_mat, axis=0
            ) * scipy.signal.windows.tukey(qrs_pre + qrs_post + 1, alpha=0.35)
            for r in valid_qrs_pks:
                ecg_adapted[r - qrs_pre : r + qrs_post + 1] += (
                    locked_resid * float(template_gain)
                )

        ecg_estimate = ecg_adapted
    elif abs(template_gain - 1.0) > 1e-4:
        ecg_estimate = ecg_estimate * float(template_gain)

    clean_signal = sig - ecg_estimate

    return {
        "clean_signal": clean_signal,
        "ecg_estimate": ecg_estimate,
        "signal_white": signal_white,
        "subtraction_white": subtraction_white,
        "ar_coeffs": ar_coeffs,
        "template_est": template_est,
        "noise_variance": noise_variance,
        "r_peaks": r_peaks,
    }
