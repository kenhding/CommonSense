"""Time-Resolved Cross-Frequency Coupling (CFC) & 2D PAC Comodulogram Engine.

Layer 1 — Pure DSP. Zero UI dependencies (no streamlit, plotly, or st_aggrid
imports).
"""

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import hilbert

from dsp.streaming import StreamingProcessor


def _if_none(val: Any, default: Any) -> Any:
    """Return `default` only when `val is None` (preserving explicit zeros)."""
    return default if val is None else val


class PacCfcProcessor(StreamingProcessor):
    """Sliding-window PAC/PPC/AAC and 2D surrogate-normalized PAC processor."""

    @staticmethod
    def _extract_valid_contiguous_runs(
        data: np.ndarray,
        sample_rate: float,
        base_segments: list[dict],
        base_gaps: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        """Intersect metadata segments with finite, non-flat sample runs."""
        gap_windows: list[dict[str, Any]] = [
            {
                "sample_idx": int(_if_none(g.get("sample_idx"), -1)),
                "wall_start_s": float(_if_none(g.get("wall_start_s"), 0.0)),
                "wall_end_s": float(_if_none(g.get("wall_end_s"), 0.0)),
                "missing_s": float(_if_none(g.get("missing_s"), 0.0)),
                "missing_ms": round(
                    float(
                        _if_none(
                            g.get("missing_ms"),
                            float(_if_none(g.get("missing_s"), 0.0)) * 1000.0,
                        )
                    ),
                    3,
                ),
                "missing_packets": int(_if_none(g.get("missing_packets"), 1)),
                "kind": str(
                    _if_none(g.get("type"), "packet_drop") or "packet_drop"
                ),
                "type": str(
                    _if_none(g.get("type"), "packet_drop") or "packet_drop"
                ),
                "rec_label": g.get("rec_label"),
                "short_time": g.get("short_time"),
                "inter_gap_s": float(
                    _if_none(
                        g.get("inter_gap_s"),
                        _if_none(g.get("missing_s"), 0.0),
                    )
                ),
            }
            for g in base_gaps
        ]
        min_flat_diffs = max(16, int(round(0.1 * sample_rate)))
        valid_runs: list[dict] = []

        for seg in base_segments:
            s0 = int(
                _if_none(seg.get("sample_start"), _if_none(seg.get("s0"), 0))
            )
            s1 = int(
                _if_none(
                    seg.get("sample_end"),
                    _if_none(seg.get("s1"), len(data)),
                )
            )
            w_start = float(_if_none(seg.get("wall_start_s"), s0 / sample_rate))
            seg_sig = data[s0:s1]
            valid_mask = np.isfinite(seg_sig)

            pad_f = np.concatenate(([False], valid_mask, [False]))
            diff_f = np.diff(pad_f.astype(int))
            for r0, r1 in zip(
                np.flatnonzero(diff_f == 1), np.flatnonzero(diff_f == -1)
            ):
                sub = seg_sig[r0:r1]
                if len(sub) > min_flat_diffs:
                    flat_diffs = np.abs(np.diff(sub)) <= 1e-12
                    pad_fd = np.concatenate(([False], flat_diffs, [False]))
                    diff_fd = np.diff(pad_fd.astype(int))
                    for fd0, fd1 in zip(
                        np.flatnonzero(diff_fd == 1),
                        np.flatnonzero(diff_fd == -1),
                    ):
                        if (fd1 - fd0) >= min_flat_diffs:
                            f_end = int(fd1) + 1
                            if (
                                f_end < len(sub)
                                and abs(float(sub[fd1])) <= 1e-12
                            ):
                                f_end -= 1
                            valid_mask[r0 + int(fd0) : r0 + f_end] = False

            pad_v = np.concatenate(([False], valid_mask, [False]))
            diff_v = np.diff(pad_v.astype(int))
            for r0, r1 in zip(
                np.flatnonzero(diff_v == 1), np.flatnonzero(diff_v == -1)
            ):
                abs_s0 = s0 + int(r0)
                abs_s1 = s0 + int(r1)
                rw0 = w_start + float(r0) / sample_rate
                rw1 = w_start + float(r1) / sample_rate
                valid_runs.append(
                    {
                        "sample_start": abs_s0,
                        "sample_end": abs_s1,
                        "wall_start_s": rw0,
                        "wall_end_s": rw1,
                        "dur_s": float(abs_s1 - abs_s0) / sample_rate,
                        "rec_label": seg.get("rec_label"),
                        "short_time": seg.get("short_time"),
                    }
                )

            pad_nv = np.concatenate(([False], ~valid_mask, [False]))
            diff_nv = np.diff(pad_nv.astype(int))
            for b0, b1 in zip(
                np.flatnonzero(diff_nv == 1), np.flatnonzero(diff_nv == -1)
            ):
                gw0 = w_start + float(b0) / sample_rate
                gw1 = w_start + float(b1) / sample_rate
                miss_s = gw1 - gw0
                gap_windows.append(
                    {
                        "sample_idx": s0 + int(b0),
                        "wall_start_s": gw0,
                        "wall_end_s": gw1,
                        "missing_s": miss_s,
                        "missing_ms": round(miss_s * 1000.0, 3),
                        "missing_packets": max(1, int(round(miss_s * 10.0))),
                        "kind": "missing_samples",
                        "type": "missing_samples",
                        "rec_label": seg.get("rec_label"),
                        "short_time": seg.get("short_time"),
                        "inter_gap_s": miss_s,
                    }
                )

        gap_windows.sort(key=lambda g: float(g["wall_start_s"]))
        return valid_runs, gap_windows

    @classmethod
    def prepare_brainsense_timedomain_cfc(
        cls,
        td_plot_data,
        low_freq=(13, 30),
        high_freq=(60, 120),
        n_bins=18,
        method="pac",
        interval=0,
        window_sec=4,
        step_sec=0.5,
    ) -> list:
        """Compute time-resolved cross-frequency coupling (PAC, PPC, or AAC).

        Evaluates sliding-window cross-frequency interactions on 250 Hz
        BrainSense TimeDomain LFP signals (µV) with three DSP safeguards:
          1. **Gap-Aware Segment Filtering**: Zero-phase SOS bandpass filtering
             and analytic Hilbert transforms run once per contiguous gap-free
             segment with reflection padding, preventing filter edge-ringing
             across packet drops and accelerating sliding evaluation >15x.
          2. **True Hardware Timeline Alignment**: Sliding windows never
             straddle packet-drop or stimulation-switch gaps and map directly
             onto hardware wall-clock time `t` (s) with `gap_windows`.
          3. **Coupling Estimators**:
             - `"pac"`: Phase-binned high-frequency amplitude distribution
               `P(phi, t)` across `[-180, +180]` deg plus Tort Kullback-Leibler
               Modulation Index `MI(t)` (dimensionless; Tort et al.,
               *J. Neurophysiol.* 2010) and preferred phase `phi_pref(t)` (deg).
             - `"ppc"`: Cross-frequency `n:m` Phase-Locking Value `PLV(t)`
               (`0-1`) with `m = round(f_high_center / f_low_center)`.
             - `"aac"`: Sliding-window Pearson envelope correlation
               `r(A_low, A_high)` (`-1` to `+1`) across time.

        Args:
            td_plot_data (list): List of TimeDomain record dicts containing
                250 Hz LFP voltage arrays (µV) and `SampleRateInHz` (Hz).
            low_freq (tuple[float, float]): Phase / modulating
                `(low_hz, high_hz)` passband in Hz (default `(13, 30)` Beta
                band).
            high_freq (tuple[float, float]): Amplitude / modulated
                `(low_hz, high_hz)` passband in Hz (default `(60, 120)`
                High-Gamma band).
            n_bins (int): Number of angular phase bins spanning `[-180, +180]`
                deg (default `18`, i.e., `20` deg per bin).
            method (str): Coupling metric selector (`"pac"`, `"ppc"`, or
                `"aac"`).
            interval (float | int): Optional Gaussian smoothing width applied
                across the phase-time coupling matrix (`0` disables smoothing).
            window_sec (float): Sliding evaluation window duration in seconds.
            step_sec (float): Sliding evaluation step size in seconds.

        Returns:
            List of per-channel coupling dicts containing phase bin centers
            (deg), wall-clock time vector `t` (s), 2D phase-time coupling
            matrix, time-resolved coupling trace (`MI(t)`, `PLV(t)`, or `r(t)`),
            preferred phase trace (deg), and hardware `gap_windows` metadata.
        """
        cfc_results = []
        n_bins = max(4, int(n_bins))
        phase_bins = np.linspace(-np.pi, np.pi, n_bins + 1)
        phase_centers_rad = 0.5 * (phase_bins[:-1] + phase_bins[1:])
        phase_centers_deg = np.degrees(phase_centers_rad)
        amp_pct_centers = np.linspace(
            100.0 / (2.0 * n_bins),
            100.0 - 100.0 / (2.0 * n_bins),
            n_bins,
        )
        uniform_kl_denom = float(np.log(n_bins))

        for record in td_plot_data:
            key = record.get("key")
            for channel in record:
                if channel == "key":
                    continue
                ch_obj = record[channel]
                if not isinstance(ch_obj, dict):
                    continue
                channel_data = ch_obj.get("TimeDomainData")
                if channel_data is None:
                    channel_data = ch_obj.get("data")
                sample_rate = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=0.0
                ) or cls.safe_sample_rate_hz(ch_obj.get("fs"), default=0.0)
                stim_hz = ch_obj.get("StimHz", ch_obj.get("stim_hz"))
                stim_ma = ch_obj.get("StimMa", ch_obj.get("stim_ma"))
                if channel_data is None or sample_rate <= 0.0:
                    continue
                data = cls.safe_float_signal_array(channel_data)
                finite_data = data[np.isfinite(data)]
                if (
                    finite_data.size < max(int(sample_rate * 1.0), 32)
                    or float(np.ptp(finite_data)) <= 1e-12
                    or float(np.std(finite_data)) <= 1e-12
                ):
                    continue

                nyq = sample_rate / 2.0
                lo_f0 = max(0.5, min(float(low_freq[0]), nyq - 2.0))
                lo_f1 = max(lo_f0 + 0.5, min(float(low_freq[1]), nyq - 1.0))
                hi_f0 = max(lo_f1 + 0.5, min(float(high_freq[0]), nyq - 1.5))
                hi_f1 = max(hi_f0 + 1.0, min(float(high_freq[1]), nyq - 0.5))

                # Ensure high-frequency passband preserves modulation sidebands
                lo_center = 0.5 * (lo_f0 + lo_f1)
                hi_center = 0.5 * (hi_f0 + hi_f1)
                nm_ratio = max(1.0, round(hi_center / max(lo_center, 0.5)))

                win_len = max(
                    int(round(float(window_sec) * sample_rate)),
                    int(sample_rate),
                )
                step_len = max(1, int(round(float(step_sec) * sample_rate)))

                concat_across_gaps = bool(
                    ch_obj.get(
                        "ConcatenateAcrossGaps",
                        ch_obj.get("ConcatenateGaps", False),
                    )
                )
                lead_off = (
                    0.0
                    if concat_across_gaps
                    else cls._channel_reconstructed_lead_offset_s(ch_obj)
                )
                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                raw_segments = (
                    [
                        {
                            **s_d,
                            "wall_start_s": lead_off
                            + float(s_d["wall_start_s"]),
                            "wall_end_s": lead_off + float(s_d["wall_end_s"]),
                        }
                        for s_d in seg_info.get("segments", [])
                    ]
                    if not concat_across_gaps
                    else []
                )
                raw_gaps = (
                    [
                        {
                            **g_d,
                            "wall_start_s": lead_off
                            + float(g_d["wall_start_s"]),
                            "wall_end_s": lead_off + float(g_d["wall_end_s"]),
                        }
                        for g_d in seg_info.get("gaps", [])
                    ]
                    if not concat_across_gaps
                    else []
                )

                if not raw_segments or concat_across_gaps:
                    base_segments = [
                        {
                            "sample_start": 0,
                            "sample_end": len(data),
                            "wall_start_s": lead_off,
                            "wall_end_s": lead_off + len(data) / sample_rate,
                            "dur_s": len(data) / sample_rate,
                        }
                    ]
                else:
                    base_segments = raw_segments

                segments_to_process, gap_windows = (
                    cls._extract_valid_contiguous_runs(
                        data, sample_rate, base_segments, raw_gaps
                    )
                )

                t_centers = []
                cfc_vals = []
                coupling_trace = []
                pref_phase_deg = []
                seg_win_slices = []

                for seg in segments_to_process:
                    s0 = int(seg["sample_start"])
                    s1 = int(seg["sample_end"])
                    w_start = float(seg["wall_start_s"])
                    seg_sig = data[s0:s1]
                    n_seg = len(seg_sig)
                    if n_seg < max(int(sample_rate * 1.0), 32):
                        continue
                    seg_w0 = len(cfc_vals)

                    # Demean segment and pad with reflection before filtering
                    seg_centered = seg_sig - float(np.mean(seg_sig))
                    pad_len = min(int(sample_rate * 1.0), max(0, n_seg - 2))
                    if pad_len > 8:
                        seg_padded = np.pad(
                            seg_centered, pad_len, mode="reflect"
                        )
                    else:
                        seg_padded = seg_centered
                        pad_len = 0

                    low_band_pad = cls.bandpass(
                        seg_padded, sample_rate, lo_f0, lo_f1
                    )
                    high_band_pad = cls.bandpass(
                        seg_padded, sample_rate, hi_f0, hi_f1
                    )

                    analytic_low = hilbert(low_band_pad)
                    analytic_high = hilbert(high_band_pad)
                    if pad_len > 0:
                        analytic_low = analytic_low[pad_len:-pad_len]
                        analytic_high = analytic_high[pad_len:-pad_len]

                    phase_low = np.angle(analytic_low)
                    phase_high = np.angle(analytic_high)
                    amp_low = np.abs(analytic_low)
                    amp_high = np.abs(analytic_high)

                    digitized_all = np.clip(
                        np.digitize(phase_low, phase_bins) - 1, 0, n_bins - 1
                    )

                    eff_win = min(win_len, n_seg)
                    starts = list(range(0, n_seg - eff_win + 1, step_len))
                    if not starts and n_seg >= int(sample_rate * 1.0):
                        starts = [0]

                    for st_idx in starts:
                        en_idx = st_idx + eff_win
                        w_dig = digitized_all[st_idx:en_idx]
                        w_ph_lo = phase_low[st_idx:en_idx]
                        w_ph_hi = phase_high[st_idx:en_idx]
                        w_amp_lo = amp_low[st_idx:en_idx]
                        w_amp_hi = amp_high[st_idx:en_idx]

                        bin_counts = np.bincount(
                            w_dig, minlength=n_bins
                        ).astype(float)
                        valid_bins = bin_counts > 0

                        if method == "pac":
                            bin_amp_sums = np.bincount(
                                w_dig, weights=w_amp_hi, minlength=n_bins
                            )
                            mean_amp = np.zeros(n_bins, dtype=float)
                            mean_amp[valid_bins] = (
                                bin_amp_sums[valid_bins]
                                / bin_counts[valid_bins]
                            )
                            if not np.all(valid_bins) and np.any(valid_bins):
                                mean_amp[~valid_bins] = np.mean(
                                    mean_amp[valid_bins]
                                )
                            total_amp = max(float(np.sum(mean_amp)), 1e-12)
                            p_dist = mean_amp / total_amp
                            p_safe = np.maximum(p_dist, 1e-12)
                            kl_mi = float(
                                np.sum(p_safe * np.log(p_safe * n_bins))
                                / uniform_kl_denom
                            )
                            kl_mi = max(0.0, kl_mi)
                            pref_vec = np.sum(
                                p_dist * np.exp(1j * phase_centers_rad)
                            )
                            pref_deg = float(np.degrees(np.angle(pref_vec)))
                            cfc_val = p_dist
                            win_score = kl_mi
                        elif method == "ppc":
                            # Cross-frequency n:m phase synchronization & lag
                            phase_diff_nm = w_ph_hi - nm_ratio * w_ph_lo
                            complex_phasors = np.exp(1j * phase_diff_nm)
                            global_plv = float(np.abs(np.mean(complex_phasors)))
                            lag_rad = np.angle(complex_phasors)
                            lag_dig = np.clip(
                                np.digitize(lag_rad, phase_bins) - 1,
                                0,
                                n_bins - 1,
                            )
                            lag_counts = np.bincount(
                                lag_dig, minlength=n_bins
                            ).astype(float)
                            ppc_bin = lag_counts / max(float(len(lag_rad)), 1.0)
                            pref_deg = float(
                                np.degrees(np.angle(np.mean(complex_phasors)))
                            )
                            cfc_val = ppc_bin
                            win_score = global_plv
                        elif method == "aac":
                            # Window-level Pearson envelope correlation & bins
                            std_lo = max(float(np.std(w_amp_lo)), 1e-12)
                            std_hi = max(float(np.std(w_amp_hi)), 1e-12)
                            z_lo = (w_amp_lo - np.mean(w_amp_lo)) / std_lo
                            z_hi = (w_amp_hi - np.mean(w_amp_hi)) / std_hi
                            global_r = float(
                                np.clip(np.mean(z_lo * z_hi), -1.0, 1.0)
                            )
                            n_w = len(w_amp_lo)
                            aac_bin = np.zeros(n_bins, dtype=float)
                            order_lo = np.argsort(w_amp_lo, kind="mergesort")
                            q_idx = np.empty(n_w, dtype=int)
                            q_idx[order_lo] = (np.arange(n_w) * n_bins) // n_w
                            q_counts = np.bincount(q_idx, minlength=n_bins)
                            q_valid = q_counts > 0
                            z_sums = np.bincount(
                                q_idx, weights=z_hi, minlength=n_bins
                            )
                            aac_bin[q_valid] = np.clip(
                                z_sums[q_valid] / q_counts[q_valid],
                                -2.5,
                                2.5,
                            )
                            pref_idx = int(np.argmax(np.abs(aac_bin)))
                            pref_deg = float(amp_pct_centers[pref_idx])
                            cfc_val = aac_bin
                            win_score = global_r
                        else:
                            continue

                        t_win_center = (
                            w_start + ((st_idx + en_idx) * 0.5) / sample_rate
                        )
                        t_centers.append(t_win_center)
                        cfc_vals.append(cfc_val)
                        coupling_trace.append(win_score)
                        pref_phase_deg.append(pref_deg)

                    if len(cfc_vals) > seg_w0:
                        seg_win_slices.append((seg_w0, len(cfc_vals)))

                if not cfc_vals:
                    continue

                cfc_mat = np.asarray(cfc_vals, dtype=float)
                t_arr = np.asarray(t_centers, dtype=float)
                coup_arr = np.asarray(coupling_trace, dtype=float)
                pref_arr = np.asarray(pref_phase_deg, dtype=float)

                if interval > 1 and cfc_mat.ndim == 2:
                    sigma_t = max(0.5, float(interval) / 10.0)
                    col_mode = "nearest" if method == "aac" else "wrap"
                    for w0, w1 in seg_win_slices:
                        cfc_mat[w0:w1] = gaussian_filter(
                            cfc_mat[w0:w1],
                            sigma=(sigma_t, 0.8),
                            mode=("nearest", col_mode),
                        )
                        if (w1 - w0) > 2:
                            coup_arr[w0:w1] = gaussian_filter(
                                coup_arr[w0:w1], sigma=sigma_t, mode="nearest"
                            )
                    smooth_str = " (Smoothed)"
                else:
                    smooth_str = ""

                rec_label = str(ch_obj.get("RecLabel", "") or "")
                cfc_results.append(
                    {
                        "key": key,
                        "channel": channel,
                        "rec_label": rec_label,
                        "low_freq": (lo_f0, lo_f1),
                        "high_freq": (hi_f0, hi_f1),
                        "cfc": cfc_mat,
                        "coupling_trace": coup_arr,
                        "mi_trace": coup_arr,
                        "preferred_phase_deg": pref_arr,
                        "phase_centers_deg": phase_centers_deg,
                        "amp_pct_centers": amp_pct_centers,
                        "nm_ratio": int(nm_ratio),
                        "method": method,
                        "t": t_arr,
                        "window_sec": float(window_sec),
                        "step_sec": float(step_sec),
                        "smooth_str": smooth_str,
                        "stim_hz": stim_hz,
                        "stim_ma": stim_ma,
                        "gap_windows": gap_windows,
                        "concatenate_across_gaps": bool(concat_across_gaps),
                        "concatenated_seams_sec": (
                            ch_obj.get("ConcatenatedSeamsSec") or []
                        ),
                        "stitched_recording_starts": (
                            ch_obj.get("StitchedRecordingStarts") or []
                        ),
                    }
                )
        return cfc_results

    @staticmethod
    def _build_surrogate_perm_indices(
        n_samp: int, n_surrogates: int
    ) -> list[np.ndarray]:
        """Generate deterministic chunk-shuffled surrogate index arrays."""
        rng = np.random.RandomState(42)
        n_cuts = max(4, min(15, n_samp // 80))
        base_idx = np.arange(n_samp)
        cut_pool = np.arange(30, max(31, n_samp - 30))
        perms: list[np.ndarray] = []
        for _ in range(n_surrogates):
            if n_samp > 200 and n_cuts >= 2:
                cuts = np.sort(rng.choice(cut_pool, size=n_cuts, replace=False))
                chunks = np.split(base_idx, cuts)
                rng.shuffle(chunks)
                perms.append(np.concatenate(chunks))
            else:
                shift = rng.randint(
                    max(1, int(0.10 * n_samp)),
                    max(2, int(0.90 * n_samp)),
                )
                perms.append(np.roll(base_idx, int(shift)))
        return perms

    @classmethod
    def _compute_2d_pac_matrix(
        cls,
        bin_masks: np.ndarray,
        a_envs: np.ndarray,
        n_bins: int,
        z_score_norm: bool,
        n_surrogates: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized BLAS SGEMM 2D Tort KL-MI comodulogram & surrogates."""
        _, n_phase, n_samp = bin_masks.shape
        n_amp = a_envs.shape[0]
        kl_denom = float(np.log(n_bins))
        bm_2d = np.ascontiguousarray(
            bin_masks.reshape(n_bins * n_phase, n_samp), dtype=np.float64
        )
        a_f32 = np.ascontiguousarray(a_envs, dtype=np.float64)

        bin_means = np.maximum(
            (bm_2d @ np.ascontiguousarray(a_f32.T))
            .reshape(n_bins, n_phase, n_amp)
            .transpose(0, 2, 1),
            0.0,
        )
        sums = np.sum(bin_means, axis=0, keepdims=True)
        valid_cell = sums > 1e-12
        p_mat = np.where(
            valid_cell,
            bin_means / np.maximum(sums, 1e-12),
            1.0 / float(n_bins),
        )
        p_safe = np.maximum(p_mat, 1e-12)
        raw_pac = np.where(
            valid_cell[0],
            np.maximum(
                0.0,
                np.sum(p_safe * np.log(p_safe * n_bins), axis=0) / kl_denom,
            ),
            0.0,
        ).astype(float)

        if z_score_norm and n_surrogates > 0 and n_samp > 60:
            surr_mis = np.zeros(
                (n_surrogates, n_amp, n_phase), dtype=np.float64
            )
            perms = cls._build_surrogate_perm_indices(n_samp, n_surrogates)
            batch_sz = 25
            for b0 in range(0, n_surrogates, batch_sz):
                b1 = min(n_surrogates, b0 + batch_sz)
                b_len = b1 - b0
                batch_a = np.empty((b_len, n_amp, n_samp), dtype=np.float64)
                for k_i, idx_perm in enumerate(perms[b0:b1]):
                    batch_a[k_i] = a_f32[:, idx_perm]
                batch_2d = batch_a.reshape(b_len * n_amp, n_samp)
                b_means = np.maximum(
                    (bm_2d @ np.ascontiguousarray(batch_2d.T))
                    .reshape(n_bins, n_phase, b_len, n_amp)
                    .transpose(2, 0, 3, 1),
                    0.0,
                )
                sm = np.sum(b_means, axis=1, keepdims=True)
                p_surr = np.where(
                    sm > 1e-12,
                    b_means / np.maximum(sm, 1e-12),
                    1.0 / float(n_bins),
                )
                p_surr_safe = np.maximum(p_surr, 1e-12)
                surr_mis[b0:b1] = np.where(
                    sm[:, 0, :, :] > 1e-12,
                    np.maximum(
                        0.0,
                        np.sum(
                            p_surr_safe * np.log(p_surr_safe * n_bins), axis=1
                        )
                        / kl_denom,
                    ),
                    0.0,
                )

            mu_s = np.mean(surr_mis, axis=0)
            std_s = np.maximum(np.std(surr_mis, axis=0), 1e-8)
            final_mat = np.clip((raw_pac - mu_s) / std_s, 0.0, None).astype(
                float
            )
        else:
            final_mat = raw_pac.copy()

        return raw_pac, final_mat, p_mat

    @classmethod
    def _compute_2d_ppc_matrix(
        cls,
        p_angles: np.ndarray,
        a_angles: np.ndarray,
        phase_grid: np.ndarray,
        amp_grid: np.ndarray,
        z_score_norm: bool,
        n_surrogates: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized BLAS CGEMM 2D n:m Phase-Phase Coupling comodulogram."""
        n_phase, n_samp = p_angles.shape
        n_amp = a_angles.shape[0]
        nm_mat = np.maximum(
            1,
            np.rint(
                amp_grid[:, np.newaxis]
                / np.maximum(phase_grid[np.newaxis, :], 0.5)
            ),
        ).astype(int)
        valid_pair = (
            (amp_grid[:, np.newaxis] > phase_grid[np.newaxis, :])
            & (np.ptp(a_angles, axis=1)[:, np.newaxis] > 1e-6)
            & (np.ptp(p_angles, axis=1)[np.newaxis, :] > 1e-6)
        )
        u_high = np.ascontiguousarray(
            np.exp(1j * a_angles), dtype=np.complex128
        )
        unique_m = [int(m) for m in np.unique(nm_mat)]
        u_low_t_by_m = {
            m_val: np.ascontiguousarray(
                np.exp(-1j * m_val * p_angles).T, dtype=np.complex128
            )
            for m_val in unique_m
        }

        raw_ppc = np.zeros((n_amp, n_phase), dtype=float)
        inv_n = 1.0 / float(max(n_samp, 1))
        for m_val in unique_m:
            mask_m = (nm_mat == m_val) & valid_pair
            if np.any(mask_m):
                plv_m = np.abs(u_high @ u_low_t_by_m[m_val]) * inv_n
                raw_ppc[mask_m] = plv_m[mask_m]

        if z_score_norm and n_surrogates > 0 and n_samp > 60:
            surr_plv = np.zeros(
                (n_surrogates, n_amp, n_phase), dtype=np.float64
            )
            perms = cls._build_surrogate_perm_indices(n_samp, n_surrogates)
            batch_sz = 25
            for b0 in range(0, n_surrogates, batch_sz):
                b1 = min(n_surrogates, b0 + batch_sz)
                b_len = b1 - b0
                batch_uh = np.empty((b_len, n_amp, n_samp), dtype=np.complex128)
                for k_i, idx_perm in enumerate(perms[b0:b1]):
                    batch_uh[k_i] = u_high[:, idx_perm]
                uh_2d = batch_uh.reshape(b_len * n_amp, n_samp)
                for m_val in unique_m:
                    mask_m = (nm_mat == m_val) & valid_pair
                    if not np.any(mask_m):
                        continue
                    plv_b = (
                        np.abs(uh_2d @ u_low_t_by_m[m_val]).reshape(
                            b_len, n_amp, n_phase
                        )
                        * inv_n
                    )
                    surr_plv[b0:b1, mask_m] = plv_b[:, mask_m]

            mu_s = np.mean(surr_plv, axis=0)
            std_s = np.maximum(np.std(surr_plv, axis=0), 1e-6)
            final_mat = np.clip((raw_ppc - mu_s) / std_s, 0.0, None).astype(
                float
            )
            final_mat[~valid_pair] = 0.0
        else:
            final_mat = raw_ppc.copy()

        return raw_ppc, final_mat, nm_mat

    @classmethod
    def _compute_2d_aac_matrix(
        cls,
        p_envs: np.ndarray,
        a_envs: np.ndarray,
        phase_grid: np.ndarray,
        amp_grid: np.ndarray,
        z_score_norm: bool,
        n_surrogates: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized BLAS SGEMM 2D Amplitude-Amplitude Coupling matrix."""
        n_phase, n_samp = p_envs.shape
        n_amp = a_envs.shape[0]
        p_mu = np.mean(p_envs, axis=1, keepdims=True)
        p_sd = np.maximum(np.std(p_envs, axis=1, keepdims=True), 1e-12)
        a_mu = np.mean(a_envs, axis=1, keepdims=True)
        a_sd = np.maximum(np.std(a_envs, axis=1, keepdims=True), 1e-12)
        z_low = np.ascontiguousarray((p_envs - p_mu) / p_sd, dtype=np.float64)
        z_high = np.ascontiguousarray((a_envs - a_mu) / a_sd, dtype=np.float64)
        z_low_t = np.ascontiguousarray(z_low.T, dtype=np.float64)

        valid_pair = (
            (amp_grid[:, np.newaxis] > phase_grid[np.newaxis, :])
            & (np.ptp(a_envs, axis=1)[:, np.newaxis] > 1e-12)
            & (np.ptp(p_envs, axis=1)[np.newaxis, :] > 1e-12)
        )
        inv_n = 1.0 / float(max(n_samp, 1))
        raw_aac = np.clip((z_high @ z_low_t) * inv_n, -1.0, 1.0).astype(float)
        raw_aac[~valid_pair] = 0.0

        if z_score_norm and n_surrogates > 0 and n_samp > 60:
            surr_r = np.zeros((n_surrogates, n_amp, n_phase), dtype=np.float64)
            perms = cls._build_surrogate_perm_indices(n_samp, n_surrogates)
            batch_sz = 50
            for b0 in range(0, n_surrogates, batch_sz):
                b1 = min(n_surrogates, b0 + batch_sz)
                b_len = b1 - b0
                batch_zh = np.empty((b_len, n_amp, n_samp), dtype=np.float64)
                for k_i, idx_perm in enumerate(perms[b0:b1]):
                    batch_zh[k_i] = z_high[:, idx_perm]
                zh_2d = batch_zh.reshape(b_len * n_amp, n_samp)
                surr_r[b0:b1] = ((zh_2d @ z_low_t) * inv_n).reshape(
                    b_len, n_amp, n_phase
                )

            mu_s = np.mean(surr_r, axis=0)
            std_s = np.maximum(np.std(surr_r, axis=0), 1e-6)
            final_mat = ((raw_aac - mu_s) / std_s).astype(float)
            final_mat[~valid_pair] = 0.0
        else:
            final_mat = raw_aac.copy()

        return raw_aac, final_mat, z_low, z_high

    @classmethod
    def prepare_2d_pac_comodulogram(
        cls,
        td_plot_data,
        phase_range=(13, 35),
        amp_range=(60, 120),
        phase_step=1.0,
        amp_step=1.0,
        n_bins=18,
        z_score_norm=True,
        n_surrogates=100,
        smooth_sigma=0.8,
        method: str = "pac",
    ) -> dict:
        """Compute 2D cross-frequency comodulograms (PAC, PPC, or AAC).

        Evaluates 2D Cross-Frequency Coupling across `phase_range` (Hz) vs.
        `amp_range` (Hz) on 250 Hz BrainSense TimeDomain LFP signals (µV) using
        batched 2D Hilbert transforms, BLAS matrix contractions, and surrogate
        Z-score normalization:
          - `"pac"`: Tort Kullback-Leibler Modulation Index (Tort et al.,
            *J. Neurophysiol.* 2010) with Berman sideband-preserving amplitude
            bandwidth (`delta_f_A >= max(f_P_median + 1, 8.0 Hz)`).
          - `"ppc"`: Cross-frequency `n:m` Phase-Locking Value (`PLV`, `0–1`)
            across integer harmonic ratios `m = round(f_high / f_low)`.
          - `"aac"`: Narrowband Hilbert envelope correlation (`r`, `-1` to `+1`)
            quantifying amplitude co-modulation or reciprocal suppression.

        Args:
            td_plot_data (list): List of TimeDomain record dicts containing
                250 Hz LFP voltage arrays (µV), `SampleRateInHz` (Hz), and
                stimulation metadata (`Hz`, `mA`).
            phase_range (tuple[float, float]): Tuple `(min_hz, max_hz)` in Hz
                for low-frequency rhythms (default `(13, 35)`).
            amp_range (tuple[float, float]): Tuple `(min_hz, max_hz)` in Hz for
                high-frequency rhythms (default `(60, 120)`).
            phase_step (float): Frequency grid step size in Hz along the low
                frequency axis.
            amp_step (float): Frequency grid step size in Hz along the high
                frequency axis.
            n_bins (int): Number of phase bins across `[-180, +180]` deg (min
                `6`, default `18`).
            z_score_norm (bool): If `True`, normalizes raw coupling values into
                surrogate Z-scores using `n_surrogates` chunk-shuffled shifts.
            n_surrogates (int): Number of chunk-shuffled surrogates per grid
                cell when `z_score_norm` is enabled.
            smooth_sigma (float): Isotropic 2D Gaussian smoothing sigma (in grid
                bins) for display regularization (`0.0` disables smoothing).
            method (str): Coupling estimator (`"pac"`, `"ppc"`, or `"aac"`).

        Returns:
            Dictionary with `"individual"` (list of per-recording comodulogram
            dicts) and `"averaged"` (multi-session mean comodulograms per
            bipolar channel).
        """
        method_norm = str(method or "pac").strip().lower()
        if method_norm not in ("pac", "ppc", "aac"):
            method_norm = "pac"

        phase_grid = np.arange(
            float(phase_range[0]),
            float(phase_range[1]) + 0.01,
            float(phase_step),
        )
        amp_grid = np.arange(
            float(amp_range[0]), float(amp_range[1]) + 0.01, float(amp_step)
        )
        n_bins = max(6, int(n_bins))
        phase_bins = np.linspace(-np.pi, np.pi, n_bins + 1)
        phase_centers_rad = 0.5 * (phase_bins[:-1] + phase_bins[1:])
        phase_centers_deg = np.degrees(phase_centers_rad)
        amp_pct_centers = np.linspace(
            100.0 / (2.0 * n_bins),
            100.0 - 100.0 / (2.0 * n_bins),
            n_bins,
        )
        n_phase = len(phase_grid)

        individual_results = []
        contact_stacks = defaultdict(list)

        for record in td_plot_data:
            key = record.get("key")
            for channel in [k for k in record if k != "key"]:
                ch_obj = record[channel]
                if not isinstance(ch_obj, dict):
                    continue
                channel_data = ch_obj.get("TimeDomainData")
                if channel_data is None:
                    channel_data = ch_obj.get("data")
                sample_rate = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=0.0
                ) or cls.safe_sample_rate_hz(ch_obj.get("fs"), default=0.0)
                stim_hz = ch_obj.get("StimHz", ch_obj.get("stim_hz"))
                stim_ma = ch_obj.get("StimMa", ch_obj.get("stim_ma"))
                if channel_data is None or sample_rate <= 0.0:
                    continue
                data = cls.safe_float_signal_array(channel_data)
                finite_data = data[np.isfinite(data)]
                if (
                    len(data) < sample_rate * 2.0
                    or finite_data.size < int(sample_rate * 1.0)
                    or float(np.ptp(finite_data)) <= 1e-12
                    or float(np.std(finite_data)) <= 1e-12
                ):
                    continue

                concat_across_gaps = bool(
                    ch_obj.get(
                        "ConcatenateAcrossGaps",
                        ch_obj.get("ConcatenateGaps", False),
                    )
                )
                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                raw_segments = (
                    seg_info.get("segments", [])
                    if not concat_across_gaps
                    else []
                )
                raw_gaps = (
                    seg_info.get("gaps", []) if not concat_across_gaps else []
                )
                if not raw_segments or concat_across_gaps:
                    base_segments = [
                        {
                            "sample_start": 0,
                            "sample_end": len(data),
                            "wall_start_s": 0.0,
                            "wall_end_s": len(data) / sample_rate,
                            "dur_s": len(data) / sample_rate,
                        }
                    ]
                else:
                    base_segments = raw_segments

                valid_runs, all_gaps = cls._extract_valid_contiguous_runs(
                    data, sample_rate, base_segments, raw_gaps
                )
                seg_cache_sig = tuple(
                    (int(s["sample_start"]), int(s["sample_end"]))
                    for s in valid_runs
                )
                gap_cache_sig = tuple(
                    (
                        int(g.get("sample_idx", -1)),
                        round(float(g.get("missing_ms", 0.0)), 3),
                        str(g.get("type", "")),
                    )
                    for g in all_gaps
                )
                cache_key = (
                    "pac2d_v5",
                    cls._signal_cache_fingerprint(data, sample_rate),
                    concat_across_gaps,
                    seg_cache_sig,
                    gap_cache_sig,
                    method_norm,
                    round(float(phase_range[0]), 4),
                    round(float(phase_range[1]), 4),
                    round(float(amp_range[0]), 4),
                    round(float(amp_range[1]), 4),
                    round(float(phase_step), 4),
                    round(float(amp_step), 4),
                    int(n_bins),
                    bool(z_score_norm),
                    int(n_surrogates) if z_score_norm else 0,
                    round(float(smooth_sigma), 4),
                    round(float(stim_hz), 3) if stim_hz is not None else None,
                    round(float(stim_ma), 3) if stim_ma is not None else None,
                )
                rec_label = str(ch_obj.get("RecLabel", "") or "")
                cached_rec = cls._cache_get(
                    cls._PAC_2D_CHANNEL_CACHE, cache_key
                )
                if cached_rec is not None:
                    rec_copy = {
                        **cached_rec,
                        "key": key,
                        "channel": channel,
                        "rec_label": rec_label,
                    }
                    individual_results.append(rec_copy)
                    contact_stacks[channel].append(rec_copy)
                    continue

                nyq = sample_rate / 2.0

                # Select clean contiguous runs (dur >= 2.0s) up to 30s total
                selected_segs = []
                viable = [s for s in valid_runs if float(s["dur_s"]) >= 2.0]
                if not viable:
                    viable = sorted(
                        valid_runs,
                        key=lambda s: float(s["dur_s"]),
                        reverse=True,
                    )[:1]
                acc_s = 0.0
                for s in sorted(
                    viable,
                    key=lambda x: float(x["dur_s"]),
                    reverse=True,
                ):
                    s0 = int(s["sample_start"])
                    s1 = int(s["sample_end"])
                    rem_s = max(0.0, 30.0 - acc_s)
                    if rem_s <= 0.5:
                        break
                    max_len = int(round(rem_s * sample_rate))
                    if (s1 - s0) > max_len:
                        s1 = s0 + max_len
                    selected_segs.append((s0, s1))
                    acc_s += (s1 - s0) / sample_rate
                selected_segs.sort(key=lambda pair: pair[0])

                f_p_med = (
                    float(np.median(phase_grid))
                    if len(phase_grid) > 0
                    else 20.0
                )
                amp_half_bw = (
                    float(np.clip(max(f_p_med + 1.0, 8.0), 8.0, 26.0))
                    if method_norm == "pac"
                    else 0.0
                )

                p_angles_list = []
                p_envs_list = []
                a_angles_list = []
                a_envs_list = []

                for s0, s1 in selected_segs:
                    seg_epoch = data[s0:s1]
                    if len(seg_epoch) < max(int(sample_rate * 1.0), 32):
                        continue
                    seg_epoch = seg_epoch - float(np.mean(seg_epoch))
                    seg_epoch = cls.bandpass(
                        seg_epoch, sample_rate, 0.5, nyq - 0.5
                    )

                    pad_n = min(
                        int(sample_rate * 0.5), max(0, len(seg_epoch) - 2)
                    )
                    if pad_n > 8:
                        seg_pad = np.pad(seg_epoch, pad_n, mode="reflect")
                    else:
                        seg_pad = seg_epoch
                        pad_n = 0

                    p_sigs = []
                    for f_p in phase_grid:
                        bw_p = max(1.5, min(3.0, 0.12 * float(f_p)))
                        lo_p = max(0.5, float(f_p) - bw_p)
                        hi_p = min(nyq - 0.5, float(f_p) + bw_p)
                        p_sigs.append(
                            cls.bandpass(seg_pad, sample_rate, lo_p, hi_p)
                        )

                    a_sigs = []
                    for f_a in amp_grid:
                        if method_norm == "pac":
                            lo_a = max(
                                0.5,
                                min(float(f_a) - 4.0, float(f_a) - amp_half_bw),
                            )
                            hi_a = min(
                                nyq - 0.5,
                                max(float(f_a) + 4.0, float(f_a) + amp_half_bw),
                            )
                        else:
                            bw_a = max(2.0, min(6.0, 0.10 * float(f_a)))
                            lo_a = max(0.5, float(f_a) - bw_a)
                            hi_a = min(nyq - 0.5, float(f_a) + bw_a)
                        if lo_a >= hi_a:
                            lo_a = max(0.5, hi_a - 4.0)
                        a_sigs.append(
                            cls.bandpass(seg_pad, sample_rate, lo_a, hi_a)
                        )

                    p_ana = np.asarray(
                        hilbert(np.asarray(p_sigs, dtype=float), axis=1)
                    )
                    a_ana = np.asarray(
                        hilbert(np.asarray(a_sigs, dtype=float), axis=1)
                    )
                    if pad_n > 0:
                        p_ana = p_ana[:, pad_n:-pad_n]
                        a_ana = a_ana[:, pad_n:-pad_n]

                    trim_n = (
                        int(0.15 * sample_rate)
                        if p_ana.shape[1] > int(2.5 * sample_rate)
                        else 0
                    )
                    if trim_n > 0:
                        p_ana = p_ana[:, trim_n:-trim_n]
                        a_ana = a_ana[:, trim_n:-trim_n]

                    p_angles_list.append(np.angle(p_ana))
                    if method_norm == "aac":
                        p_envs_list.append(np.abs(p_ana))
                    if method_norm == "ppc":
                        a_angles_list.append(np.angle(a_ana))
                    else:
                        a_envs_list.append(np.abs(a_ana))

                if not p_angles_list:
                    continue

                p_angles = np.concatenate(p_angles_list, axis=1)
                n_samp = p_angles.shape[1]
                clean_dur_s = round(float(n_samp) / sample_rate, 2)
                peak_nm_ratio = 1

                if method_norm == "pac":
                    a_envs = np.concatenate(a_envs_list, axis=1)
                    bin_masks = np.zeros(
                        (n_bins, n_phase, n_samp), dtype=np.float64
                    )
                    for k in range(n_bins):
                        if k == n_bins - 1:
                            mask_k = (p_angles >= phase_bins[k]) & (
                                p_angles <= phase_bins[k + 1]
                            )
                        else:
                            mask_k = (p_angles >= phase_bins[k]) & (
                                p_angles < phase_bins[k + 1]
                            )
                        counts_k = np.maximum(
                            np.sum(mask_k, axis=1, keepdims=True), 1.0
                        )
                        bin_masks[k] = mask_k.astype(np.float64) / counts_k

                    raw_pac, final_mat, p_mat = cls._compute_2d_pac_matrix(
                        bin_masks=bin_masks,
                        a_envs=a_envs,
                        n_bins=n_bins,
                        z_score_norm=z_score_norm,
                        n_surrogates=n_surrogates,
                    )
                    if smooth_sigma > 0:
                        final_mat = gaussian_filter(
                            final_mat, sigma=smooth_sigma
                        )
                    peak_loc = np.unravel_index(
                        np.argmax(final_mat), final_mat.shape
                    )
                    peak_a_idx, peak_p_idx = int(peak_loc[0]), int(peak_loc[1])
                    peak_phase_dist = p_mat[:, peak_a_idx, peak_p_idx].astype(
                        float
                    )
                    pref_vec = np.sum(
                        peak_phase_dist * np.exp(1j * phase_centers_rad)
                    )
                    pref_phase_deg = float(np.degrees(np.angle(pref_vec)))
                elif method_norm == "ppc":
                    a_angles = np.concatenate(a_angles_list, axis=1)
                    raw_pac, final_mat, nm_mat = cls._compute_2d_ppc_matrix(
                        p_angles=p_angles,
                        a_angles=a_angles,
                        phase_grid=phase_grid,
                        amp_grid=amp_grid,
                        z_score_norm=z_score_norm,
                        n_surrogates=n_surrogates,
                    )
                    if smooth_sigma > 0:
                        final_mat = gaussian_filter(
                            final_mat, sigma=smooth_sigma
                        )
                        final_mat[
                            amp_grid[:, np.newaxis] <= phase_grid[np.newaxis, :]
                        ] = 0.0
                    peak_loc = np.unravel_index(
                        np.argmax(final_mat), final_mat.shape
                    )
                    peak_a_idx, peak_p_idx = int(peak_loc[0]), int(peak_loc[1])
                    peak_nm_ratio = int(nm_mat[peak_a_idx, peak_p_idx])
                    phasor_pk = np.exp(
                        1j
                        * (
                            a_angles[peak_a_idx]
                            - peak_nm_ratio * p_angles[peak_p_idx]
                        )
                    )
                    lag_pk = np.angle(phasor_pk)
                    lag_dig_pk = np.clip(
                        np.digitize(lag_pk, phase_bins) - 1,
                        0,
                        n_bins - 1,
                    )
                    lag_cnt_pk = np.bincount(
                        lag_dig_pk, minlength=n_bins
                    ).astype(float)
                    peak_phase_dist = lag_cnt_pk / max(float(len(lag_pk)), 1.0)
                    pref_phase_deg = float(
                        np.degrees(np.angle(np.mean(phasor_pk)))
                    )
                else:
                    p_envs = np.concatenate(p_envs_list, axis=1)
                    a_envs = np.concatenate(a_envs_list, axis=1)
                    raw_pac, final_mat, _, z_high = cls._compute_2d_aac_matrix(
                        p_envs=p_envs,
                        a_envs=a_envs,
                        phase_grid=phase_grid,
                        amp_grid=amp_grid,
                        z_score_norm=z_score_norm,
                        n_surrogates=n_surrogates,
                    )
                    if smooth_sigma > 0:
                        final_mat = gaussian_filter(
                            final_mat, sigma=smooth_sigma
                        )
                        final_mat[
                            amp_grid[:, np.newaxis] <= phase_grid[np.newaxis, :]
                        ] = 0.0
                    peak_loc = np.unravel_index(
                        np.argmax(np.abs(final_mat)), final_mat.shape
                    )
                    peak_a_idx, peak_p_idx = int(peak_loc[0]), int(peak_loc[1])
                    p_env_pk = p_envs[peak_p_idx]
                    z_hi_pk = z_high[peak_a_idx]
                    n_pk = len(p_env_pk)
                    peak_phase_dist = np.zeros(n_bins, dtype=float)
                    if float(np.std(p_env_pk)) > 1e-12 and n_pk >= n_bins:
                        order_pk = np.argsort(p_env_pk, kind="mergesort")
                        q_pk = np.empty(n_pk, dtype=int)
                        q_pk[order_pk] = (np.arange(n_pk) * n_bins) // n_pk
                        q_cnt = np.bincount(q_pk, minlength=n_bins)
                        q_ok = q_cnt > 0
                        z_sum_pk = np.bincount(
                            q_pk, weights=z_hi_pk, minlength=n_bins
                        )
                        peak_phase_dist[q_ok] = np.clip(
                            z_sum_pk[q_ok] / q_cnt[q_ok], -2.5, 2.5
                        )
                    pref_idx = int(np.argmax(np.abs(peak_phase_dist)))
                    pref_phase_deg = float(amp_pct_centers[pref_idx])

                peak_p = float(phase_grid[peak_p_idx])
                peak_a = float(amp_grid[peak_a_idx])
                max_v = float(final_mat[peak_a_idx, peak_p_idx])
                raw_max_mi = float(raw_pac[peak_a_idx, peak_p_idx])

                # Check if active DBS stim or folded alias lies in amp_range
                stim_alias_warnings = []
                if stim_hz is not None and float(stim_hz) > 0:
                    s_hz = float(stim_hz)
                    fold1 = abs(s_hz - sample_rate)
                    fold2 = abs(2.0 * s_hz - sample_rate)
                    candidates = [
                        (s_hz, f"{s_hz:.0f} Hz fundamental"),
                        (0.5 * s_hz, f"{0.5 * s_hz:.1f} Hz 1:2 subharmonic"),
                        (
                            fold1,
                            f"{fold1:.1f} Hz folded stim alias",
                        ),
                        (fold2, f"{fold2:.1f} Hz 2nd-harmonic alias"),
                    ]
                    for c_hz, c_lbl in candidates:
                        if float(amp_range[0]) <= c_hz <= float(amp_range[1]):
                            stim_alias_warnings.append(
                                {"freq_hz": round(c_hz, 1), "label": c_lbl}
                            )

                res_dict = {
                    "key": key,
                    "channel": channel,
                    "rec_label": rec_label,
                    "method": method_norm,
                    "phase_grid": phase_grid,
                    "amp_grid": amp_grid,
                    "pac_matrix": final_mat,
                    "raw_pac_matrix": raw_pac,
                    "z_score_norm": z_score_norm,
                    "max_val": max_v,
                    "max_pac_val": max_v,
                    "raw_max_mi": raw_max_mi,
                    "peak_phase": peak_p,
                    "max_phase_freq": peak_p,
                    "peak_amp": peak_a,
                    "max_amp_freq": peak_a,
                    "peak_nm_ratio": peak_nm_ratio,
                    "preferred_phase_deg": pref_phase_deg,
                    "peak_phase_dist": peak_phase_dist,
                    "phase_centers_deg": phase_centers_deg,
                    "amp_pct_centers": amp_pct_centers,
                    "clean_duration_s": clean_dur_s,
                    "n_segments_used": len(p_angles_list),
                    "concatenate_across_gaps": bool(concat_across_gaps),
                    "amp_half_bw_hz": amp_half_bw,
                    "stim_alias_warnings": stim_alias_warnings,
                    "stim_hz": stim_hz,
                    "stim_ma": stim_ma,
                }
                cls._cache_put(
                    cls._PAC_2D_CHANNEL_CACHE,
                    cache_key,
                    res_dict,
                    max_entries=256,
                    max_bytes=128 * 1024 * 1024,
                )
                individual_results.append(res_dict)
                contact_stacks[channel].append(res_dict)

        # Multi-Session Contact Averaging
        averaged_results = []
        for channel, rec_list in contact_stacks.items():
            if len(rec_list) >= 2:
                mats = [r["pac_matrix"] for r in rec_list]
                avg_mat = np.mean(mats, axis=0)
                if smooth_sigma > 0:
                    avg_mat = gaussian_filter(avg_mat, sigma=smooth_sigma)

                peak_loc = (
                    np.unravel_index(np.argmax(np.abs(avg_mat)), avg_mat.shape)
                    if method_norm == "aac"
                    else np.unravel_index(np.argmax(avg_mat), avg_mat.shape)
                )
                peak_p = float(phase_grid[peak_loc[1]])
                peak_a = float(amp_grid[peak_loc[0]])
                max_v = float(avg_mat[peak_loc[0], peak_loc[1]])

                averaged_results.append(
                    {
                        "channel": channel,
                        "method": method_norm,
                        "n_sessions": len(rec_list),
                        "session_keys": [r["key"] for r in rec_list],
                        "phase_grid": phase_grid,
                        "amp_grid": amp_grid,
                        "pac_matrix": avg_mat,
                        "z_score_norm": z_score_norm,
                        "max_val": max_v,
                        "peak_phase": peak_p,
                        "peak_amp": peak_a,
                    }
                )

        return {"individual": individual_results, "averaged": averaged_results}
