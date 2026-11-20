"""FOOOF / SpecParam Spectral Parameterization & Hilbert Burst DSP Engine.

Layer 1 — Pure DSP. Zero UI dependencies (no streamlit, plotly, or st_aggrid
imports).
"""

from typing import Any

import numpy as np

from dsp.streaming import StreamingProcessor


def _clone_burst_result_readonly(obj: Any) -> Any:
    """Shallow-clone burst dicts/lists while sharing read-only NumPy arrays."""
    if isinstance(obj, np.ndarray):
        if obj.flags.writeable:
            view = obj.view()
            view.setflags(write=False)
            return view
        return obj
    if isinstance(obj, dict):
        return {k: _clone_burst_result_readonly(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_burst_result_readonly(v) for v in obj]
    return obj


class FooofBurstsProcessor(StreamingProcessor):
    """Cached multi-band FOOOF / SpecParam and Hilbert burst processor."""

    @classmethod
    def _get_cached_beta_analysis(
        cls,
        data: np.ndarray,
        sample_rate: float,
        f_range: tuple = (1.0, 40.0),
        percentile_threshold: float = 75.0,
        min_burst_ms: float = 100.0,
        window_sec: float = 4.0,
        step_sec: float = 1.0,
        manual_cf: float | None = None,
        max_n_peaks: int = 3,
        min_peak_height: float = 0.08,
        peak_width_limits: tuple = (1.5, 12.0),
        proximity_threshold: float = 2.0,
        aperiodic_mode: str = "fixed",
        opt_model: str = "default",
        ignore_line_hz: float | None = None,
        sort_peaks_by: str = "frequency",
        selected_peak_idx: int | None = None,
        target_band: tuple = (13.0, 30.0),
        burst_duration_mode: str = "ms",
        min_burst_cycles: float = 2.0,
        prolonged_burst_cycles: float = 8.0,
        prolonged_burst_ms: float = 400.0,
        segments: list[dict[str, Any]]
        | tuple[dict[str, Any], ...]
        | None = None,
        gaps: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
        concatenate_across_gaps: bool = False,
    ):
        """Compute or retrieve cached FOOOF + Burst analysis for one channel.

        Shared across Spectrogram, Scalogram, and the dedicated Burst & FOOOF
        Peak Trends panel. `selected_peak_idx` (0-indexed, ascending frequency)
        switches the target peak when several target-band peaks are fitted;
        `None` selects the most prominent peak.
        """
        if len(data) < max(32, int(float(sample_rate) * 1.5)):
            return None
        fa_mod = cls._load_fooof_analyzer()
        quantify_beta_bursts_and_trends = fa_mod.quantify_beta_bursts_and_trends

        sig_fp = cls._signal_cache_fingerprint(data, float(sample_rate))
        tgt_band_key = (float(target_band[0]), float(target_band[1]))
        seg_key = tuple(
            (
                int(s["sample_start"]),
                int(s["sample_end"]),
                round(float(s["wall_start_s"]), 3),
            )
            for s in (segments or ())
        )
        gap_key = tuple(
            (
                int(g["sample_idx"]),
                round(float(g["wall_start_s"]), 3),
                round(float(g["wall_end_s"]), 3),
            )
            for g in (gaps or ())
        )
        cache_key = (
            "burst_v4",
            sig_fp,
            tuple(f_range),
            round(float(percentile_threshold), 3),
            round(float(min_burst_ms), 3),
            round(float(window_sec), 3),
            round(float(step_sec), 3),
            round(float(manual_cf), 4) if manual_cf is not None else None,
            int(max_n_peaks),
            round(float(min_peak_height), 4),
            tuple(peak_width_limits),
            round(float(proximity_threshold), 4),
            str(aperiodic_mode),
            str(opt_model),
            round(float(ignore_line_hz), 2)
            if ignore_line_hz is not None
            else None,
            str(sort_peaks_by),
            int(selected_peak_idx) if selected_peak_idx is not None else None,
            tgt_band_key,
            str(burst_duration_mode),
            round(float(min_burst_cycles), 3),
            round(float(prolonged_burst_cycles), 3),
            round(float(prolonged_burst_ms), 3),
            seg_key,
            gap_key,
            bool(concatenate_across_gaps),
        )
        cached_hit = cls._cache_get(cls._BETA_BURST_CHANNEL_CACHE, cache_key)
        if cached_hit is not None:
            return _clone_burst_result_readonly(cached_hit)

        try:
            res = quantify_beta_bursts_and_trends(
                data,
                fs=float(sample_rate),
                f_range=f_range,
                beta_range=tgt_band_key,
                percentile_threshold=percentile_threshold,
                min_burst_ms=min_burst_ms,
                prolonged_burst_ms=prolonged_burst_ms,
                window_sec=window_sec,
                step_sec=step_sec,
                manual_cf=manual_cf,
                selected_peak_idx=selected_peak_idx,
                max_n_peaks=max_n_peaks,
                min_peak_height=min_peak_height,
                peak_width_limits=peak_width_limits,
                proximity_threshold=proximity_threshold,
                aperiodic_mode=aperiodic_mode,
                opt_model=opt_model,
                ignore_line_hz=ignore_line_hz,
                sort_peaks_by=sort_peaks_by,
                burst_duration_mode=burst_duration_mode,
                min_burst_cycles=min_burst_cycles,
                prolonged_burst_cycles=prolonged_burst_cycles,
                segments=segments,
                gaps=gaps,
                concatenate_across_gaps=concatenate_across_gaps,
            )
            frozen_res = _clone_burst_result_readonly(res)
            cls._cache_put(cls._BETA_BURST_CHANNEL_CACHE, cache_key, frozen_res)
            return _clone_burst_result_readonly(frozen_res)
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ):
            return None

    @staticmethod
    def _extract_empirical_beta_peak_hz(
        f: np.ndarray,
        sxx: np.ndarray,
        target_band: tuple[float, float] = (13.0, 30.0),
    ) -> float | None:
        """Compute empirical peak frequency inside `target_band` from `sxx`.

        Evaluates the time-averaged power profile of `sxx` inside `target_band`
        (default canonical Beta 13–30 Hz) when FOOOF is not performed.
        """
        f_arr = np.asarray(f, dtype=float)
        s_arr = np.asarray(sxx, dtype=float)
        if f_arr.ndim != 1 or s_arr.ndim != 2 or s_arr.shape[0] != len(f_arr):
            return None
        low_b, high_b = float(target_band[0]), float(target_band[1])
        beta_mask = (f_arr >= low_b) & (f_arr <= high_b)
        if not np.any(beta_mask):
            return None
        mean_profile = np.nanmean(np.abs(s_arr[beta_mask, :]), axis=1)
        if len(mean_profile) == 0 or not np.any(np.isfinite(mean_profile)):
            return None
        return float(f_arr[beta_mask][int(np.nanargmax(mean_profile))])

    @classmethod
    def prepare_brainsense_beta_burst_and_trends(
        cls,
        td_plot_data: list,
        percentile_threshold: float = 75.0,
        min_burst_ms: float = 100.0,
        window_sec: float = 4.0,
        step_sec: float = 1.0,
        manual_cf: float | None = None,
        f_range: tuple = (1.0, 40.0),
        max_n_peaks: int = 3,
        min_peak_height: float = 0.08,
        peak_width_limits: tuple = (1.5, 12.0),
        proximity_threshold: float = 2.0,
        aperiodic_mode: str = "fixed",
        opt_model: str = "default",
        ignore_line_hz: float | None = None,
        sort_peaks_by: str = "frequency",
        display_mode: str = "Overlay (Spectrum + Model + 1/f)",
        channel_params: dict | None = None,
        target_band: tuple = (13.0, 30.0),
        burst_duration_mode: str = "ms",
        min_burst_cycles: float = 2.0,
        prolonged_burst_cycles: float = 8.0,
        prolonged_burst_ms: float = 400.0,
    ) -> list:
        """Compute unified FOOOF / SpecParam, Burst Quantification, and Trends.

        Supports ms-specparam BIC model selection, Tinkhauser & cycle-normalized
        burst quantification across arbitrary target frequency bands, tab-level
        per-channel parameter overrides via `channel_params`, and LRU caching.
        """
        fa_mod = cls._load_fooof_analyzer()
        quantify_beta_bursts_and_trends = fa_mod.quantify_beta_bursts_and_trends

        results = []
        ch_idx = 0
        for record in td_plot_data:
            key = record.get("key")
            for channel in record:
                if channel == "key":
                    continue
                ch_obj = record[channel]
                if not isinstance(ch_obj, dict):
                    continue
                channel_data = ch_obj.get("TimeDomainData")
                sample_rate = cls.safe_sample_rate_hz(
                    ch_obj.get("SampleRateInHz"), default=0.0
                )
                if channel_data is None or sample_rate <= 0.0:
                    continue
                data = cls.safe_float_signal_array(channel_data)
                if data.size == 0 or not np.any(np.isfinite(data)):
                    continue

                ch_cfg = {}
                if isinstance(channel_params, dict):
                    ch_cfg = (
                        channel_params.get(ch_idx)
                        or channel_params.get(str(ch_idx))
                        or channel_params.get(channel)
                        or {}
                    )

                ch_f_range = tuple(ch_cfg.get("f_range", f_range))
                ch_pct_thr = float(
                    ch_cfg.get("percentile_threshold", percentile_threshold)
                )
                ch_min_ms = float(ch_cfg.get("min_burst_ms", min_burst_ms))
                ch_win_sec = float(ch_cfg.get("window_sec", window_sec))
                ch_step_sec = float(ch_cfg.get("step_sec", step_sec))
                ch_manual_cf = ch_cfg.get("manual_cf", manual_cf)
                ch_max_peaks = int(ch_cfg.get("max_n_peaks", max_n_peaks))
                ch_min_h = float(ch_cfg.get("min_peak_height", min_peak_height))
                ch_bw_lim = tuple(
                    ch_cfg.get("peak_width_limits", peak_width_limits)
                )
                ch_prox = float(
                    ch_cfg.get("proximity_threshold", proximity_threshold)
                )
                ch_ap_mode = str(ch_cfg.get("aperiodic_mode", aperiodic_mode))
                ch_opt_mod = str(ch_cfg.get("opt_model", opt_model))
                ch_line_hz = ch_cfg.get("ignore_line_hz", ignore_line_hz)
                ch_sort_by = str(ch_cfg.get("sort_peaks_by", sort_peaks_by))
                ch_disp_mode = str(ch_cfg.get("display_mode", display_mode))
                ch_sel_pk = ch_cfg.get("selected_peak_idx", None)
                ch_target_band = tuple(ch_cfg.get("target_band", target_band))
                ch_dur_mode = str(
                    ch_cfg.get("burst_duration_mode", burst_duration_mode)
                )
                ch_min_cyc = float(
                    ch_cfg.get("min_burst_cycles", min_burst_cycles)
                )
                ch_prol_cyc = float(
                    ch_cfg.get("prolonged_burst_cycles", prolonged_burst_cycles)
                )
                ch_prol_ms = float(
                    ch_cfg.get("prolonged_burst_ms", prolonged_burst_ms)
                )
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
                ch_segments = [
                    {
                        **s_d,
                        "wall_start_s": round(
                            lead_off + float(s_d["wall_start_s"]), 6
                        ),
                        "wall_end_s": round(
                            lead_off + float(s_d["wall_end_s"]), 6
                        ),
                    }
                    for s_d in (seg_info.get("segments") or [])
                ]
                ch_gaps = [
                    {
                        **g_d,
                        "wall_start_s": round(
                            lead_off + float(g_d["wall_start_s"]), 6
                        ),
                        "wall_end_s": round(
                            lead_off + float(g_d["wall_end_s"]), 6
                        ),
                    }
                    for g_d in (seg_info.get("gaps") or [])
                ]

                res = cls._get_cached_beta_analysis(
                    data,
                    sample_rate=float(sample_rate),
                    f_range=ch_f_range,
                    percentile_threshold=ch_pct_thr,
                    min_burst_ms=ch_min_ms,
                    window_sec=ch_win_sec,
                    step_sec=ch_step_sec,
                    manual_cf=ch_manual_cf,
                    max_n_peaks=ch_max_peaks,
                    min_peak_height=ch_min_h,
                    peak_width_limits=ch_bw_lim,
                    proximity_threshold=ch_prox,
                    aperiodic_mode=ch_ap_mode,
                    opt_model=ch_opt_mod,
                    ignore_line_hz=ch_line_hz,
                    sort_peaks_by=ch_sort_by,
                    selected_peak_idx=ch_sel_pk,
                    target_band=ch_target_band,
                    burst_duration_mode=ch_dur_mode,
                    min_burst_cycles=ch_min_cyc,
                    prolonged_burst_cycles=ch_prol_cyc,
                    prolonged_burst_ms=ch_prol_ms,
                    segments=ch_segments,
                    gaps=ch_gaps,
                    concatenate_across_gaps=concat_across_gaps,
                )
                if res is None:
                    res = quantify_beta_bursts_and_trends(
                        data,
                        fs=float(sample_rate),
                        f_range=ch_f_range,
                        beta_range=ch_target_band,
                        percentile_threshold=ch_pct_thr,
                        min_burst_ms=ch_min_ms,
                        prolonged_burst_ms=ch_prol_ms,
                        window_sec=ch_win_sec,
                        step_sec=ch_step_sec,
                        manual_cf=ch_manual_cf,
                        selected_peak_idx=ch_sel_pk,
                        max_n_peaks=ch_max_peaks,
                        min_peak_height=ch_min_h,
                        peak_width_limits=ch_bw_lim,
                        proximity_threshold=ch_prox,
                        aperiodic_mode=ch_ap_mode,
                        opt_model=ch_opt_mod,
                        ignore_line_hz=ch_line_hz,
                        sort_peaks_by=ch_sort_by,
                        burst_duration_mode=ch_dur_mode,
                        min_burst_cycles=ch_min_cyc,
                        prolonged_burst_cycles=ch_prol_cyc,
                        segments=ch_segments,
                        gaps=ch_gaps,
                        concatenate_across_gaps=concat_across_gaps,
                    )
                if not res or not res.get("success", True):
                    ch_idx += 1
                    continue
                res = dict(res)
                res["key"] = key
                res["channel"] = channel
                res["rec_label"] = str(ch_obj.get("RecLabel", "") or "")
                res["sample_rate"] = float(sample_rate)
                res["display_mode"] = ch_disp_mode
                res["target_band_hz"] = (
                    float(ch_target_band[0]),
                    float(ch_target_band[1]),
                )
                results.append(res)
                ch_idx += 1
        return results
