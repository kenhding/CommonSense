"""

Two-Stage FOOOF Spectral Parameterization & Hilbert Beta Burst Quantification
View Module (Layer 3 — UI).

"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.config import (
    BIOMARKER_BAND_LABELS,
    PLOTLY_CONFIG,
    ViewMixinHost,
    classify_oscillation_band,
    resolve_biomarker_band_spec,
)
from core.i18n import tr_text
from core.plot_style import PlotStyleConfig, get_active_plot_style
from core.session_store import SessionStateStore
from views.streaming_view import StreamingViewMixin


class FooofBurstsView(ViewMixinHost):
    """Two-stage aperiodic (1/f) peak fit and burst quantification view."""

    _BURST_WIDGET_SUFFIXES: tuple[str, ...] = (
        "target_band_preset",
        "target_band_custom",
        "fooof_opt_model",
        "fooof_ap_mode",
        "fooof_disp_mode",
        "fooof_f_range",
        "fooof_bw_limits",
        "fooof_max_peaks",
        "fooof_min_db",
        "fooof_prox_sd",
        "fooof_line_hz",
        "fooof_sort_by",
        "burst_pct_thr",
        "burst_dur_mode",
        "burst_min_cycles",
        "burst_prol_cycles",
        "burst_min_ms",
        "burst_prol_ms",
        "burst_win_sec",
        "burst_use_manual_cf",
        "burst_manual_cf",
        "fooof_target_peak",
        "fooof_cf_min_px",
        "fooof_cf_max_px",
    )

    @classmethod
    def _restore_persisted_burst_state(
        cls, field_name: str, n_channels: int
    ) -> None:
        """Preserve per-channel burst widget values across channel switches."""
        persist_key = f"_persisted_burst_ui_{field_name}"
        persist_map = st.session_state.setdefault(persist_key, {})
        for idx in range(max(16, int(n_channels))):
            for sfx in cls._BURST_WIDGET_SUFFIXES:
                wk = f"{field_name}_{idx}_{sfx}"
                if wk in st.session_state:
                    persist_map[wk] = st.session_state[wk]
                elif wk in persist_map:
                    st.session_state[wk] = persist_map[wk]

    @classmethod
    def _snapshot_active_channel_burst_state(
        cls, field_name: str, active_idx: int
    ) -> None:
        """Read-only snapshot of active channel widget state after render."""
        persist_key = f"_persisted_burst_ui_{field_name}"
        persist_map = st.session_state.setdefault(persist_key, {})
        for sfx in cls._BURST_WIDGET_SUFFIXES:
            wk = f"{field_name}_{active_idx}_{sfx}"
            if wk in st.session_state:
                persist_map[wk] = st.session_state[wk]

    @staticmethod
    def _decimate_envelope_minmax(
        t_arr: np.ndarray, env_arr: np.ndarray, max_points: int = 3600
    ) -> tuple[np.ndarray, np.ndarray]:
        """Peak- and gap-preserving min-max decimation for 250 Hz envelopes."""
        if len(env_arr) != len(t_arr) or max_points < 4:
            return t_arr, env_arr
        # pylint: disable-next=protected-access
        return StreamingViewMixin._decimate_waveform_minmax(
            t_arr, env_arr, max_points=max_points, round_decimals=None
        )

    @staticmethod
    def _band_short_label(target_band: tuple[float, float]) -> str:
        """Return a concise physiological band name without disease labels."""
        lo_r = round(float(target_band[0]), 1)
        hi_r = round(float(target_band[1]), 1)
        if (lo_r, hi_r) in ((13.0, 30.0), (13.0, 35.0)):
            return "Beta"
        if (lo_r, hi_r) == (4.0, 12.0):
            return "Theta–Alpha"
        if (lo_r, hi_r) == (4.0, 8.0):
            return "Theta"
        if (lo_r, hi_r) == (60.0, 90.0):
            return "Gamma"
        return "Oscillatory"

    @staticmethod
    def extract_single_channel_burst_params(
        prefix: str, fallback_prefix: str = None
    ) -> dict:
        """
        Read Stage 1 (FOOOF / SpecParam) and Stage 2 (Burst & Sliding-Window
        Trend) parameters for a single channel prefix, falling back to
        `fallback_prefix` if the channel-specific widget key is not set yet.
        """

        def _get(suffix: str, default_val):
            k_primary = f"{prefix}_{suffix}"
            if k_primary in st.session_state:
                return st.session_state[k_primary]
            if fallback_prefix:
                persist_map = st.session_state.get(
                    f"_persisted_burst_ui_{fallback_prefix}", {}
                )
                if k_primary in persist_map:
                    return persist_map[k_primary]
                k_fallback = f"{fallback_prefix}_{suffix}"
                if k_fallback in st.session_state:
                    return st.session_state[k_fallback]
            return default_val

        default_code = SessionStateStore(
            st.session_state
        ).get_default_band_code()
        default_spec = resolve_biomarker_band_spec(default_code)
        preset_choice = str(_get("target_band_preset", default_spec.label))
        band_spec = resolve_biomarker_band_spec(preset_choice)
        if band_spec.code == "custom":
            custom_val = _get("target_band_custom", (13.0, 30.0))
            if isinstance(custom_val, (tuple, list)) and len(custom_val) == 2:
                b_lo = float(custom_val[0])
                b_hi = max(b_lo + 1.0, float(custom_val[1]))
            else:
                b_lo, b_hi = 13.0, 30.0
            target_band = (b_lo, b_hi)
            default_f_max = max(40.0, min(100.0, b_hi + 10.0))
        else:
            target_band = (float(band_spec.f_low), float(band_spec.f_high))
            default_f_max = float(band_spec.default_fooof_max_hz)

        opt_choice = _get("fooof_opt_model", "Default (Fixed Hyperparameters)")
        opt_model = (
            "ms-specparam" if "Selection" in str(opt_choice) else "default"
        )

        ap_choice = _get("fooof_ap_mode", "Fixed (1/f^χ)")
        aperiodic_mode = "knee" if "Knee" in str(ap_choice) else "fixed"

        display_mode = str(
            _get("fooof_disp_mode", "Overlay (Spectrum + Model + 1/f)")
        )
        f_range_val = _get("fooof_f_range", (1.0, default_f_max))
        f_range = (
            (float(f_range_val[0]), float(f_range_val[1]))
            if isinstance(f_range_val, (tuple, list)) and len(f_range_val) == 2
            else (1.0, default_f_max)
        )
        if f_range[1] < target_band[1]:
            f_range = (
                f_range[0],
                min(100.0, max(default_f_max, float(target_band[1]) + 5.0)),
            )

        bw_val = _get("fooof_bw_limits", (1.5, 12.0))
        peak_width_limits = (
            (float(bw_val[0]), float(bw_val[1]))
            if isinstance(bw_val, (tuple, list)) and len(bw_val) == 2
            else (1.5, 12.0)
        )

        max_n_peaks = int(_get("fooof_max_peaks", 3))
        min_peak_db = float(_get("fooof_min_db", 0.8))
        min_peak_height = round(min_peak_db / 10.0, 3)
        proximity_threshold = float(_get("fooof_prox_sd", 2.0))

        line_choice = str(_get("fooof_line_hz", "None"))
        if "50" in line_choice:
            ignore_line_hz = 50.0
        elif "60" in line_choice:
            ignore_line_hz = 60.0
        else:
            ignore_line_hz = None

        sort_choice = str(_get("fooof_sort_by", "Frequency (Ascending)"))
        sort_peaks_by = "power" if "Amplitude" in sort_choice else "frequency"

        percentile_threshold = float(_get("burst_pct_thr", 75.0))
        dur_mode_raw = str(
            _get("burst_dur_mode", "Cycle-Normalized (N Cycles)")
        )
        burst_duration_mode = (
            "ms"
            if ("Fixed" in dur_mode_raw or dur_mode_raw == "ms")
            else "cycles"
        )
        min_burst_cycles = float(_get("burst_min_cycles", 2.0))
        prolonged_burst_cycles = float(_get("burst_prol_cycles", 8.0))
        min_burst_ms = float(_get("burst_min_ms", 100.0))
        prolonged_burst_ms = float(_get("burst_prol_ms", 400.0))
        window_sec = float(_get("burst_win_sec", 4.0))
        use_manual_cf = bool(_get("burst_use_manual_cf", False))
        manual_cf = (
            float(_get("burst_manual_cf", 20.0)) if use_manual_cf else None
        )

        selected_peak_idx = None
        target_choice = _get("fooof_target_peak", None)
        if isinstance(target_choice, str) and target_choice.startswith("Peak "):
            try:
                selected_peak_idx = max(
                    0, int(target_choice.split(" ", maxsplit=2)[1]) - 1
                )
            except (ValueError, IndexError):
                selected_peak_idx = None

        return {
            "f_range": f_range,
            "peak_width_limits": peak_width_limits,
            "max_n_peaks": max_n_peaks,
            "min_peak_height": min_peak_height,
            "proximity_threshold": proximity_threshold,
            "aperiodic_mode": aperiodic_mode,
            "opt_model": opt_model,
            "ignore_line_hz": ignore_line_hz,
            "sort_peaks_by": sort_peaks_by,
            "display_mode": display_mode,
            "percentile_threshold": percentile_threshold,
            "min_burst_ms": min_burst_ms,
            "window_sec": window_sec,
            "step_sec": max(0.5, round(window_sec / 4.0, 2)),
            "manual_cf": manual_cf,
            "selected_peak_idx": selected_peak_idx,
            "target_band": target_band,
            "burst_duration_mode": burst_duration_mode,
            "min_burst_cycles": min_burst_cycles,
            "prolonged_burst_cycles": prolonged_burst_cycles,
            "prolonged_burst_ms": prolonged_burst_ms,
        }

    _extract_single_channel_burst_params = extract_single_channel_burst_params

    def extract_all_channel_burst_params(
        self, field_name: str, n_channels: int = 16
    ) -> dict:
        """Restore persisted state and read all per-channel burst parameters."""
        n_ch_eff = max(16, int(n_channels))
        self._restore_persisted_burst_state(field_name, n_ch_eff)
        base_params = self._extract_single_channel_burst_params(
            f"{field_name}_0", fallback_prefix=field_name
        )
        channel_params = {
            idx: self._extract_single_channel_burst_params(
                f"{field_name}_{idx}", fallback_prefix=field_name
            )
            for idx in range(n_ch_eff)
        }
        base_params["channel_params"] = channel_params
        return base_params

    def display_beta_burst_settings(
        self, field_name: str, n_channels: int = 16
    ) -> dict:
        """Pre-read per-channel Stage 1 and Stage 2 burst parameters."""
        st.caption(
            (
                "Unified two-stage clinical workflow: **Stage 1** "
                "decomposes the Median-Welch PSD into an aperiodic $1/"
                "f^\\chi$ background and periodic Gaussian peaks "
                "(BIC Peak Model Selection) with Goodness-of-Fit "
                "diagnostics ($R^2$, MAE, BIC / Bayes Factor); **Stage 2** "
                "locks onto the patient's **Percept $\\pm 2.5\\text{ Hz}$ "
                "Sensing Corridor** to quantify phasic vs. prolonged "
                "oscillatory bursts (cycle-normalized or fixed-duration "
                "scaling)."
            )
        )
        return self.extract_all_channel_burst_params(
            field_name, n_channels=n_channels
        )

    def _render_stage1_fooof_parameter_controls(
        self,
        field_name: str,
        channel_label: str = "",
        analysis: dict | None = None,
    ):
        """Render tab-specific Stage 1 FOOOF / SpecParam parameter controls."""
        scope_str = f" ({channel_label})" if channel_label else ""
        default_code = SessionStateStore(
            st.session_state
        ).get_default_band_code()
        default_spec = resolve_biomarker_band_spec(default_code)
        band_options = list(BIOMARKER_BAND_LABELS)
        default_idx = (
            band_options.index(default_spec.label)
            if default_spec.label in band_options
            else 0
        )
        preset_key = f"{field_name}_target_band_preset"
        f_range_key = f"{field_name}_fooof_f_range"

        def _sync_fooof_f_range(p_key=preset_key, fr_key=f_range_key):
            sel_spec = resolve_biomarker_band_spec(st.session_state.get(p_key))
            if sel_spec.code != "custom":
                st.session_state[fr_key] = (
                    1.0,
                    float(sel_spec.default_fooof_max_hz),
                )

        with st.expander(
            f"Adjust Stage 1 Parameters{scope_str} — Aperiodic (1/f) "
            "& Peak Fit",
            expanded=False,
        ):
            b_c1, b_c2 = st.columns([1.4, 2.0])
            with b_c1:
                sel_band_lbl = st.selectbox(
                    "Target Frequency Band",
                    options=band_options,
                    index=default_idx,
                    key=preset_key,
                    on_change=_sync_fooof_f_range,
                    help=(
                        "Select canonical neural oscillation frequency band or "
                        "define a custom Hz range for peak parameterization "
                        "and Percept ±2.5 Hz sensing corridor tracking."
                    ),
                )
            sel_spec_now = resolve_biomarker_band_spec(sel_band_lbl)
            with b_c2:
                if sel_spec_now.code == "custom":
                    st.slider(
                        "Custom Target Band (Hz)",
                        min_value=1.0,
                        max_value=95.0,
                        value=(13.0, 30.0),
                        step=0.5,
                        format="%.1f Hz",
                        key=f"{field_name}_target_band_custom",
                        help=(
                            "Custom frequency bounds (Hz) for target peak "
                            "detection and corridor tracking."
                        ),
                    )
                else:
                    st.caption(
                        (
                            "**Active Band:** `"
                            f"{sel_spec_now.f_low:g}"
                            "–"
                            f"{sel_spec_now.f_high:g}"
                            " Hz` · Default FOOOF upper bound `"
                            f"{sel_spec_now.default_fooof_max_hz:g}"
                            " Hz`"
                        )
                    )

            r1_c1, r1_c2, r1_c3 = st.columns(3)
            with r1_c1:
                st.selectbox(
                    "Optimization Model",
                    options=[
                        "Default (Fixed Hyperparameters)",
                        "BIC Peak Model Selection",
                    ],
                    index=0,
                    key=f"{field_name}_fooof_opt_model",
                    help=(
                        "BIC Peak Model Selection (Wilson et al., 2024) "
                        "fits candidate models from 0 to K_max peaks and "
                        "selects the model minimizing BIC."
                    ),
                )
            with r1_c2:
                st.selectbox(
                    "Aperiodic Mode (1/f Background)",
                    options=["Fixed (1/f^χ)", "Knee (1/(k + f^χ))"],
                    index=0,
                    key=f"{field_name}_fooof_ap_mode",
                    help=(
                        "Use 'Fixed' when the log-log aperiodic background is "
                        "linear; use 'Knee' if a bend/knee is visible."
                    ),
                )
            with r1_c3:
                st.selectbox(
                    "Spectrum Display Mode",
                    options=[
                        "Overlay (Spectrum + Model + 1/f)",
                        "Aperiodic Only (1/f^χ)",
                        "Peaks Only (1/f-Flattened)",
                        "Frequency-wise Error (|PSD - Model|)",
                    ],
                    index=0,
                    key=f"{field_name}_fooof_disp_mode",
                    help=(
                        "Switch between the 4 FOOOF inspection views to "
                        "evaluate model fit qualitatively."
                    ),
                )

            default_fmax_ui = (
                float(sel_spec_now.default_fooof_max_hz)
                if sel_spec_now.code != "custom"
                else 40.0
            )
            r2_c1, r2_c2, r2_c3 = st.columns(3)
            with r2_c1:
                st.slider(
                    "Frequency Range for Analysis (Hz)",
                    min_value=0.5,
                    max_value=100.0,
                    value=(1.0, default_fmax_ui),
                    step=0.5,
                    format="%.1f Hz",
                    key=f_range_key,
                    help=(
                        "Frequency span fitted by Aperiodic (1/f) & Peak Fit "
                        "(auto-expands up to 95 Hz for Gamma bands)."
                    ),
                )
            with r2_c2:
                st.slider(
                    "Peak Width Limits (Hz)",
                    min_value=0.5,
                    max_value=20.0,
                    value=(1.5, 12.0),
                    step=0.5,
                    format="%.1f Hz",
                    key=f"{field_name}_fooof_bw_limits",
                    help=(
                        "Bounds for putative Gaussian peak bandwidth "
                        "(default: 1.5–12.0 Hz)."
                    ),
                )
            with r2_c3:
                st.slider(
                    "Maximum Number of Peaks",
                    min_value=1,
                    max_value=6,
                    value=3,
                    step=1,
                    key=f"{field_name}_fooof_max_peaks",
                    help=(
                        "Maximum number of Gaussian peaks to fit (default: 3)."
                    ),
                )

            r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
            with r3_c1:
                st.slider(
                    "Minimum Peak Height (dB)",
                    min_value=0.2,
                    max_value=6.0,
                    value=0.8,
                    step=0.1,
                    format="%.1f dB",
                    key=f"{field_name}_fooof_min_db",
                    help=(
                        "Minimum peak prominence above aperiodic 1/f floor "
                        "(1.0 dB = 0.10 log10 Bels; default is 0.8 dB)."
                    ),
                )
            with r3_c2:
                st.slider(
                    "Peak Proximity Threshold (SD)",
                    min_value=0.0,
                    max_value=4.0,
                    value=2.0,
                    step=0.5,
                    format="%.1f SD",
                    key=f"{field_name}_fooof_prox_sd",
                    help=(
                        "Default: 2.0 SD. Discards the smaller of two peaks "
                        "closer than this multiple of the larger peak's SD."
                    ),
                )
            with r3_c3:
                st.selectbox(
                    "Ignore Power Line Frequency",
                    options=["None", "50 Hz (±2 Hz)", "60 Hz (±2 Hz)"],
                    index=0,
                    key=f"{field_name}_fooof_line_hz",
                    help=(
                        "Interpolate across power-line frequencies (50/60 Hz) "
                        "when fitting ranges >45 Hz."
                    ),
                )
            with r3_c4:
                st.selectbox(
                    "Sort Extracted Peaks By",
                    options=[
                        "Frequency (Ascending)",
                        "Amplitude / Power (Descending)",
                    ],
                    index=0,
                    key=f"{field_name}_fooof_sort_by",
                )
            if isinstance(analysis, dict):
                raw_tband = (
                    analysis.get("target_band_hz")
                    or analysis.get("target_band")
                    or (float(sel_spec_now.f_low), float(sel_spec_now.f_high))
                )
                st.divider()
                self._render_target_beta_peak_switch(
                    analysis.get("beta_peak", {}) or {},
                    key_prefix=field_name,
                    target_band=(float(raw_tband[0]), float(raw_tband[1])),
                )

    def _render_stage2_burst_parameter_controls(
        self, field_name: str, channel_label: str = ""
    ):
        """Render tab-specific Stage 2 Burst & Sliding-Window Trend controls."""
        scope_str = f" ({channel_label})" if channel_label else ""
        with st.expander(
            f"Adjust Stage 2 Parameters{scope_str} — Burst Quantification & "
            "Sliding-Window Trend",
            expanded=False,
        ):
            r1_c1, r1_c2, r1_c3 = st.columns(3)
            with r1_c1:
                st.slider(
                    "Burst Amplitude Threshold (Percentile)",
                    min_value=50.0,
                    max_value=90.0,
                    value=75.0,
                    step=5.0,
                    format="%.0fth",
                    key=f"{field_name}_burst_pct_thr",
                    help=(
                        "Standard threshold is the 75th percentile of the "
                        "Hilbert amplitude envelope (Tinkhauser et al., 2017)."
                    ),
                )
            with r1_c2:
                dur_mode_lbl = st.selectbox(
                    "Burst Duration Scaling",
                    options=[
                        "Cycle-Normalized (N Cycles)",
                        "Fixed Duration (ms)",
                    ],
                    index=0,
                    key=f"{field_name}_burst_dur_mode",
                    help=(
                        "Cycle-Normalized scales minimum and prolonged burst "
                        "thresholds by oscillation period (N / CF) across "
                        "Theta, Alpha, Beta, and Gamma bands."
                    ),
                )
            with r1_c3:
                st.slider(
                    "Sliding FOOOF Window (s)",
                    min_value=2.0,
                    max_value=8.0,
                    value=4.0,
                    step=0.5,
                    format="%.1f s",
                    key=f"{field_name}_burst_win_sec",
                    help=(
                        "Duration of each sliding window tracking FOOOF "
                        "Center Frequency CF(t), Prominence PW(t), and χ(t)."
                    ),
                )

            d_col1, d_col2, d_col3 = st.columns(3)
            if "Fixed" in str(dur_mode_lbl):
                with d_col1:
                    st.slider(
                        "Minimum Burst Duration (ms)",
                        min_value=50.0,
                        max_value=250.0,
                        value=100.0,
                        step=25.0,
                        format="%.0f ms",
                        key=f"{field_name}_burst_min_ms",
                        help=(
                            "Excludes transient sub-threshold noise spikes "
                            "shorter than the minimum duration (ms)."
                        ),
                    )
                with d_col2:
                    st.slider(
                        "Prolonged Burst Duration (ms)",
                        min_value=150.0,
                        max_value=1000.0,
                        value=400.0,
                        step=50.0,
                        format="%.0f ms",
                        key=f"{field_name}_burst_prol_ms",
                        help=(
                            "Duration cutoff separating short phasic bursts "
                            "from prolonged bursts (default: 400 ms)."
                        ),
                    )
            else:
                with d_col1:
                    st.slider(
                        "Minimum Burst Cycles",
                        min_value=1.0,
                        max_value=5.0,
                        value=2.0,
                        step=0.5,
                        format="%.1f cycles",
                        key=f"{field_name}_burst_min_cycles",
                        help=(
                            "Minimum oscillation cycles required for a valid "
                            "burst (2.0 cycles = 100 ms at 20 Hz, 250 ms at "
                            "8 Hz)."
                        ),
                    )
                with d_col2:
                    st.slider(
                        "Prolonged Burst Cycles",
                        min_value=4.0,
                        max_value=16.0,
                        value=8.0,
                        step=1.0,
                        format="%.0f cycles",
                        key=f"{field_name}_burst_prol_cycles",
                        help=(
                            "Oscillation cycles separating short bursts from "
                            "prolonged bursts (8 cycles = 400 ms at 20 Hz, "
                            "1000 ms at 8 Hz)."
                        ),
                    )
            with d_col3:
                st.slider(
                    "2C Peak Marker Max Size (px)",
                    min_value=4.5,
                    max_value=14.0,
                    value=float(get_active_plot_style().fooof_cf_marker_max_px),
                    step=0.5,
                    format="%.1f px",
                    key=f"{field_name}_fooof_cf_max_px",
                    help=(
                        "Maximum marker diameter (px) for instantaneous "
                        "FOOOF Peak CF(t) circles in Card 2C (automatically "
                        "density-damped on long recordings)."
                    ),
                )

    def _resolve_fooof_active_channel_idx(
        self, tab_labels: list, key_prefix: str
    ) -> int:
        """Render a unified channel tab selector keeping Stages 1 & 2 synced."""
        eff_prefix = str(key_prefix or f"fooof_ch_{len(tab_labels)}")
        return self._resolve_active_channel_tab_idx(tab_labels, eff_prefix)

    def display_beta_burst_and_fooof_trends(
        self, beta_burst_data: list, key_prefix: str = "dedicated_burst"
    ):
        """Render the two-stage Aperiodic (1/f) Peak Fit & Burst panel."""
        if not beta_burst_data:
            st.info(
                (
                    "No BrainSense TimeDomain data available for Aperiodic "
                    "(1/f) Peak Fit & Oscillatory Burst quantification."
                )
            )
            return

        tab_labels = [
            self._format_channel_tab_label(
                item.get("key", f"Record-{i}"),
                item.get("channel", "Channel"),
                item.get("rec_label", ""),
            )
            for i, item in enumerate(beta_burst_data)
        ]

        active_idx = self._resolve_fooof_active_channel_idx(
            tab_labels, key_prefix
        )
        active_item = beta_burst_data[active_idx]
        active_key = active_item.get("key", f"Record-{active_idx}")
        active_channel = active_item.get("channel", "Channel")
        active_label = tab_labels[active_idx]
        ch_prefix = f"{key_prefix}_{active_idx}"

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1: APERIODIC (1/F) & PEAK FIT · GOODNESS OF FIT
        # ══════════════════════════════════════════════════════════════════════
        with st.container(border=True):
            st.markdown(
                "##### Stage 1 — Aperiodic (1/f) & Peak Fit · Goodness of Fit"
            )
            self._render_stage1_fooof_parameter_controls(
                ch_prefix,
                channel_label=active_label,
                analysis=active_item,
            )
            self._render_stage1_fooof_card(
                active_item,
                key=active_key,
                channel=active_channel,
                key_prefix=ch_prefix,
            )

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 2: PERCEPT SENSING CORRIDOR BURST QUANTIFICATION & PEAK TRENDS
        # ══════════════════════════════════════════════════════════════════════
        with st.container(border=True):
            st.markdown(
                (
                    "##### Stage 2 — Percept Sensing Corridor Beta Burst "
                    "Quantification & Peak Trend"
                )
            )
            self._render_stage2_burst_parameter_controls(
                ch_prefix, channel_label=active_label
            )
            self._render_stage2_burst_card(
                active_item,
                key=active_key,
                channel=active_channel,
                key_prefix=ch_prefix,
            )
            self._snapshot_active_channel_burst_state(key_prefix, active_idx)

    @staticmethod
    def _build_target_peak_options(all_beta_peaks: list) -> list:
        """Build stable Target Peak switch labels (ascending frequency)."""
        options = ["Auto · Most Prominent"]
        for i, pk in enumerate(all_beta_peaks or []):
            cf_v = float(pk.get("cf", 20.0))
            if 13.0 <= cf_v <= 30.0:
                sub_short = "Low-Beta" if cf_v < 20.0 else "High-Beta"
            else:
                sub_short = classify_oscillation_band(cf_v, short=True)
            pw_db_v = float(pk.get("pw_db", 10.0 * float(pk.get("pw", 0.0))))
            tag = " (Highest)" if pk.get("is_highest") else ""
            options.append(
                f"Peak {i + 1} · {cf_v:.1f} Hz · {sub_short} · "
                f"{pw_db_v:.1f} dB{tag}"
            )
        return options

    def _render_target_beta_peak_switch(
        self,
        beta_pk: dict,
        key_prefix: str,
        target_band: tuple[float, float] = (13.0, 30.0),
    ):
        """Render the unified Stage 1 Target Peak selector and custom CF box."""
        all_pks = (
            beta_pk.get("all_beta_peaks", [])
            if isinstance(beta_pk, dict)
            else []
        )
        choice = None
        widget_key = f"{key_prefix}_fooof_target_peak"
        manual_chk_key = f"{key_prefix}_burst_use_manual_cf"
        manual_num_key = f"{key_prefix}_burst_manual_cf"
        b_lo, b_hi = float(target_band[0]), float(target_band[1])
        band_short = self._band_short_label((b_lo, b_hi))

        n_pks = len(all_pks)
        hdr_suffix = (
            f"{n_pks} {band_short} peaks fitted in {b_lo:g}–{b_hi:g} Hz"
            if n_pks >= 2
            else (
                f"1 {band_short} peak fitted "
                f"({float(all_pks[0].get('cf', 20.0)):.1f} Hz)"
                if n_pks == 1
                else f"No prominent periodic {band_short} peak fitted"
            )
        )
        st.markdown(
            f"**:material/tune: Target {band_short} Peak** — {hdr_suffix}"
        )

        if n_pks >= 2:
            options = self._build_target_peak_options(all_pks)
            prev = st.session_state.get(widget_key)
            if prev is not None and prev not in options:
                remapped = None
                if isinstance(prev, str) and prev.startswith("Peak "):
                    prefix_n = " ".join(prev.split(" ", maxsplit=2)[:2]) + " "
                    remapped = next(
                        (o for o in options if o.startswith(prefix_n)), None
                    )
                if remapped is not None:
                    st.session_state[widget_key] = remapped
                else:
                    st.session_state.pop(widget_key, None)

            choice = st.segmented_control(
                f"Select which fitted {band_short} peak drives the Percept "
                "corridor, burst analysis, CF(t) trend and TF markers:",
                options=options,
                default=None if widget_key in st.session_state else options[0],
                key=widget_key,
                disabled=bool(st.session_state.get(manual_chk_key, False)),
                help=(
                    "Auto follows the most prominent (highest-power) peak "
                    "in the target band. Choose a specific peak to inspect "
                    "a secondary oscillation."
                ),
            )
            if choice is None:
                choice = options[0]

        c_chk, c_num = st.columns([2, 3])
        with c_chk:
            use_manual_cf = st.checkbox(
                f"Specify custom {band_short} peak (Hz)",
                value=False,
                key=manual_chk_key,
                help=(
                    "Tick to enter a specific Target Peak frequency "
                    "(1.0–95.0 Hz); Stage 1 and Stage 2 update "
                    "automatically."
                ),
            )
        with c_num:
            if use_manual_cf:
                default_cf = float(
                    np.clip(float(beta_pk.get("cf", 20.0)), 1.0, 95.0)
                )
                st.number_input(
                    f"Custom Target {band_short} Frequency (Hz)",
                    min_value=1.0,
                    max_value=95.0,
                    value=default_cf,
                    step=0.25,
                    format="%.2f",
                    key=manual_num_key,
                    help=(
                        "Enter the exact target center frequency (Hz). "
                        "Sets the Percept ±2.5 Hz sensing corridor for "
                        "Stage 1 and Stage 2."
                    ),
                )

        if use_manual_cf:
            cur_manual = float(
                st.session_state.get(manual_num_key, beta_pk.get("cf", 20.0))
            )
            st.caption(
                f":material/info: Custom Target {band_short} Peak active "
                f"(**{cur_manual:.2f} Hz**, Percept corridor "
                f"**{max(0.5, cur_manual - 2.5):.1f}–"
                f"{cur_manual + 2.5:.1f} Hz**). Stage 2 bursts and CF(t) "
                "track this frequency."
            )
        elif isinstance(choice, str) and choice.startswith("Peak "):
            clean_choice = choice.split(" (Highest)", maxsplit=1)[0]
            st.caption(
                f":material/info: Analysis locked to **{clean_choice}**. "
                "Stage 2 bursts and CF(t) now track this peak instead of "
                "the most prominent one."
            )
        return choice

    def _render_stage1_fooof_card(
        self,
        analysis: dict,
        key: str,
        channel: str,
        key_prefix: str = "burst_card",
    ):
        """

        Render Stage 1: FOOOF / SpecParam Fitting Result, Goodness-of-Fit, and
        Periodic Gaussian Peak Decomposition.

        Metric Definitions (ReadTheDocs Reference):
        - R² (Goodness of Fit): Proportion of variance in the empirical log10
          Welch PSD explained by the
          combined aperiodic + periodic Gaussian model (R² >= 0.90 indicates an
          optimal fit).
        - 1/f Exponent (χ): Spectral decay slope in P(f) ∝ 1 / f^χ (or L(f) = b
          - χ·log10(f) in log-log space).
          Reflects broadband excitation-to-inhibition (E/I) balance and contact
          tissue filtering (typical
          human STN LFP χ ≈ 1.3–2.2).
        - Offset (b): Broadband log10 power intercept at f = 1 Hz (log10 Bels),
          sensitive to electrode surface
          area and tissue-electrode impedance.
        - BIC & Bayes Factor (BF₀₁): Schwarz Bayesian Information Criterion and
          ms-specparam Bayes Factor
          comparing the null 1/f-only model against the periodic peak model
          (BF₀₁ < 1.0 favors true periodic
          oscillations over pure 1/f noise).

        """
        fooof_global = analysis.get("fooof_global", {}) or {}
        if not fooof_global.get("success", False):
            st.info(
                (
                    "Insufficient frequency points for Aperiodic (1/f) & "
                    "Peak Fit on this channel."
                )
            )
            return

        raw_tband = (
            analysis.get("target_band_hz")
            or analysis.get("target_band")
            or (13.0, 30.0)
        )
        b_lo = float(raw_tband[0])
        b_hi = float(raw_tband[1])
        band_short = self._band_short_label((b_lo, b_hi))

        beta_pk = analysis.get("beta_peak", {}) or {}
        cf = float(beta_pk.get("cf", 20.0))
        pw = float(beta_pk.get("pw", 0.0))
        pw_db = round(10.0 * pw, 2)
        subband = str(beta_pk.get("subband", band_short))
        subband_short = (
            subband.split(" ", maxsplit=1)[0] if subband else band_short
        )
        detected = bool(beta_pk.get("detected", False))
        p_low, p_high = analysis.get(
            "percept_band", (max(0.5, cf - 2.5), cf + 2.5)
        )
        display_mode = str(
            analysis.get("display_mode", "Overlay (Spectrum + Model + 1/f)")
        )

        f_arr = np.asarray(fooof_global.get("freqs", []), dtype=float)
        log_psd = np.asarray(fooof_global.get("log_psd", []), dtype=float)
        ap_curve = np.asarray(
            fooof_global.get("aperiodic_curve", []), dtype=float
        )
        mod_log = np.asarray(fooof_global.get("modeled_log", []), dtype=float)
        flattened = np.asarray(fooof_global.get("flattened", []), dtype=float)
        peaks_curve = np.asarray(
            fooof_global.get("peaks_curve", flattened), dtype=float
        )
        freq_err = np.asarray(
            fooof_global.get("freq_error", np.abs(log_psd - mod_log)),
            dtype=float,
        )
        peaks_list = fooof_global.get("peaks", [])

        r2_val = float(fooof_global.get("r2", 0.0))
        mse_val = float(fooof_global.get("mse", 0.0))
        mae_val = float(fooof_global.get("mae", fooof_global.get("error", 0.0)))
        exp_val = float(fooof_global.get("exponent", 0.0))
        off_val = float(fooof_global.get("offset", 0.0))
        knee_freq = float(fooof_global.get("knee_freq", 0.0))
        ap_mode_str = str(fooof_global.get("aperiodic_mode", "fixed"))
        ap_mode_label = tr_text("Knee" if ap_mode_str == "knee" else "Fixed")
        bic_val = float(fooof_global.get("bic", 0.0))
        bf_01 = float(fooof_global.get("bayes_factor", 1.0))

        fit_short = (
            "Optimal"
            if r2_val >= 0.95
            else ("Acceptable" if r2_val >= 0.85 else "Low R²")
        )
        bf_short = "Periodic Favored" if bf_01 < 1.0 else "Null 1/f Favored"

        s1_cols = st.columns(4)
        s1_cols[0].metric(
            "Goodness of Fit (R²)",
            f"{r2_val:.1%}",
            f"{fit_short} • MAE {10.0 * mae_val:.2f} dB",
            delta_color="off",
            help=(
                "Variance explained by spectral fit (R² = "
                f"{r2_val:.4f}"
                ", MSE = "
                f"{mse_val:.5f}"
                ", MAE = "
                f"{10.0 * mae_val:.2f}"
                " dB)."
            ),
        )
        s1_cols[1].metric(
            "Aperiodic 1/f^χ Fit",
            f"χ = {exp_val:.2f}",
            f"Offset {10.0 * off_val:.1f} dB"
            + (
                f" • Knee {knee_freq:.1f} Hz"
                if ap_mode_str == "knee" and knee_freq > 0
                else " • Fixed"
            ),
            delta_color="off",
            help=(
                "1/f^χ spectral slope exponent χ = "
                f"{exp_val:.3f}"
                " and broadband offset = "
                f"{10.0 * off_val:.1f}"
                " dB ("
                f"{ap_mode_label}"
                " mode)."
            ),
        )
        s1_cols[2].metric(
            "Bayes Factor (BF₀₁)",
            f"{bf_01:.3f}" if bf_01 < 100 else "> 100",
            f"{bf_short} • BIC {bic_val:.1f}",
            delta_color="off",
            help=(
                "BIC Bayes Factor BF₀₁ comparing the null 1/f-only "
                "model against the periodic peak model (BF₀₁ < 1 favors "
                "periodic oscillations)."
            ),
        )
        sel_i = beta_pk.get("selected_peak_idx")
        all_b = beta_pk.get("all_beta_peaks", []) or []
        is_manual = bool(beta_pk.get("is_manual", False))
        is_secondary = (
            sel_i is not None
            and 0 <= int(sel_i) < len(all_b)
            and not all_b[int(sel_i)].get("is_highest", False)
        )
        pk_label = (
            f"Target {band_short} Peak (Custom)"
            if is_manual
            else (
                f"Target {band_short} Peak (Selected)"
                if is_secondary
                else f"Canonical {band_short} Peak"
            )
        )
        multi_pk_hint = (
            f" ({len(all_b)} peaks fitted — switch or set custom Hz in "
            "Adjust Stage 1 Parameters above)."
            if len(all_b) >= 2
            else (
                " (Switch or set custom Hz in Adjust Stage 1 Parameters above)."
            )
        )
        s1_cols[3].metric(
            pk_label,
            f"{cf:.1f} Hz",
            f"{subband_short} • Custom (±2.5 Hz)"
            if is_manual
            else (
                f"{subband_short} • {pw_db:.1f} dB (±2.5 Hz)"
                if detected
                else f"Fallback {cf:.1f} Hz"
            ),
            delta_color="off",
            help=(
                f"Target periodic peak in {b_lo:g}–{b_hi:g} Hz ({subband}, "
                f"prominence {pw_db:.2f} dB, Percept "
                f"corridor {p_low:.1f}–{p_high:.1f} Hz).{multi_pk_hint}"
            ),
        )

        # Side-by-side responsive cards for Spectrum Fit & Gaussian Peak
        # Decomposition
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            with st.container(border=True):
                st.markdown(
                    f"**1A. Median-Welch PSD & Spectral Fit ({display_mode})**"
                )
                fig_fit = go.Figure()
                if "Error" in display_mode:
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=freq_err,
                            mode="lines",
                            name="|PSD − Model| Error",
                            line=dict(color="#D93025", width=2.0),
                            fill="tozeroy",
                            fillcolor="rgba(217, 48, 37, 0.14)",
                        )
                    )
                    y_axis_label = "Absolute Error (log10 a.u.)"
                elif "Peaks Only" in display_mode:
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=flattened,
                            mode="lines",
                            name="1/f-Flattened Empirical PSD",
                            line=dict(color="#64748B", width=1.5, dash="dot"),
                        )
                    )
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=peaks_curve,
                            mode="lines",
                            name="Modeled Gaussian Peaks",
                            line=dict(color="#059669", width=2.2),
                            fill="tozeroy",
                            fillcolor="rgba(5, 150, 105, 0.16)",
                        )
                    )
                    y_axis_label = "Periodic Power (log10 a.u.)"
                elif "Aperiodic Only" in display_mode:
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=log_psd,
                            mode="lines",
                            name="Empirical Welch PSD",
                            line=dict(color="#94A3B8", width=1.4),
                        )
                    )
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=ap_curve,
                            mode="lines",
                            name=f"Aperiodic 1/f^χ (χ = {exp_val:.2f})",
                            line=dict(color="#475569", width=2.4, dash="dash"),
                        )
                    )
                    y_axis_label = "Log Power (log10 a.u.)"
                else:
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=log_psd,
                            mode="lines",
                            name="Empirical Welch PSD",
                            line=dict(color="#0F172A", width=1.8),
                        )
                    )
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=ap_curve,
                            mode="lines",
                            name=f"Aperiodic 1/f^χ (χ = {exp_val:.2f})",
                            line=dict(color="#64748B", width=2.0, dash="dash"),
                        )
                    )
                    fig_fit.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=mod_log,
                            mode="lines",
                            name=f"FOOOF Model Fit (R² = {r2_val:.1%})",
                            line=dict(color="#1A73E8", width=2.4),
                        )
                    )
                    y_axis_label = "Log Power (log10 a.u.)"

                fig_fit.add_vrect(
                    x0=p_low,
                    x1=p_high,
                    fillcolor="rgba(5, 150, 105, 0.10)",
                    line=dict(
                        color="rgba(5, 150, 105, 0.45)", width=1, dash="dot"
                    ),
                    layer="below",
                )
                fig_fit.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        name=f"Percept ±2.5 Hz ({p_low:.1f}–{p_high:.1f} Hz)",
                        marker=dict(
                            size=11,
                            symbol="square",
                            color="rgba(5, 150, 105, 0.25)",
                            line=dict(color="#059669", width=1),
                        ),
                    )
                )
                fig_fit.update_layout(
                    template="plotly_white",
                    autosize=True,
                    height=330,
                    margin=dict(t=15, b=65, l=55, r=20),
                    xaxis_title="Frequency (Hz)",
                    yaxis_title=y_axis_label,
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        y=-0.28,
                        yanchor="top",
                        x=0.5,
                        xanchor="center",
                    ),
                )
                self._render_and_capture_plotly(
                    fig_fit,
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key=f"{key_prefix}_{key}_{channel}_fooof_fit_fig",
                )

        with f_col2:
            with st.container(border=True):
                st.markdown(
                    (
                        "**1B. Periodic Gaussian Peaks & Percept Corridor ("
                        f"{p_low:.1f}"
                        "–"
                        f"{p_high:.1f}"
                        " Hz)**"
                    )
                )
                fig_pks = go.Figure()
                fig_pks.add_trace(
                    go.Scatter(
                        x=f_arr,
                        y=flattened,
                        mode="lines",
                        name="Flattened Spectrum",
                        line=dict(color="#475569", width=1.6),
                    )
                )
                for pk in peaks_list:
                    pk_cf = float(pk["cf"])
                    pk_pw = float(pk["pw"])
                    pk_bw = float(pk["bw"])
                    sigma = max(pk_bw / 2.0, 1e-3)
                    g_curve = pk_pw * np.exp(
                        -((f_arr - pk_cf) ** 2) / (2.0 * sigma**2)
                    )
                    is_canon = abs(pk_cf - cf) < 0.15 and detected
                    fig_pks.add_trace(
                        go.Scatter(
                            x=f_arr,
                            y=g_curve,
                            mode="lines",
                            name=(
                                f"{'Target · ' if is_canon else ''}"
                                "Peak "
                                f"{pk_cf:.1f}"
                                " Hz ("
                                f"{10.0 * pk_pw:.1f}"
                                " dB)"
                            ),
                            line=dict(
                                color="#059669" if is_canon else "#1A73E8",
                                width=2.2 if is_canon else 1.5,
                            ),
                            fill="tozeroy",
                            fillcolor="rgba(5, 150, 105, 0.22)"
                            if is_canon
                            else "rgba(26, 115, 232, 0.12)",
                        )
                    )
                fig_pks.add_vrect(
                    x0=p_low,
                    x1=p_high,
                    fillcolor="rgba(26, 115, 232, 0.08)",
                    line=dict(
                        color="rgba(26, 115, 232, 0.45)", width=1.2, dash="dot"
                    ),
                    layer="below",
                )
                fig_pks.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        name=f"Percept ±2.5 Hz ({p_low:.1f}–{p_high:.1f} Hz)",
                        marker=dict(
                            size=11,
                            symbol="square",
                            color="rgba(26, 115, 232, 0.22)",
                            line=dict(color="#1A73E8", width=1),
                        ),
                    )
                )
                fig_pks.add_vline(
                    x=cf,
                    line_dash="dash",
                    line_color="#0B57D0",
                    line_width=1.8,
                )
                fig_pks.update_layout(
                    template="plotly_white",
                    autosize=True,
                    height=330,
                    margin=dict(t=15, b=65, l=55, r=20),
                    xaxis_title="Frequency (Hz)",
                    yaxis_title="Prominence (log10 a.u.)",
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        y=-0.28,
                        yanchor="top",
                        x=0.5,
                        xanchor="center",
                    ),
                )
                self._render_and_capture_plotly(
                    fig_pks,
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key=f"{key_prefix}_{key}_{channel}_fooof_pks_fig",
                )

        with st.expander(
            (
                "Inspect Spectral Fit Tables (Peaks, Aperiodic Slope & "
                "Goodness-of-Fit Stats)"
            ),
            expanded=False,
        ):
            if peaks_list:
                peak_rows = []
                for pk in peaks_list:
                    peak_rows.append(
                        {
                            "Center Freq (Hz)": float(pk.get("cf", 0.0)),
                            "Amplitude (dB)": float(
                                pk.get(
                                    "pw_db",
                                    round(10.0 * float(pk.get("pw", 0.0)), 2),
                                )
                            ),
                            "SD σ (Hz)": float(
                                pk.get(
                                    "sd",
                                    round(float(pk.get("bw", 0.0)) / 2.0, 2),
                                )
                            ),
                            "Bandwidth 2σ (Hz)": float(pk.get("bw", 0.0)),
                            "Canonical Band": str(pk.get("band", "")),
                        }
                    )
                peak_df = pd.DataFrame(peak_rows)
                band_opts = list(
                    dict.fromkeys(
                        str(v) for v in peak_df["Canonical Band"] if str(v)
                    )
                )
                peak_col_cfg = {
                    "Center Freq (Hz)": st.column_config.Column(
                        label="Center Freq (Hz)"
                    ),
                    "Amplitude (dB)": st.column_config.Column(
                        label="Amplitude (dB)"
                    ),
                    "SD σ (Hz)": st.column_config.Column(label="SD σ (Hz)"),
                    "Bandwidth 2σ (Hz)": st.column_config.Column(
                        label="Bandwidth 2σ (Hz)"
                    ),
                    "Canonical Band": st.column_config.SelectboxColumn(
                        label="Canonical Band",
                        options=band_opts or ["Beta"],
                    ),
                }
                st.dataframe(
                    peak_df,
                    column_config=peak_col_cfg,
                    hide_index=True,
                    width="stretch",
                    key=f"{key_prefix}_{key}_{channel}_fooof_peaks_tbl",
                )
            else:
                st.caption(
                    (
                        "No periodic Gaussian peaks exceeded the minimum "
                        "prominence threshold."
                    )
                )
            st.caption(
                (
                    "**Model Fit & Aperiodic Summary:** `R² = "
                    f"{r2_val:.3f}"
                    "` · `1/f Exponent χ = "
                    f"{exp_val:.2f}"
                    "` · `Offset b = "
                    f"{off_val:.2f}"
                    "` · `Bayes Factor BF₀₁ = "
                    f"{bf_01:.3f}"
                    "`"
                )
            )

    def _render_stage2_burst_card(
        self,
        analysis: dict,
        key: str,
        channel: str,
        key_prefix: str = "burst_card",
    ):
        """
        Render Stage 2: FOOOF-Guided Burst Quantification & Sliding-Window
        Peak Trends across canonical or custom oscillatory bands.
        """
        raw_tband = (
            analysis.get("target_band_hz")
            or analysis.get("target_band")
            or (13.0, 30.0)
        )
        b_lo = float(raw_tband[0])
        b_hi = float(raw_tband[1])
        band_short = self._band_short_label((b_lo, b_hi))

        beta_pk = analysis.get("beta_peak", {}) or {}
        cf = float(beta_pk.get("cf", 20.0))
        p_low, p_high = analysis.get(
            "percept_band", (max(0.5, cf - 2.5), cf + 2.5)
        )

        eff_min_ms = float(
            analysis.get(
                "effective_min_burst_ms", analysis.get("min_burst_ms", 100.0)
            )
        )
        eff_prol_ms = float(
            analysis.get(
                "effective_prolonged_burst_ms",
                analysis.get("prolonged_burst_ms", 400.0),
            )
        )
        dur_mode = str(analysis.get("burst_duration_mode", "ms"))
        min_cyc = float(analysis.get("min_burst_cycles", 2.0))
        prol_cyc = float(analysis.get("prolonged_burst_cycles", 8.0))
        cyc_note = f" ({prol_cyc:g} cycles)" if dur_mode == "cycles" else ""

        burst_count = int(
            analysis.get("burst_count", analysis.get("n_bursts", 0))
        )
        rate_min = float(analysis.get("burst_rate_per_min", 0.0))
        rate_sec = float(analysis.get("burst_rate_per_sec", 0.0))
        mean_dur = float(analysis.get("mean_duration_ms", 0.0))
        med_dur = float(analysis.get("median_duration_ms", 0.0))
        max_dur = float(analysis.get("max_duration_ms", 0.0))
        prolonged_pct = float(analysis.get("prolonged_burst_pct", 0.0))
        prolonged_time_pct = float(analysis.get("prolonged_time_pct", 0.0))
        thr_val = float(
            analysis.get("threshold_val", analysis.get("threshold_value", 0.0))
        )
        pct_thr = float(analysis.get("percentile_threshold", 75.0))

        m_cols = st.columns(4)
        m_cols[0].metric(
            "Percept Sensing Corridor",
            f"{p_low:.1f}–{p_high:.1f} Hz",
            f"CF {cf:.1f} Hz • {pct_thr:.0f}th Thr {thr_val:.2f} a.u.",
            delta_color="off",
            help=(
                f"Medtronic Percept ±2.5 Hz (5 Hz width) bandpass corridor "
                f"centered on {cf:.2f} Hz."
            ),
        )
        m_cols[1].metric(
            f"{band_short} Burst Rate",
            f"{rate_min:.1f} /min",
            f"{rate_sec:.2f} /s ({burst_count} bursts)",
            delta_color="off",
            help=(
                f"Frequency of suprathreshold phasic {band_short.lower()} "
                f"bursts (≥{eff_min_ms:.0f} ms"
                + (
                    f", {min_cyc:g} cycles)."
                    if dur_mode == "cycles"
                    else " duration)."
                )
            ),
        )
        m_cols[2].metric(
            "Burst Duration (Med / Mean)",
            f"{med_dur:.0f} / {mean_dur:.0f} ms",
            f"Max: {max_dur:.0f} ms",
            delta_color="off",
            help="Median, mean, and maximum burst duration in milliseconds.",
        )
        m_cols[3].metric(
            f"Prolonged Bursts (≥{eff_prol_ms:.0f} ms)",
            f"{prolonged_pct:.1f}%",
            f"{prolonged_time_pct:.1f}% of burst time",
            delta_color="off",
            help=(
                f"Proportion of prolonged bursts ≥{eff_prol_ms:.0f} ms"
                f"{cyc_note} (Tinkhauser et al., 2017)."
            ),
        )

        t_arr = np.asarray(analysis.get("t", []), dtype=float)
        env_arr = np.asarray(analysis.get("envelope", []), dtype=float)
        bursts = analysis.get("bursts", [])
        hist_bins = analysis.get(
            "duration_bins_labels",
            analysis.get(
                "hist_bins",
                [
                    "100–200 ms",
                    "200–300 ms",
                    "300–400 ms",
                    "400–600 ms",
                    ">600 ms",
                ],
            ),
        )
        hist_pcts = np.asarray(
            analysis.get(
                "duration_bins_pcts", analysis.get("hist_pcts", [0.0] * 5)
            ),
            dtype=float,
        )
        hist_counts = np.asarray(
            analysis.get(
                "duration_bins_counts", analysis.get("hist_counts", [0] * 5)
            ),
            dtype=int,
        )
        trend_t = np.asarray(analysis.get("trend_t", []), dtype=float)
        trend_cf = np.asarray(analysis.get("trend_cf", []), dtype=float)
        trend_pw = np.asarray(analysis.get("trend_pw", []), dtype=float)
        trend_exp = np.asarray(
            analysis.get("trend_exponent", analysis.get("trend_exp", [])),
            dtype=float,
        )

        if len(t_arr) == 0 or len(env_arr) == 0:
            st.caption(
                "Recording duration too short for envelope burst segmentation."
            )
            return

        # Card 2A: Hilbert Envelope & Phasic Bursts
        with st.container(border=True):
            st.markdown(
                f"**2A. Percept Sensing Corridor ({p_low:.1f}–{p_high:.1f} Hz) "
                f"Hilbert Envelope & Phasic {band_short} Bursts "
                f"({pct_thr:.0f}th Percentile Threshold)**"
            )
            st.caption(
                (
                    "**Shading:** Amber = short bursts (`"
                    f"{eff_min_ms:.0f}"
                    "–"
                    f"{eff_prol_ms:.0f}"
                    " ms`) · Crimson = prolonged bursts (`≥"
                    f"{eff_prol_ms:.0f}"
                    " ms`"
                    f"{cyc_note}"
                    ")"
                )
            )
            t_plot_env, env_plot_arr = self._decimate_envelope_minmax(
                t_arr, env_arr, max_points=3600
            )
            fig_env = go.Figure()
            fig_env.add_trace(
                go.Scatter(
                    x=t_plot_env,
                    y=env_plot_arr,
                    mode="lines",
                    name=f"{band_short} Envelope ({p_low:.1f}–{p_high:.1f} Hz)",
                    line=dict(color="#1A73E8", width=1.7),
                    hovertemplate=(
                        "Time: %{x:.2f} s<br>"
                        "Envelope: %{y:.2f} a.u.<extra></extra>"
                    ),
                )
            )
            fig_env.add_hline(
                y=thr_val,
                line_dash="dash",
                line_color="#334155",
                line_width=1.5,
            )
            fig_env.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    name=f"{pct_thr:.0f}th Pct Threshold ({thr_val:.2f} a.u.)",
                    line=dict(color="#334155", width=1.6, dash="dash"),
                )
            )
            fig_env.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=f"Short Burst ({eff_min_ms:.0f}–{eff_prol_ms:.0f} ms)",
                    marker=dict(
                        size=12,
                        symbol="square",
                        color="rgba(245, 158, 11, 0.28)",
                        line=dict(color="#D97706", width=1.2),
                    ),
                )
            )
            fig_env.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=f"Prolonged Burst (≥{eff_prol_ms:.0f} ms)",
                    marker=dict(
                        size=12,
                        symbol="square",
                        color="rgba(217, 48, 37, 0.34)",
                        line=dict(color="#D93025", width=1.2),
                    ),
                )
            )
            short_segs: list[str] = []
            prol_segs: list[str] = []
            for b in bursts:
                x0_val = float(b.get("start_sec", b.get("start_t", 0.0)))
                x1_val = float(b.get("end_sec", b.get("end_t", x0_val)))
                seg_cmd = (
                    f"M {x0_val:.4f},0 L {x0_val:.4f},1 "
                    f"L {x1_val:.4f},1 L {x1_val:.4f},0 Z"
                )
                if bool(b.get("is_prolonged", False)):
                    prol_segs.append(seg_cmd)
                else:
                    short_segs.append(seg_cmd)
            burst_shapes = list(fig_env.layout.shapes or [])
            if short_segs:
                burst_shapes.append(
                    dict(
                        type="path",
                        xref="x",
                        yref="paper",
                        path=" ".join(short_segs),
                        fillcolor="rgba(245, 158, 11, 0.16)",
                        line=dict(color="rgba(217, 119, 6, 0.38)", width=1.0),
                        layer="below",
                    )
                )
            if prol_segs:
                burst_shapes.append(
                    dict(
                        type="path",
                        xref="x",
                        yref="paper",
                        path=" ".join(prol_segs),
                        fillcolor="rgba(217, 48, 37, 0.22)",
                        line=dict(color="rgba(217, 48, 37, 0.50)", width=1.0),
                        layer="below",
                    )
                )
            fig_env.update_layout(
                template="plotly_white",
                autosize=True,
                height=310,
                margin=dict(t=15, b=60, l=55, r=25),
                xaxis_title="Time (s)",
                yaxis_title="Envelope (a.u.)",
                shapes=burst_shapes,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    y=-0.26,
                    yanchor="top",
                    x=0.5,
                    xanchor="center",
                ),
            )
            self._render_and_capture_plotly(
                fig_env,
                width="stretch",
                config=PLOTLY_CONFIG,
                key=f"{key_prefix}_{key}_{channel}_env_fig",
            )

        # Cards 2B & 2C
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            with st.container(border=True):
                st.markdown(
                    "**2B. Burst Duration Distribution "
                    f"(Short vs. Prolonged ≥{eff_prol_ms:.0f} ms)**"
                )
                bar_colors = [
                    "#FCD34D",
                    "#F59E0B",
                    "#D97706",
                    "#EA4335",
                    "#D93025",
                ]
                bar_borders = [
                    "#D97706",
                    "#B45309",
                    "#92400E",
                    "#B91C1C",
                    "#881337",
                ]
                fig_hist = go.Figure(
                    data=go.Bar(
                        x=hist_bins,
                        y=hist_pcts,
                        marker=dict(
                            color=bar_colors[: len(hist_bins)],
                            line=dict(
                                color=bar_borders[: len(hist_bins)], width=1.2
                            ),
                        ),
                        name="Burst Duration (%)",
                        text=[
                            f"{pct:.1f}% ({cnt})"
                            for pct, cnt in zip(hist_pcts, hist_counts)
                        ],
                        textposition="auto",
                        hovertemplate=(
                            "Duration Bin: %{x}<br>"
                            "Share: %{y:.1f}%<extra></extra>"
                        ),
                        showlegend=False,
                    )
                )
                y_hist_max = (
                    max(100.0, float(np.max(hist_pcts)) + 10.0)
                    if len(hist_pcts)
                    else 100.0
                )
                fig_hist.update_layout(
                    template="plotly_white",
                    autosize=True,
                    height=320,
                    margin=dict(t=15, b=55, l=55, r=20),
                    xaxis_title="Burst Duration Bin",
                    yaxis_title="Share of Bursts (%)",
                    yaxis=dict(range=[0, y_hist_max]),
                )
                self._render_and_capture_plotly(
                    fig_hist,
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key=f"{key_prefix}_{key}_{channel}_hist_fig",
                )

        with b_col2:
            with st.container(border=True):
                st.markdown(
                    "**2C. Sliding-Window FOOOF Peak Frequency CF(t) & "
                    "Prominence Trend**"
                )
                if analysis.get("trend_locked_to_target") and analysis.get(
                    "target_band"
                ):
                    tb_lo, tb_hi = analysis["target_band"]
                    is_man_tr = bool(beta_pk.get("is_manual", False))
                    why_str = (
                        "custom Percept ±2.5 Hz corridor"
                        if is_man_tr
                        else f"between neighbouring fitted {band_short} peaks"
                    )
                    st.caption(
                        ":material/my_location: CF(t) locked to the target "
                        f"peak territory **{tb_lo:.1f}–{tb_hi:.1f} Hz** "
                        f"({why_str}). Open circles = other {band_short} peaks "
                        "fitted in each window."
                    )
                fig_trend = go.Figure()
                fig_trend.add_hrect(
                    y0=p_low,
                    y1=p_high,
                    fillcolor="rgba(5, 150, 105, 0.10)",
                    line=dict(
                        color="rgba(5, 150, 105, 0.45)", width=1, dash="dot"
                    ),
                    layer="below",
                )
                fig_trend.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        name=f"Percept ±2.5 Hz ({p_low:.1f}–{p_high:.1f} Hz)",
                        marker=dict(
                            size=11,
                            symbol="square",
                            color="rgba(5, 150, 105, 0.25)",
                            line=dict(color="#059669", width=1),
                        ),
                    )
                )
                fig_trend.add_hline(
                    y=cf,
                    line_dash="dash",
                    line_color="#059669",
                    line_width=1.4,
                )
                all_t_tr = np.asarray(
                    analysis.get("trend_all_t", []), dtype=float
                )
                all_cf_tr = np.asarray(
                    analysis.get("trend_all_cf", []), dtype=float
                )
                plot_style = get_active_plot_style()
                local_cf_max = st.session_state.get(
                    f"{key_prefix}_fooof_cf_max_px",
                    plot_style.fooof_cf_marker_max_px,
                )
                eff_style_2c = PlotStyleConfig.from_mapping(
                    {"fooof_cf_marker_max_px": local_cf_max},
                    base=plot_style,
                )
                n_cf_windows = int(np.sum(np.isfinite(trend_cf)))
                cf_min_px, cf_max_px, cf_sec_px = (
                    eff_style_2c.compute_fooof_cf_marker_bounds(
                        max(1, n_cf_windows), include_global_scale=False
                    )
                )
                if all_t_tr.size > 0 and all_t_tr.size == all_cf_tr.size:
                    fig_trend.add_trace(
                        go.Scatter(
                            x=all_t_tr,
                            y=all_cf_tr,
                            mode="markers",
                            name=f"Other fitted {band_short} peaks in window",
                            marker=dict(
                                size=cf_sec_px,
                                symbol="circle-open",
                                color="#94A3B8",
                                opacity=0.68,
                                line=dict(width=1.0),
                            ),
                            hovertemplate=(
                                "Window Center: %{x:.1f} s<br>"
                                "Other fitted peak: %{y:.2f} Hz<extra></extra>"
                            ),
                        )
                    )
                if len(trend_t) > 0 and np.any(np.isfinite(trend_cf)):
                    custom_data = np.column_stack(
                        [
                            np.where(np.isfinite(trend_pw), trend_pw, 0.0),
                            np.where(np.isfinite(trend_exp), trend_exp, 0.0),
                        ]
                    )
                    pw_norm = np.clip(custom_data[:, 0] / 0.85, 0.0, 1.0)
                    cf_sizes = cf_min_px + (cf_max_px - cf_min_px) * pw_norm
                    fig_trend.add_trace(
                        go.Scatter(
                            x=trend_t,
                            y=trend_cf,
                            customdata=custom_data,
                            mode="lines+markers",
                            name="Instantaneous FOOOF Peak CF(t)",
                            line=dict(
                                color="rgba(26, 115, 232, 0.62)",
                                width=plot_style.fooof_line_width_px,
                            ),
                            marker=dict(
                                size=cf_sizes,
                                color=custom_data[:, 0],
                                colorscale=(
                                    "Cividis"
                                    if plot_style.colorblind_safe
                                    else "Viridis"
                                ),
                                showscale=True,
                                colorbar=dict(
                                    title=dict(
                                        text="Prominence<br>(log10)",
                                        side="top",
                                        font=dict(size=10, color="#334155"),
                                    ),
                                    thickness=11,
                                    len=0.80,
                                    x=1.02,
                                    y=0.5,
                                    tickfont=dict(size=9.5, color="#475569"),
                                    outlinewidth=0,
                                ),
                                opacity=0.88,
                                line=dict(color="#1E293B", width=0.65),
                            ),
                            hovertemplate=(
                                "Window Center: %{x:.1f} s<br>"
                                f"{band_short} Peak CF(t): %{{y:.2f}} Hz<br>"
                                "Periodic Prominence PW(t): "
                                "%{customdata[0]:.2f} log10 a.u.<br>"
                                "Aperiodic Exponent χ(t): "
                                "%{customdata[1]:.2f}<extra></extra>"
                            ),
                        )
                    )
                y_lo_2c = max(0.5, min(b_lo, float(p_low)) - 1.0)
                y_hi_2c = max(b_hi, float(p_high)) + 1.0
                fig_trend.update_layout(
                    template="plotly_white",
                    autosize=True,
                    height=320,
                    margin=dict(t=15, b=60, l=55, r=68),
                    xaxis_title="Window Center Time (s)",
                    yaxis_title=f"{band_short} Peak Frequency (Hz)",
                    yaxis=dict(range=[y_lo_2c, y_hi_2c]),
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        y=-0.26,
                        yanchor="top",
                        x=0.5,
                        xanchor="center",
                    ),
                )
                self._render_and_capture_plotly(
                    fig_trend,
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key=f"{key_prefix}_{key}_{channel}_trend_fig",
                )
