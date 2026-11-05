"""

2D Phase-Amplitude Coupling (PAC) Comodulogram & Time-Resolved CFC Heatmap View
Module (Layer 3 — UI).

"""

from collections import defaultdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.config import ViewMixinHost
from core.i18n import tr_text
from core.plot_style import (
    is_colorblind_safe_active,
    resolve_seeded_colorscale_index,
)


class PacCfcView(ViewMixinHost):
    """Phase-amplitude coupling and cross-frequency coupling view mixin."""

    # Clinical sequential and diverging colorscales for white card surfaces
    _CLINICAL_SEQ_CMAP = [
        [0.0, "#F8FAFC"],
        [0.16, "#E0F2FE"],
        [0.36, "#7DD3FC"],
        [0.58, "#2563EB"],
        [0.80, "#1E40AF"],
        [1.0, "#0F172A"],
    ]
    _CLINICAL_BAR_CMAP = [
        [0.0, "#DBEAFE"],
        [0.45, "#60A5FA"],
        [0.80, "#1A73E8"],
        [1.0, "#1E3A8A"],
    ]
    _CLINICAL_DIV_CMAP = [
        [0.0, "#9A3412"],
        [0.22, "#EA580C"],
        [0.40, "#FED7AA"],
        [0.50, "#F8FAFC"],
        [0.60, "#DBEAFE"],
        [0.78, "#2563EB"],
        [1.0, "#1E3A8A"],
    ]
    _CVD_DIV_CMAP = [
        [0.0, "#7C2D12"],
        [0.25, "#D55E00"],
        [0.42, "#FDE68A"],
        [0.50, "#F8FAFC"],
        [0.58, "#BAE6FD"],
        [0.76, "#0072B2"],
        [1.0, "#0C4A6E"],
    ]

    @classmethod
    def _resolve_cfc_sequential_cmap(cls, pal_name: str):
        """Resolve sequential CFC heatmap palette with clinical blue default."""
        if is_colorblind_safe_active():
            if str(pal_name or "Clinical") in ("Clinical", "Turbo", "Jet"):
                return "Cividis"
        if not pal_name or str(pal_name) == "Clinical":
            return cls._CLINICAL_SEQ_CMAP
        return str(pal_name)

    @classmethod
    def _resolve_cfc_bar_cmap(cls, pal_name: str):
        """Resolve Card 1B angular bar tonal palette without rainbow glare."""
        if is_colorblind_safe_active():
            return "Cividis"
        if not pal_name or str(pal_name) in ("Clinical", "Turbo", "Jet"):
            return cls._CLINICAL_BAR_CMAP
        return str(pal_name)

    @classmethod
    def _resolve_cfc_diverging_cmap(cls):
        """Resolve diverging signed AAC palette (Coral–Ice–Clinical Blue)."""
        if is_colorblind_safe_active():
            return cls._CVD_DIV_CMAP
        return cls._CLINICAL_DIV_CMAP

    # Canonical frequency bands for quick-select buttons
    _CANONICAL_LOW_BANDS = [
        ("δ 1-4", [1, 4]),
        ("θ 4-8", [4, 8]),
        ("α 8-13", [8, 13]),
        ("β 13-30", [13, 30]),
    ]
    _CANONICAL_HIGH_BANDS = [
        ("β 13-30", [13, 30]),
        ("γ 30-60", [30, 60]),
        ("γ 60-120", [60, 120]),
    ]

    def display_cfc_settings(self, field_name: str) -> dict:
        """

        Display settings for the time-resolved CFC (Cross-Frequency Coupling)
        analysis
        using a clean 4-column toolbar + Window & Band Presets popover.

        """
        # ── Handle quick-select button clicks (must run BEFORE slider renders)
        lo_key = field_name + "_freq_band_1"
        hi_key = field_name + "_freq_band_2"
        for i, (_, band) in enumerate(self._CANONICAL_LOW_BANDS):
            if st.session_state.get(field_name + f"_lo_btn_{i}"):
                st.session_state[lo_key] = band
        for i, (_, band) in enumerate(self._CANONICAL_HIGH_BANDS):
            if st.session_state.get(field_name + f"_hi_btn_{i}"):
                st.session_state[hi_key] = band

        st.caption(
            "**Cross-Frequency Coupling (CFC):** Quantifies non-linear "
            "interactions between slow driving rhythms and higher-frequency "
            "oscillations across sliding windows."
        )
        col_m, col_lo, col_hi, col_pop = st.columns(
            [2.8, 3.3, 3.3, 2.6], vertical_alignment="bottom"
        )
        with col_m:
            cfc_m_key = field_name + "_cfc_method"
            cur_m_val = st.session_state.get(cfc_m_key)
            if (
                isinstance(cur_m_val, (tuple, list))
                and len(cur_m_val) >= 1
                and cur_m_val[0] == "ppc"
                and tuple(cur_m_val) != ("ppc", "Phase-Phase Coupling (PPC)")
            ):
                st.session_state[cfc_m_key] = (
                    "ppc",
                    "Phase-Phase Coupling (PPC)",
                )
            method_display = st.selectbox(
                "Coupling Method",
                options=[
                    ("pac", "Phase-Amplitude Coupling (PAC)"),
                    ("ppc", "Phase-Phase Coupling (PPC)"),
                    ("aac", "Amplitude-Amplitude Coupling (AAC)"),
                ],
                format_func=lambda x: x[1],
                index=0,
                key=cfc_m_key,
            )
            method = method_display[0]
        with col_lo:
            freq_band_1 = st.slider(
                "Low Frequency Band (Hz)",
                min_value=1,
                max_value=124,
                step=1,
                value=[13, 30],
                key=lo_key,
                help=(
                    "Phase-driving low frequency band (canonical Beta: 13–30 "
                    "Hz)."
                ),
            )
        with col_hi:
            freq_band_2 = st.slider(
                "High Frequency Band (Hz)",
                min_value=1,
                max_value=124,
                step=1,
                value=[60, 120],
                key=hi_key,
                help=(
                    "Modulated high-frequency band (canonical High-Gamma: "
                    "60–120 Hz)."
                ),
            )
        with col_pop:
            curr_win = st.session_state.get(field_name + "_cfc_window_size", 4)
            with self._popover_or_expander(
                f":material/tune: Window ({curr_win}s) & Presets"
            ):
                st.caption("**Quick-Select Canonical Bands**")
                st.markdown("Low-frequency presets:")
                btn_cols = st.columns(len(self._CANONICAL_LOW_BANDS))
                for i, (label, _) in enumerate(self._CANONICAL_LOW_BANDS):
                    with btn_cols[i]:
                        st.button(
                            label,
                            key=field_name + f"_lo_btn_{i}",
                            use_container_width=True,
                        )
                st.markdown("High-frequency presets:")
                btn_cols_hi = st.columns(len(self._CANONICAL_HIGH_BANDS))
                for i, (label, _) in enumerate(self._CANONICAL_HIGH_BANDS):
                    with btn_cols_hi[i]:
                        st.button(
                            label,
                            key=field_name + f"_hi_btn_{i}",
                            use_container_width=True,
                        )
                st.divider()
                window_sec = st.slider(
                    "Sliding Window Size (s)",
                    min_value=1,
                    max_value=20,
                    value=4,
                    step=1,
                    key=field_name + "_cfc_window_size",
                    help=(
                        "4 s captures ~60–100 Beta cycles per window, reducing "
                        "finite-sample phase histogram bias."
                    ),
                )
                step_sec = st.slider(
                    "Window Step Size (s)",
                    min_value=0.05,
                    max_value=2.0,
                    value=0.5,
                    step=0.05,
                    key=field_name + "_cfc_step_size",
                )
                n_bins = st.slider(
                    "Phase Histogram Bins",
                    min_value=6,
                    max_value=36,
                    value=18,
                    step=2,
                    key=field_name + "_cfc_n_bins",
                    help=(
                        "18 bins (20° per bin) is the standard Tort et al. "
                        "(2010) discretization."
                    ),
                )
                interval_val = st.slider(
                    "Temporal Smoothing (windows, 0 = off)",
                    min_value=0,
                    max_value=50,
                    step=1,
                    value=0,
                    key=field_name + "_cfc_smooth_window",
                )

        # ── Validation (non-fatal: never call st.stop() across panels)
        is_valid = True
        if freq_band_1[0] == freq_band_1[1] or freq_band_2[0] == freq_band_2[1]:
            st.error(
                "Frequency band min and max must not be equal for both bands."
            )
            is_valid = False
        elif not (
            freq_band_1[1] < freq_band_2[0] or freq_band_2[1] < freq_band_1[0]
        ):
            st.error(
                "Low Frequency Band and High Frequency Band must not overlap."
            )
            is_valid = False

        return {
            "valid": is_valid,
            "low_freq": freq_band_1,
            "high_freq": freq_band_2,
            "n_bins": n_bins,
            "method": method,
            "window_sec": window_sec,
            "step_sec": step_sec,
            "interval": interval_val,
        }

    def display_2d_pac_settings(self, field_name: str) -> dict:
        """
        Display settings for the 2D Cross-Frequency Coupling Comodulogram
        matrix (PAC, PPC, or AAC) in a compact toolbar + tuning popover.
        """
        st.caption(
            "**Cross-Frequency Coupling (CFC):** Evaluates 2D frequency-pair "
            "comodulograms with circular time-shift surrogate significance "
            "testing."
        )
        c_m, c_ph, c_amp, c_z, c_pop = st.columns(
            [2.8, 2.8, 2.8, 1.8, 2.4], vertical_alignment="bottom"
        )
        with c_m:
            pac2d_m_key = field_name + "_method"
            cur_2d_val = st.session_state.get(pac2d_m_key)
            if (
                isinstance(cur_2d_val, (tuple, list))
                and len(cur_2d_val) >= 1
                and cur_2d_val[0] == "ppc"
                and tuple(cur_2d_val) != ("ppc", "Phase-Phase Coupling (PPC)")
            ):
                st.session_state[pac2d_m_key] = (
                    "ppc",
                    "Phase-Phase Coupling (PPC)",
                )
            method_display = st.selectbox(
                "Coupling Method",
                options=[
                    ("pac", "Phase-Amplitude Coupling (PAC)"),
                    ("ppc", "Phase-Phase Coupling (PPC)"),
                    ("aac", "Amplitude-Amplitude Coupling (AAC)"),
                ],
                format_func=lambda x: x[1],
                index=0,
                key=pac2d_m_key,
            )
            method_val = method_display[0]
        with c_ph:
            phase_range = st.slider(
                "Low Frequency Range (Hz)",
                min_value=1,
                max_value=50,
                value=[13, 35],
                step=1,
                key=field_name + "_phase_range",
                help=(
                    "Low-frequency driving rhythm range (e.g. Alpha/Beta "
                    "13–35 Hz)."
                ),
            )
        with c_amp:
            amp_range = st.slider(
                "High Frequency Range (Hz)",
                min_value=20,
                max_value=124,
                value=[60, 120],
                step=1,
                key=field_name + "_amp_range",
                help=(
                    "High-frequency modulated rhythm range up to 125 Hz "
                    "Nyquist (e.g. Gamma/HFO 60–120 Hz)."
                ),
            )
        with c_z:
            z_score_norm = st.checkbox(
                "Surrogate Z-Score",
                value=True,
                help=(
                    "Compare coupling strength against time-shifted null "
                    "surrogates in standard Z-score units (|Z| ≥ 1.96 "
                    "indicates p < 0.05)."
                ),
                key=field_name + "_z_score_norm",
            )
        with c_pop:
            curr_pstep = st.session_state.get(field_name + "_phase_step", 1.0)
            curr_astep = st.session_state.get(field_name + "_amp_step", 2.0)
            with self._popover_or_expander(
                (
                    ":material/tune: Grid ("
                    f"{curr_pstep}"
                    "×"
                    f"{curr_astep}"
                    " Hz) & Surrogates"
                )
            ):
                phase_step = st.select_slider(
                    "Low-Band Grid Step (Hz)",
                    options=[0.25, 0.5, 1.0, 2.0],
                    value=1.0,
                    key=field_name + "_phase_step",
                    help=(
                        "Frequency step resolution along the low-frequency "
                        "axis."
                    ),
                )
                amp_step = st.select_slider(
                    "High-Band Grid Step (Hz)",
                    options=[0.5, 1.0, 2.0, 4.0],
                    value=2.0,
                    key=field_name + "_amp_step",
                    help=(
                        "Frequency step resolution along the high-frequency "
                        "axis."
                    ),
                )
                n_bins = st.slider(
                    "Phase Histogram Bins",
                    min_value=6,
                    max_value=36,
                    value=18,
                    step=2,
                    key=field_name + "_n_bins",
                    help=(
                        "18 angular bins (20° per bin) across the oscillation "
                        "cycle."
                    ),
                )
                smooth_sigma = st.slider(
                    "2D Display Smoothing",
                    min_value=0.0,
                    max_value=2.0,
                    value=0.8,
                    step=0.1,
                    key=field_name + "_smooth_sigma",
                )
                n_surrogates = st.slider(
                    "Surrogate Permutations",
                    min_value=20,
                    max_value=300,
                    value=100,
                    step=20,
                    key=field_name + "_n_surrogates",
                    disabled=not z_score_norm,
                    help=(
                        "Number of chunk-shuffled surrogate permutations "
                        "used to estimate the chance-level baseline."
                    ),
                )
                pac_cmap_opts = [
                    "Clinical",
                    "YlGnBu",
                    "Viridis",
                    "Cividis",
                    "Plasma",
                    "Inferno",
                    "Turbo",
                ]
                pac_cmap_key = field_name + "_pac_colorscale"
                pac_cmap_idx = resolve_seeded_colorscale_index(
                    pac_cmap_key,
                    pac_cmap_opts,
                    fallback_palette="Clinical",
                )
                colorscale_val = st.selectbox(
                    "Comodulogram Palette",
                    options=pac_cmap_opts,
                    index=pac_cmap_idx,
                    key=pac_cmap_key,
                )

        return {
            "method": method_val,
            "phase_range": phase_range,
            "phase_step": phase_step,
            "amp_range": amp_range,
            "amp_step": amp_step,
            "n_bins": n_bins,
            "z_score_norm": z_score_norm,
            "n_surrogates": n_surrogates,
            "smooth_sigma": smooth_sigma,
            "colorscale": colorscale_val,
        }

    def display_2d_pac_comodulogram(
        self,
        pac_results: dict,
        title_str: str = "Cross Frequency Coupling",
        colorscale: str = "Clinical",
        key_prefix: str = "pac2d",
    ):
        """
        Display 2D Cross-Frequency Coupling Comodulograms (PAC, PPC, or AAC)
        with clinician-friendly KPI cards, stimulation alias markers, and
        2-cycle peak phase coupling profiles.
        """
        if not pac_results:
            del title_str
            st.info("No cross-frequency coupling data available.")
            return
        del title_str

        individual_list = [
            rec
            for rec in pac_results.get("individual", [])
            if rec.get("_lazy_stub")
            or rec.get("_empty_active")
            or (
                rec.get("pac_matrix") is not None
                and rec.get("phase_grid") is not None
                and rec.get("amp_grid") is not None
            )
        ]
        if not individual_list:
            st.info(
                (
                    "No valid contiguous segments (≥ 2.0 s) available to "
                    "compute 2D Cross-Frequency Comodulogram."
                )
            )
            return

        pal = st.session_state.get(
            "brainsense_2d_pac_pac_colorscale", colorscale or "Clinical"
        )

        tab_labels = [
            self._format_channel_tab_label(
                rec.get("key", f"Record-{idx}"),
                rec.get("channel", f"Ch {idx + 1}"),
                rec.get("rec_label", ""),
            )
            for idx, rec in enumerate(individual_list)
        ]

        for idx, tab_ctx, rec in self._iter_channel_containers(
            tab_labels,
            individual_list,
            key_prefix=f"{key_prefix}_pac2d",
        ):
            with tab_ctx:
                if (
                    rec.get("_empty_active")
                    or rec.get("_lazy_stub")
                    or rec.get("pac_matrix") is None
                ):
                    st.info(
                        "No valid contiguous segments (≥ 2.0 s) available to "
                        "compute 2D Cross-Frequency Comodulogram."
                    )
                    continue
                key = rec.get("key", "")
                ch = rec.get("channel", "")
                ch_disp = self._format_channel_display_label(ch)
                method = str(rec.get("method", "pac")).lower()
                method_upper = method.upper()
                p_grid = np.asarray(rec.get("phase_grid"), dtype=float)
                a_grid = np.asarray(rec.get("amp_grid"), dtype=float)
                pac_mat = np.asarray(rec.get("pac_matrix"), dtype=float)
                is_z = bool(rec.get("z_score_norm", False))
                stim_hz = rec.get("stim_hz")
                stim_ma = rec.get("stim_ma")
                max_val = float(
                    rec.get(
                        "max_pac_val", rec.get("max_val", np.nanmax(pac_mat))
                    )
                )
                raw_max_mi = float(rec.get("raw_max_mi", max_val))
                max_pf = float(
                    rec.get("max_phase_freq", rec.get("peak_phase", p_grid[0]))
                )
                max_af = float(
                    rec.get("max_amp_freq", rec.get("peak_amp", a_grid[0]))
                )
                nm_ratio = int(rec.get("peak_nm_ratio", 1))
                pref_deg = float(rec.get("preferred_phase_deg", 0.0))
                clean_dur = float(rec.get("clean_duration_s", 0.0))
                n_segs = int(rec.get("n_segments_used", 1))
                amp_bw = float(rec.get("amp_half_bw_hz", 0.0))
                alias_warnings = rec.get("stim_alias_warnings", []) or []

                # ── 4-Card Clinician KPI Row
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    if is_z:
                        is_sig = abs(max_val) >= 1.96
                        sig_badge = (
                            "Significant (p < 0.05)"
                            if is_sig
                            else "Not significant (p ≥ 0.05)"
                        )
                        if method == "ppc":
                            raw_txt = (
                                f"Phase Locking ({nm_ratio}:1): "
                                f"{raw_max_mi:.3f}"
                            )
                        elif method == "aac":
                            raw_txt = f"Correlation: {raw_max_mi:+.3f}"
                        else:
                            raw_txt = f"Modulation Index: {raw_max_mi:.2e}"
                        z_str = (
                            f"{max_val:+.2f} Z"
                            if method == "aac"
                            else f"{max_val:.2f} Z"
                        )
                        st.metric(
                            "Peak Coupling (Z-Score)",
                            z_str,
                            delta=f"{raw_txt} · {sig_badge}",
                            delta_color="normal" if is_sig else "off",
                        )
                    elif method == "ppc":
                        st.metric(
                            "Peak Phase-Locking Strength",
                            f"{max_val:.3f}",
                            delta=f"{nm_ratio}:1 harmonic lock",
                            delta_color="off",
                        )
                    elif method == "aac":
                        st.metric(
                            "Peak Envelope Correlation",
                            f"{max_val:+.3f}",
                            delta=f"{clean_dur:.1f}s clean ({n_segs} seg)",
                            delta_color="off",
                        )
                    else:
                        st.metric(
                            "Peak Modulation Index",
                            f"{max_val:.3e}",
                            delta=f"{clean_dur:.1f}s clean ({n_segs} seg)",
                            delta_color="off",
                        )
                with k2:
                    if method == "ppc":
                        k2_lbl = "Low-Band Phase Frequency"
                        k2_sub = f"{nm_ratio}:1 Harmonic Driver"
                    elif method == "aac":
                        k2_lbl = "Low-Band Envelope Frequency"
                        k2_sub = "Slow Envelope Rhythm"
                    else:
                        k2_lbl = "Phase-Driving Frequency"
                        k2_sub = "Driving Rhythm (±1.5 Hz)"
                    st.metric(
                        k2_lbl,
                        f"{max_pf:.1f} Hz",
                        delta=k2_sub,
                        delta_color="off",
                    )
                with k3:
                    if method == "ppc":
                        k3_lbl = "Coupled High Frequency"
                        k3_sub = f"Phase-Locked ({nm_ratio}:1 Ratio)"
                    elif method == "aac":
                        k3_lbl = "High-Band Envelope Frequency"
                        k3_sub = "Co-Modulated Rhythm"
                    else:
                        k3_lbl = "Modulated Amplitude Frequency"
                        k3_sub = (
                            f"Envelope Passband (±{amp_bw:.0f} Hz)"
                            if amp_bw > 0
                            else "Adaptive Passband"
                        )
                    st.metric(
                        k3_lbl,
                        f"{max_af:.1f} Hz",
                        delta=k3_sub,
                        delta_color="off",
                    )
                with k4:
                    if method == "aac":
                        if raw_max_mi > 0.02:
                            pol_val = "Positive"
                            pol_sub = "Co-fluctuating envelopes"
                        elif raw_max_mi < -0.02:
                            pol_val = "Inverse"
                            pol_sub = "Reciprocal envelope shift"
                        else:
                            pol_val = "Neutral"
                            pol_sub = "Weak envelope covariance"
                        st.metric(
                            "Co-Modulation Polarity",
                            pol_val,
                            delta=pol_sub,
                            delta_color="off",
                        )
                    elif method == "ppc":
                        st.metric(
                            "Preferred Phase Lag Δφ",
                            f"{pref_deg:+.0f}°",
                            delta=f"Mean {nm_ratio}:1 phase offset",
                            delta_color="off",
                        )
                    else:
                        phase_regime = (
                            "Peak / Trough"
                            if abs(pref_deg) < 45 or abs(pref_deg) > 135
                            else (
                                "Rising"
                                if -135 <= pref_deg <= -45
                                else "Falling"
                            )
                        )
                        st.metric(
                            "Preferred Coupling Phase",
                            f"{pref_deg:+.0f}°",
                            delta=f"{phase_regime} cycle phase",
                            delta_color="off",
                        )

                # ── Stimulation & Aliasing Metadata Bar
                stim_parts = []
                if stim_hz is not None and stim_hz > 0:
                    stim_parts.append(f"{stim_hz:.0f} Hz")
                if stim_ma is not None and stim_ma > 0:
                    stim_parts.append(f"{stim_ma:.1f} mA")
                stim_badge = (
                    " · ".join(stim_parts) if stim_parts else "DBS-OFF / 0 mA"
                )
                meta_line = (
                    "**Session:** `"
                    f"{key}"
                    "` · **Channel:** `"
                    f"{ch_disp}"
                    "` · **DBS:** `"
                    f"{stim_badge}"
                    "` · **Analyzed:** `"
                    f"{clean_dur:.1f}"
                    " s` across `"
                    f"{n_segs}"
                    "` gap-free segment(s)"
                )
                if alias_warnings:
                    alias_strs = [
                        w.get("label", str(w))
                        if isinstance(w, dict)
                        else str(w)
                        for w in alias_warnings
                    ]
                    meta_line += (
                        (
                            " · :orange[**:material/warning: Stimulation / "
                            "Alias Line in High Band:** "
                        )
                        + "; ".join(alias_strs)
                        + "]"
                    )
                st.caption(meta_line)

                # ── Side-by-Side 2D Comodulogram & Peak Phase Histogram
                col_mat, col_hist = st.columns(
                    [6.5, 5.5], vertical_alignment="top"
                )
                if is_z:
                    z_title = "Coupling Z-Score"
                elif method == "ppc":
                    z_title = "Phase Locking (0–1)"
                elif method == "aac":
                    z_title = "Envelope Correlation"
                else:
                    z_title = "Modulation Index"

                if method == "aac":
                    x_axis_lbl = "Low-Band Amplitude Frequency (Hz)"
                    y_axis_lbl = "High-Band Amplitude Frequency (Hz)"
                elif method == "ppc":
                    x_axis_lbl = "Low-Band Phase Frequency (Hz)"
                    y_axis_lbl = "High-Band Phase Frequency (Hz)"
                else:
                    x_axis_lbl = "Phase-Driving Frequency (Hz)"
                    y_axis_lbl = "Modulated Amplitude Frequency (Hz)"

                is_light_pal = method == "aac" or str(pal) in (
                    "Clinical",
                    "YlGnBu",
                )
                mat_cmap = (
                    self._resolve_cfc_diverging_cmap()
                    if method == "aac"
                    else self._resolve_cfc_sequential_cmap(pal)
                )
                hm_kwargs = {"zmid": 0.0} if method == "aac" else {}

                x_hov_lbl = x_axis_lbl.replace(" (Hz)", "")
                y_hov_lbl = y_axis_lbl.replace(" (Hz)", "")
                with col_mat:
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=pac_mat.tolist(),
                            x=p_grid.tolist(),
                            y=a_grid.tolist(),
                            colorscale=mat_cmap,
                            zsmooth="best",
                            colorbar=dict(
                                title=z_title, len=0.88, thickness=12
                            ),
                            hovertemplate=(
                                f"{x_hov_lbl}: %{{x:.1f}} Hz<br>"
                                f"{y_hov_lbl}: %{{y:.1f}} Hz<br>"
                                + z_title
                                + ": %{z:.3f}<extra></extra>"
                            ),
                            **hm_kwargs,
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[max_pf],
                            y=[max_af],
                            mode="markers",
                            marker=dict(
                                symbol="circle-open",
                                size=13,
                                color="#FFFFFF",
                                line=dict(color="#0F172A", width=2.4),
                            ),
                            name=f"Peak {method_upper}",
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    in_range_refs: list[tuple[float, str]] = []
                    if stim_hz is not None and stim_hz > 0:
                        for ref_f, ref_lbl in [
                            (stim_hz, f"Stim Rate ({stim_hz:.0f} Hz)"),
                            (
                                stim_hz / 2.0,
                                f"Half Stim Rate ({stim_hz / 2.0:.1f} Hz)",
                            ),
                            (
                                abs(stim_hz - 250.0),
                                (
                                    "Folded Stim Alias ("
                                    f"{abs(stim_hz - 250.0):.1f} Hz)"
                                ),
                            ),
                        ]:
                            if float(a_grid[0]) <= ref_f <= float(a_grid[-1]):
                                in_range_refs.append((ref_f, ref_lbl))

                    p_lo_f, p_hi_f = float(p_grid[0]), float(p_grid[-1])
                    a_lo_f, a_hi_f = float(a_grid[0]), float(a_grid[-1])
                    x_frac = (max_pf - p_lo_f) / max(p_hi_f - p_lo_f, 1e-6)
                    y_frac = (max_af - a_lo_f) / max(a_hi_f - a_lo_f, 1e-6)
                    pk_ax = (
                        28 if x_frac < 0.24 else (-28 if x_frac > 0.72 else 0)
                    )
                    pk_ay = 26 if y_frac > 0.78 else -26
                    fig.add_annotation(
                        x=max_pf,
                        y=max_af,
                        text=f"Peak ({max_pf:.1f}, {max_af:.1f} Hz)",
                        showarrow=True,
                        arrowhead=0,
                        arrowwidth=1.2,
                        arrowcolor=(
                            "rgba(15, 23, 42, 0.55)"
                            if is_light_pal
                            else "rgba(255, 255, 255, 0.75)"
                        ),
                        ax=pk_ax,
                        ay=pk_ay,
                        font=dict(
                            color="#0F172A" if is_light_pal else "#FFFFFF",
                            size=10.5,
                            family="Inter, sans-serif",
                        ),
                        bgcolor=(
                            "rgba(255, 255, 255, 0.90)"
                            if is_light_pal
                            else "rgba(15, 23, 42, 0.68)"
                        ),
                        bordercolor=(
                            "rgba(148, 163, 184, 0.55)"
                            if is_light_pal
                            else "rgba(255, 255, 255, 0.35)"
                        ),
                        borderpad=2,
                    )
                    if in_range_refs:
                        ref_line_col = (
                            "rgba(15, 23, 42, 0.52)"
                            if is_light_pal
                            else "rgba(255, 255, 255, 0.78)"
                        )
                        ref_txt_col = "#1E293B" if is_light_pal else "#FFFFFF"
                        ref_bg_col = (
                            "rgba(255, 255, 255, 0.86)"
                            if is_light_pal
                            else "rgba(15, 23, 42, 0.58)"
                        )
                        for ref_f, ref_lbl in in_range_refs:
                            ref_y_frac = (ref_f - a_lo_f) / max(
                                a_hi_f - a_lo_f, 1e-6
                            )
                            ref_side = (
                                "left"
                                if (
                                    x_frac > 0.55
                                    and abs(ref_f - max_af)
                                    <= 0.18 * (a_hi_f - a_lo_f)
                                )
                                else "right"
                            )
                            ref_vpos = "top" if ref_y_frac < 0.85 else "bottom"
                            if ref_y_frac < 0.12 and abs(
                                ref_f - max_af
                            ) <= 0.12 * (a_hi_f - a_lo_f):
                                ref_vpos = "bottom"
                            fig.add_hline(
                                y=ref_f,
                                line_dash="dot",
                                line_color=ref_line_col,
                                line_width=1.3,
                                annotation_text=ref_lbl,
                                annotation_position=f"{ref_vpos} {ref_side}",
                                annotation_font=dict(
                                    color=ref_txt_col, size=10
                                ),
                                annotation_bgcolor=ref_bg_col,
                            )

                    method_full_map = {
                        "pac": "Phase-Amplitude Coupling",
                        "ppc": "Phase-Phase Coupling",
                        "aac": "Amplitude-Amplitude Coupling",
                    }
                    method_full = method_full_map.get(
                        method, "Cross-Frequency Coupling"
                    )
                    fig.update_layout(
                        title=dict(
                            text=(
                                f"<b>1A. 2D {method_full} Comodulogram</b> · "
                                f"{ch_disp} ({stim_badge})"
                            ),
                            font=dict(size=13),
                        ),
                        xaxis_title=x_axis_lbl,
                        yaxis_title=y_axis_lbl,
                        height=420,
                        margin=dict(l=52, r=24, t=48, b=46),
                        template="plotly_white",
                    )
                    self._render_and_capture_plotly(
                        fig,
                        width="stretch",
                        key=(
                            f"{key_prefix}_pac_2d_mat_{idx}_{ch}_{key}_{method}"
                        ),
                    )

                with col_hist:
                    phase_dist = rec.get("peak_phase_dist")
                    phase_centers = rec.get("phase_centers_deg")
                    if phase_dist is not None and phase_centers is not None:
                        p_dist = np.asarray(phase_dist, dtype=float)
                        p_deg = np.asarray(phase_centers, dtype=float)
                        n_b = len(p_dist)
                        fig_p = go.Figure()

                        if method == "aac":
                            pct_raw = rec.get("amp_pct_centers")
                            pct_x = (
                                np.asarray(pct_raw, dtype=float)
                                if pct_raw is not None and len(pct_raw) == n_b
                                else np.linspace(
                                    100.0 / (2.0 * max(n_b, 1)),
                                    100.0 - 100.0 / (2.0 * max(n_b, 1)),
                                    n_b,
                                )
                            )
                            pos_col = (
                                "#0072B2"
                                if is_colorblind_safe_active()
                                else "#1A73E8"
                            )
                            neg_col = (
                                "#D55E00"
                                if is_colorblind_safe_active()
                                else "#EA580C"
                            )
                            bar_cols = [
                                pos_col if v >= 0.0 else neg_col for v in p_dist
                            ]
                            hist_y_lbl = "High-Band Amplitude (Z-Score)"
                            fig_p.add_trace(
                                go.Bar(
                                    x=pct_x.tolist(),
                                    y=p_dist.tolist(),
                                    width=(100.0 / max(n_b, 1)) * 0.82,
                                    marker=dict(
                                        color=bar_cols,
                                        opacity=0.88,
                                        line=dict(
                                            color="rgba(15, 23, 42, 0.16)",
                                            width=0.6,
                                        ),
                                    ),
                                    name=hist_y_lbl,
                                    hovertemplate=(
                                        "Low-Band Percentile: %{x:.0f}%<br>"
                                        "High-Band Amplitude: "
                                        "%{y:+.3f} Z<extra></extra>"
                                    ),
                                )
                            )
                            fig_p.add_hline(
                                y=0.0,
                                line_dash="dash",
                                line_color="#64748B",
                                line_width=1.3,
                            )
                            if n_b >= 2 and np.any(np.isfinite(p_dist)):
                                slope_fit, intercept_fit = np.polyfit(
                                    pct_x, np.nan_to_num(p_dist, nan=0.0), 1
                                )
                                trend_y = slope_fit * pct_x + intercept_fit
                                fig_p.add_trace(
                                    go.Scatter(
                                        x=pct_x.tolist(),
                                        y=trend_y.tolist(),
                                        mode="lines",
                                        line=dict(
                                            color="#0F172A",
                                            width=2.0,
                                            dash="dot",
                                        ),
                                        name="Linear Co-Modulation Trend",
                                        hoverinfo="skip",
                                    )
                                )
                            y_min_v = float(np.min(p_dist))
                            y_max_v = float(np.max(p_dist))
                            y_span = max(y_max_v - y_min_v, 0.25)
                            y_lo = min(-0.15, y_min_v - 0.30 * y_span)
                            y_hi = max(0.15, y_max_v + 0.35 * y_span)
                            fig_p.update_layout(
                                title=dict(
                                    text=(
                                        "<b>1B. Envelope Co-Modulation "
                                        "Profile at Peak</b> "
                                        f"({max_pf:.1f} → {max_af:.1f} Hz)"
                                    ),
                                    font=dict(size=13),
                                ),
                                xaxis=dict(
                                    title="Low-Band Amplitude Percentile (%)",
                                    range=[0, 100],
                                    tickmode="array",
                                    tickvals=[0, 25, 50, 75, 100],
                                    ticktext=[
                                        "0%",
                                        "25%",
                                        "50%",
                                        "75%",
                                        "100%",
                                    ],
                                ),
                                yaxis=dict(
                                    title=hist_y_lbl,
                                    range=[y_lo, y_hi],
                                ),
                                height=420,
                                margin=dict(l=56, r=20, t=48, b=46),
                                template="plotly_white",
                                showlegend=False,
                            )
                        else:
                            uniform_lvl = 1.0 / max(n_b, 1)
                            deg_2cyc = np.concatenate([p_deg, p_deg + 360.0])
                            dist_2cyc = np.concatenate([p_dist, p_dist])
                            bar_cmap = self._resolve_cfc_bar_cmap(pal)
                            if method == "ppc":
                                hist_y_lbl = "Phase-Locking Share"
                                card1b_title = (
                                    "<b>1B. Phase-Locking Lag Profile at "
                                    f"Peak</b> ({max_pf:.1f} → "
                                    f"{max_af:.1f} Hz · {nm_ratio}:1)"
                                )
                                hist_x_lbl = (
                                    "Cross-Frequency Phase Lag Δφ (°) "
                                    "[2 Cycles Shown]"
                                )
                                hov_x_lbl = "Phase Lag Δφ"
                                pk_lbl = f"Peak Δφ: {pref_deg:+.0f}°"
                            else:
                                hist_y_lbl = "Relative Amplitude Share"
                                card1b_title = (
                                    "<b>1B. Phase–Amplitude Profile at "
                                    f"Peak</b> ({max_pf:.1f} → "
                                    f"{max_af:.1f} Hz)"
                                )
                                hist_x_lbl = (
                                    "Driving Rhythm Phase (°) [2 Cycles Shown]"
                                )
                                hov_x_lbl = "Driving Phase"
                                pk_lbl = f"Peak: {pref_deg:+.0f}°"

                            fig_p.add_trace(
                                go.Bar(
                                    x=deg_2cyc.tolist(),
                                    y=dist_2cyc.tolist(),
                                    width=(360.0 / max(n_b, 1)) * 0.86,
                                    marker=dict(
                                        color=dist_2cyc.tolist(),
                                        colorscale=bar_cmap,
                                        showscale=False,
                                        line=dict(
                                            color="rgba(30, 64, 175, 0.20)",
                                            width=0.6,
                                        ),
                                    ),
                                    name=hist_y_lbl,
                                    hovertemplate=(
                                        f"{hov_x_lbl}: %{{x:.0f}}°<br>"
                                        f"{hist_y_lbl}: "
                                        "%{y:.4f}<extra></extra>"
                                    ),
                                )
                            )
                            fig_p.add_hline(
                                y=uniform_lvl,
                                line_dash="dash",
                                line_color="#64748B",
                                line_width=1.4,
                                annotation_text=(
                                    f"Even Share ({uniform_lvl:.3f})"
                                ),
                                annotation_position="top right",
                                annotation_font=dict(size=10, color="#334155"),
                                annotation_bgcolor="rgba(255, 255, 255, 0.88)",
                                annotation_bordercolor=(
                                    "rgba(148, 163, 184, 0.45)"
                                ),
                                annotation_borderpad=2,
                            )
                            if method == "pac":
                                cos_wave = uniform_lvl * (
                                    1.0 + 0.22 * np.cos(np.deg2rad(deg_2cyc))
                                )
                                fig_p.add_trace(
                                    go.Scatter(
                                        x=deg_2cyc.tolist(),
                                        y=cos_wave.tolist(),
                                        mode="lines",
                                        line=dict(
                                            color="rgba(11, 87, 208, 0.45)",
                                            width=1.5,
                                            dash="dot",
                                        ),
                                        name="Cycle Wave Reference",
                                        hoverinfo="skip",
                                    )
                                )
                            pk_col = (
                                "#009E73"
                                if is_colorblind_safe_active()
                                else "#0F766E"
                            )
                            fig_p.add_vline(
                                x=pref_deg,
                                line_dash="solid",
                                line_color=pk_col,
                                line_width=1.9,
                                annotation_text=pk_lbl,
                                annotation_position="top left",
                                annotation_font=dict(size=11, color=pk_col),
                                annotation_bgcolor="rgba(255, 255, 255, 0.88)",
                                annotation_borderpad=2,
                            )
                            y_min_v = float(np.min(dist_2cyc))
                            y_max_v = float(np.max(dist_2cyc))
                            y_span = max(y_max_v - y_min_v, 0.02)
                            y_lo = max(0.0, y_min_v - 0.35 * y_span)
                            y_hi = y_max_v + 0.45 * y_span
                            fig_p.update_layout(
                                title=dict(
                                    text=card1b_title,
                                    font=dict(size=13),
                                ),
                                xaxis=dict(
                                    title=hist_x_lbl,
                                    tickmode="array",
                                    tickvals=[
                                        -180,
                                        -90,
                                        0,
                                        90,
                                        180,
                                        270,
                                        360,
                                        450,
                                        540,
                                    ],
                                    ticktext=[
                                        "-180°",
                                        "-90°",
                                        "0°",
                                        "+90°",
                                        "+180°",
                                        "+270°",
                                        "+360°",
                                        "+450°",
                                        "+540°",
                                    ],
                                ),
                                yaxis=dict(
                                    title=hist_y_lbl,
                                    range=[y_lo, y_hi],
                                ),
                                height=420,
                                margin=dict(l=56, r=20, t=48, b=46),
                                template="plotly_white",
                                showlegend=False,
                            )
                        self._render_and_capture_plotly(
                            fig_p,
                            width="stretch",
                            key=(
                                f"{key_prefix}_pac_2d_hist_{idx}_{ch}_{key}_"
                                f"{method}"
                            ),
                        )

        # ── 2. Collapsible Session-Averaged Comodulogram Section
        if len(individual_list) >= 2:
            grp_m_code = (
                str(individual_list[0].get("method", "pac")).strip().lower()
            )
            grp_full_map = {
                "pac": "Phase-Amplitude Coupling",
                "ppc": "Phase-Phase Coupling",
                "aac": "Amplitude-Amplitude Coupling",
            }
            grp_method_full = grp_full_map.get(
                grp_m_code, "Cross-Frequency Coupling"
            )
            with st.expander(
                (
                    ":material/functions: Multi-Session "
                    f"{grp_method_full} Comodulogram Averaging"
                ),
                expanded=False,
            ):
                table_rows = []
                for idx, rec in enumerate(individual_list):
                    key = rec.get("key", f"Session {idx + 1}")
                    ch = rec.get("channel", "")
                    stim_hz = rec.get("stim_hz")
                    stim_ma = rec.get("stim_ma")
                    stim_parts = []
                    if stim_hz is not None and stim_hz > 0:
                        stim_parts.append(f"{stim_hz:.0f} Hz")
                    if stim_ma is not None and stim_ma > 0:
                        stim_parts.append(f"{stim_ma:.1f} mA")
                    stim_str = (
                        " · ".join(stim_parts)
                        if stim_parts
                        else "DBS-OFF Survey"
                    )

                    table_rows.append(
                        {
                            "Include in Average?": False,
                            "Session / Timestamp": key,
                            "Contact Channel": ch,
                            "DBS Settings": tr_text(stim_str),
                            "Peak Coupling": (
                                tr_text("Select to compute")
                                if rec.get("pac_matrix") is None
                                else f"{float(rec.get('max_pac_val', 0.0)):.2f}"
                            ),
                        }
                    )

                avg_df = pd.DataFrame(table_rows)
                st.caption(
                    (
                        "Select 2 or more sessions recorded on the same "
                        "contact channel to compute an ensemble-averaged "
                        "comodulogram."
                    )
                )

                edited_df = st.data_editor(
                    avg_df,
                    column_config={
                        "Include in Average?": st.column_config.CheckboxColumn(
                            "Include in Average?",
                            help=(
                                "Check to include this session in the "
                                "multi-session average."
                            ),
                            default=False,
                        ),
                        "Session / Timestamp": st.column_config.TextColumn(
                            "Session / Timestamp", disabled=True
                        ),
                        "Contact Channel": st.column_config.TextColumn(
                            "Contact Channel", disabled=True
                        ),
                        "DBS Settings": st.column_config.TextColumn(
                            "DBS Settings", disabled=True
                        ),
                        "Peak Coupling": st.column_config.TextColumn(
                            "Peak Coupling", disabled=True
                        ),
                    },
                    disabled=[
                        "Session / Timestamp",
                        "Contact Channel",
                        "DBS Settings",
                        "Peak Coupling",
                    ],
                    hide_index=True,
                    height=180,
                    width="stretch",
                    key=f"{key_prefix}_pac_avg_session_table",
                )

                selected_indices = edited_df.index[
                    edited_df["Include in Average?"].astype(bool)
                ].tolist()
                selected_recs = [individual_list[i] for i in selected_indices]

                if selected_recs:

                    def _get_base_contact(ch_str):
                        return (
                            ch_str.split(" - ", 1)[1].strip()
                            if " - " in ch_str
                            else ch_str.strip()
                        )

                    contact_groups = defaultdict(list)
                    for r in selected_recs:
                        if r.get("pac_matrix") is None:
                            continue
                        base_ch = _get_base_contact(r.get("channel", ""))
                        contact_groups[base_ch].append(r)

                    valid_avg_groups = {
                        ch: recs
                        for ch, recs in contact_groups.items()
                        if len(recs) >= 2
                    }
                    single_session_contacts = [
                        ch
                        for ch, recs in contact_groups.items()
                        if len(recs) < 2
                    ]

                    if not valid_avg_groups:
                        st.info(
                            (
                                "Select at least 2 sessions sharing the same "
                                "contact channel to compute an average."
                            )
                        )
                    else:
                        avg_figs = []
                        for ch_name, rec_list in valid_avg_groups.items():
                            mats = [r["pac_matrix"] for r in rec_list]
                            avg_mat = np.mean(mats, axis=0)
                            n_sess = len(rec_list)
                            p_grid = rec_list[0]["phase_grid"]
                            a_grid = rec_list[0]["amp_grid"]
                            is_z = rec_list[0].get("z_score_norm", False)
                            m_grp = str(rec_list[0].get("method", "pac"))
                            z_title = (
                                "Coupling Z-Score"
                                if is_z
                                else "Coupling Strength"
                            )
                            avg_cmap = (
                                self._resolve_cfc_diverging_cmap()
                                if m_grp == "aac"
                                else self._resolve_cfc_sequential_cmap(pal)
                            )
                            avg_kw = {"zmid": 0.0} if m_grp == "aac" else {}
                            if m_grp == "aac":
                                avg_x_lbl = "Low-Band Amplitude Frequency (Hz)"
                                avg_y_lbl = "High-Band Amplitude Frequency (Hz)"
                            elif m_grp == "ppc":
                                avg_x_lbl = "Low-Band Phase Frequency (Hz)"
                                avg_y_lbl = "High-Band Phase Frequency (Hz)"
                            else:
                                avg_x_lbl = "Phase-Driving Frequency (Hz)"
                                avg_y_lbl = "Modulated Amplitude Frequency (Hz)"

                            fig = go.Figure(
                                data=go.Heatmap(
                                    z=avg_mat.tolist(),
                                    x=p_grid.tolist(),
                                    y=a_grid.tolist(),
                                    colorscale=avg_cmap,
                                    zsmooth="best",
                                    colorbar=dict(
                                        title=z_title, len=0.85, thickness=12
                                    ),
                                    hovertemplate=(
                                        f"{avg_x_lbl}: %{{x:.1f}} Hz<br>"
                                        f"{avg_y_lbl}: %{{y:.1f}} Hz<br>"
                                    )
                                    + z_title
                                    + ": %{z:.4f}<extra></extra>",
                                    **avg_kw,
                                )
                            )
                            fig.update_layout(
                                title=dict(
                                    text=(
                                        "<b>Multi-Session Average (N="
                                        f"{n_sess}"
                                        ")</b> · "
                                        f"{ch_name}"
                                    ),
                                    font=dict(size=13),
                                ),
                                xaxis_title=avg_x_lbl,
                                yaxis_title=avg_y_lbl,
                                height=400,
                                margin=dict(l=48, r=24, t=48, b=42),
                                template="plotly_white",
                            )
                            avg_figs.append(fig)

                        for row_start in range(0, len(avg_figs), 2):
                            row_figs = avg_figs[row_start : row_start + 2]
                            cols = st.columns(len(row_figs))
                            for c_idx, (col, fig) in enumerate(
                                zip(cols, row_figs)
                            ):
                                with col:
                                    self._render_and_capture_plotly(
                                        fig,
                                        width="stretch",
                                        key=(
                                            f"{key_prefix}"
                                            "_pac_2d_avg_"
                                            f"{row_start}"
                                            "_"
                                            f"{c_idx}"
                                        ),
                                    )

                        if single_session_contacts:
                            st.caption(
                                (
                                    "Note: Contact(s) `"
                                    f"{single_session_contacts}"
                                    "` have only 1 session selected (≥ 2 "
                                    "required)."
                                )
                            )

    def display_cfc_heatmap(
        self,
        cfc_data,
        title_str="Time-Resolved Cross-Frequency Coupling",
        key_prefix: str = "cfc",
    ):
        """
        Plot synchronized 2-row time-resolved Cross-Frequency Coupling (CFC)
        diagnostics for PAC, PPC, and AAC:
          - Row 1: Dynamic Phase–Time Coupling Heatmap across Low-Frequency
            Phase Bins (-180° to +180°) with preferred coupling phase overlay.
          - Row 2: Time-resolved coupling strength trajectory (Modulation
            Index for PAC, Phase-Locking Strength for PPC, or Envelope
            Correlation for AAC).
        """
        if not cfc_data:
            st.info(
                (
                    "No time-resolved CFC data available for the selected "
                    "window size."
                )
            )
            return

        valid_records = [
            r
            for r in cfc_data
            if r.get("_lazy_stub")
            or r.get("_empty_active")
            or (r.get("cfc") is not None and r.get("t") is not None)
        ]
        if not valid_records:
            st.info(
                (
                    "Recording duration is shorter than the selected sliding "
                    "window size."
                )
            )
            return

        tab_labels = [
            self._format_channel_tab_label(
                rec.get("key", f"Record-{idx}"),
                rec.get("channel", f"Ch {idx + 1}"),
                rec.get("rec_label", ""),
            )
            for idx, rec in enumerate(valid_records)
        ]

        for idx, tab_ctx, record in self._iter_channel_containers(
            tab_labels,
            valid_records,
            key_prefix=f"{key_prefix}_cfc1d",
        ):
            with tab_ctx:
                if (
                    record.get("_empty_active")
                    or record.get("_lazy_stub")
                    or record.get("cfc") is None
                ):
                    st.info(
                        "Recording duration is shorter than the selected "
                        "sliding window size."
                    )
                    continue
                key = record.get("key", "")
                channel = record.get("channel", "")
                ch_disp = self._format_channel_display_label(channel)
                low_freq = record.get("low_freq", (13, 30))
                high_freq = record.get("high_freq", (60, 120))
                t = np.asarray(record.get("t"), dtype=float)
                cfc = np.asarray(record.get("cfc"), dtype=float)
                method = str(record.get("method", "pac")).lower()
                smooth_str = record.get("smooth_str", "")
                stim_hz = record.get("stim_hz")
                stim_ma = record.get("stim_ma")
                coupling_trace = record.get("coupling_trace")
                pref_phase_deg = record.get("preferred_phase_deg")
                phase_centers = record.get("phase_centers_deg")
                gap_windows = record.get("gap_windows", []) or []
                seams_sec = record.get("concatenated_seams_sec", []) or []
                nm_ratio = int(record.get("nm_ratio", 1))

                if coupling_trace is not None:
                    c_trace = np.asarray(coupling_trace, dtype=float)
                elif cfc.ndim == 1:
                    c_trace = cfc
                else:
                    c_trace = np.nanmean(cfc, axis=1)

                valid_vals = c_trace[np.isfinite(c_trace)]
                mean_c = (
                    float(np.mean(valid_vals))
                    if valid_vals.size > 0
                    else np.nan
                )
                if valid_vals.size > 0:
                    peak_idx = (
                        int(np.nanargmax(np.abs(c_trace)))
                        if method == "aac"
                        else int(np.nanargmax(c_trace))
                    )
                    max_c = float(c_trace[peak_idx])
                    max_t = float(t[peak_idx])
                else:
                    max_c = np.nan
                    max_t = np.nan

                method_meta = {
                    "pac": (
                        "Mean Modulation Index",
                        f"{mean_c:.3e}" if np.isfinite(mean_c) else "—",
                        f"{max_c:.3e}" if np.isfinite(max_c) else "—",
                    ),
                    "ppc": (
                        "Mean Phase-Locking Strength",
                        f"{mean_c:.3f}" if np.isfinite(mean_c) else "—",
                        f"{max_c:.3f}" if np.isfinite(max_c) else "—",
                    ),
                    "aac": (
                        "Mean Envelope Correlation",
                        f"{mean_c:+.3f}" if np.isfinite(mean_c) else "—",
                        f"{max_c:+.3f}" if np.isfinite(max_c) else "—",
                    ),
                }
                kpi_mean_lbl, mean_str, max_str = method_meta.get(
                    method, ("Mean Coupling", f"{mean_c:.3f}", f"{max_c:.3f}")
                )

                # ── 4-Card KPI Summary Row
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.metric(
                        kpi_mean_lbl,
                        mean_str,
                        delta=f"{len(valid_vals)} valid windows",
                        delta_color="off",
                    )
                with k2:
                    st.metric(
                        "Peak Coupling",
                        max_str,
                        delta=f"at t = {max_t:.1f} s"
                        if np.isfinite(max_t)
                        else None,
                        delta_color="off",
                    )
                with k3:
                    st.metric(
                        "Coupled Frequency Bands",
                        (
                            f"{low_freq[0]}"
                            "–"
                            f"{low_freq[1]}"
                            " → "
                            f"{high_freq[0]}"
                            "–"
                            f"{high_freq[1]}"
                            " Hz"
                        ),
                        delta=method.upper(),
                        delta_color="off",
                    )
                with k4:
                    if method == "pac" and pref_phase_deg is not None:
                        p_arr = np.asarray(pref_phase_deg, dtype=float)
                        valid_p = p_arr[np.isfinite(p_arr)]
                        if valid_p.size > 0:
                            mean_angle = float(
                                np.rad2deg(
                                    np.angle(
                                        np.mean(
                                            np.exp(1j * np.deg2rad(valid_p))
                                        )
                                    )
                                )
                            )
                            r_stab = float(
                                np.abs(
                                    np.mean(np.exp(1j * np.deg2rad(valid_p)))
                                )
                            )
                            st.metric(
                                "Mean Preferred Phase",
                                f"{mean_angle:+.0f}°",
                                delta=f"Phase consistency: {r_stab:.2f}",
                                delta_color="off",
                            )
                        else:
                            st.metric("Mean Preferred Phase", "—")
                    elif method == "ppc":
                        st.metric(
                            "Harmonic Lock Ratio",
                            f"{nm_ratio}:1",
                            delta="Cross-frequency phase lock",
                            delta_color="off",
                        )
                    else:
                        min_c = (
                            float(np.min(valid_vals))
                            if valid_vals.size > 0
                            else np.nan
                        )
                        st.metric(
                            "Min Envelope Correlation",
                            f"{min_c:+.3f}" if np.isfinite(min_c) else "—",
                            delta="Amplitude co-modulation",
                            delta_color="off",
                        )

                stim_parts = []
                if stim_hz is not None and stim_hz > 0:
                    stim_parts.append(f"{stim_hz:.0f} Hz DBS")
                if stim_ma is not None and stim_ma > 0:
                    stim_parts.append(f"{stim_ma:.1f} mA")
                stim_str = " · " + " / ".join(stim_parts) if stim_parts else ""

                if cfc.ndim == 2:
                    n_cols_cfc = cfc.shape[1]
                    y_phase = (
                        np.asarray(phase_centers, dtype=float)
                        if phase_centers is not None
                        and len(phase_centers) == n_cols_cfc
                        else np.linspace(-170.0, 170.0, n_cols_cfc)
                    )
                    amp_pct_raw = record.get("amp_pct_centers")
                    y_amp_pct = (
                        np.asarray(amp_pct_raw, dtype=float)
                        if amp_pct_raw is not None
                        and len(amp_pct_raw) == n_cols_cfc
                        else np.linspace(
                            100.0 / (2.0 * max(n_cols_cfc, 1)),
                            100.0 - 100.0 / (2.0 * max(n_cols_cfc, 1)),
                            n_cols_cfc,
                        )
                    )
                    tr_pal = st.session_state.get(
                        "brainsense_2d_pac_pac_colorscale", "Clinical"
                    )
                    is_light_tr = str(tr_pal) in ("Clinical", "YlGnBu")
                    if method == "ppc":
                        row1_title = (
                            f"<b>Phase–Phase Locking Heatmap ({nm_ratio}:1)"
                            f"</b> · {low_freq[0]}–{low_freq[1]} Hz Driving "
                            f"{high_freq[0]}–{high_freq[1]} Hz Phase"
                            f"{smooth_str}"
                        )
                        row2_title = (
                            "<b>Time-Resolved Phase-Locking Strength "
                            f"({nm_ratio}:1)</b> · {ch_disp}{stim_str}"
                        )
                        cbar_lbl = "Locking Share"
                        row1_y_lbl = "Phase Lag Δφ (°)"
                        row2_y_lbl = "Phase Locking (0–1)"
                        y_grid_tr = y_phase
                        row1_ticks = [-180, -90, 0, 90, 180]
                        row1_ticktext = [
                            "-180°",
                            "-90°",
                            "0°",
                            "+90°",
                            "+180°",
                        ]
                        hm_cmap = self._resolve_cfc_sequential_cmap(tr_pal)
                        hm_extra = {}
                        line_color = "#0284C7"
                        fill_color = "rgba(2, 132, 199, 0.12)"
                        val_fmt = ":.4f"
                        row1_hover = (
                            "Time: %{x:.2f} s<br>"
                            "Phase Lag Δφ: %{y:+.0f}°<br>"
                            f"{cbar_lbl}: "
                            "%{z:.4f}<extra></extra>"
                        )
                        pref_trace_name = "Preferred Phase Lag Δφ"
                        pref_hover = (
                            "Time: %{x:.2f} s<br>Preferred Lag Δφ: "
                            "%{y:+.0f}°<extra></extra>"
                        )
                    elif method == "aac":
                        row1_title = (
                            "<b>Envelope Co-Modulation Heatmap</b> · "
                            f"{low_freq[0]}–{low_freq[1]} Hz vs. "
                            f"{high_freq[0]}–{high_freq[1]} Hz Amplitude"
                            f"{smooth_str}"
                        )
                        row2_title = (
                            "<b>Time-Resolved Envelope Correlation</b> · "
                            f"{ch_disp}{stim_str}"
                        )
                        cbar_lbl = "High-Band Amp (Z)"
                        row1_y_lbl = "Low-Band Amplitude Percentile (%)"
                        row2_y_lbl = "Correlation (-1 to +1)"
                        y_grid_tr = y_amp_pct
                        row1_ticks = [0, 25, 50, 75, 100]
                        row1_ticktext = ["0%", "25%", "50%", "75%", "100%"]
                        hm_cmap = self._resolve_cfc_diverging_cmap()
                        hm_extra = {"zmid": 0.0}
                        line_color = "#0D9488"
                        fill_color = "rgba(13, 148, 136, 0.12)"
                        val_fmt = ":+.4f"
                        row1_hover = (
                            "Time: %{x:.2f} s<br>"
                            "Low-Band Percentile: %{y:.0f}%<br>"
                            f"{cbar_lbl}: "
                            "%{z:+.3f}<extra></extra>"
                        )
                        pref_trace_name = ""
                        pref_hover = ""
                    else:
                        row1_title = (
                            "<b>Phase–Amplitude Coupling Heatmap</b> · "
                            f"{low_freq[0]}–{low_freq[1]} Hz Phase Modulating "
                            f"{high_freq[0]}–{high_freq[1]} Hz Amplitude"
                            f"{smooth_str}"
                        )
                        row2_title = (
                            "<b>Time-Resolved Modulation Index</b> · "
                            f"{ch_disp}{stim_str}"
                        )
                        cbar_lbl = "Amplitude Share"
                        row1_y_lbl = "Driving Rhythm Phase (°)"
                        row2_y_lbl = "Modulation Index"
                        y_grid_tr = y_phase
                        row1_ticks = [-180, -90, 0, 90, 180]
                        row1_ticktext = [
                            "-180°",
                            "-90°",
                            "0°",
                            "+90°",
                            "+180°",
                        ]
                        hm_cmap = self._resolve_cfc_sequential_cmap(tr_pal)
                        hm_extra = {}
                        line_color = "#1A73E8"
                        fill_color = "rgba(26, 115, 232, 0.12)"
                        val_fmt = ":.4e"
                        row1_hover = (
                            "Time: %{x:.2f} s<br>"
                            "Driving Phase: %{y:+.0f}°<br>"
                            f"{cbar_lbl}: "
                            "%{z:.4f}<extra></extra>"
                        )
                        pref_trace_name = "Preferred Coupling Phase"
                        pref_hover = (
                            "Time: %{x:.2f} s<br>Preferred Phase: "
                            "%{y:+.0f}°<extra></extra>"
                        )

                    fig = make_subplots(
                        rows=2,
                        cols=1,
                        shared_xaxes=True,
                        row_heights=[0.62, 0.38],
                        vertical_spacing=0.08,
                        subplot_titles=[row1_title, row2_title],
                    )
                    fig.add_trace(
                        go.Heatmap(
                            z=cfc.T.tolist(),
                            x=t.tolist(),
                            y=y_grid_tr.tolist(),
                            colorscale=hm_cmap,
                            zsmooth="best",
                            colorbar=dict(
                                title=cbar_lbl, len=0.56, y=0.72, thickness=12
                            ),
                            hovertemplate=row1_hover,
                            **hm_extra,
                        ),
                        row=1,
                        col=1,
                    )
                    if method != "aac" and pref_phase_deg is not None:
                        fig.add_trace(
                            go.Scatter(
                                x=t.tolist(),
                                y=np.asarray(
                                    pref_phase_deg, dtype=float
                                ).tolist(),
                                mode="lines+markers",
                                marker=dict(
                                    size=4,
                                    color="#FFFFFF",
                                    line=dict(color="#0F172A", width=1.1),
                                ),
                                line=dict(
                                    color=(
                                        "rgba(15, 23, 42, 0.72)"
                                        if is_light_tr
                                        else "rgba(255, 255, 255, 0.85)"
                                    ),
                                    width=1.4,
                                    dash="dot",
                                ),
                                name=pref_trace_name,
                                hovertemplate=pref_hover,
                            ),
                            row=1,
                            col=1,
                        )
                    fig.add_trace(
                        go.Scatter(
                            x=t.tolist(),
                            y=c_trace.tolist(),
                            mode="lines",
                            line=dict(color=line_color, width=2.2),
                            fill="tozeroy",
                            fillcolor=fill_color,
                            name=row2_y_lbl,
                            hovertemplate=(
                                "Time: %{x:.2f} s<br>"
                                f"{row2_y_lbl}: %{{y{val_fmt}}}<extra></extra>"
                            ),
                        ),
                        row=2,
                        col=1,
                    )
                    if method == "aac":
                        fig.add_hline(
                            y=0.0,
                            line_dash="dash",
                            line_color="#64748B",
                            line_width=1.2,
                            row=2,
                            col=1,
                        )
                    fig.update_yaxes(
                        title_text=row1_y_lbl,
                        tickvals=row1_ticks,
                        ticktext=row1_ticktext,
                        row=1,
                        col=1,
                    )
                    fig.update_yaxes(title_text=row2_y_lbl, row=2, col=1)
                    fig.update_xaxes(
                        title_text="Hardware Time (s)", row=2, col=1
                    )
                    fig_height = 560
                else:
                    y_label = (
                        f"Phase Locking ({nm_ratio}:1)"
                        if method == "ppc"
                        else "Envelope Correlation"
                    )
                    line_color = "#7C3AED" if method == "ppc" else "#0D9488"
                    fill_color = (
                        "rgba(124, 58, 237, 0.14)"
                        if method == "ppc"
                        else "rgba(13, 148, 136, 0.14)"
                    )
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=t.tolist(),
                            y=c_trace.tolist(),
                            mode="lines+markers",
                            marker=dict(size=4, color=line_color),
                            line=dict(color=line_color, width=2.2),
                            fill="tozeroy",
                            fillcolor=fill_color,
                            name=y_label,
                            hovertemplate=(
                                "Time: %{x:.2f} s<br>"
                                f"{y_label}"
                                ": %{y:.4f}<extra></extra>"
                            ),
                        )
                    )
                    if method == "aac":
                        fig.add_hline(
                            y=0.0,
                            line_dash="dash",
                            line_color="#64748B",
                            line_width=1.2,
                        )
                    fig.update_layout(
                        title=dict(
                            text=(
                                "<b>"
                                f"{title_str}"
                                " ("
                                f"{method.upper()}"
                                ")</b> · "
                                f"{ch_disp}"
                                " ("
                                f"{low_freq[0]}"
                                "–"
                                f"{low_freq[1]}"
                                " ↔ "
                                f"{high_freq[0]}"
                                "–"
                                f"{high_freq[1]}"
                                " Hz)"
                                f"{stim_str}"
                                f"{smooth_str}"
                            ),
                            font=dict(size=13),
                        ),
                        xaxis_title="Hardware Time (s)",
                        yaxis_title=y_label,
                    )
                    fig_height = 380

                # Overlay hardware packet-loss gaps and stitched session seams
                for g_item in gap_windows:
                    if isinstance(g_item, dict):
                        g_start = float(g_item.get("wall_start_s", 0.0))
                        g_end = float(g_item.get("wall_end_s", g_start))
                        g_kind = str(g_item.get("kind", "packet_drop"))
                    elif isinstance(g_item, (tuple, list)) and len(g_item) >= 2:
                        g_start, g_end = float(g_item[0]), float(g_item[1])
                        g_kind = "packet_drop"
                    else:
                        continue
                    if g_end > g_start:
                        fig.add_vrect(
                            x0=g_start,
                            x1=g_end,
                            fillcolor="rgba(148, 163, 184, 0.22)",
                            line_width=0,
                            annotation_text="Stim Gap"
                            if g_kind == "stim_switch"
                            else "Packet Gap",
                            annotation_position="top left",
                            annotation_font=dict(size=9, color="#64748B"),
                        )
                    else:
                        fig.add_vline(
                            x=g_start,
                            line_dash="dashdot",
                            line_color="#DC2626",
                            line_width=1.4,
                        )
                for seam_t in seams_sec:
                    fig.add_vline(
                        x=float(seam_t),
                        line_dash="dashdot",
                        line_color="#DC2626",
                        line_width=1.4,
                    )

                fig.update_layout(
                    height=fig_height,
                    margin=dict(l=58, r=28, t=54, b=46),
                    template="plotly_white",
                    showlegend=False,
                )
                self._render_and_capture_plotly(
                    fig,
                    width="stretch",
                    key=f"{key_prefix}_cfc_ts_{idx}_{channel}_{key}_{method}",
                )
