"""

STFT Spectrogram & CWT Morlet Scalogram Time-Frequency Maps View Module (Layer 3
— UI).

"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from core.config import (
    PLOTLY_CONFIG,
    ViewMixinHost,
    classify_oscillation_band,
)
from core.plot_style import resolve_seeded_colorscale_index


class TimeFrequencyView(ViewMixinHost):
    """Time-frequency STFT spectrogram and CWT scalogram view mixin."""

    @staticmethod
    def _format_empirical_band_peak_prefix(
        band: tuple[float, float], med_pk: float
    ) -> tuple[str, str]:
        """Format empirical peak legend prefix and subband label."""
        lo_r, hi_r = round(float(band[0]), 1), round(float(band[1]), 1)
        if (lo_r, hi_r) == (13.0, 30.0):
            sub = "Low-Beta" if med_pk < 20.0 else "High-Beta"
            return "Beta Peak (13–30 Hz)", sub
        if (lo_r, hi_r) == (13.0, 35.0):
            return (
                "Extended Beta Peak (13–35 Hz)",
                classify_oscillation_band(med_pk, short=True),
            )
        if (lo_r, hi_r) == (4.0, 12.0):
            return (
                "Theta–Alpha Peak (4–12 Hz)",
                classify_oscillation_band(med_pk, short=True),
            )
        if (lo_r, hi_r) == (4.0, 8.0):
            return (
                "Theta Peak (4–8 Hz)",
                classify_oscillation_band(med_pk, short=True),
            )
        if (lo_r, hi_r) == (60.0, 90.0):
            return (
                "Gamma Peak (60–90 Hz)",
                classify_oscillation_band(med_pk, short=True),
            )
        return (
            f"Band Peak ({band[0]:g}–{band[1]:g} Hz)",
            classify_oscillation_band(med_pk, short=True),
        )

    @staticmethod
    def _format_channel_display_label(channel: str, key: str = "") -> str:
        """

        Return a clean, human-readable channel label for plot titles and metric
        cards.
        Includes hemisphere, contact pair, and Survey pass when present.

        """
        ch_str = str(channel or "")
        base_ch = ch_str.split(" [", 1)[0].strip()
        bracket_part = (
            (" [" + ch_str.split(" [", 1)[1]) if " [" in ch_str else ""
        )
        parts = base_ch.split("_")
        if len(parts) >= 3:
            hemi = parts[-1].capitalize()
            contacts = "_".join(parts[:-1])
        else:
            hemi = ""
            contacts = base_ch
        label = (
            f"{hemi} ({contacts}){bracket_part}".strip()
            if hemi
            else f"{contacts}{bracket_part}".strip()
        )
        if key:
            return f"{label} · {key}"
        return label

    def display_spectrogram_settings(self, field_name) -> dict:
        """

        Display settings for the spectrogram inside a compact,
        low-cognitive-load toolbar popover.

        """
        tb_info, tb_tune = st.columns([8.8, 3.2], vertical_alignment="center")
        with tb_tune:
            with self._popover_or_expander(
                ":material/tune: Spectrogram Parameters"
            ):
                st.markdown(
                    "**:material/graphic_eq: Short-Time Fourier Transform "
                    "Tuning**"
                )
                nperseg_val = st.slider(
                    "Spectrogram window size (samples)",
                    min_value=16,
                    max_value=1024,
                    value=256,
                    step=16,
                    key=field_name + "_spectral_window_brainsense_stream",
                    help=(
                        "Window length in samples (256 samples = 1.024 s at "
                        "250 Hz, ~0.98 Hz physical resolution)."
                    ),
                )
                max_overlap_val = max(1, nperseg_val - 1)
                default_overlap_val = min(
                    int(0.90 * nperseg_val), max_overlap_val
                )
                overlap_key = field_name + "_overlap_window_brainsense_stream"
                prev_nperseg_key = (
                    field_name + "_prev_nperseg_brainsense_stream"
                )
                if st.session_state.get(prev_nperseg_key) != nperseg_val:
                    st.session_state[prev_nperseg_key] = nperseg_val
                    st.session_state[overlap_key] = default_overlap_val
                elif (
                    overlap_key in st.session_state
                    and st.session_state[overlap_key] > max_overlap_val
                ):
                    st.session_state[overlap_key] = max_overlap_val

                noverlap_val = st.slider(
                    "Spectrogram overlap size (samples)",
                    min_value=0,
                    max_value=max_overlap_val,
                    value=default_overlap_val,
                    step=1,
                    key=overlap_key,
                )
                interval_val = st.slider(
                    "Smoothing window (samples, 0 = no smoothing)",
                    min_value=0,
                    max_value=50,
                    step=1,
                    value=0,
                    key=field_name + "_smooth_window_brainsense_stream",
                )
                spec_cmap_opts = [
                    "Turbo",
                    "Viridis",
                    "Cividis",
                    "Plasma",
                    "Inferno",
                    "YlGnBu",
                    "Jet",
                ]
                spec_cmap_key = field_name + "_colorscale_brainsense_stream"
                spec_cmap_idx = resolve_seeded_colorscale_index(
                    spec_cmap_key, spec_cmap_opts
                )
                colorscale_val = st.selectbox(
                    "Color palette",
                    options=spec_cmap_opts,
                    index=spec_cmap_idx,
                    key=spec_cmap_key,
                    help=(
                        "Perceptually uniform and high-contrast scientific "
                        "palettes for time-frequency power (dB a.u.)."
                    ),
                )
        with tb_info:
            ov_pct = int(round(100.0 * noverlap_val / max(1, nperseg_val)))
            sm_lbl = (
                f" · Smoothing: `{interval_val}`" if interval_val > 0 else ""
            )
            st.caption(
                (
                    ":material/graphic_eq: **Short-Time Fourier Transform "
                    "(STFT) Spectrogram:** Window `"
                    f"{nperseg_val}"
                    "` samples (`"
                    f"{nperseg_val / 250.0:.2f}"
                    "s` at 250 Hz) · Overlap `"
                    f"{noverlap_val}"
                    "` (`"
                    f"{ov_pct}"
                    "%`) · Palette `"
                    f"{colorscale_val}"
                    "`"
                    f"{sm_lbl}"
                )
            )

        return {
            "interval": interval_val,
            "nperseg": nperseg_val,
            "noverlap": noverlap_val,
            "colorscale": colorscale_val,
        }

    def display_brainsense_time_frequency_map(
        self,
        spectrogram_data,
        title_str="Spectrogram",
        colorscale="Turbo",
        bandpass_params: dict = None,
        fooof_data: list = None,
        key_prefix: str = "tf",
        target_band: tuple[float, float] | None = None,
    ):
        """

        Plot the time-frequency spectrogram or scalogram for BrainSense
        TimeDomain data inside horizontal channel subtabs.
        Input is a list of dicts, each with keys: 'key', 'channel', 'f', 't',
        'Sxx', and optionally 'wavelet', 'smooth_str', 'beta_peak_hz'.
        Both STFT PSD (Sxx) and CWT scalogram magnitude (|Sxx|^2) are rendered
        in logarithmic power (dB a.u.)
        with dynamic range anchored to the active physiological passband and
        bicubic zsmooth interpolation.

        Beta peak overlay behavior (time-resolved marker dots; no constant
        dashed reference line):
          - If FOOOF was performed (`fooof_data` is provided), plots the
            sliding-window FOOOF CF(t) of the target
            Beta peak as dots, plus open circles for every other fitted Beta
            peak per window.
          - If FOOOF was NOT performed (`fooof_data` is None), plots the
            empirical 13–30 Hz power maximum per 0.5 s bin.

        """
        self._inject_responsive_typography_css()
        if not spectrogram_data:
            return

        # Build lookup for FOOOF results if FOOOF was explicitly performed by
        # the user
        fooof_lookup = {}
        if isinstance(fooof_data, list):
            for f_idx, f_item in enumerate(fooof_data):
                if isinstance(f_item, dict):
                    fooof_lookup[(f_item.get("key"), f_item.get("channel"))] = (
                        f_item
                    )
                    fooof_lookup[f_idx] = f_item

        tab_labels = [
            self._format_channel_tab_label(
                rec.get("key", f"Record-{i}"),
                rec.get("channel", "Channel"),
                rec.get("rec_label", ""),
            )
            for i, rec in enumerate(spectrogram_data)
        ]
        first_lbl = tab_labels[0] if tab_labels else "empty"
        tf_kpref = (
            key_prefix
            if key_prefix and key_prefix != "tf"
            else f"tf_{title_str}_{len(tab_labels)}_{first_lbl}"
        )

        for idx, ch_tab, record in self._iter_channel_containers(
            tab_labels, spectrogram_data, key_prefix=tf_kpref
        ):
            with ch_tab:
                if record.get("_empty_active") or "Sxx" not in record:
                    st.info(
                        "No time-frequency data available for this channel."
                    )
                    continue
                key = record["key"]
                channel = record["channel"]
                f = np.asarray(record["f"], dtype=float)
                t = np.asarray(record["t"], dtype=float)
                sxx_raw_arr = np.asarray(record["Sxx"])
                smooth_str = record.get("smooth_str", "")
                is_scalogram = "wavelet" in record
                active_colorscale = (
                    record.get("colorscale", colorscale) or "Turbo"
                )
                fooof_item = fooof_lookup.get(
                    (key, channel)
                ) or fooof_lookup.get(idx)
                item_band = (
                    fooof_item.get("target_band_hz")
                    or fooof_item.get("target_band")
                    if isinstance(fooof_item, dict)
                    else None
                )
                raw_band = (
                    target_band or item_band or record.get("target_band_hz")
                )
                if isinstance(raw_band, (tuple, list)) and len(raw_band) >= 2:
                    active_band = (float(raw_band[0]), float(raw_band[1]))
                else:
                    active_band = (13.0, 30.0)

                # Downsample dense STFT/CWT time columns (>720 points) via
                # peak-preserving block reduction before dB conversion while
                # keeping record["Sxx"] completely untouched.
                if (
                    sxx_raw_arr.ndim == 2
                    and sxx_raw_arr.shape[1] > 720
                    and len(t) == sxx_raw_arr.shape[1]
                ):
                    step_t = max(2, int(np.ceil(sxx_raw_arr.shape[1] / 720.0)))
                    n_trim = (sxx_raw_arr.shape[1] // step_t) * step_t
                    blk = np.asarray(
                        sxx_raw_arr[:, :n_trim], dtype=np.float32
                    ).reshape(sxx_raw_arr.shape[0], -1, step_t)
                    blk_val = np.abs(blk) if is_scalogram else blk
                    all_nan = np.all(np.isnan(blk_val), axis=2)
                    sxx_sub = np.max(
                        np.nan_to_num(blk_val, nan=np.float32(-np.inf)),
                        axis=2,
                    )
                    if np.any(all_nan):
                        sxx_sub[all_nan] = np.nan
                    t_plot = np.round(t[:n_trim:step_t], 3)
                else:
                    sxx_sub = np.asarray(sxx_raw_arr, dtype=np.float32)
                    t_plot = np.round(t, 4)

                if is_scalogram:
                    z_plot = np.round(
                        20.0
                        * np.log10(
                            np.maximum(np.float32(1e-6), np.abs(sxx_sub))
                        ),
                        2,
                    )
                    colorbar_title = "Power (dB a.u.)"
                else:
                    z_plot = np.round(
                        10.0 * np.log10(np.maximum(np.float32(1e-12), sxx_sub)),
                        2,
                    )
                    colorbar_title = "Power (dB a.u.)"

                max_f = float(np.max(f)) if len(f) > 0 else 45.0
                min_f = float(np.min(f)) if len(f) > 0 else 0.0
                y_low = max(1.0, min_f) if max_f >= 10.0 else min_f
                y_top_target = min(
                    max_f, max(45.0, float(active_band[1]) + 8.0)
                )
                if (
                    isinstance(bandpass_params, dict)
                    and float(bandpass_params.get("low_freq", 0.5)) >= 35.0
                ):
                    y_top_target = min(
                        max_f,
                        max(
                            y_top_target,
                            float(bandpass_params.get("high_freq", 45.0)) + 5.0,
                        ),
                    )
                y_range = (
                    [y_low, y_top_target]
                    if max_f >= y_top_target
                    else [y_low, max_f]
                )

                if (
                    z_plot.ndim == 2
                    and z_plot.size > 0
                    and len(f) == z_plot.shape[0]
                ):
                    bp_low = (
                        float(bandpass_params.get("low_freq", 1.0))
                        if isinstance(bandpass_params, dict)
                        else 1.0
                    )
                    bp_high = (
                        float(bandpass_params.get("high_freq", y_top_target))
                        if isinstance(bandpass_params, dict)
                        else y_top_target
                    )
                    vis_low = max(1.0, min(bp_low, y_top_target - 1.0))
                    vis_high = max(vis_low + 0.5, min(bp_high, y_top_target))
                    vis_mask = (f >= vis_low) & (f <= vis_high)
                    if not np.any(vis_mask):
                        vis_mask = (f >= 1.0) & (f <= y_top_target)
                    z_vis = z_plot[vis_mask, :] if np.any(vis_mask) else z_plot
                    p10, p995 = np.nanpercentile(z_vis, [10.0, 99.5])
                    zmax = float(p995)
                    zmin = max(float(p10), zmax - 45.0)
                    if not np.isfinite(zmin) or not np.isfinite(zmax):
                        zmin, zmax = -40.0, 0.0
                    elif zmax <= zmin:
                        zmax = zmin + 1.0
                else:
                    zmin = None
                    zmax = None

                gap_windows = record.get("gap_windows") or []
                concat_seams = record.get("concatenated_seams_sec") or []
                stitched_starts_list = (
                    record.get("stitched_recording_starts") or []
                )
                if (
                    gap_windows
                    and isinstance(z_plot, np.ndarray)
                    and z_plot.ndim == 2
                    and len(t_plot) == z_plot.shape[1]
                ):
                    for g in gap_windows:
                        g_mask = (
                            t_plot >= float(g.get("wall_start_s", 0.0))
                        ) & (t_plot < float(g.get("wall_end_s", 0.0)))
                        if np.any(g_mask):
                            z_plot[:, g_mask] = np.nan

                with st.container(border=True):
                    st.markdown(
                        (
                            "**"
                            f"{title_str}"
                            " — "
                            f"{self._format_channel_tab_label(key, channel)}"
                            f"{smooth_str}"
                            "**"
                        )
                    )
                    if gap_windows:
                        gap_desc = ", ".join(
                            (
                                "▶ "
                                f"{g.get('rec_label') or 'Next Rec'}"
                                " Start "
                                f"{float(g.get('wall_start_s', 0.0)):.1f}"
                                "–"
                                f"{float(g.get('wall_end_s', 0.0)):.1f}"
                                "s (+"
                                f"{float(g.get('missing_s', 0.0)):.2f}"
                                "s inter-rec pause)"
                            )
                            if g.get("kind") == "recording_stitch"
                            else (
                                f"""{
                                    "Stim-Switch"
                                    if g.get("kind") == "stim_switch"
                                    else "Packet Drop"
                                }"""
                                " "
                                f"{float(g.get('wall_start_s', 0.0)):.1f}"
                                "–"
                                f"{float(g.get('wall_end_s', 0.0)):.1f}"
                                "s ("
                                f"{float(g.get('missing_s', 0.0)):.2f}"
                                "s blanked)"
                            )
                            for g in gap_windows
                        )
                        st.caption(
                            (
                                "**True Hardware Timeline:** Blanked gap(s) at "
                                f"{gap_desc}"
                                " (computed per contiguous segment)."
                            )
                        )
                    elif concat_seams:
                        seam_desc = ", ".join(
                            f"{float(sx):.2f}s" for sx in concat_seams
                        )
                        st.caption(
                            (
                                "Concatenated across gaps: segments DC-aligned "
                                "and stitched at t = "
                                f"{seam_desc}"
                                "."
                            )
                        )
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=z_plot,
                            x=t_plot,
                            y=f,
                            zmin=zmin,
                            zmax=zmax,
                            colorscale=active_colorscale,
                            zsmooth=False if gap_windows else "best",
                            connectgaps=False,
                            hoverongaps=False,
                            colorbar=dict(
                                title=colorbar_title, len=0.88, thickness=14
                            ),
                            hovertemplate=(
                                "Time: %{x:.2f} s<br>Frequency: %{y:.1f} "
                                "Hz<br>Power: %{z:.1f} dB a.u.<extra></"
                                "extra>"
                            ),
                        )
                    )

                    # Time-resolved peak markers (no constant dashed reference
                    # line):
                    if isinstance(fooof_item, dict) and isinstance(
                        fooof_item.get("beta_peak"), dict
                    ):
                        b_pk = fooof_item["beta_peak"]
                        cf_val = float(b_pk.get("cf", 20.0))
                        subband_str = b_pk.get("subband", "Beta")
                        tr_t = np.asarray(
                            fooof_item.get("trend_t", []), dtype=float
                        )
                        tr_cf = np.asarray(
                            fooof_item.get("trend_cf", []), dtype=float
                        )
                        tr_pw = np.asarray(
                            fooof_item.get("trend_pw", []), dtype=float
                        )
                        all_t = np.asarray(
                            fooof_item.get("trend_all_t", []), dtype=float
                        )
                        all_cf = np.asarray(
                            fooof_item.get("trend_all_cf", []), dtype=float
                        )
                        half_w = (
                            float(np.median(np.diff(tr_t)))
                            if tr_t.size > 1
                            else 2.0
                        )

                        def _map_sample_times_to_wall(
                            t_arr_in,
                            y_arr_in,
                            pw_arr_in=None,
                            gaps=gap_windows,
                            hw=half_w,
                        ):
                            if not gaps or t_arr_in.size == 0:
                                return t_arr_in, y_arr_in, pw_arr_in
                            # Reconstruct sample-time split points for each gap
                            gap_splits = []
                            cum_miss = 0.0
                            for g in sorted(
                                gaps,
                                key=lambda x: float(x.get("wall_start_s", 0.0)),
                            ):
                                w0 = float(g.get("wall_start_s", 0.0))
                                miss = float(
                                    g.get(
                                        "missing_s",
                                        max(
                                            0.0,
                                            float(g.get("wall_end_s", w0)) - w0,
                                        ),
                                    )
                                )
                                s_split = w0 - cum_miss
                                gap_splits.append((s_split, miss))
                                cum_miss += miss
                            keep_mask = np.ones(t_arr_in.size, dtype=bool)
                            t_mapped = t_arr_in.copy()
                            for i_pt, ts in enumerate(t_arr_in):
                                shift = 0.0
                                for s_split, miss in gap_splits:
                                    if (ts - hw) < s_split < (ts + hw):
                                        keep_mask[i_pt] = False
                                        break
                                    if ts >= s_split:
                                        shift += miss
                                t_mapped[i_pt] = ts + shift
                            t_out_m = t_mapped[keep_mask]
                            y_out_m = (
                                y_arr_in[keep_mask]
                                if y_arr_in.size == t_arr_in.size
                                else y_arr_in
                            )
                            pw_out_m = (
                                pw_arr_in[keep_mask]
                                if (
                                    pw_arr_in is not None
                                    and pw_arr_in.size == t_arr_in.size
                                )
                                else pw_arr_in
                            )
                            return t_out_m, y_out_m, pw_out_m

                        all_t, all_cf, _ = _map_sample_times_to_wall(
                            all_t, all_cf
                        )
                        tr_t, tr_cf, tr_pw = _map_sample_times_to_wall(
                            tr_t, tr_cf, tr_pw
                        )

                        if all_t.size > 0 and all_t.size == all_cf.size:
                            fig.add_trace(
                                go.Scatter(
                                    x=all_t,
                                    y=all_cf,
                                    mode="markers",
                                    name="All fitted peaks per window",
                                    marker=dict(
                                        size=6,
                                        symbol="circle-open",
                                        color="rgba(255, 255, 255, 0.70)",
                                        line=dict(width=1.2),
                                    ),
                                    hovertemplate=(
                                        "Window: %{x:.1f} s<br>Fitted "
                                        "peak: %{y:.1f} Hz<extra></extra>"
                                    ),
                                )
                            )
                        if tr_t.size > 0 and tr_t.size == tr_cf.size:
                            sizes = (
                                np.clip(
                                    7.0 + 14.0 * np.nan_to_num(tr_pw), 7.0, 15.0
                                )
                                if tr_pw.size == tr_t.size
                                else 9.0
                            )
                            fig.add_trace(
                                go.Scatter(
                                    x=tr_t,
                                    y=tr_cf,
                                    mode="markers",
                                    name=(
                                        "FOOOF Central Frequency (CF = "
                                        f"{cf_val:.1f}"
                                        " Hz • "
                                        f"{subband_str}"
                                        ") — CF(t) per window"
                                    ),
                                    marker=dict(
                                        size=sizes,
                                        symbol="circle",
                                        color="#FFFFFF",
                                        line=dict(color="#1A202C", width=1.2),
                                    ),
                                    hovertemplate=(
                                        "Window: %{x:.1f} s<br>Target "
                                        "CF(t): %{y:.2f} Hz<extra></extra>"
                                    ),
                                )
                            )
                    else:
                        tr_t_e, tr_f_e, tr_db_e = (
                            self._compute_tf_beta_peak_track(
                                f,
                                t,
                                np.asarray(sxx_raw_arr, dtype=float),
                                band=active_band,
                                is_scalogram=is_scalogram,
                            )
                        )
                        if tr_t_e.size > 0:
                            med_pk = float(np.median(tr_f_e))
                            pk_prefix, subband_str = (
                                self._format_empirical_band_peak_prefix(
                                    active_band, med_pk
                                )
                            )
                            fig.add_trace(
                                go.Scatter(
                                    x=tr_t_e,
                                    y=tr_f_e,
                                    customdata=tr_db_e,
                                    mode="markers",
                                    name=(
                                        f"{pk_prefix}"
                                        ": time-resolved maximum (median "
                                        f"{med_pk:.1f}"
                                        " Hz, "
                                        f"{subband_str}"
                                        ")"
                                    ),
                                    marker=dict(
                                        size=np.clip(
                                            6.0 + 1.5 * tr_db_e, 6.0, 14.0
                                        ),
                                        symbol="circle",
                                        color="#FFFFFF",
                                        line=dict(color="#1A202C", width=1.0),
                                    ),
                                    hovertemplate=(
                                        "Time: %{x:.2f} s<br>Peak: "
                                        "%{y:.1f} Hz<br>Prominence vs. "
                                        "band median: %{customdata:.1f} "
                                        "dB<extra></extra>"
                                    ),
                                )
                            )

                    # Overlay hardware gap regions (True Hardware Timeline) or
                    # stitched seams (Concatenated)
                    # without in-plot text clutter; details are shown via Legend
                    # + mouse hover
                    y_grid_tf = np.linspace(
                        float(y_range[0]) + 2.0, float(y_range[1]) - 2.0, 9
                    )
                    valid_gws = [
                        g
                        for g in gap_windows
                        if (
                            float(g.get("wall_end_s", 0.0))
                            > float(g.get("wall_start_s", 0.0))
                            or g.get("kind") == "recording_stitch"
                            or g.get("type") == "recording_stitch"
                        )
                    ]
                    pkt_tf_x, pkt_tf_y, pkt_tf_cd = [], [], []
                    stim_tf_x, stim_tf_y, stim_tf_cd = [], [], []
                    stitch_tf_x, stitch_tf_y, stitch_tf_cd = [], [], []

                    for g in valid_gws:
                        g0 = float(g.get("wall_start_s", 0.0))
                        g1 = float(g.get("wall_end_s", g0))
                        miss_s = float(g.get("missing_s", g1 - g0))
                        inter_g_s = float(g.get("inter_gap_s", miss_s))
                        miss_pkts = int(g.get("missing_packets", 1))
                        g_kind = g.get("kind") or g.get("type") or "packet_drop"
                        is_stitch = g_kind == "recording_stitch"
                        is_stim = g_kind == "stim_switch"

                        if is_stitch:
                            rec_lbl = str(
                                g.get("rec_label", "Next Rec") or "Next Rec"
                            )
                            short_t = str(g.get("short_time", "") or "")
                            fig.add_vline(
                                x=g0,
                                line_width=2.2,
                                line_dash="dash",
                                line_color="#4F46E5",
                            )
                            title_str_h = (
                                f"▶ {rec_lbl} Start ({short_t})"
                                if short_t
                                else f"▶ {rec_lbl} Start"
                            )
                            for yv in y_grid_tf:
                                stitch_tf_x.append(g0)
                                stitch_tf_y.append(float(yv))
                                stitch_tf_cd.append(
                                    [
                                        title_str_h,
                                        f"{g0:.2f} s",
                                        (
                                            "+"
                                            f"{inter_g_s:.2f}"
                                            " s inter-recording pause"
                                        ),
                                    ]
                                )
                        elif is_stim:
                            fig.add_vrect(
                                x0=g0,
                                x1=g1,
                                fillcolor="rgba(221, 107, 32, 0.22)",
                                line_width=1.4,
                                line_dash="dot",
                                line_color="#C05621",
                            )
                            xs_h = np.linspace(g0, g1, 3) if g1 > g0 else [g0]
                            for xh in xs_h:
                                for yv in y_grid_tf:
                                    stim_tf_x.append(float(xh))
                                    stim_tf_y.append(float(yv))
                                    stim_tf_cd.append(
                                        [
                                            "Stim-Switch Blanking Gap",
                                            (
                                                f"{miss_s:.2f}"
                                                " s ("
                                                f"{miss_s * 1000.0:.0f}"
                                                " ms)"
                                            ),
                                            f"{g0:.2f} – {g1:.2f} s",
                                        ]
                                    )
                        else:
                            fig.add_vrect(
                                x0=g0,
                                x1=g1,
                                fillcolor="rgba(229, 62, 62, 0.22)",
                                line_width=1.4,
                                line_dash="dot",
                                line_color="#C53030",
                            )
                            xs_h = np.linspace(g0, g1, 3) if g1 > g0 else [g0]
                            for xh in xs_h:
                                for yv in y_grid_tf:
                                    pkt_tf_x.append(float(xh))
                                    pkt_tf_y.append(float(yv))
                                    pkt_tf_cd.append(
                                        [
                                            "Missing Packet Gap",
                                            (
                                                f"{miss_s:.3f}"
                                                " s ("
                                                f"{miss_s * 1000.0:.0f}"
                                                " ms · "
                                                f"{miss_pkts}"
                                                " packet"
                                                f"""{
                                                    "s"
                                                    if miss_pkts != 1
                                                    else ""
                                                }"""
                                                ")"
                                            ),
                                            f"{g0:.2f} – {g1:.2f} s",
                                        ]
                                    )

                    stitch_by_raw_t = {
                        round(float(st_item.get("raw_t_sec", -1.0)), 3): st_item
                        for st_item in (stitched_starts_list or [])
                        if isinstance(st_item, dict)
                    }
                    for seam_x in concat_seams:
                        st_match = stitch_by_raw_t.get(round(float(seam_x), 3))
                        if st_match is not None:
                            rec_lbl = str(
                                st_match.get("rec_label", "Next Rec")
                                or "Next Rec"
                            )
                            short_t = str(st_match.get("short_time", "") or "")
                            ig_s = float(st_match.get("inter_gap_s", 0.0))
                            fig.add_vline(
                                x=float(seam_x),
                                line_width=2.2,
                                line_dash="dash",
                                line_color="#FFFFFF",
                            )
                            title_str_h = (
                                f"▶ {rec_lbl} Start ({short_t})"
                                if short_t
                                else f"▶ {rec_lbl} Start"
                            )
                            for yv in y_grid_tf:
                                stitch_tf_x.append(float(seam_x))
                                stitch_tf_y.append(float(yv))
                                stitch_tf_cd.append(
                                    [
                                        title_str_h,
                                        f"{float(seam_x):.2f} s",
                                        f"+{ig_s:.2f} s inter-recording pause",
                                    ]
                                )
                        else:
                            fig.add_vline(
                                x=float(seam_x),
                                line_width=1.6,
                                line_dash="dashdot",
                                line_color="#FFFFFF",
                            )

                    if pkt_tf_x:
                        fig.add_trace(
                            go.Scatter(
                                x=[None],
                                y=[None],
                                mode="markers",
                                name="Missing Packet Gap",
                                legendgroup="tf_pkt_gap",
                                showlegend=True,
                                marker=dict(
                                    size=10,
                                    symbol="square",
                                    color="rgba(229, 62, 62, 0.45)",
                                    line=dict(color="#C53030", width=1.4),
                                ),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=pkt_tf_x,
                                y=pkt_tf_y,
                                customdata=pkt_tf_cd,
                                mode="markers",
                                name="Missing Packet Gap",
                                legendgroup="tf_pkt_gap",
                                showlegend=False,
                                marker=dict(
                                    size=14, opacity=0.01, color="#C53030"
                                ),
                                hovertemplate=(
                                    "<b>%{customdata[0]}</b><br>Missing "
                                    "Duration: %{customdata[1]}<br>Interval: "
                                    "%{customdata[2]}<extra></extra>"
                                ),
                            )
                        )
                    if stim_tf_x:
                        fig.add_trace(
                            go.Scatter(
                                x=[None],
                                y=[None],
                                mode="markers",
                                name="Stim-Switch Blanking",
                                legendgroup="tf_stim_gap",
                                showlegend=True,
                                marker=dict(
                                    size=10,
                                    symbol="square",
                                    color="rgba(221, 107, 32, 0.45)",
                                    line=dict(color="#C05621", width=1.4),
                                ),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=stim_tf_x,
                                y=stim_tf_y,
                                customdata=stim_tf_cd,
                                mode="markers",
                                name="Stim-Switch Blanking",
                                legendgroup="tf_stim_gap",
                                showlegend=False,
                                marker=dict(
                                    size=14, opacity=0.01, color="#C05621"
                                ),
                                hovertemplate=(
                                    "<b>%{customdata[0]}</b><br>Blanking "
                                    "Duration: %{customdata[1]}<br>Interval: "
                                    "%{customdata[2]}<extra></extra>"
                                ),
                            )
                        )
                    if stitch_tf_x:
                        fig.add_trace(
                            go.Scatter(
                                x=[None],
                                y=[None],
                                mode="lines",
                                name="Recording Start (Stitched)",
                                legendgroup="tf_stitch_start",
                                showlegend=True,
                                line=dict(
                                    color="#4F46E5", width=2.2, dash="dash"
                                ),
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=stitch_tf_x,
                                y=stitch_tf_y,
                                customdata=stitch_tf_cd,
                                mode="markers",
                                name="Recording Start (Stitched)",
                                legendgroup="tf_stitch_start",
                                showlegend=False,
                                marker=dict(
                                    size=14, opacity=0.01, color="#4F46E5"
                                ),
                                hovertemplate=(
                                    "<b>%{customdata[0]}</b><br>Plot Time: "
                                    "%{customdata[1]}<br>Pause Before "
                                    "Recording: %{customdata[2]}<extra></extra>"
                                ),
                            )
                        )

                    fig.update_layout(
                        template="plotly_white",
                        autosize=True,
                        xaxis_title="Time (s)",
                        yaxis_title="Frequency (Hz)",
                        yaxis=dict(range=y_range),
                        height=420,
                        margin=dict(l=55, r=25, t=20, b=65),
                        showlegend=True,
                        legend=dict(
                            orientation="h",
                            y=-0.22,
                            yanchor="top",
                            x=0.5,
                            xanchor="center",
                        ),
                    )
                    self._render_and_capture_plotly(
                        fig,
                        width="stretch",
                        config=PLOTLY_CONFIG,
                        key=(
                            f"{key_prefix}"
                            "_tf_map_"
                            f"{title_str}"
                            "_"
                            f"{key}"
                            "_"
                            f"{channel}"
                            "_"
                            f"{idx}"
                        ),
                    )

    @staticmethod
    def _compute_tf_beta_peak_track(
        f,
        t,
        sxx,
        band: tuple = (13.0, 30.0),
        bin_sec: float = 0.5,
        min_prominence_db: float = 1.0,
        is_scalogram: bool = False,
    ):
        """
        Compute a time-resolved spectral peak track from a spectrogram or
        scalogram for marker-dot overlay within `band`.
        """
        empty = (np.array([]), np.array([]), np.array([]))
        f_arr = np.asarray(f, dtype=float)
        t_arr = np.asarray(t, dtype=float)
        s_arr = np.asarray(sxx, dtype=float)
        if (
            f_arr.ndim != 1
            or s_arr.ndim != 2
            or s_arr.shape[0] != f_arr.size
            or s_arr.shape[1] != t_arr.size
            or t_arr.size < 2
        ):
            return empty
        b_mask = (f_arr >= band[0]) & (f_arr <= band[1])
        if np.sum(b_mask) < 3:
            return empty
        power = (
            np.abs(s_arr[b_mask, :]) ** 2
            if is_scalogram
            else np.abs(s_arr[b_mask, :])
        )
        f_band = f_arr[b_mask]
        dt = float(np.median(np.diff(t_arr))) if t_arr.size > 1 else bin_sec
        cols_per_bin = max(1, int(round(bin_sec / max(dt, 1e-6))))
        t_out, f_out, p_out = [], [], []
        for c0 in range(0, t_arr.size, cols_per_bin):
            c1 = min(t_arr.size, c0 + cols_per_bin)
            sub_p = power[:, c0:c1]
            finite_cols = np.all(np.isfinite(sub_p), axis=0)
            if np.sum(finite_cols) < max(1, (c1 - c0 + 1) // 2):
                continue
            prof = np.nanmean(sub_p[:, finite_cols], axis=1)
            if not np.any(np.isfinite(prof)) or np.nanmax(prof) <= 0:
                continue
            k = int(np.nanargmax(prof))
            prom_db = 10.0 * np.log10(
                max(float(prof[k]), 1e-20)
                / max(float(np.nanmedian(prof)), 1e-20)
            )
            t_out.append(float(np.mean(t_arr[c0:c1][finite_cols])))
            f_out.append(float(f_band[k]))
            p_out.append(float(prom_db))
        if not t_out:
            return empty
        t_arr_out, f_arr_out, p_arr_out = (
            np.asarray(t_out),
            np.asarray(f_out),
            np.asarray(p_out),
        )
        keep = p_arr_out >= float(min_prominence_db)
        if np.any(keep):
            return t_arr_out[keep], f_arr_out[keep], p_arr_out[keep]
        return t_arr_out, f_arr_out, p_arr_out

    def display_scalogram_settings(self, field_name: str) -> dict:
        """
        Display settings for the scalogram in a compact summary + popover bar.
        """
        curr_b = st.session_state.get(field_name + "_scalogram_B", 1.0)
        curr_c = st.session_state.get(field_name + "_scalogram_C", 6.0)
        curr_smooth = st.session_state.get(
            field_name + "_scalogram_smooth_window", 0
        )
        curr_pal = st.session_state.get(
            field_name + "_scalogram_colorscale", "Turbo"
        )
        smooth_txt = f"{curr_smooth} samples" if curr_smooth > 0 else "Off"

        bar_col1, bar_col2 = st.columns([8.5, 3.5], vertical_alignment="center")
        with bar_col1:
            st.caption(
                (
                    "**Continuous Wavelet Transform (CWT)** Morlet wavelet "
                    "power (dB a.u.) · **B:** `"
                    f"{curr_b:.1f}"
                    "` · **C (Cycles):** `"
                    f"{curr_c:.1f}"
                    "` · **Smoothing:** `"
                    f"{smooth_txt}"
                    "` · **Palette:** `"
                    f"{curr_pal}"
                    "`"
                )
            )
        with bar_col2:
            with self._popover_or_expander(
                ":material/tune: Scalogram Parameters"
            ):
                b_val = st.slider(
                    "B (Bandwidth)",
                    min_value=0.5,
                    max_value=5.0,
                    value=1.0,
                    step=0.1,
                    key=field_name + "_scalogram_B",
                )
                c_val = st.slider(
                    "C (Center Frequency / Cycles per Wavelet)",
                    min_value=0.5,
                    max_value=20.0,
                    value=6.0,
                    step=0.1,
                    key=field_name + "_scalogram_C",
                )
                interval_val = st.slider(
                    "Smoothing window (samples, 0 = off)",
                    min_value=0,
                    max_value=50,
                    step=1,
                    value=0,
                    key=field_name + "_scalogram_smooth_window",
                )
                scalo_cmap_opts = [
                    "Turbo",
                    "Viridis",
                    "Cividis",
                    "Plasma",
                    "Inferno",
                    "YlGnBu",
                    "Jet",
                ]
                scalo_cmap_key = field_name + "_scalogram_colorscale"
                scalo_cmap_idx = resolve_seeded_colorscale_index(
                    scalo_cmap_key, scalo_cmap_opts
                )
                colorscale_val = st.selectbox(
                    "Color palette",
                    options=scalo_cmap_opts,
                    index=scalo_cmap_idx,
                    key=scalo_cmap_key,
                    help=(
                        "Perceptually uniform and high-contrast scientific "
                        "palettes for CWT wavelet power (dB a.u.)."
                    ),
                )
        return {
            "B": b_val,
            "C": c_val,
            "interval": interval_val,
            "colorscale": colorscale_val,
        }
