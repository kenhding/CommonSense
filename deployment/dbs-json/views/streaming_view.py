"""

In-Clinic Streaming, Pre-Flight Integrity Banner & Signal Inspector View Module
(Layer 3 — UI).

"""

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.asset_loader import load_html_fragments, render_html_template
from core.config import (
    BEDSIDE_SIDE_EFFECT_TYPES,
    PLOTLY_CONFIG,
    STREAMING_MED_STATE_OPTIONS,
    ViewMixinHost,
    compute_text_digest,
    resolve_biomarker_band_spec,
)
from core.i18n import tr_text
from core.plot_style import OKABE_ITO_PALETTE, get_active_plot_style
from core.session_store import (
    KEY_STREAMING_CLINICAL_FINDINGS,
    KEY_STREAMING_TITRATION_CACHE,
    SessionStateStore,
)
from plotly.subplots import make_subplots
from processor import DataProcessor


def _format_target_band_vrect_label(band: tuple[float, float]) -> str:
    """Format a disease-neutral oscillatory band label for PSD shading."""
    lo_r = round(float(band[0]), 1)
    hi_r = round(float(band[1]), 1)
    if (lo_r, hi_r) == (13.0, 30.0):
        return "Beta (13–30 Hz)"
    if (lo_r, hi_r) == (13.0, 35.0):
        return "Extended Beta (13–35 Hz)"
    if (lo_r, hi_r) == (4.0, 12.0):
        return "Theta–Alpha (4–12 Hz)"
    if (lo_r, hi_r) == (4.0, 8.0):
        return "Theta (4–8 Hz)"
    if (lo_r, hi_r) == (60.0, 90.0):
        return "Gamma (60–90 Hz)"
    return f"Target ({lo_r:g}–{hi_r:g} Hz)"


class StreamingViewMixin(ViewMixinHost):
    """
    In-clinic streaming, signal/spectrum inspector, and denoising UI mixin.
    """

    def display_session_integrity_banner(
        self,
        integrity_report: dict,
        triage_report: dict | None = None,
        inline: bool = False,
        include_critical_triage: bool = False,
    ):
        """

        Layer 1 Pre-Flight Data Integrity & Packet Check Banner.
        Displays a concise Passed status when all channel-recordings are 100%
        packet-complete
        (or Alert when any recording has missing packets / stim-switch gaps /
        SQC artifacts),
        and places per-file session metadata flags (AbnormalEnd,
        FullyReadForSession, Complete Recordings)
        with '?' tooltips and explanations inside the expandable 'View Details'
        section.

        """
        if not isinstance(integrity_report, dict) or not integrity_report:
            return

        total_td = int(integrity_report.get("total_td_recordings", 0))
        complete_td = int(integrity_report.get("complete_td_recordings", 0))
        abnormal_end = bool(integrity_report.get("abnormal_end", False))
        fully_read = bool(integrity_report.get("fully_read", True))
        read_all_status = str(
            integrity_report.get("read_all_status", "COMPLETED")
        )
        read_all_incomplete = bool(
            integrity_report.get("read_all_incomplete", False)
        )
        raw_flag_stats = integrity_report.get("session_flag_stats")
        flag_stats: dict[str, Any] = (
            raw_flag_stats if isinstance(raw_flag_stats, dict) else {}
        )
        total_files = int(flag_stats.get("total_files", 1) or 1)
        abn_files = flag_stats.get("abnormal_end_files", [])
        nfr_files = flag_stats.get("not_fully_read_files", [])

        n_pkt_drop = int(integrity_report.get("n_packet_drop_recordings", 0))
        n_stim_gap = int(integrity_report.get("n_stim_switch_recordings", 0))
        n_sqc = int(integrity_report.get("n_sqc_artifact_recordings", 0))
        n_mismatch = int(
            integrity_report.get("n_sample_mismatch_recordings", 0)
        )
        n_cens_trend = int(integrity_report.get("censored_trend_logs_count", 0))
        n_cens_snap = int(
            integrity_report.get("censored_snapshot_events_count", 0)
        )
        breakdown = integrity_report.get("modality_breakdown", [])
        flagged = integrity_report.get("flagged_recordings", [])

        help_abnormal = (
            "Indicates whether the clinician tablet session closed "
            "abnormally (e.g., wireless disconnect or closing the "
            "programmer app without clicking 'End Session'). 'False' = "
            "normal session close. Even if True in a visit file, all "
            "recorded time-domain streams verified as '100% Complete' have "
            "no missing data."
        )
        help_fully_read = (
            "Indicates whether the neurostimulator's active session "
            "settings and onboard state were completely read. 'True' = "
            "complete interrogation; 'False' = partial interrogation."
        )
        help_complete_td = (
            "Count of 250 Hz time-domain channel-recordings (BrainSense "
            "Streaming, Indefinite Streaming, LFP Montage Surveys, "
            "Calibration) verified 100% packet-complete with no wireless "
            "packet drops, stimulation-switch blanking gaps, sample "
            "mismatches, or hardware SQC artifacts."
        )

        # Format concise metric values with descriptive delta subtext so
        # headline numbers never truncate
        if total_files > 1:
            n_abn = len(abn_files)
            abn_val_str = f"{total_files - n_abn}/{total_files} Normal"
            abn_delta_str = (
                "All files normal (False)"
                if n_abn == 0
                else f"{n_abn} file(s) Interrupted Session Flag"
            )
            n_nfr = len(nfr_files)
            fr_val_str = f"{total_files - n_nfr}/{total_files} Complete"
            fr_delta_str = (
                "All files complete"
                if n_nfr == 0
                else f"{n_nfr} file(s) partial read"
            )
        else:
            abn_val_str = "False" if not abnormal_end else "True"
            abn_delta_str = (
                "Normal session close"
                if not abnormal_end
                else "Closed without End Session"
            )
            fr_val_str = "True" if fully_read else "False"
            fr_delta_str = (
                "Complete interrogation"
                if fully_read
                else "Partial interrogation"
            )
        td_delta_str = (
            "100% packet-complete"
            if complete_td == total_td
            else f"{total_td - complete_td} flagged recording(s)"
        )

        recording_defects = []
        if n_pkt_drop > 0:
            recording_defects.append(
                (
                    "- **Recording Packet Drops Detected:** `"
                    f"{n_pkt_drop}"
                    "` of `"
                    f"{total_td}"
                    "` channel-recording(s) have missing wireless recording "
                    "packets (Hardware Packet Timestamps discontinuities)."
                )
            )
        if n_stim_gap > 0:
            recording_defects.append(
                (
                    "- **Stimulation-Switch Blanking Gaps (~6–7s):** `"
                    f"{n_stim_gap}"
                    "` recording(s) contain hardware re-initialization pauses "
                    "triggered by turning stimulation ON/OFF during streaming."
                )
            )
        if n_mismatch > 0:
            recording_defects.append(
                (
                    "- **Packet Header Truncation / Sample Offset:** `"
                    f"{n_mismatch}"
                    "` recording(s) exported fewer (or extra) samples than "
                    "the Expected Packet Count "
                    "(typically trailing clinician-tablet stop truncation; "
                    "captured waveform samples remain phase-aligned)."
                )
            )
        if n_sqc > 0:
            recording_defects.append(
                (
                    "- **Hardware SQC Artifact Flagged "
                    "(`SQC_ARTIFACT_PRESENT`):** `"
                    f"{n_sqc}"
                    "` Survey/Sense check recording(s) flagged by on-chip "
                    "Signal Quality Check."
                )
            )
        if n_cens_trend > 0:
            recording_defects.append(
                (
                    "- **Hardware-Censored Trend Log Values (`< 0`) Masked:** `"
                    f"{n_cens_trend}"
                    "` LFP Trend Log point(s) contained negative overrange "
                    "placeholders and were masked to `NaN`."
                )
            )

        session_notes = []
        if abnormal_end:
            abn_detail = f" (`{', '.join(abn_files[:3])}`)" if abn_files else ""
            session_notes.append(
                (
                    "- **Interrupted Session Flag in "
                    f"{len(abn_files) if abn_files else 1}"
                    " of "
                    f"{total_files}"
                    " file(s)"
                    f"{abn_detail}"
                    ":** The clinician tablet session closed without a formal "
                    "'End Session' click (e.g., wireless disconnect). All `"
                    f"{complete_td}"
                    "/"
                    f"{total_td}"
                    "` exported recordings remain intact."
                )
            )
        if not fully_read:
            session_notes.append(
                (
                    "- **Partial Session Readout Status in "
                    f"{len(nfr_files) if nfr_files else 1}"
                    " of "
                    f"{total_files}"
                    " file(s):** Partial device interrogation during a brief "
                    "visit."
                )
            )
        if read_all_incomplete and read_all_status.upper() not in (
            "COMPLETED",
            "NOT_STARTED",
            "NONE",
            "",
        ):
            session_notes.append(
                (
                    "- **Interrupted Historical Log Transfer (`ReadAllStatus = "
                    f"{read_all_status}"
                    "`):** A historical diagnostic buffer transfer was "
                    "interrupted before reaching `COMPLETED`."
                )
            )
        if n_cens_snap > 0:
            session_notes.append(
                (
                    "- **Snapshot FFT Upper-Passband Masking (`"
                    f"{n_cens_snap}"
                    "` event(s)):** Standard firmware negative placeholders "
                    "above the anti-aliasing filter cutoff (`>74 Hz`) were "
                    "automatically masked to `NaN`."
                )
            )

        has_recording_defects = (len(flagged) > 0) or (
            len(recording_defects) > 0
        )
        critical_hw_alerts = []
        folded_hw_alerts = []
        if isinstance(triage_report, dict):
            for alert in triage_report.get("alerts") or []:
                if not isinstance(alert, dict):
                    continue
                if alert.get("category") == "ecg_pocket":
                    continue
                if alert.get("severity") == "critical":
                    if include_critical_triage:
                        critical_hw_alerts.append(alert)
                    continue
                folded_hw_alerts.append(alert)

        n_crit = len(critical_hw_alerts)
        n_hw = len(folded_hw_alerts)
        comp_col = (
            "green"
            if (complete_td == total_td and not has_recording_defects)
            else "blue"
        )
        badge_parts = [
            f":{comp_col}-badge[{complete_td}/{total_td} "
            "TD Recordings Complete]"
        ]
        if has_recording_defects and len(flagged) > 0:
            badge_parts.append(
                f":orange-badge[{len(flagged)} Flagged Recording(s)]"
            )
        if n_crit > 0:
            badge_parts.append(f":red-badge[{n_crit} Critical Alert(s)]")
        if n_hw > 0:
            badge_parts.append(f":orange-badge[{n_hw} Hardware Notice(s)]")
        exp_label = (
            ":material/assignment: View Recording & Packet Integrity Details · "
            + " · ".join(badge_parts)
        )

        def _render_integrity_body() -> None:
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Interrupted Session Flag",
                abn_val_str,
                delta=abn_delta_str,
                delta_color="off",
                help=help_abnormal,
            )
            c2.metric(
                "Session Readout Status",
                fr_val_str,
                delta=fr_delta_str,
                delta_color="off",
                help=help_fully_read,
            )
            c3.metric(
                "Complete Recordings",
                f"{complete_td}/{total_td}",
                delta=td_delta_str,
                delta_color="off",
                help=help_complete_td,
            )

            if critical_hw_alerts or folded_hw_alerts:
                st.divider()
                st.markdown("**Hardware & Lead Impedance Advisories:**")
                for crit_al in critical_hw_alerts:
                    crit_title = tr_text(
                        str(crit_al.get("title", "Clinical Notice"))
                    )
                    crit_detail = tr_text(str(crit_al.get("detail", "")))
                    st.markdown(
                        f"- :red-badge[:material/emergency_home: "
                        f"{crit_title}] {crit_detail}"
                    )
                for hw_al in folded_hw_alerts:
                    hw_title = tr_text(
                        str(hw_al.get("title", "Clinical Notice"))
                    )
                    hw_detail = tr_text(str(hw_al.get("detail", "")))
                    st.markdown(
                        f"- :orange-badge[:material/warning: {hw_title}] "
                        f"{hw_detail}"
                    )

            if recording_defects:
                st.divider()
                st.markdown(
                    "**Flagged Recording Integrity Alerts:**\n"
                    + "\n".join(recording_defects)
                )

            if session_notes:
                st.divider()
                st.markdown(
                    (
                        "**Informational Session & Firmware Metadata Notes "
                        "(No Missing Recording Data):**\n"
                    )
                    + "\n".join(session_notes)
                )

            if breakdown:
                st.markdown("**Per-Modality Packet & SQC Summary:**")
                self.display_readonly_dataframe(
                    pd.DataFrame(breakdown), key="preflight_modality_breakdown"
                )

            if flagged:
                st.markdown(
                    (
                        "**Flagged Channel-Recordings (Packet Drops, "
                        "Stim-Switch Gaps, or SQC Artifacts):**"
                    )
                )
                self.display_readonly_dataframe(
                    pd.DataFrame(flagged), key="preflight_flagged_recordings"
                )

        if inline:
            st.markdown(
                tr_text(
                    ":material/assignment: **Recording & Packet Integrity "
                    "Summary**"
                )
            )
            _render_integrity_body()
        else:
            with st.expander(exp_label, expanded=False):
                _render_integrity_body()

    def display_brainsense_lfp(self, plot_data, use_subplots=True):
        """

        Plot BrainSense LFP data (output from
        DataProcessor.prepare_plotting_brainsense_lfp_data).
        - Left LFP: blue line
        - Right LFP: red line
        - Amplitude: dashed lines (secondary y-axis)
        - Upper/Lower limits: thick, semi-transparent lines (light blue for
          left, light red for right)
        - Multiple records: use color variations for each record
        If use_subplots is True, plot Left/Right LFP and Amplitude in vertical
        subplots.

        """

        left_palette = ("#0072B2", "#009E73", "#56B4E9", "#334155")
        right_palette = ("#D55E00", "#E69F00", "#CC79A7", "#0F766E")

        hemispheres = ["Left", "Right"]
        subplot_titles = []
        for hemi in hemispheres:
            subplot_titles.append(f"<b>{hemi} LFP</b>")
            subplot_titles.append(f"{hemi} Stim Amplitude (mA)")

        if use_subplots:
            fig = make_subplots(
                rows=4,
                cols=1,
                subplot_titles=subplot_titles,
                shared_xaxes=True,
                vertical_spacing=0.045,
                row_heights=[0.72, 0.28, 0.72, 0.28],
            )
        else:
            fig = go.Figure()

        for idx, record in enumerate(plot_data):
            key = record["key"]
            sample_rate = DataProcessor.safe_sample_rate_hz(
                record.get("SampleRateInHz"), default=2.0
            )
            n_points = (
                len(record["Left_LFP"])
                if record.get("Left_LFP")
                else len(record.get("Right_LFP") or [])
            )
            raw_ticks = record.get("TicksInSec")
            if isinstance(raw_ticks, list) and len(raw_ticks) == n_points:
                ticks = raw_ticks
            else:
                ticks = [i / sample_rate for i in range(n_points)]

            left_color = left_palette[idx % len(left_palette)]
            right_color = right_palette[idx % len(right_palette)]
            left_amp_color = self.to_rgba(left_color, 0.7)
            right_amp_color = self.to_rgba(right_color, 0.7)

            if use_subplots:
                # Left LFP (row 1)
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Left_LFP"],
                        mode="lines",
                        name=f"{key} | Left LFP",
                        line=dict(color=left_color, width=2),
                        connectgaps=False,
                    ),
                    row=1,
                    col=1,
                )
                # Left Amplitude (row 2)
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Left_mA"],
                        mode="lines",
                        name=f"{key} | Left Amplitude",
                        line=dict(color=left_amp_color, width=2, dash="dash"),
                        connectgaps=False,
                    ),
                    row=2,
                    col=1,
                )
                # Right LFP (row 3)
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Right_LFP"],
                        mode="lines",
                        name=f"{key} | Right LFP",
                        line=dict(color=right_color, width=2),
                        connectgaps=False,
                    ),
                    row=3,
                    col=1,
                )
                # Right Amplitude (row 4)
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Right_mA"],
                        mode="lines",
                        name=f"{key} | Right Amplitude",
                        line=dict(color=right_amp_color, width=2, dash="dash"),
                        connectgaps=False,
                    ),
                    row=4,
                    col=1,
                )
            else:
                # Plot all on shared axes with secondary y for amplitude
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Left_LFP"],
                        mode="lines",
                        name=f"{key} | Left LFP",
                        line=dict(color=left_color, width=2),
                        yaxis="y1",
                        connectgaps=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Right_LFP"],
                        mode="lines",
                        name=f"{key} | Right LFP",
                        line=dict(color=right_color, width=2),
                        yaxis="y1",
                        connectgaps=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Left_mA"],
                        mode="lines",
                        name=f"{key} | Left Amplitude",
                        line=dict(color=left_amp_color, width=2, dash="dash"),
                        yaxis="y2",
                        connectgaps=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=ticks,
                        y=record["Right_mA"],
                        mode="lines",
                        name=f"{key} | Right Amplitude",
                        line=dict(color=right_amp_color, width=2, dash="dash"),
                        yaxis="y2",
                        connectgaps=False,
                    )
                )

        if use_subplots:
            for idx, ann in enumerate(fig.layout.annotations):
                if idx % 2 == 0:
                    ann.font = dict(size=13, color="#1e293b")
                else:
                    ann.font = dict(size=11, color="#64748b")
            fig.update_layout(
                title="BrainSense LFP and Amplitude (Subplots)",
                height=960,
                width=765,
                hovermode="x unified",
                legend=dict(
                    title="Legend",
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.2,
                ),
                margin=dict(t=80, b=50),
            )
            fig.update_xaxes(showticklabels=False, row=1, col=1)
            fig.update_xaxes(showticklabels=False, row=2, col=1)
            fig.update_xaxes(showticklabels=False, row=3, col=1)
            fig.update_xaxes(
                title_text="Time (seconds)", showticklabels=True, row=4, col=1
            )
            fig.update_yaxes(
                title_text="Left LFP (a.u.)",
                title_font=dict(size=12),
                row=1,
                col=1,
            )
            fig.update_yaxes(
                title_text="Left Amplitude (mA)",
                title_font=dict(size=10),
                tickfont=dict(size=10),
                zeroline=True,
                row=2,
                col=1,
            )
            fig.update_yaxes(
                title_text="Right LFP (a.u.)",
                title_font=dict(size=12),
                row=3,
                col=1,
            )
            fig.update_yaxes(
                title_text="Right Amplitude (mA)",
                title_font=dict(size=10),
                tickfont=dict(size=10),
                zeroline=True,
                row=4,
                col=1,
            )
        else:
            fig.update_layout(
                title="BrainSense LFP and Amplitude",
                xaxis=dict(title="Time (seconds)"),
                yaxis=dict(title="LFP (a.u.)"),
                yaxis2=dict(
                    title="Amplitude (mA)", overlaying="y", side="right"
                ),
                legend=dict(
                    title="Legend",
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.2,
                ),
                height=500,
                hovermode="x unified",
            )

        self._render_and_capture_plotly(
            fig,
            width="stretch",
            config=PLOTLY_CONFIG,
            key="brainsense_lfp_main_fig",
        )

        # Automated mA Dose-Response Beta Suppression Curve for
        # standalone BrainSenseLfp records
        for idx, record in enumerate(plot_data):
            r_key = str(record.get("key", f"Rec_{idx + 1}"))
            sr = DataProcessor.safe_sample_rate_hz(
                record.get("SampleRateInHz"), default=2.0
            )
            for h_name, l_col, m_col in (
                ("Left", "Left_LFP", "Left_mA"),
                ("Right", "Right_LFP", "Right_mA"),
            ):
                if (
                    l_col in record
                    and m_col in record
                    and record[l_col]
                    and record[m_col]
                ):
                    dr = DataProcessor.compute_streaming_dose_response(
                        lfp_vec=record[l_col],
                        ma_vec=record[m_col],
                        fs_lfp=sr,
                    )
                    if dr.get("has_titration"):
                        r_lbl = self._format_channel_tab_label(
                            r_key, f"{h_name} Hemisphere"
                        )
                        self._render_streaming_dose_response_card(
                            dr,
                            hemi_label=r_lbl,
                            key_prefix=f"bs_lfp_dr_{idx}_{h_name}",
                        )
        lfp_ch_labels = [
            f"{h_n} Hemisphere"
            for r_obj in (plot_data or [])
            if isinstance(r_obj, dict)
            for h_n, l_c in (("Left", "Left_LFP"), ("Right", "Right_LFP"))
            if l_c in r_obj and r_obj[l_c]
        ]
        if lfp_ch_labels:
            self._render_streaming_clinical_findings_panel(
                channel_labels=list(dict.fromkeys(lfp_ch_labels)),
                key_prefix="bs_lfp_ctx",
            )
        return fig

    @staticmethod
    def _render_streaming_clinical_findings_panel(
        channel_labels: list[str],
        key_prefix: str = "bs_stream_ctx",
    ) -> None:
        """Render ON-state bedside therapeutic range & side-effect log."""
        clean_labels = [
            str(c).strip() for c in channel_labels if str(c).strip()
        ]
        if not clean_labels:
            return
        raw_store = st.session_state.get(KEY_STREAMING_CLINICAL_FINDINGS)
        findings_map: dict[str, dict[str, Any]] = (
            dict(raw_store) if isinstance(raw_store, dict) else {}
        )
        has_any_saved = bool(findings_map)
        with st.expander(
            tr_text(
                ":material/tune: ON-State Therapeutic Range & Side-Effect Log"
            ),
            expanded=has_any_saved,
        ):
            st.caption(
                tr_text(
                    "Log bedside clinical effect onset, limiting side-effect "
                    "threshold, and therapeutic window (`TW = SE − Effect`) "
                    "during ON-state streaming; saved entries sync directly "
                    "into the Data Summary."
                )
            )
            ch_sel_k = f"{key_prefix}_stream_ctx_ch"
            sel_ch = (
                clean_labels[0]
                if len(clean_labels) == 1
                else str(
                    st.selectbox(
                        tr_text("Hemisphere / Channel"),
                        options=clean_labels,
                        key=ch_sel_k,
                    )
                )
            )
            raw_prev = findings_map.get(sel_ch)
            prev_entry: dict[str, Any] = (
                raw_prev if isinstance(raw_prev, dict) else {}
            )
            raw_slug = "".join(
                c if c.isalnum() else "_" for c in sel_ch.lower()
            )[:20]
            ch_slug = f"{raw_slug}_{compute_text_digest(sel_ch)[:8]}"
            med_k = f"{key_prefix}_stream_ctx_med_{ch_slug}"
            eff_k = f"{key_prefix}_stream_ctx_eff_{ch_slug}"
            se_k = f"{key_prefix}_stream_ctx_se_{ch_slug}"
            setype_k = f"{key_prefix}_stream_ctx_setype_{ch_slug}"
            note_k = f"{key_prefix}_stream_ctx_note_{ch_slug}"
            flash_k = f"{key_prefix}_stream_ctx_flash_{ch_slug}"

            def _safe_ma_val(raw_v: Any) -> float | None:
                if not isinstance(raw_v, (int, float)) or isinstance(
                    raw_v, bool
                ):
                    return None
                f_v = float(raw_v)
                if not np.isfinite(f_v):
                    return None
                return min(10.0, max(0.0, f_v))

            med_opts = list(STREAMING_MED_STATE_OPTIONS)
            prev_med = str(prev_entry.get("med_state") or med_opts[0])
            med_idx = med_opts.index(prev_med) if prev_med in med_opts else 0
            se_opts = list(BEDSIDE_SIDE_EFFECT_TYPES)
            prev_se_t = str(prev_entry.get("se_type") or "")
            se_idx = se_opts.index(prev_se_t) if prev_se_t in se_opts else 0

            def _clear_stream_flash() -> None:
                st.session_state.pop(flash_k, None)

            r1c1, r1c2, r1c3 = st.columns(3)
            with r1c1:
                med_val = str(
                    st.selectbox(
                        tr_text("Medication State"),
                        options=med_opts,
                        index=med_idx,
                        format_func=tr_text,
                        key=med_k,
                        on_change=_clear_stream_flash,
                    )
                )
            with r1c2:
                eff_val = st.number_input(
                    tr_text("Effect Onset (mA)"),
                    min_value=0.0,
                    max_value=10.0,
                    step=0.1,
                    value=_safe_ma_val(prev_entry.get("effect_ma")),
                    format="%.1f",
                    key=eff_k,
                    on_change=_clear_stream_flash,
                )
            with r1c3:
                se_val = st.number_input(
                    tr_text("Side-Effect Thr (mA)"),
                    min_value=0.0,
                    max_value=10.0,
                    step=0.1,
                    value=_safe_ma_val(prev_entry.get("se_ma")),
                    format="%.1f",
                    key=se_k,
                    on_change=_clear_stream_flash,
                )

            r2c1, r2c2 = st.columns([5, 7])
            with r2c1:
                se_type_val = str(
                    st.selectbox(
                        tr_text("Limiting Side-Effect Type"),
                        options=se_opts,
                        index=se_idx,
                        format_func=lambda s: tr_text(s) if s else "—",
                        key=setype_k,
                        on_change=_clear_stream_flash,
                    )
                )
            with r2c2:
                note_val = str(
                    st.text_input(
                        tr_text("Clinical Observation (Optional)"),
                        value=str(prev_entry.get("note") or ""),
                        key=note_k,
                        on_change=_clear_stream_flash,
                        placeholder=tr_text(
                            "e.g., Rigidity improved at 1.6 mA; mild "
                            "dysarthria at 3.2 mA"
                        ),
                    )
                ).strip()

            eff_f = _safe_ma_val(eff_val)
            se_f = _safe_ma_val(se_val)
            if eff_f is not None and se_f is not None:
                tw_val = se_f - eff_f
                st.caption(
                    tr_text(
                        ":material/fact_check: **Therapeutic Window "
                        "(`TW = SE − Effect`):** `{0} mA`"
                    ).format(f"{tw_val:.1f}")
                )

            bc1, bc2, bc3 = st.columns([4.5, 2.5, 5])
            with bc1:
                save_clicked = st.button(
                    tr_text(":material/playlist_add: Update Data Summary"),
                    key=f"{key_prefix}_stream_ctx_save_{ch_slug}",
                    width="stretch",
                )
            with bc2:
                clear_clicked = (
                    st.button(
                        tr_text(":material/delete_outline: Clear"),
                        key=f"{key_prefix}_stream_ctx_clear_{ch_slug}",
                        width="stretch",
                    )
                    if sel_ch in findings_map
                    else False
                )
            with bc3:
                bc3_ph = st.empty()

            if save_clicked:
                if (
                    eff_f is None
                    and se_f is None
                    and not se_type_val
                    and not note_val
                ):
                    st.session_state[flash_k] = "empty"
                else:
                    entry_obj: dict[str, Any] = {
                        "channel": sel_ch,
                        "med_state": med_val,
                        "effect_ma": eff_f,
                        "se_ma": se_f,
                        "se_type": se_type_val,
                        "note": note_val,
                    }
                    findings_map[sel_ch] = entry_obj
                    st.session_state[KEY_STREAMING_CLINICAL_FINDINGS] = (
                        findings_map
                    )
                    st.session_state[flash_k] = "saved"
                    st.rerun()
            elif clear_clicked:
                findings_map.pop(sel_ch, None)
                st.session_state[KEY_STREAMING_CLINICAL_FINDINGS] = findings_map
                for w_k in (med_k, eff_k, se_k, setype_k, note_k, flash_k):
                    st.session_state.pop(w_k, None)
                st.rerun()

            fl = str(st.session_state.get(flash_k) or "")
            if fl == "saved":
                bc3_ph.caption(
                    tr_text(
                        ":material/check_circle: Saved & synced to Data "
                        "Summary."
                    )
                )
            elif fl == "empty":
                bc3_ph.caption(
                    tr_text(
                        ":material/info: Enter Effect/Side-Effect mA or a "
                        "note first."
                    )
                )

    def _render_streaming_dose_response_card(
        self,
        dose_res: dict,
        hemi_label: str = "Channel",
        key_prefix: str = "stream_dr",
        td_recompute_fn=None,
    ):
        """

        Render interactive mA Dose-Response Beta Suppression Curve (%
        Suppression / mA,
        Imin Onset, Imax Plateau, and Suggested Dual-Threshold aDBS LFP
        Window).

        Methodological Note (Published Literature vs. LFP Curve Heuristic):
        - Published studies confirm that STN beta LFP power decreases
          dose-dependently with stimulation
          amplitude and saturates into a plateau at clinically effective
          amplitudes (Feldmann et al. 2021,
          Brain Sci; Kehnemouyi et al. 2021, Brain Commun).
        - In clinical trials (ADAPT-PD, Bronte-Stewart et al.; Stanslaski et al.
          2024, npj Parkinsons Dis;
          Medtronic Compendium), clinical Imin and Imax are set at the bedside
          by combining the motor exam
          (rigidity/bradykinesia relief vs. side-effect threshold) with the LFP
          levels at those two currents.
        - Because Percept JSON exports do not store bedside UPDRS scores, the
          default ED20 (>=20% drop)
          and ED75 (>=75% of peak suppression) markers are signal-processing
          curve landmarks estimating
          onset and plateau knee.
        - For both On-Chip LFP (`2 Hz` / `20 Hz`) and `250 Hz` Time-Domain
          sensing (`td_250hz`), causal hardware averaging-block attribution
          (`>= 6 s` [`2 × 3 s`] hold guarantees a tick) and all-sample plateau
          `Mean ± SEM` (with `Step Median` and dwell-confidence markers)
          preserve non-monotonic `< 0%` enhancement and supra-peak rebounds.

        """
        if not isinstance(dose_res, dict) or not dose_res.get("has_titration"):
            return
        steps = dose_res.get("steps", [])
        if len(steps) < 2:
            return

        with st.container(border=True):
            f_hz = dose_res.get("freq_hz")
            r_hz = dose_res.get("rate_hz")
            pw_us = dose_res.get("pulse_width_us")
            t_dir = dose_res.get("titration_direction", "step_up")
            fs_lfp_val = float(dose_res.get("fs_lfp") or 2.0)
            fft_sz = int(dose_res.get("fft_size") or 256)
            fft_df = float(
                dose_res.get("fft_bin_hz") or round(250.0 / max(fft_sz, 1), 2)
            )
            fs_lfp_lbl = (
                f"{fs_lfp_val:.0f} Hz"
                if abs(fs_lfp_val - round(fs_lfp_val)) < 0.05
                else f"{fs_lfp_val:.1f} Hz"
            )
            meta_badges = []
            if f_hz is not None:
                meta_badges.append(f"FOI {f_hz:.2f} Hz")
            meta_badges.append(
                f"{fft_sz}-pt FFT (Δf {fft_df:.2f} Hz · {fs_lfp_lbl} LFP)"
            )
            if r_hz is not None:
                meta_badges.append(f"Stim {r_hz:.0f} Hz")
            if pw_us is not None:
                meta_badges.append(f"PW {pw_us:.0f} µs")
            if t_dir == "step_down":
                meta_badges.append("Step-Down Amplitude Titration")
            elif t_dir == "multi_pass":
                meta_badges.append("Multi-Pass Amplitude Titration")
            badge_str = (
                f" &nbsp; :blue-badge[{' · '.join(meta_badges)}]"
                if meta_badges
                else ""
            )
            dr_hdr_col, dr_tune_col = st.columns(
                [8.5, 3.5], vertical_alignment="center"
            )
            imin = dose_res.get("i_min_ma")
            imax = dose_res.get("i_max_ma")
            imin_supp = dose_res.get("i_min_suppression_pct")
            imax_supp = dose_res.get("i_max_suppression_pct")
            b_ma = dose_res.get("baseline_ma", 0.0)
            b_lfp = dose_res.get("baseline_lfp", 0.0)
            max_tested_ma = dose_res.get("max_tested_ma", steps[-1]["ma_level"])
            sug_up = dose_res.get("suggested_upper_lfp", 0.0)
            sug_lo = dose_res.get("suggested_lower_lfp", 0.0)
            max_supp = dose_res.get("max_suppression_pct", 0.0)
            peak_ma = dose_res.get("peak_suppression_ma", max_tested_ma)
            step_by_ma = {round(float(s["ma_level"]), 2): s for s in steps}
            step_ma_list = [round(float(s["ma_level"]), 2) for s in steps]
            cliff_mode = dose_res.get("cliff_mode")
            imin_badge_lbl = (
                "Pre-Cliff Step"
                if cliff_mode == "terminal_cliff_bracket"
                else "≥20% Drop"
            )
            imax_badge_lbl = (
                "Post-Onset Knee"
                if cliff_mode == "post_onset_knee"
                else (
                    "Peak Step"
                    if cliff_mode == "terminal_cliff_bracket"
                    else "≥75% Max Effect"
                )
            )
            with dr_tune_col:
                with self._popover_or_expander(
                    ":material/tune: $I_{\\text{min}}$ / "
                    "$I_{\\text{max}}$ Strategy"
                ):
                    dr_strategy = st.radio(
                        "$I_{\\text{min}}$ / $I_{\\text{max}}$ "
                        "Selection Strategy",
                        options=[
                            (
                                "LFP Curve Landmarks (ED20 Onset / ED75 "
                                "Plateau Knee)"
                            ),
                            (
                                "Peak Suppression Step as $I_{\\text{max}}$ "
                                "(with 50% $I_{\\text{max}}$ as "
                                "$I_{\\text{min}}$)"
                            ),
                            (
                                "Manual Clinician Step Selection (Choose "
                                "Tested mA)"
                            ),
                        ],
                        index=0,
                        key=f"{key_prefix}_dr_strategy",
                        help=(
                            "In clinical trials (ADAPT-PD, Bronte-Stewart "
                            "et al.; Stanslaski et al. 2024; Feldmann et "
                            "al. 2021), clinical Imin and Imax are "
                            "chosen by combining the bedside motor exam "
                            "(rigidity relief vs side-effect ceiling) with "
                            "the LFP suppression curve. Because Percept "
                            "JSON exports do not store bedside UPDRS "
                            "scores, 'LFP Curve Landmarks' estimates onset "
                            "(≥20% drop) and plateau knee (≥75% of peak "
                            "drop) from the LFP curve, or you can select "
                            "the exact clinical mA steps below."
                        ),
                    )
                    if "Peak Suppression Step" in str(dr_strategy):
                        imax = float(peak_ma)
                        target_imin = 0.5 * float(peak_ma)
                        cand_imins = [m for m in step_ma_list if m < imax] or [
                            step_ma_list[0]
                        ]
                        imin = float(
                            min(cand_imins, key=lambda m: abs(m - target_imin))
                        )
                        imin_badge_lbl = "~50% I<sub>max</sub>"
                        imax_badge_lbl = "Peak Step"
                    elif "Manual Clinician Step" in str(dr_strategy):
                        def_imin_idx = (
                            step_ma_list.index(round(float(imin), 2))
                            if (
                                imin is not None
                                and round(float(imin), 2) in step_ma_list
                            )
                            else 0
                        )
                        def_imax_idx = (
                            step_ma_list.index(round(float(imax), 2))
                            if (
                                imax is not None
                                and round(float(imax), 2) in step_ma_list
                            )
                            else (len(step_ma_list) - 1)
                        )
                        imin = float(
                            st.selectbox(
                                "Clinical $I_{\\text{min}}$ Step (mA)",
                                options=step_ma_list,
                                index=def_imin_idx,
                                format_func=lambda m: (
                                    f"{m:.2f}"
                                    " mA (LFP: "
                                    f"{step_by_ma[m]['mean_lfp']:.1f}"
                                    " a.u., "
                                    f"""{
                                        (
                                            -float(
                                                step_by_ma[m]["suppression_pct"]
                                            )
                                            + 0.0
                                        ):+.1f}"""
                                    "%)"
                                ),
                                key=f"{key_prefix}_manual_imin",
                            )
                        )
                        imax = float(
                            st.selectbox(
                                "Clinical $I_{\\text{max}}$ Step (mA)",
                                options=step_ma_list,
                                index=def_imax_idx,
                                format_func=lambda m: (
                                    f"{m:.2f}"
                                    " mA (LFP: "
                                    f"{step_by_ma[m]['mean_lfp']:.1f}"
                                    " a.u., "
                                    f"""{
                                        (
                                            -float(
                                                step_by_ma[m]["suppression_pct"]
                                            )
                                            + 0.0
                                        ):+.1f}"""
                                    "%)"
                                ),
                                key=f"{key_prefix}_manual_imax",
                            )
                        )
                        imin_badge_lbl = "Clinician I<sub>min</sub>"
                        imax_badge_lbl = "Clinician I<sub>max</sub>"
                    is_override_strat = "Peak Suppression Step" in str(
                        dr_strategy
                    ) or "Manual Clinician Step" in str(dr_strategy)
                    if is_override_strat:
                        s_min = step_by_ma[round(float(imin or 0.0), 2)]
                        sug_up = float(s_min["mean_lfp"])
                        imin_supp = float(s_min["suppression_pct"])
                        s_max = step_by_ma[round(float(imax or 0.0), 2)]
                        sug_lo = float(s_max["mean_lfp"])
                        imax_supp = float(s_max["suppression_pct"])
            raw_tit_cache = st.session_state.get(KEY_STREAMING_TITRATION_CACHE)
            tit_cache: dict[str, dict[str, Any]] = (
                dict(raw_tit_cache) if isinstance(raw_tit_cache, dict) else {}
            )
            tit_cache[str(hemi_label)] = {
                "channel_label": str(hemi_label),
                "foi_hz": float(f_hz)
                if isinstance(f_hz, (int, float))
                else None,
                "baseline_ma": float(b_ma),
                "max_tested_ma": float(max_tested_ma),
                "peak_supp_pct": float(max_supp),
                "peak_ma": float(peak_ma),
                "i_min_ma": (
                    float(imin) if isinstance(imin, (int, float)) else None
                ),
                "i_max_ma": (
                    float(imax) if isinstance(imax, (int, float)) else None
                ),
                "upper_lfp": float(sug_up),
                "lower_lfp": float(sug_lo),
            }
            st.session_state[KEY_STREAMING_TITRATION_CACHE] = tit_cache
            with dr_hdr_col:
                st.markdown(
                    (
                        "**:material/trending_down: Automated `mA` "
                        "Dose-Response Beta Suppression Curve — "
                        f"{hemi_label}"
                        "**"
                        f"{badge_str}"
                    )
                )

            def _render_dr_body(
                cur_steps: list,
                cur_b_ma: float,
                cur_b_lfp: float,
                cur_max_tested_ma: float,
                cur_imin,
                cur_imax,
                cur_imin_supp,
                cur_imax_supp,
                cur_sug_up: float,
                cur_sug_lo: float,
                cur_max_supp: float,
                cur_peak_ma: float,
                cur_imin_badge: str,
                cur_imax_badge: str,
                unit_str: str = "a.u.",
                val_fmt: str = ".1f",
                y_axis_title: str = "Mean LFP Power (a.u.)",
                trace_name: str = "Steady-State LFP ± SEM (a.u.)",
                sub_hover_label: str = "Step Median",
                mapped_au_pair: tuple = None,
                plot_key_suffix: str = "2hz",
                cur_context_blocks: list | None = None,
            ):
                imin_s = (
                    f"{cur_imin:.2f} mA"
                    if cur_imin is not None
                    else "Not Reached"
                )
                imax_s = (
                    f"{cur_imax:.2f} mA"
                    if cur_imax is not None
                    else "Not Reached"
                )
                imin_pct_s = (
                    f" ({(-float(cur_imin_supp) + 0.0):+.1f}%)"
                    if cur_imin_supp is not None
                    else ""
                )
                imax_pct_s = (
                    f" ({(-float(cur_imax_supp) + 0.0):+.1f}%)"
                    if cur_imax_supp is not None
                    else ""
                )
                b_lfp_s = (
                    (
                        f"{cur_b_lfp:{val_fmt}}"
                        " "
                        f"{unit_str}"
                        " (≈ "
                        f"{0.01 * cur_b_lfp:.2f}"
                        " µV²)"
                    )
                    if unit_str == "a.u."
                    else f"{cur_b_lfp:{val_fmt}} {unit_str}"
                )
                if mapped_au_pair is not None:
                    up_s = (
                        "<b>"
                        f"{cur_sug_up:{val_fmt}}"
                        " "
                        f"{unit_str}"
                        "</b> (≈ <b>"
                        f"{mapped_au_pair[0]:.1f}"
                        " a.u.</b>)"
                    )
                    lo_s = (
                        "<b>"
                        f"{cur_sug_lo:{val_fmt}}"
                        " "
                        f"{unit_str}"
                        "</b> (≈ <b>"
                        f"{mapped_au_pair[1]:.1f}"
                        " a.u.</b>)"
                    )
                else:
                    up_s = (
                        "<b>"
                        f"{cur_sug_up:{val_fmt}}"
                        " a.u.</b> (≈ "
                        f"{0.01 * cur_sug_up:.2f}"
                        " µV²)"
                    )
                    lo_s = (
                        "<b>"
                        f"{cur_sug_lo:{val_fmt}}"
                        " a.u.</b> (≈ "
                        f"{0.01 * cur_sug_lo:.2f}"
                        " µV²)"
                    )
                bl_lfp_lbl = tr_text("Baseline LFP:")
                tested_rng_lbl = tr_text(
                    f"Tested {cur_b_ma:.2f}–{cur_max_tested_ma:.2f} mA"
                )
                sug_up_lbl = tr_text("Suggested Adaptive Upper:")
                sug_lo_lbl = tr_text("Suggested Adaptive Lower:")
                peak_at_lbl = tr_text("Peak at")
                max_tst_lbl = tr_text("Max tested:")
                pk_bdg_lbl = tr_text(
                    f"at {cur_peak_ma:.2f} mA · {len(cur_steps)} Steps"
                )
                bl_step_lbl = tr_text("Baseline Step (I<sub>0</sub>)")
                ref_bdg_lbl = tr_text("Reference")
                onset_step_lbl = tr_text("Response Onset (I<sub>min</sub>)")
                knee_step_lbl = tr_text("Plateau Knee (I<sub>max</sub>)")
                peak_supp_lbl = tr_text("Peak Suppression")
                imin_tip_lbl = html.escape(
                    tr_text(
                        "Lowest stimulation step achieving ≥20% beta LFP drop "
                        "below baseline I0 (or clinician-selected Imin). "
                        "Defines the Suggested Upper aDBS LFP Threshold."
                    )
                )
                imax_tip_lbl = html.escape(
                    tr_text(
                        "First stimulation step achieving ≥75% of the maximum "
                        "observed beta suppression (elbow/knee of the "
                        "dose-response curve where higher mA yields "
                        "diminishing LFP reduction, or clinician-selected "
                        "Imax). Defines Suggested Lower aDBS LFP Threshold."
                    )
                )
                ui_frags = load_html_fragments("templates/ui_components.html")
                st.markdown(
                    render_html_template(
                        ui_frags["streaming_titration_kpi_grid"],
                        bl_step_lbl=bl_step_lbl,
                        ref_bdg_lbl=ref_bdg_lbl,
                        cur_b_ma=f"{cur_b_ma:.2f}",
                        bl_lfp_lbl=bl_lfp_lbl,
                        b_lfp_s=b_lfp_s,
                        tested_rng_lbl=tested_rng_lbl,
                        imin_tip_lbl=imin_tip_lbl,
                        onset_step_lbl=onset_step_lbl,
                        cur_imin_badge_lbl=tr_text(str(cur_imin_badge)),
                        imin_s=imin_s,
                        imin_pct_s=imin_pct_s,
                        sug_up_lbl=sug_up_lbl,
                        up_s=up_s,
                        imax_tip_lbl=imax_tip_lbl,
                        knee_step_lbl=knee_step_lbl,
                        cur_imax_badge_lbl=tr_text(str(cur_imax_badge)),
                        imax_s=imax_s,
                        imax_pct_s=imax_pct_s,
                        sug_lo_lbl=sug_lo_lbl,
                        lo_s=lo_s,
                        peak_supp_lbl=peak_supp_lbl,
                        pk_bdg_lbl=pk_bdg_lbl,
                        cur_max_supp=f"{cur_max_supp:.1f}",
                        peak_at_lbl=peak_at_lbl,
                        cur_peak_ma=f"{cur_peak_ma:.2f}",
                        max_tst_lbl=max_tst_lbl,
                        cur_max_tested_ma=f"{cur_max_tested_ma:.2f}",
                    ),
                    unsafe_allow_html=True,
                )

                ma_x = [float(s["ma_level"]) for s in cur_steps]
                lfp_y = [float(s["mean_lfp"]) for s in cur_steps]
                median_y = [
                    float(
                        s.get(
                            "median_lfp",
                            s.get("raw_median_uv", s["mean_lfp"]),
                        )
                    )
                    for s in cur_steps
                ]
                sem_y = [
                    float(s["sem_lfp"])
                    if s.get("sem_lfp") is not None
                    and np.isfinite(s["sem_lfp"])
                    else 0.0
                    for s in cur_steps
                ]
                supp_y = [float(s["suppression_pct"]) for s in cur_steps]
                approx_uv2_y = [0.01 * y for y in lfp_y]
                ramp_flags = [
                    bool(s.get("is_ramp_bin", False)) for s in cur_steps
                ]
                brief_flags = [
                    bool(s.get("is_brief_hold", False)) and not rf
                    for s, rf in zip(cur_steps, ramp_flags)
                ]
                mk_colors = [
                    "#FFFFFF" if (bf or rf) else "#2563EB"
                    for bf, rf in zip(brief_flags, ramp_flags)
                ]
                mk_symbols = [
                    "diamond" if rf else "circle" for rf in ramp_flags
                ]
                mk_sizes = [
                    8.5 if rf else (8.0 if bf else 8.5)
                    for bf, rf in zip(brief_flags, ramp_flags)
                ]
                hold_info = [
                    (
                        f"{float(s.get('duration_sec', 0.0)):.1f} s ("
                        f"{int(s.get('n_blocks', s.get('n_windows', 1)))} "
                        f"{'blocks' if 'n_blocks' in s else 'windows'} · "
                        + (
                            (
                                "Ramp Sweep "
                                + format(
                                    float(s.get("ramp_ma_min", s["ma_level"])),
                                    ".2f",
                                )
                                + "–"
                                + format(
                                    float(s.get("ramp_ma_max", s["ma_level"])),
                                    ".2f",
                                )
                                + " mA"
                            )
                            if s.get("is_ramp_bin", False)
                            else (
                                "Brief Hold"
                                if s.get("is_brief_hold", False)
                                else "Settled"
                            )
                        )
                        + ")"
                    )
                    for s in cur_steps
                ]
                lfp_custom = list(zip(median_y, sem_y, approx_uv2_y, hold_info))
                uv2_hover_suffix = (
                    " (≈ %{customdata[2]:.2f} µV²)"
                    if unit_str == "a.u."
                    else ""
                )

                fig_dr = make_subplots(specs=[[{"secondary_y": True}]])
                ctx_list = cur_context_blocks or []
                ctx_inc = [b for b in ctx_list if b.get("included", True)]
                ctx_exc = [b for b in ctx_list if not b.get("included", True)]
                if ctx_inc:
                    fig_dr.add_trace(
                        go.Scatter(
                            x=[float(b["ma"]) for b in ctx_inc],
                            y=[float(b["lfp"]) for b in ctx_inc],
                            mode="markers",
                            name="Raw Blocks (Included)",
                            marker=dict(
                                size=4.5,
                                color="rgba(37, 99, 235, 0.22)",
                                line=dict(width=0),
                            ),
                            hoverinfo="skip",
                        ),
                        secondary_y=False,
                    )
                if ctx_exc:
                    fig_dr.add_trace(
                        go.Scatter(
                            x=[float(b["ma"]) for b in ctx_exc],
                            y=[float(b["lfp"]) for b in ctx_exc],
                            mode="markers",
                            name="Transition / Excluded Blocks",
                            marker=dict(
                                size=4.8,
                                symbol="circle-open",
                                color="rgba(100, 116, 139, 0.50)",
                                line=dict(
                                    color="rgba(100, 116, 139, 0.50)",
                                    width=1.4,
                                ),
                            ),
                            hoverinfo="skip",
                        ),
                        secondary_y=False,
                    )
                fig_dr.add_trace(
                    go.Scatter(
                        x=ma_x,
                        y=lfp_y,
                        customdata=lfp_custom,
                        error_y=dict(
                            type="data",
                            array=sem_y,
                            visible=True,
                            color="#2563EB",
                        ),
                        mode="lines+markers",
                        name=trace_name,
                        line=dict(
                            color="#2563EB",
                            width=2.5,
                            shape="linear",
                        ),
                        marker=dict(
                            size=mk_sizes,
                            symbol=mk_symbols,
                            color=mk_colors,
                            line=dict(color="#2563EB", width=2.2),
                        ),
                        hovertemplate=(
                            "<b>"
                            f"{trace_name.split(' ±')[0]}"
                            ": %{y:"
                            f"{val_fmt}"
                            "} ± %{customdata[1]:"
                            f"{val_fmt}"
                            "} "
                            f"{unit_str}"
                            f"{uv2_hover_suffix}"
                            "</b><br>"
                            f"{sub_hover_label}"
                            ": %{customdata[0]:"
                            f"{val_fmt}"
                            "} "
                            f"{unit_str}"
                            "<br>Step Hold: %{customdata[3]}"
                            "<extra></extra>"
                        ),
                    ),
                    secondary_y=False,
                )
                if any(brief_flags):
                    fig_dr.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="markers",
                            name="Brief Hold (< 4 Blocks)",
                            marker=dict(
                                size=8,
                                color="#FFFFFF",
                                line=dict(color="#2563EB", width=2.2),
                            ),
                            hoverinfo="skip",
                        ),
                        secondary_y=False,
                    )
                if any(ramp_flags):
                    fig_dr.add_trace(
                        go.Scatter(
                            x=[None],
                            y=[None],
                            mode="markers",
                            name="Ramp Sweep (< 3 s/step)",
                            marker=dict(
                                size=8.5,
                                symbol="diamond",
                                color="#FFFFFF",
                                line=dict(color="#2563EB", width=2.2),
                            ),
                            hoverinfo="skip",
                        ),
                        secondary_y=False,
                    )
                fig_dr.add_trace(
                    go.Scatter(
                        x=ma_x,
                        y=supp_y,
                        mode="lines+markers",
                        name="Beta Suppression (% vs I<sub>0</sub>)",
                        line=dict(
                            color="#0D9488",
                            width=2.1,
                            dash="dot",
                            shape="linear",
                        ),
                        marker=dict(size=7, symbol="diamond", color="#0D9488"),
                        hovertemplate=(
                            "<b>Beta Suppression: %{y:.1f}%</b> vs "
                            "I<sub>0</sub><extra></extra>"
                        ),
                    ),
                    secondary_y=True,
                )

                lfp_tops = [y + s for y, s in zip(lfp_y, sem_y)]
                lfp_bots = [max(0.0, y - s) for y, s in zip(lfp_y, sem_y)]
                lfp_max = max(lfp_tops, default=1.0)
                lfp_min = min(lfp_bots, default=0.0)
                lfp_span = max(lfp_max - lfp_min, lfp_max * 0.25, 1e-3)
                y_hover_grid = list(np.linspace(max(0.0, lfp_min), lfp_max, 5))

                imin_f = float(cur_imin) if cur_imin is not None else None
                imax_f = float(cur_imax) if cur_imax is not None else None
                if (
                    imin_f is not None
                    and imax_f is not None
                    and abs(imax_f - imin_f) < 1e-6
                ):
                    fig_dr.add_vline(
                        x=imin_f,
                        line_dash="dash",
                        line_color="#059669",
                        line_width=2.0,
                    )
                    fig_dr.add_trace(
                        go.Scatter(
                            x=[imin_f] * len(y_hover_grid),
                            y=y_hover_grid,
                            mode="lines",
                            name=(
                                f"I<sub>min</sub> = I<sub>max</sub> = "
                                f"{imin_f:.2f} mA"
                            ),
                            line=dict(color="#059669", width=2.0, dash="dash"),
                            hovertemplate=(
                                "<b>I<sub>min</sub> = I<sub>max</sub> = "
                                f"{imin_f:.2f}"
                                " mA</b><br>Suggested Upper LFP: "
                                f"{cur_sug_up:{val_fmt}}"
                                " "
                                f"{unit_str}"
                                "<br>Suggested Lower LFP: "
                                f"{cur_sug_lo:{val_fmt}}"
                                " "
                                f"{unit_str}"
                                "<extra></extra>"
                            ),
                        ),
                        secondary_y=False,
                    )
                else:
                    if (
                        imin_f is not None
                        and imax_f is not None
                        and imax_f > imin_f
                    ):
                        fig_dr.add_vrect(
                            x0=imin_f,
                            x1=imax_f,
                            fillcolor="rgba(16, 185, 129, 0.07)",
                            line_width=0,
                            layer="below",
                        )
                    if imin_f is not None:
                        fig_dr.add_vline(
                            x=imin_f,
                            line_dash="dash",
                            line_color="#D97706",
                            line_width=1.8,
                        )
                        fig_dr.add_trace(
                            go.Scatter(
                                x=[imin_f] * len(y_hover_grid),
                                y=y_hover_grid,
                                mode="lines",
                                name=(
                                    f"I<sub>min</sub> = {imin_f:.2f} mA "
                                    f"({cur_imin_badge})"
                                ),
                                line=dict(
                                    color="#D97706", width=1.8, dash="dash"
                                ),
                                hovertemplate=(
                                    "<b>I<sub>min</sub> ("
                                    f"{cur_imin_badge}"
                                    "): "
                                    f"{imin_f:.2f}"
                                    " mA</b><br>Suggested Upper LFP: "
                                    f"{cur_sug_up:{val_fmt}}"
                                    " "
                                    f"{unit_str}"
                                    "<extra></extra>"
                                ),
                            ),
                            secondary_y=False,
                        )
                    if imax_f is not None:
                        fig_dr.add_vline(
                            x=imax_f,
                            line_dash="dash",
                            line_color="#059669",
                            line_width=1.8,
                        )
                        fig_dr.add_trace(
                            go.Scatter(
                                x=[imax_f] * len(y_hover_grid),
                                y=y_hover_grid,
                                mode="lines",
                                name=(
                                    f"I<sub>max</sub> = {imax_f:.2f} mA "
                                    f"({cur_imax_badge})"
                                ),
                                line=dict(
                                    color="#059669", width=1.8, dash="dash"
                                ),
                                hovertemplate=(
                                    "<b>I<sub>max</sub> ("
                                    f"{cur_imax_badge}"
                                    "): "
                                    f"{imax_f:.2f}"
                                    " mA</b><br>Suggested Lower LFP: "
                                    f"{cur_sug_lo:{val_fmt}}"
                                    " "
                                    f"{unit_str}"
                                    "<extra></extra>"
                                ),
                            ),
                            secondary_y=False,
                        )

                supp_max = max(supp_y, default=10.0)
                supp_min = min(supp_y, default=0.0)
                supp_span = max(supp_max - supp_min, 10.0)

                x_min = min(ma_x, default=0.0)
                x_max = max(ma_x, default=1.0)
                x_pad = max((x_max - x_min) * 0.10, 0.15)

                fig_dr.update_layout(
                    template="plotly_white",
                    height=350,
                    margin=dict(t=56, b=48, l=56, r=56),
                    hovermode="x unified",
                    dragmode="zoom",
                    xaxis=dict(
                        title=(
                            "Stimulation Amplitude Step (mA, Ramp Transitions "
                            "Excluded)"
                        ),
                        range=[x_min - x_pad, x_max + x_pad],
                        hoverformat=".2f",
                    ),
                    legend=dict(
                        orientation="h",
                        y=1.06,
                        yanchor="bottom",
                        x=0.5,
                        xanchor="center",
                        font=dict(size=11.5),
                    ),
                )
                fig_dr.update_yaxes(
                    title_text=y_axis_title,
                    range=[
                        max(0.0, lfp_min - lfp_span * 0.12),
                        lfp_max + lfp_span * 0.18,
                    ],
                    fixedrange=False,
                    secondary_y=False,
                )
                fig_dr.update_yaxes(
                    title_text="Beta Suppression (%)",
                    range=[
                        supp_min - supp_span * 0.12,
                        supp_max + supp_span * 0.18,
                    ],
                    zeroline=True,
                    zerolinecolor="rgba(148,163,184,0.45)",
                    zerolinewidth=1.0,
                    fixedrange=False,
                    secondary_y=True,
                )
                self._render_and_capture_plotly(
                    fig_dr,
                    width="stretch",
                    key=f"{key_prefix}_{plot_key_suffix}_plotly",
                    config=PLOTLY_CONFIG,
                )

            td_250 = dose_res.get("td_250hz")
            if isinstance(td_250, dict) and len(td_250.get("steps", [])) >= 2:
                tab0_lbl = (
                    ":material/memory: "
                    f"{fs_lfp_lbl}"
                    " Spectral Power (a.u. · "
                    f"{fft_sz}"
                    "-Point Window)"
                )
                tab1_lbl = (
                    ":material/graphic_eq: 250 Hz Sensing Time-Domain "
                    "Signal (µV_rms · "
                    f"{td_250.get('band_label', 'Target Band')}"
                    ")"
                )
                pin_key = f"{key_prefix}_td_tab_pinned"
                dr_tabs = st.tabs(
                    [tab0_lbl, tab1_lbl],
                    default=tab1_lbl if st.session_state.get(pin_key) else None,
                )
                with dr_tabs[0]:
                    _render_dr_body(
                        cur_steps=steps,
                        cur_b_ma=b_ma,
                        cur_b_lfp=b_lfp,
                        cur_max_tested_ma=max_tested_ma,
                        cur_imin=imin,
                        cur_imax=imax,
                        cur_imin_supp=imin_supp,
                        cur_imax_supp=imax_supp,
                        cur_sug_up=sug_up,
                        cur_sug_lo=sug_lo,
                        cur_max_supp=max_supp,
                        cur_peak_ma=peak_ma,
                        cur_imin_badge=imin_badge_lbl,
                        cur_imax_badge=imax_badge_lbl,
                        unit_str="a.u.",
                        val_fmt=".1f",
                        y_axis_title="Mean LFP Power (a.u.)",
                        trace_name="Steady-State LFP ± SEM (a.u.)",
                        sub_hover_label="Step Median",
                        mapped_au_pair=None,
                        plot_key_suffix="2hz",
                        cur_context_blocks=dose_res.get("context_blocks"),
                    )
                with dr_tabs[1]:
                    foi_opts = [
                        "Programmed FOI",
                        "FOOOF Peak (Auto)",
                        "Custom (Hz)",
                    ]
                    foi_c1, foi_c2 = st.columns(
                        [7.5, 4.5], vertical_alignment="bottom"
                    )
                    with foi_c1:
                        foi_sel = st.segmented_control(
                            "250 Hz Target Frequency (FOI)",
                            options=foi_opts,
                            default=foi_opts[0],
                            key=f"{key_prefix}_td_foi_mode",
                            on_change=st.session_state.__setitem__,
                            args=(pin_key, True),
                            help=(
                                "Default uses the recording's programmed "
                                "TherapySnapshot FOI (±2.5 Hz). Switch to "
                                "'FOOOF Peak (Auto)' to lock onto the periodic "
                                "peak fitted by FOOOF on the upstream "
                                "processed 250 Hz stream, or enter a custom "
                                "center frequency in Hz."
                            ),
                        )
                    if not foi_sel:
                        foi_sel = foi_opts[0]
                    sel_mode = (
                        "fooof_peak"
                        if "FOOOF" in str(foi_sel)
                        else (
                            "custom"
                            if "Custom" in str(foi_sel)
                            else "programmed"
                        )
                    )
                    prog_foi = td_250.get("programmed_foi_hz", f_hz)
                    fooof_foi = td_250.get("fooof_peak_hz")
                    fooof_pw_db = td_250.get("fooof_peak_pw_db")
                    def_cust_hz = float(
                        fooof_foi
                        if fooof_foi is not None
                        else (prog_foi if prog_foi is not None else 20.0)
                    )
                    cust_hz_val = None
                    with foi_c2:
                        if sel_mode == "custom":
                            cust_hz_val = float(
                                st.number_input(
                                    "Custom FOI (Hz)",
                                    min_value=2.0,
                                    max_value=112.5,
                                    value=round(
                                        min(max(2.0, def_cust_hz), 112.5), 2
                                    ),
                                    step=0.5,
                                    format="%.2f",
                                    key=f"{key_prefix}_td_custom_foi_hz",
                                    on_change=st.session_state.__setitem__,
                                    args=(pin_key, True),
                                    help=(
                                        "Center frequency in Hz (±2.5 Hz "
                                        "window) for the 250 Hz time-domain "
                                        "dose-response curve."
                                    ),
                                )
                            )
                        else:
                            ref_bits = []
                            if prog_foi is not None:
                                ref_bits.append(
                                    f"{tr_text('Programmed:')} "
                                    f"`{float(prog_foi):.2f} Hz`"
                                )
                            if fooof_foi is not None:
                                pw_s = (
                                    f" (+{float(fooof_pw_db):.1f} dB)"
                                    if isinstance(fooof_pw_db, (int, float))
                                    and float(fooof_pw_db) > 0.0
                                    else ""
                                )
                                ref_bits.append(
                                    f"{tr_text('Upstream FOOOF:')} "
                                    f"`{float(fooof_foi):.2f} Hz`{pw_s}"
                                )
                            if ref_bits:
                                st.caption(" · ".join(ref_bits))

                    active_td_band = td_250
                    cur_src_mode = str(
                        td_250.get("foi_source_mode", "programmed")
                    )
                    cur_center = float(td_250.get("center_hz") or 0.0)
                    needs_recomp = sel_mode != cur_src_mode or (
                        sel_mode == "custom"
                        and cust_hz_val is not None
                        and abs(cust_hz_val - cur_center) > 1e-3
                    )
                    if callable(td_recompute_fn) and needs_recomp:
                        recomp_td = td_recompute_fn(sel_mode, cust_hz_val)
                        if (
                            isinstance(recomp_td, dict)
                            and len(recomp_td.get("steps", [])) >= 2
                        ):
                            active_td_band = recomp_td
                    td_steps = active_td_band["steps"]
                    td_step_by_ma = {
                        round(float(s["ma_level"]), 2): s for s in td_steps
                    }
                    td_ma_list = [
                        round(float(s["ma_level"]), 2) for s in td_steps
                    ]
                    td_b_ma = float(active_td_band.get("baseline_ma", 0.0))
                    td_b_lfp = float(active_td_band.get("baseline_lfp", 0.0))
                    td_max_tested = float(
                        active_td_band.get(
                            "max_tested_ma", td_steps[-1]["ma_level"]
                        )
                    )
                    td_max_supp = float(
                        active_td_band.get("max_suppression_pct", 0.0)
                    )
                    td_peak_ma = float(
                        active_td_band.get("peak_suppression_ma", td_max_tested)
                    )
                    td_imin = active_td_band.get("i_min_ma")
                    td_imax = active_td_band.get("i_max_ma")
                    td_imin_supp = active_td_band.get("i_min_suppression_pct")
                    td_imax_supp = active_td_band.get("i_max_suppression_pct")
                    td_sug_up_uv = float(
                        active_td_band.get("suggested_upper_uv", 0.0)
                    )
                    td_sug_lo_uv = float(
                        active_td_band.get("suggested_lower_uv", 0.0)
                    )
                    td_sug_up_au = float(
                        active_td_band.get("suggested_upper_au", sug_up)
                    )
                    td_sug_lo_au = float(
                        active_td_band.get("suggested_lower_au", sug_lo)
                    )
                    td_cliff = active_td_band.get("cliff_mode")
                    td_imin_badge = (
                        "Pre-Cliff Step"
                        if td_cliff == "terminal_cliff_bracket"
                        else "≥20% Drop"
                    )
                    td_imax_badge = (
                        "Post-Onset Knee"
                        if td_cliff == "post_onset_knee"
                        else (
                            "Peak Step"
                            if td_cliff == "terminal_cliff_bracket"
                            else "≥75% Max Effect"
                        )
                    )
                    if "Peak Suppression Step" in str(dr_strategy):
                        td_imax = float(td_peak_ma)
                        t_imin = 0.5 * float(td_peak_ma)
                        c_imins = [m for m in td_ma_list if m < td_imax] or [
                            td_ma_list[0]
                        ]
                        td_imin = float(
                            min(c_imins, key=lambda m: abs(m - t_imin))
                        )
                        td_imin_badge = "~50% I<sub>max</sub>"
                        td_imax_badge = "Peak Step"
                    elif "Manual Clinician Step" in str(dr_strategy):
                        td_imin = imin
                        td_imax = imax
                        td_imin_badge = "Clinician I<sub>min</sub>"
                        td_imax_badge = "Clinician I<sub>max</sub>"
                    if is_override_strat:
                        if (
                            td_imin is not None
                            and round(float(td_imin), 2) in td_step_by_ma
                        ):
                            s_min_td = td_step_by_ma[round(float(td_imin), 2)]
                            td_sug_up_uv = float(s_min_td["mean_lfp"])
                            td_sug_up_au = float(
                                s_min_td.get("mapped_au_lfp", sug_up)
                            )
                            td_imin_supp = float(s_min_td["suppression_pct"])
                        if (
                            td_imax is not None
                            and round(float(td_imax), 2) in td_step_by_ma
                        ):
                            s_max_td = td_step_by_ma[round(float(td_imax), 2)]
                            td_sug_lo_uv = float(s_max_td["mean_lfp"])
                            td_sug_lo_au = float(
                                s_max_td.get("mapped_au_lfp", sug_lo)
                            )
                            td_imax_supp = float(s_max_td["suppression_pct"])
                    st.caption(
                        (
                            ":material/info: **Preprocessed 250 Hz Sensing "
                            "Dose-Response (`"
                            f"{active_td_band.get('band_label', 'Bandpass')}"
                            "`, `µV_rms`):** All-sample plateau step response "
                            "(`1.0 s` sliding RMS windows, `Mean ± SEM`)."
                        )
                    )
                    _render_dr_body(
                        cur_steps=td_steps,
                        cur_b_ma=td_b_ma,
                        cur_b_lfp=td_b_lfp,
                        cur_max_tested_ma=td_max_tested,
                        cur_imin=td_imin,
                        cur_imax=td_imax,
                        cur_imin_supp=td_imin_supp,
                        cur_imax_supp=td_imax_supp,
                        cur_sug_up=td_sug_up_uv,
                        cur_sug_lo=td_sug_lo_uv,
                        cur_max_supp=td_max_supp,
                        cur_peak_ma=td_peak_ma,
                        cur_imin_badge=td_imin_badge,
                        cur_imax_badge=td_imax_badge,
                        unit_str="µV_rms",
                        val_fmt=".3f",
                        y_axis_title=(
                            "250 Hz LFP ("
                            f"{active_td_band.get('f_lo', 13.0):.1f}"
                            "–"
                            f"{active_td_band.get('f_hi', 30.0):.1f}"
                            " Hz, µV_rms)"
                        ),
                        trace_name="250 Hz Step LFP ± SEM (µV_rms)",
                        sub_hover_label="Step Median",
                        mapped_au_pair=(td_sug_up_au, td_sug_lo_au),
                        plot_key_suffix="250hz",
                        cur_context_blocks=active_td_band.get("context_blocks"),
                    )
            else:
                _render_dr_body(
                    cur_steps=steps,
                    cur_b_ma=b_ma,
                    cur_b_lfp=b_lfp,
                    cur_max_tested_ma=max_tested_ma,
                    cur_imin=imin,
                    cur_imax=imax,
                    cur_imin_supp=imin_supp,
                    cur_imax_supp=imax_supp,
                    cur_sug_up=sug_up,
                    cur_sug_lo=sug_lo,
                    cur_max_supp=max_supp,
                    cur_peak_ma=peak_ma,
                    cur_imin_badge=imin_badge_lbl,
                    cur_imax_badge=imax_badge_lbl,
                    unit_str="a.u.",
                    val_fmt=".1f",
                    y_axis_title="Mean LFP Power (a.u.)",
                    trace_name="Steady-State LFP ± SEM (a.u.)",
                    sub_hover_label="Step Median",
                    mapped_au_pair=None,
                    plot_key_suffix="2hz",
                    cur_context_blocks=dose_res.get("context_blocks"),
                )
            flat_warn = (
                (
                    "  \n"
                    ":material/warning: **"
                    f"{dose_res.get('clinical_summary', '')}"
                    "**"
                )
                if max_supp < 15.0 and dose_res.get("clinical_summary")
                else ""
            )
            reb_ma = dose_res.get("rebound_from_ma")
            rebound_warn = (
                (
                    "  \n:material/info: **"
                    + tr_text(
                        "Non-monotonic LFP rebound observed at higher "
                        "amplitudes"
                    )
                    + f" (≥ {float(reb_ma):.2f} mA); "
                    + tr_text(
                        "automatic Imax is anchored at or below peak "
                        "suppression."
                    )
                    + "**"
                )
                if dose_res.get("has_rebound") and reb_ma is not None
                else ""
            )
            cliff_warn = (
                (
                    "  \n:material/info: **"
                    + tr_text(
                        "Steep single-step transition between {0} mA and "
                        "{1} mA; test finer 0.1–0.2 mA steps to refine Imin."
                    ).format(f"{float(imin):.2f}", f"{float(imax):.2f}")
                    + "**"
                )
                if cliff_mode == "terminal_cliff_bracket"
                and imin is not None
                and imax is not None
                else ""
            )
            min_hold_s = float(dose_res.get("min_guaranteed_hold_sec") or 6.0)
            blk_s = float(dose_res.get("avg_block_sec") or 3.0)
            hold_rule_note = " " + tr_text(
                "Hold each step ≥ {0} s (2 × {1} s blocks) to establish "
                "a guaranteed tick; open rings mark brief holds (< 4 "
                "blocks) and open diamonds mark rapid ramp sweeps."
            ).format(f"{min_hold_s:g}", f"{blk_s:g}")
            st.caption(
                (
                    ":material/menu_book: **Note:** Default "
                    "$I_{\\text{min}}$ (`ED20`, $\\ge 20\\%$ LFP drop) and "
                    "$I_{\\text{max}}$ (`ED75`, $\\ge 75\\%$ of peak "
                    "suppression) are LFP curve landmarks; use "
                    "**:material/tune: $I_{\\text{min}}$ / $I_{\\text{max}}$ "
                    "Strategy** above to set bedside motor/side-effect "
                    "thresholds."
                    f"{hold_rule_note}{flat_warn}{rebound_warn}{cliff_warn}"
                )
            )

    @staticmethod
    def _signals_differ(sig_a: np.ndarray, sig_b: np.ndarray) -> bool:
        """Fast exact check whether two 1D waveform arrays differ."""
        if sig_a is sig_b:
            return False
        if len(sig_a) != len(sig_b):
            return True
        if len(sig_a) == 0:
            return False
        if len(sig_a) > 256:
            step = max(1, len(sig_a) // 128)
            if not np.allclose(sig_a[::step], sig_b[::step], equal_nan=True):
                return True
        return not np.allclose(sig_a, sig_b, equal_nan=True)

    @staticmethod
    def _decimate_waveform_minmax(
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        max_points: int = 5000,
        round_decimals: int | None = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Peak- and gap-preserving min-max envelope decimation for dense LFP.

        Leaves clips with `<= max_points` samples untouched. For multi-minute
        or multi-hour recordings, anchors the exact start and end samples while
        partitioning the interior into `(max_points - 2) // 2` disjoint buckets
        that retain chronological `(min, max)` extrema alongside `NaN`
        packet-drop breaks so browser SVG DOM size stays bounded O(1).
        """
        n_pts = min(len(t_arr), len(y_arr))
        if n_pts <= max_points or max_points < 64:
            return t_arr[:n_pts], y_arr[:n_pts]

        t_src = np.asarray(t_arr[:n_pts], dtype=np.float64)
        y_src = np.asarray(y_arr[:n_pts], dtype=np.float64)
        n_mid = n_pts - 2
        n_buckets = max(31, (max_points - 2) // 2)

        t_mid_arr = t_src[1:-1]
        y_mid_arr = y_src[1:-1]
        q_len, rem = divmod(n_mid, n_buckets)
        if rem == 0:
            t_blk = t_mid_arr.reshape(n_buckets, q_len)
            y_blk = y_mid_arr.reshape(n_buckets, q_len)
        else:
            split_idx = rem * (q_len + 1)
            t_head = t_mid_arr[:split_idx].reshape(rem, q_len + 1)
            y_head = y_mid_arr[:split_idx].reshape(rem, q_len + 1)
            t_tail = np.pad(
                t_mid_arr[split_idx:].reshape(n_buckets - rem, q_len),
                ((0, 0), (0, 1)),
                mode="edge",
            )
            y_tail = np.pad(
                y_mid_arr[split_idx:].reshape(n_buckets - rem, q_len),
                ((0, 0), (0, 1)),
                mode="edge",
            )
            t_blk = np.vstack((t_head, t_tail))
            y_blk = np.vstack((y_head, y_tail))

        nan_mask = np.isnan(y_blk) | np.isnan(t_blk)
        has_nan = np.any(nan_mask, axis=1)

        out_t = np.empty((n_buckets, 2), dtype=np.float64)
        out_y = np.empty((n_buckets, 2), dtype=np.float64)

        clean_rows = np.flatnonzero(~has_nan)
        if clean_rows.size > 0:
            yc = y_blk[clean_rows]
            tc = t_blk[clean_rows]
            i_min = np.argmin(yc, axis=1)
            i_max = np.argmax(yc, axis=1)
            i_first = np.minimum(i_min, i_max)
            i_second = np.maximum(i_min, i_max)
            r_idx = np.arange(clean_rows.size)
            out_t[clean_rows, 0] = tc[r_idx, i_first]
            out_y[clean_rows, 0] = yc[r_idx, i_first]
            out_t[clean_rows, 1] = tc[r_idx, i_second]
            out_y[clean_rows, 1] = yc[r_idx, i_second]

        for b_idx in np.flatnonzero(has_nan):
            tb = t_blk[b_idx]
            yb = y_blk[b_idx]
            fin = np.isfinite(yb) & np.isfinite(tb)
            t_mid = float(np.nanmean(tb)) if np.any(np.isfinite(tb)) else np.nan
            if not np.any(fin):
                out_t[b_idx, :] = t_mid
                out_y[b_idx, :] = np.nan
            else:
                fin_idx = np.flatnonzero(fin)
                pk_idx = fin_idx[int(np.argmax(np.abs(yb[fin_idx])))]
                if not fin[0]:
                    out_t[b_idx, 0] = (
                        float(tb[0]) if np.isfinite(tb[0]) else t_mid
                    )
                    out_y[b_idx, 0] = np.nan
                    out_t[b_idx, 1] = float(tb[pk_idx])
                    out_y[b_idx, 1] = float(yb[pk_idx])
                else:
                    out_t[b_idx, 0] = float(tb[pk_idx])
                    out_y[b_idx, 0] = float(yb[pk_idx])
                    out_t[b_idx, 1] = (
                        float(tb[-1]) if np.isfinite(tb[-1]) else t_mid
                    )
                    out_y[b_idx, 1] = np.nan

        t_full = np.empty(2 * n_buckets + 2, dtype=np.float64)
        y_full = np.empty(2 * n_buckets + 2, dtype=np.float64)
        t_full[0] = t_src[0]
        y_full[0] = y_src[0]
        t_full[1:-1] = out_t.ravel()
        y_full[1:-1] = out_y.ravel()
        t_full[-1] = t_src[-1]
        y_full[-1] = y_src[-1]
        t_dec = np.round(t_full, 4)
        y_dec = (
            np.round(y_full, round_decimals)
            if round_decimals is not None
            else y_full
        )
        return t_dec, y_dec

    def _add_td_line_trace(
        self,
        td_ctx: tuple,
        y_vec: np.ndarray,
        trace_name: str,
        line_cfg: dict,
        vis_mode=True,
    ) -> None:
        fig_td, t_plot, r1_kw = td_ctx
        tx, ty = self._decimate_waveform_minmax(t_plot, y_vec)
        fig_td.add_trace(
            go.Scatter(
                x=tx,
                y=ty,
                mode="lines",
                name=trace_name,
                line=line_cfg,
                connectgaps=False,
                visible=vis_mode,
            ),
            **r1_kw,
        )

    def display_brainsense_streaming(
        self,
        plot_data,
        title="BrainSense Time Domain Data",
        raw_data: list = None,
        ecg_diagnostics: dict = None,
        ecg_params: dict = None,
        stim_diagnostics: dict = None,
        stim_params: dict = None,
        bandpass_params: dict = None,
        key_prefix: str = "brainsense_td",
        target_band: tuple[float, float] | None = None,
    ):
        """

        Unified Signal & Spectrum Inspector Block for BrainSense TimeDomain
        data:
          - Consistent horizontal channel subtabs and Okabe-Ito colorblind-safe
            palette:
              * Raw Baseline LFP: Slate Gray (#64748B)
              * Detected Cardiac R-Peaks: Vermilion Diamonds (#D55E00)
              * Extracted ECG Template: Bluish-Teal (#009E73)
              * Active Processed LFP: Royal Blue (#2563EB)
          - When ECG Removal was NOT performed: renders 2 tabs per channel:
              1. Time-Domain Waveform (with Full Recording vs. First 8s zoom)
              2. Frequency Spectrum (Welch PSD up to full Nyquist fs/2)
          - When ECG Removal WAS performed: renders 3 tabs per channel:
              1. Time-Domain Trace & Template (Before vs. After)
              2. Frequency Spectrum (Before vs. After up to full Nyquist fs/2)
              3. Before vs. After Spectrogram Comparison (Raw vs. PATS Cleaned
                 STFT)

        """
        del stim_params
        if not plot_data:
            return None

        seg_fn = DataProcessor.compute_timedomain_segments_and_gaps
        welch_fn = DataProcessor.compute_inspector_welch_psd
        alias_fn = DataProcessor.recommend_brainsense_foi_and_check_aliases
        stft_fn = DataProcessor.compute_inspector_ecg_stft_pair

        if target_band is not None and len(target_band) == 2:
            active_band = (float(target_band[0]), float(target_band[1]))
        else:
            def_spec = resolve_biomarker_band_spec(
                SessionStateStore(st.session_state).get_default_band_code()
            )
            active_band = (float(def_spec.f_low), float(def_spec.f_high))

        # Preserve legacy VMD mode plotting if Mode-* keys are present
        has_vmd_modes = any(
            isinstance(record.get(ch), dict)
            and any(k.startswith("Mode-") for k in record[ch])
            for record in plot_data
            for ch in record
            if ch != "key"
        )
        if has_vmd_modes:
            fig = go.Figure()
            palette = OKABE_ITO_PALETTE
            trace_idx = 0
            for record in plot_data:
                key = record["key"]
                for channel in record:
                    if channel == "key":
                        continue
                    sample_rate = DataProcessor.safe_sample_rate_hz(
                        record[channel].get("SampleRateInHz"), default=0.0
                    )
                    mode_keys = [
                        k for k in record[channel] if k.startswith("Mode-")
                    ]
                    for mode_name in mode_keys:
                        mode_data = record[channel][mode_name]
                        n_points = len(mode_data) if mode_data else 0
                        ticks = (
                            [i / sample_rate for i in range(n_points)]
                            if (sample_rate > 0.0 and n_points)
                            else list(range(n_points))
                        )
                        color = palette[trace_idx % len(palette)]
                        fig.add_trace(
                            go.Scatter(
                                x=ticks,
                                y=mode_data,
                                mode="lines",
                                name=(
                                    f"{key}"
                                    " | "
                                    f"{channel.capitalize()}"
                                    " | "
                                    f"{mode_name}"
                                ),
                                line=dict(color=color, width=2),
                                connectgaps=False,
                                opacity=0.65,
                                visible=True,
                            )
                        )
                        trace_idx += 1
            fig.update_layout(
                title=title,
                xaxis=dict(title="Time (seconds)"),
                yaxis=dict(title="Amplitude"),
                height=520,
                hovermode="x unified",
            )
            self._render_and_capture_plotly(
                fig, width="stretch", config=PLOTLY_CONFIG
            )
            return fig

        self._inject_responsive_typography_css()

        # Build lookup for raw baseline data before denoising
        raw_lookup = {}
        if isinstance(raw_data, list):
            for r_rec in raw_data:
                r_key = r_rec.get("key")
                for r_ch, r_val in r_rec.items():
                    if r_ch != "key" and isinstance(r_val, dict):
                        raw_lookup[(r_key, r_ch)] = r_val

        # Flatten active channels
        channel_entries = []
        for record in plot_data:
            key = record.get("key", "")
            for channel, ch_dict in record.items():
                if channel == "key" or not isinstance(ch_dict, dict):
                    continue
                if ch_dict.get("TimeDomainData") is not None:
                    channel_entries.append((key, channel, ch_dict))

        if not channel_entries:
            return None

        ecg_diag_map: dict[str, Any] = (
            ecg_diagnostics if isinstance(ecg_diagnostics, dict) else {}
        )
        stim_diag_map: dict[str, Any] = (
            stim_diagnostics if isinstance(stim_diagnostics, dict) else {}
        )
        bp_params_map: dict[str, Any] = (
            bandpass_params if isinstance(bandpass_params, dict) else {}
        )
        has_ecg = bool(ecg_diag_map)
        has_stim = bool(stim_diag_map)
        has_bandpass = bool(bp_params_map)
        ecg_applied = (
            bool(ecg_params.get("apply_subtraction", True))
            if isinstance(ecg_params, dict)
            else True
        )
        template_mode = (
            str(ecg_params.get("template_mode", "continuous"))
            if isinstance(ecg_params, dict)
            else "continuous"
        )
        template_gain = (
            float(ecg_params.get("template_gain", 1.0))
            if isinstance(ecg_params, dict)
            else 1.0
        )

        last_fig = None
        with st.container(border=True):
            st.markdown("**:material/monitoring: Signal & Spectrum Inspector**")

            # Active pipeline badges
            badges = []
            if has_ecg:
                mode_badge = {
                    ("bounded"): (
                        ":blue-badge[:material/shield_lock: PATS Bounded QRS "
                        "(-100 to +180 ms)]"
                    ),
                    ("continuous"): (
                        ":green-badge[:material/sync_alt: PATS Continuous "
                        "Full-Cycle (1.2×RR + PCA)]"
                    ),
                    ("aggressive"): (
                        ":orange-badge[:material/bolt: PATS Aggressive Hybrid "
                        "(Gain "
                        f"{template_gain:.2f}"
                        "×)]"
                    ),
                }.get(template_mode, f":gray-badge[PATS: {template_mode}]")
                badges.append(mode_badge)
                applied_chs = [
                    self._format_channel_tab_label(k, ch)
                    for k, ch, _ in channel_entries
                    if (
                        isinstance(ecg_diag_map.get(f"{k}|{ch}"), dict)
                        and ecg_diag_map[f"{k}|{ch}"].get(
                            "applied", ecg_applied
                        )
                    )
                ]
                retained_chs = [
                    self._format_channel_tab_label(k, ch)
                    for k, ch, _ in channel_entries
                    if (
                        isinstance(ecg_diag_map.get(f"{k}|{ch}"), dict)
                        and not ecg_diag_map[f"{k}|{ch}"].get(
                            "applied", ecg_applied
                        )
                    )
                ]
                if applied_chs and not retained_chs:
                    badges.append(
                        (
                            ":green-badge[:material/check_circle: ECG "
                            "Subtraction Applied]"
                        )
                    )
                elif applied_chs and retained_chs:
                    badges.append(
                        (
                            ":green-badge[:material/check_circle: ECG "
                            "Subtracted ("
                            f"{len(applied_chs)}/{len(channel_entries)}"
                            ") · Raw Retained ("
                            f"{len(retained_chs)}/{len(channel_entries)}"
                            ")]"
                        )
                    )
                elif not applied_chs and retained_chs:
                    badges.append(
                        (
                            ":gray-badge[:material/info: Original Raw Signal "
                            "Retained]"
                        )
                    )
                elif ecg_applied:
                    badges.append(
                        (
                            ":green-badge[:material/check_circle: ECG "
                            "Subtraction Applied]"
                        )
                    )
                else:
                    badges.append(
                        (
                            ":gray-badge[:material/info: Original Raw Signal "
                            "Retained]"
                        )
                    )
            if has_stim:
                applied_stim_chs = [
                    self._format_channel_tab_label(k, ch)
                    for k, ch, _ in channel_entries
                    if (
                        isinstance(stim_diag_map.get(f"{k}|{ch}"), dict)
                        and stim_diag_map[f"{k}|{ch}"].get("applied", True)
                    )
                ]
                retained_stim_chs = [
                    self._format_channel_tab_label(k, ch)
                    for k, ch, _ in channel_entries
                    if (
                        isinstance(stim_diag_map.get(f"{k}|{ch}"), dict)
                        and not stim_diag_map[f"{k}|{ch}"].get("applied", True)
                    )
                ]
                if applied_stim_chs and not retained_stim_chs:
                    badges.append(
                        (
                            ":blue-badge[:material/electric_bolt: PARRM Stim/"
                            "Subharmonic Removed ("
                            f"{len(applied_stim_chs)}/{len(channel_entries)}"
                            ")]"
                        )
                    )
                elif applied_stim_chs and retained_stim_chs:
                    badges.append(
                        (
                            ":blue-badge[:material/electric_bolt: PARRM "
                            "Removed ("
                            f"{len(applied_stim_chs)}/{len(channel_entries)}"
                            ") · Raw Retained ("
                            f"{len(retained_stim_chs)}/{len(channel_entries)}"
                            ")]"
                        )
                    )
                else:
                    badges.append(
                        (
                            ":gray-badge[:material/check_circle: PARRM: No "
                            "0–125 Hz Stim/Subharmonic Peak (Raw Retained)]"
                        )
                    )
            if has_bandpass:
                raw_bp_lo = bp_params_map.get("low_freq")
                bp_lo = float(1.0 if raw_bp_lo is None else raw_bp_lo)
                raw_bp_hi = bp_params_map.get("high_freq")
                bp_hi = float(100.0 if raw_bp_hi is None else raw_bp_hi)
                raw_bp_ord = bp_params_map.get("filter_order")
                bp_ord = int(4 if raw_bp_ord is None else raw_bp_ord)
                badges.append(
                    (
                        ":blue-badge[:material/tune: Bandpass Filter: "
                        f"{bp_lo:.1f}"
                        "–"
                        f"{bp_hi:.1f}"
                        " Hz (Order "
                        f"{bp_ord}"
                        ")]"
                    )
                )
            if not badges:
                badges.append(
                    (
                        ":gray-badge[:material/waves: Raw Time-Domain Signal "
                        "(No Denoising Filter Applied)]"
                    )
                )

            # Show cropped interval badge if a sub-interval was selected
            iv_bounds = [
                (float(ch_d["IntervalStartSec"]), float(ch_d["IntervalEndSec"]))
                for _, _, ch_d in channel_entries
                if ch_d.get("IntervalStartSec") is not None
                and ch_d.get("IntervalEndSec") is not None
            ]
            if iv_bounds:
                iv_s, iv_e = iv_bounds[0]
                badges.append(
                    (
                        ":blue-badge[:material/content_cut: Active Time "
                        "Interval: "
                        f"{iv_s:.1f}"
                        "s – "
                        f"{iv_e:.1f}"
                        "s]"
                    )
                )

            # Check if any active channel has packet drops, stimulation-switch
            # gaps, or stitched recording gaps
            any_packet_gaps = any(
                (
                    isinstance(ch_d.get("Integrity"), dict)
                    and (
                        ch_d["Integrity"].get("missing_packets", 0) > 0
                        or len(ch_d["Integrity"].get("stim_switch_gaps", []))
                        > 0
                        or len(
                            ch_d["Integrity"].get("recording_stitch_gaps", [])
                        )
                        > 0
                    )
                )
                or DataProcessor.channel_reconstructed_lead_offset_s(ch_d)
                > 1e-9
                for _, _, ch_d in channel_entries
            )
            stitched_counts = [
                len(ch_d.get("StitchedSectionsSummary", []))
                for _, _, ch_d in channel_entries
                if isinstance(ch_d.get("StitchedSectionsSummary"), list)
                and len(ch_d.get("StitchedSectionsSummary", [])) > 1
            ]
            if stitched_counts:
                badges.append(
                    (
                        ":violet-badge[:material/link: Stitched Recording ("
                        f"{max(stitched_counts)}"
                        " Sections)]"
                    )
                )
            unique_hpfs = sorted(
                {
                    str(ch_d.get("HPF_Hz"))
                    for _, _, ch_d in channel_entries
                    if ch_d.get("HPF_Hz") and str(ch_d.get("HPF_Hz")) != "N/A"
                }
            )
            if unique_hpfs:
                badges.append(
                    (
                        ":violet-badge[:material/filter_alt: On-Chip Hardware "
                        "HPF: "
                        f"{', '.join(unique_hpfs)}"
                        "]"
                    )
                )
            st.markdown(" ".join(badges))

            if any_packet_gaps:
                tc1, tc2 = st.columns([5, 7])
                with tc1:
                    time_view_mode = st.segmented_control(
                        "Time span to display",
                        options=[
                            "Full recording (All beats)",
                            "Zoomed window (First 8s)",
                        ],
                        default="Full recording (All beats)",
                        key=f"{key_prefix}_unified_time_view_seg",
                        help=(
                            "Switch between the entire clinical recording or a "
                            "zoomed 8-second window for beat-level inspection."
                        ),
                    )
                with tc2:
                    gap_axis_mode = st.segmented_control(
                        "Packet Gap Time-Axis Reconstruction",
                        options=[
                            "Reconstruct True Time Axis (Break at Gaps)",
                            "Interpolate Missing Packets (Linear)",
                            "Raw Concatenated Samples",
                        ],
                        default="Reconstruct True Time Axis (Break at Gaps)",
                        key=f"{key_prefix}_gap_axis_mode_seg",
                        help=(
                            "When recording packets drop, stimulation "
                            "switches ON/OFF (~6–7s blanking), or multiple "
                            "recordings are stitched together, raw "
                            "TimeDomainData concatenates surviving "
                            "samples. Reconstructing the true time axis "
                            "inserts the exact missing duration at each "
                            "gap."
                        ),
                    )
            else:
                time_view_mode = st.segmented_control(
                    "Time span to display",
                    options=[
                        "Full recording (All beats)",
                        "Zoomed window (First 8s)",
                    ],
                    default="Full recording (All beats)",
                    key=f"{key_prefix}_unified_time_view_seg",
                    help=(
                        "Switch between the entire clinical recording or a "
                        "zoomed 8-second window for beat-level inspection."
                    ),
                )
                gap_axis_mode = "Raw Concatenated Samples"

            if not time_view_mode:
                time_view_mode = "Full recording (All beats)"
            if not gap_axis_mode:
                gap_axis_mode = (
                    "Reconstruct True Time Axis (Break at Gaps)"
                    if any_packet_gaps
                    else "Raw Concatenated Samples"
                )

            ch_tab_labels = [
                self._format_channel_tab_label(
                    k,
                    ch,
                    ch_d.get("RecLabel", "") if isinstance(ch_d, dict) else "",
                )
                for k, ch, ch_d in channel_entries
            ]

            for idx, ch_tab, (
                key,
                channel,
                ch_dict,
            ) in self._iter_channel_containers(
                ch_tab_labels,
                channel_entries,
                key_prefix=f"{key_prefix}_insp",
            ):
                with ch_tab:
                    ch_id = f"{key}|{channel}"
                    proc_sig = DataProcessor.safe_float_signal_array(
                        ch_dict.get("TimeDomainData")
                    )
                    fs = DataProcessor.safe_sample_rate_hz(
                        ch_dict.get("SampleRateInHz"), default=250.0
                    )
                    nyquist = fs / 2.0

                    # Layer 3: Per-channel inline packet integrity & hardware
                    # HPF diagnostic
                    ch_integrity = (
                        ch_dict.get("Integrity")
                        if isinstance(ch_dict.get("Integrity"), dict)
                        else {}
                    )
                    ch_hpf = ch_dict.get("HPF_Hz", "N/A")
                    stitch_gaps = ch_integrity.get("recording_stitch_gaps", [])
                    stim_gaps = ch_integrity.get("stim_switch_gaps", [])
                    pkt_gaps = ch_integrity.get("packet_drop_gaps", [])
                    sqc_flag = bool(ch_integrity.get("sqc_artifact", False))
                    stitched_sec_summary = (
                        ch_dict.get("StitchedSectionsSummary", [])
                        if isinstance(
                            ch_dict.get("StitchedSectionsSummary"), list
                        )
                        else []
                    )

                    if isinstance(ch_dict, dict) and ch_dict.get(
                        "VirtualMontage"
                    ):
                        v_formula = str(ch_dict.get("VirtualFormula", "") or "")
                        st.caption(
                            (
                                ":material/hub: **Virtual Adjacent Ring (`"
                                f"{channel}"
                                "`):** Reconstructed via `"
                                f"{channel.split(' [')[0]}"
                                " = "
                                f"{v_formula}"
                                "` from simultaneous wide bipolar streams."
                            )
                        )

                    if (
                        stitch_gaps
                        or stim_gaps
                        or pkt_gaps
                        or sqc_flag
                        or len(stitched_sec_summary) > 1
                    ):
                        diag_msgs = []
                        if len(stitched_sec_summary) > 1:
                            sec_str = " → ".join(
                                (
                                    "**"
                                    f"{s.get('rec_label', 'Rec')}"
                                    "** (`"
                                    f"{s.get('short_time', '')}"
                                    "`, `"
                                    f"{s.get('stored_dur_s', 0):.1f}"
                                    "s` data"
                                )
                                + (
                                    (
                                        " + `"
                                        f"{s.get('internal_missing_s', 0):.2f}"
                                        "s` internal gap"
                                    )
                                    if float(s.get("internal_missing_s", 0)) > 0
                                    else ""
                                )
                                + ")"
                                for s in stitched_sec_summary
                            )
                            stitch_transitions = ", ".join(
                                (
                                    "**▶ "
                                    f"{g.get('rec_label', 'Next Rec')}"
                                    " Start** at `"
                                    f"{g.get('time_s', 0):.2f}"
                                    "s` (`+"
                                    f"""{
                                        float(
                                            g.get(
                                                "inter_gap_ms",
                                                g.get(
                                                    "gap_ms",
                                                    g.get("missing_ms", 0.0),
                                                ),
                                            )
                                        )
                                        / 1000.0:.2f}"""
                                    "s` inter-recording pause)"
                                )
                                for g in stitch_gaps
                            )
                            diag_msgs.append(
                                (
                                    "**Stitched Multi-Recording Timeline ("
                                    f"{len(stitched_sec_summary)}"
                                    " sections):** "
                                    f"{sec_str}"
                                    "."
                                )
                                + (
                                    (
                                        " Recording boundaries: "
                                        f"{stitch_transitions}"
                                        ". All intra-section gaps are "
                                        "preserved."
                                    )
                                    if stitch_transitions
                                    else (
                                        " All intra-section gaps are preserved."
                                    )
                                )
                            )
                        if stim_gaps:
                            g_details = ", ".join(
                                (
                                    "`t = "
                                    f"{g.get('time_s', 0):.2f}"
                                    "s` ("
                                    f"{g.get('missing_ms', 0) / 1000.0:.2f}"
                                    "s blanking)"
                                )
                                for g in stim_gaps[:4]
                            )
                            diag_msgs.append(
                                (
                                    "**Stimulation-Switch Blanking Gap:** "
                                    f"{len(stim_gaps)}"
                                    " hardware pause(s) at "
                                    f"{g_details}"
                                    " (stimulation switched ON/OFF mid-stream)."
                                )
                            )
                        if pkt_gaps:
                            g_details = ", ".join(
                                (
                                    "`t = "
                                    f"{g.get('time_s', 0):.2f}"
                                    "s` ("
                                    f"{g.get('missing_packets', 1)}"
                                    " pkt / "
                                    f"{g.get('missing_ms', 0):.0f}"
                                    " ms)"
                                )
                                for g in pkt_gaps[:5]
                            )
                            if len(pkt_gaps) > 5:
                                g_details += f", +{len(pkt_gaps) - 5} more"
                            diag_msgs.append(
                                (
                                    "**Recording Packet Drops:** `"
                                    f"{ch_integrity.get('missing_packets', 0)}"
                                    "` dropped packet(s) (`"
                                    f"""{
                                        ch_integrity.get(
                                            "missing_duration_s", 0
                                        ):.2f}"""
                                    "s` total missing data) at "
                                    f"{g_details}"
                                    "."
                                )
                            )
                        if sqc_flag:
                            diag_msgs.append(
                                (
                                    "**Hardware Signal Quality Check "
                                    "(`SQC_ARTIFACT_PRESENT`):** On-chip SQC "
                                    "flagged artifact presence on this channel."
                                )
                            )
                        st.warning(
                            (
                                ":material/warning: **Channel Integrity "
                                "Diagnostic (`"
                                f"""{
                                    self._format_channel_tab_label(key, channel)
                                }"""
                                "` · Hardware HPF: `"
                                f"{ch_hpf}"
                                "`)**\n"
                                "\n"
                            )
                            + "\n".join(f"- {m}" for m in diag_msgs)
                        )

                    ch_diag = ecg_diag_map.get(ch_id) if has_ecg else None
                    ch_ecg_applied = (
                        bool(ch_diag.get("applied", ecg_applied))
                        if isinstance(ch_diag, dict)
                        else False
                    )
                    ch_stim_diag = (
                        stim_diag_map.get(ch_id) if has_stim else None
                    )
                    ch_stim_applied = (
                        bool(ch_stim_diag.get("applied", True))
                        if isinstance(ch_stim_diag, dict)
                        else False
                    )

                    raw_entry = raw_lookup.get((key, channel))
                    if (
                        isinstance(raw_entry, dict)
                        and raw_entry.get("TimeDomainData") is not None
                    ):
                        raw_sig = DataProcessor.safe_float_signal_array(
                            raw_entry.get("TimeDomainData", proc_sig)
                        )
                    elif isinstance(ch_diag, dict):
                        raw_sig = DataProcessor.safe_float_signal_array(
                            ch_diag.get("raw_signal", proc_sig)
                        )
                    elif isinstance(ch_stim_diag, dict):
                        raw_sig = DataProcessor.safe_float_signal_array(
                            ch_stim_diag.get("raw_signal", proc_sig)
                        )
                    else:
                        raw_sig = proc_sig

                    if isinstance(ch_diag, dict):
                        ecg_input_sig = DataProcessor.safe_float_signal_array(
                            ch_diag.get("raw_signal", raw_sig)
                        )
                        ecg_clean_sig = DataProcessor.safe_float_signal_array(
                            ch_diag.get("clean_signal", proc_sig)
                        )
                        ecg_art = DataProcessor.safe_float_signal_array(
                            ch_diag.get("ecg_artifact", np.zeros_like(proc_sig))
                        )
                        r_pks = np.asarray(
                            ch_diag.get("r_peaks", []), dtype=int
                        )
                    else:
                        ecg_input_sig = raw_sig
                        ecg_clean_sig = proc_sig
                        ecg_art = np.zeros_like(proc_sig)
                        r_pks = np.array([], dtype=int)

                    if isinstance(ch_stim_diag, dict):
                        stim_input_sig = DataProcessor.safe_float_signal_array(
                            ch_stim_diag.get("raw_signal", raw_sig)
                        )
                        stim_clean_sig = DataProcessor.safe_float_signal_array(
                            ch_stim_diag.get("clean_signal", proc_sig)
                        )
                        stim_art_sig = DataProcessor.safe_float_signal_array(
                            ch_stim_diag.get(
                                "artifact_signal", np.zeros_like(proc_sig)
                            )
                        )
                    else:
                        stim_input_sig = raw_sig
                        stim_clean_sig = proc_sig
                        stim_art_sig = np.zeros_like(proc_sig)

                    r_pks_valid = r_pks[
                        (r_pks >= 0) & (r_pks < len(ecg_input_sig))
                    ]

                    # KPI metrics when ECG Removal was performed
                    if (
                        isinstance(ch_diag, dict)
                        and len(ecg_input_sig) > 10
                        and len(r_pks_valid) > 0
                    ):
                        med_raw = float(np.median(ecg_input_sig))
                        raw_pk_amp = float(
                            np.mean(
                                np.abs(ecg_input_sig[r_pks_valid] - med_raw)
                            )
                        )
                        clean_pk_amp = float(
                            np.mean(
                                np.abs(ecg_clean_sig[r_pks_valid] - med_raw)
                            )
                        )
                        qrs_supp_pct = 100.0 * max(
                            0.0, 1.0 - clean_pk_amp / max(raw_pk_amp, 1e-6)
                        )

                        q_pre = int(round(0.10 * fs))
                        q_post = int(round(0.18 * fs))
                        qrs_mask_d = np.zeros(len(ecg_input_sig), dtype=bool)
                        for pk in r_pks_valid:
                            qrs_mask_d[
                                max(0, pk - q_pre) : min(
                                    len(ecg_input_sig), pk + q_post + 1
                                )
                            ] = True
                        diastole_mask = ~qrs_mask_d
                        if np.any(diastole_mask):
                            rms_art_dias = float(
                                np.sqrt(np.mean(ecg_art[diastole_mask] ** 2))
                            )
                            rms_raw_dias = float(
                                np.std(ecg_input_sig[diastole_mask])
                            )
                            dias_pres_pct = 100.0 * max(
                                0.0,
                                min(
                                    1.0,
                                    1.0
                                    - rms_art_dias / max(rms_raw_dias, 1e-6),
                                ),
                            )
                        else:
                            dias_pres_pct = 100.0

                        mc1, mc2, mc3 = st.columns(3)
                        with mc1:
                            st.metric(
                                (
                                    "PATS QRS attenuation ("
                                    f"""{
                                        self._format_channel_tab_label(
                                            key, channel
                                        )
                                    }"""
                                    ")"
                                ),
                                f"{qrs_supp_pct:.1f}%",
                                help=(
                                    "Percentage reduction in cardiac R-peak "
                                    "deflection amplitude relative to baseline."
                                ),
                            )
                        with mc2:
                            st.metric(
                                (
                                    "Diastole preservation ("
                                    f"""{
                                        self._format_channel_tab_label(
                                            key, channel
                                        )
                                    }"""
                                    ")"
                                ),
                                f"{dias_pres_pct:.1f}%",
                                help=(
                                    "Proportion of inter-beat diastolic LFP (>"
                                    "180 ms post-R to >100 ms pre-R) left "
                                    "unmodified."
                                ),
                            )
                        with mc3:
                            st.metric(
                                "Tracked cardiac beats",
                                f"{len(r_pks_valid)} beats",
                                help=(
                                    "Total R-peaks aligned via 2-stage "
                                    "Pan-Tompkins + cross-correlation locking."
                                ),
                            )

                    # Sub-tabs: 3 tabs when ECG Removal OR PARRM is performed, 2
                    # tabs otherwise
                    if isinstance(ch_diag, dict) or isinstance(
                        ch_stim_diag, dict
                    ):
                        ch_clean_row = " ".join(
                            filter(
                                None,
                                (
                                    {
                                        (True, True): (
                                            ":green-badge[:material/"
                                            "check_circle: ECG Subtraction "
                                            "Applied]"
                                        ),
                                        (True, False): (
                                            ":gray-badge[:material/info: "
                                            "Original Raw Signal Retained]"
                                        ),
                                    }.get(
                                        (
                                            isinstance(ch_diag, dict),
                                            ch_ecg_applied,
                                        ),
                                        "",
                                    ),
                                    {
                                        (True, True): (
                                            ":blue-badge[:material/"
                                            "electric_bolt: PARRM Stim/"
                                            "Subharmonic Removed ("
                                            f"""{
                                                self._format_channel_tab_label(
                                                    key, channel
                                                )
                                            }"""
                                            ")]"
                                        ),
                                        (True, False): (
                                            ":gray-badge[:material/"
                                            "check_circle: PARRM: No 0–125 Hz "
                                            "Stim/Subharmonic Peak (Raw "
                                            "Retained)]"
                                        ),
                                    }.get(
                                        (
                                            isinstance(ch_stim_diag, dict),
                                            ch_stim_applied,
                                        ),
                                        "",
                                    ),
                                ),
                            )
                        )
                        st.markdown(ch_clean_row)
                        sub_tabs = self._open_channel_tabs(
                            [
                                (
                                    ":material/show_chart: LFP Signal Trace "
                                    "(Before vs. After & Template)"
                                ),
                                (
                                    ":material/analytics: Frequency Spectrum "
                                    "(Up to Nyquist "
                                    f"{nyquist:.0f}"
                                    " Hz)"
                                ),
                                (
                                    ":material/graphic_eq: Before vs. After "
                                    "Spectrogram Comparison"
                                ),
                            ]
                        )
                    else:
                        sub_tabs = self._open_channel_tabs(
                            [
                                ":material/show_chart: LFP Signal Trace",
                                (
                                    ":material/analytics: Frequency Spectrum "
                                    "(Up to Nyquist "
                                    f"{nyquist:.0f}"
                                    " Hz)"
                                ),
                            ]
                        )

                    # ── Sub-Tab 1: LFP Signal Trace
                    with sub_tabs[0]:
                        dp_cls = (
                            globals().get("DataProcessor")
                            or __import__("processor").DataProcessor
                        )
                        has_ch_gaps = bool(
                            stim_gaps
                            or pkt_gaps
                            or stitch_gaps
                            or dp_cls.channel_reconstructed_lead_offset_s(
                                ch_dict
                            )
                            > 1e-9
                        )
                        use_reconstructed_axis = (
                            has_ch_gaps
                            and gap_axis_mode != "Raw Concatenated Samples"
                        )
                        fill_mode_str = (
                            "linear"
                            if gap_axis_mode
                            == "Interpolate Missing Packets (Linear)"
                            else "nan"
                        )

                        if use_reconstructed_axis:
                            t_sec, proc_td_vec, gap_windows = (
                                dp_cls.reconstruct_timedomain_with_gaps(
                                    ch_dict,
                                    signal_override=proc_sig,
                                    fill_mode=fill_mode_str,
                                )
                            )
                            _, raw_td_vec, _ = (
                                dp_cls.reconstruct_timedomain_with_gaps(
                                    ch_dict,
                                    signal_override=raw_sig,
                                    fill_mode=fill_mode_str,
                                )
                            )
                            if isinstance(ch_diag, dict):
                                _, ecg_clean_td_vec, _ = (
                                    dp_cls.reconstruct_timedomain_with_gaps(
                                        ch_dict,
                                        signal_override=ecg_clean_sig,
                                        fill_mode=fill_mode_str,
                                    )
                                )
                                _, ecg_art_td_vec, _ = (
                                    dp_cls.reconstruct_timedomain_with_gaps(
                                        ch_dict,
                                        signal_override=ecg_art,
                                        fill_mode=fill_mode_str,
                                    )
                                )
                            else:
                                ecg_clean_td_vec = proc_td_vec
                                ecg_art_td_vec = np.zeros_like(proc_td_vec)
                            if isinstance(ch_stim_diag, dict):
                                _, stim_clean_td_vec, _ = (
                                    dp_cls.reconstruct_timedomain_with_gaps(
                                        ch_dict,
                                        signal_override=stim_clean_sig,
                                        fill_mode=fill_mode_str,
                                    )
                                )
                                _, stim_art_td_vec, _ = (
                                    dp_cls.reconstruct_timedomain_with_gaps(
                                        ch_dict,
                                        signal_override=stim_art_sig,
                                        fill_mode=fill_mode_str,
                                    )
                                )
                            else:
                                stim_clean_td_vec = proc_td_vec
                                stim_art_td_vec = np.zeros_like(proc_td_vec)
                        else:
                            t_sec = np.arange(len(proc_sig)) / fs
                            proc_td_vec = proc_sig
                            raw_td_vec = (
                                raw_sig
                                if len(raw_sig) == len(proc_sig)
                                else proc_sig
                            )
                            ecg_clean_td_vec = ecg_clean_sig
                            ecg_art_td_vec = ecg_art
                            stim_clean_td_vec = stim_clean_sig
                            stim_art_td_vec = stim_art_sig
                            _, _, gap_windows = (
                                dp_cls.reconstruct_timedomain_with_gaps(
                                    ch_dict,
                                    signal_override=proc_sig,
                                    fill_mode="nan",
                                )
                                if has_ch_gaps
                                else (None, None, [])
                            )

                        n_pts = len(proc_td_vec)
                        if time_view_mode == "Zoomed window (First 8s)":
                            win_len = int(min(n_pts, int(8.0 * fs)))
                        else:
                            win_len = n_pts

                        t_plot = t_sec[:win_len]
                        proc_plot = proc_td_vec[:win_len]
                        raw_plot = (
                            raw_td_vec[:win_len]
                            if len(raw_td_vec) >= win_len
                            else proc_plot
                        )
                        max_t_shown = (
                            float(t_plot[-1]) if len(t_plot) > 0 else 0.0
                        )

                        # Check for synchronized 2 Hz BrainSenseLfp +
                        # Stimulation Amplitude (mA)
                        paired_lfp = (
                            ch_dict.get("PairedLfp")
                            if isinstance(ch_dict, dict)
                            else None
                        )
                        has_paired_lfp_subplot = False
                        t_lfp_vis = np.array([], dtype=float)
                        lfp_val_vis = np.array([], dtype=float)
                        ma_val_vis = np.array([], dtype=float)
                        sidx_val_vis = np.array([], dtype=float)
                        paired_freq_hz = None
                        paired_up_th = None
                        paired_lo_th = None
                        if (
                            isinstance(paired_lfp, dict)
                            and isinstance(paired_lfp.get("points"), list)
                            and len(paired_lfp["points"]) > 0
                        ):
                            seg_info_plfp = seg_fn(ch_dict)
                            recon_axis = use_reconstructed_axis
                            t_pts, lfp_pts, ma_pts, sidx_pts = [], [], [], []
                            for pt in paired_lfp["points"]:
                                if not isinstance(pt, dict):
                                    continue
                                t_pt = DataProcessor.sample_idx_to_plot_time(
                                    float(pt.get("sample_idx", 0.0)),
                                    ch_dict,
                                    use_reconstructed_axis=recon_axis,
                                    seg_info=seg_info_plfp,
                                )
                                if 0.0 <= t_pt <= max_t_shown + 0.5:
                                    if (
                                        use_reconstructed_axis
                                        and pt.get("gap_before")
                                        and t_pts
                                    ):
                                        t_pts.append(np.nan)
                                        lfp_pts.append(np.nan)
                                        ma_pts.append(np.nan)
                                        sidx_pts.append(np.nan)
                                    t_pts.append(float(t_pt))
                                    lfp_pts.append(
                                        float(pt["lfp"])
                                        if pt.get("lfp") is not None
                                        else np.nan
                                    )
                                    ma_pts.append(
                                        float(pt["ma"])
                                        if pt.get("ma") is not None
                                        else np.nan
                                    )
                                    sidx_pts.append(
                                        float(pt.get("sample_idx", np.nan))
                                    )
                            if len(t_pts) > 0:
                                has_paired_lfp_subplot = True
                                t_lfp_vis = np.asarray(t_pts, dtype=float)
                                lfp_val_vis = np.asarray(lfp_pts, dtype=float)
                                ma_val_vis = np.asarray(ma_pts, dtype=float)
                                sidx_val_vis = np.asarray(sidx_pts, dtype=float)
                                paired_freq_hz = paired_lfp.get("freq_hz")
                                paired_up_th = paired_lfp.get("upper_thresh")
                                paired_lo_th = paired_lfp.get("lower_thresh")

                        if has_paired_lfp_subplot:
                            fig_td = make_subplots(
                                rows=2,
                                cols=1,
                                shared_xaxes=True,
                                vertical_spacing=0.07,
                                row_heights=[0.60, 0.40],
                                specs=[
                                    [{"secondary_y": False}],
                                    [{"secondary_y": True}],
                                ],
                            )
                            r1_kw = {"row": 1, "col": 1}
                        else:
                            fig_td = go.Figure()
                            r1_kw = {}

                        td_ctx = (fig_td, t_plot, r1_kw)

                        if isinstance(ch_diag, dict) or isinstance(
                            ch_stim_diag, dict
                        ):
                            self._add_td_line_trace(
                                td_ctx,
                                raw_plot,
                                "Raw LFP",
                                dict(color="#64748B", width=1.4),
                            )

                            if isinstance(ch_diag, dict):
                                ecg_plot = ecg_art_td_vec[:win_len]
                                ecg_clean_plot = ecg_clean_td_vec[:win_len]
                                r_plot = r_pks_valid[
                                    r_pks_valid
                                    < min(len(ecg_input_sig), win_len)
                                ]
                                is_inverted = False
                                if len(r_plot) > 0:
                                    is_inverted = bool(
                                        float(np.median(ecg_input_sig[r_plot]))
                                        < float(np.mean(ecg_input_sig))
                                    )
                                peak_type_str = (
                                    "Inverted QRS Troughs"
                                    if is_inverted
                                    else "Upright R-Peaks"
                                )
                                if (
                                    len(r_plot) > 0
                                    and not use_reconstructed_axis
                                ):
                                    fig_td.add_trace(
                                        go.Scatter(
                                            x=t_sec[r_plot],
                                            y=ecg_input_sig[r_plot],
                                            mode="markers",
                                            name=(
                                                "Detected Beats ("
                                                f"{peak_type_str}"
                                                ": "
                                                f"{len(r_plot)}"
                                                ")"
                                            ),
                                            marker=dict(
                                                color="#D55E00",
                                                size=7,
                                                symbol="diamond",
                                            ),
                                            hovertemplate=(
                                                "Beat #%{pointNumber+1}<br>"
                                                "Time: %{x:.2f} s<br>"
                                                "Amplitude: %{y:.1f} µV<extra>"
                                                "</extra>"
                                            ),
                                        ),
                                        **r1_kw,
                                    )
                                self._add_td_line_trace(
                                    td_ctx,
                                    ecg_plot,
                                    "Estimated ECG Template (PATS)",
                                    dict(
                                        color="#009E73",
                                        width=1.5,
                                        dash="dot",
                                    ),
                                )
                                if isinstance(ch_stim_diag, dict) or (
                                    has_bandpass
                                    and self._signals_differ(
                                        proc_plot, ecg_clean_plot
                                    )
                                ):
                                    self._add_td_line_trace(
                                        td_ctx,
                                        ecg_clean_plot,
                                        (
                                            "Stage 1: Post-PATS Cleaned LFP "
                                            "(Input to PARRM)"
                                        )
                                        if (
                                            ch_ecg_applied
                                            and isinstance(ch_stim_diag, dict)
                                        )
                                        else (
                                            "Stage 1: PATS Cleaned LFP"
                                            if ch_ecg_applied
                                            else (
                                                "Stage 1: PATS Candidate "
                                                "(Preview)"
                                            )
                                        ),
                                        dict(color="#0D9488", width=1.6),
                                        vis_mode=(
                                            True
                                            if ch_ecg_applied
                                            else "legendonly"
                                        ),
                                    )

                            if isinstance(ch_stim_diag, dict):
                                stim_art_plot = stim_art_td_vec[:win_len]
                                stim_clean_plot = stim_clean_td_vec[:win_len]
                                self._add_td_line_trace(
                                    td_ctx,
                                    stim_art_plot,
                                    "Estimated Stim Artifact (PARRM)",
                                    dict(
                                        color="#F59E0B",
                                        width=1.4,
                                        dash="dot",
                                    ),
                                    vis_mode=(
                                        True
                                        if ch_stim_applied
                                        else "legendonly"
                                    ),
                                )
                                if not ch_stim_applied:
                                    self._add_td_line_trace(
                                        td_ctx,
                                        stim_clean_plot,
                                        "PARRM Candidate LFP (Preview)",
                                        dict(
                                            color="#8B5CF6",
                                            width=1.6,
                                            dash="dash",
                                        ),
                                        vis_mode="legendonly",
                                    )
                                elif has_bandpass and self._signals_differ(
                                    proc_plot, stim_clean_plot
                                ):
                                    self._add_td_line_trace(
                                        td_ctx,
                                        stim_clean_plot,
                                        "PARRM Cleaned LFP (Pre-Bandpass)",
                                        dict(color="#8B5CF6", width=1.6),
                                    )

                            # Final output trace
                            if (
                                isinstance(ch_diag, dict)
                                and not isinstance(ch_stim_diag, dict)
                                and not has_bandpass
                            ):
                                self._add_td_line_trace(
                                    td_ctx,
                                    ecg_clean_td_vec[:win_len]
                                    if not ch_ecg_applied
                                    else proc_plot,
                                    "PATS Cleaned LFP (Preview)"
                                    if not ch_ecg_applied
                                    else "PATS Cleaned LFP",
                                    dict(color="#2563EB", width=2.0),
                                )
                            else:
                                active_parts = []
                                if isinstance(ch_diag, dict) and ch_ecg_applied:
                                    active_parts.append("PATS")
                                if (
                                    isinstance(ch_stim_diag, dict)
                                    and ch_stim_applied
                                ):
                                    active_parts.append("PARRM")
                                if has_bandpass:
                                    active_parts.append("Bandpass")
                                final_td_lbl = (
                                    f"Final LFP ({' + '.join(active_parts)})"
                                    if active_parts
                                    else "Final LFP (Original Raw Retained)"
                                )
                                self._add_td_line_trace(
                                    td_ctx,
                                    proc_plot,
                                    final_td_lbl,
                                    dict(color="#2563EB", width=2.0),
                                )
                        else:
                            if has_bandpass and self._signals_differ(
                                raw_plot, proc_plot
                            ):
                                self._add_td_line_trace(
                                    td_ctx,
                                    raw_plot,
                                    "Raw LFP",
                                    dict(color="#64748B", width=1.4),
                                )
                                self._add_td_line_trace(
                                    td_ctx,
                                    proc_plot,
                                    "Bandpass Filtered LFP",
                                    dict(color="#2563EB", width=2.0),
                                )
                            else:
                                self._add_td_line_trace(
                                    td_ctx,
                                    proc_plot,
                                    "BrainSense 250 Hz LFP",
                                    dict(color="#2563EB", width=2.0),
                                )

                        # Compute vertical span for hoverable gap & stitch
                        # traces
                        finite_y = (
                            np.concatenate(
                                [
                                    arr[np.isfinite(arr)]
                                    for arr in (proc_plot, raw_plot)
                                    if len(arr) > 0 and np.any(np.isfinite(arr))
                                ]
                            )
                            if (len(proc_plot) > 0 or len(raw_plot) > 0)
                            else np.array([-10.0, 10.0])
                        )
                        y_lo_td = (
                            float(np.min(finite_y))
                            if len(finite_y) > 0
                            else -10.0
                        )
                        y_hi_td = (
                            float(np.max(finite_y))
                            if len(finite_y) > 0
                            else 10.0
                        )
                        if y_hi_td <= y_lo_td:
                            y_lo_td, y_hi_td = y_lo_td - 10.0, y_hi_td + 10.0
                        y_grid_td = np.linspace(y_lo_td, y_hi_td, 7)

                        # Overlay visual gap markers (shaded vrect bands on
                        # reconstructed axis, dashed vline on raw/stitched
                        # boundaries)
                        # without in-plot text clutter; details are shown via
                        # Legend + mouse hover
                        visible_gws = [
                            gw
                            for gw in (gap_windows or [])
                            if float(
                                gw.get(
                                    "t_start"
                                    if use_reconstructed_axis
                                    else "raw_t_sec",
                                    0.0,
                                )
                            )
                            <= max_t_shown
                        ]
                        pkt_hover_x, pkt_hover_y, pkt_hover_cd = [], [], []
                        stim_hover_x, stim_hover_y, stim_hover_cd = [], [], []
                        stitch_hover_x, stitch_hover_y, stitch_hover_cd = (
                            [],
                            [],
                            [],
                        )

                        for gw in visible_gws:
                            g_type = gw.get("type", "packet_drop")
                            is_stitch = g_type == "recording_stitch"
                            is_stim = g_type == "stim_switch"
                            miss_s = float(
                                gw.get(
                                    "missing_s",
                                    float(gw.get("missing_ms", 0.0)) / 1000.0,
                                )
                            )
                            inter_gap_s = float(
                                gw.get(
                                    "inter_gap_s",
                                    float(
                                        gw.get(
                                            "inter_gap_ms",
                                            gw.get("gap_ms", 0.0),
                                        )
                                    )
                                    / 1000.0,
                                )
                            )
                            miss_pkts = int(gw.get("missing_packets", 1))
                            rec_lbl = str(
                                gw.get("rec_label", "Next Rec") or "Next Rec"
                            )
                            short_t = str(gw.get("short_time", "") or "")

                            if is_stitch:
                                x_pos = float(
                                    gw.get(
                                        "t_start"
                                        if use_reconstructed_axis
                                        else "raw_t_sec",
                                        0.0,
                                    )
                                )
                                fig_td.add_vline(
                                    x=x_pos,
                                    line=dict(
                                        color="#4F46E5", width=2.2, dash="dash"
                                    ),
                                )
                                title_str_h = (
                                    f"▶ {rec_lbl} Start ({short_t})"
                                    if short_t
                                    else f"▶ {rec_lbl} Start"
                                )
                                for yv in y_grid_td:
                                    stitch_hover_x.append(x_pos)
                                    stitch_hover_y.append(float(yv))
                                    stitch_hover_cd.append(
                                        [
                                            title_str_h,
                                            f"{x_pos:.2f} s",
                                            (
                                                "+"
                                                f"{inter_gap_s:.2f}"
                                                " s inter-recording pause"
                                            ),
                                        ]
                                    )
                            elif is_stim:
                                fill_col = "rgba(245, 158, 11, 0.22)"
                                line_col = "#D97706"
                                if use_reconstructed_axis:
                                    x0_g = float(gw.get("t_start", 0.0))
                                    x1_g = min(
                                        float(gw.get("t_end", x0_g)),
                                        max_t_shown,
                                    )
                                    fig_td.add_vrect(
                                        x0=x0_g,
                                        x1=x1_g,
                                        fillcolor=fill_col,
                                        line=dict(
                                            color=line_col,
                                            width=1.2,
                                            dash="dot",
                                        ),
                                    )
                                    xs_h = (
                                        np.linspace(x0_g, x1_g, 3)
                                        if x1_g > x0_g
                                        else [x0_g]
                                    )
                                    iv_str = f"{x0_g:.2f} – {x1_g:.2f} s"
                                else:
                                    x0_g = float(gw.get("raw_t_sec", 0.0))
                                    fig_td.add_vline(
                                        x=x0_g,
                                        line=dict(
                                            color=line_col,
                                            width=1.6,
                                            dash="dash",
                                        ),
                                    )
                                    xs_h = [x0_g]
                                    iv_str = f"{x0_g:.2f} s (raw sample axis)"
                                for xh in xs_h:
                                    for yv in y_grid_td:
                                        stim_hover_x.append(float(xh))
                                        stim_hover_y.append(float(yv))
                                        stim_hover_cd.append(
                                            [
                                                "Stim-Switch Blanking Gap",
                                                (
                                                    f"{miss_s:.2f}"
                                                    " s ("
                                                    f"{miss_s * 1000.0:.0f}"
                                                    " ms)"
                                                ),
                                                iv_str,
                                            ]
                                        )
                            else:
                                fill_col = "rgba(239, 68, 68, 0.22)"
                                line_col = "#DC2626"
                                if use_reconstructed_axis:
                                    x0_g = float(gw.get("t_start", 0.0))
                                    x1_g = min(
                                        float(gw.get("t_end", x0_g)),
                                        max_t_shown,
                                    )
                                    fig_td.add_vrect(
                                        x0=x0_g,
                                        x1=x1_g,
                                        fillcolor=fill_col,
                                        line=dict(
                                            color=line_col,
                                            width=1.2,
                                            dash="dot",
                                        ),
                                    )
                                    xs_h = (
                                        np.linspace(x0_g, x1_g, 3)
                                        if x1_g > x0_g
                                        else [x0_g]
                                    )
                                    iv_str = f"{x0_g:.2f} – {x1_g:.2f} s"
                                else:
                                    x0_g = float(gw.get("raw_t_sec", 0.0))
                                    fig_td.add_vline(
                                        x=x0_g,
                                        line=dict(
                                            color=line_col,
                                            width=1.6,
                                            dash="dash",
                                        ),
                                    )
                                    xs_h = [x0_g]
                                    iv_str = f"{x0_g:.2f} s (raw sample axis)"
                                for xh in xs_h:
                                    for yv in y_grid_td:
                                        pkt_hover_x.append(float(xh))
                                        pkt_hover_y.append(float(yv))
                                        pkt_hover_cd.append(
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
                                                iv_str,
                                            ]
                                        )

                        # Concatenation seams (when user ticked "Concatenate
                        # across gaps"):
                        concat_seams = (
                            ch_dict.get("ConcatenatedSeamsSec", [])
                            if isinstance(ch_dict, dict)
                            else []
                        )
                        stitched_starts_list = (
                            ch_dict.get("StitchedRecordingStarts", [])
                            if isinstance(ch_dict, dict)
                            else []
                        )
                        stitch_by_raw_t = {
                            round(
                                float(st_item.get("raw_t_sec", -1.0)), 3
                            ): st_item
                            for st_item in (stitched_starts_list or [])
                            if isinstance(st_item, dict)
                        }
                        is_concat = bool(
                            isinstance(ch_dict, dict)
                            and ch_dict.get("ConcatenateGaps")
                            and concat_seams
                        )
                        for s_sec in concat_seams if is_concat else []:
                            if float(s_sec) <= max_t_shown:
                                st_match = stitch_by_raw_t.get(
                                    round(float(s_sec), 3)
                                )
                                if st_match is not None:
                                    rec_lbl = str(
                                        st_match.get("rec_label", "Next Rec")
                                        or "Next Rec"
                                    )
                                    short_t = str(
                                        st_match.get("short_time", "") or ""
                                    )
                                    ig_s = float(
                                        st_match.get("inter_gap_s", 0.0)
                                    )
                                    fig_td.add_vline(
                                        x=float(s_sec),
                                        line=dict(
                                            color="#4F46E5",
                                            width=2.2,
                                            dash="dash",
                                        ),
                                    )
                                    title_str_h = (
                                        f"▶ {rec_lbl} Start ({short_t})"
                                        if short_t
                                        else f"▶ {rec_lbl} Start"
                                    )
                                    for yv in y_grid_td:
                                        stitch_hover_x.append(float(s_sec))
                                        stitch_hover_y.append(float(yv))
                                        stitch_hover_cd.append(
                                            [
                                                title_str_h,
                                                f"{float(s_sec):.2f} s",
                                                (
                                                    "+"
                                                    f"{ig_s:.2f}"
                                                    " s inter-recording pause"
                                                ),
                                            ]
                                        )
                                else:
                                    fig_td.add_vline(
                                        x=float(s_sec),
                                        line=dict(
                                            color="#718096",
                                            width=1.2,
                                            dash="dot",
                                        ),
                                    )

                        # Add clean Legend entries + invisible full-height hover
                        # grids for Missing Packet Gaps, Stim-Switch Blanking,
                        # and Stitched Recording Starts
                        if pkt_hover_x:
                            fig_td.add_trace(
                                go.Scatter(
                                    x=[None],
                                    y=[None],
                                    mode="markers",
                                    name="Missing Packet Gap",
                                    legendgroup="pkt_gap",
                                    showlegend=True,
                                    marker=dict(
                                        size=10,
                                        symbol="square",
                                        color="rgba(239, 68, 68, 0.45)",
                                        line=dict(color="#DC2626", width=1.4),
                                    ),
                                ),
                                **r1_kw,
                            )
                            fig_td.add_trace(
                                go.Scatter(
                                    x=pkt_hover_x,
                                    y=pkt_hover_y,
                                    customdata=pkt_hover_cd,
                                    mode="markers",
                                    name="Missing Packet Gap",
                                    legendgroup="pkt_gap",
                                    showlegend=False,
                                    marker=dict(
                                        size=14, opacity=0.01, color="#DC2626"
                                    ),
                                    hovertemplate=(
                                        "<b>%{customdata[0]}</b><br>Missing "
                                        "Duration: %{customdata[1]}<br>"
                                        "Interval: %{customdata[2]}<extra></"
                                        "extra>"
                                    ),
                                ),
                                **r1_kw,
                            )
                        if stim_hover_x:
                            fig_td.add_trace(
                                go.Scatter(
                                    x=[None],
                                    y=[None],
                                    mode="markers",
                                    name="Stim-Switch Blanking",
                                    legendgroup="stim_gap",
                                    showlegend=True,
                                    marker=dict(
                                        size=10,
                                        symbol="square",
                                        color="rgba(245, 158, 11, 0.45)",
                                        line=dict(color="#D97706", width=1.4),
                                    ),
                                ),
                                **r1_kw,
                            )
                            fig_td.add_trace(
                                go.Scatter(
                                    x=stim_hover_x,
                                    y=stim_hover_y,
                                    customdata=stim_hover_cd,
                                    mode="markers",
                                    name="Stim-Switch Blanking",
                                    legendgroup="stim_gap",
                                    showlegend=False,
                                    marker=dict(
                                        size=14, opacity=0.01, color="#D97706"
                                    ),
                                    hovertemplate=(
                                        "<b>%{customdata[0]}</b><br>Blanking "
                                        "Duration: %{customdata[1]}<br>"
                                        "Interval: %{customdata[2]}<extra></"
                                        "extra>"
                                    ),
                                ),
                                **r1_kw,
                            )
                        if stitch_hover_x:
                            fig_td.add_trace(
                                go.Scatter(
                                    x=[None],
                                    y=[None],
                                    mode="lines",
                                    name="Recording Start (Stitched)",
                                    legendgroup="stitch_start",
                                    showlegend=True,
                                    line=dict(
                                        color="#4F46E5", width=2.2, dash="dash"
                                    ),
                                ),
                                **r1_kw,
                            )
                            fig_td.add_trace(
                                go.Scatter(
                                    x=stitch_hover_x,
                                    y=stitch_hover_y,
                                    customdata=stitch_hover_cd,
                                    mode="markers",
                                    name="Recording Start (Stitched)",
                                    legendgroup="stitch_start",
                                    showlegend=False,
                                    marker=dict(
                                        size=14, opacity=0.01, color="#4F46E5"
                                    ),
                                    hovertemplate=(
                                        "<b>%{customdata[0]}</b><br>Plot Time: "
                                        "%{customdata[1]}<br>Pause Before "
                                        "Recording: %{customdata[2]}<extra></"
                                        "extra>"
                                    ),
                                ),
                                **r1_kw,
                            )

                        # ── Row 2: Synchronized 2 Hz On-Chip LFP Band Power +
                        # Stimulation Amplitude (mA) ──
                        if has_paired_lfp_subplot:
                            freq_lbl = (
                                f" ({paired_freq_hz:.2f} Hz ± 2.5 Hz)"
                                if paired_freq_hz is not None
                                else ""
                            )
                            fig_td.add_trace(
                                go.Scatter(
                                    x=t_lfp_vis,
                                    y=lfp_val_vis,
                                    mode="lines+markers",
                                    name=f"On-Chip LFP Power (2 Hz){freq_lbl}",
                                    line=dict(color="#7C3AED", width=2.0),
                                    marker=dict(size=4, color="#7C3AED"),
                                    hovertemplate=(
                                        "Time: %{x:.2f} s<br>On-Chip LFP: "
                                        "%{y:.1f} a.u.<extra></extra>"
                                    ),
                                ),
                                row=2,
                                col=1,
                                secondary_y=False,
                            )
                            if (
                                paired_up_th is not None
                                and 0 < float(paired_up_th) < 4294967295
                            ):
                                fig_td.add_trace(
                                    go.Scatter(
                                        x=[
                                            float(t_lfp_vis[0]),
                                            float(t_lfp_vis[-1]),
                                        ],
                                        y=[
                                            float(paired_up_th),
                                            float(paired_up_th),
                                        ],
                                        mode="lines",
                                        name=(
                                            "Upper aDBS Threshold ("
                                            f"{paired_up_th:.0f}"
                                            ")"
                                        ),
                                        line=dict(
                                            color="#DC2626",
                                            width=1.4,
                                            dash="dash",
                                        ),
                                        hoverinfo="skip",
                                    ),
                                    row=2,
                                    col=1,
                                    secondary_y=False,
                                )
                            if (
                                paired_lo_th is not None
                                and 0 < float(paired_lo_th) < 4294967295
                            ):
                                fig_td.add_trace(
                                    go.Scatter(
                                        x=[
                                            float(t_lfp_vis[0]),
                                            float(t_lfp_vis[-1]),
                                        ],
                                        y=[
                                            float(paired_lo_th),
                                            float(paired_lo_th),
                                        ],
                                        mode="lines",
                                        name=(
                                            "Lower aDBS Threshold ("
                                            f"{paired_lo_th:.0f}"
                                            ")"
                                        ),
                                        line=dict(
                                            color="#059669",
                                            width=1.4,
                                            dash="dash",
                                        ),
                                        hoverinfo="skip",
                                    ),
                                    row=2,
                                    col=1,
                                    secondary_y=False,
                                )
                            if len(ma_val_vis) > 0 and np.any(
                                np.isfinite(ma_val_vis)
                            ):
                                fig_td.add_trace(
                                    go.Scatter(
                                        x=t_lfp_vis,
                                        y=ma_val_vis,
                                        mode="lines",
                                        name="Stimulation Amplitude (mA)",
                                        line=dict(
                                            color="#EA580C",
                                            width=2.3,
                                            shape="hv",
                                        ),
                                        hovertemplate=(
                                            "Time: %{x:.2f} s<br>Stim "
                                            "Amplitude: %{y:.2f} mA<extra></"
                                            "extra>"
                                        ),
                                    ),
                                    row=2,
                                    col=1,
                                    secondary_y=True,
                                )

                        x_axis_title_str = (
                            "Reconstructed Hardware Time (seconds)"
                            if use_reconstructed_axis
                            else (
                                "Concatenated Time (seconds, gaps stitched)"
                                if is_concat
                                else "Time (seconds)"
                            )
                        )
                        if has_paired_lfp_subplot:
                            finite_ma = (
                                ma_val_vis[np.isfinite(ma_val_vis)]
                                if len(ma_val_vis) > 0
                                else np.array([])
                            )
                            max_ma = (
                                float(np.max(finite_ma))
                                if len(finite_ma) > 0
                                else 0.0
                            )
                            ma_hi = max(1.0, round(max_ma * 1.25 + 0.2, 1))
                            fig_td.update_layout(
                                template="plotly_white",
                                autosize=True,
                                height=610,
                                margin=dict(t=60, b=55, l=55, r=55),
                                hovermode="x unified",
                                dragmode="zoom",
                                legend=dict(
                                    orientation="h",
                                    y=1.04,
                                    yanchor="bottom",
                                    x=0.5,
                                    xanchor="center",
                                    font=dict(size=11),
                                ),
                            )
                            fig_td.update_yaxes(
                                title_text="250 Hz LFP (µV)",
                                fixedrange=False,
                                row=1,
                                col=1,
                            )
                            fig_td.update_yaxes(
                                title_text="2 Hz LFP Power (a.u.)",
                                title_font=dict(color="#7C3AED"),
                                tickfont=dict(color="#7C3AED"),
                                rangemode="tozero",
                                fixedrange=False,
                                row=2,
                                col=1,
                                secondary_y=False,
                            )
                            fig_td.update_yaxes(
                                title_text="Stim Amplitude (mA)",
                                title_font=dict(color="#EA580C"),
                                tickfont=dict(color="#EA580C"),
                                range=[0.0, ma_hi],
                                rangemode="tozero",
                                fixedrange=False,
                                showgrid=False,
                                row=2,
                                col=1,
                                secondary_y=True,
                            )
                            fig_td.update_xaxes(
                                title_text=x_axis_title_str,
                                rangeslider=dict(visible=True, thickness=0.06),
                                row=2,
                                col=1,
                            )
                        else:
                            fig_td.update_layout(
                                template="plotly_white",
                                autosize=True,
                                height=430,
                                margin=dict(t=55, b=55, l=50, r=25),
                                xaxis=dict(
                                    title=x_axis_title_str,
                                    rangeslider=dict(
                                        visible=True, thickness=0.08
                                    ),
                                ),
                                yaxis=dict(
                                    title="Amplitude (µV)",
                                    fixedrange=False,
                                ),
                                hovermode="x unified",
                                dragmode="zoom",
                                legend=dict(
                                    orientation="h",
                                    y=1.04,
                                    yanchor="bottom",
                                    x=0.5,
                                    xanchor="center",
                                    font=dict(size=11),
                                ),
                            )
                        self._render_and_capture_plotly(
                            fig_td,
                            width="stretch",
                            key=f"{key_prefix}_{ch_id}_{idx}_unified_td",
                            config=PLOTLY_CONFIG,
                        )
                        last_fig = fig_td
                        if has_paired_lfp_subplot and isinstance(
                            paired_lfp, dict
                        ):
                            td_for_dr = (
                                proc_sig
                                if len(proc_sig) > 0
                                else (
                                    ecg_clean_sig if ch_ecg_applied else raw_sig
                                )
                            )
                            dr_key_prefix = f"{key_prefix}_{ch_id}_{idx}_dr"
                            foi_ui_raw = str(
                                st.session_state.get(
                                    f"{dr_key_prefix}_td_foi_mode",
                                    "Programmed FOI",
                                )
                            )
                            if "FOOOF" in foi_ui_raw:
                                req_foi_mode = "fooof_peak"
                            elif "Custom" in foi_ui_raw:
                                req_foi_mode = "custom"
                            else:
                                req_foi_mode = "programmed"
                            raw_cust_hz = st.session_state.get(
                                f"{dr_key_prefix}_td_custom_foi_hz"
                            )
                            req_cust_hz = (
                                float(raw_cust_hz)
                                if isinstance(raw_cust_hz, (int, float))
                                else None
                            )
                            dr_calc = (
                                DataProcessor.compute_streaming_dose_response
                            )
                            dr_stream = dr_calc(
                                paired_lfp=paired_lfp,
                                lfp_vec=lfp_val_vis,
                                ma_vec=ma_val_vis,
                                t_sec=t_lfp_vis,
                                td_signal=td_for_dr,
                                fs_td=fs,
                                sidx_vec=sidx_val_vis,
                                target_band=active_band,
                                td_foi_mode=req_foi_mode,
                                td_custom_foi_hz=req_cust_hz,
                            )
                            dr_ch_lbl = self._format_channel_tab_label(
                                key,
                                channel,
                                (
                                    ch_dict.get("RecLabel", "")
                                    if isinstance(ch_dict, dict)
                                    else ""
                                ),
                            )
                            if dr_stream.get("has_titration"):
                                self._render_streaming_dose_response_card(
                                    dr_stream,
                                    hemi_label=dr_ch_lbl,
                                    key_prefix=dr_key_prefix,
                                )
                            else:
                                st_steps = dr_stream.get("steps", [])
                                if len(st_steps) == 1:
                                    s0 = st_steps[0]
                                    st.caption(
                                        (
                                            ":material/trending_down: "
                                            "**Automated `mA` Dose-Response "
                                            "Curve ("
                                            f"{dr_ch_lbl}"
                                            "):** Stimulation amplitude was "
                                            "constant at **`"
                                            f"{s0['ma_level']:.1f}"
                                            " mA`** during this recording "
                                            "(Mean 2 Hz LFP = `"
                                            f"{s0['mean_lfp']:.1f}"
                                            " a.u.`, n = "
                                            f"{s0['n_samples']}"
                                            " samples). Select a stepwise "
                                            "amplitude titration recording (or "
                                            "enable Multi-Recording Stitching "
                                            "across ≥2 `mA` steps) to plot the "
                                            "dose-response curve."
                                        )
                                    )

                    # ── Sub-Tab 2: Frequency Spectrum (Up to Full Nyquist)
                    with sub_tabs[1]:
                        if len(proc_sig) > int(fs * 2):
                            try:
                                psd_res = (
                                    DataProcessor.compute_inspector_welch_psd(
                                        proc_sig, fs
                                    )
                                )
                                if psd_res is not None:
                                    f_proc = psd_res["f"]
                                    psd_proc = psd_res["psd"]
                                    nperseg = psd_res["nperseg"]
                                    n_segs = psd_res["n_segs"]

                                    mask_nyq = (f_proc >= 1.0) & (
                                        f_proc <= nyquist
                                    )
                                    if np.any(mask_nyq):
                                        fig_psd = go.Figure()
                                        if (
                                            isinstance(ch_diag, dict)
                                            or isinstance(ch_stim_diag, dict)
                                            or (
                                                has_bandpass
                                                and self._signals_differ(
                                                    raw_sig, proc_sig
                                                )
                                            )
                                        ):
                                            raw_psd_res = welch_fn(raw_sig, fs)
                                            if raw_psd_res is not None:
                                                f_raw = raw_psd_res["f"]
                                                psd_raw = raw_psd_res["psd"]
                                                fig_psd.add_trace(
                                                    go.Scatter(
                                                        x=f_raw[mask_nyq],
                                                        y=np.maximum(
                                                            psd_raw[mask_nyq],
                                                            1e-12,
                                                        ),
                                                        mode="lines",
                                                        name="Raw LFP Spectrum",
                                                        line=dict(
                                                            color="#64748B",
                                                            width=1.5,
                                                            dash="dash",
                                                        ),
                                                    )
                                                )
                                        if isinstance(ch_diag, dict) and (
                                            isinstance(ch_stim_diag, dict)
                                            or (
                                                has_bandpass
                                                and self._signals_differ(
                                                    proc_sig, ecg_clean_sig
                                                )
                                            )
                                        ):
                                            ec_psd_res = welch_fn(
                                                ecg_clean_sig, fs
                                            )
                                            if ec_psd_res is not None:
                                                f_ec = ec_psd_res["f"]
                                                psd_ec = ec_psd_res["psd"]
                                                if (
                                                    ch_ecg_applied
                                                    and isinstance(
                                                        ch_stim_diag, dict
                                                    )
                                                ):
                                                    ec_spec_name = (
                                                        "Stage 1: Post-PATS "
                                                        "Spectrum (Input to "
                                                        "PARRM)"
                                                    )
                                                elif ch_ecg_applied:
                                                    ec_spec_name = (
                                                        "Stage 1: PATS "
                                                        "Cleaned Spectrum"
                                                    )
                                                else:
                                                    ec_spec_name = (
                                                        "Stage 1: PATS "
                                                        "Candidate Spectrum "
                                                        "(Preview)"
                                                    )
                                                fig_psd.add_trace(
                                                    go.Scatter(
                                                        x=f_ec[mask_nyq],
                                                        y=np.maximum(
                                                            psd_ec[mask_nyq],
                                                            1e-12,
                                                        ),
                                                        mode="lines",
                                                        name=ec_spec_name,
                                                        line=dict(
                                                            color="#0D9488",
                                                            width=1.7,
                                                        ),
                                                        visible=True
                                                        if ch_ecg_applied
                                                        else "legendonly",
                                                    )
                                                )
                                        if isinstance(ch_stim_diag, dict):
                                            if not ch_stim_applied:
                                                st_psd_res = welch_fn(
                                                    stim_clean_sig, fs
                                                )
                                                if st_psd_res is not None:
                                                    f_st = st_psd_res["f"]
                                                    psd_st = st_psd_res["psd"]
                                                    fig_psd.add_trace(
                                                        go.Scatter(
                                                            x=f_st[mask_nyq],
                                                            y=np.maximum(
                                                                psd_st[
                                                                    mask_nyq
                                                                ],
                                                                1e-12,
                                                            ),
                                                            mode="lines",
                                                            name=(
                                                                "PARRM Candidat"
                                                                "e Spectrum "
                                                                "(Preview)"
                                                            ),
                                                            line=dict(
                                                                color="#8B5CF6",
                                                                width=1.6,
                                                                dash="dot",
                                                            ),
                                                            visible=(
                                                                "legendonly"
                                                            ),
                                                        )
                                                    )
                                            elif (
                                                has_bandpass
                                                and self._signals_differ(
                                                    proc_sig, stim_clean_sig
                                                )
                                            ):
                                                st_psd_res = welch_fn(
                                                    stim_clean_sig, fs
                                                )
                                                if st_psd_res is not None:
                                                    f_st = st_psd_res["f"]
                                                    psd_st = st_psd_res["psd"]
                                                    fig_psd.add_trace(
                                                        go.Scatter(
                                                            x=f_st[mask_nyq],
                                                            y=np.maximum(
                                                                psd_st[
                                                                    mask_nyq
                                                                ],
                                                                1e-12,
                                                            ),
                                                            mode="lines",
                                                            name=(
                                                                "PARRM Cleaned "
                                                                "Spectrum "
                                                                "(Pre-Bandpass)"
                                                            ),
                                                            line=dict(
                                                                color="#8B5CF6",
                                                                width=1.7,
                                                            ),
                                                        )
                                                    )

                                        if (
                                            isinstance(ch_diag, dict)
                                            and not ch_ecg_applied
                                            and not has_bandpass
                                            and not isinstance(
                                                ch_stim_diag, dict
                                            )
                                        ):
                                            ec_only = welch_fn(
                                                ecg_clean_sig, fs
                                            )
                                            active_psd_vec = (
                                                ec_only["psd"]
                                                if ec_only is not None
                                                else psd_proc
                                            )
                                        else:
                                            active_psd_vec = psd_proc
                                        if (
                                            isinstance(ch_diag, dict)
                                            and not isinstance(
                                                ch_stim_diag, dict
                                            )
                                            and not has_bandpass
                                        ):
                                            active_name = (
                                                (
                                                    "PATS Cleaned Spectrum "
                                                    "(Preview)"
                                                )
                                                if not ch_ecg_applied
                                                else "PATS Cleaned Spectrum"
                                            )
                                        else:
                                            active_parts = []
                                            if (
                                                isinstance(ch_diag, dict)
                                                and ch_ecg_applied
                                            ):
                                                active_parts.append("PATS")
                                            if (
                                                isinstance(ch_stim_diag, dict)
                                                and ch_stim_applied
                                            ):
                                                active_parts.append("PARRM")
                                            if has_bandpass:
                                                active_parts.append("Bandpass")
                                            active_name = (
                                                (
                                                    "Final Spectrum ("
                                                    f"""{
                                                        " + ".join(active_parts)
                                                    }"""
                                                    ")"
                                                )
                                                if active_parts
                                                else (
                                                    (
                                                        "Final Spectrum "
                                                        "(Original Raw "
                                                        "Retained)"
                                                    )
                                                    if (
                                                        isinstance(
                                                            ch_diag, dict
                                                        )
                                                        or isinstance(
                                                            ch_stim_diag, dict
                                                        )
                                                    )
                                                    else (
                                                        "LFP Power Spectrum "
                                                        "(Welch PSD)"
                                                    )
                                                )
                                            )
                                        fig_psd.add_trace(
                                            go.Scatter(
                                                x=f_proc[mask_nyq],
                                                y=np.maximum(
                                                    active_psd_vec[mask_nyq],
                                                    1e-12,
                                                ),
                                                mode="lines",
                                                name=active_name,
                                                line=dict(
                                                    color="#2563EB", width=2.1
                                                ),
                                                fill="tozeroy"
                                                if not (
                                                    isinstance(ch_diag, dict)
                                                    or has_bandpass
                                                    or has_stim
                                                )
                                                else None,
                                                fillcolor=(
                                                    "rgba(37, 99, 235, 0.08)"
                                                ),
                                            )
                                        )

                                        v_lo = max(1.0, float(active_band[0]))
                                        v_hi = min(
                                            nyquist, float(active_band[1])
                                        )
                                        if v_hi > v_lo:
                                            v_band_lbl = (
                                                _format_target_band_vrect_label(
                                                    active_band
                                                )
                                            )
                                            fig_psd.add_vrect(
                                                x0=v_lo,
                                                x1=v_hi,
                                                fillcolor=(
                                                    "rgba(124, 58, 237, 0.07)"
                                                ),
                                                line_width=0,
                                                layer="below",
                                                annotation_text=v_band_lbl,
                                                annotation_position="top right",
                                                annotation_font=dict(
                                                    size=10, color="#6D28D9"
                                                ),
                                            )

                                        # Compute log-PSD vertical span for
                                        # Legend-based PARRM & Stim Alias lines
                                        psd_pos_vals = []
                                        for tr_obj in fig_psd.data:
                                            arr_f = np.asarray(
                                                tr_obj.y, dtype=float
                                            )
                                            fin = arr_f[
                                                np.isfinite(arr_f)
                                                & (arr_f > 0.0)
                                            ]
                                            if fin.size > 0:
                                                psd_pos_vals.append(
                                                    float(np.min(fin))
                                                )
                                                psd_pos_vals.append(
                                                    float(np.max(fin))
                                                )
                                        y_psd_lo = (
                                            max(
                                                1e-12,
                                                min(psd_pos_vals) * 0.75,
                                            )
                                            if psd_pos_vals
                                            else 1e-6
                                        )
                                        y_psd_hi = (
                                            max(
                                                y_psd_lo * 10.0,
                                                max(psd_pos_vals) * 1.35,
                                            )
                                            if psd_pos_vals
                                            else 1.0
                                        )
                                        y_psd_grid = list(
                                            np.geomspace(y_psd_lo, y_psd_hi, 5)
                                        )

                                        # Legend-based PARRM removed/detected
                                        # frequencies (no colliding text!)
                                        if isinstance(ch_stim_diag, dict):
                                            rem_pks = (
                                                ch_stim_diag.get(
                                                    "removed_peaks_hz"
                                                )
                                                or []
                                            )
                                            valid_parrm_pks = [
                                                float(pk_f)
                                                for pk_f in rem_pks[:3]
                                                if 1.0 <= float(pk_f) <= nyquist
                                            ]
                                            if valid_parrm_pks:
                                                px_pts: list = []
                                                py_pts: list = []
                                                pcd_pts: list = []
                                                for pk_v in valid_parrm_pks:
                                                    if px_pts:
                                                        px_pts.append(None)
                                                        py_pts.append(None)
                                                        pcd_pts.append("")
                                                    px_pts.extend(
                                                        [pk_v] * len(y_psd_grid)
                                                    )
                                                    py_pts.extend(y_psd_grid)
                                                    pcd_pts.extend(
                                                        [f"{pk_v:.2f} Hz"]
                                                        * len(y_psd_grid)
                                                    )
                                                hz_csv = ", ".join(
                                                    f"{p:.2f}"
                                                    for p in valid_parrm_pks
                                                )
                                                fig_psd.add_trace(
                                                    go.Scatter(
                                                        x=px_pts,
                                                        y=py_pts,
                                                        customdata=pcd_pts,
                                                        mode="lines",
                                                        name=(
                                                            "PARRM Notch ("
                                                            f"{hz_csv} Hz)"
                                                        ),
                                                        line=dict(
                                                            color="#7C3AED",
                                                            width=1.6,
                                                            dash="dot",
                                                        ),
                                                        hovertemplate=(
                                                            "<b>PARRM Notch: "
                                                            "%{customdata}"
                                                            "</b><extra>"
                                                            "</extra>"
                                                        ),
                                                    )
                                                )

                                        # Empirical Stimulation Alias Detector
                                        # rendered as clickable Legend trace
                                        nom_stim_hz = (
                                            float(paired_lfp["rate_hz"])
                                            if (
                                                isinstance(paired_lfp, dict)
                                                and paired_lfp.get("rate_hz")
                                                is not None
                                            )
                                            else None
                                        )
                                        foi_alias_info = alias_fn(
                                            freqs=f_proc[mask_nyq],
                                            psd=active_psd_vec[mask_nyq],
                                            nominal_stim_rate_hz=nom_stim_hz,
                                            fs=fs,
                                        )
                                        if (
                                            foi_alias_info.get("alias_detected")
                                            and foi_alias_info.get(
                                                "empirical_alias_hz"
                                            )
                                            is not None
                                        ):
                                            al_hz = float(
                                                foi_alias_info[
                                                    "empirical_alias_hz"
                                                ]
                                            )
                                            fig_psd.add_trace(
                                                go.Scatter(
                                                    x=[al_hz] * len(y_psd_grid),
                                                    y=y_psd_grid,
                                                    mode="lines",
                                                    name=(
                                                        "Stim Alias ("
                                                        f"{al_hz:.2f} Hz)"
                                                    ),
                                                    line=dict(
                                                        color="#DC2626",
                                                        width=1.8,
                                                        dash="dash",
                                                    ),
                                                    hovertemplate=(
                                                        "<b>Stim Alias: "
                                                        f"{al_hz:.2f} Hz"
                                                        "</b><extra></extra>"
                                                    ),
                                                )
                                            )

                                        fig_psd.update_layout(
                                            template="plotly_white",
                                            autosize=True,
                                            height=400,
                                            margin=dict(t=55, b=55, l=50, r=25),
                                            xaxis=dict(
                                                title=(
                                                    "Frequency (Hz) — Full "
                                                    "Range up to Nyquist ("
                                                    f"{nyquist:.1f}"
                                                    " Hz)"
                                                ),
                                                range=[1.0, nyquist],
                                            ),
                                            yaxis_title=(
                                                "Power Spectral Density (a.u.²/"
                                                "Hz)"
                                            ),
                                            yaxis_type="log",
                                            hovermode="x unified",
                                            legend=dict(
                                                orientation="h",
                                                y=1.04,
                                                yanchor="bottom",
                                                x=0.5,
                                                xanchor="center",
                                                font=dict(size=11),
                                            ),
                                        )
                                        self._render_and_capture_plotly(
                                            fig_psd,
                                            width="stretch",
                                            key=(
                                                f"{key_prefix}"
                                                "_"
                                                f"{ch_id}"
                                                "_"
                                                f"{idx}"
                                                "_unified_psd"
                                            ),
                                            config=PLOTLY_CONFIG,
                                        )
                                        alias_caption_part = (
                                            (
                                                "  \n"
                                                ":material/bolt: **Empirical "
                                                "Stimulation Alias Check:** "
                                                f"""{
                                                    foi_alias_info.get(
                                                        "alias_note", ""
                                                    )
                                                }"""
                                            )
                                            if foi_alias_info.get(
                                                "alias_detected"
                                            )
                                            else ""
                                        )
                                        st.caption(
                                            (
                                                ":material/info: **Welch PSD "
                                                "(`1.0–"
                                                f"{nyquist:.1f}"
                                                " Hz` · $\\Delta f = "
                                                f"{fs / nperseg:.2f}"
                                                "\\text{ Hz}$ · "
                                                f"{n_segs}"
                                                " segments)**"
                                                f"{alias_caption_part}"
                                            )
                                        )
                            # pylint: disable-next=broad-exception-caught
                            except Exception as e:
                                st.caption(
                                    (
                                        "Spectral estimation unavailable for "
                                        f"{ch_id}"
                                        ": "
                                        f"{e}"
                                    )
                                )
                        else:
                            st.caption(
                                (
                                    "Signal duration for "
                                    f"{ch_id}"
                                    " too short for spectral estimation (< 2 "
                                    "seconds)."
                                )
                            )

                    # ── Sub-Tab 3 (When ECG Removal OR PARRM is active): Before
                    # vs. After Spectrogram ──
                    if (
                        isinstance(ch_diag, dict)
                        or isinstance(ch_stim_diag, dict)
                    ) and len(sub_tabs) >= 3:
                        with sub_tabs[2]:
                            has_prior_before_stim = (
                                isinstance(ch_stim_diag, dict)
                                and len(stim_input_sig) == len(raw_sig)
                                and self._signals_differ(
                                    stim_input_sig, raw_sig
                                )
                            )
                            has_multi_stages = (
                                (
                                    isinstance(ch_diag, dict)
                                    and isinstance(ch_stim_diag, dict)
                                )
                                or (
                                    isinstance(ch_stim_diag, dict)
                                    and has_bandpass
                                )
                                or (isinstance(ch_diag, dict) and has_bandpass)
                            )
                            tf_stage_mode = "full"
                            if has_multi_stages:
                                stage_opts = [
                                    (
                                        "Cumulative Pipeline (Original Raw vs. "
                                        "Final Output)"
                                    )
                                ]
                                if isinstance(ch_stim_diag, dict):
                                    stage_opts.append(
                                        (
                                            "PARRM Step (Previous Step Output "
                                            "vs. Post-PARRM Cumulative)"
                                        )
                                    )
                                if isinstance(ch_diag, dict):
                                    stage_opts.append(
                                        (
                                            "ECG Step (Previous Step Output "
                                            "vs. Post-PATS Cumulative)"
                                        )
                                    )
                                sel_stage = st.segmented_control(
                                    "Spectrogram comparison stage",
                                    options=stage_opts,
                                    default=stage_opts[0],
                                    key=(
                                        f"{key_prefix}"
                                        "_"
                                        f"{ch_id}"
                                        "_"
                                        f"{idx}"
                                        "_tf_stage_seg"
                                    ),
                                )
                                if sel_stage and "PARRM Step" in str(sel_stage):
                                    tf_stage_mode = "parrm"
                                elif sel_stage and "ECG Step" in str(sel_stage):
                                    tf_stage_mode = "ecg"
                                else:
                                    tf_stage_mode = "full"
                            elif isinstance(ch_stim_diag, dict):
                                tf_stage_mode = "parrm"
                            else:
                                tf_stage_mode = "ecg"

                            if tf_stage_mode == "ecg":
                                before_sig_full = ecg_input_sig
                                after_sig_full = ecg_clean_sig
                                tf_f_max = 45.0
                                title_before = (
                                    "1. Before PATS (Previous Step / Raw LFP "
                                    "Spectrogram — 1–45 Hz)"
                                )
                                title_after = (
                                    "2. After PATS (Cumulative Post-PATS "
                                    "Spectrogram — 1–45 Hz)"
                                )
                                st.caption(
                                    (
                                        "**Before vs. After PATS STFT "
                                        "Spectrogram (`1–45 Hz`):** Vertical "
                                        "broadband stripes in the top panel "
                                        "indicate cardiac QRS impulses removed "
                                        "by PATS."
                                    )
                                )
                            elif tf_stage_mode == "parrm":
                                before_sig_full = stim_input_sig
                                after_sig_full = stim_clean_sig
                                tf_f_max = nyquist
                                prev_step_lbl = (
                                    (
                                        "Previous Step Output (Post-PATS ECG "
                                        "Cleaned)"
                                    )
                                    if (
                                        isinstance(ch_diag, dict)
                                        and ch_ecg_applied
                                        and has_prior_before_stim
                                    )
                                    else (
                                        "Previous Step Output"
                                        if has_prior_before_stim
                                        else "Original Raw LFP"
                                    )
                                )
                                cum_after_lbl = (
                                    "Cumulative Post-PATS + PARRM"
                                    if (
                                        isinstance(ch_diag, dict)
                                        and ch_ecg_applied
                                        and has_prior_before_stim
                                    )
                                    else "Post-PARRM"
                                )
                                title_before = (
                                    "1. Before PARRM — "
                                    f"{prev_step_lbl}"
                                    " (1–"
                                    f"{nyquist:.0f}"
                                    " Hz)"
                                )
                                title_after = (
                                    (
                                        "2. After PARRM — "
                                        f"{cum_after_lbl}"
                                        " (Stim / Subharmonic Removed — 1–"
                                        f"{nyquist:.0f}"
                                        " Hz)"
                                    )
                                    if ch_stim_applied
                                    else (
                                        "2. PARRM Candidate Preview on "
                                        f"{prev_step_lbl}"
                                        " (Raw Retained in Pipeline — 1–"
                                        f"{nyquist:.0f}"
                                        " Hz)"
                                    )
                                )
                                st.caption(
                                    (
                                        "**Before vs. After PARRM STFT "
                                        "Spectrogram (`1–"
                                        f"{nyquist:.0f}"
                                        " Hz`):** Evaluates PARRM directly on "
                                        "the **"
                                        f"{prev_step_lbl}"
                                        "** so previous denoising steps are "
                                        "preserved in the comparison."
                                    )
                                )
                            else:
                                before_sig_full = raw_sig
                                # If neither ECG nor PARRM was applied
                                # (preview-only mode), compare against the
                                # active preview
                                if (
                                    isinstance(ch_stim_diag, dict)
                                    and not ch_stim_applied
                                    and not has_bandpass
                                ):
                                    after_sig_full = stim_clean_sig
                                    after_mode_lbl = (
                                        "Cumulative Pipeline Preview (PARRM "
                                        "Candidate)"
                                    )
                                else:
                                    after_sig_full = proc_sig
                                    after_mode_lbl = (
                                        "Final Cumulative Pipeline Output"
                                    )
                                tf_f_max = (
                                    nyquist
                                    if isinstance(ch_stim_diag, dict)
                                    else 45.0
                                )
                                title_before = (
                                    "1. Original Raw LFP Spectrogram (1–"
                                    f"{tf_f_max:.0f}"
                                    " Hz)"
                                )
                                title_after = (
                                    "2. "
                                    f"{after_mode_lbl}"
                                    " Spectrogram (1–"
                                    f"{tf_f_max:.0f}"
                                    " Hz)"
                                )
                                st.caption(
                                    (
                                        "**Cumulative Pipeline STFT "
                                        "Spectrogram (`1–"
                                        f"{tf_f_max:.0f}"
                                        " Hz`):** Compares the original raw "
                                        "recording against the cumulative "
                                        "output across all active denoising "
                                        "steps."
                                    )
                                )

                            n_pts = min(
                                len(before_sig_full), len(after_sig_full)
                            )
                            if time_view_mode == "Zoomed window (First 8s)":
                                win_len = int(min(n_pts, int(8.0 * fs)))
                                raw_tf = before_sig_full[:win_len]
                                clean_tf = after_sig_full[:win_len]
                            else:
                                raw_tf = before_sig_full[:n_pts]
                                clean_tf = after_sig_full[:n_pts]

                            if len(raw_tf) >= 128:
                                try:
                                    stft_pair = stft_fn(
                                        raw_tf,
                                        clean_tf,
                                        fs,
                                        f_min=1.0,
                                        f_max=tf_f_max,
                                    )
                                    if stft_pair is not None:
                                        f_plot = stft_pair["f_plot"]
                                        t_stft = stft_pair["t_stft"]
                                        p_raw_db = stft_pair["P_raw_db"]
                                        p_clean_db = stft_pair["P_clean_db"]
                                        vmin = stft_pair["vmin"]
                                        vmax = stft_pair["vmax"]

                                        tf_hover = (
                                            "Time: %{x:.2f} s<br>Frequency: "
                                            "%{y:.1f} Hz<br>Power: %{z:.1f} dB "
                                            "a.u.<extra></extra>"
                                        )
                                        p_style = get_active_plot_style()
                                        tf_cmap = p_style.effective_colorscale
                                        fig_tf = make_subplots(
                                            rows=2,
                                            cols=1,
                                            shared_xaxes=True,
                                            vertical_spacing=0.10,
                                            subplot_titles=[
                                                title_before,
                                                title_after,
                                            ],
                                        )
                                        fig_tf.add_trace(
                                            go.Heatmap(
                                                z=p_raw_db,
                                                x=t_stft,
                                                y=f_plot,
                                                zmin=vmin,
                                                zmax=vmax,
                                                colorscale=tf_cmap,
                                                zsmooth="best",
                                                showscale=False,
                                                hovertemplate=tf_hover,
                                            ),
                                            row=1,
                                            col=1,
                                        )
                                        fig_tf.add_trace(
                                            go.Heatmap(
                                                z=p_clean_db,
                                                x=t_stft,
                                                y=f_plot,
                                                zmin=vmin,
                                                zmax=vmax,
                                                colorscale=tf_cmap,
                                                zsmooth="best",
                                                colorbar=dict(
                                                    title="Power (dB a.u.)",
                                                    len=0.88,
                                                    thickness=14,
                                                ),
                                                hovertemplate=tf_hover,
                                            ),
                                            row=2,
                                            col=1,
                                        )
                                        fig_tf.update_layout(
                                            template="plotly_white",
                                            height=540,
                                            margin=dict(t=45, b=40, l=50, r=25),
                                        )
                                        fig_tf.update_yaxes(
                                            title_text="Frequency (Hz)",
                                            range=[1.0, tf_f_max],
                                            row=1,
                                            col=1,
                                        )
                                        fig_tf.update_yaxes(
                                            title_text="Frequency (Hz)",
                                            range=[1.0, tf_f_max],
                                            row=2,
                                            col=1,
                                        )
                                        fig_tf.update_xaxes(
                                            title_text="Time (seconds)",
                                            row=2,
                                            col=1,
                                        )

                                        self._render_and_capture_plotly(
                                            fig_tf,
                                            width="stretch",
                                            key=(
                                                f"{key_prefix}"
                                                "_"
                                                f"{ch_id}"
                                                "_"
                                                f"{idx}"
                                                "_unified_tf"
                                            ),
                                            config=PLOTLY_CONFIG,
                                        )
                                # pylint: disable-next=broad-exception-caught
                                except Exception as e:
                                    st.caption(
                                        (
                                            "Spectrogram comparison "
                                            "unavailable for "
                                            f"{ch_id}"
                                            ": "
                                            f"{e}"
                                        )
                                    )
                            else:
                                st.caption(
                                    (
                                        "Signal duration for "
                                        f"{ch_id}"
                                        " too short for spectrogram (< 128 "
                                        "samples)."
                                    )
                                )

            if key_prefix == "BrainSense Streaming" and ch_tab_labels:
                self._render_streaming_clinical_findings_panel(
                    channel_labels=list(dict.fromkeys(ch_tab_labels)),
                    key_prefix=f"{key_prefix}_on_state",
                )

        return last_fig

    def display_bandpass_filter(
        self,
        key_name: str,
        min_freq: float = 0.5,
        max_freq: float = 124.5,
        step: float = 0.5,
        inline: bool = False,
        default_low_freq: float = 1.0,
        default_high_freq: float = 100.0,
    ):
        """

        Display a bandpass filter configuration panel with sensible defaults and
        collapsible tuning.
        Configured for 0.5 Hz resolution per tick (default 1–100 Hz).

        """
        # Defensively align session state to 0.5 Hz increments if already set
        low_key = key_name + "_low_freq"
        high_key = key_name + "_high_freq"
        order_key = key_name + "_filter_order"
        init_low = max(
            min_freq,
            min(max_freq - step, round(float(default_low_freq) * 2.0) / 2.0),
        )
        init_high = max(
            init_low + step,
            min(max_freq, round(float(default_high_freq) * 2.0) / 2.0),
        )
        if low_key in st.session_state and isinstance(
            st.session_state[low_key], (int, float)
        ):
            st.session_state[low_key] = max(
                min_freq,
                min(
                    max_freq - step,
                    round(st.session_state[low_key] * 2.0) / 2.0,
                ),
            )
        if high_key in st.session_state and isinstance(
            st.session_state[high_key], (int, float)
        ):
            st.session_state[high_key] = max(
                min_freq + step,
                min(max_freq, round(st.session_state[high_key] * 2.0) / 2.0),
            )

        cur_low = float(st.session_state.get(low_key, init_low))
        cur_high = float(st.session_state.get(high_key, init_high))
        cur_order = int(st.session_state.get(order_key, 4))

        def _render_bp_sliders():
            col1, col2, col3 = st.columns(3)
            with col1:
                lf = st.slider(
                    "Low cutoff frequency (Hz):",
                    min_value=min_freq,
                    max_value=round(max_freq - step, 1),
                    step=step,
                    value=init_low,
                    format="%.1f Hz",
                    key=low_key,
                )
            with col2:
                min_high = min(max_freq, round(lf + step, 1))
                if high_key in st.session_state and isinstance(
                    st.session_state[high_key], (int, float)
                ):
                    st.session_state[high_key] = max(
                        min_high,
                        min(
                            max_freq,
                            round(st.session_state[high_key] * 2.0) / 2.0,
                        ),
                    )
                hf = st.slider(
                    "High cutoff frequency (Hz):",
                    min_value=min_high,
                    max_value=max_freq,
                    step=step,
                    value=max(min_high, init_high),
                    format="%.1f Hz",
                    key=high_key,
                )
            with col3:
                fo = st.slider(
                    "Butterworth order:",
                    min_value=2,
                    max_value=20,
                    value=4,
                    key=order_key,
                )
            return lf, hf, fo

        if inline:
            st.markdown(
                (
                    "**:material/tune: Zero-Phase Butterworth Bandpass** — `"
                    f"{cur_low:.1f}"
                    " – "
                    f"{cur_high:.1f}"
                    " Hz` (Order "
                    f"{cur_order}"
                    ")"
                )
            )
            low_freq, high_freq, filter_order = _render_bp_sliders()
        else:
            with st.expander(
                (
                    ":material/tune: **Bandpass Filter Parameters** — Active: `"
                    f"{cur_low:.1f}"
                    " – "
                    f"{cur_high:.1f}"
                    " Hz` (Order "
                    f"{cur_order}"
                    ", Zero-Phase SOS)"
                ),
                expanded=False,
            ):
                low_freq, high_freq, filter_order = _render_bp_sliders()

        return {
            "low_freq": low_freq,
            "high_freq": high_freq,
            "filter_order": filter_order,
        }

    def display_recording_stitch_option(
        self, field_name: str, td_data: list, inline: bool = False
    ) -> bool:
        """

        When 2 or more recordings are selected in the AgGrid and at least one
        base channel
        appears across multiple selected recordings, offer an interactive Stitch
        toggle so
        the user can stitch consecutive interrupted/restarted recording sections
        onto a single
        hardware timeline (while preserving all intra-section packet drops and
        stim-switch gaps).

        """
        if not td_data or not isinstance(td_data, list) or len(td_data) < 2:
            return False

        dp_cls = (
            globals().get("DataProcessor")
            or __import__("processor").DataProcessor
        )
        base_ch_groups = {}
        for rec in td_data:
            if not isinstance(rec, dict):
                continue
            for ch_name, ch_obj in rec.items():
                if ch_name == "key" or not isinstance(ch_obj, dict):
                    continue
                # pylint: disable-next=protected-access
                base_ch, rec_label = dp_cls._extract_base_channel_and_rec_label(
                    ch_name, ch_obj
                )
                base_ch_groups.setdefault(base_ch, []).append(
                    (rec_label, ch_obj)
                )

        stitchable = {k: v for k, v in base_ch_groups.items() if len(v) >= 2}
        if not stitchable:
            return False

        # Compute summary of stitchable pairs and check if any pair is a rapid
        # restart (<= 60s)
        summary_parts = []
        has_rapid_restart = False
        for base_ch, items in stitchable.items():
            # Sort by FirstPacketDateTime / TicksInMses
            def _sort_k(it):
                obj = it[1]
                ticks = obj.get("TicksInMses")
                if (
                    isinstance(ticks, (list, tuple))
                    and len(ticks) > 0
                    and not isinstance(ticks[0], (bool, np.bool_))
                ):
                    try:
                        t_val = float(ticks[0])
                        if np.isfinite(t_val):
                            return (0, t_val, "")
                    except (TypeError, ValueError, IndexError, OverflowError):
                        pass
                return (1, 0.0, str(obj.get("FirstPacketDateTime", "")))

            sorted_items = sorted(items, key=_sort_k)
            labels = [
                it[0] or f"Sec {idx + 1}" for idx, it in enumerate(sorted_items)
            ]
            inter_gaps_s = []
            for idx in range(1, len(sorted_items)):
                prev_obj = sorted_items[idx - 1][1]
                curr_obj = sorted_items[idx][1]
                prev_ticks = prev_obj.get("TicksInMses")
                curr_ticks = curr_obj.get("TicksInMses")
                prev_p = prev_obj.get("GlobalPacketSizes")
                fs_val = DataProcessor.safe_sample_rate_hz(
                    prev_obj.get("SampleRateInHz"), default=250.0
                )
                gap_s = None
                if (
                    isinstance(prev_ticks, (list, tuple))
                    and isinstance(curr_ticks, (list, tuple))
                    and isinstance(prev_p, (list, tuple))
                    and len(prev_ticks) > 0
                    and len(curr_ticks) > 0
                    and len(prev_p) > 0
                    and not any(
                        isinstance(v, (bool, np.bool_))
                        for v in (prev_ticks[-1], prev_p[-1], curr_ticks[0])
                    )
                ):
                    try:
                        end_ms = (
                            float(prev_ticks[-1])
                            + (float(prev_p[-1]) / fs_val) * 1000.0
                        )
                        diff_s = (float(curr_ticks[0]) - end_ms) / 1000.0
                        gap_s = (
                            max(0.0, diff_s)
                            if (np.isfinite(end_ms) and np.isfinite(diff_s))
                            else None
                        )
                    except (TypeError, ValueError, IndexError, OverflowError):
                        gap_s = None
                if gap_s is not None:
                    inter_gaps_s.append(f"+{gap_s:.1f}s")
                    if gap_s <= 60.0:
                        has_rapid_restart = True
            gap_str = (
                f" (inter-recording pauses: {', '.join(inter_gaps_s)})"
                if inter_gaps_s
                else ""
            )
            summary_parts.append(f"`{base_ch}`: {' → '.join(labels)}{gap_str}")

        stitch_key = f"{field_name}_stitch_selected_recordings"
        if inline:
            st.markdown("**:material/link: Multi-Recording Session Stitching**")
        else:
            st.markdown(
                "##### :material/link: Multi-Recording Session Stitching"
            )
        rapid_badge = (
            " — **Rapid Restart Detected (≤60s pause)**"
            if has_rapid_restart
            else ""
        )
        stitch_enabled = st.toggle(
            (
                "Stitch "
                f"{len(td_data)}"
                " selected recordings by matching channel onto a single "
                "timeline"
                f"{rapid_badge}"
            ),
            value=False,
            key=stitch_key,
            help=(
                "Combines multiple selected recordings of the same channel "
                "in chronological order. All internal packet drops and "
                "stimulation-switch blanking intervals within each section "
                "are strictly preserved, and each new recording onset is "
                "marked with a vertical dashed line (▶ Recording k Start)."
            ),
        )
        st.caption(
            ":material/info: **Stitchable Channels:** "
            + " · ".join(summary_parts)
        )
        return bool(stitch_enabled)

    def display_virtual_ring_montage_option(
        self, field_name: str, td_data: list, inline: bool = False
    ) -> bool:
        """

        Render an interactive toggle for Indefinite Streaming to algebraically
        reconstruct
        adjacent bipolar ring channels (`0-1`, `1-2`, `2-3`) from the 3
        hardware-streamed
        wide bipolar channels (`0-3`, `1-3`, `0-2`) per hemisphere, matching the
        Perceive Toolbox.

        """
        if not td_data or not isinstance(td_data, list):
            return False

        avail_sides = []
        avail_pairs_by_side = {}
        for rec in td_data:
            if not isinstance(rec, dict):
                continue
            base_set = {
                str(v.get("BaseChannel") or k.split(" [")[0]).strip()
                for k, v in rec.items()
                if k != "key" and isinstance(v, dict) and "TimeDomainData" in v
            }
            for side in ("Left", "Right"):
                has_03 = f"0-3-{side}" in base_set
                has_13 = f"1-3-{side}" in base_set
                has_02 = f"0-2-{side}" in base_set
                if has_03 and (has_13 or has_02):
                    if side not in avail_sides:
                        avail_sides.append(side)
                    vp = []
                    if has_13:
                        vp.append("0-1")
                    if has_13 and has_02:
                        vp.append("1-2")
                    if has_02:
                        vp.append("2-3")
                    avail_pairs_by_side[side] = vp

        if not avail_sides:
            return False

        all_vp = sorted(
            {p for p_list in avail_pairs_by_side.values() for p in p_list}
        )
        virt_key = f"{field_name}_virtual_ring_montage"
        if inline:
            st.markdown(
                (
                    "**:material/hub: Virtual Adjacent Ring Montage (`0-1`, "
                    "`1-2`, `2-3`)**"
                )
            )
        else:
            st.markdown(
                (
                    "##### :material/hub: Virtual Adjacent Ring Montage "
                    "Reconstruction (`IndefiniteStreaming` Only)"
                )
            )
        virt_enabled = st.toggle(
            (
                "Reconstruct Virtual Adjacent Ring Channels ("
                f"{', '.join(all_vp)}"
                ") for "
                f"{', '.join(avail_sides)}"
                " hemisphere(s)"
            ),
            value=False,
            key=virt_key,
            help=(
                "In Indefinite Streaming, the Percept PC/RC hardware "
                "simultaneously streams 3 wide bipolar pairs per "
                "hemisphere (0-3, 1-3, 0-2) on the same packet clock. "
                "Following the Perceive Toolbox (perceive.m lines "
                "1205-1245), Kirchhoff's voltage law reconstructs the "
                "missing adjacent ring pairs: 0-1 = (0-3) - (1-3), 1-2 = "
                "(0-2) - (0-3) + (1-3), and 2-3 = (0-3) - (0-2)."
            ),
        )
        return bool(virt_enabled)

    def display_time_interval_selector(
        self, field_name: str, td_data: list, inline: bool = False
    ) -> tuple:
        """

        Render a Recording Time-Interval Selector ([t_start, t_end] in seconds
        on the true
        reconstructed hardware timeline, defaulting to the full recording span
        [0.0, wall_dur_s])
        so the user can inspect all contiguous segments/gaps, crop to a clean
        gap-free segment,
        or concatenate surviving segments across packet drops before downstream
        analyses.

        """
        if not td_data or not isinstance(td_data, list):
            return (0.0, None)

        dp_cls = (
            globals().get("DataProcessor")
            or __import__("processor").DataProcessor
        )
        ref_seg_info = None
        max_wall_dur_s = 0.0
        for rec in td_data:
            if not isinstance(rec, dict):
                continue
            for ch_name, ch_obj in rec.items():
                if ch_name == "key" or not isinstance(ch_obj, dict):
                    continue
                s_info = dp_cls.compute_timedomain_segments_and_gaps(ch_obj)
                if s_info["wall_dur_s"] > max_wall_dur_s or (
                    s_info["wall_dur_s"] == max_wall_dur_s
                    and len(s_info["gaps"])
                    > (len(ref_seg_info["gaps"]) if ref_seg_info else 0)
                ):
                    max_wall_dur_s = s_info["wall_dur_s"]
                    ref_seg_info = s_info

        if ref_seg_info is None or max_wall_dur_s <= 0.0:
            return (0.0, None)

        wall_dur_s = round(float(ref_seg_info["wall_dur_s"]), 1)
        stored_dur_s = round(float(ref_seg_info["stored_dur_s"]), 1)
        missing_dur_s = round(float(ref_seg_info["missing_dur_s"]), 2)
        gaps = ref_seg_info["gaps"]
        segments = ref_seg_info["segments"]
        longest_seg = ref_seg_info["longest_segment"]

        if wall_dur_s <= 2.0:
            return (0.0, wall_dur_s if wall_dur_s > 0 else None)

        best_seg = (
            (
                round(float(longest_seg["wall_start_s"]), 1),
                round(float(longest_seg["wall_end_s"]), 1),
            )
            if longest_seg is not None
            else (0.0, wall_dur_s)
        )
        best_seg_dur = (
            round(float(longest_seg["dur_s"]), 1)
            if longest_seg is not None
            else stored_dur_s
        )
        best_seg_idx = (
            int(longest_seg["seg_idx"]) if longest_seg is not None else 1
        )

        slider_key = f"{field_name}_time_interval_slider"
        bounds_sig_key = f"{field_name}_time_interval_max_sig"
        sig_tuple = (
            wall_dur_s,
            stored_dur_s,
            tuple(
                (round(g["wall_start_s"], 2), round(g["wall_end_s"], 2))
                for g in gaps
            ),
        )
        if st.session_state.get(bounds_sig_key) != sig_tuple:
            if bounds_sig_key in st.session_state:
                st.session_state.pop(slider_key, None)
            st.session_state[bounds_sig_key] = sig_tuple

        if inline:
            st.markdown(
                (
                    "**:material/schedule: Recording Time Window** (`0.0 – "
                    f"{wall_dur_s:.1f}"
                    "s`)"
                )
            )
        else:
            st.markdown("##### :material/schedule: Recording Time Interval")
        if gaps:
            timeline_parts = []
            for idx_s, seg in enumerate(segments):
                s_tag = (
                    f"Seg {seg['seg_idx']} [Longest]"
                    if seg["seg_idx"] == best_seg_idx
                    else f"Seg {seg['seg_idx']}"
                )
                timeline_parts.append(
                    (
                        "`"
                        f"{s_tag}"
                        ": "
                        f"{seg['wall_start_s']:.1f}"
                        "–"
                        f"{seg['wall_end_s']:.1f}"
                        "s ("
                        f"{seg['dur_s']:.1f}"
                        "s clean)`"
                    )
                )
                if idx_s < len(gaps):
                    g = gaps[idx_s]
                    if g["type"] == "stim_switch":
                        g_desc = (
                            "Gap "
                            f"{idx_s + 1}"
                            ": "
                            f"{g['wall_start_s']:.1f}"
                            "–"
                            f"{g['wall_end_s']:.1f}"
                            "s ("
                            f"{g['missing_s']:.2f}"
                            "s stim blanking)"
                        )
                    elif g["type"] == "recording_stitch":
                        r_lbl = g.get("rec_label", "Next Rec")
                        ig_s = float(
                            g.get("inter_gap_s", g.get("missing_s", 0.0))
                        )
                        g_desc = (
                            "▶ "
                            f"{r_lbl}"
                            " Start at "
                            f"{g['wall_start_s']:.1f}"
                            "s (+"
                            f"{ig_s:.2f}"
                            "s inter-rec pause)"
                        )
                    else:
                        g_desc = (
                            "Gap "
                            f"{idx_s + 1}"
                            ": "
                            f"{g['wall_start_s']:.1f}"
                            "–"
                            f"{g['wall_end_s']:.1f}"
                            "s ("
                            f"{g['missing_packets']}"
                            " pkt / "
                            f"{g['missing_s']:.2f}"
                            "s missing)"
                        )
                    timeline_parts.append(f"**[{g_desc}]**")

            st.caption(
                (
                    ":material/warning: **True Hardware Timeline:** `0.0 – "
                    f"{wall_dur_s:.1f}"
                    "s` (`"
                    f"{stored_dur_s:.1f}"
                    "s` recorded data + `"
                    f"{missing_dur_s:.2f}"
                    "s` missing across `"
                    f"{len(gaps)}"
                    "` gap(s))  \n"
                )
                + " → ".join(timeline_parts)
            )

            other_viable_segs = [
                s
                for s in segments
                if s["seg_idx"] != best_seg_idx and s["dur_s"] >= 2.0
            ]
            if inline:
                if st.button(
                    (
                        ":material/fit_screen: Full Recording (0.0 – "
                        f"{wall_dur_s:.1f}"
                        "s)"
                    ),
                    key=f"{field_name}_iv_btn_full",
                    width="stretch",
                ):
                    st.session_state[slider_key] = (0.0, float(wall_dur_s))
                if st.button(
                    (
                        ":material/verified: Longest Clean: Seg "
                        f"{best_seg_idx}"
                        " ("
                        f"{best_seg[0]:.1f}"
                        "–"
                        f"{best_seg[1]:.1f}"
                        "s · "
                        f"{best_seg_dur:.1f}"
                        "s)"
                    ),
                    key=f"{field_name}_iv_btn_clean",
                    width="stretch",
                ):
                    st.session_state[slider_key] = (
                        float(best_seg[0]),
                        float(best_seg[1]),
                    )
                for s_extra in other_viable_segs:
                    s_b0 = round(float(s_extra["wall_start_s"]), 1)
                    s_b1 = round(float(s_extra["wall_end_s"]), 1)
                    if st.button(
                        (
                            ":material/content_cut: Seg "
                            f"{s_extra['seg_idx']}"
                            " ("
                            f"{s_b0:.1f}"
                            "–"
                            f"{s_b1:.1f}"
                            "s · "
                            f"{s_extra['dur_s']:.1f}"
                            "s clean)"
                        ),
                        key=f"{field_name}_iv_btn_seg_{s_extra['seg_idx']}",
                        width="stretch",
                    ):
                        st.session_state[slider_key] = (
                            float(s_b0),
                            float(s_b1),
                        )
            else:
                btn_cols = st.columns(2 + len(other_viable_segs))
                with btn_cols[0]:
                    if st.button(
                        (
                            ":material/fit_screen: Full Recording (0.0 – "
                            f"{wall_dur_s:.1f}"
                            "s · "
                            f"{stored_dur_s:.1f}"
                            "s data + "
                            f"{missing_dur_s:.1f}"
                            "s gap)"
                        ),
                        key=f"{field_name}_iv_btn_full",
                        width="stretch",
                    ):
                        st.session_state[slider_key] = (0.0, float(wall_dur_s))
                with btn_cols[1]:
                    if st.button(
                        (
                            ":material/verified: Longest Gap-Free: Seg "
                            f"{best_seg_idx}"
                            " ("
                            f"{best_seg[0]:.1f}"
                            " – "
                            f"{best_seg[1]:.1f}"
                            "s · "
                            f"{best_seg_dur:.1f}"
                            "s clean)"
                        ),
                        key=f"{field_name}_iv_btn_clean",
                        width="stretch",
                    ):
                        st.session_state[slider_key] = (
                            float(best_seg[0]),
                            float(best_seg[1]),
                        )
                for extra_i, s_extra in enumerate(other_viable_segs):
                    with btn_cols[2 + extra_i]:
                        s_b0 = round(float(s_extra["wall_start_s"]), 1)
                        s_b1 = round(float(s_extra["wall_end_s"]), 1)
                        if st.button(
                            (
                                ":material/content_cut: Seg "
                                f"{s_extra['seg_idx']}"
                                " ("
                                f"{s_b0:.1f}"
                                " – "
                                f"{s_b1:.1f}"
                                "s · "
                                f"{s_extra['dur_s']:.1f}"
                                "s clean)"
                            ),
                            key=f"{field_name}_iv_btn_seg_{s_extra['seg_idx']}",
                            width="stretch",
                        ):
                            st.session_state[slider_key] = (
                                float(s_b0),
                                float(s_b1),
                            )

        cur_val = st.session_state.get(slider_key, (0.0, wall_dur_s))
        if not isinstance(cur_val, (tuple, list)) or len(cur_val) != 2:
            cur_val = (0.0, wall_dur_s)
        cur_s = round(max(0.0, min(float(cur_val[0]), wall_dur_s - 0.2)), 1)
        cur_e = round(max(cur_s + 0.2, min(float(cur_val[1]), wall_dur_s)), 1)
        if slider_key in st.session_state:
            st.session_state[slider_key] = (float(cur_s), float(cur_e))
            slider_kwargs = {}
        else:
            slider_kwargs = {"value": (float(cur_s), float(cur_e))}

        slider_label = (
            f"Analysis time window (0.0 – {wall_dur_s:.1f}s):"
            if gaps
            else "Analysis time window (seconds):"
        )
        selected_iv = st.slider(
            slider_label,
            min_value=0.0,
            max_value=float(wall_dur_s),
            step=0.1,
            key=slider_key,
            help=(
                "Operates on the true reconstructed hardware time axis "
                "(matching the LFP Signal Trace plot). When packet drops "
                "or stimulation-switch gaps exist, click 'Longest Clean' "
                "(or any segment button) to analyze a strictly "
                "uninterrupted segment, or keep the full recording and "
                "optionally tick 'Concatenate across gaps' below."
            ),
            **slider_kwargs,
        )
        if isinstance(selected_iv, (tuple, list)) and len(selected_iv) == 2:
            t0, t1 = float(selected_iv[0]), float(selected_iv[1])
        else:
            t0, t1 = 0.0, float(wall_dur_s)

        # pylint: disable-next=protected-access
        s0_sel = dp_cls._wall_time_to_sample_idx(t0, ref_seg_info)
        # pylint: disable-next=protected-access
        s1_sel = dp_cls._wall_time_to_sample_idx(t1, ref_seg_info)
        retained_data_s = max(
            0.0, (s1_sel - s0_sel) / float(ref_seg_info["fs"])
        )
        gaps_in_window = [g for g in gaps if s0_sel < g["sample_idx"] < s1_sel]
        concatenate = False
        if gaps_in_window:
            gap_ranges_str = ", ".join(
                f"{g['wall_start_s']:.1f}–{g['wall_end_s']:.1f}s"
                for g in gaps_in_window
            )
            missing_in_win_s = sum(g["missing_s"] for g in gaps_in_window)
            concatenate = st.checkbox(
                (
                    "Concatenate across gaps ("
                    f"{len(gaps_in_window) + 1}"
                    " segments, "
                    f"{retained_data_s:.1f}"
                    "s data, DC-aligned seams)"
                ),
                value=False,
                key=f"{field_name}_iv_concatenate",
                help=(
                    "When ticked, the segments on either side of each "
                    "packet drop / stimulation-switch gap are joined "
                    "end-to-end, gap markers are removed, and each "
                    "segment's DC offset is aligned at the seams so the "
                    "join does not create a step artifact in the PSD, "
                    "spectrogram, FOOOF, or burst analyses. The time axis "
                    "becomes continuous sample time (0.0 – "
                    f"{retained_data_s:.1f}"
                    "s). Untick to keep the true hardware timeline with "
                    "gaps marked on the LFP signal trace."
                ),
            )
            if concatenate:
                st.caption(
                    (
                        ":material/link: **Concatenated (`0.0 – "
                        f"{retained_data_s:.1f}"
                        "s` continuous):** "
                        f"{len(gaps_in_window)}"
                        " gap(s) at `"
                        f"{gap_ranges_str}"
                        "` (`"
                        f"{missing_in_win_s:.2f}"
                        "s` missing) stitched with DC-aligned seams."
                    )
                )
            else:
                st.caption(
                    (
                        ":material/info: **Window `"
                        f"{t0:.1f}"
                        " – "
                        f"{t1:.1f}"
                        "s` spans "
                        f"{len(gaps_in_window)}"
                        " gap(s) at `"
                        f"{gap_ranges_str}"
                        "` (`"
                        f"{retained_data_s:.1f}"
                        "s` data + `"
                        f"{missing_in_win_s:.2f}"
                        "s` missing).**"
                    )
                )
        elif gaps:
            st.caption(
                (
                    ":material/verified: **Gap-Free Window Selected (`"
                    f"{t0:.1f}"
                    "s – "
                    f"{t1:.1f}"
                    "s` · `"
                    f"{retained_data_s:.1f}"
                    "s` clean data).**"
                )
            )
        elif t0 > 0.0 or t1 < wall_dur_s:
            st.caption(
                (
                    ":material/content_cut: **Cropped Active Window:** `"
                    f"{t0:.1f}"
                    "s – "
                    f"{t1:.1f}"
                    "s` (`"
                    f"{retained_data_s:.1f}"
                    "s` of `"
                    f"{stored_dur_s:.1f}"
                    "s` total recording)."
                )
            )
        return (t0, t1, bool(concatenate))

    def display_ecg_removal(
        self,
        field_name: str,
        diagnostics: dict = None,
        gate_summaries: dict = None,
        show_diagnostic_plots: bool = True,
        show_clinical_decision: bool = True,
        target_band: tuple[float, float] | None = None,
        left_ipg_pocket: bool = False,
    ) -> dict:
        """

        Display PATS ECG artifact removal controls, Pre-Flight Quality Gate
        assessment,
        and (optionally) clinical decision controls inside a compact,
        low-cognitive-load folder.

        """
        any_ecg_detected = False
        n_flagged = 0
        n_total = len(gate_summaries) if isinstance(gate_summaries, dict) else 0
        if gate_summaries:
            for gate in gate_summaries.values():
                if gate.get("gate_passed", False):
                    any_ecg_detected = True
                    n_flagged += 1

        cur_mode_lbl = str(
            st.session_state.get(
                field_name + "_template_mode_seg", "Continuous Cycle (Balanced)"
            )
            or "Continuous Cycle (Balanced)"
        )
        if "Bounded" in cur_mode_lbl:
            short_mode_str = "Bounded QRS"
        elif "Aggressive" in cur_mode_lbl or "Adaptive" in cur_mode_lbl:
            short_mode_str = "Adaptive Per-Beat"
        else:
            short_mode_str = "Continuous Cycle"

        if n_total > 0:
            gate_hdr_str = (
                f"{n_flagged}/{n_total} channel(s) flagged (ECG Suspected)"
                if n_flagged > 0
                else f"0/{n_total} channels flagged (Clean — Raw Recommended)"
            )
        else:
            gate_hdr_str = "3-Tier Screening Gate"

        with st.expander(
            (
                ":material/monitor_heart: **ECG Artifact Suppression** — "
                f"{gate_hdr_str}"
                " · Mode: `"
                f"{short_mode_str}"
                "`"
            ),
            expanded=False,
        ):
            pocket_note = (
                " **Left-Chest IPG pocket:** cardiac dipole vector sits near "
                "wide Left bipolar channels (`0–3` / `0–2`)."
                if left_ipg_pocket
                else ""
            )
            st.caption(
                (
                    "**Probabilistic Adaptive Template Subtraction (PATS):** "
                    "Automated 3-Tier ECG Screening Gate (`Autocorr r ≥ 0.20`, "
                    "`RR CV ≤ 25%`, `Kurtosis ≥ 4.0` with cardiac "
                    "periodicity). `5–12 Hz` QRS detector pre-filter isolates "
                    "cardiac R-peaks without filtering the actual LFP signal."
                    f"{pocket_note}"
                )
            )

            # 1. Quality Gate Summary — Horizontal Channel Subtabs
            if gate_summaries:
                gate_keys = list(gate_summaries.keys())
                gate_tab_labels = [
                    self._format_channel_tab_label(
                        ch_key.split("|")[0], ch_key.split("|")[1]
                    )
                    if "|" in ch_key
                    else self._format_channel_tab_label("", ch_key)
                    for ch_key in gate_keys
                ]
                gate_tabs = self._open_channel_tabs(gate_tab_labels)
                for g_tab, ch_key in zip(gate_tabs, gate_keys):
                    with g_tab:
                        gate = gate_summaries[ch_key]
                        passed = gate.get("gate_passed", False)
                        hr = gate.get("heart_rate_bpm", 0.0)
                        kurt = gate.get("kurtosis", 0.0)
                        r_max = gate.get("autocorr_max", 0.0)
                        cv_rr = gate.get("rr_cv", 0.0) * 100.0

                        if passed:
                            st.markdown(
                                (
                                    "**"
                                    f"{ch_key}"
                                    "** &nbsp; :orange-badge[:material/"
                                    "warning: ECG artifact suspected] — *PATS "
                                    "subtraction recommended.*"
                                )
                            )
                        else:
                            st.markdown(
                                (
                                    "**"
                                    f"{ch_key}"
                                    "** &nbsp; :green-badge[:material/"
                                    "check_circle: Low artifact / Clean] — "
                                    "*Retaining raw signal recommended.*"
                                )
                            )

                        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                        with col_m1:
                            st.metric(
                                "Heart rate",
                                f"{hr:.1f} bpm" if hr > 0 else "N/A",
                            )
                        with col_m2:
                            st.metric("Autocorr r_max", f"{r_max:.2f}")
                        with col_m3:
                            st.metric("RR regularity", f"{cv_rr:.1f}%")
                        with col_m4:
                            st.metric("QRS kurtosis", f"{kurt:.1f}")
            else:
                st.caption("Awaiting initial quality gate evaluation...")

            st.markdown("---")
            # 2. Algorithm & Detection Tuning (Full-width segmented control so
            # all 3 buttons fit cleanly)
            mode_options = [
                "Bounded QRS (Conservative)",
                "Continuous Cycle (Balanced)",
                "Adaptive Per-Beat (Aggressive)",
            ]
            # Migrate legacy label if stored in session state
            seg_key = field_name + "_template_mode_seg"
            if (
                seg_key in st.session_state
                and st.session_state[seg_key] not in mode_options
            ):
                old_v = str(st.session_state[seg_key])
                if "Bounded" in old_v:
                    st.session_state[seg_key] = mode_options[0]
                elif "Aggressive" in old_v or "Adaptive" in old_v:
                    st.session_state[seg_key] = mode_options[2]
                else:
                    st.session_state[seg_key] = mode_options[1]

            col_mode, col_fast = st.columns(
                [3.4, 1.0], vertical_alignment="bottom"
            )
            with col_mode:
                template_mode_choice = st.segmented_control(
                    "Cardiac template fitting mode",
                    options=mode_options,
                    default=mode_options[1],
                    key=seg_key,
                    help=(
                        "Bounded QRS (Conservative): Restricts subtraction "
                        "strictly to [-100 ms, +180 ms] around each R-peak "
                        "with a physical-domain Tukey taper, leaving "
                        "inter-beat diastole 100% untouched. Continuous "
                        "Cycle (Balanced): Original PATS 1.2×RR "
                        "state-space model with PCA shape subspace "
                        "(variant=4), strict partition-of-unity overlap "
                        "cross-fading, and linear gap interpolation. "
                        "Adaptive Per-Beat (Aggressive): Combines PATS "
                        "Kalman-RTS tracking with ±2 sample micro-lag "
                        "alignment and per-beat ordinary least-squares "
                        "amplitude scaling across the full QRS-T envelope."
                    ),
                )
                if not template_mode_choice:
                    template_mode_choice = mode_options[1]

                if "Bounded" in str(template_mode_choice):
                    template_mode = "bounded"
                elif "Aggressive" in str(
                    template_mode_choice
                ) or "Adaptive" in str(template_mode_choice):
                    template_mode = "aggressive"
                else:
                    template_mode = "continuous"

            with col_fast:
                fast_mode = st.checkbox(
                    "Fast streaming mode",
                    value=True,
                    key=field_name + "_fast",
                    help=(
                        "When checked, uses 1-pass analytical Kalman-RTS "
                        "smoothing. Uncheck for offline 2-pass Empirical Bayes "
                        "(EM) covariance refinement."
                    ),
                )

            if template_mode == "aggressive":
                template_gain = st.slider(
                    "Cardiac subtraction gain",
                    min_value=0.70,
                    max_value=1.50,
                    value=1.00,
                    step=0.05,
                    key=field_name + "_template_gain",
                    help=(
                        "Fine-tune cardiac artifact cancellation strength on "
                        "top of per-beat OLS scaling (1.0 = optimal "
                        "least-squares fit)."
                    ),
                )
            else:
                template_gain = 1.00

            col1, col2 = st.columns(2)
            with col1:
                fp1 = st.number_input(
                    "QRS detector low cutoff (Hz)",
                    min_value=1.0,
                    max_value=15.0,
                    value=5.0,
                    step=0.5,
                    key=field_name + "_fp1",
                    help=(
                        "Pre-filter highpass cutoff to eliminate slow "
                        "electrode baseline drift and respiration (< 5 Hz)."
                    ),
                )
                fp2 = st.number_input(
                    "QRS detector high cutoff (Hz)",
                    min_value=8.0,
                    max_value=25.0,
                    value=12.0,
                    step=0.5,
                    key=field_name + "_fp2",
                    help=(
                        "Pre-filter lowpass cutoff engineered strictly below "
                        "13 Hz so physiological beta bursts are never mistaken "
                        "for heartbeats. Does not filter the actual LFP data."
                    ),
                )
            with col2:
                thr = st.slider(
                    "Peak detection threshold factor (thr)",
                    min_value=0.05,
                    max_value=0.50,
                    value=0.20,
                    step=0.01,
                    key=field_name + "_thr",
                    help=(
                        "Controls R-peak detection sensitivity. Lower this "
                        "(e.g. 0.10–0.15) if cardiac spikes are missed; raise "
                        "it (e.g. 0.25–0.35) if noise triggers false peaks."
                    ),
                )
                refractory_sec = st.slider(
                    "Physiological refractory (s)",
                    min_value=0.25,
                    max_value=0.75,
                    value=0.40,
                    step=0.05,
                    key=field_name + "_refractory",
                    help=(
                        "Minimum duration between consecutive R-peaks. 0.40 s "
                        "corresponds to max 150 bpm, preventing false T-wave "
                        "triggers."
                    ),
                )

        if diagnostics and show_diagnostic_plots:
            diag_clean_rec = {"key": "Record"}
            diag_raw_rec = {"key": "Record"}
            for ch_key, diag in diagnostics.items():
                rec_k, ch_n = (
                    ch_key.split("|", 1)
                    if "|" in ch_key
                    else ("Record", ch_key)
                )
                diag_clean_rec["key"] = rec_k
                diag_raw_rec["key"] = rec_k
                fs_d = float(diag.get("fs", 250.0))
                diag_clean_rec[ch_n] = {
                    "TimeDomainData": list(diag.get("clean_signal", [])),
                    "SampleRateInHz": fs_d,
                }
                diag_raw_rec[ch_n] = {
                    "TimeDomainData": list(diag.get("raw_signal", [])),
                    "SampleRateInHz": fs_d,
                }
            self.display_brainsense_streaming(
                [diag_clean_rec],
                raw_data=[diag_raw_rec],
                ecg_diagnostics=diagnostics,
                ecg_params={
                    "apply_subtraction": True,
                    "template_mode": template_mode,
                    "template_gain": template_gain,
                },
                key_prefix=field_name,
                target_band=target_band,
            )

        # 3. Clinical Decision Card (Rendered inline when
        # show_clinical_decision=True, or at the end below Signal & Spectrum
        # Inspector)
        if show_clinical_decision:
            dec_info = self.display_ecg_clinical_decision(
                field_name,
                gate_summaries=gate_summaries,
                diagnostics=diagnostics,
            )
            apply_sub = dec_info["apply_subtraction"]
            channel_decisions = dec_info["channel_decisions"]
        else:
            channel_decisions = {}
            if gate_summaries:
                for ch_key, gate in gate_summaries.items():
                    ch_dec_key = f"{field_name}_ch_decision_{ch_key}"
                    if ch_dec_key in st.session_state:
                        channel_decisions[ch_key] = (
                            st.session_state[ch_dec_key]
                            == "Apply PATS ECG Subtraction"
                        )
                    else:
                        channel_decisions[ch_key] = bool(
                            gate.get("gate_passed", False)
                        )
            decision_key = f"{field_name}_decision_radio"
            if channel_decisions:
                apply_sub = any(channel_decisions.values())
            elif decision_key in st.session_state:
                apply_sub = (
                    st.session_state[decision_key]
                    == "Apply PATS ECG Subtraction"
                )
            else:
                apply_sub = bool(any_ecg_detected)

        return {
            "apply_subtraction": apply_sub,
            "channel_decisions": channel_decisions,
            "fp1": fp1,
            "fp2": fp2,
            "thr": thr,
            "refractory_sec": refractory_sec,
            "fast_mode": fast_mode,
            "template_mode": template_mode,
            "template_gain": template_gain,
        }

    def display_ecg_clinical_decision(
        self,
        field_name: str,
        gate_summaries: dict = None,
        diagnostics: dict = None,
    ) -> dict:
        """

        Render the Clinical Decision folder at the end (below the Signal &
        Spectrum Inspector), allowing per-channel selection of PATS ECG
        subtraction vs. retaining the original raw signal via a compact
        scrollable triage table.

        """
        del diagnostics
        options = ["Apply PATS ECG Subtraction", "Retain Original Raw Signal"]
        channel_decisions: dict[str, bool] = {}
        any_ecg_detected = False
        if gate_summaries:
            for gate in gate_summaries.values():
                if gate.get("gate_passed", False):
                    any_ecg_detected = True
                    break

        gate_keys = (
            list(gate_summaries.keys())
            if isinstance(gate_summaries, dict)
            else []
        )

        def _lbl(k):
            return (
                self._format_channel_tab_label(k.split("|")[0], k.split("|")[1])
                if "|" in k
                else self._format_channel_tab_label("", k)
            )

        dec_keys = {k: f"{field_name}_ch_decision_{k}" for k in gate_keys}
        gate_default = {
            k: (
                options[0]
                if bool(gate_summaries[k].get("gate_passed", False))
                else options[1]
            )
            for k in gate_keys
        }
        prev_bool = {
            k: (
                st.session_state.get(dec_keys[k], gate_default[k]) == options[0]
            )
            for k in gate_keys
        }
        n_total = len(gate_keys)
        n_flagged = sum(
            1
            for k in gate_keys
            if bool(gate_summaries[k].get("gate_passed", False))
        )
        n_sub_hdr = sum(1 for v in prev_bool.values() if v)
        n_raw_hdr = n_total - n_sub_hdr
        if n_total > 0:
            exp_title = (
                ":material/fact_check: **Artifact Removal Decision — "
                "Per-Channel ECG Subtraction** — "
                f"{n_sub_hdr} Subtract · {n_raw_hdr} Retain "
                f"Raw ({n_flagged}/{n_total} ECG Suspected)"
            )
        else:
            fallback_hdr = "Subtract" if any_ecg_detected else "Retain Raw"
            exp_title = (
                ":material/check_circle: **Artifact Removal Decision — "
                "Per-Channel ECG Subtraction** — "
                f"Active: `{fallback_hdr}`"
            )

        with st.expander(exp_title, expanded=False):
            st.caption(
                (
                    "After inspecting the LFP signal trace, full-Nyquist "
                    "spectrum, and spectrogram comparison above, select per "
                    "channel whether to carry forward the Probabilistic "
                    "Adaptive Template Subtraction (PATS) ECG-subtracted "
                    "signal or retain the original raw LFP."
                )
            )
            if n_total > 0:
                tb_f, b1, b2, b3 = st.columns(
                    [3.6, 2.8, 2.8, 2.8], vertical_alignment="center"
                )
                with tb_f:
                    filt_choice = st.segmented_control(
                        "ECG Triage View",
                        options=["All Channels", "Flagged Only"],
                        default="All Channels",
                        key=f"{field_name}_ecg_dec_filter",
                        label_visibility="collapsed",
                    )
                bulk_target = None
                with b1:
                    if st.button(
                        ":material/auto_fix_high: Follow Quality Gate",
                        key=f"{field_name}_dec_bulk_gate",
                        width="stretch",
                    ):
                        bulk_target = dict(gate_default)
                with b2:
                    if st.button(
                        ":material/done_all: Subtract on all channels",
                        key=f"{field_name}_dec_bulk_all",
                        width="stretch",
                    ):
                        bulk_target = {k: options[0] for k in gate_keys}
                with b3:
                    if st.button(
                        ":material/undo: Retain raw on all channels",
                        key=f"{field_name}_dec_bulk_none",
                        width="stretch",
                    ):
                        bulk_target = {k: options[1] for k in gate_keys}
                if bulk_target is not None:
                    for k, v in bulk_target.items():
                        st.session_state[dec_keys[k]] = v
                    st.session_state[f"{field_name}_ecg_tbl_ver"] = (
                        int(
                            st.session_state.get(f"{field_name}_ecg_tbl_ver", 0)
                        )
                        + 1
                    )
                    st.rerun()

                is_flagged_only = "Flagged" in str(filt_choice or "")
                visible_keys = (
                    [
                        k
                        for k in gate_keys
                        if bool(gate_summaries[k].get("gate_passed", False))
                    ]
                    if is_flagged_only
                    else list(gate_keys)
                )
                channel_decisions = dict(prev_bool)
                if not visible_keys:
                    st.session_state[f"{field_name}_ecg_table_row_keys"] = []
                    st.caption(
                        (
                            ":material/check_circle: No channels triggered the "
                            "automated ECG quality gate. Switch to 'All "
                            "Channels' to inspect or override individual "
                            "channels."
                        )
                    )
                else:
                    rows = []
                    for ch_k in visible_keys:
                        gate = gate_summaries[ch_k]
                        passed = bool(gate.get("gate_passed", False))
                        hr_v = float(gate.get("heart_rate_bpm", 0.0))
                        ac_v = float(gate.get("autocorr_max", 0.0))
                        ku_v = float(gate.get("kurtosis", 0.0))
                        npk_v = int(
                            gate.get("num_peaks", gate.get("r_count", 0))
                        )
                        rows.append(
                            {
                                "Apply PATS": bool(prev_bool[ch_k]),
                                "Recording · Channel": _lbl(ch_k),
                                "Quality Gate": (
                                    tr_text("ECG Suspected")
                                    if passed
                                    else tr_text("Clean / Low Artifact")
                                ),
                                "Cardiac Metrics": (
                                    f"HR {hr_v:.1f} bpm · r={ac_v:.2f} · "
                                    f"Kurt {ku_v:.1f} · {npk_v} "
                                    f"{tr_text('beats')}"
                                ),
                                "Active Pipeline": (
                                    tr_text("Subtract")
                                    if prev_bool[ch_k]
                                    else tr_text("Retain Raw")
                                ),
                            }
                        )
                    tbl_ver = int(
                        st.session_state.get(f"{field_name}_ecg_tbl_ver", 0)
                    )
                    filt_slug = "flagged" if is_flagged_only else "all"
                    editor_key = (
                        f"{field_name}_ecg_dec_table_{filt_slug}_v{tbl_ver}"
                    )
                    st.session_state[f"{field_name}_ecg_table_active_key"] = (
                        editor_key
                    )
                    st.session_state[f"{field_name}_ecg_table_row_keys"] = list(
                        visible_keys
                    )
                    tbl_h = min(380, max(115, 42 + 36 * len(rows)))
                    edited_df = st.data_editor(
                        pd.DataFrame(rows),
                        column_config={
                            "Apply PATS": st.column_config.CheckboxColumn(
                                "Apply PATS",
                                help=(
                                    "Check to carry forward the PATS "
                                    "ECG-subtracted signal; uncheck to retain "
                                    "the original raw LFP."
                                ),
                                default=False,
                            ),
                            "Recording · Channel": st.column_config.TextColumn(
                                "Recording · Channel", disabled=True
                            ),
                            "Quality Gate": st.column_config.TextColumn(
                                "Quality Gate", disabled=True
                            ),
                            "Cardiac Metrics": st.column_config.TextColumn(
                                "Cardiac Metrics", disabled=True
                            ),
                            "Active Pipeline": st.column_config.TextColumn(
                                "Active Pipeline", disabled=True
                            ),
                        },
                        disabled=[
                            "Recording · Channel",
                            "Quality Gate",
                            "Cardiac Metrics",
                            "Active Pipeline",
                        ],
                        hide_index=True,
                        height=tbl_h,
                        width="stretch",
                        key=editor_key,
                    )
                    if isinstance(edited_df, pd.DataFrame) and (
                        "Apply PATS" in edited_df.columns
                    ):
                        col_vals = edited_df["Apply PATS"].tolist()
                        for idx_r, ch_k in enumerate(visible_keys):
                            if idx_r < len(col_vals):
                                channel_decisions[ch_k] = bool(col_vals[idx_r])

                for k, is_on in channel_decisions.items():
                    st.session_state[dec_keys[k]] = (
                        options[0] if is_on else options[1]
                    )
                if channel_decisions != prev_bool:
                    st.rerun()

                n_app = sum(1 for v in channel_decisions.values() if v)
                n_ret = n_total - n_app
                apply_sub = n_app > 0
                if n_app > 0 and n_ret > 0:
                    st.caption(
                        (
                            ":material/check_circle: **Active Per-Channel "
                            f"Pipeline:** PATS ECG subtraction applied to "
                            f"**{n_app}/{n_total}** channel(s); original raw "
                            f"signal retained on **{n_ret}/{n_total}** "
                            "channel(s)."
                        )
                    )
                elif n_app > 0:
                    st.caption(
                        (
                            ":material/check_circle: **Active Pipeline:** PATS "
                            "ECG-subtracted signal carried forward for all "
                            f"{n_app} channels."
                        )
                    )
                else:
                    st.caption(
                        (
                            ":material/info: **Active Pipeline:** Original raw "
                            "signal retained across all channels for "
                            "downstream processing."
                        )
                    )
            else:
                idx_default = 0 if any_ecg_detected else 1
                chosen_decision = st.radio(
                    (
                        "Select action to carry forward through downstream "
                        "analysis pipeline:"
                    ),
                    options=options,
                    index=idx_default,
                    key=f"{field_name}_decision_radio",
                    help=(
                        "Recommended choice is automatically pre-selected "
                        "based on Quality Gate findings."
                    ),
                )
                apply_sub = chosen_decision == "Apply PATS ECG Subtraction"
                if apply_sub:
                    st.caption(
                        (
                            ":material/check_circle: Active: Cleaned signal "
                            "will be used for downstream filtering, "
                            "spectrogram, and FOOOF."
                        )
                    )
                else:
                    st.caption(
                        (
                            ":material/info: Active: Original raw signal will "
                            "be retained for downstream processing."
                        )
                    )

        return {
            "apply_subtraction": apply_sub,
            "channel_decisions": channel_decisions,
        }

    def display_stim_artifact_removal(
        self,
        field_name: str,
        diagnostics: dict = None,
    ) -> dict:
        r"""

        Display Stimulation Artifact Removal controls and per-channel
        diagnostics inside a compact,
        low-cognitive-load folder (`st.expander`) using **PARRM** (Dastin-van
        Rijn et al., *J. Neural Eng.* 2021).
        Scans $0\text{–}125\text{ Hz}$ for direct stimulation fundamentals ($\le
        125\text{ Hz}$), folded aliases,
        and unknown narrowband subharmonics ($f/2, f/3, \dots$), gating
        subtraction so clean signals are retained
        unless an empirical peak is observed or manually forced.

        """
        diag_keys = (
            list(diagnostics.keys()) if isinstance(diagnostics, dict) else []
        )
        n_total = len(diag_keys)
        n_susp = 0
        max_db = 0.0
        for k in diag_keys:
            d_ch = diagnostics[k]
            if bool(d_ch.get("artifact_suspected", False)):
                n_susp += 1
            max_db = max(max_db, float(d_ch.get("peak_atten_db", 0.0)))

        def _parrm_lbl(k):
            return (
                self._format_channel_tab_label(k.split("|")[0], k.split("|")[1])
                if "|" in k
                else self._format_channel_tab_label("", k)
            )

        parrm_options = [
            "Apply PARRM Subtraction",
            "Retain Original Raw Signal",
        ]
        dec_keys = {k: f"{field_name}_parrm_ch_dec_{k}" for k in diag_keys}
        gate_default = {
            k: (
                parrm_options[0]
                if bool(diagnostics[k].get("artifact_suspected", False))
                else parrm_options[1]
            )
            for k in diag_keys
        }
        prev_bool = {
            k: (
                st.session_state.get(dec_keys[k], gate_default[k])
                == parrm_options[0]
            )
            for k in diag_keys
        }
        n_sub_hdr = sum(1 for v in prev_bool.values() if v)
        n_raw_hdr = n_total - n_sub_hdr
        if n_total > 0:
            if n_susp > 0:
                stim_hdr_str = (
                    f"{n_sub_hdr} Subtract · {n_raw_hdr} Retain Raw "
                    f"({n_susp}/{n_total} Peak Observed, Max -{max_db:.1f} dB)"
                )
            else:
                stim_hdr_str = (
                    f"{n_sub_hdr} Subtract · {n_raw_hdr} Retain Raw "
                    f"(0/{n_total} Peak Observed)"
                )
        else:
            stim_hdr_str = "Observed-Peak & Subharmonic Scanner (0–125 Hz)"

        channel_decisions: dict[str, bool] = {}
        selected_peaks_by_channel: dict[str, list[float]] = {}

        with st.expander(
            (
                ":material/electric_bolt: **Stimulation Artifact Suppression** "
                "— "
                f"{stim_hdr_str}"
            ),
            expanded=False,
        ):
            st.caption(
                (
                    "**Period-based Artifact Reconstruction and Removal Method "
                    "(PARRM):** Scans `4–125 Hz` for razor-sharp stimulation "
                    "fundamentals (`≤ 125 Hz`), folded harmonic aliases "
                    "(`> 125 Hz` stim), and unknown subharmonics (`f/2`, "
                    "`f/3`). By default, PARRM only subtracts when a "
                    "narrowband peak is empirically observed."
                )
            )

            if diag_keys:
                tb_f, b1, b2, b3 = st.columns(
                    [3.6, 2.8, 2.8, 2.8], vertical_alignment="center"
                )
                with tb_f:
                    filt_choice = st.segmented_control(
                        "PARRM Triage View",
                        options=["All Channels", "Flagged Only"],
                        default="All Channels",
                        key=f"{field_name}_parrm_dec_filter",
                        label_visibility="collapsed",
                    )
                bulk_target = None
                with b1:
                    if st.button(
                        ":material/auto_fix_high: Follow Observed Gate",
                        key=f"{field_name}_parrm_bulk_gate",
                        width="stretch",
                    ):
                        bulk_target = dict(gate_default)
                with b2:
                    if st.button(
                        ":material/done_all: Subtract on all channels",
                        key=f"{field_name}_parrm_bulk_all",
                        width="stretch",
                    ):
                        bulk_target = {k: parrm_options[0] for k in diag_keys}
                with b3:
                    if st.button(
                        ":material/undo: Retain raw on all channels",
                        key=f"{field_name}_parrm_bulk_none",
                        width="stretch",
                    ):
                        bulk_target = {k: parrm_options[1] for k in diag_keys}
                if bulk_target is not None:
                    for k, v in bulk_target.items():
                        st.session_state[dec_keys[k]] = v
                    st.session_state[f"{field_name}_parrm_tbl_ver"] = (
                        int(
                            st.session_state.get(
                                f"{field_name}_parrm_tbl_ver", 0
                            )
                        )
                        + 1
                    )
                    st.rerun()

                peaks_channels: list[str] = []
                for ch_k in diag_keys:
                    det_pks = list(
                        diagnostics[ch_k].get("detected_peaks") or []
                    )
                    if det_pks:
                        peaks_channels.append(ch_k)
                        pk_map = {
                            p["label"]: float(p["freq_hz"]) for p in det_pks
                        }
                        pk_ms_k = f"{field_name}_parrm_peaks_{ch_k}"
                        stored_lbls = st.session_state.get(
                            pk_ms_k, list(pk_map.keys())[:2]
                        )
                        selected_peaks_by_channel[ch_k] = [
                            pk_map[lb] for lb in stored_lbls if lb in pk_map
                        ]

                is_flagged_only = "Flagged" in str(filt_choice or "")
                visible_keys = (
                    [
                        k
                        for k in diag_keys
                        if bool(diagnostics[k].get("artifact_suspected", False))
                    ]
                    if is_flagged_only
                    else list(diag_keys)
                )
                channel_decisions = dict(prev_bool)
                if not visible_keys:
                    st.session_state[f"{field_name}_parrm_table_row_keys"] = []
                    st.caption(
                        (
                            ":material/check_circle: No narrowband or "
                            "subharmonic stimulation peaks (`4–125 Hz`) "
                            "triggered the automated gate. Switch to 'All "
                            "Channels' to inspect or override individual "
                            "channels."
                        )
                    )
                else:
                    rows = []
                    for ch_k in visible_keys:
                        d_ch = diagnostics[ch_k]
                        suspected = bool(d_ch.get("artifact_suspected", False))
                        applied_ch = bool(d_ch.get("applied", suspected))
                        prom_ratio = float(d_ch.get("prominence_ratio", 1.0))
                        alias_pk = float(
                            d_ch.get(
                                "aliased_peak_hz",
                                d_ch.get("stim_freq_hz", 130.0),
                            )
                        )
                        peak_db = max(
                            0.0, float(d_ch.get("peak_atten_db", 0.0))
                        )
                        cand_db = max(
                            0.0,
                            float(d_ch.get("candidate_peak_atten_db", peak_db)),
                        )
                        eff_hz = float(
                            d_ch.get(
                                "effective_freq_hz",
                                d_ch.get("stim_freq_hz", 130.0),
                            )
                        )
                        ref_p = float(d_ch.get("refined_period", 0.0))
                        n_taps = int(d_ch.get("active_tap_count", 0))
                        cycle_ms = 1000.0 / max(eff_hz, 1e-6)
                        if applied_ch and peak_db >= 0.05:
                            db_s = f"-{peak_db:.1f} dB"
                        elif not applied_ch and cand_db >= 0.5:
                            db_s = (
                                f"0.0 dB ({tr_text('Preview')} "
                                f"-{cand_db:.1f} dB)"
                            )
                        else:
                            db_s = (
                                f"0.0 dB ({tr_text('Skipped')})"
                                if not applied_ch
                                else "0.0 dB"
                            )
                        gate_txt = (
                            (
                                f"{tr_text('Peak Observed')} "
                                f"({prom_ratio:.0f}× @ {alias_pk:.2f} Hz)"
                            )
                            if suspected
                            else (f"{tr_text('Clean')} ({prom_ratio:.1f}× max)")
                        )
                        rows.append(
                            {
                                "Apply PARRM": bool(prev_bool[ch_k]),
                                "Recording · Channel": _parrm_lbl(ch_k),
                                "Screening Gate": gate_txt,
                                "Refined Rate / Period": (
                                    f"{eff_hz:.2f} Hz · {cycle_ms:.1f} ms "
                                    f"({ref_p:.2f} {tr_text('samp')})"
                                ),
                                "Kernel / Attenuation": (
                                    f"{n_taps} {tr_text('taps')} · {db_s}"
                                ),
                            }
                        )
                    tbl_ver = int(
                        st.session_state.get(f"{field_name}_parrm_tbl_ver", 0)
                    )
                    filt_slug = "flagged" if is_flagged_only else "all"
                    editor_key = (
                        f"{field_name}_parrm_dec_table_{filt_slug}_v{tbl_ver}"
                    )
                    st.session_state[f"{field_name}_parrm_table_active_key"] = (
                        editor_key
                    )
                    st.session_state[f"{field_name}_parrm_table_row_keys"] = (
                        list(visible_keys)
                    )
                    tbl_h = min(380, max(115, 42 + 36 * len(rows)))
                    edited_df = st.data_editor(
                        pd.DataFrame(rows),
                        column_config={
                            "Apply PARRM": st.column_config.CheckboxColumn(
                                "Apply PARRM",
                                help=(
                                    "Check to apply PARRM stimulation "
                                    "artifact subtraction; uncheck to retain "
                                    "the original raw signal."
                                ),
                                default=False,
                            ),
                            "Recording · Channel": st.column_config.TextColumn(
                                "Recording · Channel", disabled=True
                            ),
                            "Screening Gate": st.column_config.TextColumn(
                                "Screening Gate", disabled=True
                            ),
                            "Refined Rate / Period": (
                                st.column_config.TextColumn(
                                    "Refined Rate / Period", disabled=True
                                )
                            ),
                            "Kernel / Attenuation": st.column_config.TextColumn(
                                "Kernel / Attenuation", disabled=True
                            ),
                        },
                        disabled=[
                            "Recording · Channel",
                            "Screening Gate",
                            "Refined Rate / Period",
                            "Kernel / Attenuation",
                        ],
                        hide_index=True,
                        height=tbl_h,
                        width="stretch",
                        key=editor_key,
                    )
                    if isinstance(edited_df, pd.DataFrame) and (
                        "Apply PARRM" in edited_df.columns
                    ):
                        col_vals = edited_df["Apply PARRM"].tolist()
                        for idx_r, ch_k in enumerate(visible_keys):
                            if idx_r < len(col_vals):
                                channel_decisions[ch_k] = bool(col_vals[idx_r])

                for k, is_on in channel_decisions.items():
                    st.session_state[dec_keys[k]] = (
                        parrm_options[0] if is_on else parrm_options[1]
                    )

                if peaks_channels:
                    pk_c1, pk_c2 = st.columns([1.4, 2.2])
                    with pk_c1:
                        insp_ch = st.selectbox(
                            "Channel subharmonic peak selection",
                            options=peaks_channels,
                            format_func=_parrm_lbl,
                            key=f"{field_name}_parrm_peak_ch_sel",
                        )
                    det_sel = list(
                        diagnostics[insp_ch].get("detected_peaks") or []
                    )
                    pk_label_to_hz = {
                        p["label"]: float(p["freq_hz"]) for p in det_sel
                    }
                    pk_labels = list(pk_label_to_hz.keys())
                    pk_ms_key = f"{field_name}_parrm_peaks_{insp_ch}"
                    with pk_c2:
                        sel_labels = st.multiselect(
                            "Observed narrowband / subharmonic peaks to remove",
                            options=pk_labels,
                            default=pk_labels[:2],
                            key=pk_ms_key,
                            help=(
                                "Select one or more observed narrowband "
                                "stimulation (≤125 Hz), folded alias, or "
                                "subharmonic peaks to remove sequentially via "
                                "PARRM."
                            ),
                        )
                    selected_peaks_by_channel[insp_ch] = [
                        pk_label_to_hz[lbl]
                        for lbl in sel_labels
                        if lbl in pk_label_to_hz
                    ]
            else:
                st.caption(
                    (
                        "Evaluating per-channel PARRM stimulation artifact "
                        "diagnostics..."
                    )
                )

            # Retrieve default auto-detected rate from diagnostics if available
            default_manual_hz = 130.0
            if diagnostics and isinstance(diagnostics, dict):
                first_d = next(iter(diagnostics.values()), {})
                if isinstance(first_d, dict) and first_d.get("stim_freq_hz"):
                    default_manual_hz = float(first_d["stim_freq_hz"])

            st.markdown("---")
            c_freq1, c_freq2 = st.columns([2.2, 1.2])
            with c_freq1:
                freq_mode_options = [
                    "Auto-Detect (Therapy Group + PSD Peak)",
                    "Manual Stimulation Rate (Hz)",
                ]
                freq_mode_choice = st.segmented_control(
                    "Stimulation frequency source",
                    options=freq_mode_options,
                    default=freq_mode_options[0],
                    key=f"{field_name}_stim_freq_mode_seg",
                    help=(
                        "Auto-Detect scans 4–125 Hz for observed stimulation "
                        "fundamentals, folded aliases, and subharmonics. "
                        "Switch to Manual Rate to force PARRM at a custom "
                        "frequency."
                    ),
                )
                if not freq_mode_choice:
                    freq_mode_choice = freq_mode_options[0]
                stim_freq_mode = (
                    "manual" if "Manual" in str(freq_mode_choice) else "auto"
                )
            with c_freq2:
                stim_freq_hz = st.number_input(
                    "Stimulation frequency (Hz)",
                    min_value=4.0,
                    max_value=250.0,
                    value=round(float(default_manual_hz), 2),
                    step=1.0,
                    key=f"{field_name}_stim_freq_hz",
                    help=(
                        "Nominal stimulation or subharmonic frequency in Hz "
                        "(e.g., 62.5 Hz, 125 Hz, 130 Hz, 180 Hz). Used "
                        "directly when Manual mode is selected."
                    ),
                )

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                win_time_sec = st.slider(
                    "Template half-window span (winTime, s)",
                    min_value=0.5,
                    max_value=6.0,
                    value=2.0,
                    step=0.5,
                    key=f"{field_name}_parrm_win_time",
                    help=(
                        "Half-width of the sliding window in seconds (`winSize "
                        "= ceil(fs * winTime)`)."
                    ),
                )
                skip_time_sec = st.slider(
                    "Center omission half-width (skipTime, s)",
                    min_value=0.004,
                    max_value=0.100,
                    value=0.020,
                    step=0.004,
                    format="%.3f",
                    key=f"{field_name}_parrm_skip_time",
                    help=(
                        "Half-width omitted around lag 0 (`skipSize = ceil(fs "
                        "* skipTime)`) to avoid subtracting endogenous LFP "
                        "oscillations."
                    ),
                )
            with p_col2:
                per_dist = st.slider(
                    "Period-space neighborhood (perDist, samples)",
                    min_value=0.005,
                    max_value=0.100,
                    value=0.020,
                    step=0.005,
                    format="%.3f",
                    key=f"{field_name}_parrm_per_dist",
                    help=(
                        "Maximum modulo-T phase distance in samples "
                        "(`PeriodWidth`) included in the pulse template "
                        "average."
                    ),
                )
                direction = st.selectbox(
                    "Template causality direction",
                    options=["both", "past", "future"],
                    index=0,
                    key=f"{field_name}_parrm_direction",
                    help=(
                        "'both' uses symmetric past + future pulses (zero "
                        "phase); 'past' uses causal past pulses only."
                    ),
                )
            refine_period = st.checkbox(
                (
                    "Sub-sample period refinement (`FindPeriodLFP` harmonic "
                    "regression + Nelder-Mead simplex)"
                ),
                value=True,
                key=f"{field_name}_parrm_refine",
                help=(
                    "When enabled, refines the nominal period T = fs / f_stim "
                    "to sub-sample precision before constructing the "
                    "PeriodicFilter kernel."
                ),
            )

        return {
            "method": "parrm",
            "stim_freq_mode": stim_freq_mode,
            "stim_freq_hz": float(stim_freq_hz),
            "win_time_sec": float(win_time_sec),
            "skip_time_sec": float(skip_time_sec),
            "per_dist": float(per_dist),
            "direction": str(direction),
            "refine_period": bool(refine_period),
            "only_when_observed": True,
            "channel_decisions": channel_decisions,
            "selected_peaks_by_channel": selected_peaks_by_channel,
        }


StreamingView = StreamingViewMixin
