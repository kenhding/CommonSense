"""Root Streamlit & AgGrid view facade for the CommonSense DBS Platform."""

from collections.abc import Callable
import contextlib
from datetime import datetime
import hashlib
import html
import json
from numbers import Integral
import os
import re
import sys
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from st_aggrid import AgGrid, GridUpdateMode, JsCode
from st_aggrid.grid_options_builder import GridOptionsBuilder
import streamlit as st

from core.asset_loader import (
    load_asset_text,
    load_css_style_block,
    load_html_fragments,
    load_js_script_block,
    render_error_boundary_card_html,
    render_html_template,
    render_loading_banner_html,
)
from core.config import (
    DEMO_DATASET_SCOPES,
    PLOTLY_CONFIG,
    compute_text_digest,
    format_utc_badge,
    sanitize_utc_offset_minutes,
    shift_datetime_obj,
    shift_iso_timestamp_str,
)
from core.diagnostics import (
    KEY_SENT_BUG_REPORTS,
    build_mailto_fallback_url,
    normalize_structured_error_tags,
    scrub_report_user_note,
    send_bug_report_webhook,
)
from core.i18n import (
    KEY_LAST_SYNCED_EMR_LANG,
    get_ui_lang,
    install_streamlit_i18n_adapter,
    localize_plotly_figure,
    render_ui_lang_switcher,
    tr,
    tr_text,
)
from core.plot_style import (
    apply_plot_style_to_figure,
    get_active_plot_style,
)
from core.report_exporter import ClinicalReportExporter
from core.session_store import (
    KEY_ACTIVE_DATASET_FP,
    KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
    KEY_DATA_SUMMARY_DRAFT_ENABLED,
    KEY_DATA_SUMMARY_DRAFT_LANG,
    KEY_DATA_SUMMARY_DRAFT_TEXT,
    KEY_DISPLAY_TZ_OFFSET_MIN,
    KEY_LFP_SELECTED_EVENTS,
    KEY_SNAPSHOT_AGGRID_PRESELECT,
    KEY_VISIT_PRESET,
    is_patient_scoped_ui_state_key,
    is_ui_state_owner_matching_model,
)
from processor import DataProcessor
from views import (
    DeviceLeadViewMixin,
    SpectralCfcViewMixin,
    StreamingViewMixin,
    TimelineNavResult,
    TimelineViewMixin,
)

_NATURAL_SORT_JS = JsCode(load_asset_text("js/aggrid_natural_sort.js"))

_AGGRID_RIGHT_FILTER_CSS = {
    "#gridContainer": {"width": "100% !important"},
    ".ag-cell-label-container": {
        "flex-direction": "row-reverse !important",
        "justify-content": "space-between !important",
    },
    ".ag-right-aligned-header .ag-cell-label-container": {
        "flex-direction": "row-reverse !important",
        "justify-content": "space-between !important",
    },
    ".ag-header-cell-label": {
        "flex-direction": "row !important",
        "justify-content": "flex-start !important",
        "text-align": "left !important",
        "flex": "1 1 auto !important",
    },
    ".ag-right-aligned-header .ag-header-cell-label": {
        "flex-direction": "row !important",
        "justify-content": "flex-start !important",
        "text-align": "left !important",
        "flex": "1 1 auto !important",
    },
    ".ag-right-aligned-cell": {
        "text-align": "left !important",
        "justify-content": "flex-start !important",
    },
}

_RESPONSIVE_TYPOGRAPHY_CSS = load_css_style_block("styles/clinical_theme.css")

_OVERFLOW_TOOLTIP_JS = load_js_script_block(
    "js/overflow_tooltip_and_tabs.js", verify_dompurify_safe=True
)
_WIDGET_I18N_JS = load_js_script_block(
    "js/widget_i18n.js", verify_dompurify_safe=True
)
_AGGRID_LABEL_FORMATTER_JS = load_asset_text(
    "js/aggrid_label_formatter.js"
).strip()


def _install_slim_plotly_white_template() -> None:
    """Trim unused 3D/geo/carpet trace trees from plotly_white template."""
    try:
        base_tpl = pio.templates["plotly_white"]
        kept_traces = (
            "bar",
            "box",
            "heatmap",
            "histogram",
            "pie",
            "scatter",
            "scattergl",
            "scatterpolar",
            "table",
            "violin",
        )
        slim_data = {
            t_name: getattr(base_tpl.data, t_name)
            for t_name in kept_traces
            if getattr(base_tpl.data, t_name, None)
        }
        pio.templates["plotly_white"] = go.layout.Template(
            layout=base_tpl.layout,
            data=slim_data,
        )
        pio.templates.default = "plotly_white"
    except (AttributeError, KeyError, TypeError, ValueError):
        pass


_install_slim_plotly_white_template()


_AGGRID_HEADER_TOOLTIPS: dict[str, str] = {
    "Rank": (
        "Monopolar contact priority ranked by the selected projection method "
        "(normalized Beta Score %). #1 is the primary candidate contact when "
        "resolved."
    ),
    "Contact": (
        "Physical electrode contact on this lead (0, 1A–1C, 2A–2C, 3 or "
        "0, 1, 2, 3 matching all Percept JSON channel names)."
    ),
    "Beta Score & Tier": (
        "Normalized pseudo-monopolar score (100% = strongest contact on "
        "lead) and candidate tier: Primary Hotspot (>70%), Moderate "
        "(40–70%), or Low (<40%)."
    ),
    "Per-Method Ranks (Euc · Str · Bus)": (
        "Individual monopolar contact rank and relative score (%) from each "
        "of the 3 published projection methods: Behnke Inverse-Square 1/d² "
        "(2025), Strelow Distance 1/d (2022), and Busch Vertical×Ring "
        "(2023; 1A–2C only)."
    ),
    "Reliability & Fit Check": (
        "Actionable clinical reliability check combining contact monopolar "
        "impedance (flags >4,000 Ω High / Open or <250 Ω short), 4s "
        "Sliding-Window Stability (≥75% = steady hotspot vs <50% = brief "
        "burst spike), 1/f impedance bias correction, and Step 1C FOOOF "
        "fit quality."
    ),
    "Active Therapy & Return": (
        "Active stimulation cathode (Cathode − in mA) and electrical return "
        "path (Case + Monopolar vs. Bipolar Return Anode +) from the "
        "Percept JSON."
    ),
    "Impedance (Case Ω)": (
        "Physical Case-to-Contact monopolar impedance (Ω) from "
        "SessionImpedance.Monopolar. Flags open/high impedance (>4,000 Ω "
        "High / Open) or short circuits (<250 Ω)."
    ),
    "FOOOF Periodic (%)": (
        "Relative monopolar score using pure FOOOF periodic power (1/f "
        "floor subtracted)."
    ),
    "Raw Band (%)": (
        "Relative monopolar score using uncorrected raw band power "
        "(includes 1/f impedance floor)."
    ),
    "1/f Bias Shift": (
        "Rank change caused by removing 1/f contact-impedance bias via FOOOF."
    ),
    "Top-2 Window Stability (%)": (
        "Percentage of 4-second sliding windows where this contact ranked "
        "in the Top 2 (≥75% = steady beta source; <50% = driven by brief "
        "transient bursts)."
    ),
    "LZC Complexity": (
        "Projected Lempel-Ziv Complexity (lower = more regular synchronized "
        "oscillations)."
    ),
    "1/f Exponent (χ)": (
        "Projected FOOOF aperiodic 1/f^χ background slope exponent."
    ),
    "Bipolar Pair": (
        "Recorded differential sensing pair on this hemisphere lead."
    ),
    "Survey Pass": (
        "Sequential Survey pass in which this bipolar pair was recorded "
        "(Pass 1 Rings, Pass 2 Horiz Segments, Pass 3 Vert Segments)."
    ),
    "Fit Diagnosis & Action": (
        "Automatic FOOOF spectral fit quality diagnosis: flags any pair "
        "with low model R² (< 0.80) or extreme 1/f slope χ so you can "
        "select and refit it in Step 1C above."
    ),
    "FOOOF R²": (
        "Variance explained (R²) of the FOOOF model fit (≥0.85 indicates a "
        "high-fidelity model fit)."
    ),
    "Dominant Beta Peak": (
        "Center frequency (Hz) and peak height (dB above 1/f^χ) of the "
        "dominant Gaussian peak inside the target band."
    ),
    "Periodic Beta Power": (
        "Mean oscillatory Beta power above the 1/f^χ background inside the "
        "target band (the feature F_b passed into Step 2)."
    ),
    "Adjacent Pair A": (
        "First bipolar ring pair recorded simultaneously in Pass 1."
    ),
    "Adjacent Pair B": (
        "Adjacent bipolar ring pair sharing the middle contact in the same "
        "pass."
    ),
    "Shared Contact": "Physical ring contact shared by Pair A and Pair B.",
    "Zero-Lag r": (
        "Pearson correlation r between bandpassed signals (negative r <= "
        "-0.20 indicates polarity inversion across the shared contact)."
    ),
    "Phase Lag Δφ (°)": (
        "Mean instantaneous Hilbert phase difference Δφ in degrees (|Δφ| >= "
        "115° indicates ~180° dipole phase reversal)."
    ),
    "180° Dipole Phase Reversal": (
        "Indicates whether a focal dipole source sits directly at the "
        "shared middle contact."
    ),
    "Recording": "Chronological recording index within the loaded session(s).",
    "Date Time": (
        "Recording or patient event timestamp from the Percept JSON file."
    ),
    "Event ID": (
        "Unique patient event identifier type recorded by the patient "
        "programmer."
    ),
    "Event Name": (
        "Patient-logged clinical event label (e.g., Medikament, Gut "
        "beweglich, Schlecht beweglich, Dyskinesia)."
    ),
    "Sense ID": (
        "Active sensing configuration or hemisphere channel associated with "
        "the logged event."
    ),
    "Frequency Snapshot": (
        "Indicates whether an out-of-clinic LFP Frequency Snapshot PSD "
        "spectrum was captured at this event."
    ),
    "Source File": (
        "Originating Percept JSON file in multi-file longitudinal sessions."
    ),
    "Channel": "Bipolar sensing electrode channel(s) recorded in this session.",
    "Duration (s)": "Total recorded time-domain duration in seconds.",
    "Sample Rate (Hz)": (
        "Hardware ADC sampling frequency (typically 250 Hz for BrainSense "
        "Time Domain)."
    ),
    "HPF (Hz)": (
        "On-chip hardware High-Pass Filter cutoff frequency "
        "(HighPassFilterInHertz) active during recording."
    ),
    "Integrity": (
        "Packet completeness, stimulation-switch blanking gaps, and SQC "
        "artifact status."
    ),
    "Euclidean # (%)": (
        "Contact rank and relative score (%) using Behnke Inverse-Square 3D "
        "Midpoint Projection (2025)."
    ),
    "Behnke # (%)": (
        "Contact rank and relative score (%) using Behnke Inverse-Square 3D "
        "Midpoint Projection (2025)."
    ),
    "Strelow # (%)": (
        "Contact rank and relative score (%) using Strelow Weighted Endpoint "
        "Distance Projection (2022)."
    ),
    "Busch # (%)": (
        "Contact rank and relative score (%) using Busch Frequency-Resolved "
        "Vertical-Pair × Flanking-Ring Projection (2023; 1A–2C only)."
    ),
    "Muller Ring # (%)": (
        "Ring-level rank and relative score (%) using Muller Pattern-Based "
        "Ring Projection (2025; Rings 0–3)."
    ),
    "Behnke Ring (Exp.) # (%)": (
        "Ring-level rank and relative score (%) using experimental "
        "Behnke-derived normalized inverse-square midpoint projection "
        "(01, 12, 23; Rings 0–3; clinical validation not established)."
    ),
    "Pair Code": "Internal canonical electrode pair code.",
    "Fit Config": (
        "Active FOOOF fit configuration for this bipolar pair (Global "
        "Baseline vs. Custom Channel Override)."
    ),
    "Type": (
        "Bipolar channel geometry type (Hardware Ring, Directional Segment, "
        "or Reconstructed Virtual Ring)."
    ),
    "FOOOF Periodic Power (lin)": (
        "Mean linear oscillatory Beta power above the 1/f^χ background "
        "inside the target frequency band."
    ),
    "FOOOF Periodic (dB > 1/f)": (
        "Mean periodic Beta power in decibels (dB) above the 1/f^χ "
        "aperiodic floor."
    ),
    "FOOOF Peak CF (Hz)": (
        "Center frequency (Hz) of the dominant fitted Gaussian Beta peak."
    ),
    "FOOOF Peak PW (dB)": (
        "Peak height (log10 power / dB above 1/f^χ) of the dominant fitted "
        "Gaussian Beta peak."
    ),
    "Raw Band Power (lin)": (
        "Uncorrected total band power (includes both periodic oscillation "
        "and 1/f contact-impedance floor)."
    ),
    "1/f Offset (b)": "FOOOF aperiodic broadband offset parameter b.",
    "FOOOF MAE": (
        "Mean Absolute Error of the FOOOF spectral fit across the fitted "
        "frequency range."
    ),
    "FOOOF BIC": (
        "Bayesian Information Criterion (BIC) of the selected FOOOF peak model."
    ),
    "BF_01 (Null/Peak)": (
        "Bayes factor comparing the null aperiodic-only model against the "
        "periodic peak model."
    ),
    "Burst Rate (/min)": (
        "Number of beta bursts exceeding the 75th-percentile threshold per "
        "minute."
    ),
    "Pass Timestamp": (
        "Recording timestamp of the survey pass containing this bipolar "
        "channel."
    ),
    "Hardware SQC": (
        "Medtronic hardware Signal Quality Check status (OK vs. artifact "
        "flagged)."
    ),
}

_BURSTS_GT_HEADER_TOOLTIP = (
    "Projected percentage of recording spent in prolonged pathological "
    "beta bursts."
)


class DataView(
    TimelineViewMixin,
    StreamingViewMixin,
    SpectralCfcViewMixin,
    DeviceLeadViewMixin,
):
    """Unified Streamlit, Plotly, and AgGrid view facade for CommonSense."""

    @staticmethod
    def _lookup_column_header_tooltip(col_str: str) -> str:
        """Return raw English tooltip text for a known grid column header."""
        if col_str in _AGGRID_HEADER_TOOLTIPS:
            return _AGGRID_HEADER_TOOLTIPS[col_str]
        if col_str.startswith("Bursts >"):
            return _BURSTS_GT_HEADER_TOOLTIP
        return ""

    def __init__(self):
        """
        Initialize the Plotting object with default colors and styles.
        """
        install_streamlit_i18n_adapter()
        # Muted raw context envelopes so rolling trends and threshold lines
        # remain legible over #E8F0FE aDBS bands
        self._left_color = "rgba(82, 109, 145, 0.44)"
        self._left_std_color = "rgba(82, 109, 145, 0.14)"
        self._right_color = "rgba(176, 96, 116, 0.44)"
        self._right_std_color = "rgba(176, 96, 116, 0.14)"
        self._default_color = (
            "rgba(128, 128, 128, 0.5)"  # Default gray for other hemispheres
        )
        # Default light gray for other STD shadows
        self._default_std_color = "rgba(128, 128, 128, 0.2)"
        self._amplitude_dash = "dash"  # Default dash style for amplitude
        self._captured_report_figures = []
        self.timeline_lens_counts: dict[str, int] = {}
        self._current_report_section = "General"
        self._current_report_subsection = ""
        self._active_fragment_capture_id = None
        self._active_fragment_buffer = None
        self._sidebar_subnav_slots = None
        self._active_export_refresh_fn: Callable[[Any, dict], None] | None = (
            None
        )

    def reset_report_capture(self):
        """Reset captured figures and tables at the start of a render pass."""
        self._captured_report_figures = []
        self._current_report_section = "General"
        self._current_report_subsection = ""
        self._active_fragment_capture_id = None
        self._active_fragment_buffer = None
        self._sidebar_subnav_slots = None
        self._active_export_refresh_fn = None

    def refresh_detached_export_packet(self, model, export_context: dict):
        """Refresh detached export state after `@st.fragment` panel reruns."""
        refresh_fn = self._active_export_refresh_fn
        if refresh_fn is not None:
            refresh_fn(model, export_context)

    @contextlib.contextmanager
    def fragment_report_capture_scope(
        self, fragment_id: str, section: str, subsection: str = ""
    ):
        """Isolate and splice HTML report figures captured in `@st.fragment`."""
        frag_key = str(fragment_id or "").strip()
        if not frag_key:
            yield
            return
        prev_sec = getattr(self, "_current_report_section", "General")
        prev_sub = getattr(self, "_current_report_subsection", "")
        prev_frag = getattr(self, "_active_fragment_capture_id", None)
        prev_buf = getattr(self, "_active_fragment_buffer", None)
        frag_buf: list[dict] = []
        self._current_report_section = str(section or "General")
        self._current_report_subsection = str(subsection or "")
        self._active_fragment_capture_id = frag_key
        self._active_fragment_buffer = frag_buf
        try:
            yield
        finally:
            self._current_report_section = prev_sec
            self._current_report_subsection = prev_sub
            self._active_fragment_capture_id = prev_frag
            self._active_fragment_buffer = prev_buf
        existing = getattr(self, "_captured_report_figures", None)
        if isinstance(existing, list):
            insert_at = next(
                (
                    idx
                    for idx, item in enumerate(existing)
                    if isinstance(item, dict)
                    and item.get("fragment_id") == frag_key
                ),
                len(existing),
            )
            kept_before = [
                item
                for item in existing[:insert_at]
                if not (
                    isinstance(item, dict)
                    and item.get("fragment_id") == frag_key
                )
            ]
            kept_after = [
                item
                for item in existing[insert_at:]
                if not (
                    isinstance(item, dict)
                    and item.get("fragment_id") == frag_key
                )
            ]
            self._captured_report_figures = kept_before + frag_buf + kept_after

    def _render_and_capture_plotly(self, fig, *args, **kwargs):
        """Render a Plotly figure via st.plotly_chart while capturing it for the
        HTML clinical report.
        """
        plot_style = get_active_plot_style()
        apply_plot_style_to_figure(fig, plot_style)
        localize_plotly_figure(fig)
        kwargs.setdefault("config", PLOTLY_CONFIG)
        frag_buf = getattr(self, "_active_fragment_buffer", None)
        frag_id = getattr(self, "_active_fragment_capture_id", None)
        target_list = (
            frag_buf
            if isinstance(frag_buf, list)
            else getattr(self, "_captured_report_figures", [])
        )
        if not kwargs.get("key"):
            idx_num = len(target_list)
            sec_slug = str(
                getattr(self, "_current_report_section", "General")
            ).replace(" ", "_")
            frag_prefix = f"{frag_id}_" if frag_id else ""
            kwargs["key"] = f"plotly_auto_{frag_prefix}{sec_slug}_{idx_num}"
        try:
            target_list.append(
                {
                    "section": getattr(
                        self, "_current_report_section", "General"
                    ),
                    "subsection": getattr(
                        self, "_current_report_subsection", ""
                    ),
                    "fragment_id": frag_id,
                    "key": kwargs.get("key", ""),
                    "fig": fig,
                }
            )
        except (AttributeError, TypeError, ValueError):
            pass
        return st.plotly_chart(fig, *args, **kwargs)

    def popover_or_expander(self, label: str):
        """Open a compact st.popover with fallback to st.expander in tests."""
        disp_lbl = tr_text(label)
        if hasattr(st, "popover"):
            try:
                pop = st.popover(disp_lbl, width="stretch")
                if hasattr(pop, "__enter__"):
                    return pop
            except TypeError:
                try:
                    pop = st.popover(disp_lbl, use_container_width=True)
                    if hasattr(pop, "__enter__"):
                        return pop
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
            except (AttributeError, RuntimeError, ValueError):
                pass
        return st.expander(disp_lbl, expanded=False)

    _popover_or_expander = popover_or_expander

    @classmethod
    def _get_active_display_tz_offset_min(cls) -> int:
        """Return active display timezone offset in signed minutes."""
        raw_m = st.session_state.get(KEY_DISPLAY_TZ_OFFSET_MIN, 0)
        return sanitize_utc_offset_minutes(raw_m)

    @classmethod
    def _format_iso_timestamp_display(
        cls,
        value: Any,
        utc_offset_minutes: int | None = None,
    ) -> str:
        """Format ISO-8601 timestamps as YYYY-MM-DD HH:MM:SS in display TZ."""
        off_min = (
            sanitize_utc_offset_minutes(utc_offset_minutes)
            if utc_offset_minutes is not None
            else cls._get_active_display_tz_offset_min()
        )
        if not isinstance(value, str):
            dt_sh = shift_datetime_obj(value, offset_minutes=off_min)
            return (
                dt_sh.strftime("%Y-%m-%d %H:%M:%S")
                if dt_sh is not None
                else str(value)
            )
        return shift_iso_timestamp_str(value, offset_minutes=off_min)

    def _inject_responsive_typography_css(self):
        """Inject fluid CSS clamp() rules and overflow-only tooltip script."""
        rerun_seq = st.session_state.get("_dbs_rerun_seq")
        if rerun_seq is not None:
            run_token = (int(rerun_seq), get_ui_lang())
            if getattr(self, "_last_css_run_token", None) == run_token:
                return
            self._last_css_run_token = run_token
        st.markdown(_RESPONSIVE_TYPOGRAPHY_CSS, unsafe_allow_html=True)
        if hasattr(st, "html"):
            try:
                chrome = {
                    label: tr_text(label)
                    for label in (
                        "Select all",
                        "Clear all",
                        "Deselect all",
                        "No options",
                        "No results",
                        "No options to select.",
                        "Open",
                        "Close",
                        "Selected values",
                        "Upload",
                        "Upload directories",
                        "Browse files",
                        "Drag and drop files here",
                        "Drag and drop a file here",
                        "Drag and drop file here",
                        "Drag and drop directories here",
                        "Remove {0}",
                        "Help for {0}",
                        "{0} per file",
                    )
                }
                payload = json.dumps(chrome).replace("<", "\\u003c")
                st.html(
                    _WIDGET_I18N_JS.replace("__DBS_WIDGET_I18N__", payload),
                    unsafe_allow_javascript=True,
                )
                st.html(_OVERFLOW_TOOLTIP_JS, unsafe_allow_javascript=True)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass

    _REC_HASH_PREFIX_RE = re.compile(
        r"^(?:Recording|Rec)\s*#?(\d+)\b", re.IGNORECASE
    )
    _REC_LABEL_SPLIT_RE = re.compile(
        r"^(?:((?:Recording|Rec)\s*#?\d+)\s*[-·|]|(\d+)\s*[·|])\s*(.+)$",
        re.IGNORECASE,
    )
    _DATE_LIKE_KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
    _ISO_TS_NORM_RE = re.compile(
        r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.\d+)?"
        r"(?:Z|[+-]\d{2}:\d{2})?"
    )
    _RECENT_TAB_DATES: dict[str, str] = {}

    @classmethod
    def _extract_clean_datetime_from_key(cls, raw_key: str) -> str:
        """Extract clean human-readable date/time string from a record key."""
        txt = str(raw_key or "").strip()
        if not txt:
            return ""
        if "|" in txt:
            txt = txt.split("|", 1)[0].strip()
        if txt.startswith("Stitched (") and ":" in txt:
            txt = txt.split(":", 1)[1].strip()
        tz_off_m = cls._get_active_display_tz_offset_min()
        txt = cls._ISO_TS_NORM_RE.sub(
            lambda m: shift_iso_timestamp_str(
                m.group(0), offset_minutes=tz_off_m
            ),
            txt,
        ).strip()
        if re.search(r"\d{4}-\d{2}-\d{2}", txt):
            return txt
        return ""

    @classmethod
    def _register_tab_date_tooltip(cls, short_lbl: str, orig_key: str) -> str:
        """Cache clean recording timestamp for channel-tab hover tooltips."""
        clean_dt = cls._extract_clean_datetime_from_key(orig_key)
        if short_lbl and clean_dt:
            cls._RECENT_TAB_DATES[short_lbl] = clean_dt
            if len(cls._RECENT_TAB_DATES) > 512:
                oldest = next(iter(cls._RECENT_TAB_DATES))
                cls._RECENT_TAB_DATES.pop(oldest, None)
        return short_lbl

    def _emit_channel_tab_tooltips_payload(self, tab_labels: list) -> None:
        """Emit hidden DOM attribute mapping short tab labels to full dates."""
        if not tab_labels:
            return
        if getattr(st.markdown, "__module__", "").startswith("unittest"):
            return
        tip_map: dict[str, str] = {}
        for raw_lbl in tab_labels:
            s_lbl = str(raw_lbl or "").strip()
            if not s_lbl:
                continue
            dt_str = self._RECENT_TAB_DATES.get(s_lbl, "")
            if not dt_str:
                continue
            loc_lbl = tr_text(s_lbl)
            full_tip = f"{loc_lbl} · {dt_str}"
            tip_map[loc_lbl] = full_tip
            tip_map[s_lbl] = f"{s_lbl} · {dt_str}"
        if not tip_map:
            return
        try:
            esc_json = html.escape(
                json.dumps(tip_map, ensure_ascii=False), quote=True
            )
            st.markdown(
                "<div class='dbs-ch-tab-tips-payload' "
                f"data-dbs-ch-tips='{esc_json}'></div>",
                unsafe_allow_html=True,
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

    @classmethod
    def _normalize_short_rec_tag(cls, text: str) -> str:
        """Normalize numeric or legacy recording labels to 'Rec k'."""
        s = str(text or "").strip()
        if not s or s == "Rec":
            return ""
        if re.fullmatch(r"\d+(?:\.0+)?", s):
            return f"Rec {int(float(s))}"
        return cls._REC_HASH_PREFIX_RE.sub(r"Rec \1", s)

    @classmethod
    def _format_channel_tab_label(
        cls, key: str, channel: str = "", rec_label: str = ""
    ) -> str:
        """Format a record key and channel into a concise clinical label
        (e.g., 'Rec 1 · 1-3-Left'), omitting noisy ISO date prefixes while
        registering full timestamp metadata for hover tooltips.
        """
        orig_key = str(key or "").strip()
        raw_key = orig_key
        raw_ch = str(channel or "").strip()
        raw_rec = cls._normalize_short_rec_tag(rec_label)
        if not raw_ch and "|" in raw_key:
            parts = raw_key.split("|", 1)
            raw_key, raw_ch = parts[0].strip(), parts[1].strip()
        if "|" in raw_key:
            k_parts = [p.strip() for p in raw_key.split("|") if p.strip()]
            for kp in k_parts:
                kp_norm = cls._normalize_short_rec_tag(kp)
                if kp_norm.lower().startswith("rec "):
                    raw_rec = raw_rec or kp_norm
            raw_key = k_parts[0] if k_parts else ""

        clean_ch = cls._REC_HASH_PREFIX_RE.sub(
            r"Rec \1", raw_ch.replace("_", " ").strip()
        )

        m_split = cls._REC_LABEL_SPLIT_RE.match(clean_ch)
        if m_split:
            raw_grp = m_split.group(1) or m_split.group(2) or ""
            rec_part = cls._normalize_short_rec_tag(raw_grp)
            ch_part = m_split.group(3).strip()
            if ch_part.isupper():
                ch_part = ch_part.title()
            return cls._register_tab_date_tooltip(
                f"{rec_part} · {ch_part}", orig_key
            )

        if clean_ch and clean_ch.isupper():
            clean_ch = clean_ch.title()

        if raw_rec and clean_ch:
            return cls._register_tab_date_tooltip(
                f"{raw_rec} · {clean_ch}", orig_key
            )
        if raw_key.startswith("Stitched ("):
            short_stitched = raw_key.split(":", 1)[0].strip()
            out_stitched = (
                f"{short_stitched} · {clean_ch}" if clean_ch else short_stitched
            )
            return cls._register_tab_date_tooltip(out_stitched, orig_key)
        if cls._DATE_LIKE_KEY_RE.match(raw_key):
            out_dt = f"Rec 1 · {clean_ch}" if clean_ch else "Rec 1"
            return cls._register_tab_date_tooltip(out_dt, orig_key)
        if raw_key and clean_ch:
            norm_key = cls._normalize_short_rec_tag(raw_key)
            return cls._register_tab_date_tooltip(
                f"{norm_key} · {clean_ch}", orig_key
            )
        return cls._register_tab_date_tooltip(
            clean_ch or raw_rec or raw_key or "Channel", orig_key
        )

    @staticmethod
    def _as_valid_tab_idx(raw, n_tabs: int) -> int | None:
        """Return integer index in `[0, n_tabs)` or `None` if invalid."""
        if isinstance(raw, Integral) and not isinstance(raw, bool):
            idx = int(raw)
            if 0 <= idx < n_tabs:
                return idx
        return None

    @staticmethod
    def _use_legacy_mocked_tabs() -> bool:
        """Return True in bare unit tests without an active runtime."""
        tabs_mod = getattr(getattr(st, "tabs", None), "__module__", "") or ""
        seg_mod = (
            getattr(getattr(st, "segmented_control", None), "__module__", "")
            or ""
        )
        if tabs_mod.startswith("unittest") and not seg_mod.startswith(
            "unittest"
        ):
            return True
        rt_fn = getattr(getattr(st, "runtime", None), "exists", None)
        if callable(rt_fn) and rt_fn():
            return False
        return not isinstance(st.session_state, dict)

    def peek_active_channel_idx(self, key_prefix: str, n_tabs: int) -> int:
        """Return active channel index for `key_prefix` without mounting UI."""
        if n_tabs <= 0:
            return 0
        eff_prefix = str(key_prefix or f"ch_strip_{n_tabs}")
        seg_key = f"{eff_prefix}_active_ch_seg"
        last_key = f"{eff_prefix}_active_ch_last"
        for cand in (
            st.session_state.get(seg_key),
            st.session_state.get(last_key),
        ):
            valid = self._as_valid_tab_idx(cand, n_tabs)
            if valid is not None:
                return valid
        return 0

    def _resolve_active_channel_tab_idx(
        self, tab_labels: list, key_prefix: str
    ) -> int:
        """Render horizontal underline channel tabs and return active index."""
        n_tabs = len(tab_labels)
        if n_tabs <= 0:
            return 0

        self._emit_channel_tab_tooltips_payload(tab_labels)
        eff_prefix = str(key_prefix or f"ch_strip_{n_tabs}")
        seg_key = f"{eff_prefix}_active_ch_seg"
        last_key = f"{eff_prefix}_active_ch_last"
        opt_indices = list(range(n_tabs))

        prev_valid = self.peek_active_channel_idx(eff_prefix, n_tabs)
        if (
            seg_key in st.session_state
            and self._as_valid_tab_idx(st.session_state.get(seg_key), n_tabs)
            is None
        ):
            st.session_state[seg_key] = prev_valid

        def _sync_channel_selection(sk=seg_key, lk=last_key):
            cur_v = st.session_state.get(sk)
            if cur_v is None:
                prev_raw = st.session_state.get(lk, 0)
                fallback_v = (
                    int(prev_raw)
                    if isinstance(prev_raw, Integral)
                    and not isinstance(prev_raw, bool)
                    and int(prev_raw) >= 0
                    else 0
                )
                st.session_state[sk] = fallback_v
                return
            if (
                not isinstance(cur_v, Integral)
                or isinstance(cur_v, bool)
                or int(cur_v) < 0
            ):
                return
            st.session_state[lk] = int(cur_v)

        seg_lbl = ":material/sensors: Active Recording / Channel"
        seg_hlp = (
            f"Switch across {n_tabs} selected recording/channel tab(s); "
            "only the active channel mounts interactive figures so large "
            "multi-pass surveys stay responsive."
        )
        try:
            strip_ctx = st.container(key=f"{eff_prefix}_ch_tabstrip")
        except TypeError:
            strip_ctx = st.container()
        with strip_ctx:
            if hasattr(st, "segmented_control"):
                chosen_idx = st.segmented_control(
                    seg_lbl,
                    options=opt_indices,
                    default=None if seg_key in st.session_state else prev_valid,
                    key=seg_key,
                    format_func=lambda idx: tr_text(str(tab_labels[idx])),
                    on_change=_sync_channel_selection,
                    help=seg_hlp,
                    label_visibility="collapsed",
                )
            else:
                chosen_idx = st.radio(
                    seg_lbl,
                    options=opt_indices,
                    index=prev_valid,
                    horizontal=True,
                    key=seg_key,
                    format_func=lambda idx: tr_text(str(tab_labels[idx])),
                    help=seg_hlp,
                    label_visibility="collapsed",
                )
        active_idx = self._as_valid_tab_idx(chosen_idx, n_tabs)
        if active_idx is None:
            active_idx = prev_valid
        st.session_state[last_key] = active_idx
        return active_idx

    def _open_channel_tabs(self, tab_labels: list) -> list:
        """
        Open horizontal Streamlit subtabs for a list of channel labels so users
        can switch channels
        with a single click instead of scrolling vertically. Gracefully handles
        unit-test mocks.
        """
        if not tab_labels:
            return []
        self._emit_channel_tab_tooltips_payload(tab_labels)
        loc_labels = [tr_text(str(lbl)) for lbl in tab_labels]
        tabs = list(st.tabs(loc_labels))
        if len(tabs) < len(loc_labels):
            tabs.extend(
                st.container() for _ in range(len(loc_labels) - len(tabs))
            )
        return tabs[: len(loc_labels)]

    def _iter_channel_containers(
        self,
        tab_labels: list,
        items: list,
        key_prefix: str = "",
    ) -> list:
        """Return `[(active_idx, container, item)]` via underline tabs."""
        if not tab_labels or not items:
            return []
        if self._use_legacy_mocked_tabs():
            tabs = self._open_channel_tabs(tab_labels)
            return [
                (idx, tab_ctx, item)
                for idx, (tab_ctx, item) in enumerate(zip(tabs, items))
            ]
        eff_labels = tab_labels[: len(items)]
        active_idx = self._resolve_active_channel_tab_idx(
            eff_labels, key_prefix
        )
        active_idx = min(max(0, active_idx), len(items) - 1)
        return [(active_idx, st.container(), items[active_idx])]

    def display_info(self, info: str):
        """
        Display a placeholder for information messages in the Streamlit app.
        """
        return st.info(info)

    def display_clinical_error_boundary_card(
        self,
        report: dict,
        key_suffix: str = "global",
    ) -> None:
        """Render a calm Zero-PHI recovery card with 1-click bug reporting."""
        if not isinstance(report, dict):
            return
        rep_id = str(report.get("report_id") or "ERR-UNKNOWN")
        scope = str(report.get("scope") or "panel")
        panel_name = str(report.get("panel") or "Analysis Panel")
        safe_key = re.sub(
            r"[^a-zA-Z0-9_]+", "_", f"{rep_id}_{key_suffix}"
        ).strip("_")

        if scope == "panel":
            title = f"{panel_name} encountered an unexpected error"
            body_msg = (
                "Other analysis panels in your session remain active and "
                "unaffected. If you believe this is an application bug, please "
                "report it to the developer below — we will review it for the "
                "next update."
            )
            scope_badge = "Isolated Panel"
        else:
            title = "CommonSense encountered an unexpected processing error"
            body_msg = (
                "Please verify the uploaded JSON export format. If you believe "
                "this is an application bug, please report it to the developer "
                "below — we will review it for the next update."
            )
            scope_badge = "Session Recovery"

        try:
            card_html = render_error_boundary_card_html(
                title=title,
                body_message=body_msg,
                report_id=rep_id,
                scope_badge=scope_badge,
            )
            st.markdown(card_html, unsafe_allow_html=True)
        except (FileNotFoundError, OSError, TypeError, ValueError):
            st.warning(
                f":material/warning: **{title}** (`Ref: {rep_id}`). {body_msg}"
            )

        with st.container(border=True):
            btns_slot = st.container()
            with st.expander(
                ":material/visibility: Inspect anonymous diagnostic payload "
                "(Zero patient data)",
                expanded=False,
            ):
                user_note = st.text_input(
                    "Optional context for developer "
                    "(do not enter patient data):",
                    key=f"bug_report_note_{safe_key}",
                    placeholder=(
                        "e.g., Toggled Extended Beta preset in "
                        "BrainSense Streaming"
                    ),
                )
                clean_tags = normalize_structured_error_tags(
                    report.get("structured_context")
                )
                clean_note = scrub_report_user_note(
                    report,
                    user_note,
                    max_len=240,
                )
                payload_preview = dict(report)
                payload_preview.pop("structured_context", None)
                if clean_tags:
                    payload_preview["structured_context"] = clean_tags
                if clean_note:
                    payload_preview["reporter_note"] = clean_note
                json_str = json.dumps(
                    payload_preview, indent=2, ensure_ascii=False
                )
                st.caption(
                    "Transparency preview: only script frames, rerun UI "
                    "breadcrumbs, and array shape counts are included."
                )
                st.code(json_str, language="json")

            mailto_url = build_mailto_fallback_url(
                report,
                user_note=user_note,
                structured_context=clean_tags,
            )

            fb_store_key = "_pending_bug_report_feedback"
            pending_fb = st.session_state.get(fb_store_key)
            feedback_msg = ""
            feedback_ok = False
            if (
                isinstance(pending_fb, dict)
                and pending_fb.get("report_id") == rep_id
            ):
                st.session_state.pop(fb_store_key, None)
                feedback_msg = str(pending_fb.get("message") or "")
                feedback_ok = bool(pending_fb.get("ok"))

            sent_map = st.session_state.get(KEY_SENT_BUG_REPORTS)
            if not isinstance(sent_map, dict):
                sent_map = {}
            already_sent_msg = sent_map.get(rep_id)

            def _dispatch_send_bug_report() -> None:
                cur_sent = st.session_state.get(KEY_SENT_BUG_REPORTS)
                if not isinstance(cur_sent, dict):
                    cur_sent = {}
                note_val = str(
                    st.session_state.get(
                        f"bug_report_note_{safe_key}", user_note
                    )
                    or ""
                )
                send_res = send_bug_report_webhook(
                    report,
                    user_note=note_val,
                    structured_context=clean_tags,
                )
                st.session_state[fb_store_key] = {
                    "report_id": rep_id,
                    "ok": bool(send_res.ok),
                    "message": str(send_res.message),
                }
                if send_res.ok:
                    cur_sent[rep_id] = str(send_res.message)
                    st.session_state[KEY_SENT_BUG_REPORTS] = cur_sent

            with btns_slot:
                col_send, col_mail, col_dl = st.columns(3)
                with col_send:
                    if already_sent_msg:
                        st.button(
                            ":material/check_circle: Bug Report Sent",
                            key=f"bug_report_sent_btn_{safe_key}",
                            disabled=True,
                            width="stretch",
                        )
                    elif (
                        st.button(
                            ":material/bug_report: Send Bug Report (1-Click)",
                            key=f"bug_report_send_btn_{safe_key}",
                            type="primary",
                            on_click=_dispatch_send_bug_report,
                            width="stretch",
                            help=(
                                "Sends this Anonymized (No Patient Data) "
                                "script error directly to the developer issue "
                                "tracker over HTTPS."
                            ),
                        )
                        and not feedback_msg
                    ):
                        _dispatch_send_bug_report()
                        post_fb = st.session_state.pop(fb_store_key, {})
                        feedback_msg = str(post_fb.get("message") or "")
                        feedback_ok = bool(post_fb.get("ok"))

                with col_mail:
                    if hasattr(st, "link_button"):
                        st.link_button(
                            ":material/mail: Report via Email App",
                            url=mailto_url,
                            width="stretch",
                            help=(
                                "Opens your default email client "
                                "pre-addressed to the developer with an "
                                "anonymized error summary."
                            ),
                        )
                    else:
                        st.markdown(f"[Report via Email App]({mailto_url})")

                with col_dl:
                    st.download_button(
                        label=":material/download: Download Diagnostic (.json)",
                        data=json_str.encode("utf-8"),
                        file_name=f"CommonSense_Diagnostic_{rep_id}.json",
                        mime="application/json",
                        key=f"bug_report_dl_btn_{safe_key}",
                        on_click="ignore",
                        width="stretch",
                        help=(
                            "Downloads the Anonymized (No Patient Data) "
                            "diagnostic JSON bundle for offline or "
                            "firewall-restricted clinic PCs."
                        ),
                    )

                if already_sent_msg:
                    st.success(f":material/check_circle: {already_sent_msg}")
                elif feedback_msg:
                    if feedback_ok:
                        st.success(f":material/check_circle: {feedback_msg}")
                    else:
                        st.warning(f":material/warning: {feedback_msg}")

    def _resolve_asset_path(self, filename: str):
        base_dir = getattr(
            sys, "_MEIPASS", os.path.abspath(os.path.dirname(__file__))
        )
        candidates = [
            os.path.join(base_dir, "assets", filename),
            os.path.join(base_dir, "..", "..", "assets", filename),
            os.path.join(base_dir, "..", "assets", filename),
            os.path.join(os.getcwd(), "assets", filename),
        ]
        return next((p for p in candidates if os.path.exists(p)), None)

    def display_title(self, compact: bool = False):
        """Configure Streamlit page metadata and render hero header."""
        icon_file = self._resolve_asset_path(
            os.path.join("ico", "favicon.svg")
        ) or self._resolve_asset_path("app_icon.png")
        sidebar_logo_file = (
            self._resolve_asset_path("sidebar_logo.svg")
            or self._resolve_asset_path("sidebar_logo.png")
            or icon_file
        )
        icon_path = icon_file if icon_file else ":material/neurology:"
        st.set_page_config(
            page_title="CommonSense — Percept DBS Analytics",
            page_icon=icon_path,
            layout="wide",
        )
        if sidebar_logo_file and hasattr(st, "logo"):
            try:
                st.logo(sidebar_logo_file, size="large", icon_image=icon_file)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                try:
                    st.logo(icon_file)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
        self._inject_responsive_typography_css()

        hero_svg = ""
        try:
            raw_svg = load_asset_text("ico/favicon.svg")
            hero_svg = " ".join(
                line.strip() for line in raw_svg.splitlines() if line.strip()
            ).replace(
                'width="512" height="512"',
                'class="dbs-hero-logo-svg"',
            )
        except (FileNotFoundError, OSError, TypeError, ValueError):
            hero_svg = ""

        del compact
        ui_frags = load_html_fragments("templates/ui_components.html")
        subtitle_txt = tr(
            "app.subtitle",
            default=(
                "Intuitive visualization, signal processing, and longitudinal "
                "analytics for Medtronic Percept™ Deep Brain Stimulation "
                "(DBS) JSON exports."
            ),
        )
        hdr_left, hdr_right = st.columns(
            [4.6, 1.4], vertical_alignment="center"
        )
        with hdr_right:
            render_ui_lang_switcher(location="top")
        with hdr_left:
            if hero_svg:
                st.markdown(
                    render_html_template(
                        ui_frags["hero_banner"], hero_svg=hero_svg
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.title(":material/neurology: CommonSense")

        st.markdown(
            tr(
                "app.hero_badges",
                default=(
                    ":blue-badge[:material/timeline: Chronic Home LFP & "
                    "aDBS Timeline] "
                    ":violet-badge[:material/graphic_eq: 250 Hz Streaming "
                    "· FOOOF Spectral Quantification · Burst Statistics] "
                    ":orange-badge[:material/compass_calibration: 3D "
                    "Directional Contact Ranking] "
                    ":green-badge[:material/shield_lock: Local Deployment "
                    "· Offline Analysis]"
                ),
            )
        )
        st.markdown(
            render_html_template(
                ui_frags["hero_subtitle"],
                subtitle_esc=html.escape(subtitle_txt),
            ),
            unsafe_allow_html=True,
        )

    def display_footer(self):
        """Render the institutional NESA-AI Würzburg footer card."""
        st.space("medium")
        with st.container(border=True):
            footer_col1, footer_col2 = st.columns(
                [2, 1], vertical_alignment="center"
            )
            with footer_col1:
                st.markdown(
                    "**Neural Engineering with Signal Analytics and Artificial "
                    "Intelligence (NESA-AI)**  \n"
                    "Universitätsklinikum Würzburg  \n\n"
                    "**Department of Neurology**  \n"
                    "Josef-Schneider-Str. 11 · 97080 Würzburg, Germany  \n"
                    "**Email:** [Hao.ding@acm.org](mailto:Hao.ding@acm.org)"
                )
            with footer_col2:
                logo_file = self._resolve_asset_path("logo.jpg")
                fallback_url = (
                    "https://raw.githubusercontent.com/"
                    "kenhding/images/main/logo.jpg"
                )
                logo_src = logo_file if logo_file else fallback_url
                st.image(logo_src, width=300)
        live_snap = st.session_state.get("_dbs_live_client_snapshot")
        if isinstance(live_snap, dict):
            snap_attr = html.escape(
                json.dumps(live_snap, default=str), quote=True
            )
            st.markdown(
                "<div class='dbs-live-flight-payload' "
                f"data-dbs-flight-payload='{snap_attr}'></div>",
                unsafe_allow_html=True,
            )

    def display_markdown(self, text: str):
        """Render Markdown text and track active report subsection."""
        if isinstance(text, str) and text.strip().startswith("#"):
            clean_sub = text.strip().lstrip("#").strip()
            for pfx in (
                ":material/compare_arrows:",
                ":material/trending_up:",
                ":material/bar_chart:",
                ":material/schedule:",
            ):
                clean_sub = clean_sub.replace(pfx, "").strip()
            self._current_report_subsection = clean_sub
            st.markdown(tr_text(text))
            return
        st.markdown(text)

    @staticmethod
    def modality_anchor_id(modality_name: str) -> str:
        """Build deterministic HTML anchor ID for a rendered modality header."""
        slug = re.sub(
            r"[^a-z0-9]+", "-", str(modality_name or "section").strip().lower()
        ).strip("-")
        return f"dbs-mod-{slug or 'section'}"

    @staticmethod
    def subpanel_anchor_id(modality_name: str, subpanel_slug: str) -> str:
        """Build deterministic HTML anchor ID for a modality sub-panel."""
        mod_slug = re.sub(
            r"[^a-z0-9]+", "-", str(modality_name or "section").strip().lower()
        ).strip("-")
        sub_slug = re.sub(
            r"[^a-z0-9]+", "-", str(subpanel_slug or "sub").strip().lower()
        ).strip("-")
        return f"dbs-sub-{mod_slug or 'section'}-{sub_slug or 'sub'}"

    def display_subpanel_anchor(
        self, modality_name: str, subpanel_slug: str
    ) -> str:
        """Emit an invisible smooth-scroll HTML anchor for a sub-panel."""
        anchor_id = self.subpanel_anchor_id(modality_name, subpanel_slug)
        st.markdown(
            f"<div id='{anchor_id}' class='dbs-mod-anchor'></div>",
            unsafe_allow_html=True,
        )
        return anchor_id

    def display_header(self, header: str):
        """
        Display a header in the Streamlit app with a smooth-scroll jump anchor.

        Args:
            header (str): The header text to display.
        """
        self._current_report_section = str(header or "General").strip()
        self._current_report_subsection = ""
        anchor_id = self.modality_anchor_id(header)
        st.markdown(
            f"<div id='{anchor_id}' class='dbs-mod-anchor'></div>",
            unsafe_allow_html=True,
        )
        st.header(tr_text(header))

    def display_snapshot_loaded_banner(self, snapshot_meta: dict):
        """Display an informative clinical banner when viewing a reloaded App
        Snapshot JSON.
        """
        if not isinstance(snapshot_meta, dict):
            return
        exp_at = snapshot_meta.get("exported_at", "Unknown date")
        src_files = snapshot_meta.get("source_files") or []
        src_str = (
            ", ".join(str(s) for s in src_files)
            if src_files
            else "session.json"
        )
        mods = snapshot_meta.get("selected_modalities") or []
        mods_str = (
            ", ".join(tr_text(str(m)) for m in mods)
            if mods
            else "All active modalities"
        )
        notes = str(snapshot_meta.get("clinician_notes") or "").strip()

        with st.container(border=True):
            st.markdown(
                tr(
                    "snapshot.loaded_banner",
                    default=(
                        ":material/restore_page: **Session Snapshot "
                        "Loaded** · Exported `{exp_at}` · **Source:** "
                        "`{src_str}` · **Scope:** `{mods_str}`"
                    ),
                    exp_at=exp_at,
                    src_str=src_str,
                    mods_str=mods_str,
                )
            )
            if notes:
                st.info(
                    tr(
                        "snapshot.notes_banner",
                        default=(
                            ":material/clinical_notes: **Session Snapshot "
                            "Notes:** {notes}"
                        ),
                        notes=notes,
                    )
                )

    def display_snapshot_multi_file_conflict_error(
        self, snapshot_files: list, raw_files: list
    ):
        """Display a clear clinical warning when a user uploads an App Snapshot
        JSON alongside other files.
        """
        snap_str = (
            ", ".join(f"`{s}`" for s in (snapshot_files or []))
            or "`snapshot.json`"
        )
        raw_str = ", ".join(f"`{r}`" for r in (raw_files or []))
        with st.container(border=True):
            st.error(
                ":material/block: **Cannot Combine an App Snapshot JSON with "
                "Multiple Files**  \n"
                f"Detected App Snapshot file(s): {snap_str}"
                + (
                    " uploaded alongside raw Percept™ session file(s): "
                    f"{raw_str}."
                    if raw_str
                    else " in a multi-file upload."
                )
            )
            st.info(
                ":material/lightbulb: **Why this is blocked & how to "
                "proceed:**  \n"
                "An **App Snapshot (`.json`)** is a self-contained clinical "
                "state with locked parameter weights, "
                "restored UI selections, and pruned plot data — it cannot be "
                "merged with other files.  \n"
                "- **To view a Snapshot:** Remove the other file(s) so **only "
                "1 App Snapshot `.json` file** is uploaded.  \n"
                "- **To merge longitudinal visits:** Remove the App Snapshot "
                "file(s) and upload only raw **Medtronic Percept™ `.json`** "
                "session exports."
            )

    def get_uploaded_file(self):
        """Render JSON file uploader and demo dataset selector UI."""
        self._inject_responsive_typography_css()
        up_gen = int(st.session_state.get("_uploader_widget_gen", 0) or 0)
        up_key = (
            "percept_json_file_uploader"
            if up_gen == 0
            else f"percept_json_file_uploader_{up_gen}"
        )
        uploaded = st.file_uploader(
            tr(
                "upload.prompt",
                default=(
                    "Upload one or more Percept JSON files for longitudinal "
                    "analysis"
                ),
            ),
            type=["json"],
            accept_multiple_files=True,
            key=up_key,
        )

        # Detect Streamlit `DeletedFile` client/server desync after tab sleep
        # or server reconnect: `st.file_uploader` returns `[]` while React
        # retains ghost file chips in `st.session_state[up_key]`.
        raw_up_state = st.session_state.get(up_key)
        if (
            not uploaded
            and isinstance(raw_up_state, list)
            and len(raw_up_state) > 0
        ):
            st.session_state.pop(up_key, None)
            st.session_state["_uploader_widget_gen"] = up_gen + 1
            st.session_state["_uploader_stale_reconnected"] = True
            st.rerun()
        elif (
            uploaded
            and isinstance(raw_up_state, list)
            and len(raw_up_state) > len(uploaded)
        ):
            n_exp = len(raw_up_state) - len(uploaded)
            st.warning(
                f":material/refresh: **{n_exp} earlier uploaded file(s)** "
                "expired from browser memory after reconnect; re-upload them "
                "if needed for full longitudinal merging."
            )

        if st.session_state.pop("_uploader_stale_reconnected", False):
            st.info(
                tr(
                    "upload.reconnected_info",
                    default=(
                        ":material/refresh: **Session reconnected** — previous "
                        "browser file upload expired from local memory. Please "
                        "re-drop your Percept™ JSON file(s) above or load the "
                        "demo dataset."
                    ),
                )
            )

        if uploaded:
            # If user uploads files, clear demo mode and hide Load Demo button
            st.session_state["_use_demo_file"] = False
        else:
            col1, col2 = st.columns([1, 3], vertical_alignment="center")
            with col1:
                demo_clicked = st.button(
                    tr(
                        "upload.load_demo_btn",
                        default=":material/play_arrow: Load Demo Dataset",
                    ),
                    help=tr(
                        "upload.load_demo_help",
                        default=(
                            "Explore CommonSense with the 3-visit longitudinal "
                            "Bilateral STN showcase dataset."
                        ),
                    ),
                    type="primary",
                    width="stretch",
                    key="load_demo_dataset_btn",
                )
            with col2:
                st.caption(
                    tr(
                        "upload.demo_caption",
                        default=(
                            ":material/auto_awesome: **No data on hand? Try "
                            "the flagship demo** — 3-visit longitudinal "
                            "**Bilateral STN (SenSight™ B33005 · Percept™ RC)**"
                            " clinical showcase."
                        ),
                    )
                )

            if demo_clicked:
                st.session_state["_use_demo_file"] = True

            if st.session_state.get("_use_demo_file", False):
                scope_opts = list(DEMO_DATASET_SCOPES.keys())
                if (
                    "demo_dataset_scope" in st.session_state
                    and st.session_state["demo_dataset_scope"] not in scope_opts
                ):
                    st.session_state["demo_dataset_scope"] = scope_opts[0]
                sb_kwargs = (
                    {}
                    if "demo_dataset_scope" in st.session_state
                    else {"index": 0}
                )
                st.selectbox(
                    tr(
                        "upload.demo_scope_label",
                        default=":material/science: Demo Visit Scope",
                    ),
                    options=scope_opts,
                    key="demo_dataset_scope",
                    format_func=tr_text,
                    help=tr(
                        "upload.demo_scope_help",
                        default=(
                            "Inspect the merged 3-visit longitudinal "
                            "trajectory or isolate an individual clinical "
                            "visit."
                        ),
                    ),
                    **sb_kwargs,
                )

        return uploaded

    def build_data_source_drawer_label(
        self,
        file_names: list | None = None,
        integrity_report: dict | None = None,
        triage_report: dict | None = None,
        is_snapshot_mode: bool = False,
    ) -> str:
        """Build unified Data Source & Integrity header with status badges."""
        fnames = list(file_names or [])
        if not fnames and not is_snapshot_mode:
            return tr(
                "upload.drawer_landing",
                default=(
                    ":material/upload_file: **Upload Percept™ Session JSON or "
                    "Load Demo Dataset**"
                ),
            )
        prefix = tr(
            "upload.drawer_loaded_prefix",
            default=":material/folder_managed: **Data Source & Integrity**",
        )
        badges: list[str] = []
        if is_snapshot_mode:
            badges.append(
                tr_text(
                    ":violet-badge[:material/restore_page: Session Snapshot]"
                )
            )
        elif len(fnames) == 1:
            badges.append(tr_text(":blue-badge[1 JSON file]"))
        else:
            badges.append(tr_text(f":blue-badge[{len(fnames)} JSON files]"))

        if isinstance(integrity_report, dict) and integrity_report:
            total_td = int(integrity_report.get("total_td_recordings", 0) or 0)
            complete_td = int(
                integrity_report.get("complete_td_recordings", 0) or 0
            )
            flagged = integrity_report.get("flagged_recordings") or []
            n_flag = len(flagged)
            comp_color = (
                "green" if (complete_td == total_td and n_flag == 0) else "blue"
            )
            badges.append(
                tr_text(
                    f":{comp_color}-badge[{complete_td}/{total_td} "
                    "TD Recordings Complete]"
                )
            )
            if n_flag > 0:
                badges.append(
                    tr_text(f":orange-badge[{n_flag} Flagged Recording(s)]")
                )

        if isinstance(triage_report, dict):
            n_crit = 0
            n_hw = 0
            for alert in triage_report.get("alerts") or []:
                if not isinstance(alert, dict):
                    continue
                if alert.get("category") == "ecg_pocket":
                    continue
                if alert.get("severity") == "critical":
                    n_crit += 1
                else:
                    n_hw += 1
            if n_crit > 0:
                badges.append(
                    tr_text(f":red-badge[{n_crit} Critical Alert(s)]")
                )
            if n_hw > 0:
                badges.append(
                    tr_text(f":orange-badge[{n_hw} Hardware Notice(s)]")
                )

        return " · ".join([prefix] + badges)

    def display_multi_file_info(
        self,
        file_names: list,
        modality_file_summary: list = None,
        inline: bool = False,
    ):
        """Render collapsible or inline summary of loaded JSON files."""
        if not file_names:
            return
        n_files = len(file_names)
        n_found_mods = sum(
            1
            for r in (modality_file_summary or [])
            if isinstance(r, dict) and r.get("Status") == "Found"
        )
        mod_suffix = (
            tr(
                "upload.modalities_detected_suffix",
                default=f" · **{n_found_mods} data modalities detected**",
                n_mods=n_found_mods,
            )
            if modality_file_summary
            else ""
        )
        if n_files == 1:
            exp_title = tr(
                "upload.files_loaded_single",
                default=(
                    ":material/check_circle: **1 JSON file loaded** "
                    f"(`{file_names[0]}`){mod_suffix} (click to view modality "
                    "summary)"
                ),
                fname=file_names[0],
                mod_suffix=mod_suffix,
            )
            inline_hdr = tr(
                "upload.files_loaded_single_inline",
                default=(
                    ":material/check_circle: **1 JSON file loaded** "
                    f"(`{file_names[0]}`){mod_suffix}"
                ),
                fname=file_names[0],
                mod_suffix=mod_suffix,
            )
        else:
            exp_title = tr(
                "upload.files_loaded_multi",
                default=(
                    f":material/check_circle: **{n_files} JSON files loaded** "
                    f"& merged chronologically{mod_suffix} "
                    "(click to view per-modality file counts & file list)"
                ),
                n_files=n_files,
                mod_suffix=mod_suffix,
            )
            inline_hdr = tr(
                "upload.files_loaded_multi_inline",
                default=(
                    f":material/check_circle: **{n_files} JSON files loaded** "
                    f"& merged chronologically{mod_suffix}"
                ),
                n_files=n_files,
                mod_suffix=mod_suffix,
            )

        def _render_body() -> None:
            if (
                isinstance(modality_file_summary, list)
                and modality_file_summary
            ):
                st.markdown(
                    tr(
                        "upload.modality_summary_hdr",
                        default=(
                            "**Per-Modality File & Record Detection Summary:**"
                        ),
                    )
                )
                display_rows = [
                    {
                        "Modality": tr_text(str(r.get("Modality", ""))),
                        "Status": "✓"
                        if r.get("Status") in ("Found", "✓")
                        else "—",
                        "Files with Modality": r.get("Files", ""),
                        "Merged Records": r.get("Merged Records", ""),
                        "Contributing Files": r.get("Source Files", ""),
                    }
                    for r in modality_file_summary
                    if isinstance(r, dict)
                ]
                self.display_readonly_dataframe(
                    pd.DataFrame(display_rows),
                    key="multi_file_modality_summary",
                )
                if n_files > 1:
                    st.divider()

            if n_files > 1:
                st.markdown(
                    tr(
                        "upload.chrono_files_hdr",
                        default=(
                            f"**Chronological sequence of {n_files} merged "
                            "JSON files:**"
                        ),
                        n_files=n_files,
                    )
                )
                col1, col2 = st.columns(2)
                mid = (n_files + 1) // 2
                with col1:
                    for idx in range(1, mid + 1):
                        st.markdown(f"{idx}. `{file_names[idx - 1]}`")
                with col2:
                    for idx in range(mid + 1, n_files + 1):
                        st.markdown(f"{idx}. `{file_names[idx - 1]}`")

        if inline:
            st.markdown(inline_hdr)
            _render_body()
        else:
            with st.expander(exp_title, expanded=False):
                _render_body()

    def display_patient_mismatch_warning(self, names: list):
        """Display warning banner when uploaded files differ in name."""
        st.warning(
            ":material/warning: **Patient name mismatch detected across "
            "uploaded files!** "
            f"Found: {', '.join(set(names))}. "
            "Please confirm all files belong to the same patient before "
            "proceeding."
        )

    def display_clinical_visit_presets(self, summary_list: list) -> str:
        """
        Render a 1-click Clinical Routine Visit Preset selector above 'Select
        Data Access'.
        Defaults to 'Custom Selection' so manual modality selection and existing
        AppTests
        remain completely unchanged unless a clinical preset is explicitly
        clicked.
        """
        if not summary_list:
            return "Custom Selection"

        preset_options = [
            "Custom Selection",
            "Monopolar Review",
            "Outpatient Follow-Up",
            "aDBS Calibration & Audit",
        ]
        preset_key = KEY_VISIT_PRESET
        applied_key = "_applied_clinical_visit_preset"
        expected_mods_key = "_preset_expected_modalities"
        norm_preset = {
            "Initial Monopolar Review": "Monopolar Review",
        }.get(
            str(st.session_state.get(preset_key) or ""),
            st.session_state.get(preset_key),
        )
        if norm_preset not in preset_options:
            st.session_state[preset_key] = "Custom Selection"
        else:
            st.session_state[preset_key] = norm_preset

        # Auto-unlock back to 'Custom Selection' when user manually edits
        # modality tags in `data_summary` after applying a workflow preset.
        cur_preset_val = st.session_state.get(preset_key, "Custom Selection")
        cur_applied_val = {
            "Initial Monopolar Review": "Monopolar Review",
        }.get(
            str(st.session_state.get(applied_key) or ""),
            st.session_state.get(applied_key),
        )
        if (
            cur_preset_val != "Custom Selection"
            and cur_applied_val == cur_preset_val
            and "data_summary" in st.session_state
            and expected_mods_key in st.session_state
        ):
            cur_mods = list(st.session_state.get("data_summary") or [])
            exp_mods = list(st.session_state.get(expected_mods_key) or [])
            if set(cur_mods) != set(exp_mods):
                st.session_state[preset_key] = "Custom Selection"
                st.session_state[applied_key] = "Custom Selection"
                st.session_state.pop(expected_mods_key, None)

        def _apply_preset_choice(
            chosen_mode: str, sync_sidebar_widgets: bool
        ) -> None:
            st.session_state[applied_key] = chosen_mode
            avail_set = set(summary_list)
            target_mods: list[str] = []
            if chosen_mode == "Monopolar Review":
                target_mods = [
                    m
                    for m in (
                        "Impedance",
                        "BrainSense Survey",
                        "LFP Montage Time Domain (Brainsense Surveys)",
                        "Indefinite Streaming",
                    )
                    if m in avail_set
                ]
                for srv_m in (
                    "BrainSense Survey",
                    "LFP Montage Time Domain (Brainsense Surveys)",
                ):
                    if srv_m in avail_set:
                        st.session_state[
                            f"{srv_m}brainsense_additional_info"
                        ] = ["Monopolar Review (MCR) & Lead Map"]
            elif chosen_mode == "Outpatient Follow-Up":
                target_mods = [
                    m
                    for m in (
                        "LFP Timeline",
                        "Chronic LFP Timeline (Trend Logs)",
                        "LFP Trend Logs",
                        "LFP Frequency Snapshot Events",
                        "Group History",
                        "Impedance",
                    )
                    if m in avail_set
                ]
                if any(
                    m in avail_set
                    for m in (
                        "LFP Timeline",
                        "Chronic LFP Timeline (Trend Logs)",
                        "LFP Trend Logs",
                    )
                ):
                    st.session_state["LFP_additional_info"] = [
                        "Circadian Actigraphy Heatmap"
                    ]
            elif chosen_mode == "aDBS Calibration & Audit":
                target_mods = [
                    m
                    for m in (
                        "LFP Timeline",
                        "Chronic LFP Timeline (Trend Logs)",
                        "LFP Trend Logs",
                        "BrainSense Streaming",
                        "Calibration Tests",
                        "BrainSense LFP",
                    )
                    if m in avail_set
                ]
                if any(
                    m in avail_set
                    for m in (
                        "LFP Timeline",
                        "Chronic LFP Timeline (Trend Logs)",
                        "LFP Trend Logs",
                    )
                ):
                    st.session_state["LFP_additional_info"] = [
                        "Adaptive Stimulation Threshold Zone Residency"
                    ]
            if chosen_mode != "Custom Selection" and target_mods:
                st.session_state["data_summary"] = list(target_mods)
                st.session_state["_canonical_stack_order"] = list(target_mods)
                st.session_state[expected_mods_key] = list(target_mods)
                st.session_state["_pending_top_stack_sync"] = list(target_mods)
                need_stk = len(target_mods) > 1 or bool(
                    st.session_state.get("workspace_multi_stack_mode", False)
                )
                if len(target_mods) > 1:
                    st.session_state["workspace_multi_stack_mode"] = True
                if not need_stk:
                    first_m = target_mods[0] if target_mods else None
                    st.session_state["_pending_top_pill_sync"] = (
                        True,
                        first_m,
                    )
                if sync_sidebar_widgets:
                    if need_stk:
                        st.session_state["_sidebar_multi_stack_toggle"] = True
                        st.session_state["_pending_sb_stack_sync"] = list(
                            target_mods
                        )
                    else:
                        first_m = target_mods[0] if target_mods else None
                        st.session_state["_pending_sb_pill_sync"] = (
                            True,
                            first_m,
                        )
            else:
                st.session_state.pop(expected_mods_key, None)

        def _on_preset_pill_change() -> None:
            picked_p = str(
                st.session_state.get(preset_key) or "Custom Selection"
            )
            if picked_p != st.session_state.get(
                applied_key, "Custom Selection"
            ):
                _apply_preset_choice(picked_p, sync_sidebar_widgets=True)

        preset_lbl = tr(
            "preset.label",
            default=":material/assignment_ind: Clinical Visit Workflow Preset",
        )
        preset_hlp = tr(
            "preset.help",
            default=(
                "1-click clinical routine presets auto-configure relevant "
                "Percept™ data modalities and sub-panels "
                "(Monopolar Review, Routine Outpatient Follow-Up, "
                "or Closed-Loop Adaptive Deep Brain Stimulation (aDBS) "
                "Calibration). You can freely add or remove individual "
                "modalities below afterward."
            ),
        )
        preset_display_labels = {
            "aDBS Calibration & Audit": (
                "Adaptive Stimulation Calibration & Audit"
            ),
        }

        def _fmt_preset(opt_p: str) -> str:
            return tr_text(preset_display_labels.get(opt_p, str(opt_p)))

        if hasattr(st, "segmented_control"):
            chosen = st.segmented_control(
                preset_lbl,
                options=preset_options,
                key=preset_key,
                format_func=_fmt_preset,
                on_change=_on_preset_pill_change,
                help=preset_hlp,
            )
        else:
            chosen = st.radio(
                preset_lbl,
                options=preset_options,
                horizontal=True,
                key=preset_key,
                format_func=_fmt_preset,
                on_change=_on_preset_pill_change,
                help=preset_hlp,
            )

        chosen_str = str(chosen or "Custom Selection")
        prev_applied = st.session_state.get(applied_key, "Custom Selection")
        if chosen_str != prev_applied:
            _apply_preset_choice(chosen_str, sync_sidebar_widgets=False)

        if chosen_str != "Custom Selection":
            active_now = st.session_state.get("data_summary") or []
            if not active_now:
                st.caption(
                    f":orange-badge[Preset: {chosen_str}] None of this "
                    "preset's primary modalities were found in the uploaded "
                    "JSON; select available fields below."
                )
        return chosen_str

    def _render_workspace_modality_selector(
        self,
        header: str,
        summary_list: list,
        show_header: bool,
        display_labels: dict,
    ) -> list:
        """Render synced Focus / Ordered-Stack workspace modality controls."""
        ord_key = "_canonical_stack_order"
        pending_top_stk = st.session_state.pop("_pending_top_stack_sync", None)
        raw_cur = (
            pending_top_stk
            if pending_top_stk is not None
            else st.session_state.get("data_summary")
        )
        cur_ds = [x for x in (raw_cur or []) if x in summary_list]
        if pending_top_stk is not None or (
            isinstance(raw_cur, list) and raw_cur != cur_ds
        ):
            st.session_state["data_summary"] = list(cur_ds)
        stack_key = "workspace_multi_stack_mode"
        stack_prev_key = "_workspace_multi_stack_prev"
        pill_key = "_workspace_active_modality_pill"
        pill_prev_key = "_workspace_active_modality_prev"
        prev_stk_bool = bool(st.session_state.get(stack_prev_key, False))
        if stack_key not in st.session_state:
            st.session_state[stack_key] = False

        if st.session_state.get(stack_key) != st.session_state.get(
            stack_prev_key
        ):
            if not bool(st.session_state.get(stack_key, False)) and (
                prev_stk_bool
            ):
                self._collapse_all_stack_and_subpanels(
                    sync_sidebar_toggle=False
                )
                cur_ds = []
            elif bool(st.session_state.get(stack_key, False)):
                st.session_state["data_summary"] = list(cur_ds)
                st.session_state[ord_key] = list(cur_ds)
        elif len(cur_ds) > 1 and not bool(
            st.session_state.get(stack_key, False)
        ):
            st.session_state[stack_key] = True
            st.session_state["data_summary"] = list(cur_ds)
            st.session_state[ord_key] = list(cur_ds)

        def _on_stack_toggle_change() -> None:
            stk_val = bool(st.session_state.get(stack_key, False))
            st.session_state["_sidebar_multi_stack_toggle"] = stk_val
            active_list = [
                x
                for x in (st.session_state.get("data_summary") or [])
                if x in summary_list
            ]
            if not stk_val:
                self._collapse_all_stack_and_subpanels(sync_sidebar_toggle=True)
            else:
                st.session_state["data_summary"] = list(active_list)
                st.session_state[ord_key] = list(active_list)
                st.session_state["_sidebar_stacked_modalities_nav"] = list(
                    active_list
                )
                st.session_state["_sidebar_stacked_modalities_prev"] = list(
                    active_list
                )
                st.session_state["_pending_top_stack_sync"] = list(active_list)
                st.session_state["_pending_sb_stack_sync"] = list(active_list)

        def _on_top_multiselect_change() -> None:
            raw_top = st.session_state.get("data_summary") or []
            val_top = [x for x in raw_top if x in summary_list]
            prev_ord = [
                x
                for x in (st.session_state.get(ord_key) or [])
                if x in summary_list
            ]
            kept_t = [x for x in prev_ord if x in val_top]
            added_t = [x for x in val_top if x not in kept_t]
            merged_t = kept_t + added_t
            if list(raw_top) != merged_t:
                st.session_state["_pending_top_stack_sync"] = list(merged_t)
            st.session_state[ord_key] = list(merged_t)
            st.session_state["_pending_sb_stack_sync"] = list(merged_t)
            st.session_state["_sidebar_stacked_modalities_nav"] = list(merged_t)
            st.session_state["_sidebar_stacked_modalities_prev"] = list(
                merged_t
            )
            first_t = merged_t[0] if merged_t else None
            st.session_state[pill_key] = first_t
            st.session_state[pill_prev_key] = first_t

        hdr_col, stk_col = st.columns([3.2, 1.4])
        with hdr_col:
            if show_header and header:
                st.markdown(f"##### {tr_text(header)}")
        with stk_col:
            st.toggle(
                tr(
                    "workspace.stack_toggle",
                    default=":material/view_agenda: Stack Multiple Modalities",
                ),
                key=stack_key,
                on_change=_on_stack_toggle_change,
                help=tr(
                    "workspace.stack_help",
                    default=(
                        "Off (Default Focus Mode): 1 click switches cleanly "
                        "between modalities. Turning Stack Modalities off "
                        "closes all open sections and collapses inner "
                        "Additional Information sub-panels. On: stack and "
                        "append multiple modalities vertically."
                    ),
                ),
            )
        st.session_state[stack_prev_key] = bool(
            st.session_state.get(stack_key, False)
        )

        if bool(st.session_state.get(stack_key, False)):
            selected_stack = st.multiselect(
                tr(
                    "workspace.stack_order_label",
                    default=(
                        ":material/format_list_numbered: Canvas Stack Order "
                        "(Top → Bottom — click to append, × to remove)"
                    ),
                ),
                summary_list,
                key="data_summary",
                placeholder=tr(
                    "workspace.stack_placeholder",
                    default="Select modalities to stack (Top → Bottom)...",
                ),
                format_func=lambda opt: tr_text(
                    display_labels.get(opt, str(opt))
                ),
                on_change=_on_top_multiselect_change,
            )
            valid_out = [x for x in (selected_stack or []) if x in summary_list]
            st.session_state[ord_key] = list(valid_out)
            return valid_out

        pending_top_pill = st.session_state.pop("_pending_top_pill_sync", None)
        expected_pill = cur_ds[0] if cur_ds else None
        if pending_top_pill is not None:
            _, p_top = pending_top_pill
            expected_pill = p_top if p_top in summary_list else None
            st.session_state[pill_key] = expected_pill
            st.session_state[pill_prev_key] = expected_pill
        elif pill_key in st.session_state and st.session_state.get(
            pill_key
        ) != st.session_state.get(pill_prev_key):
            ext_pill = st.session_state.get(pill_key)
            if ext_pill in summary_list:
                cur_ds = [ext_pill]
                st.session_state["data_summary"] = cur_ds
                st.session_state[ord_key] = list(cur_ds)
                expected_pill = ext_pill
            elif ext_pill is None:
                cur_ds = []
                st.session_state["data_summary"] = []
                st.session_state[ord_key] = []
                expected_pill = None
        if (
            pill_key not in st.session_state
            or st.session_state.get(pill_key) != expected_pill
        ):
            st.session_state[pill_key] = expected_pill

        def _on_workspace_pill_change() -> None:
            picked = st.session_state.get(pill_key)
            if picked in summary_list:
                st.session_state["data_summary"] = [picked]
                st.session_state[ord_key] = [picked]
                st.session_state["_sidebar_active_modality_nav"] = picked
                st.session_state["_sidebar_active_modality_prev"] = picked
                st.session_state["_pending_sb_pill_sync"] = (True, picked)
            else:
                st.session_state["data_summary"] = []
                st.session_state[ord_key] = []
                st.session_state["_sidebar_active_modality_nav"] = None
                st.session_state["_sidebar_active_modality_prev"] = None
                st.session_state["_pending_sb_pill_sync"] = (True, None)

        if hasattr(st, "segmented_control"):
            chosen_mod = st.segmented_control(
                tr(
                    "workspace.choose_active_label",
                    default=(
                        ":material/space_dashboard: Choose Active Modality "
                        "(1-Click Switch — also pinned in Left Sidebar)"
                    ),
                ),
                options=summary_list,
                key=pill_key,
                format_func=lambda opt: tr_text(
                    display_labels.get(opt, str(opt))
                ),
                on_change=_on_workspace_pill_change,
            )
        else:
            chosen_mod = expected_pill
        st.session_state[pill_prev_key] = chosen_mod
        active_out = [chosen_mod] if chosen_mod in summary_list else []
        st.session_state["data_summary"] = active_out
        st.session_state[ord_key] = list(active_out)
        return active_out

    def _render_additional_info_pills(
        self,
        header: str,
        summary_list: list,
        key: str,
        show_header: bool,
        default: list | None,
        display_labels: dict[str, str],
    ) -> list:
        """Render unified multi-select Additional Information filter chips."""
        if not summary_list:
            st.session_state[key] = []
            return []

        if key in st.session_state and isinstance(st.session_state[key], list):
            filtered_k = [x for x in st.session_state[key] if x in summary_list]
            if st.session_state[key] != filtered_k:
                st.session_state[key] = filtered_k

        if show_header and header:
            st.markdown(f"##### {tr_text(header)}")

        counts = (
            self.timeline_lens_counts or {}
            if key == "LFP_additional_info"
            else {}
        )
        chip_meta = {
            "Adaptive Stimulation Threshold Zone Residency": (
                ":material/speed:",
                "Threshold Residency & Output",
            ),
            "Peri-Event LFP Response": (
                ":material/bolt:",
                "Peri-Event LFP Response",
            ),
            "Circadian Actigraphy Heatmap": (
                ":material/bedtime:",
                "Circadian Actigraphy Heatmap",
            ),
            "2D Circadian Actigraphy Heatmap": (
                ":material/bedtime:",
                "Circadian Actigraphy Heatmap",
            ),
            "Patient Event Frequency Snapshot Spectrum (PSD)": (
                ":material/show_chart:",
                "Patient Event Frequency Snapshot Spectrum",
            ),
            "Patient Event Frequency Snapshot Spectrum": (
                ":material/show_chart:",
                "Patient Event Frequency Snapshot Spectrum",
            ),
            "Monopolar Review (MCR) & Lead Map": (
                ":material/tune:",
                "Monopolar Review & Lead Map",
            ),
            "Spectrogram": (
                ":material/gradient:",
                "Spectrogram",
            ),
            "Scalogram": (
                ":material/waves:",
                "Scalogram",
            ),
            "Beta Burst & FOOOF Peak Trends": (
                ":material/ssid_chart:",
                "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification",
            ),
            "Target Band Burst & FOOOF Peak Trends": (
                ":material/ssid_chart:",
                "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification",
            ),
            "Cross-Frequency Coupling": (
                ":material/hub:",
                "Cross-Frequency Coupling",
            ),
        }
        chip_labels: dict[str, str] = {}
        for opt in summary_list:
            meta = chip_meta.get(opt)
            if meta is not None:
                icon_tok, short_lbl = meta
                cnt_v = int(counts.get(opt, 0) or 0)
                cnt_sfx = f" ({cnt_v})" if cnt_v > 0 else ""
                chip_labels[opt] = f"{icon_tok} {tr_text(short_lbl)}{cnt_sfx}"
            else:
                chip_labels[opt] = tr_text(display_labels.get(opt, str(opt)))

        valid_default = (
            [x for x in default if x in summary_list]
            if isinstance(default, list) and key not in st.session_state
            else None
        )
        pill_kwargs = (
            {"default": valid_default} if valid_default is not None else {}
        )
        hdr_lbl = tr_text(header or "View Additional Information")
        if hasattr(st, "pills"):
            picked = st.pills(
                hdr_lbl,
                options=summary_list,
                selection_mode="multi",
                key=key,
                format_func=chip_labels.__getitem__,
                label_visibility="collapsed",
                **pill_kwargs,
            )
            return (
                [x for x in picked if x in summary_list]
                if isinstance(picked, list)
                else []
            )
        return st.multiselect(
            hdr_lbl,
            summary_list,
            key=key,
            format_func=chip_labels.__getitem__,
            label_visibility="collapsed",
            **pill_kwargs,
        )

    def display_data_selection(
        self,
        header: str,
        summary_list: list,
        key: str,
        widget_string: str = "Please select fields to access:",
        modality_file_summary: list = None,
        show_header: bool = True,
        default: list | None = None,
    ) -> list:
        """Render workspace modality selector or multiselect widget."""
        del modality_file_summary
        display_labels = {
            "Beta Burst & FOOOF Peak Trends": (
                "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification"
            ),
            "Target Band Burst & FOOOF Peak Trends": (
                "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification"
            ),
            "Monopolar Review (MCR) & Lead Map": (
                "Monopolar Review & Lead Map"
            ),
            "Patient Event Frequency Snapshot Spectrum (PSD)": (
                "Patient Event Frequency Snapshot Spectrum"
            ),
        }
        if key == "data_summary":
            return self._render_workspace_modality_selector(
                header=header,
                summary_list=summary_list,
                show_header=show_header,
                display_labels=display_labels,
            )
        if key == "LFP_additional_info" or key.endswith(
            "brainsense_additional_info"
        ):
            return self._render_additional_info_pills(
                header=header,
                summary_list=summary_list,
                key=key,
                show_header=show_header,
                default=default,
                display_labels=display_labels,
            )
        if key in st.session_state and isinstance(st.session_state[key], list):
            filtered_k = [x for x in st.session_state[key] if x in summary_list]
            if st.session_state[key] != filtered_k:
                st.session_state[key] = filtered_k

        inline_headers = {"Select Further Denoising Pipeline"}
        if show_header and header and header not in inline_headers:
            st.markdown(f"##### {tr_text(header)}")
        label_str = (
            tr_text(":material/auto_fix_high: Denoising Pipeline (Sequential)")
            if header == "Select Further Denoising Pipeline"
            else tr_text(widget_string)
        )
        valid_default = (
            [x for x in default if x in summary_list]
            if isinstance(default, list) and key not in st.session_state
            else None
        )
        ms_kwargs = (
            {"default": valid_default} if valid_default is not None else {}
        )
        return st.multiselect(
            label_str,
            summary_list,
            key=key,
            format_func=lambda opt: tr_text(display_labels.get(opt, str(opt))),
            help=tr_text(widget_string) if header in inline_headers else None,
            **ms_kwargs,
        )

    def aggrid_selection(
        self, selection_list, key, selection_mode="multiple", height=200
    ) -> pd.DataFrame:
        """
        Display a DataFrame in AgGrid and return the selected rows as a
        DataFrame.
        Supports pre-selecting rows when hydrated from an App Snapshot JSON and
        records
        active selections into st.session_state['_active_aggrid_selections'].
        """
        # Convert list of dicts to DataFrame if needed
        if isinstance(selection_list, list):
            df = pd.DataFrame(selection_list)
        else:
            df = (
                selection_list.copy()
                if isinstance(selection_list, pd.DataFrame)
                else pd.DataFrame()
            )

        ui_lang = str(get_ui_lang() or "en")
        cur_slot = int(
            st.session_state.get("_active_modality_stack_slot", 0) or 0
        )
        prev_slot_key = f"_aggrid_prev_slot_{key}"
        prev_slot = st.session_state.get(prev_slot_key)
        st.session_state[prev_slot_key] = cur_slot

        prev_lang_key = f"_aggrid_prev_lang_{key}"
        prev_lang = st.session_state.get(prev_lang_key)
        st.session_state[prev_lang_key] = ui_lang

        tz_off_min = self._get_active_display_tz_offset_min()
        prev_tz_key = f"_aggrid_prev_tz_{key}"
        prev_tz = st.session_state.get(prev_tz_key)
        st.session_state[prev_tz_key] = tz_off_min

        pre_selected_rows = None
        matched_int_indices = []
        snap_preselect_map = st.session_state.get(
            KEY_SNAPSHOT_AGGRID_PRESELECT, {}
        )
        slot_changed = prev_slot is not None and int(prev_slot) != cur_slot
        lang_changed = prev_lang is not None and str(prev_lang) != ui_lang
        tz_changed = prev_tz is not None and int(prev_tz) != tz_off_min
        if slot_changed or lang_changed or tz_changed:
            active_sel = (
                st.session_state.get("_active_aggrid_selections", {}) or {}
            ).get(key)
            if isinstance(active_sel, list) and active_sel:
                if not isinstance(snap_preselect_map, dict):
                    snap_preselect_map = {}
                snap_preselect_map[key] = list(active_sel)
                st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = (
                    snap_preselect_map
                )
                st.session_state[f"_aggrid_sync_just_applied_{key}"] = True
        if (
            isinstance(snap_preselect_map, dict)
            and key in snap_preselect_map
            and not df.empty
        ):
            saved_rows = snap_preselect_map.get(key)
            if isinstance(saved_rows, pd.DataFrame):
                saved_rows = saved_rows.to_dict(orient="records")
            if isinstance(saved_rows, list) and len(saved_rows) > 0:
                id_cols = [
                    c
                    for c in (
                        "_record_id",
                        "Date Time",
                        "FirstPacketDateTime",
                        "SessionDate",
                        "Event ID",
                        "Event Name",
                        "Channel",
                        "Group ID",
                    )
                    if c in df.columns
                ]
                if not id_cols:
                    id_cols = [
                        str(c)
                        for c in df.columns
                        if not str(c).startswith("::")
                    ]
                for idx_r, (_, row_s) in enumerate(df.iterrows()):
                    for s_item in saved_rows:
                        if not isinstance(s_item, dict):
                            continue
                        if id_cols and all(
                            str(row_s.get(col) or "")
                            == str(s_item.get(col) or "")
                            for col in id_cols
                            if col in s_item
                        ):
                            matched_int_indices.append(idx_r)
                            break
                if not matched_int_indices and len(df) == len(saved_rows):
                    matched_int_indices = list(range(len(df)))
                if matched_int_indices:
                    # st_aggrid assigns string row IDs ('0', '1', ...) via
                    # ::auto_unique_id::,
                    # and AG Grid v31+ initialState.rowSelection checks
                    # Set(rowSelection).has(node.id)
                    # using strict equality, so row IDs must be strings for
                    # checkboxes to visibly tick.
                    pre_selected_rows = [str(i) for i in matched_int_indices]

        gb = GridOptionsBuilder.from_dataframe(df)
        if pre_selected_rows is not None:
            gb.configure_selection(
                selection_mode=selection_mode,
                use_checkbox=True,
                header_checkbox=True,
                pre_selected_rows=pre_selected_rows,
            )
        else:
            gb.configure_selection(
                selection_mode=selection_mode,
                use_checkbox=True,
                header_checkbox=True,
            )
        gb.configure_default_column(
            editable=False,
            filter=True,
            sortable=True,
            resizable=True,
            wrapHeaderText=False,
            comparator=_NATURAL_SORT_JS,
        )
        col_specs = []
        total_hdr_min_w = 0
        for col_idx, col_name in enumerate(df.columns):
            col_str = str(col_name)
            if col_str.startswith("_"):
                gb.configure_column(col_str, hide=True)
                continue
            disp_hdr = tr_text(col_str)
            eff_len = sum(1.7 if ord(ch) > 127 else 1.0 for ch in disp_hdr)
            hdr_pad = 78 if col_idx == 0 else 48
            is_iso_col = col_str in (
                "Date Time",
                "Session Date",
                "Implant Date",
                "Timestamp",
            )
            iso_floor = (210 if col_idx == 0 else 175) if is_iso_col else 0
            hdr_min_w = int(
                max(
                    135 if col_idx == 0 else 95,
                    iso_floor,
                    round(eff_len * 7.8) + hdr_pad,
                )
            )
            base_max_w = int(max(hdr_min_w + 55, 265 if is_iso_col else 230))
            total_hdr_min_w += hdr_min_w
            col_specs.append((col_str, disp_hdr, hdr_min_w, base_max_w))
        cap_max_w = total_hdr_min_w > 880
        for col_str, disp_hdr, hdr_min_w, base_max_w in col_specs:
            raw_hdr_tip = DataView._lookup_column_header_tooltip(col_str)
            hdr_tip = tr_text(raw_hdr_tip) if raw_hdr_tip else disp_hdr
            col_kw = {
                "header_name": disp_hdr,
                "type": [],
                "comparator": _NATURAL_SORT_JS,
                "tooltipField": col_str,
                "headerTooltip": hdr_tip,
                "width": hdr_min_w,
                "minWidth": hdr_min_w,
                "flex": 1,
            }
            if col_str == "Recording":
                col_kw["flex"] = 0
                col_kw["maxWidth"] = int(max(hdr_min_w + 12, 150))
            elif cap_max_w:
                col_kw["maxWidth"] = base_max_w
            gb.configure_column(col_str, **col_kw)
        grid_options = gb.build()
        grid_options.pop("autoSizeStrategy", None)
        DataView._localize_aggrid_options(df, grid_options)
        grid_options["tooltipShowDelay"] = 60
        grid_options["tooltipInteraction"] = True
        grid_options["enableBrowserTooltips"] = True
        grid_options["suppressFieldDotNotation"] = True
        grid_options["suppressColumnVirtualisation"] = True
        grid_options["suppressRowVirtualisation"] = True
        if pre_selected_rows is not None:
            grid_options["preSelectedRows"] = pre_selected_rows

        sync_rev = int(st.session_state.get(f"_aggrid_sync_rev_{key}", 0) or 0)
        base_ag_key = (
            f"aggrid_selection_{key}"
            if sync_rev == 0
            else f"aggrid_selection_{key}_sync_{sync_rev}"
        )
        aggrid_widget_key = (
            base_ag_key if ui_lang == "en" else f"{base_ag_key}_{ui_lang}"
        )
        if tz_off_min != 0:
            aggrid_widget_key = f"{aggrid_widget_key}_tz{tz_off_min}"
        ag_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", aggrid_widget_key).strip("_")[
            :44
        ]
        ag_hash = hashlib.md5(
            aggrid_widget_key.encode("utf-8"), usedforsecurity=False
        ).hexdigest()[:8]
        with st.container(key=f"_ag_host_{ag_slug}_{ag_hash}"):
            response = AgGrid(
                df,
                gridOptions=grid_options,
                update_mode=GridUpdateMode.SELECTION_CHANGED
                | GridUpdateMode.MODEL_CHANGED,
                height=height,
                custom_css=_AGGRID_RIGHT_FILTER_CSS,
                allow_unsafe_jscode=True,
                key=aggrid_widget_key,
            )
        raw_selected = (
            response.get("selected_rows")
            if isinstance(response, dict)
            else response["selected_rows"]
        )
        sel_df = (
            pd.DataFrame(raw_selected)
            if raw_selected is not None
            else pd.DataFrame()
        )
        grid_resp_dict = getattr(response, "grid_response", None)
        has_grid_posted_back = (
            isinstance(grid_resp_dict, dict) and "nodes" in grid_resp_dict
        )
        just_synced_flag = f"_aggrid_sync_just_applied_{key}"
        if sel_df.empty and matched_int_indices:
            # Before AgGrid posts a user interaction back to Streamlit (or on
            # initial hydration / locale-or-slot sync pass), return the
            # pre-selected rows immediately so downstream plots render in
            # lockstep with the ticked checkboxes.
            if (
                not has_grid_posted_back
                or st.session_state.get("_snapshot_hydration_first_pass", False)
                or st.session_state.get(just_synced_flag, False)
            ):
                sel_df = df.iloc[matched_int_indices].reset_index(drop=True)
                if has_grid_posted_back:
                    st.session_state[just_synced_flag] = False
            else:
                snap_preselect_map.pop(key, None)
                st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = (
                    snap_preselect_map
                )
        elif (
            has_grid_posted_back
            and isinstance(snap_preselect_map, dict)
            and key in snap_preselect_map
        ):
            # Keep preselect map aligned with manual user checkbox changes in
            # the grid
            st.session_state[just_synced_flag] = False
            if not sel_df.empty:
                snap_preselect_map[key] = sel_df.to_dict(orient="records")
            else:
                snap_preselect_map.pop(key, None)
            st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = snap_preselect_map

        try:
            active_map = st.session_state.get("_active_aggrid_selections")
            if not isinstance(active_map, dict):
                active_map = {}
            active_map[key] = (
                sel_df.to_dict(orient="records") if not sel_df.empty else []
            )
            st.session_state["_active_aggrid_selections"] = active_map
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            pass

        return sel_df

    @staticmethod
    def _localize_aggrid_options(df, options):
        """Format visible text & ISO timestamps without mutating grid data."""
        ui_lang = get_ui_lang()
        tz_off_min = DataView._get_active_display_tz_offset_min()
        tz_badge = format_utc_badge(tz_off_min)
        dev_clk_lbl = tr_text("Device Clock")
        clk_tip = f"{tz_badge}" if tz_off_min != 0 else f"{dev_clk_lbl} · UTC"
        for column in options.get("columnDefs", []):
            field = column.get("field")
            if field not in df.columns:
                continue
            labels = {}
            tooltip_labels = {}
            for value in df[field]:
                if not isinstance(value, str):
                    continue
                iso_disp = DataView._format_iso_timestamp_display(
                    value, utc_offset_minutes=tz_off_min
                )
                if iso_disp != value:
                    labels[value] = iso_disp
                    tooltip_labels[value] = f"{iso_disp} ({clk_tip})"
                elif ui_lang != "en":
                    loc_val = tr_text(value)
                    if loc_val != value:
                        labels[value] = loc_val
                        tooltip_labels[value] = loc_val
            if labels:
                encoded = json.dumps(labels).replace("<", "\\u003c")
                formatter = JsCode(
                    _AGGRID_LABEL_FORMATTER_JS.replace(
                        "__DBS_AGGRID_LABELS__", encoded
                    )
                )
                tip_enc = json.dumps(tooltip_labels).replace("<", "\\u003c")
                tip_formatter = JsCode(
                    _AGGRID_LABEL_FORMATTER_JS.replace(
                        "__DBS_AGGRID_LABELS__", tip_enc
                    )
                )
                column["valueFormatter"] = formatter
                column["tooltipValueGetter"] = tip_formatter
        if ui_lang == "en":
            return
        labels = {
            "selectAll": "Select all",
            "searchOoo": "Search...",
            "blanks": "(Blanks)",
            "noRowsToShow": "No rows to show",
            "filterOoo": "Filter...",
            "equals": "Equals",
            "notEqual": "Not equal",
            "contains": "Contains",
            "notContains": "Does not contain",
            "startsWith": "Starts with",
            "endsWith": "Ends with",
            "blank": "Blank",
            "notBlank": "Not blank",
            "lessThan": "Less than",
            "greaterThan": "Greater than",
            "lessThanOrEqual": "Less than or equal",
            "greaterThanOrEqual": "Greater than or equal",
            "inRange": "In range",
            "andCondition": "AND",
            "orCondition": "OR",
            "applyFilter": "Apply",
            "resetFilter": "Reset",
            "clearFilter": "Clear",
            "cancelFilter": "Cancel",
            "columns": "Columns",
            "filters": "Filters",
            "pinColumn": "Pin column",
            "pinLeft": "Pin left",
            "pinRight": "Pin right",
            "noPin": "Unpin",
            "autosizeThiscolumn": "Autosize this column",
            "autosizeAllColumns": "Autosize all columns",
            "resetColumns": "Reset columns",
            "sortAscending": "Sort ascending",
            "sortDescending": "Sort descending",
            "copy": "Copy",
            "copyWithHeaders": "Copy with headers",
            "export": "Export",
        }
        options["localeText"] = {
            key: tr_text(value) for key, value in labels.items()
        }

    @staticmethod
    def display_readonly_dataframe(
        df: pd.DataFrame,
        key: str,
        column_tooltips: dict = None,
        fit_columns: bool = True,
        height: int = None,
    ):
        """Display a zero-iframe native Streamlit read-only DataFrame safe for
        collapsed `st.expander` blocks (avoiding `0x0` unmounted `AgGrid`
        `<iframe>` mounting stalls) with localized headers and column tooltips.
        """
        del fit_columns
        if df is None or df.empty:
            return
        ui_lang = get_ui_lang()
        tip_map = column_tooltips or {}
        col_cfg: dict = {}
        for col_name in df.columns:
            col_str = str(col_name)
            disp_hdr = tr_text(col_str)
            raw_tip = str(
                tip_map.get(col_str, "") or ""
            ).strip() or DataView._lookup_column_header_tooltip(col_str)
            hdr_tip = tr_text(raw_tip) if raw_tip else None
            col_cfg[col_str] = st.column_config.Column(disp_hdr, help=hdr_tip)

        try:
            data_sig = hashlib.md5(
                df.to_json(orient="split").encode("utf-8"),
                usedforsecurity=False,
            ).hexdigest()[:8]
        except (AttributeError, TypeError, ValueError):
            data_sig = f"{len(df)}_{len(df.columns)}"

        mod_slug = str(
            st.session_state.get("_active_modality_slug", "") or ""
        ).strip()
        mod_sfx = (
            f"_{mod_slug}"
            if mod_slug and mod_slug not in str(key).lower()
            else ""
        )
        tz_off_min = DataView._get_active_display_tz_offset_min()
        df_key = (
            f"df_ro_{key}{mod_sfx}_{data_sig}"
            if ui_lang == "en"
            else f"df_ro_{key}{mod_sfx}_{data_sig}_{ui_lang}"
        )
        if tz_off_min != 0:
            df_key = f"{df_key}_tz{tz_off_min}"
        disp_df = df
        if ui_lang != "en" or tz_off_min != 0:
            disp_df = df.copy()
            for col_name in disp_df.columns:
                col_ser = disp_df[col_name]
                if pd.api.types.is_string_dtype(col_ser.dtype) or (
                    col_ser.dtype == object
                ):

                    def _fmt_ro_cell(
                        v: Any,
                        lang_code: str = ui_lang,
                        off_min: int = tz_off_min,
                    ) -> Any:
                        if not isinstance(v, str) or not v:
                            return v
                        if off_min != 0 and "T" in v:
                            iso_d = shift_iso_timestamp_str(
                                v, offset_minutes=off_min
                            )
                            if iso_d != v:
                                return iso_d
                        return tr_text(v, lang_code) if lang_code != "en" else v

                    disp_df[col_name] = col_ser.map(_fmt_ro_cell)
        df_kw: dict = {
            "hide_index": True,
            "width": "stretch",
            "column_config": col_cfg,
            "key": df_key,
        }
        if height is not None:
            df_kw["height"] = int(height)
        st.dataframe(disp_df, **df_kw)

    def display_table_filter(
        self, content, field_name, timeline_selected_events=None
    ) -> pd.DataFrame:
        """Display table filtering options for event logs, with optional
        auto-detection and 1-click consistency sync with LFP Timeline Event
        Markers.
        """
        if (
            content is None
            or (isinstance(content, pd.DataFrame) and content.empty)
            or (isinstance(content, list) and len(content) == 0)
        ):
            st.warning(tr_text("No records available to display."))
            return pd.DataFrame()

        df_content = (
            pd.DataFrame(content)
            if isinstance(content, list)
            else content.copy()
        )

        # Check if LFP Timeline Event Markers are selected so we can offer quick
        # 1-click consistency sync
        if timeline_selected_events is None and field_name.endswith(
            ("_event_selection", "_fft_event_selection")
        ):
            timeline_selected_events = st.session_state.get(
                KEY_LFP_SELECTED_EVENTS
            )

        matched_timeline_records = []
        total_timeline_selected = 0
        if timeline_selected_events is not None:
            tl_df = (
                pd.DataFrame(timeline_selected_events)
                if isinstance(timeline_selected_events, list)
                else timeline_selected_events
            )
            if isinstance(tl_df, pd.DataFrame) and not tl_df.empty:
                total_timeline_selected = len(tl_df)
                id_cols = [
                    c
                    for c in ("Date Time", "Event ID", "Event Name")
                    if c in df_content.columns and c in tl_df.columns
                ]
                tl_records = tl_df.to_dict(orient="records")
                for _, row_c in df_content.iterrows():
                    for t_rec in tl_records:
                        if id_cols and all(
                            str(row_c.get(col) or "")
                            == str(t_rec.get(col) or "")
                            for col in id_cols
                        ):
                            matched_timeline_records.append(row_c.to_dict())
                            break

        banner_slot = st.container()
        is_survey_grid = (
            isinstance(df_content, pd.DataFrame)
            and "Survey Pass" in df_content.columns
        )
        auto_companion = False
        if is_survey_grid and len(df_content) > 1:
            auto_companion = st.toggle(
                tr_text(
                    ":material/layers: Auto-Select Companion Survey Passes "
                    "(3-Pass Session)"
                ),
                value=True,
                key=f"{field_name}_grid_auto_companion",
                help=(
                    "When enabled, ticking any Survey pass row (Pass 1/3 "
                    "Rings, Pass 2/3 Horiz Segments, "
                    "or Pass 3/3 Vert Segments) automatically ticks and "
                    "selects the companion passes "
                    "from that same hemisphere Survey session right in the "
                    "table."
                ),
            )

        selected_event = self.aggrid_selection(df_content, key=field_name)

        if is_survey_grid and len(df_content) > 1:
            prev_dt_key = f"_prev_survey_dt_set_{field_name}"
            prev_tog_key = f"_prev_survey_auto_tog_{field_name}"
            prev_dt_set = st.session_state.get(prev_dt_key, set())
            if not isinstance(prev_dt_set, set):
                prev_dt_set = set(prev_dt_set)
            prev_tog = bool(st.session_state.get(prev_tog_key, False))
            st.session_state[prev_tog_key] = bool(auto_companion)

            if (
                selected_event is not None
                and not selected_event.empty
                and "Date Time" in selected_event.columns
            ):
                curr_dt_set = {
                    str(x)
                    for x in selected_event["Date Time"].tolist()
                    if x is not None
                }
                expanded_df = DataProcessor.expand_survey_companion_passes(
                    selected_event, df_content
                )
                exp_dt_set = (
                    {
                        str(x)
                        for x in expanded_df["Date Time"].tolist()
                        if x is not None
                    }
                    if isinstance(expanded_df, pd.DataFrame)
                    and not expanded_df.empty
                    else curr_dt_set
                )
                newly_added_dt = curr_dt_set - prev_dt_set
                toggle_just_enabled = auto_companion and not prev_tog

                if (
                    auto_companion
                    and len(exp_dt_set) > len(curr_dt_set)
                    and (newly_added_dt or toggle_just_enabled)
                ):
                    matched_survey_records = expanded_df.to_dict(
                        orient="records"
                    )
                    snap_pre = st.session_state.get(
                        KEY_SNAPSHOT_AGGRID_PRESELECT
                    )
                    if not isinstance(snap_pre, dict):
                        snap_pre = {}
                    snap_pre[field_name] = matched_survey_records
                    st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = snap_pre
                    active_map = st.session_state.get(
                        "_active_aggrid_selections"
                    )
                    if not isinstance(active_map, dict):
                        active_map = {}
                    active_map[field_name] = matched_survey_records
                    st.session_state["_active_aggrid_selections"] = active_map
                    st.session_state[prev_dt_key] = exp_dt_set
                    cur_rev = int(
                        st.session_state.get(
                            f"_aggrid_sync_rev_{field_name}", 0
                        )
                        or 0
                    )
                    st.session_state[f"_aggrid_sync_rev_{field_name}"] = (
                        cur_rev + 1
                    )
                    st.session_state[
                        f"_aggrid_sync_just_applied_{field_name}"
                    ] = True
                    st.rerun()
                else:
                    st.session_state[prev_dt_key] = curr_dt_set
                    if len(exp_dt_set) > len(curr_dt_set):
                        with banner_slot:
                            sc_info, sc_btn = st.columns(
                                [7.5, 4.5], vertical_alignment="center"
                            )
                            with sc_info:
                                n_comp = len(expanded_df) - len(selected_event)
                                st.caption(
                                    f":material/layers: **{n_comp} companion "
                                    "pass(es)** from the same hemisphere "
                                    "Survey session are available in the table."
                                )
                            with sc_btn:
                                if st.button(
                                    (
                                        ":material/done_all: Tick All "
                                        f"{len(expanded_df)} Session Passes"
                                    ),
                                    key=f"btn_tick_survey_passes_{field_name}",
                                    width="stretch",
                                ):
                                    matched_survey_records = (
                                        expanded_df.to_dict(orient="records")
                                    )
                                    snap_pre = st.session_state.get(
                                        KEY_SNAPSHOT_AGGRID_PRESELECT
                                    )
                                    if not isinstance(snap_pre, dict):
                                        snap_pre = {}
                                    snap_pre[field_name] = (
                                        matched_survey_records
                                    )
                                    st.session_state[
                                        KEY_SNAPSHOT_AGGRID_PRESELECT
                                    ] = snap_pre
                                    active_map = st.session_state.get(
                                        "_active_aggrid_selections"
                                    )
                                    if not isinstance(active_map, dict):
                                        active_map = {}
                                    active_map[field_name] = (
                                        matched_survey_records
                                    )
                                    st.session_state[
                                        "_active_aggrid_selections"
                                    ] = active_map
                                    st.session_state[prev_dt_key] = exp_dt_set
                                    rev_key = f"_aggrid_sync_rev_{field_name}"
                                    just_key = (
                                        f"_aggrid_sync_just_applied_"
                                        f"{field_name}"
                                    )
                                    cur_rev = int(
                                        st.session_state.get(rev_key, 0) or 0
                                    )
                                    st.session_state[rev_key] = cur_rev + 1
                                    st.session_state[just_key] = True
                                    st.rerun()
            else:
                st.session_state[prev_dt_key] = set()

        if matched_timeline_records:
            curr_rows = (
                selected_event.to_dict(orient="records")
                if (selected_event is not None and not selected_event.empty)
                else []
            )
            id_cols = [
                c
                for c in ("Date Time", "Event ID", "Event Name")
                if c in df_content.columns
            ]

            def _row_sig_set(rows_list):
                return {
                    tuple(str(r.get(c) or "") for c in id_cols)
                    for r in (rows_list or [])
                }

            is_consistent = _row_sig_set(curr_rows) == _row_sig_set(
                matched_timeline_records
            )
            preview_names = []
            for r in matched_timeline_records[:3]:
                ev_id = r.get("Event ID", "")
                ev_nm = r.get("Event Name", "Event")
                preview_names.append(
                    f"#{ev_id} {ev_nm}" if ev_id != "" else str(ev_nm)
                )
            if len(matched_timeline_records) > 3:
                preview_names.append(
                    f"+{len(matched_timeline_records) - 3} more"
                )
            preview_str = ", ".join(preview_names)
            non_fft_skipped = max(
                0, total_timeline_selected - len(matched_timeline_records)
            )
            skipped_note = (
                f" · *{non_fft_skipped} timeline event(s) without FFT skipped*"
                if non_fft_skipped > 0
                else ""
            )

            with banner_slot:
                if is_consistent:
                    st.caption(
                        ":material/check_circle: **Consistent with LFP "
                        "Timeline:** Synced with "
                        f"**{len(matched_timeline_records)}** Event Marker(s) "
                        "selected on the LFP Timeline "
                        f"({preview_str}){skipped_note}."
                    )
                else:
                    sync_col_info, sync_col_btn = st.columns(
                        [7.5, 4.5], vertical_alignment="center"
                    )
                    with sync_col_info:
                        st.info(
                            ":material/notifications_active: **Timeline Event "
                            "Markers Detected:** "
                            f"**{len(matched_timeline_records)}** event(s) "
                            "with Frequency Snapshots are selected on the LFP "
                            "Timeline "
                            f"({preview_str}){skipped_note}."
                        )
                    with sync_col_btn:
                        if st.button(
                            (
                                ":material/sync: Sync with Timeline Event "
                                f"Markers ({len(matched_timeline_records)})"
                            ),
                            key=f"btn_sync_tl_events_{field_name}",
                            width="stretch",
                            help=(
                                "Tick and display the exact events currently "
                                "highlighted as Event Markers on the LFP "
                                "Timeline."
                            ),
                        ):
                            snap_pre = st.session_state.get(
                                KEY_SNAPSHOT_AGGRID_PRESELECT
                            )
                            if not isinstance(snap_pre, dict):
                                snap_pre = {}
                            snap_pre[field_name] = matched_timeline_records
                            st.session_state[KEY_SNAPSHOT_AGGRID_PRESELECT] = (
                                snap_pre
                            )
                            active_map = st.session_state.get(
                                "_active_aggrid_selections"
                            )
                            if not isinstance(active_map, dict):
                                active_map = {}
                            active_map[field_name] = matched_timeline_records
                            st.session_state["_active_aggrid_selections"] = (
                                active_map
                            )
                            cur_rev = int(
                                st.session_state.get(
                                    f"_aggrid_sync_rev_{field_name}", 0
                                )
                                or 0
                            )
                            st.session_state[
                                f"_aggrid_sync_rev_{field_name}"
                            ] = cur_rev + 1
                            st.session_state[
                                f"_aggrid_sync_just_applied_{field_name}"
                            ] = True
                            st.rerun()
        elif total_timeline_selected > 0 and field_name.endswith(
            ("_event_selection", "_fft_event_selection")
        ):
            with banner_slot:
                st.caption(
                    f":material/info: **{total_timeline_selected}** Event "
                    "Marker(s) are selected on the LFP Timeline, "
                    "but none of those selected events contain an on-chip "
                    "Frequency Snapshot (FFT)."
                )

        if selected_event is None or selected_event.empty:
            st.warning(tr_text("No record selected."))
            return pd.DataFrame()
        else:
            return selected_event

    def display_outlier_removal(
        self,
        key_name: str,
        min_value: float = 0.0,
        max_value: float = 5.0,
        step: float = 0.1,
        value: float = 1.5,
        inline: bool = False,
    ):
        """
        Display an Outlier Removal control section with a slider for outlier
        removal threshold
        and an explicit 'No filter' checkbox.
        If 'No filter' is checked, return None.
        By default, 'No filter' is unchecked (filter enabled with threshold
        1.5).
        """
        default_val = float(
            st.session_state.get("cfg_outlier_iqr_default", value)
        )
        cur_no_filter = bool(
            st.session_state.get(key_name + "_no_filter", False)
        )
        cur_thresh = float(
            st.session_state.get(
                key_name + "_slider", min(default_val, max_value)
            )
        )
        status_label = (
            "Disabled (No filter)"
            if cur_no_filter
            else f"Active (IQR multiplier: {cur_thresh:.1f}×)"
        )
        if inline:
            st.markdown(f"**:material/tune: Outlier Removal** — {status_label}")
            no_filter = st.checkbox(
                "Disable IQR outlier filtering (keep all raw values)",
                value=False,
                key=key_name + "_no_filter",
                help=(
                    "Check to disable IQR outlier filtering and keep all raw "
                    "values."
                ),
            )
            threshold = st.slider(
                (
                    "Outlier Sensitivity (IQR Multiplier — 1.5 is standard; "
                    "higher is less strict):"
                ),
                min_value=min_value,
                max_value=max_value,
                value=min(default_val, max_value),
                step=step,
                key=key_name + "_slider",
                disabled=no_filter,
                help=(
                    "Points outside [Q1 − k·IQR, Q3 + k·IQR] are removed as "
                    "outliers, where k is this multiplier."
                ),
            )
        else:
            with st.expander(
                f":material/tune: **Outlier Removal** — {status_label}",
                expanded=False,
            ):
                col1, col2 = st.columns([2, 8])
                with col1:
                    st.markdown("**Filter Toggle**")
                    no_filter = st.checkbox(
                        "No filter",
                        value=False,
                        key=key_name + "_no_filter",
                        help=(
                            "Check to disable IQR outlier filtering and keep "
                            "all raw values."
                        ),
                    )
                with col2:
                    threshold = st.slider(
                        (
                            "Set the outlier removal threshold (e.g., 1.5 is "
                            "typical; higher values are less strict):"
                        ),
                        min_value=min_value,
                        max_value=max_value,
                        value=min(default_val, max_value),
                        step=step,
                        key=key_name + "_slider",
                        disabled=no_filter,
                        help=(
                            "Points outside [Q1 − k·IQR, Q3 + k·IQR] are "
                            "removed as outliers, where k is this multiplier."
                        ),
                    )
        if no_filter:
            return None
        return threshold

    def display_loading_banner(
        self, message: str = "Loading & computing data — please wait..."
    ):
        """
        Render a unified clinical status banner using st.empty().
        Automatically disappears once `banner.empty()` is called after the
        figure renders.
        """
        banner = st.empty()
        try:
            banner.markdown(
                render_loading_banner_html(message), unsafe_allow_html=True
            )
        except (
            AttributeError,
            FileNotFoundError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            banner.info(f":material/hourglass_top: {message}")
        return banner

    @staticmethod
    def _collect_exportable_ui_state() -> dict:
        """
        Extract clean, deterministic widget state from st.session_state for
        Snapshot JSON persistence.
        Delegates to ClinicalReportExporter.
        """
        return ClinicalReportExporter.collect_exportable_ui_state(
            st.session_state
        )

    def generate_readonly_html_report(
        self,
        patient_info: dict = None,
        dev_info: dict = None,
        akku_info: dict = None,
        lead_config_info: dict = None,
        export_context: dict = None,
        clinician_notes: str = "",
        model=None,
        ui_state: dict = None,
        lang: str = None,
        captured_figures: list = None,
    ) -> bytes:
        """
        Generate a standalone, interactive, read-only HTML clinical report.
        Delegates to ClinicalReportExporter.
        """
        figs = (
            captured_figures
            if captured_figures is not None
            else getattr(self, "_captured_report_figures", [])
        )
        return ClinicalReportExporter.generate_readonly_html_report(
            patient_info=patient_info,
            dev_info=dev_info,
            akku_info=akku_info,
            lead_config_info=lead_config_info,
            export_context=export_context,
            clinician_notes=clinician_notes,
            captured_figures=figs,
            logo_file=self._resolve_asset_path("logo.jpg"),
            model=model,
            ui_state=ui_state,
            lang=lang,
        )

    def display_bottom_export_report_section(self, model, export_context: dict):
        """
        Render the 'Export Report' section at the bottom of the page (above the
        footer).
        Provides one-click downloads for:
          1. Reloadable App Snapshot JSON (.json) — contains active selections,
             weights, precomputed plot data, and pruned source data
          2. Read-Only Interactive HTML Report (.html) — contains interactive
             Plotly charts + locked configuration summary cards
        """
        if not isinstance(export_context, dict):
            return
        selected_data = export_context.get("selected_data") or []
        if not selected_data:
            return

        st.markdown("---")
        with st.container(border=True):
            exp_hdr = tr(
                "export.section_header",
                default="Export Summary Report & Session Snapshot",
            )
            st.markdown(f"#### :material/ios_share: {exp_hdr}")
            st.caption(
                tr(
                    "export.section_caption",
                    default=(
                        "Export either a **reloadable `.json` Session "
                        "Snapshot** (resumes your exact active selections, "
                        "Monopolar Contact Review (MCR) weights, and pruned "
                        "data in CommonSense) or a **standalone interactive "
                        "`.html` Summary Report** for archiving and offline "
                        "sharing."
                    ),
                )
            )

            default_notes = ""
            if getattr(model, "is_snapshot_mode", False):
                if isinstance(getattr(model, "snapshot_meta", None), dict):
                    default_notes = str(
                        model.snapshot_meta.get("clinician_notes") or ""
                    )
                if not default_notes and isinstance(
                    getattr(model, "snapshot_ui_state", None), dict
                ):
                    default_notes = str(
                        model.snapshot_ui_state.get(
                            "export_report_clinician_notes"
                        )
                        or ""
                    )

            pat_info = getattr(model, "patient_info", None) or {}
            prev_owner_id = st.session_state.get("_clinician_notes_owner_id")
            state_matches_model = is_ui_state_owner_matching_model(
                st.session_state, model
            )
            model_fp = getattr(model, "dataset_fingerprint", None)
            if model_fp is None:
                model_fp = getattr(model, "_dataset_fingerprint", None)
            notes_owner_id = (
                model_fp
                if model_fp is not None
                else (
                    st.session_state.get(KEY_ACTIVE_DATASET_FP)
                    if state_matches_model
                    else None
                ),
                str(pat_info.get("First Name", "")),
                str(pat_info.get("Last Name", "")),
                str(pat_info.get("Patient ID", "")),
            )
            if (
                prev_owner_id is not None and prev_owner_id != notes_owner_id
            ) or not state_matches_model:
                st.session_state["export_report_clinician_notes"] = (
                    default_notes or ""
                )
                st.session_state.pop("_active_aggrid_selections", None)
                for k_stale in [
                    k
                    for k in list(st.session_state.keys())
                    if isinstance(k, str) and is_patient_scoped_ui_state_key(k)
                ]:
                    st.session_state.pop(k_stale, None)
                if model_fp is not None:
                    st.session_state[KEY_ACTIVE_DATASET_FP] = model_fp
                else:
                    st.session_state.pop(KEY_ACTIVE_DATASET_FP, None)
            st.session_state["_clinician_notes_owner_id"] = notes_owner_id

            if "export_report_clinician_notes" not in st.session_state:
                st.session_state["export_report_clinician_notes"] = (
                    default_notes or ""
                )

            clinician_notes = str(
                st.text_area(
                    tr(
                        "export.notes_label",
                        default=(
                            ":material/edit_note: Optional Session & Follow-Up "
                            "Notes (embedded in Session Snapshot & Summary "
                            "Report):"
                        ),
                    ),
                    key="export_report_clinician_notes",
                    height=92,
                    placeholder=tr(
                        "export.notes_placeholder",
                        default=(
                            "e.g., Left STN 18 Hz beta peak suppressed during "
                            "adaptive stimulation at 2.4 mA; clean segment "
                            "12–48 s selected."
                        ),
                    ),
                )
                or ""
            )

            pat_last = (
                str((model.patient_info or {}).get("Last Name", "Patient"))
                .strip()
                .replace(" ", "_")
            )
            pat_first = (
                str((model.patient_info or {}).get("First Name", ""))
                .strip()
                .replace(" ", "_")
            )
            ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = (
                f"CommonSense_Snapshot_{pat_last}_{pat_first}_{ts_slug}".strip(
                    "_"
                )
            )

            def _capture_packet(cur_model, cur_ctx) -> dict:
                return ClinicalReportExporter.capture_detached_export_packet(
                    model=cur_model,
                    export_context=cur_ctx,
                    session_state_mapping=st.session_state,
                    clinician_notes=clinician_notes,
                    captured_figures=getattr(
                        self, "_captured_report_figures", None
                    ),
                )

            packet_box = {"packet": _capture_packet(model, export_context)}

            def _refresh_packet(cur_model, cur_ctx) -> None:
                packet_box["packet"] = _capture_packet(cur_model, cur_ctx)

            self._active_export_refresh_fn = _refresh_packet

            def _deferred_snapshot_json() -> bytes:
                pkt = packet_box["packet"]
                return pkt["model"].build_snapshot_export_bytes(
                    pkt["export_context"],
                    ui_state=pkt["ui_state"],
                    aggrid_selected_rows=pkt["aggrid_selected_rows"],
                    clinician_notes=pkt["clinician_notes"],
                )

            def _deferred_html_report() -> bytes:
                pkt = packet_box["packet"]
                return self.generate_readonly_html_report(
                    pkt["patient_info"],
                    pkt["dev_info"],
                    pkt["akku_info"],
                    pkt["lead_config_info"],
                    pkt["export_context"],
                    clinician_notes=pkt["clinician_notes"],
                    model=pkt["model"],
                    ui_state=pkt["ui_state"],
                    lang=pkt["ui_lang"],
                    captured_figures=pkt["captured_figures"],
                )

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label=tr(
                        "export.btn_snapshot_json",
                        default=(
                            ":material/download: Export Session Snapshot "
                            "(.json — Reloadable in App)"
                        ),
                    ),
                    data=_deferred_snapshot_json,
                    file_name=f"{stem}.json",
                    mime="application/json",
                    key="download_app_snapshot_json_btn",
                    on_click="ignore",
                    width="stretch",
                    type="primary",
                    help=tr(
                        "export.btn_snapshot_help",
                        default=(
                            "Downloads a single-file JSON session snapshot "
                            "containing your current selections, weights, and "
                            "active plot data. Upload this file back into the "
                            "app anytime to resume."
                        ),
                    ),
                )
            with col_dl2:
                st.download_button(
                    label=tr(
                        "export.btn_html_report",
                        default=(
                            ":material/description: Export Read-Only Summary "
                            "Report (.html)"
                        ),
                    ),
                    data=_deferred_html_report,
                    file_name=f"{stem}.html",
                    mime="text/html",
                    key="download_app_readonly_html_btn",
                    on_click="ignore",
                    width="stretch",
                    help=tr(
                        "export.btn_html_help",
                        default=(
                            "Downloads a standalone interactive HTML summary "
                            "report showing the exact visualizations and "
                            "locked configuration badges."
                        ),
                    ),
                )

            emr_opts = [
                "EN — English Summary",
                "DE — Deutsche Zusammenfassung",
                "ZH — 中文病历参数摘要",
            ]
            ui_lang_now = get_ui_lang()
            lang_to_opt = {
                "en": emr_opts[0],
                "de": emr_opts[1],
                "zh": emr_opts[2],
            }
            if st.session_state.get(KEY_LAST_SYNCED_EMR_LANG) != ui_lang_now:
                st.session_state["export_report_emr_lang"] = lang_to_opt.get(
                    ui_lang_now, emr_opts[0]
                )
                st.session_state[KEY_LAST_SYNCED_EMR_LANG] = ui_lang_now

            with st.expander(
                tr(
                    "export.emr_expander",
                    default=(
                        ":material/content_paste: Data Summary (EN / DE / 中文)"
                    ),
                ),
                expanded=False,
            ):
                lang_col, edit_col = st.columns([8, 4])
                with lang_col:
                    emr_lang_choice = st.radio(
                        tr(
                            "export.emr_lang_label",
                            default="Summary Language:",
                        ),
                        options=emr_opts,
                        horizontal=True,
                        key="export_report_emr_lang",
                    )
                with edit_col:
                    draft_enabled = bool(
                        st.toggle(
                            tr_text("Edit Summary Draft"),
                            key=KEY_DATA_SUMMARY_DRAFT_ENABLED,
                            help=tr_text(
                                "Unlock an editable wrapped draft of the Data "
                                "Summary before copying or exporting; disable "
                                "or click Reset to return to live sync."
                            ),
                        )
                    )
                choice_str = str(emr_lang_choice or "")
                if choice_str.startswith("DE"):
                    emr_lang_code = "DE"
                elif choice_str.startswith("ZH"):
                    emr_lang_code = "ZH"
                else:
                    emr_lang_code = "EN"
                ui_state_now = packet_box["packet"]["ui_state"]
                if emr_lang_code in ("DE", "ZH") and hasattr(
                    model, "generate_emr_clinical_note"
                ):
                    emr_txt = model.generate_emr_clinical_note(
                        export_context=export_context,
                        clinician_notes=clinician_notes,
                        lang=emr_lang_code,
                        ui_state=ui_state_now,
                    )
                else:
                    emr_bundle = (
                        DataProcessor.generate_clinical_emr_note_summary(
                            model=model,
                            export_context=export_context,
                            clinician_notes=clinician_notes,
                            ui_state=ui_state_now,
                        )
                    )
                    emr_txt = emr_bundle.get("emr_plain_text", "")
                live_hash = compute_text_digest(emr_txt)
                if not draft_enabled:
                    draft_cleared = False
                    for dk in (
                        KEY_DATA_SUMMARY_DRAFT_TEXT,
                        KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
                        KEY_DATA_SUMMARY_DRAFT_LANG,
                    ):
                        if st.session_state.pop(dk, None) is not None:
                            draft_cleared = True
                    st.caption(
                        tr(
                            "export.emr_copy_caption",
                            default=(
                                "Live-synced across all modalities. Click the "
                                "copy icon in the top-right corner below to "
                                "paste into clinical notes."
                            ),
                        )
                    )
                    st.code(emr_txt, language="text", wrap_lines=True)
                    if draft_cleared:
                        _refresh_packet(model, export_context)
                else:
                    draft_seeded = False
                    if not str(
                        st.session_state.get(KEY_DATA_SUMMARY_DRAFT_TEXT) or ""
                    ).strip():
                        st.session_state[KEY_DATA_SUMMARY_DRAFT_TEXT] = emr_txt
                        st.session_state[KEY_DATA_SUMMARY_DRAFT_BASE_HASH] = (
                            live_hash
                        )
                        st.session_state[KEY_DATA_SUMMARY_DRAFT_LANG] = (
                            emr_lang_code
                        )
                        draft_seeded = True

                    def _reset_summary_draft() -> None:
                        st.session_state[KEY_DATA_SUMMARY_DRAFT_TEXT] = ""
                        st.session_state.pop(
                            KEY_DATA_SUMMARY_DRAFT_BASE_HASH, None
                        )
                        st.session_state.pop(KEY_DATA_SUMMARY_DRAFT_LANG, None)

                    dr_c1, dr_c2 = st.columns([8.5, 3.5])
                    draft_stale = (
                        st.session_state.get(KEY_DATA_SUMMARY_DRAFT_BASE_HASH)
                        != live_hash
                        or str(
                            st.session_state.get(KEY_DATA_SUMMARY_DRAFT_LANG)
                            or emr_lang_code
                        )
                        != emr_lang_code
                    )
                    with dr_c1:
                        if draft_stale:
                            st.caption(
                                tr_text(
                                    ":material/sync_problem: Underlying data "
                                    "or notes changed since this draft was "
                                    "opened — click Reset to Live Sync to "
                                    "refresh."
                                )
                            )
                        else:
                            st.caption(
                                tr_text(
                                    ":material/edit_note: Manual Draft active "
                                    "(text wraps automatically and embeds in "
                                    "HTML export)."
                                )
                            )
                    with dr_c2:
                        st.button(
                            tr_text(":material/sync: Reset to Live Sync"),
                            key="_data_summary_draft_reset_btn",
                            on_click=_reset_summary_draft,
                            width="stretch",
                        )
                    st.text_area(
                        tr_text("Editable Data Summary Draft"),
                        key=KEY_DATA_SUMMARY_DRAFT_TEXT,
                        height=320,
                        label_visibility="collapsed",
                    )
                    if draft_seeded:
                        _refresh_packet(model, export_context)


def _bind_view_mixins_to_facade() -> None:
    """Expose DataView and DataProcessor on imported view mixin modules."""
    for view_mixin in (
        TimelineViewMixin,
        StreamingViewMixin,
        SpectralCfcViewMixin,
        DeviceLeadViewMixin,
    ):
        mixin_mod = sys.modules.get(view_mixin.__module__)
        if mixin_mod is not None:
            mixin_mod.__dict__["DataView"] = DataView
            mixin_mod.__dict__["DataProcessor"] = DataProcessor


_bind_view_mixins_to_facade()

__all__ = [
    "ClinicalReportExporter",
    "DataProcessor",
    "DataView",
    "DeviceLeadViewMixin",
    "SpectralCfcViewMixin",
    "StreamingViewMixin",
    "TimelineNavResult",
    "TimelineViewMixin",
]
