"""

Chronic LFP Timeline, Circadian Actigraphy & Event Snapshot View Module (Layer 3
— UI).

"""

import colorsys
import html
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from core.asset_loader import load_html_fragments, render_html_template
from core.config import (
    PLOTLY_CONFIG,
    ViewMixinHost,
    resolve_biomarker_band_spec,
)
from core.i18n import restore_plotly_english_base, tr_text
from core.plot_style import (
    get_active_plot_style,
    is_colorblind_safe_active,
    resolve_seeded_colorscale_index,
)
from core.session_store import (
    KEY_LFP_CACHED_BASE_FIG,
    KEY_LFP_DATA_CACHE_KEY,
    KEY_LFP_FIG_CACHE_KEY,
    KEY_LFP_LAST_X_RANGE,
    SessionStateStore,
)
from matplotlib.colors import to_rgb
from plotly.subplots import make_subplots
from processor import DataProcessor


class TimelineNavResult(dict):
    """
    Dict-like result container for timeline navigation controls that supports
    backward-compatible 2-tuple unpacking: (x_range, show_rangeslider) = nav_res
    while allowing dict access: nav_res.get("mode"), nav_res["session_a"], etc.
    """

    def __iter__(self):
        return iter((self.get("x_range"), self.get("show_rangeslider", False)))


class TimelineViewMixin(ViewMixinHost):
    """
    Chronic LFP timeline, circadian actigraphy, and event snapshot UI mixin.
    """

    @staticmethod
    def _normalize_timeline_dt(raw_val, ref_dt=None):
        """Parse and align timestamp tz-awareness to match timeline x-axis."""
        if raw_val is None or raw_val == "" or raw_val is pd.NaT:
            return None
        if isinstance(raw_val, pd.Timestamp):
            dt_obj = (
                raw_val.tz_convert("UTC").to_pydatetime()
                if raw_val.tzinfo is not None
                else raw_val.to_pydatetime()
            )
        elif isinstance(raw_val, datetime):
            dt_obj = raw_val
        elif isinstance(raw_val, str):
            s_val = raw_val.strip()
            if not s_val:
                return None
            try:
                dt_obj = datetime.fromisoformat(s_val.replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            try:
                dt_obj = pd.to_datetime(raw_val, utc=True).to_pydatetime()
            except (TypeError, ValueError):
                return None

        want_aware = (
            getattr(ref_dt, "tzinfo", None) is not None
            if ref_dt is not None
            else False
        )
        if want_aware:
            return (
                dt_obj.astimezone(timezone.utc)
                if dt_obj.tzinfo is not None
                else dt_obj.replace(tzinfo=timezone.utc)
            )
        return (
            dt_obj.astimezone(timezone.utc).replace(tzinfo=None)
            if dt_obj.tzinfo is not None
            else dt_obj
        )

    @staticmethod
    def _add_segmented_toself_band(
        fig: go.Figure,
        x_vals,
        upper_vals,
        lower_vals,
        fillcolor: str,
        name: str = "",
        showlegend: bool = False,
        row: int | None = None,
        col: int | None = None,
    ) -> None:
        """Add `fill='toself'` bands split cleanly at `None`/`NaN` gaps."""
        n_pts = min(len(x_vals), len(upper_vals), len(lower_vals))
        if n_pts < 2:
            return
        valid_indices: list[int] = []
        for idx in range(n_pts):
            xv = x_vals[idx]
            uv = upper_vals[idx]
            lv = lower_vals[idx]
            if xv is None or uv is None or lv is None:
                continue
            if isinstance(xv, float) and not np.isfinite(xv):
                continue
            try:
                uf = float(uv)
                lf = float(lv)
            except (TypeError, ValueError):
                continue
            if np.isfinite(uf) and np.isfinite(lf):
                valid_indices.append(idx)
        if len(valid_indices) < 2:
            return
        idx_arr = np.asarray(valid_indices, dtype=int)
        splits = np.where(np.diff(idx_arr) > 1)[0] + 1
        first_seg = True
        for seg_idx in np.split(idx_arr, splits):
            if len(seg_idx) < 2:
                continue
            seg_x = [x_vals[int(i)] for i in seg_idx]
            seg_hi = [float(upper_vals[int(i)]) for i in seg_idx]
            seg_lo = [float(lower_vals[int(i)]) for i in seg_idx]
            trace_kwargs = dict(
                x=seg_x + seg_x[::-1],
                y=seg_hi + seg_lo[::-1],
                fill="toself",
                fillcolor=fillcolor,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=bool(showlegend and first_seg),
            )
            if name:
                trace_kwargs["name"] = name
            trace = go.Scatter(**trace_kwargs)
            if row is not None and col is not None:
                fig.add_trace(trace, row=row, col=col)
            else:
                fig.add_trace(trace)
            first_seg = False

    def display_date_filter(
        self, unique_dates: list, key: str, inline: bool = False
    ) -> list:
        """
        Display a Date Filtering selector that defaults to all dates when
        folded,
        and allows viewing and changing the selected dates.
        """
        if not unique_dates:
            return []

        def fmt_date(val) -> str:
            text = str(val)
            return text.split("T", maxsplit=1)[0] if "T" in text else text

        first_d = fmt_date(unique_dates[0])
        last_d = fmt_date(unique_dates[-1])
        span_str = f"{first_d} → {last_d}" if len(unique_dates) > 1 else first_d

        ms_key = key + "_multiselect"
        if ms_key in st.session_state and isinstance(
            st.session_state[ms_key], list
        ):
            valid_dates = [
                d for d in st.session_state[ms_key] if d in unique_dates
            ]
            st.session_state[ms_key] = (
                valid_dates if valid_dates else list(unique_dates)
            )
        ms_kwargs = (
            {} if ms_key in st.session_state else {"default": unique_dates}
        )

        if inline:
            st.markdown(
                (
                    "**:material/calendar_month: Date Filtering** — "
                    f"{len(unique_dates)}"
                    " recorded date(s) ("
                    f"{span_str}"
                    ")"
                )
            )
            selected_dates = st.multiselect(
                "Select dates to include:",
                options=unique_dates,
                format_func=fmt_date,
                key=ms_key,
                help=(
                    "All recorded dates are selected by default. Remove or "
                    "pick specific dates to filter the timeline."
                ),
                **ms_kwargs,
            )
        else:
            with st.expander(
                (
                    ":material/calendar_month: **Date Filtering** — "
                    f"{len(unique_dates)}"
                    " recorded date block(s) ("
                    f"{span_str}"
                    ") · All dates included by default"
                ),
                expanded=False,
            ):
                selected_dates = st.multiselect(
                    "Select dates to include:",
                    options=unique_dates,
                    format_func=fmt_date,
                    key=ms_key,
                    help=(
                        "All recorded dates are selected by default. Remove or "
                        "pick specific dates to filter the timeline."
                    ),
                    **ms_kwargs,
                )

        if not selected_dates:
            st.warning("No dates selected. Please select at least one date.")
            return []
        return selected_dates

    def display_circadian_actigraphy_heatmap(
        self, plotting_data, key: str = "actigraphy", x_range=None
    ):
        """

        Render an interactive 2D Circadian Actigraphy Raster Heatmap
        (Hour-of-Day vs Date).
        Folds longitudinal recording epochs into a 2D matrix (rows=Calendar
        Dates, cols=Time of Day),
        instantly exposing diurnal rhythms, nocturnal sleep drops, and
        medication wear-off across weeks.
        Guarantees uniform row heights (no stretched multi-month cells across
        recording pauses) and
        standardized clinical order: Left hemisphere on row 1, Right hemisphere
        on row 2.

        """
        if not plotting_data or not any(
            d.get("DateTime") for d in plotting_data
        ):
            st.info("No data available for Circadian Actigraphy Heatmap.")
            return

        st.markdown(
            (
                "##### :material/wb_sunny: Circadian Actigraphy Heatmap "
                "(Hour-of-Day vs Date)"
            )
        )

        # Standard clinical order: Left hemisphere on Row 1, Right hemisphere on
        # Row 2
        def hemi_sort_key(h):
            name = h.get("Hemisphere", "").strip().capitalize()
            if name == "Left":
                return 0
            elif name == "Right":
                return 1
            return 2

        hemis = sorted(
            [h for h in plotting_data if h.get("Hemisphere")], key=hemi_sort_key
        )
        if not hemis:
            st.warning("No hemisphere data available.")
            return

        all_dates = set()
        hemi_parsed = {}
        for r_idx, h in enumerate(hemis):
            dts_raw = h.get("DateTime", []) or []
            lfps_raw = h.get("LFP", []) or []
            amps_raw = h.get("Amplitude", []) or []
            n_h = len(dts_raw)
            if n_h == 0:
                hemi_parsed[r_idx] = (
                    np.array([], dtype=object),
                    np.array([], dtype=np.int64),
                    np.array([], dtype=float),
                    np.array([], dtype=float),
                    np.array([], dtype=bool),
                    np.array([], dtype=bool),
                )
                continue
            first_non_null = next(
                (dt for dt in dts_raw if dt is not None), None
            )
            if first_non_null is not None and hasattr(first_non_null, "year"):
                date_list = [
                    dt.isoformat()[:10] if dt is not None else None
                    for dt in dts_raw
                ]
                min_list = [
                    dt.hour * 60 + dt.minute if dt is not None else 0
                    for dt in dts_raw
                ]
                valid_dt = np.array(
                    [dt is not None for dt in dts_raw], dtype=bool
                )
                date_arr = np.array(date_list, dtype=object)
                min_of_day_arr = np.array(min_list, dtype=np.int64)
            else:
                pdt_s = pd.to_datetime(pd.Series(dts_raw), errors="coerce")
                valid_dt = pdt_s.notna().to_numpy(dtype=bool)
                date_arr = pdt_s.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)
                min_of_day_arr = pdt_s.dt.hour.fillna(0).to_numpy(
                    dtype=np.int64
                ) * 60 + pdt_s.dt.minute.fillna(0).to_numpy(dtype=np.int64)
            lfp_arr = pd.to_numeric(
                pd.Series(
                    lfps_raw[:n_h]
                    if len(lfps_raw) >= n_h
                    else list(lfps_raw) + [np.nan] * (n_h - len(lfps_raw))
                ),
                errors="coerce",
            ).to_numpy(dtype=float)
            amp_arr = pd.to_numeric(
                pd.Series(
                    amps_raw[:n_h]
                    if len(amps_raw) >= n_h
                    else list(amps_raw) + [np.nan] * (n_h - len(amps_raw))
                ),
                errors="coerce",
            ).to_numpy(dtype=float)
            valid_lfp = (
                valid_dt
                & np.isfinite(lfp_arr)
                & (lfp_arr >= 0)
                & (lfp_arr < 4294967295)
            )
            valid_amp = valid_dt & np.isfinite(amp_arr) & (amp_arr >= 0)
            valid_any = valid_lfp | valid_amp
            if np.any(valid_any):
                all_dates.update(date_arr[valid_any].tolist())
            hemi_parsed[r_idx] = (
                date_arr,
                min_of_day_arr,
                lfp_arr,
                amp_arr,
                valid_lfp,
                valid_amp,
            )

        sorted_dates = sorted(all_dates)
        if not sorted_dates:
            st.warning("No valid timestamps found for heatmap generation.")
            return

        sessions = self.extract_recording_sessions(plotting_data)

        # Build Scope Options (default to Compact - Collapsed Gaps for
        # multi-visit longitudinal clarity)
        scope_options = [
            "All Recorded Days (Compact - Collapsed Gaps)",
            "Continuous Calendar Grid (Daily Rows with Blank Gaps)",
        ]
        if x_range is not None and len(x_range) == 2:
            scope_options.insert(0, "Active Timeline Zoom / Episode")

        if sessions and len(sessions) > 1:
            for s in sessions:
                s_idx = s.get("index", 1)
                s_st = pd.to_datetime(s.get("start")).strftime("%b %d, %Y")
                s_en = pd.to_datetime(s.get("end")).strftime("%b %d, %Y")
                s_dur = round(s.get("duration_days", 0), 1)
                scope_options.append(
                    f"Episode {s_idx}: {s_st} – {s_en} ({s_dur}d)"
                )

        cols = st.columns([3.8, 3.4, 2.8], vertical_alignment="bottom")
        col0, col1, col2 = cols[0], cols[1], cols[2]
        with col0:
            scope_choice = st.selectbox(
                ":material/date_range: Display Epoch / Scope",
                scope_options,
                index=0,
                key=key + "_scope",
                help=(
                    "Compact: stacks only recorded days per hemisphere with "
                    "uniform row heights and zero blank gap rows. Continuous: "
                    "full calendar grid where unrecorded outpatient gaps are "
                    "displayed as natural blank space. Episode: focuses on a "
                    "single contiguous visit."
                ),
            )
        with col1:
            res_choice = st.selectbox(
                ":material/schedule: Time Bin Resolution",
                [
                    "10 Minutes (144 bins/day - Native)",
                    "15 Minutes (96 bins/day)",
                    "30 Minutes (48 bins/day)",
                    "1 Hour (24 bins/day)",
                ],
                index=0,
                key=key + "_bin_res",
                help=(
                    "Temporal resolution for binning sensing records within "
                    "each 24-hour cycle. 10 minutes matches native BrainSense "
                    "sampling."
                ),
            )
        with col2:
            with self._popover_or_expander(":material/tune: Style & Overlays"):
                tl_cmap_opts = [
                    "Viridis",
                    "Plasma",
                    "Turbo",
                    "Cividis",
                    "Inferno",
                    "YlGnBu",
                ]
                tl_cmap_key = key + "_cmap_lfp"
                tl_cmap_idx = resolve_seeded_colorscale_index(
                    tl_cmap_key,
                    tl_cmap_opts,
                    fallback_palette="Viridis",
                )
                cmap_lfp = st.selectbox(
                    "LFP Colormap Palette:",
                    tl_cmap_opts,
                    index=tl_cmap_idx,
                    key=tl_cmap_key,
                    help=(
                        "Perceptually uniform colormap for LFP power intensity."
                    ),
                )
                contrast_choice = st.selectbox(
                    "LFP Artifact Filter / Contrast:",
                    [
                        "Robust 98% (Artifact Filtered)",
                        "Robust 95% (High Sensitivity)",
                        "Full 100% (Uncapped)",
                    ],
                    index=0,
                    key=key + "_contrast",
                    help=(
                        "Automatically caps extreme non-physiological artifact "
                        "spikes to reveal subtle sleep/wake circadian patterns."
                    ),
                )
                sync_lfp_colorscale = st.checkbox(
                    (
                        "Synchronize LFP color scale across Left & Right "
                        "hemispheres (Shared Min/Max)"
                    ),
                    value=False,
                    key=key + "_sync_colorscale",
                    help=(
                        "When enabled, Left and Right hemispheres share "
                        "identical min and max color limits, allowing direct "
                        "visual comparison of LFP power intensity between "
                        "leads."
                    ),
                )
                show_diurnal_curve = st.checkbox(
                    (
                        "Show 24-Hour Daily LFP & Stimulation Profile below "
                        "heatmap"
                    ),
                    value=False,
                    key=key + "_diurnal_curve",
                    help=(
                        "Displays the average 24-hour day–night LFP and "
                        "stimulation profile (median ± IQR) across all "
                        "recorded days."
                    ),
                )
                med_schedule_str = st.text_input(
                    "Daily Medication Schedule Overlay (HH:MM):",
                    value="",
                    placeholder="e.g., 07:00, 11:30, 15:00, 19:30",
                    key=key + "_med_schedule",
                    help=(
                        "Draws dashed vertical intake markers on the 2D "
                        "Circadian Heatmap and 24-Hour Daily Profile to align "
                        "scheduled Levodopa intakes with LFP wear-off rebounds."
                    ),
                )
        med_schedule_items = DataProcessor.parse_medication_schedule_hours(
            med_schedule_str
        )

        bin_minutes = 10
        if "15 Minutes" in res_choice:
            bin_minutes = 15
        elif "30 Minutes" in res_choice:
            bin_minutes = 30
        elif "1 Hour" in res_choice:
            bin_minutes = 60

        # Determine target date sequence and axis mode
        gap_breaks = []
        if "Active Timeline Zoom" in scope_choice and x_range is not None:
            z_start = pd.to_datetime(x_range[0]).strftime("%Y-%m-%d")
            z_end = pd.to_datetime(x_range[1]).strftime("%Y-%m-%d")
            dates_to_plot = (
                pd.date_range(z_start, z_end, freq="D")
                .strftime("%Y-%m-%d")
                .tolist()
            )
            y_axis_type = "date"
        elif scope_choice.startswith("Episode ") and sessions:
            try:
                ep_num = int(
                    scope_choice.split(":")[0].replace("Episode", "").strip()
                )
                ep_sess = next(
                    (s for s in sessions if s.get("index") == ep_num), None
                )
                if ep_sess:
                    ep_start = pd.to_datetime(ep_sess["start"]).strftime(
                        "%Y-%m-%d"
                    )
                    ep_end = pd.to_datetime(ep_sess["end"]).strftime("%Y-%m-%d")
                    dates_to_plot = (
                        pd.date_range(ep_start, ep_end, freq="D")
                        .strftime("%Y-%m-%d")
                        .tolist()
                    )
                    y_axis_type = "date"
                else:
                    dates_to_plot = sorted_dates
                    y_axis_type = "category"
            except (TypeError, ValueError, KeyError, IndexError):
                dates_to_plot = sorted_dates
                y_axis_type = "category"
        elif "Compact" in scope_choice:
            # "All Recorded Days (Compact - Collapsed Gaps)"
            dates_to_plot = sorted_dates
            y_axis_type = "category"
            if len(dates_to_plot) > 1:
                for i in range(len(dates_to_plot) - 1):
                    d1 = pd.to_datetime(dates_to_plot[i])
                    d2 = pd.to_datetime(dates_to_plot[i + 1])
                    diff_days = (d2 - d1).days
                    if diff_days > 7:
                        gap_breaks.append(
                            (
                                i,
                                dates_to_plot[i],
                                dates_to_plot[i + 1],
                                diff_days,
                            )
                        )
        else:
            # "Continuous Calendar Grid (Daily Rows with Blank Gaps)"
            min_d = sorted_dates[0]
            max_d = sorted_dates[-1]
            dates_to_plot = (
                pd.date_range(min_d, max_d, freq="D")
                .strftime("%Y-%m-%d")
                .tolist()
            )
            y_axis_type = "date"

        if "Continuous Calendar Grid" in scope_choice:
            min_d = sorted_dates[0]
            max_d = sorted_dates[-1]
            st.caption(
                (
                    ":material/calendar_month: **Continuous Calendar Grid:** `"
                    f"{len(dates_to_plot)}"
                    "` calendar days (`"
                    f"{min_d}"
                    "` → `"
                    f"{max_d}"
                    "`), including unrecorded inter-visit intervals."
                )
            )
        elif "Compact" in scope_choice:
            st.caption(
                (
                    ":material/bolt: **Compact Mode:** `"
                    f"{len(dates_to_plot)}"
                    "` recorded days stacked (`"
                    f"{len(gap_breaks)}"
                    "` unrecorded multi-day gap(s) collapsed)."
                )
            )

        act_banner = self.display_loading_banner(
            "Loading & computing Circadian Actigraphy Heatmap — please wait..."
        )

        # Check for unilateral sensing within the active epoch (using pre-parsed
        # vectorized arrays)
        allowed_dates_set = set(dates_to_plot)
        hemi_active_dates = {}
        for r_idx, h in enumerate(hemis):
            name = h.get("Hemisphere", "").strip().capitalize()
            date_arr, _, _, _, valid_lfp, _ = hemi_parsed.get(
                r_idx,
                (
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([], dtype=bool),
                    np.array([], dtype=bool),
                ),
            )
            if len(date_arr) > 0 and np.any(valid_lfp):
                lfp_dates = (
                    set(date_arr[valid_lfp].tolist()) & allowed_dates_set
                )
                hemi_active_dates[name] = sorted(lfp_dates)
            else:
                hemi_active_dates[name] = []

        left_dates = hemi_active_dates.get("Left", [])
        right_dates = hemi_active_dates.get("Right", [])
        if y_axis_type == "date" and left_dates and right_dates:
            if left_dates[0] > right_dates[0]:
                r_start = pd.to_datetime(right_dates[0]).strftime("%Y-%m-%d")
                l_start = pd.to_datetime(left_dates[0]).strftime("%Y-%m-%d")
                blank_days = (
                    pd.to_datetime(left_dates[0])
                    - pd.to_datetime(right_dates[0])
                ).days
                st.info(
                    (
                        ":material/lightbulb: **Unilateral Sensing Prior to "
                        f"{l_start}"
                        ":** Right active from **"
                        f"{r_start}"
                        "**; Left started **"
                        f"{l_start}"
                        "** (`"
                        f"{blank_days}"
                        "` earlier days blank on Left)."
                    )
                )
            elif right_dates[0] > left_dates[0]:
                l_start = pd.to_datetime(left_dates[0]).strftime("%Y-%m-%d")
                r_start = pd.to_datetime(right_dates[0]).strftime("%Y-%m-%d")
                blank_days = (
                    pd.to_datetime(right_dates[0])
                    - pd.to_datetime(left_dates[0])
                ).days
                st.info(
                    (
                        ":material/lightbulb: **Unilateral Sensing Prior to "
                        f"{r_start}"
                        ":** Left active from **"
                        f"{l_start}"
                        "**; Right started **"
                        f"{r_start}"
                        "** (`"
                        f"{blank_days}"
                        "` earlier days blank on Right)."
                    )
                )
        elif not left_dates and right_dates:
            st.info(
                (
                    ":material/lightbulb: **Unilateral Sensing Active:** Right "
                    "lead only (Left lead sensing OFF)."
                )
            )
        elif left_dates and not right_dates:
            st.info(
                (
                    ":material/lightbulb: **Unilateral Sensing Active:** Left "
                    "lead only (Right lead sensing OFF)."
                )
            )

        n_rows = len(hemis)
        bin_minutes_int = int(bin_minutes)
        bin_hours = bin_minutes_int / 60.0
        time_labels = [
            f"{m // 60:02d}:{m % 60:02d}"
            for m in range(0, 1440, bin_minutes_int)
        ]
        time_bins = np.arange(len(time_labels), dtype=int)

        subplot_titles = []
        for h in hemis:
            name = h.get("Hemisphere", "").capitalize()
            subplot_titles.append(f"<b>{name} LFP Power (a.u.)</b>")
            subplot_titles.append(f"<b>{name} Stim Amplitude (mA)</b>")

        fig = make_subplots(
            rows=n_rows,
            cols=2,
            subplot_titles=subplot_titles,
            shared_yaxes=True,
            shared_xaxes=True,
            vertical_spacing=0.10,
            horizontal_spacing=0.16,
        )

        allowed_dates_set = set(dates_to_plot)
        all_dates_included = all_dates.issubset(allowed_dates_set)
        hemi_in_dates = {}
        for r_idx in range(len(hemis)):
            date_arr = hemi_parsed.get(r_idx, (np.array([]),))[0]
            if len(date_arr) == 0:
                hemi_in_dates[r_idx] = np.array([], dtype=bool)
            elif all_dates_included:
                hemi_in_dates[r_idx] = np.ones(len(date_arr), dtype=bool)
            else:
                hemi_in_dates[r_idx] = pd.Index(date_arr).isin(
                    allowed_dates_set
                )

        # Pre-compute shared LFP color limits across both hemispheres if
        # synchronized (vectorized)
        all_hemis_lfp_chunks = []
        for r_idx in range(len(hemis)):
            date_arr, _, lfp_arr, _, valid_lfp, _ = hemi_parsed.get(
                r_idx,
                (
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([], dtype=bool),
                    np.array([], dtype=bool),
                ),
            )
            if len(date_arr) > 0 and np.any(valid_lfp):
                in_epoch = valid_lfp & hemi_in_dates[r_idx]
                if np.any(in_epoch):
                    all_hemis_lfp_chunks.append(lfp_arr[in_epoch])
        all_hemis_lfp_vals = (
            np.concatenate(all_hemis_lfp_chunks)
            if all_hemis_lfp_chunks
            else np.array([], dtype=float)
        )

        global_zmax_lfp = None
        if len(all_hemis_lfp_vals) > 0:
            if "98%" in contrast_choice:
                global_zmax_lfp = float(np.percentile(all_hemis_lfp_vals, 98))
            elif "95%" in contrast_choice:
                global_zmax_lfp = float(np.percentile(all_hemis_lfp_vals, 95))
            else:
                global_zmax_lfp = float(np.max(all_hemis_lfp_vals))

        n_time_bins = len(time_bins)
        for r_idx, h in enumerate(hemis):
            row_num = r_idx + 1
            hemi_name = h.get("Hemisphere", "").capitalize()
            date_arr, min_of_day_arr, lfp_arr, amp_arr, valid_lfp, valid_amp = (
                hemi_parsed.get(
                    r_idx,
                    (
                        np.array([]),
                        np.array([], dtype=np.int64),
                        np.array([]),
                        np.array([]),
                        np.array([], dtype=bool),
                        np.array([], dtype=bool),
                    ),
                )
            )
            in_dates_mask = hemi_in_dates.get(r_idx, np.array([], dtype=bool))
            bin_idx_arr = (
                np.clip(
                    (min_of_day_arr // bin_minutes_int).astype(int),
                    0,
                    n_time_bins - 1,
                )
                if len(min_of_day_arr) > 0
                else np.array([], dtype=int)
            )

            lfp_m = valid_lfp & in_dates_mask
            amp_m = valid_amp & in_dates_mask
            has_rows_lfp = bool(np.any(lfp_m))
            has_rows_amp = bool(np.any(amp_m))

            if y_axis_type == "category":
                hemi_lfp_dates = (
                    sorted(set(date_arr[lfp_m].tolist()))
                    if has_rows_lfp
                    else []
                )
                hemi_amp_dates = (
                    sorted(set(date_arr[amp_m].tolist()))
                    if has_rows_amp
                    else []
                )
                hemi_dates_to_plot = (
                    hemi_lfp_dates
                    if hemi_lfp_dates
                    else (hemi_amp_dates if hemi_amp_dates else dates_to_plot)
                )
                tick_idxs = np.unique(
                    np.linspace(
                        0,
                        len(hemi_dates_to_plot) - 1,
                        min(7, len(hemi_dates_to_plot)),
                    )
                    .round()
                    .astype(int)
                ).tolist()
                tick_vals = [hemi_dates_to_plot[i] for i in tick_idxs]
                row_y_tick_kwargs = dict(
                    tickmode="array",
                    tickvals=tick_vals,
                    ticktext=tick_vals,
                    categoryorder="array",
                    categoryarray=hemi_dates_to_plot,
                )
            else:
                hemi_dates_to_plot = dates_to_plot
                row_y_tick_kwargs = dict(
                    nticks=min(7, len(dates_to_plot)),
                )

            # ── 1. LFP Power Heatmap (Col 1) ──
            if has_rows_lfp:
                df_lfp = pd.DataFrame(
                    {
                        "date": date_arr[lfp_m],
                        "bin_idx": bin_idx_arr[lfp_m],
                        "val": lfp_arr[lfp_m],
                    }
                )
                p_lfp = df_lfp.pivot_table(
                    index="date",
                    columns="bin_idx",
                    values="val",
                    aggfunc="mean",
                )
                p_lfp = p_lfp.reindex(
                    index=hemi_dates_to_plot, columns=range(len(time_bins))
                )
                z_lfp = p_lfp.values
                valid_lfp = lfp_arr[lfp_m]

                if sync_lfp_colorscale and global_zmax_lfp is not None:
                    zmin_lfp = 0.0
                    zmax_lfp = global_zmax_lfp
                elif "98%" in contrast_choice:
                    zmin_lfp = 0.0
                    zmax_lfp = float(np.percentile(valid_lfp, 98))
                elif "95%" in contrast_choice:
                    zmin_lfp = 0.0
                    zmax_lfp = float(np.percentile(valid_lfp, 95))
                else:
                    zmin_lfp = 0.0
                    zmax_lfp = float(np.max(valid_lfp))

                fig.add_trace(
                    go.Heatmap(
                        z=z_lfp,
                        x=time_labels,
                        y=hemi_dates_to_plot,
                        colorscale=cmap_lfp,
                        zmin=zmin_lfp,
                        zmax=zmax_lfp,
                        hoverongaps=False,
                        colorbar=dict(
                            title=dict(
                                text="LFP<br>(a.u.)", font=dict(size=9.5)
                            ),
                            len=0.86 if n_rows == 1 else 0.40,
                            x=0.425,
                            xanchor="left",
                            xpad=3,
                            ypad=2,
                            y=0.50
                            if n_rows == 1
                            else (0.77 if row_num == 1 else 0.22),
                            thickness=10,
                            tickfont=dict(size=9.5),
                        ),
                        hovertemplate=(
                            "<b>"
                            f"{hemi_name}"
                            " LFP</b><br>Date: %{y}<br>Time: %{x}<br>Power: "
                            "%{z:.2f} a.u.<extra></extra>"
                        ),
                        showscale=True,
                    ),
                    row=row_num,
                    col=1,
                )

            # ── 2. Paired Stimulation Amplitude Heatmap (Col 2) ──
            if has_rows_amp:
                df_amp = pd.DataFrame(
                    {
                        "date": date_arr[amp_m],
                        "bin_idx": bin_idx_arr[amp_m],
                        "val": amp_arr[amp_m],
                    }
                )
                p_amp = df_amp.pivot_table(
                    index="date",
                    columns="bin_idx",
                    values="val",
                    aggfunc="mean",
                )
                p_amp = p_amp.reindex(
                    index=hemi_dates_to_plot, columns=range(len(time_bins))
                )
                z_amp = p_amp.values
                valid_amps = amp_arr[amp_m]
                zmax_amp = float(np.max(valid_amps)) * 1.05

                fig.add_trace(
                    go.Heatmap(
                        z=z_amp,
                        x=time_labels,
                        y=hemi_dates_to_plot,
                        colorscale="Blues",
                        zmin=0.0,
                        zmax=zmax_amp,
                        hoverongaps=False,
                        colorbar=dict(
                            title=dict(
                                text="Stim<br>(mA)", font=dict(size=9.5)
                            ),
                            len=0.86 if n_rows == 1 else 0.40,
                            x=1.01,
                            xanchor="left",
                            xpad=3,
                            ypad=2,
                            y=0.50
                            if n_rows == 1
                            else (0.77 if row_num == 1 else 0.22),
                            thickness=10,
                            tickfont=dict(size=9.5),
                        ),
                        hovertemplate=(
                            "<b>"
                            f"{hemi_name}"
                            " Stim</b><br>Date: %{y}<br>Time: %{x}<br>Current: "
                            "%{z:.3f} mA<extra></extra>"
                        ),
                        showscale=True,
                    ),
                    row=row_num,
                    col=2,
                )

            fig.update_yaxes(
                title_text="Calendar Date",
                autorange="reversed",
                type=y_axis_type,
                **row_y_tick_kwargs,
                row=row_num,
                col=1,
            )
            fig.update_yaxes(
                autorange="reversed",
                type=y_axis_type,
                **row_y_tick_kwargs,
                row=row_num,
                col=2,
            )

        for c in [1, 2]:
            fig.update_xaxes(
                title_text="Hour of Day (Local Time)",
                tickangle=45,
                dtick=max(1, int(4 / bin_hours)),
                row=n_rows,
                col=c,
            )

        if med_schedule_items and len(time_labels) > 0:
            for m_it in med_schedule_items:
                m_bin = min(
                    len(time_labels) - 1,
                    max(0, int((m_it["hour_float"] * 60.0) // bin_minutes_int)),
                )
                m_x_lbl = time_labels[m_bin]
                for r_v in range(1, n_rows + 1):
                    for c_v in (1, 2):
                        fig.add_vline(
                            x=m_x_lbl,
                            line_width=1.4,
                            line_dash="dash",
                            line_color="rgba(245, 158, 11, 0.92)",
                            row=r_v,
                            col=c_v,
                        )

        for ann in fig.layout.annotations:
            ann.font = dict(size=12.5, color="#1e293b")

        n_dates = len(dates_to_plot)
        calc_height = max(520, min(1400, n_dates * 16 * n_rows + 160))
        fig.update_layout(
            title=dict(text=" ", font=dict(size=1)),
            height=calc_height,
            margin=dict(t=68, b=64, l=78, r=70),
        )
        try:
            self._render_and_capture_plotly(
                fig,
                width="stretch",
                key=f"{key}_chart_{y_axis_type}",
                config=PLOTLY_CONFIG,
            )
        finally:
            act_banner.empty()

        if sessions and len(sessions) > 1:
            with st.expander(
                (
                    ":material/info: Clinical Recording Episodes & Outpatient "
                    "Gap Breakdown"
                ),
                expanded=False,
            ):
                st.markdown(
                    (
                        "Chronological breakdown of identified hospital visits "
                        "/ recording episodes and the outpatient pauses "
                        "between them:"
                    )
                )
                table_rows = []
                for i, s in enumerate(sessions):
                    s_idx = s.get("index", i + 1)
                    s_st = pd.to_datetime(s.get("start")).strftime("%Y-%m-%d")
                    s_en = pd.to_datetime(s.get("end")).strftime("%Y-%m-%d")
                    s_dur = round(s.get("duration_days", 0), 1)
                    gap_text = "— (Latest Session)"
                    if i < len(sessions) - 1:
                        next_s = sessions[i + 1]
                        next_start = pd.to_datetime(next_s["start"]).strftime(
                            "%Y-%m-%d"
                        )
                        diff_days = (
                            pd.to_datetime(next_start) - pd.to_datetime(s_en)
                        ).days
                        gap_text = f"{diff_days} days ({s_en} → {next_start})"
                    table_rows.append(
                        {
                            "Episode": f"Episode {s_idx}",
                            "Start Date": s_st,
                            "End Date": s_en,
                            "Recorded Duration": f"{s_dur} days",
                            "Outpatient Gap to Next Visit": gap_text,
                        }
                    )
                self.display_readonly_dataframe(
                    pd.DataFrame(table_rows), key=f"{key}_episode_summary"
                )

        if show_diurnal_curve:
            d_hdr_col, d_stat_col = st.columns(
                [8.2, 3.8], vertical_alignment="center"
            )
            with d_stat_col:
                with self._popover_or_expander(
                    ":material/tune: Profile Metric"
                ):
                    diurnal_stat_mode = st.radio(
                        "24h Profile Aggregation Metric",
                        options=[
                            "Median ± IQR (Robust to Artifact Spikes)",
                            "Mean ± 1 SD (Parametric Spread)",
                            "Mean ± 1 SEM (Standard Error)",
                        ],
                        index=0,
                        key=f"{key}_diurnal_stat_mode",
                        help=(
                            "Samples are aligned across days by snapping "
                            "each timestamp's local time-of-day (integer "
                            "minutes // bin_minutes) into fixed circadian "
                            "bins (144 bins at 10-min resolution). Median "
                            "± IQR (25th–75th percentile) is robust to "
                            "unblanked movement/ECG artifact spikes, "
                            "whereas Mean ± SD / SEM shows parametric "
                            "spread."
                        ),
                    )
            is_mean_sd = "Mean ± 1 SD" in str(diurnal_stat_mode)
            is_mean_sem = "Mean ± 1 SEM" in str(diurnal_stat_mode)
            center_lbl = "Mean" if (is_mean_sd or is_mean_sem) else "Median"
            band_lbl = (
                "± 1 SD"
                if is_mean_sd
                else ("± 1 SEM" if is_mean_sem else "± IQR (25–75%)")
            )
            with d_hdr_col:
                st.markdown(
                    (
                        "###### :material/trending_up: Average 24-Hour Daily "
                        "LFP & Stimulation Profile &nbsp; :gray-badge["
                        f"{center_lbl}"
                        " "
                        f"{band_lbl}"
                        "]"
                    )
                )

            circ_summary = DataProcessor.prepare_circadian_actigraphy_heatmap(
                plotting_data,
                bin_minutes=bin_minutes_int,
                allowed_dates=dates_to_plot,
            )
            circ_hemis = circ_summary.get("hemispheres") or {}
            dn_badges = []
            for h in hemis:
                hemi_name = h.get("Hemisphere", "").capitalize()
                hemi_circ = circ_hemis.get(hemi_name) or {}
                day_med = hemi_circ.get("day_median")
                night_med = hemi_circ.get("night_median")
                pct_delta = hemi_circ.get("pct_delta")
                if (
                    day_med is not None
                    and night_med is not None
                    and pct_delta is not None
                ):
                    dn_badges.append(
                        f"**{hemi_name}**: Day (`08:00–20:00`) "
                        f"`{float(day_med):.1f}` vs. Night (`00:00–06:00`) "
                        f"`{float(night_med):.1f} a.u.` "
                        f"(`{float(pct_delta):+.1f}%` Δ)"
                    )
            if dn_badges:
                st.caption(
                    (
                        ":material/bedtime: **Circadian Day/Night LFP "
                        "Modulation:** "
                    )
                    + " · ".join(tr_text(badge) for badge in dn_badges)
                )

            fig_diurnal = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=[
                    f"<b>24h {center_lbl} LFP Trend (a.u.)</b>",
                    f"<b>24h {center_lbl} Stimulation Trend (mA)</b>",
                ],
                horizontal_spacing=0.10,
            )

            if is_colorblind_safe_active():
                color_map = {
                    "Left": ("#0072B2", "rgba(0, 114, 178, 0.18)"),
                    "Right": ("#D55E00", "rgba(213, 94, 0, 0.18)"),
                }
            else:
                color_map = {
                    "Left": ("#0B57D0", "rgba(11, 87, 208, 0.18)"),
                    "Right": ("#BE123C", "rgba(190, 18, 60, 0.18)"),
                }
            default_color = ("#00796B", "rgba(0, 121, 107, 0.18)")

            def _agg_diurnal_series(df_in: pd.DataFrame, n_bins: int):
                grouped = df_in.groupby("bin_idx")["val"]
                idx_range = range(n_bins)
                if is_mean_sd or is_mean_sem:
                    center = grouped.mean().reindex(idx_range).values
                    sd_vals = (
                        grouped.std(ddof=1)
                        .fillna(0.0)
                        .reindex(idx_range)
                        .fillna(0.0)
                        .values
                    )
                    if is_mean_sem:
                        cnts = np.maximum(
                            1.0,
                            grouped.count()
                            .reindex(idx_range)
                            .fillna(1.0)
                            .values,
                        )
                        spread = sd_vals / np.sqrt(cnts)
                    else:
                        spread = sd_vals
                    lo = np.maximum(0.0, center - spread)
                    hi = center + spread
                else:
                    center = grouped.median().reindex(idx_range).values
                    lo = grouped.quantile(0.25).reindex(idx_range).values
                    hi = grouped.quantile(0.75).reindex(idx_range).values
                return center, lo, hi

            for r_idx, h in enumerate(hemis):
                hemi_name = h.get("Hemisphere", "").capitalize()
                line_color, fill_color = color_map.get(hemi_name, default_color)
                (
                    date_arr,
                    min_of_day_arr,
                    lfp_arr,
                    amp_arr,
                    valid_lfp,
                    valid_amp,
                ) = hemi_parsed.get(
                    r_idx,
                    (
                        np.array([]),
                        np.array([], dtype=np.int64),
                        np.array([]),
                        np.array([]),
                        np.array([], dtype=bool),
                        np.array([], dtype=bool),
                    ),
                )
                in_dates_mask = hemi_in_dates.get(
                    r_idx, np.array([], dtype=bool)
                )
                bin_idx_arr = (
                    np.clip(
                        (min_of_day_arr // bin_minutes_int).astype(int),
                        0,
                        len(time_bins) - 1,
                    )
                    if len(min_of_day_arr) > 0
                    else np.array([], dtype=int)
                )
                lfp_m = valid_lfp & in_dates_mask
                amp_m = valid_amp & in_dates_mask

                # LFP diurnal waveform (Col 1)
                if np.any(lfp_m):
                    df_d = pd.DataFrame(
                        {"bin_idx": bin_idx_arr[lfp_m], "val": lfp_arr[lfp_m]}
                    )
                    c_lfp, lo_lfp, hi_lfp = _agg_diurnal_series(
                        df_d, len(time_bins)
                    )

                    self._add_segmented_toself_band(
                        fig_diurnal,
                        time_labels,
                        hi_lfp,
                        lo_lfp,
                        fillcolor=fill_color,
                        name=f"{hemi_name} LFP {band_lbl}",
                        showlegend=False,
                        row=1,
                        col=1,
                    )

                    fig_diurnal.add_trace(
                        go.Scatter(
                            x=time_labels,
                            y=c_lfp,
                            mode="lines+markers",
                            connectgaps=False,
                            name=f"{hemi_name} LFP {center_lbl}",
                            line=dict(color=line_color, width=2.5),
                            marker=dict(size=3),
                            hovertemplate=(
                                "<b>"
                                f"{hemi_name}"
                                " LFP</b><br>Time: %{x}<br>"
                                f"{center_lbl}"
                                ": %{y:.2f} a.u.<extra></extra>"
                            ),
                        ),
                        row=1,
                        col=1,
                    )

                # Amplitude diurnal waveform (Col 2)
                if np.any(amp_m):
                    df_da = pd.DataFrame(
                        {"bin_idx": bin_idx_arr[amp_m], "val": amp_arr[amp_m]}
                    )
                    c_amp, lo_amp, hi_amp = _agg_diurnal_series(
                        df_da, len(time_bins)
                    )

                    self._add_segmented_toself_band(
                        fig_diurnal,
                        time_labels,
                        hi_amp,
                        lo_amp,
                        fillcolor=fill_color,
                        name=f"{hemi_name} Stim {band_lbl}",
                        showlegend=False,
                        row=1,
                        col=2,
                    )

                    fig_diurnal.add_trace(
                        go.Scatter(
                            x=time_labels,
                            y=c_amp,
                            mode="lines+markers",
                            connectgaps=False,
                            name=f"{hemi_name} Stim {center_lbl}",
                            line=dict(color=line_color, width=2.5, dash="dash"),
                            marker=dict(size=3),
                            hovertemplate=(
                                "<b>"
                                f"{hemi_name}"
                                " Stim</b><br>Time: %{x}<br>"
                                f"{center_lbl}"
                                ": %{y:.3f} mA<extra></extra>"
                            ),
                        ),
                        row=1,
                        col=2,
                    )

            fig_diurnal.update_xaxes(
                title_text="Hour of Day (Local Time)",
                tickangle=45,
                dtick=max(1, int(4 / bin_hours)),
            )
            fig_diurnal.update_yaxes(
                title_text="LFP Power (a.u.)", row=1, col=1
            )
            fig_diurnal.update_yaxes(
                title_text="Stimulation Amplitude (mA)", row=1, col=2
            )
            if med_schedule_items and len(time_labels) > 0:
                for m_it in med_schedule_items:
                    m_bin = min(
                        len(time_labels) - 1,
                        max(
                            0,
                            int((m_it["hour_float"] * 60.0) // bin_minutes_int),
                        ),
                    )
                    m_x_lbl = time_labels[m_bin]
                    for c_v in (1, 2):
                        fig_diurnal.add_vline(
                            x=m_x_lbl,
                            line_width=1.5,
                            line_dash="dash",
                            line_color="#d97706",
                            row=1,
                            col=c_v,
                        )
                    fig_diurnal.add_annotation(
                        x=m_x_lbl,
                        y=0.98,
                        xref="x",
                        yref="y domain",
                        text=f"Rx {m_it['label']}",
                        showarrow=False,
                        yanchor="top",
                        bgcolor="rgba(255, 251, 235, 0.88)",
                        bordercolor="rgba(217, 119, 6, 0.35)",
                        borderwidth=1,
                        borderpad=2,
                        font=dict(size=10, color="#b45309"),
                    )
            fig_diurnal.update_layout(
                height=350,
                margin=dict(t=40, b=50, l=75, r=40),
                hovermode="x unified",
            )
            self._render_and_capture_plotly(
                fig_diurnal,
                width="stretch",
                key=key + "_diurnal_chart",
                config=PLOTLY_CONFIG,
            )

    @staticmethod
    def extract_recording_sessions(
        plotting_data, gap_threshold_hours=24.0, min_points=2
    ):
        """

        Extract contiguous recording sessions / clinical visit blocks separated
        by gaps larger than gap_threshold_hours.
        Defaults to 24.0 hours (1 day) so that intra-day stimulation shutoffs
        (e.g. 4-12 hours during recharge, sleep,
        or clinic programming) do not artificially fragment a continuous
        recording epoch, while true inter-visit gaps
        (days to weeks between clinical follow-ups, aligning with Percept's
        35-60 day buffer) are cleanly isolated.
        Filters out artificial gap-bridge sentinels (where LFP and Amplitude are
        None) and stray single-point artifacts.

        """
        all_dts = []
        for d in plotting_data:
            dts = d.get("DateTime", [])
            lfps = d.get("LFP", [])
            amps = d.get("Amplitude", [])
            for dt, lfp, amp in zip(dts, lfps, amps):
                # Must have actual recorded data; ignore gap-bridge sentinels
                # where LFP and Amplitude are None
                if dt is not None and (lfp is not None or amp is not None):
                    all_dts.append(
                        dt if not isinstance(dt, str) else pd.to_datetime(dt)
                    )
        valid_dts = sorted(set(all_dts))
        if not valid_dts:
            return []

        sessions = []
        cur_start = valid_dts[0]
        cur_end = valid_dts[0]
        cnt = 1
        gap_delta = timedelta(hours=gap_threshold_hours)

        for i in range(1, len(valid_dts)):
            dt = valid_dts[i]
            if (dt - valid_dts[i - 1]) > gap_delta:
                dur_days = (cur_end - cur_start).total_seconds() / 86400.0
                if cnt >= min_points:
                    sessions.append(
                        {
                            "index": len(sessions) + 1,
                            "start": cur_start,
                            "end": cur_end,
                            "duration_days": dur_days,
                            "points": cnt,
                        }
                    )
                cur_start = dt
                cur_end = dt
                cnt = 1
            else:
                cur_end = dt
                cnt += 1

        dur_days = (cur_end - cur_start).total_seconds() / 86400.0
        if cnt >= min_points:
            sessions.append(
                {
                    "index": len(sessions) + 1,
                    "start": cur_start,
                    "end": cur_end,
                    "duration_days": dur_days,
                    "points": cnt,
                }
            )

        # Fallback if all data points were grouped into < min_points (e.g.
        # single-sample testing file)
        if not sessions and valid_dts:
            sessions.append(
                {
                    "index": 1,
                    "start": valid_dts[0],
                    "end": valid_dts[-1],
                    "duration_days": (
                        valid_dts[-1] - valid_dts[0]
                    ).total_seconds()
                    / 86400.0,
                    "points": len(valid_dts),
                }
            )
        return sessions

    @staticmethod
    def _amp_axis_params_from_values(presented_amps: list[float]) -> dict:
        """Build dynamic [min, max] mA Y-axis unless 0.0 mA is present."""
        if not presented_amps:
            return dict(zeroline=True, rangemode="tozero")

        has_zero = any(a == 0.0 for a in presented_amps)
        min_amp = min(presented_amps)
        max_amp = max(presented_amps)

        if has_zero:
            pad = max(0.2, max_amp * 0.1)
            return dict(
                zeroline=True,
                zerolinecolor="rgba(0,0,0,0.15)",
                rangemode="tozero",
                range=[0.0, round(max_amp + pad, 2)],
            )

        span = max_amp - min_amp
        if span == 0.0:
            y_min = max(0.0, round(min_amp - 0.5, 2))
            y_max = round(max_amp + 0.5, 2)
        else:
            pad = max(0.1, span * 0.15)
            y_min = max(0.0, round(min_amp - pad, 2))
            y_max = round(max_amp + pad, 2)
        return dict(
            zeroline=False,
            rangemode="normal",
            range=[y_min, y_max],
        )

    @staticmethod
    def _compute_amp_axis_params(hemi_data, x_range=None):
        """
        Compute dynamic amplitude Y-axis scaling for the presented time window.
        If no 0.0 mA is present in the presented window, frames tightly around
        actual therapeutic amplitude values (15% headroom, zeroline=False).
        If 0.0 mA is present (stimulation off), includes 0 baseline with
        zeroline=True.
        """
        if not hemi_data:
            return dict(zeroline=True, rangemode="tozero")

        amps = hemi_data.get("Amplitude", [])
        dts = hemi_data.get("DateTime", [])

        presented_amps = []
        if x_range is not None:
            try:
                x_start = pd.to_datetime(x_range[0], utc=True)
                x_end = pd.to_datetime(x_range[1], utc=True)
                for dt, a in zip(dts, amps):
                    if (
                        dt is not None
                        and a is not None
                        and not (isinstance(a, float) and np.isnan(a))
                    ):
                        pdt = (
                            dt
                            if hasattr(dt, "tzinfo") and dt.tzinfo is not None
                            else pd.to_datetime(dt, utc=True)
                        )
                        if x_start <= pdt <= x_end:
                            presented_amps.append(float(a))
            except (TypeError, ValueError, KeyError, OverflowError):
                presented_amps = [
                    float(a)
                    for a in amps
                    if a is not None
                    and not (isinstance(a, float) and np.isnan(a))
                ]
        else:
            presented_amps = [
                float(a)
                for a in amps
                if a is not None and not (isinstance(a, float) and np.isnan(a))
            ]

        if not presented_amps:
            presented_amps = [
                float(a)
                for a in amps
                if a is not None and not (isinstance(a, float) and np.isnan(a))
            ]

        return TimelineViewMixin._amp_axis_params_from_values(presented_amps)

    @staticmethod
    def _compute_combined_amp_axis_params(plotting_data, x_range=None):
        all_presented = []
        for h in plotting_data:
            amps = h.get("Amplitude", [])
            dts = h.get("DateTime", [])
            if x_range is not None:
                try:
                    x_start = pd.to_datetime(x_range[0], utc=True)
                    x_end = pd.to_datetime(x_range[1], utc=True)
                    for dt, a in zip(dts, amps):
                        if (
                            dt is not None
                            and a is not None
                            and not (isinstance(a, float) and np.isnan(a))
                        ):
                            pdt = (
                                dt
                                if hasattr(dt, "tzinfo")
                                and dt.tzinfo is not None
                                else pd.to_datetime(dt, utc=True)
                            )
                            if x_start <= pdt <= x_end:
                                all_presented.append(float(a))
                except (TypeError, ValueError, KeyError, OverflowError):
                    all_presented.extend(
                        [
                            float(a)
                            for a in amps
                            if a is not None
                            and not (isinstance(a, float) and np.isnan(a))
                        ]
                    )
            else:
                all_presented.extend(
                    [
                        float(a)
                        for a in amps
                        if a is not None
                        and not (isinstance(a, float) and np.isnan(a))
                    ]
                )

        if not all_presented:
            all_presented = [
                float(a)
                for h in plotting_data
                for a in h.get("Amplitude", [])
                if a is not None and not (isinstance(a, float) and np.isnan(a))
            ]

        return TimelineViewMixin._amp_axis_params_from_values(all_presented)

    @staticmethod
    def _extract_window_lfp_values(
        hemi_data, x_range=None, show_thresholds=True
    ):
        """

        Extract valid numeric LFP values (plus STD envelope and active threshold
        values if enabled)
        for a single hemisphere within the given x_range window (or across all
        data if x_range is None).

        """
        if not hemi_data:
            return []

        lfps = hemi_data.get("LFP", [])
        stds = hemi_data.get("LFP_STD", [])
        dts = hemi_data.get("DateTime", [])
        has_std = bool(stds) and len(stds) == len(lfps)

        vals = []
        if x_range is not None:
            try:
                x_start = pd.to_datetime(x_range[0], utc=True)
                x_end = pd.to_datetime(x_range[1], utc=True)
                for idx, (dt, v) in enumerate(zip(dts, lfps)):
                    if (
                        dt is not None
                        and v is not None
                        and not (isinstance(v, float) and np.isnan(v))
                    ):
                        pdt = (
                            dt
                            if hasattr(dt, "tzinfo") and dt.tzinfo is not None
                            else pd.to_datetime(dt, utc=True)
                        )
                        if x_start <= pdt <= x_end:
                            fv = float(v)
                            vals.append(fv)
                            if has_std:
                                sv = stds[idx]
                                if sv is not None and not (
                                    isinstance(sv, float) and np.isnan(sv)
                                ):
                                    vals.append(fv + float(sv))
                                    vals.append(fv - float(sv))
                if show_thresholds:
                    for tx_key, ty_key in (
                        ("UpperLfpThresholdX", "UpperLfpThresholdY"),
                        ("LowerLfpThresholdX", "LowerLfpThresholdY"),
                    ):
                        txs = hemi_data.get(tx_key, [])
                        tys = hemi_data.get(ty_key, [])
                        for dt, tv in zip(txs, tys):
                            if (
                                dt is not None
                                and tv is not None
                                and not (isinstance(tv, float) and np.isnan(tv))
                            ):
                                pdt = (
                                    dt
                                    if hasattr(dt, "tzinfo")
                                    and dt.tzinfo is not None
                                    else pd.to_datetime(dt, utc=True)
                                )
                                if x_start <= pdt <= x_end:
                                    vals.append(float(tv))
            except (TypeError, ValueError, KeyError, OverflowError):
                vals = [
                    float(v)
                    for v in lfps
                    if v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                ]
        else:
            for idx, v in enumerate(lfps):
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    fv = float(v)
                    vals.append(fv)
                    if has_std:
                        sv = stds[idx]
                        if sv is not None and not (
                            isinstance(sv, float) and np.isnan(sv)
                        ):
                            vals.append(fv + float(sv))
                            vals.append(fv - float(sv))
            if show_thresholds:
                for ty_key in ("UpperLfpThresholdY", "LowerLfpThresholdY"):
                    for tv in hemi_data.get(ty_key, []):
                        if tv is not None and not (
                            isinstance(tv, float) and np.isnan(tv)
                        ):
                            vals.append(float(tv))
        return vals

    @classmethod
    def _compute_lfp_axis_params(
        cls, hemi_data, x_range=None, show_thresholds=True
    ):
        """

        Compute dynamic LFP Y-axis scaling for the currently presented time
        window / episode.
        When x_range is None (Full Timeline), returns autorange=True so the plot
        upper limit
        aligns with the highest value of the full recording.
        When a specific x_range window (e.g. 1 Day, 2 Weeks, or an Episode) is
        selected,
        frames the Y-axis around the actual LFP & threshold points inside that
        visible window.

        """
        if x_range is None or not hemi_data:
            return dict(autorange=True, range=None)

        vals = cls._extract_window_lfp_values(
            hemi_data, x_range=x_range, show_thresholds=show_thresholds
        )
        if not vals:
            return dict(autorange=True, range=None)

        min_v = min(vals)
        max_v = max(vals)
        span = max_v - min_v
        if span <= 0:
            pad = max(1.0, abs(max_v) * 0.1)
            y_min = min(0.0, min_v - pad) if min_v >= 0 else (min_v - pad)
            y_max = max_v + pad
        else:
            top_pad = span * 0.08
            bot_base = (
                min(0.0, min_v)
                if (min_v >= 0 and min_v <= max_v * 0.25)
                else min_v
            )
            bot_pad = (max_v - bot_base) * 0.05
            y_min = bot_base - bot_pad
            y_max = max_v + top_pad
        return dict(autorange=False, range=[y_min, y_max])

    @classmethod
    def _compute_combined_lfp_axis_params(
        cls, plotting_data, x_range=None, show_thresholds=True
    ):
        if x_range is None or not plotting_data:
            return dict(autorange=True, range=None)

        vals = []
        for h in plotting_data:
            vals.extend(
                cls._extract_window_lfp_values(
                    h, x_range=x_range, show_thresholds=show_thresholds
                )
            )
        if not vals:
            return dict(autorange=True, range=None)

        min_v = min(vals)
        max_v = max(vals)
        span = max_v - min_v
        if span <= 0:
            pad = max(1.0, abs(max_v) * 0.1)
            y_min = min(0.0, min_v - pad) if min_v >= 0 else (min_v - pad)
            y_max = max_v + pad
        else:
            top_pad = span * 0.08
            bot_base = (
                min(0.0, min_v)
                if (min_v >= 0 and min_v <= max_v * 0.25)
                else min_v
            )
            bot_pad = (max_v - bot_base) * 0.05
            y_min = bot_base - bot_pad
            y_max = max_v + top_pad
        return dict(autorange=False, range=[y_min, y_max])

    def display_timeline_navigation_controls(
        self,
        plotting_data,
        key: str = "timeline_nav",
        scope_col=None,
        win_col=None,
        show_rangeslider_override=None,
    ):
        """

        Display interactive navigation controls for dense longitudinal data:
        1. Unified Scope / Recording Episode selector (Full Timeline, individual
           Episodes, or Compare Two Episodes Side-by-Side)
        2. Quick zoom preset time window (1d, 3d, 1w, 2w, 1m, All)
        3. Overview rangeslider toggle (when not provided via toolbar popover)

        Returns:
            TimelineNavResult (dict-like with tuple-unpacking compatibility):
              - In single mode: {"mode": "single", "x_range": (...),
                "show_rangeslider": bool}
              - In compare mode: {"mode": "compare", "session_a": {...},
                "session_b": {...}, "sync_y": bool}

        """

        gap_h = float(st.session_state.get("cfg_episode_gap_hours", 24.0))
        sessions = self.extract_recording_sessions(
            plotting_data, gap_threshold_hours=gap_h
        )

        if not sessions:
            return TimelineNavResult(
                mode="single", x_range=None, show_rangeslider=False
            )

        min_dt = sessions[0]["start"]
        max_dt = sessions[-1]["end"]
        can_compare = len(sessions) >= 2
        compare_option_label = "Compare Two Episodes Side-by-Side"

        session_options = ["Full Timeline (All Sessions)"]
        session_map = {}
        for s in sessions:
            s_str = (
                s["start"].strftime("%Y-%m-%d %H:%M")
                if hasattr(s["start"], "strftime")
                else str(s["start"])
            )
            e_str = (
                s["end"].strftime("%Y-%m-%d %H:%M")
                if hasattr(s["end"], "strftime")
                else str(s["end"])
            )
            days_str = (
                f"{s['duration_days']:.1f}d"
                if s["duration_days"] >= 1.0
                else f"{s['duration_days'] * 24:.0f}h"
            )
            lbl = (
                "Episode "
                f"{s['index']}"
                ": "
                f"{s_str.split(' ')[0]}"
                " → "
                f"{e_str.split(' ')[0]}"
                " ("
                f"{days_str}"
                ", "
                f"{s['points']:,}"
                " pts)"
            )
            session_options.append(lbl)
            session_map[lbl] = s

        if can_compare:
            session_options.append(compare_option_label)
            # Backward compatibility for snapshots saved with legacy _view_mode
            # == "Side-by-Side Episode Comparison"
            if (
                st.session_state.get(key + "_view_mode")
                == "Side-by-Side Episode Comparison"
                and st.session_state.get(key + "_session_jump")
                not in session_options
            ):
                st.session_state[key + "_session_jump"] = compare_option_label

        if scope_col is not None and win_col is not None:
            c1, c2, c3 = scope_col, win_col, None
        elif show_rangeslider_override is not None:
            c1, c2 = st.columns([6, 4], vertical_alignment="bottom")
            c3 = None
        else:
            c1, c2, c3 = st.columns([5, 3, 3], vertical_alignment="bottom")

        with c1:
            selected_sess_label = st.selectbox(
                ":material/location_on: Scope / Recording Episode",
                session_options,
                index=0,
                key=key + "_session_jump",
                help=(
                    "Select the full stitched timeline, jump directly to a "
                    "specific clinic visit / episode, or compare two episodes "
                    "side-by-side."
                ),
            )

        is_compare_mode = can_compare and (
            selected_sess_label == compare_option_label
        )
        st.session_state[key + "_view_mode"] = (
            "Side-by-Side Episode Comparison"
            if is_compare_mode
            else "Single Episode / Full Timeline"
        )

        with c2:
            zoom_options = [
                "Full Selected Span",
                "1 Day",
                "3 Days",
                "1 Week",
                "2 Weeks",
                "1 Month",
            ]
            selected_zoom = st.selectbox(
                ":material/search: Time Window",
                zoom_options,
                index=0,
                key=key + "_zoom_window",
                disabled=is_compare_mode,
                help=(
                    "Quickly zoom to a standard clinical time window anchored "
                    "to the end of the selected scope."
                ),
            )

        if show_rangeslider_override is not None:
            show_rangeslider = bool(show_rangeslider_override)
        elif c3 is not None:
            with c3:
                show_rangeslider = st.checkbox(
                    "Timeline scrubber",
                    value=True,
                    key=key + "_rangeslider_toggle",
                    help=(
                        "Display an interactive mini overview scrubber track "
                        "at the bottom of the chart."
                    ),
                )
        else:
            show_rangeslider = bool(
                st.session_state.get(key + "_rangeslider_toggle", True)
            )

        # ── If Comparison Mode Selected ──
        if is_compare_mode:
            comp_opts = [
                lbl
                for lbl in session_options
                if lbl
                not in ("Full Timeline (All Sessions)", compare_option_label)
            ]
            c_a, c_b, c_opt = st.columns([5, 5, 2], vertical_alignment="bottom")
            with c_a:
                sess_a_lbl = st.selectbox(
                    ":material/looks_one: Episode A (Reference)",
                    comp_opts,
                    index=0,
                    key=key + "_comp_a",
                    help="First clinical monitoring episode to compare.",
                )
            with c_b:
                sess_b_lbl = st.selectbox(
                    ":material/looks_two: Episode B (Comparison)",
                    comp_opts,
                    index=min(1, len(comp_opts) - 1),
                    key=key + "_comp_b",
                    help="Second clinical monitoring episode to compare.",
                )
            with c_opt:
                sync_y = st.checkbox(
                    "Sync Y-axes",
                    value=True,
                    key=key + "_comp_sync_y",
                    help=(
                        "Synchronize LFP (a.u.) and Amplitude (mA) vertical "
                        "scales between Episode A and Episode B."
                    ),
                )
            return TimelineNavResult(
                mode="compare",
                session_a=session_map[sess_a_lbl],
                session_b=session_map[sess_b_lbl],
                sync_y=sync_y,
                x_range=None,
                show_rangeslider=False,
            )

        # Determine x-axis range based on user selections
        if selected_sess_label in session_map:
            chosen = session_map[selected_sess_label]
            target_start = chosen["start"]
            target_end = chosen["end"]
            active_sessions = [chosen]
        else:
            target_start = min_dt
            target_end = max_dt
            active_sessions = sessions

        # Apply Quick Zoom if selected and smaller than current span
        if selected_zoom != "Full Selected Span":
            delta_map = {
                "1 Day": timedelta(days=1),
                "3 Days": timedelta(days=3),
                "1 Week": timedelta(days=7),
                "2 Weeks": timedelta(days=14),
                "1 Month": timedelta(days=30),
            }
            step_map = {
                "1 Day": timedelta(hours=6),
                "3 Days": timedelta(days=1),
                "1 Week": timedelta(days=1),
                "2 Weeks": timedelta(days=2),
                "1 Month": timedelta(days=3),
            }
            if selected_zoom in delta_map:
                zoom_delta = delta_map[selected_zoom]
                step_delta = step_map.get(selected_zoom, timedelta(days=1))

                # Build gap-skipping fixed-width window stops across active
                # recorded episodes
                window_stops = []
                stop_map = {}
                for s in active_sessions:
                    s_st = s["start"]
                    s_en = s["end"]
                    ep_idx = s.get("index", 1)
                    if (s_en - s_st) <= zoom_delta:
                        lbl = (
                            "Ep "
                            f"{ep_idx}"
                            ": "
                            f"{s_st.strftime('%Y-%m-%d %H:%M')}"
                            " → "
                            f"{s_en.strftime('%Y-%m-%d %H:%M')}"
                        )
                        if lbl not in stop_map:
                            window_stops.append(lbl)
                            stop_map[lbl] = (s_st, s_en)
                    else:
                        cur_st = s_st
                        while cur_st + zoom_delta < s_en:
                            cur_en = cur_st + zoom_delta
                            lbl = (
                                "Ep "
                                f"{ep_idx}"
                                ": "
                                f"{cur_st.strftime('%Y-%m-%d')}"
                                " → "
                                f"{cur_en.strftime('%Y-%m-%d')}"
                            )
                            if lbl not in stop_map:
                                window_stops.append(lbl)
                                stop_map[lbl] = (cur_st, cur_en)
                            cur_st = cur_st + step_delta
                        # Always include the final window anchored to the end of
                        # the episode
                        fin_st = s_en - zoom_delta
                        fin_lbl = (
                            "Ep "
                            f"{ep_idx}"
                            ": "
                            f"{fin_st.strftime('%Y-%m-%d')}"
                            " → "
                            f"{s_en.strftime('%Y-%m-%d')}"
                        )
                        if fin_lbl not in stop_map:
                            window_stops.append(fin_lbl)
                            stop_map[fin_lbl] = (fin_st, s_en)

                if len(window_stops) > 1:
                    slider_key = (
                        f"{key}"
                        "_win_pos_"
                        f"{selected_zoom}"
                        "_"
                        f"{selected_sess_label[:12]}"
                    )
                    if (
                        slider_key not in st.session_state
                        or st.session_state[slider_key] not in stop_map
                    ):
                        st.session_state[slider_key] = window_stops[-1]

                    curr_idx = window_stops.index(st.session_state[slider_key])
                    nav_cols = st.columns(
                        [1.3, 9.4, 1.3], vertical_alignment="center"
                    )
                    c_prev, c_slide, c_next = (
                        nav_cols[0],
                        nav_cols[1],
                        nav_cols[2],
                    )
                    with c_prev:
                        if st.button(
                            ":material/chevron_left: Prev",
                            key=f"{slider_key}_prev",
                            disabled=(curr_idx <= 0),
                            width="stretch",
                            help=(
                                "Step backward to previous recorded "
                                f"{selected_zoom}"
                                " window (skips unrecorded gaps)."
                            ),
                        ):
                            curr_idx = max(0, curr_idx - 1)
                            st.session_state[slider_key] = window_stops[
                                curr_idx
                            ]
                            st.rerun()
                    with c_next:
                        if st.button(
                            "Next :material/chevron_right:",
                            key=f"{slider_key}_next",
                            disabled=(curr_idx >= len(window_stops) - 1),
                            width="stretch",
                            help=(
                                "Step forward to next recorded "
                                f"{selected_zoom}"
                                " window (skips unrecorded gaps)."
                            ),
                        ):
                            curr_idx = min(len(window_stops) - 1, curr_idx + 1)
                            st.session_state[slider_key] = window_stops[
                                curr_idx
                            ]
                            st.rerun()
                    with c_slide:
                        chosen_stop = st.select_slider(
                            (
                                "Slide fixed "
                                f"{selected_zoom}"
                                " window across recorded episodes"
                            ),
                            options=window_stops,
                            key=slider_key,
                            help=(
                                "Single-thumb window position slider: slides "
                                "your fixed-width time window across recorded "
                                "data without ever accidentally resizing the "
                                "window or landing in empty multi-month gaps."
                            ),
                        )
                    target_start, target_end = stop_map.get(
                        chosen_stop,
                        (
                            max(target_start, target_end - zoom_delta),
                            target_end,
                        ),
                    )
                    # Hide the tiny multi-year Plotly rangeslider when the
                    # fixed-window stepper is active
                    show_rangeslider = False
                else:
                    # Anchor to the end of the selected span (most recent part
                    # of the session)
                    target_start = max(target_start, target_end - zoom_delta)

        # If user is viewing full timeline with full span, return None (Plotly
        # auto-range)
        if (
            selected_sess_label == "Full Timeline (All Sessions)"
            and selected_zoom == "Full Selected Span"
        ):
            return TimelineNavResult(
                mode="single", x_range=None, show_rangeslider=show_rangeslider
            )

        # Add a tiny 2% padding so border points are visible
        span_sec = (target_end - target_start).total_seconds()
        pad = timedelta(seconds=max(span_sec * 0.02, 300))  # at least 5 mins
        return TimelineNavResult(
            mode="single",
            x_range=(target_start - pad, target_end + pad),
            show_rangeslider=show_rangeslider,
        )

    def display_shared_comparison_legend(
        self,
        present_hemis=None,
        show_rolling_trend=True,
        show_thresholds=True,
        has_adaptive=False,
        smooth_window="24h",
        smooth_method="median",
    ):
        """

        Render a clean, unified horizontal shared legend banner across the top
        of side-by-side episode comparisons.

        """
        del smooth_method
        if not present_hemis:
            present_hemis = ["Left", "Right"]

        win_label = {
            "6h": "6h",
            "12h": "12h",
            "24h": "24h",
            "48h": "48h",
            "7d": "7d",
        }.get(smooth_window, smooth_window)

        cb_leg = is_colorblind_safe_active()
        up_leg_col = "#009E73" if cb_leg else "#047857"
        lo_leg_col = "#0F766E" if cb_leg else "#0D9488"
        ui_frags = load_html_fragments("templates/ui_components.html")
        legend_items = []
        for hemi in sorted(present_hemis):
            h_lower = hemi.lower()
            if h_lower == "left":
                lfp_color = (
                    "rgba(86, 180, 233, 0.55)"
                    if cb_leg
                    else "rgba(82, 109, 145, 0.58)"
                )
                smooth_color = "#0072B2" if cb_leg else "#0B57D0"
                amp_color = "#0284C7" if cb_leg else "#1A73E8"
            else:
                lfp_color = (
                    "rgba(213, 94, 0, 0.52)"
                    if cb_leg
                    else "rgba(176, 96, 116, 0.58)"
                )
                smooth_color = "#D55E00" if cb_leg else "#BE123C"
                amp_color = "#E69F00" if cb_leg else "#E11D48"

            legend_items.append(
                render_html_template(
                    ui_frags["tl_legend_swatch_item"],
                    swatch_color=lfp_color,
                    item_label=f"{hemi} LFP",
                )
            )
            if show_rolling_trend:
                legend_items.append(
                    render_html_template(
                        ui_frags["tl_legend_swatch_item"],
                        swatch_color=smooth_color,
                        item_label=f"{hemi} {win_label} Trend",
                    )
                )
            legend_items.append(
                render_html_template(
                    ui_frags["tl_legend_swatch_item"],
                    swatch_color=amp_color,
                    item_label=f"{hemi} Amplitude",
                )
            )

        if show_thresholds:
            legend_items.append(
                render_html_template(
                    ui_frags["tl_legend_line_item"],
                    stroke_color=up_leg_col,
                    dasharray="5,3",
                    item_label="Upper Threshold",
                )
            )
            legend_items.append(
                render_html_template(
                    ui_frags["tl_legend_line_item"],
                    stroke_color=lo_leg_col,
                    dasharray="2.5,2.5",
                    item_label="Lower Threshold",
                )
            )

        if has_adaptive:
            legend_items.append(ui_frags["tl_legend_adbs_item"])

        items_html = "".join(legend_items)
        legend_html = render_html_template(
            ui_frags["tl_legend_bar"], items_html=items_html
        )
        st.markdown(legend_html, unsafe_allow_html=True)

    @staticmethod
    def _is_finite_metric(val) -> bool:
        """Return True when val is a non-boolean finite numeric scalar."""
        if val is None or isinstance(val, bool):
            return False
        try:
            return bool(np.isfinite(float(val)))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _trace_yaxis_layout_key(trace_obj) -> str:
        """Map a Plotly trace yaxis reference ('y', 'y2', ...) to layout key."""
        yref = str(getattr(trace_obj, "yaxis", None) or "y").strip().lower()
        if yref in ("", "y", "y1"):
            return "yaxis"
        if yref.startswith("y") and yref[1:].isdigit():
            return f"yaxis{int(yref[1:])}"
        return "yaxis"

    @staticmethod
    def _trace_xaxis_layout_key(trace_obj) -> str:
        """Map a Plotly trace xaxis reference ('x', 'x2', ...) to layout key."""
        xref = str(getattr(trace_obj, "xaxis", None) or "x").strip().lower()
        if xref in ("", "x", "x1"):
            return "xaxis"
        if xref.startswith("x") and xref[1:].isdigit():
            return f"xaxis{int(xref[1:])}"
        return "xaxis"

    @classmethod
    def _extract_episode_figure_yaxis_specs(cls, fig: go.Figure) -> list[dict]:
        """Inspect a timeline episode figure's Y-axes and effective ranges."""
        axis_keys_set: set[str] = set()
        for k in fig.layout:
            if k == "yaxis" or (k.startswith("yaxis") and k[5:].isdigit()):
                axis_keys_set.add(k)
        for tr_obj in fig.data:
            axis_keys_set.add(cls._trace_yaxis_layout_key(tr_obj))
        if not axis_keys_set:
            axis_keys_set.add("yaxis")

        ordered_keys = sorted(
            axis_keys_set,
            key=lambda name: 1 if name == "yaxis" else int(name[5:]),
        )

        # Resolve shared X-axis window fallback if present on any xaxis
        shared_x_win = None
        for xk in fig.layout:
            if xk == "xaxis" or (xk.startswith("xaxis") and xk[5:].isdigit()):
                x_ax = getattr(fig.layout, xk, None)
                x_rng = getattr(x_ax, "range", None)
                if x_rng is not None and len(x_rng) == 2:
                    t0 = pd.to_datetime(x_rng[0], utc=True, errors="coerce")
                    t1 = pd.to_datetime(x_rng[1], utc=True, errors="coerce")
                    if pd.notna(t0) and pd.notna(t1):
                        shared_x_win = (min(t0, t1), max(t0, t1))
                        break

        specs: list[dict] = []
        for axis_key in ordered_keys:
            axis_obj = getattr(fig.layout, axis_key, None)
            bound = [
                tr_obj
                for tr_obj in fig.data
                if cls._trace_yaxis_layout_key(tr_obj) == axis_key
            ]
            title_txt = str(
                getattr(getattr(axis_obj, "title", None), "text", None) or ""
            ).lower()
            trace_names_lo = [
                str(getattr(tr_obj, "name", None) or "").lower()
                for tr_obj in bound
            ]
            if "amplitude" in title_txt or "(ma)" in title_txt:
                metric_kind = "amp"
            elif "lfp" in title_txt:
                metric_kind = "lfp"
            elif any("amplitude" in nm for nm in trace_names_lo):
                metric_kind = "amp"
            else:
                metric_kind = "lfp"

            has_left = any("left" in nm for nm in trace_names_lo)
            has_right = any("right" in nm for nm in trace_names_lo)
            if has_left and has_right:
                hemi_role = "combined"
            elif has_left:
                hemi_role = "left"
            elif has_right:
                hemi_role = "right"
            else:
                hemi_role = "unknown"

            eff_range: tuple[float, float] | None = None
            raw_rng = getattr(axis_obj, "range", None)
            if (
                raw_rng is not None
                and len(raw_rng) == 2
                and cls._is_finite_metric(raw_rng[0])
                and cls._is_finite_metric(raw_rng[1])
            ):
                r0 = float(raw_rng[0])
                r1 = float(raw_rng[1])
                eff_range = (min(r0, r1), max(r0, r1))
            else:
                y_vals: list[float] = []
                for tr_obj in bound:
                    ys_raw = getattr(tr_obj, "y", None)
                    if ys_raw is None or len(ys_raw) == 0:
                        continue
                    xs_raw = getattr(tr_obj, "x", None)
                    x_win = shared_x_win
                    xk_tr = cls._trace_xaxis_layout_key(tr_obj)
                    x_ax_tr = getattr(fig.layout, xk_tr, None)
                    xr_tr = getattr(x_ax_tr, "range", None)
                    if xr_tr is not None and len(xr_tr) == 2:
                        t0 = pd.to_datetime(xr_tr[0], utc=True, errors="coerce")
                        t1 = pd.to_datetime(xr_tr[1], utc=True, errors="coerce")
                        if pd.notna(t0) and pd.notna(t1):
                            x_win = (min(t0, t1), max(t0, t1))
                    if (
                        x_win is not None
                        and xs_raw is not None
                        and len(xs_raw) == len(ys_raw)
                    ):
                        xs_dt = pd.to_datetime(
                            pd.Series(xs_raw), utc=True, errors="coerce"
                        )
                        ys_num = pd.to_numeric(
                            pd.Series(ys_raw), errors="coerce"
                        )
                        in_win = (
                            (xs_dt >= x_win[0])
                            & (xs_dt <= x_win[1])
                            & ys_num.notna()
                        )
                        y_vals.extend(
                            float(v)
                            for v in ys_num[in_win].to_numpy()
                            if np.isfinite(float(v))
                        )
                    else:
                        ys_num = pd.to_numeric(
                            pd.Series(ys_raw), errors="coerce"
                        ).dropna()
                        y_vals.extend(
                            float(v)
                            for v in ys_num.to_numpy()
                            if np.isfinite(float(v))
                        )
                if y_vals:
                    if metric_kind == "amp":
                        amp_p = cls._amp_axis_params_from_values(y_vals)
                        arng = amp_p["range"]
                        eff_range = (float(arng[0]), float(arng[1]))
                    else:
                        min_v = min(y_vals)
                        max_v = max(y_vals)
                        span = max_v - min_v
                        if span <= 0:
                            pad = max(1.0, abs(max_v) * 0.1)
                            y_lo = (
                                min(0.0, min_v - pad)
                                if min_v >= 0
                                else (min_v - pad)
                            )
                            y_hi = max_v + pad
                        else:
                            top_pad = span * 0.08
                            bot_base = (
                                min(0.0, min_v)
                                if (min_v >= 0 and min_v <= max_v * 0.25)
                                else min_v
                            )
                            bot_pad = (max_v - bot_base) * 0.05
                            y_lo = bot_base - bot_pad
                            y_hi = max_v + top_pad
                        eff_range = (float(y_lo), float(y_hi))

            specs.append(
                {
                    "axis_key": axis_key,
                    "hemi_role": hemi_role,
                    "metric_kind": metric_kind,
                    "eff_range": eff_range,
                    "zeroline": bool(getattr(axis_obj, "zeroline", False)),
                }
            )
        return specs

    @classmethod
    def _synchronize_episode_figure_yaxes(
        cls, fig_a: go.Figure, fig_b: go.Figure
    ) -> None:
        """Apply shared [min, max] Y-axis scales across matched episode axes."""
        specs_a = cls._extract_episode_figure_yaxis_specs(fig_a)
        specs_b = cls._extract_episode_figure_yaxis_specs(fig_b)

        def _apply_group_sync(
            grp_a: list[dict], grp_b: list[dict], metric_kind: str
        ) -> None:
            ranges = [
                sp["eff_range"]
                for sp in (*grp_a, *grp_b)
                if sp["eff_range"] is not None
            ]
            if not ranges:
                return
            lo = min(r[0] for r in ranges)
            hi = max(r[1] for r in ranges)
            any_zeroline = any(sp["zeroline"] for sp in (*grp_a, *grp_b))
            update_kw: dict = {"range": [lo, hi], "autorange": False}
            if metric_kind == "amp" and lo <= 0.0 and any_zeroline:
                update_kw["zeroline"] = True
                update_kw["zerolinecolor"] = "rgba(0,0,0,0.15)"
                update_kw["rangemode"] = "tozero"
            for sp in grp_a:
                fig_a.layout[sp["axis_key"]].update(**update_kw)
            for sp in grp_b:
                fig_b.layout[sp["axis_key"]].update(**update_kw)

        by_role_a: dict[tuple[str, str], list[dict]] = defaultdict(list)
        by_role_b: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for sp in specs_a:
            if sp["hemi_role"] != "unknown":
                by_role_a[(sp["hemi_role"], sp["metric_kind"])].append(sp)
        for sp in specs_b:
            if sp["hemi_role"] != "unknown":
                by_role_b[(sp["hemi_role"], sp["metric_kind"])].append(sp)

        matched_a: set[str] = set()
        matched_b: set[str] = set()
        for role_key in sorted(set(by_role_a) & set(by_role_b)):
            ga = by_role_a[role_key]
            gb = by_role_b[role_key]
            _apply_group_sync(ga, gb, role_key[1])
            matched_a.update(sp["axis_key"] for sp in ga)
            matched_b.update(sp["axis_key"] for sp in gb)

        for metric_kind in ("lfp", "amp"):
            rem_a = [
                sp
                for sp in specs_a
                if sp["metric_kind"] == metric_kind
                and sp["axis_key"] not in matched_a
            ]
            rem_b = [
                sp
                for sp in specs_b
                if sp["metric_kind"] == metric_kind
                and sp["axis_key"] not in matched_b
            ]
            if not rem_a and not rem_b:
                continue
            all_a = [sp for sp in specs_a if sp["metric_kind"] == metric_kind]
            all_b = [sp for sp in specs_b if sp["metric_kind"] == metric_kind]
            if all_a and all_b:
                _apply_group_sync(all_a, all_b, metric_kind)

    def display_side_by_side_episodes(
        self,
        plotting_data,
        session_a,
        session_b,
        sync_y=True,
        selected_events=None,
        use_subplots=True,
        show_thresholds=True,
        show_rolling_trend=True,
        smooth_window="24h",
        smooth_method="median",
        key="episode_comp",
    ):
        """

        Display two recording episodes side-by-side in synchronized columns for
        comparative clinical inspection.

        """
        st.markdown(
            "#### :material/compare_arrows: Side-by-Side Episode Comparison"
        )

        # Compute padded time ranges for Episode A and B
        def get_padded_range(sess):
            s_start = sess["start"]
            s_end = sess["end"]
            span = (s_end - s_start).total_seconds()
            pad = timedelta(seconds=max(span * 0.02, 300))
            return [s_start - pad, s_end + pad]

        range_a = get_padded_range(session_a)
        range_b = get_padded_range(session_b)

        # Helper to compute summary stats for an episode
        # Vectorized pre-parsing: build arrays once for all episodes to maximize
        # responsiveness
        h_dfs = []
        for h in plotting_data:
            dts = h.get("DateTime", [])
            lfps = h.get("LFP", [])
            amps = h.get("Amplitude", [])
            ch_seq = h.get("SensingChannelSequence") or []
            freq_seq = h.get("MonitorFrequencySequence") or []
            mode_seq = h.get("AdaptiveModeSequence") or []
            fallback_ch = (
                str(h.get("Channel") or "")
                .replace("-and-", "–")
                .replace("_AND_", "–")
                or None
            )
            fallback_freq = h.get("MonitorFrequencyHz")
            if dts:
                dt_col = pd.to_datetime(
                    pd.Series(dts), utc=True, errors="coerce"
                )
                h_dfs.append(
                    {
                        "hemi": h.get("Hemisphere", "Unknown").capitalize(),
                        "dt": dt_col,
                        "lfp": pd.to_numeric(pd.Series(lfps), errors="coerce"),
                        "amp": pd.to_numeric(pd.Series(amps), errors="coerce"),
                        "ch_s": pd.Series(
                            ch_seq
                            if len(ch_seq) == len(dts)
                            else [fallback_ch] * len(dts),
                            dtype=object,
                        ),
                        "freq_s": pd.Series(
                            freq_seq
                            if len(freq_seq) == len(dts)
                            else [fallback_freq] * len(dts),
                            dtype=object,
                        ),
                        "mode_s": pd.Series(
                            mode_seq
                            if len(mode_seq) == len(dts)
                            else [None] * len(dts),
                            dtype=object,
                        ),
                    }
                )
            else:
                h_dfs.append(
                    {
                        "hemi": h.get("Hemisphere", "Unknown").capitalize(),
                        "dt": None,
                        "lfp": None,
                        "amp": None,
                        "ch_s": None,
                        "freq_s": None,
                        "mode_s": None,
                    }
                )

        def _unique_clean_list(series_in, mask_in):
            vals = series_in[mask_in].dropna().tolist()
            out = []
            for v in vals:
                sv = (
                    f"{float(v):.2f} Hz"
                    if isinstance(v, (int, float))
                    else str(v).strip()
                )
                if sv and sv not in out:
                    out.append(sv)
            return out

        def compute_stats(sess):
            s_start = pd.to_datetime(sess["start"], utc=True)
            s_end = pd.to_datetime(sess["end"], utc=True)
            stats = {}
            for item in h_dfs:
                hemi = item["hemi"]
                dt_col = item["dt"]
                if dt_col is None:
                    stats[hemi] = {
                        "lfp_median": None,
                        "lfp_iqr": None,
                        "amp_mean": None,
                        "amp_max": None,
                        "pts": 0,
                        "channels": [],
                        "frequencies": [],
                        "modes": [],
                    }
                    continue
                mask = (dt_col >= s_start) & (dt_col <= s_end)
                if not mask.any():
                    stats[hemi] = {
                        "lfp_median": None,
                        "lfp_iqr": None,
                        "amp_mean": None,
                        "amp_max": None,
                        "pts": 0,
                        "channels": [],
                        "frequencies": [],
                        "modes": [],
                    }
                    continue
                valid_pt_mask = mask & (
                    item["lfp"].notna() | item["amp"].notna()
                )
                eff_mask = valid_pt_mask if valid_pt_mask.any() else mask
                sub_lfp = item["lfp"][mask].dropna().to_numpy()
                sub_amp = item["amp"][mask].dropna().to_numpy()
                stats[hemi] = {
                    "lfp_median": float(np.median(sub_lfp))
                    if len(sub_lfp) > 0
                    else None,
                    "lfp_iqr": float(
                        np.percentile(sub_lfp, 75) - np.percentile(sub_lfp, 25)
                    )
                    if len(sub_lfp) >= 4
                    else None,
                    "amp_mean": float(np.mean(sub_amp))
                    if len(sub_amp) > 0
                    else None,
                    "amp_max": float(np.max(sub_amp))
                    if len(sub_amp) > 0
                    else None,
                    "pts": len(sub_lfp),
                    "channels": _unique_clean_list(item.get("ch_s"), eff_mask),
                    "frequencies": _unique_clean_list(
                        item.get("freq_s"), eff_mask
                    ),
                    "modes": _unique_clean_list(item.get("mode_s"), eff_mask),
                }
            return stats

        stats_a = compute_stats(session_a)
        stats_b = compute_stats(session_b)

        # ── Automatic Sensing Mode / Frequency / Contact Consistency Audit ──
        mismatch_messages = []
        hemi_consistency_badge = {}
        for h_name in sorted(set(stats_a.keys()) | set(stats_b.keys())):
            sa = stats_a.get(h_name, {})
            sb = stats_b.get(h_name, {})
            chs_a, chs_b = sa.get("channels", []), sb.get("channels", [])
            fqs_a, fqs_b = sa.get("frequencies", []), sb.get("frequencies", [])
            mds_a, mds_b = sa.get("modes", []), sb.get("modes", [])
            diffs = []
            if chs_a and chs_b and set(chs_a) != set(chs_b):
                diffs.append(
                    (
                        "Sensing Contacts (`"
                        f"{'/'.join(chs_a)}"
                        "` → `"
                        f"{'/'.join(chs_b)}"
                        "`)"
                    )
                )
            elif len(chs_a) > 1 or len(chs_b) > 1:
                diffs.append(
                    (
                        "Intra-Episode Contact Switch (`"
                        f"{'/'.join(chs_a or chs_b)}"
                        "`)"
                    )
                )
            if fqs_a and fqs_b and set(fqs_a) != set(fqs_b):
                diffs.append(
                    (
                        "Center Frequency `FrequencyInHertz` (`"
                        f"{'/'.join(fqs_a)}"
                        "` → `"
                        f"{'/'.join(fqs_b)}"
                        "`)"
                    )
                )
            elif len(fqs_a) > 1 or len(fqs_b) > 1:
                diffs.append(
                    (
                        "Intra-Episode Frequency Switch (`"
                        f"{'/'.join(fqs_a or fqs_b)}"
                        "`)"
                    )
                )
            if mds_a and mds_b and set(mds_a) != set(mds_b):
                diffs.append(
                    (
                        "Adaptive / FFT Mode (`"
                        f"{'/'.join(mds_a)}"
                        "` → `"
                        f"{'/'.join(mds_b)}"
                        "`)"
                    )
                )
            elif len(mds_a) > 1 or len(mds_b) > 1:
                diffs.append(
                    f"Intra-Episode Mode Switch (`{'/'.join(mds_a or mds_b)}`)"
                )
            if diffs:
                mismatch_messages.append(
                    f"**{tr_text(f'{h_name} Hemisphere')}:** "
                    + "; ".join(tr_text(diff) for diff in diffs)
                )
                hemi_consistency_badge[h_name] = (
                    "[Config Changed] ("
                    + ", ".join(tr_text(d.split(" (")[0]) for d in diffs)
                    + ")"
                )
            else:
                hemi_consistency_badge[h_name] = "✓ Matched"

        if mismatch_messages:
            st.warning(
                (
                    "**:material/warning: Cross-Episode LFP Scale Warning "
                    "(Sensing Mode / Frequency / Contact Mismatch Detected)**  "
                    "\n"
                )
                + "  \n".join(f"- {m}" for m in mismatch_messages)
                + (
                    "  \n"
                    "*Per Medtronic Percept™ PC/RC technical specifications, "
                    "raw `a.u.` LFP power values across different Threshold "
                    "Modes (`256-pt` vs. `64-pt` FFT bin width), different "
                    "center frequencies (`FrequencyInHertz`), or different "
                    "sensing contact pairs integrate different spectral bins "
                    "and are not directly comparable on an absolute `a.u.` "
                    "scale.*"
                )
            )
        else:
            st.caption(
                (
                    ":green-badge[✓ Matched Sensing Configuration] Both "
                    "compared episodes share identical Sensing Contacts, "
                    "Configured Center Frequency (`FrequencyInHertz`), and "
                    "On-Chip FFT Mode."
                )
            )

        # Check if any adaptive intervals exist in the dataset
        has_adaptive = any(
            any(
                s.get("adaptive") in [True, "adaptive", "ADAPTIVE", "RUNNING"]
                for s in h.get("adaptive_stamp", [])
            )
            for h in plotting_data
        )
        self.display_shared_comparison_legend(
            present_hemis=list(stats_a.keys()) or ["Left", "Right"],
            show_rolling_trend=show_rolling_trend,
            show_thresholds=show_thresholds,
            has_adaptive=has_adaptive,
            smooth_window=smooth_window,
            smooth_method=smooth_method,
        )

        def _fmt_ep_sensing_cfg(s_val: dict) -> str:
            parts = []
            if s_val.get("channels"):
                parts.append(f"Sense {'/'.join(s_val['channels'])}")
            if s_val.get("frequencies"):
                parts.append("/".join(s_val["frequencies"]))
            if s_val.get("modes"):
                parts.append("/".join(s_val["modes"]))
            return " · ".join(parts)

        # Layout: Two columns
        col_a, col_b = st.columns(2)

        s_a_str = session_a["start"].strftime("%Y-%m-%d")
        e_a_str = session_a["end"].strftime("%Y-%m-%d")
        s_b_str = session_b["start"].strftime("%Y-%m-%d")
        e_b_str = session_b["end"].strftime("%Y-%m-%d")

        with col_a:
            st.markdown(
                (
                    "##### :material/location_on: Episode "
                    f"{session_a['index']}"
                    ": `"
                    f"{s_a_str}"
                    "` → `"
                    f"{e_a_str}"
                    "`"
                )
            )
            st.caption(
                (
                    ":material/schedule: **Duration:** "
                    f"{session_a['duration_days']:.1f}"
                    " days ("
                    f"{session_a['points']:,}"
                    " records)"
                )
            )
            c_m1, c_m2 = st.columns(2)
            for h_name, s_val in stats_a.items():
                med_val = s_val.get("lfp_median")
                amp_val = s_val.get("amp_mean")
                med_str = (
                    f"{float(med_val):.1f} a.u."
                    if self._is_finite_metric(med_val)
                    else "N/A"
                )
                amp_str = (
                    f"{float(amp_val):.2f} mA"
                    if self._is_finite_metric(amp_val)
                    else "N/A"
                )
                cfg_s = _fmt_ep_sensing_cfg(s_val)
                with c_m1 if h_name == "Left" else c_m2:
                    st.metric(f"{h_name} LFP Median", med_str)
                    st.caption(
                        f"Mean Stim: `{amp_str}`"
                        + (f"  \n`{cfg_s}`" if cfg_s else "")
                    )

            fig_a = self.display_lfp_trend_logs(
                plotting_data,
                events=selected_events,
                use_subplots=use_subplots,
                show_thresholds=show_thresholds,
                x_range=range_a,
                show_rangeslider=False,
                show_rolling_trend=show_rolling_trend,
                smooth_window=smooth_window,
                smooth_method=smooth_method,
                show_legend=False,
                chart_key=f"{key}_chart_a",
                render_chart=False,
            )

        with col_b:
            st.markdown(
                (
                    "##### :material/location_on: Episode "
                    f"{session_b['index']}"
                    ": `"
                    f"{s_b_str}"
                    "` → `"
                    f"{e_b_str}"
                    "`"
                )
            )
            st.caption(
                (
                    ":material/schedule: **Duration:** "
                    f"{session_b['duration_days']:.1f}"
                    " days ("
                    f"{session_b['points']:,}"
                    " records)"
                )
            )
            c_m1, c_m2 = st.columns(2)
            for h_name, s_val in stats_b.items():
                med_val = s_val.get("lfp_median")
                amp_val = s_val.get("amp_mean")
                med_str = (
                    f"{float(med_val):.1f} a.u."
                    if self._is_finite_metric(med_val)
                    else "N/A"
                )
                amp_str = (
                    f"{float(amp_val):.2f} mA"
                    if self._is_finite_metric(amp_val)
                    else "N/A"
                )
                cfg_s = _fmt_ep_sensing_cfg(s_val)
                with c_m1 if h_name == "Left" else c_m2:
                    st.metric(f"{h_name} LFP Median", med_str)
                    st.caption(
                        f"Mean Stim: `{amp_str}`"
                        + (f"  \n`{cfg_s}`" if cfg_s else "")
                    )

            fig_b = self.display_lfp_trend_logs(
                plotting_data,
                events=selected_events,
                use_subplots=use_subplots,
                show_thresholds=show_thresholds,
                x_range=range_b,
                show_rangeslider=False,
                show_rolling_trend=show_rolling_trend,
                smooth_window=smooth_window,
                smooth_method=smooth_method,
                show_legend=False,
                chart_key=f"{key}_chart_b",
                render_chart=False,
            )

        if (
            bool(sync_y)
            and isinstance(fig_a, go.Figure)
            and isinstance(fig_b, go.Figure)
        ):
            self._synchronize_episode_figure_yaxes(fig_a, fig_b)

        if isinstance(fig_a, go.Figure):
            with col_a:
                self._render_and_capture_plotly(
                    fig_a,
                    width="stretch",
                    key=f"{key}_chart_a",
                    config=PLOTLY_CONFIG,
                )
        if isinstance(fig_b, go.Figure):
            with col_b:
                self._render_and_capture_plotly(
                    fig_b,
                    width="stretch",
                    key=f"{key}_chart_b",
                    config=PLOTLY_CONFIG,
                )

        # Delta Summary Table
        with st.expander(
            (
                ":material/bar_chart: View Quantitative Episode Comparison "
                "Summary Table"
            ),
            expanded=True,
        ):
            delta_rows = []
            for h_name in dict.fromkeys([*stats_a.keys(), *stats_b.keys()]):
                sa = stats_a.get(h_name, {})
                sb = stats_b.get(h_name, {})
                lfp_a = sa.get("lfp_median")
                lfp_b = sb.get("lfp_median")
                has_lfp_a = self._is_finite_metric(lfp_a)
                has_lfp_b = self._is_finite_metric(lfp_b)
                d_lfp = (
                    (float(lfp_b) - float(lfp_a))
                    if (has_lfp_a and has_lfp_b)
                    else None
                )
                amp_a = sa.get("amp_mean")
                amp_b = sb.get("amp_mean")
                has_amp_a = self._is_finite_metric(amp_a)
                has_amp_b = self._is_finite_metric(amp_b)
                d_amp = (
                    (float(amp_b) - float(amp_a))
                    if (has_amp_a and has_amp_b)
                    else None
                )
                cons_lbl = hemi_consistency_badge.get(h_name, "✓ Matched")
                d_lfp_str = (
                    (
                        f"{d_lfp:+.2f} [Mismatch]"
                        if cons_lbl != "✓ Matched"
                        else f"{d_lfp:+.2f}"
                    )
                    if self._is_finite_metric(d_lfp)
                    else "—"
                )

                delta_rows.append(
                    {
                        "Hemisphere": h_name,
                        "Sensing Config Consistency": cons_lbl,
                        (f"Ep {session_a['index']} LFP Median (a.u.)"): (
                            f"{float(lfp_a):.2f}"
                        )
                        if has_lfp_a
                        else "N/A",
                        (f"Ep {session_b['index']} LFP Median (a.u.)"): (
                            f"{float(lfp_b):.2f}"
                        )
                        if has_lfp_b
                        else "N/A",
                        "Δ LFP Power (a.u.)": d_lfp_str,
                        (f"Ep {session_a['index']} Mean Stim (mA)"): (
                            f"{float(amp_a):.3f}"
                        )
                        if has_amp_a
                        else "N/A",
                        (f"Ep {session_b['index']} Mean Stim (mA)"): (
                            f"{float(amp_b):.3f}"
                        )
                        if has_amp_b
                        else "N/A",
                        "Δ Stimulation (mA)": f"{d_amp:+.3f}"
                        if self._is_finite_metric(d_amp)
                        else "—",
                    }
                )
            self.display_readonly_dataframe(
                pd.DataFrame(delta_rows), key=f"{key}_episode_delta"
            )

    def display_lfp_trend_logs(
        self,
        plotting_data,
        events=None,
        use_subplots=False,
        show_thresholds=True,
        x_range=None,
        show_rangeslider=False,
        show_rolling_trend=True,
        chart_key="lfp_timeline_trend_chart",
        smooth_window="24h",
        smooth_method="median",
        show_legend=True,
        collapse_gaps=False,
        render_chart=True,
    ):
        """

        Create an interactive plot for LFP data using Plotly, including STD as a
        colored shadow.

        Args:
            plotting_data (list): List containing LFP data for multiple
            hemispheres and dates.
            events (list or None): List of events with DateTime and SessionType.
            use_subplots (bool): If True, plot LFP and Amplitude for Left and
            Right hemispheres in vertical subplots.
            show_thresholds (bool): If True, plot upper and lower sensing
            threshold lines.
            x_range (tuple or None): (start_datetime, end_datetime) to set
            initial zoom range.
            show_rangeslider (bool): If True, display overview rangeslider
            scrubber.
            show_rolling_trend (bool): If True, overlay user-adjusted rolling
            baseline trendline.
            chart_key (str): Streamlit element key for plotly_chart, ensuring
            isolation in comparison mode.
            smooth_window (str): Rolling window span (e.g. '6h', '12h', '24h',
            '48h', '7d').
            smooth_method (str): Rolling aggregation method ('median' or
            'mean').
            show_legend (bool): If True, render native Plotly legend; False when
            shared legend is used.

        """

        # Calculate min and max datetime from plotting data
        raw_datetimes = [
            dt
            for hemisphere_data in plotting_data
            for dt in hemisphere_data["DateTime"]
            if dt is not None
        ]
        ref_axis_dt = raw_datetimes[0] if raw_datetimes else None
        all_datetimes = [
            norm_dt
            for dt in raw_datetimes
            if (norm_dt := self._normalize_timeline_dt(dt, ref_axis_dt))
            is not None
        ]
        min_datetime = min(all_datetimes) if all_datetimes else None
        max_datetime = max(all_datetimes) if all_datetimes else None

        present_hemis = sorted(
            set(
                d["Hemisphere"].capitalize()
                for d in plotting_data
                if "Hemisphere" in d
            )
        )
        if not present_hemis:
            present_hemis = ["Left"]

        # Dedicated pixel height budgets:
        lfp_px = 320
        amp_px = 110
        gap_companion = 35
        gap_hemi = 70
        margin_top = 146 if show_legend else 55
        margin_bottom = 80 if show_rangeslider else 55

        # ── Tier 2 Cache: Base Plotly Figure (decoupled from Event Marker
        # changes for <1ms updates) ──
        def _apply_event_markers_in_place(target_fig):
            target_fig.data = tuple(
                t
                for t in target_fig.data
                if getattr(t, "name", None) != "Event Marker"
            )
            if events is None or events.empty:
                return
            out_of_range_flag = False
            all_lfp_nums = []
            hemi_items = (
                list(plotting_data.values())
                if isinstance(plotting_data, dict)
                else list(plotting_data or [])
            )
            if use_subplots and present_hemis:
                top_hemi_name = present_hemis[0]
                target_hemis = [
                    hd
                    for hd in hemi_items
                    if isinstance(hd, dict)
                    and str(hd.get("Hemisphere", "")).capitalize()
                    == top_hemi_name
                ] or hemi_items
            else:
                target_hemis = hemi_items
            for hd in target_hemis:
                if isinstance(hd, dict) and "LFP" in hd:
                    all_lfp_nums.extend(
                        self._extract_window_lfp_values(
                            hd, x_range=x_range, show_thresholds=False
                        )
                    )
            if not all_lfp_nums:
                for hd in target_hemis:
                    if isinstance(hd, dict) and "LFP" in hd:
                        all_lfp_nums.extend(
                            float(v)
                            for v in hd["LFP"]
                            if v is not None
                            and not (isinstance(v, float) and np.isnan(v))
                        )
            y_event_anchor = (
                float(np.percentile(all_lfp_nums, 97)) if all_lfp_nums else 0.0
            )
            ev_xs, ev_ys, ev_hover = [], [], []
            for _, event in events.iterrows():
                try:
                    event_datetime = self._normalize_timeline_dt(
                        str(event["Date Time"]), min_datetime
                    )
                    if event_datetime is None:
                        raise ValueError(str(event["Date Time"]))
                except (TypeError, ValueError, KeyError) as e:
                    st.error(
                        (
                            "Invalid DateTime format in event: "
                            f"{event['Date Time']}"
                            ". Error: "
                            f"{e}"
                        )
                    )
                    continue
                if (
                    min_datetime is not None
                    and max_datetime is not None
                    and min_datetime <= event_datetime <= max_datetime
                ):
                    ev_name = str(event.get("Event Name", "Patient Event"))
                    ev_id = str(event.get("Event ID", "—"))
                    ev_fft_raw = event.get(
                        "Frequency Snapshot",
                        event.get("LFP Frequency Snapshot", False),
                    )
                    fft_tag = (
                        " · FFT"
                        if ev_fft_raw in (True, "Yes", "True", "true")
                        else ""
                    )
                    ev_xs.append(event_datetime)
                    ev_ys.append(y_event_anchor)
                    ev_hover.append(
                        f"<b>Event: {ev_name}</b> (#{ev_id}{fft_tag})"
                    )
                else:
                    out_of_range_flag = True
            if ev_xs:
                ev_trace = go.Scatter(
                    x=ev_xs,
                    y=ev_ys,
                    mode="markers",
                    name="Event Marker",
                    legendrank=100,
                    marker=dict(
                        symbol="diamond",
                        size=9,
                        color="#f59e0b",
                        line=dict(color="#78350f", width=1.2),
                    ),
                    text=ev_hover,
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=bool(show_legend),
                )
                if use_subplots:
                    target_fig.add_trace(ev_trace, row=1, col=1)
                else:
                    target_fig.add_trace(ev_trace)
            if out_of_range_flag:
                st.warning(
                    (
                        "Some events are outside the LFP range and were not "
                        "plotted."
                    )
                )

        base_data_key = st.session_state.get(
            KEY_LFP_DATA_CACHE_KEY, (len(plotting_data),)
        )
        active_style = get_active_plot_style(st.session_state)
        cb_safe_cache = is_colorblind_safe_active()
        fig_cache_key = (
            "v14_clinical_timeline_palette",
            base_data_key,
            len(plotting_data),
            use_subplots,
            show_thresholds,
            show_rangeslider,
            show_rolling_trend,
            smooth_window,
            smooth_method,
            show_legend,
            margin_top,
            bool(collapse_gaps),
            cb_safe_cache,
            active_style.cache_token(),
        )

        if chart_key == "lfp_timeline_trend_chart" and (
            st.session_state.get(KEY_LFP_FIG_CACHE_KEY) == fig_cache_key
            and KEY_LFP_CACHED_BASE_FIG in st.session_state
        ):
            fig = st.session_state[KEY_LFP_CACHED_BASE_FIG]
            restore_plotly_english_base(fig)
            _apply_event_markers_in_place(fig)
            cached_x_meta = st.session_state.get("_lfp_cached_x_meta") or (
                self._compute_timeline_x_axis_anchors(
                    plotting_data,
                    all_datetimes,
                    collapse_gaps=bool(collapse_gaps),
                )
            )
            # Fast in-place range update across all shared axes (< 1ms)
            if x_range:
                fig.update_xaxes(
                    range=[x_range[0], x_range[1]],
                    autorange=False,
                    tickmode="auto",
                )
                fig.update_layout(dragmode="pan")
            else:
                full_rng = cached_x_meta.get("full_range")
                fig.update_xaxes(
                    range=full_rng,
                    autorange=full_rng is None,
                )
                t_vals = cached_x_meta.get("tickvals") or []
                t_txt = cached_x_meta.get("ticktext") or []
                if t_vals and t_txt:
                    if use_subplots:
                        fig.update_xaxes(
                            tickmode="array",
                            tickvals=t_vals,
                            ticktext=t_txt,
                            tickangle=0,
                            row=len(present_hemis) * 2,
                            col=1,
                        )
                    else:
                        fig.update_xaxes(
                            tickmode="array",
                            tickvals=t_vals,
                            ticktext=t_txt,
                            tickangle=0,
                        )
                fig.update_layout(dragmode="zoom")

            # Dynamically update primary LFP and companion amplitude y-axes for
            # the presented episode / window
            if use_subplots:
                for i, hemi_name in enumerate(present_hemis):
                    lfp_row = i * 2 + 1
                    amp_row = i * 2 + 2
                    hemi_data = next(
                        (
                            h
                            for h in plotting_data
                            if h.get("Hemisphere", "").capitalize() == hemi_name
                        ),
                        None,
                    )
                    lfp_axis_params = self._compute_lfp_axis_params(
                        hemi_data, x_range, show_thresholds=show_thresholds
                    )
                    fig.update_yaxes(**lfp_axis_params, row=lfp_row, col=1)
                    if lfp_row - 1 < len(fig.layout.annotations):
                        fig.layout.annotations[
                            lfp_row - 1
                        ].text = self._build_lfp_subplot_title(
                            hemi_name, hemi_data, x_range=x_range
                        )
                    amp_axis_params = self._compute_amp_axis_params(
                        hemi_data, x_range
                    )
                    fig.update_yaxes(**amp_axis_params, row=amp_row, col=1)
            else:
                lfp_axis_params = self._compute_combined_lfp_axis_params(
                    plotting_data, x_range, show_thresholds=show_thresholds
                )
                fig.update_yaxes(**lfp_axis_params)
                amp_axis_params = self._compute_combined_amp_axis_params(
                    plotting_data, x_range
                )
                fig.update_layout(
                    yaxis2=dict(
                        title=dict(
                            text="Amplitude (mA)", font=dict(color="black")
                        ),
                        tickfont=dict(color="black"),
                        overlaying="y",
                        side="right",
                        **amp_axis_params,
                    )
                )

            if render_chart:
                self._render_and_capture_plotly(
                    fig, width="stretch", key=chart_key, config=PLOTLY_CONFIG
                )
            if "unittest" not in sys.modules:
                curr_xr = (
                    (str(x_range[0]), str(x_range[1])) if x_range else None
                )
                st.session_state[KEY_LFP_LAST_X_RANGE] = curr_xr
            return fig

        # Pixel-driven subplot height allocation across stacked timeline rows

        n_hemis = len(present_hemis)
        current_y = 0
        panel_bands = []  # List of (row_idx, y_bot_px, y_top_px)

        # Build panel positions from bottom (y=0) to top in pixels
        for h_idx in reversed(range(n_hemis)):
            # Amplitude row (even row: 2, 4, ...)
            amp_bot = current_y
            amp_top = amp_bot + amp_px
            current_y = amp_top + gap_companion

            # LFP row (odd row: 1, 3, ...)
            lfp_bot = current_y
            lfp_top = lfp_bot + lfp_px
            current_y = lfp_top

            panel_bands.append((h_idx * 2 + 2, amp_bot, amp_top))
            panel_bands.append((h_idx * 2 + 1, lfp_bot, lfp_top))

            if h_idx > 0:
                current_y += gap_hemi

        total_net_px = current_y
        total_fig_height = total_net_px + margin_top + margin_bottom
        panel_bands.sort(key=lambda x: x[0])

        subplot_titles = []
        for hemi in present_hemis:
            hemi_d = next(
                (
                    h
                    for h in plotting_data
                    if str(h.get("Hemisphere", "")).capitalize() == hemi
                ),
                None,
            )
            subplot_titles.append(
                self._build_lfp_subplot_title(hemi, hemi_d, x_range=x_range)
            )
            subplot_titles.append(f"{hemi} Stim Amplitude (mA)")

        if use_subplots:
            fig = make_subplots(
                rows=len(present_hemis) * 2,
                cols=1,
                subplot_titles=subplot_titles,
                shared_xaxes=True,
            )
            # Apply exact pixel-derived domains to y-axes and title annotations
            for row, y_bot, y_top in panel_bands:
                dom = [
                    round(y_bot / total_net_px, 4),
                    round(y_top / total_net_px, 4),
                ]
                axis_name = "yaxis" if row == 1 else f"yaxis{row}"
                fig.layout[axis_name].domain = dom
                fig.layout.annotations[row - 1].y = dom[1]
                fig.layout.annotations[row - 1].yanchor = "bottom"
                fig.layout.annotations[row - 1].yshift = 2
        else:
            fig = go.Figure()

        adaptive_legend_added = (
            False  # shared across all hemispheres — legend shown only once
        )
        upper_thresh_legend_added = False
        lower_thresh_legend_added = False
        # collected for high-performance batch addition to fig.layout.shapes
        adaptive_shapes = []
        src_label_cache = {}
        cb_safe = is_colorblind_safe_active()
        upper_thresh_col = "#009E73" if cb_safe else "#047857"
        lower_thresh_col = "#0F766E" if cb_safe else "#0D9488"
        adbs_fill = (
            "rgba(86, 180, 233, 0.20)"
            if cb_safe
            else "rgba(210, 227, 252, 0.52)"
        )
        adbs_swatch = (
            "rgba(86, 180, 233, 0.48)"
            if cb_safe
            else "rgba(147, 197, 253, 0.55)"
        )
        adbs_border = "#0072B2" if cb_safe else "#1A73E8"
        # Enforce deterministic Left -> Right order so Row 1 of legend is Left
        # and Row 2 is Right
        ordered_plotting_data = sorted(
            plotting_data,
            key=lambda d: (
                0
                if str(d.get("Hemisphere", "")).lower() == "left"
                else (
                    1 if str(d.get("Hemisphere", "")).lower() == "right" else 2
                )
            ),
        )
        for idx, hemisphere_data in enumerate(ordered_plotting_data):
            hemisphere = hemisphere_data["Hemisphere"]
            hemi_cap = hemisphere.capitalize()
            is_left = hemisphere.lower() == "left"
            rank_base = 10 if is_left else 60
            if is_left:
                lfp_color = (
                    "rgba(86, 180, 233, 0.48)" if cb_safe else self._left_color
                )
                std_fillcolor = (
                    "rgba(86, 180, 233, 0.14)"
                    if cb_safe
                    else self._left_std_color
                )
                amplitude_color = "#0284C7" if cb_safe else "#1A73E8"
                roll_color_hemi = "#0072B2" if cb_safe else "#0B57D0"
            elif hemisphere.lower() == "right":
                lfp_color = (
                    "rgba(213, 94, 0, 0.46)" if cb_safe else self._right_color
                )
                std_fillcolor = (
                    "rgba(213, 94, 0, 0.14)"
                    if cb_safe
                    else self._right_std_color
                )
                amplitude_color = "#E69F00" if cb_safe else "#E11D48"
                roll_color_hemi = "#D55E00" if cb_safe else "#BE123C"
            else:
                lfp_color = self._default_color
                std_fillcolor = self._default_std_color
                amplitude_color = "#64748b"
                roll_color_hemi = "#334155"

            # Convert DateTime, LFP, and Amplitude once into NumPy arrays so
            # Plotly skips recursive Python list validation
            dts_raw = hemisphere_data.get("DateTime", []) or []
            lfps_raw = hemisphere_data.get("LFP", []) or []
            amps_raw = hemisphere_data.get("Amplitude", []) or []
            x_iso_arr = np.array(
                [
                    dt.isoformat() if hasattr(dt, "isoformat") else dt
                    for dt in dts_raw
                ],
                dtype=object,
            )
            y_lfp_arr = (
                pd.to_numeric(pd.Series(lfps_raw), errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if len(lfps_raw) > 0
                else np.array([], dtype=np.float64)
            )
            y_amp_arr = (
                pd.to_numeric(pd.Series(amps_raw), errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if len(amps_raw) > 0
                else np.array([], dtype=np.float64)
            )

            # Build compact per-point source file label for hover tooltips
            # (cached by file-tuple for O(1) lookup)
            src_raw = hemisphere_data.get("SourceFiles", [])

            def _fmt_src_compact(s):
                if not isinstance(s, list) or not s:
                    return "—"
                key_t = tuple(s)
                cached = src_label_cache.get(key_t)
                if cached is not None:
                    return cached
                first = str(s[0])
                if len(first) > 26:
                    first = first[:14] + "…" + first[-10:]
                res = first if len(s) == 1 else f"{first} (+{len(s) - 1} files)"
                src_label_cache[key_t] = res
                return res

            customdata_src = (
                np.array([_fmt_src_compact(s) for s in src_raw], dtype=object)
                if src_raw
                else None
            )

            # LFP trace (soft, low-ink-density envelope so foreground trend &
            # thresholds pop clearly)
            lfp_trace = go.Scatter(
                x=x_iso_arr,
                y=y_lfp_arr,
                mode="lines",
                name=f"{hemi_cap} - LFP",
                legendrank=rank_base + 1,
                line=dict(color=lfp_color, width=0.95),
                connectgaps=False,
                yaxis="y1" if not use_subplots else None,
                customdata=customdata_src,
                hovertemplate=(
                    "<b>"
                    f"{hemi_cap}"
                    " LFP</b>: %{y:.1f} a.u. <i>(%{customdata})</i><extra>"
                    "</extra>"
                )
                if customdata_src is not None
                else f"<b>{hemi_cap} LFP</b>: %{{y:.1f}} a.u.<extra></extra>",
            )
            # Amplitude trace - step/hold line (shape='hv') reflecting discrete
            # stimulator parameter holds
            amp_trace = go.Scatter(
                x=x_iso_arr,
                y=y_amp_arr,
                mode="lines",
                name=f"{hemi_cap} - Amplitude",
                legendrank=rank_base + 3,
                line=dict(
                    color=amplitude_color,
                    width=1.8,
                    shape="hv",
                    dash=self._amplitude_dash if not use_subplots else "solid",
                ),
                connectgaps=False,
                yaxis="y2" if not use_subplots else None,
                hovertemplate=(
                    f"<b>{hemi_cap} Amplitude</b>: %{{y:.2f}} mA<extra></extra>"
                ),
            )

            # Rolling baseline trendline overlay (with white
            # under-halo for high contrast over dense raw spikes)
            rolling_trace = None
            rolling_halo_trace = None
            if show_rolling_trend:
                min_pts_map = {"6h": 3, "12h": 4, "24h": 6, "48h": 12, "7d": 24}
                min_pts = min_pts_map.get(smooth_window, 6)
                n_common = min(len(dts_raw), len(y_lfp_arr))
                if n_common >= min_pts:
                    try:
                        valid_mask = np.isfinite(
                            y_lfp_arr[:n_common]
                        ) & np.array(
                            [dt is not None for dt in dts_raw[:n_common]],
                            dtype=bool,
                        )
                        valid_idx = np.flatnonzero(valid_mask)
                        if len(valid_idx) >= min_pts:
                            valid_dts_raw = [dts_raw[i] for i in valid_idx]
                            if hasattr(valid_dts_raw[0], "year"):
                                valid_dts = pd.DatetimeIndex(valid_dts_raw)
                                if valid_dts.tz is None:
                                    valid_dts = valid_dts.tz_localize("UTC")
                                else:
                                    valid_dts = valid_dts.tz_convert("UTC")
                            else:
                                valid_dts = pd.to_datetime(
                                    valid_dts_raw, utc=True
                                )
                            s_roll = pd.Series(
                                y_lfp_arr[valid_idx], index=valid_dts
                            )
                            if not s_roll.index.is_monotonic_increasing:
                                s_roll = s_roll.sort_index()
                            if s_roll.index.has_duplicates:
                                s_roll = s_roll[
                                    ~s_roll.index.duplicated(keep="first")
                                ]
                            roll_obj = s_roll.rolling(
                                smooth_window, min_periods=min_pts, center=True
                            )
                            roll_med = (
                                roll_obj.mean()
                                if smooth_method == "mean"
                                else roll_obj.median()
                            )
                            roll_vals = np.full(
                                len(dts_raw), np.nan, dtype=np.float64
                            )
                            if len(roll_med) == len(
                                valid_idx
                            ) and s_roll.index.equals(valid_dts):
                                roll_vals[valid_idx] = roll_med.to_numpy(
                                    dtype=np.float64
                                )
                            else:
                                roll_vals[valid_idx] = roll_med.reindex(
                                    valid_dts
                                ).to_numpy(dtype=np.float64)

                            meth_label = (
                                "Mean" if smooth_method == "mean" else "Median"
                            )
                            win_label = {
                                "6h": "6h",
                                "12h": "12h",
                                "24h": "24h",
                                "48h": "48h",
                                "7d": "7d",
                            }.get(smooth_window, smooth_window)
                            rolling_halo_trace = go.Scatter(
                                x=x_iso_arr,
                                y=roll_vals,
                                mode="lines",
                                name=f"_{hemi_cap}_trend_halo",
                                line=dict(
                                    color="rgba(255, 255, 255, 0.90)", width=4.6
                                ),
                                connectgaps=False,
                                showlegend=False,
                                hoverinfo="skip",
                                yaxis="y1" if not use_subplots else None,
                            )
                            rolling_trace = go.Scatter(
                                x=x_iso_arr,
                                y=roll_vals,
                                mode="lines",
                                name=f"{hemi_cap} - {win_label} Trend",
                                legendrank=rank_base + 2,
                                line=dict(color=roll_color_hemi, width=2.6),
                                connectgaps=False,
                                showlegend=True,
                                yaxis="y1" if not use_subplots else None,
                                hovertemplate=(
                                    "<b>%{x|%Y-%m-%d %H:%M}</b><br>"
                                    f"{hemi_cap}"
                                    " Smoothed Trend ("
                                    f"{win_label}"
                                    " "
                                    f"{meth_label}"
                                    "): %{y:.1f} a.u.<extra></extra>"
                                ),
                            )
                    # pylint: disable-next=broad-exception-caught
                    except Exception as e:
                        print(f"Rolling baseline error for {hemi_cap}: {e}")
                        rolling_trace = None
                        rolling_halo_trace = None

            ux_raw = hemisphere_data.get("UpperLfpThresholdX")
            uy_raw = hemisphere_data.get("UpperLfpThresholdY")
            if show_thresholds and ux_raw:
                ux_arr = np.array(
                    [
                        dt.isoformat() if hasattr(dt, "isoformat") else dt
                        for dt in ux_raw
                    ],
                    dtype=object,
                )
                uy_arr = pd.to_numeric(
                    pd.Series(uy_raw or []), errors="coerce"
                ).to_numpy(dtype=np.float64)
            else:
                ux_arr, uy_arr = None, None

            lx_raw = hemisphere_data.get("LowerLfpThresholdX")
            ly_raw = hemisphere_data.get("LowerLfpThresholdY")
            if show_thresholds and lx_raw:
                lx_arr = np.array(
                    [
                        dt.isoformat() if hasattr(dt, "isoformat") else dt
                        for dt in lx_raw
                    ],
                    dtype=object,
                )
                ly_arr = pd.to_numeric(
                    pd.Series(ly_raw or []), errors="coerce"
                ).to_numpy(dtype=np.float64)
            else:
                lx_arr, ly_arr = None, None

            if use_subplots:
                row_lfp = present_hemis.index(hemi_cap) * 2 + 1
                row_amp = row_lfp + 1
                fig.add_trace(lfp_trace, row=row_lfp, col=1)
                if rolling_halo_trace is not None:
                    fig.add_trace(rolling_halo_trace, row=row_lfp, col=1)
                if rolling_trace is not None:
                    fig.add_trace(rolling_trace, row=row_lfp, col=1)
                fig.add_trace(amp_trace, row=row_amp, col=1)

                # Add dynamic Upper/Lower threshold line segments if enabled and
                # available (with white under-halo so they remain visible over
                # dense spikes)
                if show_thresholds:
                    if ux_arr is not None:
                        fig.add_trace(
                            go.Scatter(
                                x=ux_arr,
                                y=uy_arr,
                                mode="lines",
                                name=f"_{hemi_cap}_upper_thresh_halo",
                                showlegend=False,
                                hoverinfo="skip",
                                line=dict(
                                    color="rgba(255, 255, 255, 0.92)", width=5.0
                                ),
                                connectgaps=False,
                            ),
                            row=row_lfp,
                            col=1,
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=ux_arr,
                                y=uy_arr,
                                mode="lines",
                                name="Upper Threshold",
                                legendgroup="upper_threshold",
                                legendrank=40,
                                showlegend=(not upper_thresh_legend_added),
                                line=dict(
                                    color=upper_thresh_col,
                                    width=2.6,
                                    dash="6px,4px",
                                ),
                                connectgaps=False,
                                hovertemplate=(
                                    "<b>"
                                    f"{hemi_cap}"
                                    " Upper Threshold</b>: %{y:.1f} a.u.<extra>"
                                    "</extra>"
                                ),
                            ),
                            row=row_lfp,
                            col=1,
                        )
                        upper_thresh_legend_added = True
                    if lx_arr is not None:
                        fig.add_trace(
                            go.Scatter(
                                x=lx_arr,
                                y=ly_arr,
                                mode="lines",
                                name=f"_{hemi_cap}_lower_thresh_halo",
                                showlegend=False,
                                hoverinfo="skip",
                                line=dict(
                                    color="rgba(255, 255, 255, 0.92)", width=5.0
                                ),
                                connectgaps=False,
                            ),
                            row=row_lfp,
                            col=1,
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=lx_arr,
                                y=ly_arr,
                                mode="lines",
                                name="Lower Threshold",
                                legendgroup="lower_threshold",
                                legendrank=90,
                                showlegend=(not lower_thresh_legend_added),
                                line=dict(
                                    color=lower_thresh_col,
                                    width=2.6,
                                    dash="dot",
                                ),
                                connectgaps=False,
                                hovertemplate=(
                                    "<b>"
                                    f"{hemi_cap}"
                                    " Lower Threshold</b>: %{y:.1f} a.u.<extra>"
                                    "</extra>"
                                ),
                            ),
                            row=row_lfp,
                            col=1,
                        )
                        lower_thresh_legend_added = True

                # Add STD shadow if available
                if "LFP_STD" in hemisphere_data:
                    lfp_std_upper = [
                        lfp + std
                        if lfp is not None and std is not None
                        else None
                        for lfp, std in zip(
                            hemisphere_data["LFP"], hemisphere_data["LFP_STD"]
                        )
                    ]
                    lfp_std_lower = [
                        lfp - std
                        if lfp is not None and std is not None
                        else None
                        for lfp, std in zip(
                            hemisphere_data["LFP"], hemisphere_data["LFP_STD"]
                        )
                    ]
                    self._add_segmented_toself_band(
                        fig,
                        hemisphere_data["DateTime"],
                        lfp_std_upper,
                        lfp_std_lower,
                        fillcolor=std_fillcolor,
                        showlegend=False,
                        row=row_lfp,
                        col=1,
                    )
                # Collect and merge contiguous adaptive intervals if present
                # (subplots only)
                if hemisphere_data.get("adaptive_stamp"):
                    raw_intervals = []
                    for stamp in hemisphere_data["adaptive_stamp"]:
                        is_adaptive = stamp.get("adaptive") in [
                            True,
                            "adaptive",
                            "ADAPTIVE",
                            "RUNNING",
                        ]
                        if is_adaptive:
                            start = stamp.get("start") or stamp.get("timestamp")
                            end = stamp.get("end") or start
                            if start is not None and end is not None:
                                try:
                                    s_dt = self._normalize_timeline_dt(
                                        start, min_datetime
                                    )
                                    e_dt = self._normalize_timeline_dt(
                                        end, min_datetime
                                    )
                                    if s_dt is None or e_dt is None:
                                        continue
                                    if s_dt == e_dt:
                                        e_dt = s_dt + timedelta(minutes=10)
                                    raw_intervals.append((s_dt, e_dt))
                                except (TypeError, ValueError, OverflowError):
                                    pass
                    raw_intervals.sort(key=lambda x: x[0])
                    merged_intervals = []
                    two_min = timedelta(minutes=2)
                    for s_dt, e_dt in raw_intervals:
                        if (
                            merged_intervals
                            and s_dt <= merged_intervals[-1][1] + two_min
                        ):
                            merged_intervals[-1] = (
                                merged_intervals[-1][0],
                                max(merged_intervals[-1][1], e_dt),
                            )
                        else:
                            merged_intervals.append((s_dt, e_dt))
                    for s_dt, e_dt in merged_intervals:
                        adaptive_shapes.append(
                            dict(
                                type="rect",
                                xref="x" if row_lfp == 1 else f"x{row_lfp}",
                                yref="y domain"
                                if row_lfp == 1
                                else f"y{row_lfp} domain",
                                x0=s_dt,
                                x1=e_dt,
                                y0=0,
                                y1=1,
                                fillcolor=adbs_fill,
                                opacity=1.0,
                                layer="below",
                                line=dict(width=0),
                            )
                        )
                        adaptive_shapes.append(
                            dict(
                                type="rect",
                                xref="x" if row_amp == 1 else f"x{row_amp}",
                                yref="y domain"
                                if row_amp == 1
                                else f"y{row_amp} domain",
                                x0=s_dt,
                                x1=e_dt,
                                y0=0,
                                y1=1,
                                fillcolor=adbs_fill,
                                opacity=1.0,
                                layer="below",
                                line=dict(width=0),
                            )
                        )
                        if not adaptive_legend_added and show_legend:
                            fig.add_trace(
                                go.Scatter(
                                    x=[None],
                                    y=[None],
                                    mode="markers",
                                    name="Adaptive DBS",
                                    legendrank=50,
                                    marker=dict(
                                        symbol="square",
                                        size=13,
                                        color=adbs_swatch,
                                        line=dict(color=adbs_border, width=1.4),
                                    ),
                                    showlegend=True,
                                ),
                                row=row_lfp,
                                col=1,
                            )
                            adaptive_legend_added = True
                sense_epochs = DataProcessor.summarize_sensing_epochs(
                    hemisphere_data, x_range=None
                )
                if len(sense_epochs) >= 2:
                    for ep in sense_epochs[1:]:
                        ep_start = ep.get("start")
                        if ep_start is not None:
                            adaptive_shapes.append(
                                dict(
                                    type="line",
                                    xref="x" if row_lfp == 1 else f"x{row_lfp}",
                                    yref="y domain"
                                    if row_lfp == 1
                                    else f"y{row_lfp} domain",
                                    x0=ep_start,
                                    x1=ep_start,
                                    y0=0,
                                    y1=1,
                                    line=dict(
                                        color="rgba(217, 119, 6, 0.78)",
                                        width=1.4,
                                        dash="dashdot",
                                    ),
                                    layer="above",
                                )
                            )
            else:
                fig.add_trace(lfp_trace)
                if rolling_halo_trace is not None:
                    fig.add_trace(rolling_halo_trace)
                if rolling_trace is not None:
                    fig.add_trace(rolling_trace)

                # Add dynamic Upper/Lower threshold line segments if enabled and
                # available
                if show_thresholds:
                    if ux_arr is not None:
                        fig.add_trace(
                            go.Scatter(
                                x=ux_arr,
                                y=uy_arr,
                                mode="lines",
                                name=f"_{hemi_cap}_upper_thresh_halo",
                                showlegend=False,
                                hoverinfo="skip",
                                line=dict(
                                    color="rgba(255, 255, 255, 0.92)", width=5.0
                                ),
                                connectgaps=False,
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=ux_arr,
                                y=uy_arr,
                                mode="lines",
                                name=f"{hemi_cap} - Upper Threshold",
                                legendrank=40 + idx,
                                line=dict(
                                    color=upper_thresh_col,
                                    width=2.6,
                                    dash="6px,4px",
                                ),
                                connectgaps=False,
                                hovertemplate=(
                                    "<b>"
                                    f"{hemi_cap}"
                                    " Upper Threshold</b>: %{y:.1f} a.u.<extra>"
                                    "</extra>"
                                ),
                            )
                        )
                    if lx_arr is not None:
                        fig.add_trace(
                            go.Scatter(
                                x=lx_arr,
                                y=ly_arr,
                                mode="lines",
                                name=f"_{hemi_cap}_lower_thresh_halo",
                                showlegend=False,
                                hoverinfo="skip",
                                line=dict(
                                    color="rgba(255, 255, 255, 0.92)", width=5.0
                                ),
                                connectgaps=False,
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=lx_arr,
                                y=ly_arr,
                                mode="lines",
                                name=f"{hemi_cap} - Lower Threshold",
                                legendrank=90 + idx,
                                line=dict(
                                    color=lower_thresh_col,
                                    width=2.6,
                                    dash="dot",
                                ),
                                connectgaps=False,
                                hovertemplate=(
                                    "<b>"
                                    f"{hemi_cap}"
                                    " Lower Threshold</b>: %{y:.1f} a.u.<extra>"
                                    "</extra>"
                                ),
                            )
                        )

                if "LFP_STD" in hemisphere_data:
                    lfp_std_upper = [
                        lfp + std
                        if lfp is not None and std is not None
                        else None
                        for lfp, std in zip(
                            hemisphere_data["LFP"], hemisphere_data["LFP_STD"]
                        )
                    ]
                    lfp_std_lower = [
                        lfp - std
                        if lfp is not None and std is not None
                        else None
                        for lfp, std in zip(
                            hemisphere_data["LFP"], hemisphere_data["LFP_STD"]
                        )
                    ]
                    self._add_segmented_toself_band(
                        fig,
                        hemisphere_data["DateTime"],
                        lfp_std_upper,
                        lfp_std_lower,
                        fillcolor=std_fillcolor,
                        showlegend=False,
                    )
                fig.add_trace(amp_trace)
                # Collect and merge contiguous adaptive intervals if present
                # (merged plot)
                if hemisphere_data.get("adaptive_stamp"):
                    raw_intervals = []
                    for stamp in hemisphere_data["adaptive_stamp"]:
                        is_adaptive = stamp.get("adaptive") in [
                            True,
                            "adaptive",
                            "ADAPTIVE",
                            "RUNNING",
                        ]
                        if is_adaptive:
                            start = stamp.get("start") or stamp.get("timestamp")
                            end = stamp.get("end") or start
                            if start is not None and end is not None:
                                try:
                                    s_dt = self._normalize_timeline_dt(
                                        start, min_datetime
                                    )
                                    e_dt = self._normalize_timeline_dt(
                                        end, min_datetime
                                    )
                                    if s_dt is None or e_dt is None:
                                        continue
                                    if s_dt == e_dt:
                                        e_dt = s_dt + timedelta(minutes=10)
                                    raw_intervals.append((s_dt, e_dt))
                                except (TypeError, ValueError, OverflowError):
                                    pass
                    raw_intervals.sort(key=lambda x: x[0])
                    merged_intervals = []
                    two_min = timedelta(minutes=2)
                    for s_dt, e_dt in raw_intervals:
                        if (
                            merged_intervals
                            and s_dt <= merged_intervals[-1][1] + two_min
                        ):
                            merged_intervals[-1] = (
                                merged_intervals[-1][0],
                                max(merged_intervals[-1][1], e_dt),
                            )
                        else:
                            merged_intervals.append((s_dt, e_dt))
                    for s_dt, e_dt in merged_intervals:
                        adaptive_shapes.append(
                            dict(
                                type="rect",
                                xref="x",
                                yref="paper",
                                x0=s_dt,
                                x1=e_dt,
                                y0=0,
                                y1=1,
                                fillcolor=adbs_fill,
                                opacity=1.0,
                                layer="below",
                                line=dict(width=0),
                            )
                        )
                        if not adaptive_legend_added and show_legend:
                            fig.add_trace(
                                go.Scatter(
                                    x=[None],
                                    y=[None],
                                    mode="markers",
                                    name="Adaptive DBS",
                                    legendrank=50,
                                    marker=dict(
                                        symbol="square",
                                        size=12,
                                        color=adbs_swatch,
                                        line=dict(
                                            color=adbs_border,
                                            width=1.2,
                                        ),
                                    ),
                                    showlegend=True,
                                )
                            )
                            adaptive_legend_added = True

        rangebreaks_list: list[dict] = []
        if collapse_gaps:
            rangebreaks_list, gap_spans = self._compute_collapsed_gap_breaks(
                plotting_data, all_datetimes
            )
            div_xref = (
                f"x{len(present_hemis) * 2}"
                if (use_subplots and len(present_hemis) * 2 > 1)
                else "x"
            )
            for g_start_iso, g_end_iso in gap_spans:
                adaptive_shapes.append(
                    dict(
                        type="rect",
                        xref=div_xref,
                        yref="paper",
                        x0=g_start_iso,
                        x1=g_end_iso,
                        y0=0.0,
                        y1=1.0,
                        layer="below",
                        fillcolor="rgba(241, 245, 249, 0.86)",
                        line=dict(width=0),
                    )
                )
                for b_iso in (g_start_iso, g_end_iso):
                    adaptive_shapes.append(
                        dict(
                            type="line",
                            xref=div_xref,
                            yref="paper",
                            x0=b_iso,
                            x1=b_iso,
                            y0=0.0,
                            y1=1.0,
                            layer="above",
                            line=dict(
                                color="rgba(148, 163, 184, 0.78)",
                                width=1.25,
                                dash="dash",
                            ),
                        )
                    )
            if gap_spans and show_legend:
                gap_legend_trace = go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name="Unrecorded Interval",
                    legendrank=55,
                    marker=dict(
                        symbol="square",
                        size=12,
                        color="rgba(203, 213, 225, 0.85)",
                        line=dict(
                            color="rgba(100, 116, 139, 0.85)",
                            width=1.2,
                        ),
                    ),
                    showlegend=True,
                    hoverinfo="skip",
                )
                if use_subplots:
                    fig.add_trace(gap_legend_trace, row=1, col=1)
                else:
                    fig.add_trace(gap_legend_trace)

        x_axis_meta = self._compute_timeline_x_axis_anchors(
            plotting_data,
            all_datetimes,
            collapse_gaps=bool(collapse_gaps),
        )
        full_padded_range = x_axis_meta.get("full_range")
        anchor_tickvals = x_axis_meta.get("tickvals") or []
        anchor_ticktext = x_axis_meta.get("ticktext") or []

        # Batch update adaptive interval shapes on base figure (event markers
        # are applied in-place via _apply_event_markers_in_place)
        if adaptive_shapes:
            existing_shapes = list(fig.layout.shapes or [])
            fig.update_layout(shapes=existing_shapes + adaptive_shapes)

        # Update layout for the figure
        if use_subplots:
            # Subplot titles hierarchy: prominent LFP header, subtle companion
            # Amplitude caption
            for idx, ann in enumerate(fig.layout.annotations):
                if idx % 2 == 0:
                    ann.font = dict(size=13, color="#1e293b")
                else:
                    ann.font = dict(size=11, color="#64748b")

            # Calculate dynamic legend y position in paper coordinates:
            # Anchors the TOP of the compact borderless legend bar at 36px from
            # top of container
            legend_top_offset = 36
            legend_px_above_plot = max(margin_top - legend_top_offset, 24)
            legend_y_paper = round(
                1.0 + (legend_px_above_plot / total_net_px), 4
            )

            fig.update_layout(
                title=dict(
                    text="<b>LFP and Amplitude Trends</b>",
                    x=0.01,
                    xanchor="left",
                    y=0.985,
                    yref="container",
                    yanchor="top",
                    font=dict(size=15, color="#1e293b"),
                ),
                height=total_fig_height,
                hovermode="x unified",
                dragmode="pan" if x_range else "zoom",
                showlegend=show_legend,
                legend=dict(
                    title="",
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=legend_y_paper,
                    yanchor="top",
                    yref="paper",
                    bgcolor="rgba(248, 250, 252, 0.85)",
                    bordercolor="rgba(226, 232, 240, 0.9)",
                    borderwidth=1,
                    font=dict(size=10.5, color="#334155"),
                    itemsizing="constant",
                )
                if show_legend
                else dict(visible=False),
                margin=dict(t=margin_top, b=margin_bottom, l=60, r=40),
            )
            total_rows = len(present_hemis) * 2
            for i, hemi_name in enumerate(present_hemis):
                lfp_row = i * 2 + 1
                amp_row = lfp_row + 1
                hemi_data = next(
                    (
                        h
                        for h in plotting_data
                        if h.get("Hemisphere", "").capitalize() == hemi_name
                    ),
                    None,
                )
                lfp_axis_params = self._compute_lfp_axis_params(
                    hemi_data, x_range, show_thresholds=show_thresholds
                )
                fig.update_yaxes(
                    title_text="LFP (a.u.)",
                    title_font=dict(size=12),
                    tickfont=dict(size=11),
                    row=lfp_row,
                    col=1,
                    **lfp_axis_params,
                )

                # Resolve amplitude axis parameters dynamically for the
                # presented episode / window
                amp_axis_params = self._compute_amp_axis_params(
                    hemi_data, x_range
                )

                amp_y_kwargs = dict(
                    title_text="Amplitude (mA)",
                    title_font=dict(size=10),
                    tickfont=dict(size=10),
                    row=amp_row,
                    col=1,
                    **amp_axis_params,
                )
                fig.update_yaxes(**amp_y_kwargs)

                # Suppress x-axis tick labels on all intermediate rows since
                # x-axes are shared
                fig.update_xaxes(showticklabels=False, row=lfp_row, col=1)
                if amp_row == total_rows:
                    xaxis_kwargs = dict(
                        title_text="Date Time", showticklabels=True
                    )
                    if rangebreaks_list:
                        xaxis_kwargs["tickangle"] = 0
                        xaxis_kwargs["nticks"] = 9
                        xaxis_kwargs["tickformatstops"] = [
                            dict(
                                dtickrange=[None, 86400000],
                                value="%H:%M<br>%b %d",
                            ),
                            dict(
                                dtickrange=[86400000, None],
                                value="%b %d<br>%Y",
                            ),
                        ]
                    if show_rangeslider:
                        # yaxis fixed range hides any data traces from inside
                        # the slider,
                        # keeping the scrubber clean, neutral, and uncluttered
                        xaxis_kwargs["rangeslider"] = dict(
                            visible=True,
                            thickness=0.06,
                            yaxis=dict(
                                rangemode="fixed", range=[-99999, -99998]
                            ),
                            bgcolor="rgba(240, 244, 250, 0.7)",
                            bordercolor="rgba(0, 0, 0, 0.12)",
                            borderwidth=1,
                        )
                    if x_range:
                        xaxis_kwargs["range"] = [x_range[0], x_range[1]]
                        xaxis_kwargs["tickmode"] = "auto"
                    else:
                        if full_padded_range:
                            xaxis_kwargs["range"] = full_padded_range
                        if anchor_tickvals and anchor_ticktext:
                            xaxis_kwargs["tickmode"] = "array"
                            xaxis_kwargs["tickvals"] = anchor_tickvals
                            xaxis_kwargs["ticktext"] = anchor_ticktext
                            xaxis_kwargs["tickangle"] = 0
                    fig.update_xaxes(**xaxis_kwargs, row=amp_row, col=1)
                else:
                    fig.update_xaxes(showticklabels=False, row=amp_row, col=1)
            if not x_range and full_padded_range:
                fig.update_xaxes(range=full_padded_range)
        else:
            xaxis_kwargs = dict(
                title="Date Time",
                tickangle=0 if (rangebreaks_list or anchor_tickvals) else 45,
            )
            if rangebreaks_list:
                xaxis_kwargs["nticks"] = 9
                xaxis_kwargs["tickformatstops"] = [
                    dict(
                        dtickrange=[None, 86400000],
                        value="%H:%M<br>%b %d",
                    ),
                    dict(
                        dtickrange=[86400000, None],
                        value="%b %d<br>%Y",
                    ),
                ]
            if show_rangeslider:
                xaxis_kwargs["rangeslider"] = dict(
                    visible=True,
                    thickness=0.06,
                    yaxis=dict(rangemode="fixed", range=[-99999, -99998]),
                    bgcolor="rgba(240, 244, 250, 0.7)",
                    bordercolor="rgba(0, 0, 0, 0.12)",
                    borderwidth=1,
                )
            if x_range:
                xaxis_kwargs["range"] = [x_range[0], x_range[1]]
                xaxis_kwargs["tickmode"] = "auto"
            else:
                if full_padded_range:
                    xaxis_kwargs["range"] = full_padded_range
                if anchor_tickvals and anchor_ticktext:
                    xaxis_kwargs["tickmode"] = "array"
                    xaxis_kwargs["tickvals"] = anchor_tickvals
                    xaxis_kwargs["ticktext"] = anchor_ticktext
                    xaxis_kwargs["tickangle"] = 0

            lfp_axis_params = self._compute_combined_lfp_axis_params(
                plotting_data, x_range, show_thresholds=show_thresholds
            )
            yaxis_kwargs = dict(
                title=dict(text="LFP (a.u.)", font=dict(color="black")),
                tickfont=dict(color="black"),
                **lfp_axis_params,
            )

            amp_axis_params = self._compute_combined_amp_axis_params(
                plotting_data, x_range
            )
            yaxis2_kwargs = dict(
                title=dict(text="Amplitude (mA)", font=dict(color="black")),
                tickfont=dict(color="black"),
                overlaying="y",
                side="right",
                **amp_axis_params,
            )

            fig.update_layout(
                title="LFP and Amplitude Trends",
                xaxis=xaxis_kwargs,
                yaxis=yaxis_kwargs,
                yaxis2=yaxis2_kwargs,
                showlegend=show_legend,
                legend=dict(
                    title="Legend",
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.2,
                )
                if show_legend
                else dict(visible=False),
                height=600,
                hovermode="x unified",
            )

        if rangebreaks_list:
            fig.update_xaxes(rangebreaks=rangebreaks_list)

        if chart_key == "lfp_timeline_trend_chart":
            st.session_state[KEY_LFP_FIG_CACHE_KEY] = fig_cache_key
            st.session_state[KEY_LFP_CACHED_BASE_FIG] = fig
            st.session_state["_lfp_cached_x_meta"] = x_axis_meta
        _apply_event_markers_in_place(fig)
        if render_chart:
            self._render_and_capture_plotly(
                fig, width="stretch", key=chart_key, config=PLOTLY_CONFIG
            )
        return fig

    @staticmethod
    def _build_lfp_subplot_title(
        hemi_name: str, hemi_data=None, x_range=None
    ) -> str:
        """Build LFP subplot title with active sensing contact/FOI or shift."""
        epochs = (
            DataProcessor.summarize_sensing_epochs(hemi_data, x_range=x_range)
            if isinstance(hemi_data, dict)
            else []
        )
        hemi_disp = html.escape(f"{hemi_name} LFP")
        ui_frags = load_html_fragments("templates/ui_components.html")
        if len(epochs) == 1:
            lbl = html.escape(str(epochs[0].get("label", "")))
            if lbl:
                return render_html_template(
                    ui_frags["plotly_subplot_title_single"],
                    hemi_disp=hemi_disp,
                    lbl=lbl,
                )
        elif len(epochs) >= 2:
            shift_str = " → ".join(
                html.escape(str(ep.get("label", "")))
                for ep in epochs
                if ep.get("label")
            )
            if shift_str:
                reprog_lbl = html.escape("Reprogrammed:")
                return render_html_template(
                    ui_frags["plotly_subplot_title_reprog"],
                    hemi_disp=hemi_disp,
                    reprog_lbl=reprog_lbl,
                    shift_str=shift_str,
                )
        return f"<b>{hemi_disp}</b>"

    @staticmethod
    def _extract_finite_timeline_timestamps(
        plotting_data, all_datetimes
    ) -> list[pd.Timestamp]:
        """Extract sorted UTC timestamps where LFP or Amplitude exists."""
        ts_set: set[pd.Timestamp] = set()
        for h_item in plotting_data or []:
            if not isinstance(h_item, dict):
                continue
            dt_seq = h_item.get("DateTime") or []
            lfp_seq = h_item.get("LFP") or []
            amp_seq = h_item.get("Amplitude") or []
            for idx, dt_item in enumerate(dt_seq):
                if dt_item is None or pd.isna(dt_item):
                    continue
                lfp_v = lfp_seq[idx] if idx < len(lfp_seq) else None
                amp_v = amp_seq[idx] if idx < len(amp_seq) else None
                has_lfp = lfp_v is not None and not pd.isna(lfp_v)
                has_amp = amp_v is not None and not pd.isna(amp_v)
                if not (has_lfp or has_amp):
                    continue
                try:
                    ts = pd.Timestamp(dt_item)
                    ts = (
                        ts.tz_convert("UTC")
                        if ts.tzinfo is not None
                        else ts.tz_localize("UTC")
                    )
                    ts_set.add(ts)
                except (TypeError, ValueError):
                    continue

        if not ts_set:
            for dt_item in all_datetimes or []:
                if dt_item is None or pd.isna(dt_item):
                    continue
                try:
                    ts = pd.Timestamp(dt_item)
                    ts = (
                        ts.tz_convert("UTC")
                        if ts.tzinfo is not None
                        else ts.tz_localize("UTC")
                    )
                    ts_set.add(ts)
                except (TypeError, ValueError):
                    continue
        return sorted(ts_set)

    _COLLAPSED_GAP_PAD_HOURS = 9.0
    _COLLAPSED_GAP_SPAN_FRAC = 0.10

    @classmethod
    def _compute_collapsed_gap_breaks(
        cls,
        plotting_data,
        all_datetimes,
        min_break_hours: float = 48.0,
    ) -> tuple[list[dict], list[tuple[str, str]]]:
        """Compute Plotly rangebreaks and gap spans from finite points.

        Excludes None-valued gap-bridge midpoint sentinels inserted by
        prepare_lfp_plot_data so each inter-visit gap collapses into a compact
        neutral cool-slate unrecorded interval band (~18h total cushion).
        """
        ts_sorted = cls._extract_finite_timeline_timestamps(
            plotting_data, all_datetimes
        )
        max_pad = pd.Timedelta(hours=cls._COLLAPSED_GAP_PAD_HOURS)
        min_break_span = pd.Timedelta(hours=float(min_break_hours))
        rangebreaks_list: list[dict] = []
        gap_spans: list[tuple[str, str]] = []
        for g_idx in range(len(ts_sorted) - 1):
            t_prev = ts_sorted[g_idx]
            t_next = ts_sorted[g_idx + 1]
            span = t_next - t_prev
            if span > min_break_span:
                gap_pad = min(max_pad, span * cls._COLLAPSED_GAP_SPAN_FRAC)
                b_start = (t_prev + gap_pad).isoformat()
                b_end = (t_next - gap_pad).isoformat()
                rangebreaks_list.append({"bounds": [b_start, b_end]})
                gap_spans.append((t_prev.isoformat(), t_next.isoformat()))
        return rangebreaks_list, gap_spans

    @classmethod
    def _compute_timeline_x_axis_anchors(
        cls,
        plotting_data,
        all_datetimes,
        collapse_gaps: bool = True,
        min_break_hours: float = 48.0,
    ) -> dict:
        """Compute padded x-range and non-colliding edge/visit ticks.

        Guarantees the exact recording start date and exact recording end date
        are always rendered on the x-axis alongside episode boundary dates.
        """
        ts_sorted = cls._extract_finite_timeline_timestamps(
            plotting_data, all_datetimes
        )
        if len(ts_sorted) < 2:
            return {"full_range": None, "tickvals": [], "ticktext": []}

        min_break_span = pd.Timedelta(hours=float(min_break_hours))
        max_pad = pd.Timedelta(hours=cls._COLLAPSED_GAP_PAD_HOURS)
        episodes: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        collapsed_cuts: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
        ep_start = ts_sorted[0]
        for idx in range(len(ts_sorted) - 1):
            t_prev = ts_sorted[idx]
            t_next = ts_sorted[idx + 1]
            span = t_next - t_prev
            if collapse_gaps and span > min_break_span:
                episodes.append((ep_start, t_prev))
                gap_pad = min(max_pad, span * cls._COLLAPSED_GAP_SPAN_FRAC)
                cut_s = t_prev + gap_pad
                cut_e = t_next - gap_pad
                cut_sec = max(0.0, (cut_e - cut_s).total_seconds())
                collapsed_cuts.append((cut_s, cut_e, cut_sec))
                ep_start = t_next
        episodes.append((ep_start, ts_sorted[-1]))

        t0 = ts_sorted[0]

        def _vis_sec(ts_val: pd.Timestamp) -> float:
            raw_s = (ts_val - t0).total_seconds()
            sub_s = sum(
                c_dur for _, c_e, c_dur in collapsed_cuts if ts_val >= c_e
            )
            return raw_s - sub_s

        vis_total = max(_vis_sec(ts_sorted[-1]), 60.0)
        is_short = (ts_sorted[-1] - ts_sorted[0]) < pd.Timedelta(hours=36)
        pad_sec = (
            max(600.0, vis_total * 0.025)
            if is_short
            else max(3600.0 * 4.0, vis_total * 0.018)
        )
        edge_pad = pd.Timedelta(seconds=pad_sec)
        full_range = [
            (ts_sorted[0] - edge_pad).isoformat(),
            (ts_sorted[-1] + edge_pad).isoformat(),
        ]

        candidates: list[pd.Timestamp] = [ts_sorted[0]]
        for ep_s, ep_e in episodes:
            candidates.append(ep_s)
            ep_vis = max(0.0, _vis_sec(ep_e) - _vis_sec(ep_s))
            ep_frac = ep_vis / vis_total
            if ep_frac >= 0.20:
                n_div = max(2, min(6, int(round(ep_frac / 0.13))))
                for k_div in range(1, n_div):
                    candidates.append(ep_s + (ep_e - ep_s) * (k_div / n_div))
            candidates.append(ep_e)
        candidates.append(ts_sorted[-1])

        dedup_sorted = sorted(set(candidates), key=_vis_sec)
        min_frac_gap = 0.072
        kept: list[pd.Timestamp] = [dedup_sorted[0]]
        last_ts = dedup_sorted[-1]
        for cand in dedup_sorted[1:-1]:
            if (_vis_sec(cand) - _vis_sec(kept[-1])) / vis_total < min_frac_gap:
                continue
            if (_vis_sec(last_ts) - _vis_sec(cand)) / vis_total < min_frac_gap:
                continue
            kept.append(cand)
        kept.append(last_ts)

        fmt = "%H:%M<br>%b %d" if is_short else "%b %d<br>%Y"
        tickvals = [t.isoformat() for t in kept]
        ticktext = [t.strftime(fmt) for t in kept]
        return {
            "full_range": full_range,
            "tickvals": tickvals,
            "ticktext": ticktext,
        }

    @staticmethod
    def _build_bilateral_residency_html(
        hemi_map: dict,
        colorblind_safe: bool | None = None,
    ) -> str:
        """Render side-by-side bilateral threshold zone residency cards."""
        cb_safe = (
            is_colorblind_safe_active()
            if colorblind_safe is None
            else bool(colorblind_safe)
        )
        ordered_keys = sorted(
            hemi_map.keys(),
            key=lambda h_k: (0 if str(h_k).lower().startswith("l") else 1, h_k),
        )
        regime_labels = {
            "closed_loop_adbs": "Observed Closed-Loop aDBS",
            "simulated_custom_on_adbs": "Simulated Candidate Bounds",
            "reprogrammed_closed_loop_adbs": "Multi-Epoch aDBS Projection",
            "mixed_cdbs_adbs": "Mixed cDBS + aDBS Projection",
            "counterfactual_cdbs": "Open-Loop cDBS Projection",
        }
        cards: list[str] = []
        for hemi in ordered_keys:
            h_info = hemi_map[hemi]
            is_left = str(hemi).lower().startswith("l")
            hemi_mod = "left" if is_left else "right"
            hemi_short = "L" if is_left else "R"
            awake_d = h_info.get("daytime_awake", {})
            all_d = h_info.get("all_24h", {})
            sleep_d = h_info.get("night_sleep", {})
            up_t = float(h_info.get("upper_threshold", 0.0))
            lo_t = float(h_info.get("lower_threshold", 0.0))
            regime = str(h_info.get("operating_regime") or "closed_loop_adbs")
            is_sim = bool(
                h_info.get("is_simulated", regime != "closed_loop_adbs")
            )
            regime_raw = regime_labels.get(
                regime,
                "Open-Loop cDBS Projection"
                if is_sim
                else "Observed Closed-Loop aDBS",
            )
            regime_lbl = html.escape(tr_text(regime_raw))
            regime_pill_cls = (
                "dbs-residency-regime-pill dbs-residency-regime-pill--projected"
                if is_sim
                else (
                    "dbs-residency-regime-pill "
                    "dbs-residency-regime-pill--observed"
                )
            )
            src_lbl = html.escape(
                tr_text(str(h_info.get("threshold_source", "Thresholds")))
            )
            mon_lbl = tr_text(
                str(h_info.get("monitor_band_label") or "").strip()
            )
            meta_txt = tr_text(f"Lower {lo_t:.1f} · Upper {up_t:.1f} a.u.")
            if mon_lbl:
                meta_txt += f" · {mon_lbl}"
            meta_esc = html.escape(meta_txt)

            has_awake = int(awake_d.get("n_samples", 0) or 0) > 0
            p_blw = (
                max(0.0, float(awake_d.get("pct_below", 0.0)))
                if has_awake
                else 0.0
            )
            p_btw = (
                max(0.0, float(awake_d.get("pct_between", 0.0)))
                if has_awake
                else 0.0
            )
            p_abv = (
                max(0.0, float(awake_d.get("pct_above", 0.0)))
                if has_awake
                else 0.0
            )
            tot_p = max(1e-6, p_blw + p_btw + p_abv)
            w_blw = (100.0 * p_blw / tot_p) if has_awake else 0.0
            w_btw = (100.0 * p_btw / tot_p) if has_awake else 0.0
            w_abv = (100.0 * p_abv / tot_p) if has_awake else 0.0
            val_blw_txt = f"{p_blw:.1f}%" if has_awake else "—"
            val_btw_txt = f"{p_btw:.1f}%" if has_awake else "—"
            val_abv_txt = f"{p_abv:.1f}%" if has_awake else "—"

            contemp_d = h_info.get("contemporaneous_24h") or {}
            n_contemp = int(contemp_d.get("n_samples", 0) or 0)
            n_cl_bins = int(
                h_info.get("n_closed_loop_bins", n_contemp) or n_contemp
            )
            contemp_html = ""
            if (
                regime in ("reprogrammed_closed_loop_adbs", "mixed_cdbs_adbs")
                and n_contemp > 0
            ):
                c_blw = float(contemp_d.get("pct_below", 0.0))
                c_btw = float(contemp_d.get("pct_between", 0.0))
                c_abv = float(contemp_d.get("pct_above", 0.0))
                contemp_line = tr_text(
                    "Contemporaneous per-epoch hardware residency: "
                    f"{c_blw:.1f}% below · {c_btw:.1f}% hold · "
                    f"{c_abv:.1f}% above ({n_cl_bins} closed-loop bins)."
                )
                contemp_html = (
                    '<div class="dbs-residency-contemp-note">'
                    f"{html.escape(contemp_line)}"
                    "</div>"
                )

            guidance_raw = (
                str(h_info.get("clinical_guidance") or "")
                .replace("✓", "")
                .strip()
            )
            cal_note_lbl = html.escape(tr_text("Calibration Note:"))
            guidance_loc = (
                html.escape(tr_text(guidance_raw))
                .replace("Imin", "I<sub>min</sub>")
                .replace("Imax", "I<sub>max</sub>")
            )
            guidance_html = (
                (
                    '<div class="dbs-residency-guidance">'
                    f"<b>{cal_note_lbl}</b> {guidance_loc}"
                    "</div>"
                )
                if guidance_raw
                else ""
            )

            hemi_hdr_txt = html.escape(tr_text(f"{hemi} Hemisphere"))
            awake_hdr_txt = html.escape(
                tr_text("Daytime Awake Distribution (08:00–22:00)")
            )
            awake_n_txt = html.escape(
                tr_text(f"n = {int(awake_d.get('n_samples', 0))} bins")
            )
            if is_sim:
                blw_hdr_txt = html.escape(tr_text("Below Lower"))
                hld_hdr_txt = html.escape(tr_text("Hold Band"))
                abv_hdr_txt = html.escape(tr_text("Above Upper"))
            else:
                blw_hdr_txt = html.escape(tr_text("Below · Ramp ↓"))
                hld_hdr_txt = html.escape(tr_text("Target Hold"))
                abv_hdr_txt = html.escape(tr_text("Above · Ramp ↑"))
            slp_hdr_txt = html.escape(tr_text("Nocturnal Sleep"))
            slp_pct = float(sleep_d.get("pct_below", 0.0))
            slp_blw_txt = html.escape(tr_text(f"{slp_pct:.1f}% Below Lower"))
            slp_n_txt = html.escape(
                tr_text(f"{int(sleep_d.get('n_samples', 0))} night bins")
            )
            ui_frags = load_html_fragments("templates/ui_components.html")
            cards.append(
                render_html_template(
                    ui_frags["residency_hemi_card"],
                    hemi_mod=hemi_mod,
                    hemi_short=hemi_short,
                    hemi_hdr_txt=hemi_hdr_txt,
                    regime_pill_cls=regime_pill_cls,
                    regime_lbl=regime_lbl,
                    src_lbl=src_lbl,
                    meta_esc=meta_esc,
                    awake_hdr_txt=awake_hdr_txt,
                    awake_n_txt=awake_n_txt,
                    w_blw=f"{w_blw:.2f}",
                    w_btw=f"{w_btw:.2f}",
                    w_abv=f"{w_abv:.2f}",
                    blw_hdr_txt=blw_hdr_txt,
                    val_blw_txt=val_blw_txt,
                    pct_blw_24h=f"{float(all_d.get('pct_below', 0.0)):.1f}",
                    lo_t_int=f"{lo_t:.0f}",
                    hld_hdr_txt=hld_hdr_txt,
                    val_btw_txt=val_btw_txt,
                    pct_btw_24h=f"{float(all_d.get('pct_between', 0.0)):.1f}",
                    up_t_int=f"{up_t:.0f}",
                    abv_hdr_txt=abv_hdr_txt,
                    val_abv_txt=val_abv_txt,
                    pct_abv_24h=f"{float(all_d.get('pct_above', 0.0)):.1f}",
                    slp_hdr_txt=slp_hdr_txt,
                    slp_blw_txt=slp_blw_txt,
                    slp_n_txt=slp_n_txt,
                    contemp_html=contemp_html,
                    guidance_html=guidance_html,
                )
            )
        bento_cls = (
            "dbs-residency-bento dbs-residency-bento--cvd"
            if cb_safe
            else "dbs-residency-bento"
        )
        return f'<div class="{bento_cls}">{"".join(cards)}</div>'

    def adjust_color_brightness(self, color, factor):
        """
        Lighten or darken a color by a given factor.
        color: hex, rgb, or rgba string
        factor: <1 darken, >1 lighten
        """

        if color.startswith("rgba("):
            parts = [p.strip() for p in color[5:-1].split(",")]
            rgb = [int(float(x)) for x in parts[:3]]
        elif color.startswith("rgb"):
            parts = [p.strip() for p in color[4:-1].split(",")]
            rgb = [int(float(x)) for x in parts[:3]]
        elif color.startswith("#"):
            rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        else:
            # fallback to named color
            rgb = [int(x * 255) for x in to_rgb(color)]
        h, l, s = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
        l = max(0, min(1, l * factor))
        r, g, b = colorsys.hls_to_rgb(h, l, s)
        return f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"

    def to_rgba(self, color, alpha=1.0):
        """
        Convert a color string (hex or rgb) to rgba with the given alpha.
        """
        if color.startswith("rgba"):
            return color  # Already rgba
        if color.startswith("rgb"):
            rgb = color[4:-1]
            return f"rgba({rgb},{alpha})"
        if color.startswith("#"):
            rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
            return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})"
        # fallback to named color using matplotlib
        rgb = [int(x * 255) for x in to_rgb(color)]
        return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})"

    def generate_event_color_map(self, plot_data):
        """

        Generate solid color maps for left and right hemispheres.
        Events with the same name get similar shades, different names are
        farther apart.
        Returns a dict: (event_name, event_id, hemisphere) -> color

        """

        # Okabe-Ito color-vision-safe qualitative subsets per hemisphere
        base_left_colors = (
            "#0072B2",
            "#009E73",
            "#56B4E9",
            "#334155",
            "#0F766E",
        )
        base_right_colors = (
            "#D55E00",
            "#E69F00",
            "#CC79A7",
            "#0072B2",
            "#334155",
        )
        event_groups = defaultdict(list)
        for d in plot_data:
            event_groups[d["EventName"]].append(d["EventID"])

        event_names = list(event_groups.keys())
        color_map = {}

        for i, event_name in enumerate(event_names):
            event_ids = sorted(set(event_groups[event_name]))
            n_ids = len(event_ids)
            left_base = base_left_colors[i % len(base_left_colors)]
            right_base = base_right_colors[i % len(base_right_colors)]
            for j, event_id in enumerate(event_ids):
                # For multiple IDs per event name, slightly adjust the color
                # brightness
                if n_ids > 1:
                    # Use a helper to lighten/darken the base color
                    left_color = self.adjust_color_brightness(
                        left_base, 1 - 0.15 * (j - (n_ids - 1) / 2)
                    )
                    right_color = self.adjust_color_brightness(
                        right_base, 1 - 0.15 * (j - (n_ids - 1) / 2)
                    )
                else:
                    left_color = left_base
                    right_color = right_base
                color_map[(event_name, event_id, "Left")] = left_color
                color_map[(event_name, event_id, "Right")] = right_color

        return color_map

    def display_lfp_frequency(
        self, plot_data, key_prefix: str = "lfp_freq_snap"
    ):
        """

        Plot Patient Event Frequency Snapshot (PSD) spectra organized into
        Left/Right
        hemisphere panels with interactive Event Type filtering and Mean ± 1 SD
        group
        envelope mode so multi-event datasets are never squeezed or cluttered.

        """
        if not plot_data:
            st.info(
                "No LFP Frequency Snapshot Event spectra available to plot."
            )
            return go.Figure()

        all_event_names = sorted(
            {str(d.get("EventName", "Unknown")) for d in plot_data}
        )
        ctrl_col1, ctrl_col2 = st.columns([2, 2])
        with ctrl_col1:
            sel_events = st.multiselect(
                "Filter by Event Type",
                options=all_event_names,
                default=all_event_names,
                key=f"{key_prefix}_fft_ev_type_filter_{len(plot_data)}",
            )
            if (
                not isinstance(sel_events, (list, tuple, set))
                or len(sel_events) == 0
            ):
                sel_events = all_event_names
        filtered_data = [
            d
            for d in plot_data
            if str(d.get("EventName", "Unknown")) in sel_events
        ]
        if not filtered_data:
            filtered_data = list(plot_data)

        default_mode_idx = 0 if len(filtered_data) > 6 else 1
        with ctrl_col2:
            disp_mode = st.radio(
                "Spectrum Display Mode",
                options=[
                    "Mean ± 1 SD by Event Type (Recommended for >6 events)",
                    "Individual Event Spectra",
                ],
                index=default_mode_idx,
                horizontal=True,
                key=f"{key_prefix}_fft_ev_disp_mode_{len(plot_data)}",
            )
            if not isinstance(disp_mode, str):
                disp_mode = (
                    "Mean ± 1 SD by Event Type (Recommended for >6 events)"
                    if default_mode_idx == 0
                    else "Individual Event Spectra"
                )

        present_hemis = [
            h
            for h in ["Left", "Right"]
            if any(
                str(d.get("Hemisphere", "")).capitalize() == h
                for d in filtered_data
            )
        ]
        if not present_hemis:
            present_hemis = ["Left"]

        n_cols = len(present_hemis)
        fig = make_subplots(
            rows=1,
            cols=n_cols,
            subplot_titles=[
                f"<b>{h} Hemisphere — Event FFT Spectra</b>"
                for h in present_hemis
            ],
            shared_yaxes=False,
            horizontal_spacing=0.08,
        )

        event_color_map = self.generate_event_color_map(filtered_data)
        group_palette = [
            "#2563EB",
            "#DC2626",
            "#059669",
            "#D97706",
            "#7C3AED",
            "#0891B2",
            "#BE185D",
            "#4F46E5",
        ]

        if str(disp_mode).startswith("Mean"):
            for col_idx, hemi in enumerate(present_hemis, start=1):
                hemi_items = [
                    d
                    for d in filtered_data
                    if str(d.get("Hemisphere", "")).capitalize() == hemi
                ]
                for ev_idx, ev_name in enumerate(
                    sorted(
                        {str(d.get("EventName", "Unknown")) for d in hemi_items}
                    )
                ):
                    ev_group = [
                        d
                        for d in hemi_items
                        if str(d.get("EventName", "Unknown")) == ev_name
                    ]
                    base_col = group_palette[ev_idx % len(group_palette)]
                    # Faint individual background curves
                    for d in ev_group:
                        fig.add_trace(
                            go.Scatter(
                                x=d["Frequency"],
                                y=d["FFTBinData"],
                                mode="lines",
                                name=f"{ev_name} (individual)",
                                line=dict(
                                    color=self.to_rgba(base_col, alpha=0.22),
                                    width=1.0,
                                ),
                                connectgaps=False,
                                showlegend=False,
                                hovertemplate=(
                                    "<b>"
                                    f"{d.get('EventName', '')}"
                                    " ("
                                    f"{hemi}"
                                    ")</b><br>Date: "
                                    f"{d.get('DateTime', '')}"
                                    " | ID: "
                                    f"{d.get('EventID', '')}"
                                    "<br>Freq: %{x:.2f} Hz | Amplitude: "
                                    "%{y:.3f} a.u.<extra></extra>"
                                ),
                            ),
                            row=1,
                            col=col_idx,
                        )
                    # Compute group Mean ± 1 SD envelope (masking NaNs so
                    # fill='toself' never draws a diagonal wedge)
                    try:
                        freq_ref = np.asarray(
                            ev_group[0]["Frequency"], dtype=float
                        )
                        mat = np.vstack(
                            [
                                np.array(
                                    [
                                        np.nan if v is None else float(v)
                                        for v in d["FFTBinData"]
                                    ],
                                    dtype=float,
                                )
                                for d in ev_group
                                if len(d["FFTBinData"]) == len(freq_ref)
                            ]
                        )
                        col_valid = np.any(np.isfinite(mat), axis=0)
                        mean_y = np.full(mat.shape[1], np.nan, dtype=float)
                        std_y = np.zeros(mat.shape[1], dtype=float)
                        if np.any(col_valid):
                            mean_y[col_valid] = np.nanmean(
                                mat[:, col_valid], axis=0
                            )
                            if mat.shape[0] > 1:
                                std_y[col_valid] = np.nanstd(
                                    mat[:, col_valid], axis=0
                                )
                        valid = (
                            np.isfinite(freq_ref)
                            & np.isfinite(mean_y)
                            & np.isfinite(std_y)
                        )
                        if mat.shape[0] > 1 and np.any(valid):
                            idx_valid = np.where(valid)[0]
                            splits = np.where(np.diff(idx_valid) > 1)[0] + 1
                            for seg_idx in np.split(idx_valid, splits):
                                if len(seg_idx) >= 2:
                                    f_seg = freq_ref[seg_idx]
                                    up_seg = (mean_y + std_y)[seg_idx]
                                    lo_seg = np.maximum(0.0, mean_y - std_y)[
                                        seg_idx
                                    ]
                                    fig.add_trace(
                                        go.Scatter(
                                            x=np.concatenate(
                                                [f_seg, f_seg[::-1]]
                                            ),
                                            y=np.concatenate(
                                                [up_seg, lo_seg[::-1]]
                                            ),
                                            fill="toself",
                                            fillcolor=self.to_rgba(
                                                base_col, alpha=0.18
                                            ),
                                            line=dict(
                                                color="rgba(255,255,255,0)"
                                            ),
                                            hoverinfo="skip",
                                            showlegend=False,
                                        ),
                                        row=1,
                                        col=col_idx,
                                    )
                        fig.add_trace(
                            go.Scatter(
                                x=freq_ref,
                                y=mean_y,
                                mode="lines",
                                connectgaps=False,
                                name=(
                                    f"{ev_name}"
                                    " ("
                                    f"{hemi}"
                                    ", n="
                                    f"{mat.shape[0]}"
                                    " Mean ± SD)"
                                ),
                                line=dict(color=base_col, width=2.6),
                                hovertemplate=(
                                    "<b>"
                                    f"{ev_name}"
                                    " ("
                                    f"{hemi}"
                                    ", n="
                                    f"{mat.shape[0]}"
                                    ")</b><br>Freq: %{x:.2f} Hz | Mean "
                                    "Amplitude: %{y:.3f} a.u.<extra></"
                                    "extra>"
                                ),
                            ),
                            row=1,
                            col=col_idx,
                        )
                    except (
                        AttributeError,
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                        ZeroDivisionError,
                        FloatingPointError,
                    ):
                        pass
        else:
            use_area_fill = len(filtered_data) <= 4
            for d in filtered_data:
                hemi = str(d.get("Hemisphere", "Left")).capitalize()
                col_idx = (
                    present_hemis.index(hemi) + 1
                    if hemi in present_hemis
                    else 1
                )
                color = event_color_map.get(
                    (d["EventName"], d["EventID"], hemi), "#2563EB"
                )
                src_tag = f" [{d['SourceFile']}]" if d.get("SourceFile") else ""
                fig.add_trace(
                    go.Scatter(
                        x=d["Frequency"],
                        y=d["FFTBinData"],
                        mode="lines",
                        name=(
                            f"{d['DateTime']}"
                            " | #"
                            f"{d['EventID']}"
                            " | "
                            f"{d['EventName']}"
                            " ("
                            f"{hemi[0]}"
                            ")"
                            f"{src_tag}"
                        ),
                        line=dict(color=color, width=1.6),
                        connectgaps=False,
                        fill="tozeroy" if use_area_fill else None,
                        fillcolor=self.to_rgba(color, alpha=0.10)
                        if use_area_fill
                        else None,
                        hovertemplate=(
                            "<b>"
                            f"{d.get('EventName', '')}"
                            " ("
                            f"{hemi}"
                            ")</b><br>Date: "
                            f"{d.get('DateTime', '')}"
                            " | Event #"
                            f"{d.get('EventID', '')}"
                            f"{src_tag}"
                            "<br>Freq: %{x:.2f} Hz | Amplitude: %{y:.3f} "
                            "a.u.<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=col_idx,
                )

        snap_spec = resolve_biomarker_band_spec(
            SessionStateStore(st.session_state).get_default_band_code()
        )
        v_lo_snap = float(snap_spec.f_low)
        v_hi_snap = float(snap_spec.f_high)
        v_lbl_snap = str(snap_spec.label)
        for col_idx in range(1, n_cols + 1):
            fig.add_vrect(
                x0=v_lo_snap,
                x1=v_hi_snap,
                fillcolor="rgba(124, 58, 237, 0.07)",
                line_width=0,
                annotation_text=v_lbl_snap,
                annotation_position="top right",
                annotation_font=dict(size=10, color="#6D28D9"),
                row=1,
                col=col_idx,
            )
            fig.update_xaxes(
                title_text="Frequency (Hz)", range=[0, 100], row=1, col=col_idx
            )
            fig.update_yaxes(
                title_text="Amplitude (a.u.)" if col_idx == 1 else "",
                row=1,
                col=col_idx,
            )

        fig.update_layout(
            template="plotly_white",
            title="Patient Event Frequency Snapshot Spectra",
            showlegend=True,
            height=520,
            margin=dict(t=65, b=95, l=55, r=25),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                font=dict(size=10),
            ),
        )

        self._render_and_capture_plotly(fig, width="stretch")
        return fig

    def display_lfp_subplots_toggle(self, key: str) -> bool:
        """
        Display a checkbox to toggle LFP subplots.
        Returns True if checked (default), False otherwise.
        """
        return st.checkbox(
            "Show LFP/Amplitude as vertical subplots",
            value=True,
            key=key + "_lfp_subplots_toggle",
        )

    def display_lfp_threshold_toggle(self, key: str) -> bool:
        """
        Display a checkbox to toggle threshold lines display on LFP trend plots.
        Returns True if checked (default), False otherwise.
        """
        return st.checkbox(
            "Show sensing threshold lines on plot",
            value=True,
            key=key + "_lfp_threshold_toggle",
        )

    def display_lfp_rolling_trend_toggle(self, key: str) -> bool:
        """

        Display a checkbox to toggle smoothed baseline trendline overlay on LFP
        trend plots.
        Returns True if checked (default), False otherwise.

        """
        return st.checkbox(
            "Show smoothed baseline trendline overlay",
            value=True,
            key=key + "_lfp_rolling_trend_toggle",
        )

    def display_lfp_smoothing_controls(
        self, key: str = "smoothing", inline: bool = False
    ):
        """
        Display controls for adjusting rolling baseline smoothing parameters.
        Returns tuple of (window_str, method_str), e.g. ("24h", "median").
        """

        def _render_controls():
            c1, c2 = st.columns(2)
            with c1:
                window_label = st.selectbox(
                    "Smoothing Window Span:",
                    [
                        "24 Hours (1 Day - Circadian Default)",
                        "6 Hours (Medication cycle / Fast)",
                        "12 Hours (Half-day diurnal)",
                        "48 Hours (2 Days - Multi-day)",
                        "7 Days (1 Week - Long-term macro)",
                    ],
                    index=0,
                    key=key + "_smooth_window",
                    help=(
                        "Temporal window duration over which the rolling "
                        "baseline is aggregated."
                    ),
                )
            with c2:
                method_label = st.selectbox(
                    "Smoothing Aggregation Method:",
                    [
                        "Median (Robust to artifact spikes & noise)",
                        "Mean (Standard moving average)",
                    ],
                    index=0,
                    key=key + "_smooth_method",
                    help=(
                        "Median filters out transient movement/speech "
                        "artifacts; Mean computes linear moving average."
                    ),
                )
            return window_label, method_label

        if inline:
            window_label, method_label = _render_controls()
        else:
            with st.expander(
                ":material/settings: Adjust Baseline Smoothing Parameters",
                expanded=False,
            ):
                window_label, method_label = _render_controls()

        window_map = {
            "6 Hours (Medication cycle / Fast)": "6h",
            "12 Hours (Half-day diurnal)": "12h",
            "24 Hours (1 Day - Circadian Default)": "24h",
            "48 Hours (2 Days - Multi-day)": "48h",
            "7 Days (1 Week - Long-term macro)": "7d",
        }
        method_map = {
            "Median (Robust to artifact spikes & noise)": "median",
            "Mean (Standard moving average)": "mean",
        }
        return window_map.get(window_label, "24h"), method_map.get(
            method_label, "median"
        )

    @staticmethod
    def _add_event_window_overlays(fig, pre_window, post_window, colorblind):
        """Shade analysis windows and keep their labels apart in plot space."""
        windows = (
            (
                pre_window,
                "rgba(100, 116, 139, 0.09)",
                "#475569",
                f"Pre-event baseline<br>({pre_window[0]}–{pre_window[1]} min)",
                0,
                "left",
            ),
            (
                post_window,
                "rgba(0, 158, 115, 0.11)"
                if colorblind
                else "rgba(16, 185, 129, 0.09)",
                "#0F766E" if colorblind else "#065F46",
                "Post-event window<br>"
                f"(+{post_window[0]}–+{post_window[1]} min)",
                1,
                "right",
            ),
        )
        for window, fill, color, label, x_pos, anchor in windows:
            fig.add_vrect(
                x0=float(window[0]),
                x1=float(window[1]),
                fillcolor=fill,
                line_width=0,
                layer="below",
            )
            # Do not anchor long labels to the nearby window boundaries.
            # Separate paper anchors and two lines keep translated text apart.
            fig.add_annotation(
                text=label,
                x=x_pos,
                xref="paper",
                y=1,
                yref="paper",
                xanchor=anchor,
                yanchor="top",
                align=anchor,
                showarrow=False,
                font=dict(size=10, color=color),
            )

    def display_adbs_threshold_residency_and_event_response(
        self,
        plotting_data: list,
        selected_events: pd.DataFrame = None,
        all_events=None,
        x_range=None,
        key: str = "lfp_adbs_res",
    ):
        """

        Adaptive DBS Threshold Zone Residency (% Time Above / Between / Below)
        & Medication Event-Triggered LFP Response Curve (-30 min to +180 min).

        """
        if not plotting_data:
            return None

        res_default = DataProcessor.compute_threshold_zone_residency(
            plotting_data, x_range=x_range
        )
        hemi_map = res_default.get("hemispheres", {})
        if not hemi_map:
            return None

        with st.expander(
            (
                ":material/speed: Adaptive Stimulation Threshold Zone "
                "Residency & Medication / Event Response"
            ),
            expanded=False,
        ):
            adbs_bouts = DataProcessor.extract_adaptive_therapy_bouts(
                plotting_data, x_range=x_range
            )
            ts_raw = self._extract_finite_timeline_timestamps(
                plotting_data, None
            )
            if isinstance(x_range, (list, tuple)) and len(x_range) >= 2:
                x0_u = pd.to_datetime(x_range[0], errors="coerce", utc=True)
                x1_u = pd.to_datetime(x_range[1], errors="coerce", utc=True)
                if pd.notna(x0_u) and pd.notna(x1_u):
                    ts_sub = [t for t in ts_raw if x0_u <= t <= x1_u]
                    if len(ts_sub) >= 2:
                        ts_raw = ts_sub
            seen_mins: set[str] = set()
            ts_unique: list[pd.Timestamp] = []
            for t_u in ts_raw:
                m_str = t_u.strftime("%Y-%m-%d %H:%M")
                if m_str not in seen_mins:
                    seen_mins.add(m_str)
                    ts_unique.append(t_u)
            if len(ts_unique) > 400:
                idx_grid = np.unique(
                    np.linspace(0, len(ts_unique) - 1, 400).round().astype(int)
                )
                ts_unique = [ts_unique[int(idx_v)] for idx_v in idx_grid]

            win_opts: list[tuple[str, str]] = [
                ("synced", tr_text("Synced with Timeline Scope"))
            ]
            if len(adbs_bouts) >= 2:
                win_opts.append(
                    (
                        "all_bouts",
                        tr_text(
                            "All Adaptive ON Bouts Combined ("
                            f"{len(adbs_bouts)} Bouts)"
                        ),
                    )
                )
            bout_lookup: dict[str, dict] = {}
            for b_it in adbs_bouts:
                b_code = f"bout_{b_it['bout_index']}"
                bout_lookup[b_code] = b_it
                win_opts.append((b_code, tr_text(str(b_it["label"]))))
            if len(ts_unique) >= 2:
                win_opts.append(("custom", tr_text("Custom Time Interval")))

            win_label_map = dict(win_opts)
            win_codes = [c for c, _ in win_opts]
            win_mode_key = f"{key}_analysis_win_mode"
            if (
                win_mode_key in st.session_state
                and st.session_state.get(win_mode_key) not in win_codes
            ):
                st.session_state[win_mode_key] = "synced"

            eff_x_range = x_range
            eff_intervals = None
            is_explicit_win = False
            scope_prefix_lbl = "Synced with Timeline Scope"
            scope_badge_color = "blue"

            hdr_top_slot = st.container()
            if len(win_codes) > 1:
                try:
                    hdr_win, hdr_c2 = st.columns(
                        [6.5, 5.5], vertical_alignment="bottom"
                    )
                except TypeError:
                    hdr_win, hdr_c2 = st.columns([6.5, 5.5])
            else:
                hdr_win = None
                hdr_c2 = st.container()

            custom_slider_slot = st.container()

            if hdr_win is not None:
                with hdr_win:
                    sel_win_mode = st.selectbox(
                        ":material/date_range: Analysis Time Window",
                        options=win_codes,
                        format_func=lambda c: win_label_map.get(c, c),
                        key=win_mode_key,
                        help=(
                            "Analyze the full timeline scope, isolate active "
                            "Adaptive ON bouts when stimulation toggled ON/OFF "
                            "repeatedly, or inspect any custom time interval."
                        ),
                    )
                if sel_win_mode == "all_bouts" and adbs_bouts:
                    eff_intervals = [
                        (b_it["start"], b_it["end"]) for b_it in adbs_bouts
                    ]
                    is_explicit_win = True
                    scope_prefix_lbl = "Adaptive ON Bouts"
                    scope_badge_color = "green"
                elif sel_win_mode in bout_lookup:
                    b_sel = bout_lookup[sel_win_mode]
                    eff_x_range = (b_sel["start"], b_sel["end"])
                    is_explicit_win = True
                    scope_prefix_lbl = f"Adaptive ON Bout {b_sel['bout_index']}"
                    scope_badge_color = "green"
                elif sel_win_mode == "custom" and len(ts_unique) >= 2:
                    n_ts = len(ts_unique)
                    sl_key = f"{key}_custom_ts_idx"
                    prev_pair = st.session_state.get(sl_key)
                    if (
                        isinstance(prev_pair, (tuple, list))
                        and len(prev_pair) == 2
                    ):
                        i0 = min(max(0, int(prev_pair[0])), n_ts - 2)
                        i1 = min(max(i0 + 1, int(prev_pair[1])), n_ts - 1)
                        if (i0, i1) != tuple(prev_pair):
                            st.session_state[sl_key] = (i0, i1)
                    with custom_slider_slot:
                        c_i0, c_i1 = st.select_slider(
                            "Custom Start → End Timestamp",
                            options=list(range(n_ts)),
                            value=(0, n_ts - 1),
                            format_func=lambda idx: ts_unique[
                                int(idx)
                            ].strftime("%Y-%m-%d %H:%M"),
                            key=sl_key,
                        )
                    t_c0 = ts_unique[int(c_i0)].tz_localize(None)
                    t_c1 = ts_unique[int(c_i1)].tz_localize(None)
                    eff_x_range = (t_c0, t_c1)
                    is_explicit_win = True
                    scope_prefix_lbl = "Custom Window"
                    scope_badge_color = "violet"

            if is_explicit_win:
                res_windowed = DataProcessor.compute_threshold_zone_residency(
                    plotting_data,
                    x_range=eff_x_range,
                    allowed_intervals=eff_intervals,
                    explicit_window=True,
                )
                if res_windowed.get("hemispheres"):
                    res_default = res_windowed
                    hemi_map = res_windowed["hemispheres"]

            custom_thresholds = {}
            with hdr_c2:
                with self._popover_or_expander(
                    ":material/tune: Adjust Adaptive Thresholds"
                ):
                    st.caption(
                        (
                            "When Upper / Lower LFP Thresholds are not "
                            "configured in the JSON, defaults to **Daytime "
                            "Awake (`08:00–22:00`) `P75` (Upper) and `P25` "
                            "(Lower)** so nocturnal sleep beta drop does not "
                            "skew daytime aDBS calibration."
                        )
                    )
                    st.markdown(
                        (
                            "**:material/calculate: Data-Driven Percentile "
                            "Calculator**"
                        )
                    )
                    pct_c1, pct_c2 = st.columns(2)
                    with pct_c1:
                        calc_lo_pct = st.slider(
                            "Lower Percentile (%)",
                            min_value=10,
                            max_value=45,
                            value=25,
                            step=5,
                            key=f"{key}_calc_lo_pct",
                        )
                    with pct_c2:
                        calc_hi_pct = st.slider(
                            "Upper Percentile (%)",
                            min_value=55,
                            max_value=90,
                            value=75,
                            step=5,
                            key=f"{key}_calc_hi_pct",
                        )
                    calc_waking = st.checkbox(
                        (
                            "Daytime Waking Only (`08:00–22:00`, exclude "
                            "nocturnal sleep beta drop)"
                        ),
                        value=True,
                        key=f"{key}_calc_waking",
                    )
                    prop_bundle = DataProcessor.compute_adbs_threshold_proposal(
                        plotting_data,
                        lower_pct=float(calc_lo_pct),
                        upper_pct=float(calc_hi_pct),
                        waking_only=bool(calc_waking),
                        x_range=eff_x_range,
                        allowed_intervals=eff_intervals,
                        explicit_window=is_explicit_win,
                    )
                    prop_hemis = (
                        prop_bundle.get("hemispheres", {})
                        if isinstance(prop_bundle, dict)
                        else {}
                    )
                    if prop_hemis:
                        prop_parts = [
                            (
                                "**"
                                f"{h_nm}"
                                "**: `P"
                                f"{calc_lo_pct}"
                                "="
                                f"{p_info['proposed_lower_au']:.1f}"
                                "` · `P50="
                                f"{p_info['proposed_single_median_au']:.1f}"
                                "` · `P"
                                f"{calc_hi_pct}"
                                "="
                                f"{p_info['proposed_upper_au']:.1f}"
                                " a.u.` *(n="
                                f"{p_info['n_reference_samples']}"
                                ")*"
                            )
                            for h_nm, p_info in prop_hemis.items()
                        ]
                        st.caption(" · ".join(prop_parts))

                        def _apply_proposed_percentiles(
                            props=prop_hemis, k_pfx=key
                        ):
                            for h_k, p_inf in props.items():
                                st.session_state[f"{k_pfx}_up_{h_k}"] = round(
                                    float(p_inf["proposed_upper_au"]), 2
                                )
                                st.session_state[f"{k_pfx}_lo_{h_k}"] = round(
                                    float(p_inf["proposed_lower_au"]), 2
                                )

                        st.button(
                            (
                                ":material/auto_fix_high: Apply P"
                                f"{calc_lo_pct}"
                                " / P"
                                f"{calc_hi_pct}"
                                " Thresholds"
                            ),
                            key=f"{key}_apply_pct_btn",
                            on_click=_apply_proposed_percentiles,
                            width="stretch",
                        )
                    st.divider()
                    sim_cols = st.columns(max(1, len(hemi_map)))
                    for idx_h, (hemi, h_info) in enumerate(hemi_map.items()):
                        with sim_cols[idx_h]:
                            def_up = float(h_info.get("upper_threshold", 100.0))
                            def_lo = float(h_info.get("lower_threshold", 50.0))
                            up_in = st.number_input(
                                f"{hemi} Upper Threshold (a.u.)",
                                min_value=0.0,
                                value=round(def_up, 2),
                                step=5.0,
                                key=f"{key}_up_{hemi}",
                            )
                            lo_in = st.number_input(
                                f"{hemi} Lower Threshold (a.u.)",
                                min_value=0.0,
                                max_value=max(0.0, float(up_in)),
                                value=round(min(def_lo, float(up_in)), 2),
                                step=5.0,
                                key=f"{key}_lo_{hemi}",
                            )
                            if (
                                abs(up_in - def_up) > 1e-3
                                or abs(lo_in - def_lo) > 1e-3
                            ):
                                custom_thresholds[hemi] = {
                                    "upper": float(up_in),
                                    "lower": float(lo_in),
                                }

            active_res_bundle = res_default
            if custom_thresholds:
                res_active = DataProcessor.compute_threshold_zone_residency(
                    plotting_data,
                    custom_thresholds=custom_thresholds,
                    x_range=eff_x_range,
                    allowed_intervals=eff_intervals,
                    explicit_window=is_explicit_win,
                )
                if res_active.get("hemispheres"):
                    active_res_bundle = res_active
                    hemi_map = res_active["hemispheres"]

            scope_span_lbl = active_res_bundle.get("scope_span_label", "")
            scope_badge_str = (
                (
                    f" &nbsp; :{scope_badge_color}-badge[{scope_prefix_lbl}: "
                    f"{scope_span_lbl}"
                    "]"
                )
                if scope_span_lbl
                else ""
            )
            any_simulated = any(
                bool(h_d.get("is_simulated"))
                or str(h_d.get("operating_regime") or "closed_loop_adbs")
                != "closed_loop_adbs"
                for h_d in hemi_map.values()
                if isinstance(h_d, dict)
            )
            with hdr_top_slot:
                st.markdown(
                    (
                        "**:material/tune: Dual-Threshold Adaptive "
                        "Stimulation Zone Residency**"
                        f"{scope_badge_str}"
                    )
                )
                if any_simulated:
                    st.caption(
                        (
                            "**Projected Threshold Occupancy:** Compares "
                            "**Daytime Awake (`08:00–22:00`)** vs. "
                            "**Nocturnal Sleep (`22:00–08:00`)** LFP band "
                            "occupancy across candidate or reference "
                            "thresholds (non-ramping projection)."
                        )
                    )
                else:
                    st.caption(
                        (
                            "**Adaptive Deep Brain Stimulation (aDBS):** "
                            "Compares **Daytime Awake (`08:00–22:00`)** vs. "
                            "**Nocturnal Sleep (`22:00–08:00`)** "
                            "Dual-Threshold Residency."
                        )
                    )

            st.markdown(
                self._build_bilateral_residency_html(hemi_map),
                unsafe_allow_html=True,
            )

            # Medication / Patient Event-Triggered LFP Response
            # Trajectory (Pre vs Post Window Comparison)
            has_sel_ev = (
                isinstance(selected_events, pd.DataFrame)
                and not selected_events.empty
            )
            active_ev_df: pd.DataFrame = (
                selected_events
                if (
                    isinstance(selected_events, pd.DataFrame)
                    and not selected_events.empty
                )
                else (
                    pd.DataFrame(all_events) if all_events else pd.DataFrame()
                )
            )
            chosen_ev_filter = None
            pre_win_min = (-10, 0)
            post_win_min = (30, 70)
            horizon_min = (-30, 90)
            ev_agg_mode = "Median ± IQR (Robust Default)"

            if not active_ev_df.empty:
                st.divider()
                nm_col = (
                    "EventName"
                    if "EventName" in active_ev_df.columns
                    else (
                        "Event Name"
                        if "Event Name" in active_ev_df.columns
                        else None
                    )
                )
                uniq_ev_names = (
                    sorted(
                        {
                            str(x)
                            for x in active_ev_df[nm_col].dropna().tolist()
                            if str(x).strip()
                        }
                    )
                    if nm_col
                    else []
                )
                default_ev_idx = 0
                for idx_u, u_nm in enumerate(uniq_ev_names):
                    if any(
                        k in u_nm.lower()
                        for k in (
                            "medikament",
                            "med",
                            "levodopa",
                            "dose",
                            "pill",
                        )
                    ):
                        default_ev_idx = idx_u
                        break

                ev_c1, ev_c2, ev_c3 = st.columns(
                    [5.8, 3.4, 2.8], vertical_alignment="center"
                )
                with ev_c2:
                    if len(uniq_ev_names) > 1 and not has_sel_ev:
                        chosen_ev_filter = st.selectbox(
                            "Event Type",
                            options=uniq_ev_names,
                            index=default_ev_idx,
                            key=f"{key}_ev_type_select",
                            label_visibility="collapsed",
                            help=(
                                "Select which logged patient event type to "
                                "align at t = 0 min (or tick specific "
                                "individual events in the 'Event Markers' "
                                "popover above)."
                            ),
                        )
                    elif len(uniq_ev_names) == 1:
                        chosen_ev_filter = uniq_ev_names[0]
                with ev_c3:
                    with self._popover_or_expander(
                        ":material/tune: Window & Metric"
                    ):
                        ev_agg_mode = st.radio(
                            "Trajectory Aggregation Metric",
                            options=[
                                "Median ± IQR (Robust Default)",
                                "Mean ± 1 SEM (Parametric)",
                            ],
                            index=0,
                            key=f"{key}_ev_agg_mode",
                            help=(
                                "Median ± IQR (25th–75th percentile) prevents "
                                "single movement artifact spikes from "
                                "distorting the post-event LFP trajectory."
                            ),
                        )
                        horizon_lbl = st.selectbox(
                            "Plot Time Horizon Around Event (t = 0 min)",
                            options=[
                                ("-30 to +90 min (Acute Peri-Event Default)"),
                                "-40 to +120 min (2-Hour Extended Window)",
                                "-60 to +180 min (3-Hour Extended Window)",
                                (
                                    "-60 to +240 min (4-Hour Extended / "
                                    "Dose-Cycle Window)"
                                ),
                                "-30 to +60 min (Short Symptom Marker Window)",
                            ],
                            index=0,
                            key=f"{key}_ev_horizon",
                        )
                        if "+240" in horizon_lbl:
                            horizon_min = (-60, 240)
                        elif "+180" in horizon_lbl:
                            horizon_min = (-60, 180)
                        elif "+120" in horizon_lbl:
                            horizon_min = (-40, 120)
                        elif "+60" in horizon_lbl:
                            horizon_min = (-30, 60)
                        else:
                            horizon_min = (-30, 90)
                        pre_win_min = st.slider(
                            "Pre-Event Baseline Window (min)",
                            min_value=-60,
                            max_value=0,
                            value=(-10, 0),
                            step=10,
                            key=f"{key}_ev_pre_win",
                            help=(
                                "Pre-event 10-minute LFP bin(s) up to 60 min "
                                "before the logged event used as the 0% "
                                "reference baseline (-10–0 min captures the "
                                "immediate pre-event baseline)."
                            ),
                        )
                        post_win_min = st.slider(
                            "Post-Event Target Effect Window (min)",
                            min_value=0,
                            max_value=int(horizon_min[1]),
                            value=(30, min(70, int(horizon_min[1]))),
                            step=10,
                            key=f"{key}_ev_post_win",
                            help=(
                                "Post-event 10-minute LFP bin(s) evaluated "
                                "against the pre-event baseline (e.g. +30 to "
                                "+70 min for acute post-event suppression or "
                                "up to +240 min for extended 4-hour cycles)."
                            ),
                        )
                with ev_c1:
                    ev_title_lbl = chosen_ev_filter or "Logged Patient Events"
                    st.markdown(
                        (
                            "**:material/bolt: Peri-Event LFP "
                            "Response (`"
                            f"{horizon_min[0]}"
                            "m` to `+"
                            f"{horizon_min[1]}"
                            "m`) — "
                            f"{ev_title_lbl}"
                            "**"
                        )
                    )

            ev_resp = DataProcessor.compute_event_triggered_lfp_response(
                plotting_data,
                active_ev_df,
                event_filter=chosen_ev_filter,
                window_min=horizon_min,
                pre_window_min=pre_win_min,
                post_window_min=post_win_min,
                x_range=x_range,
            )
            if ev_resp.get("has_events"):
                use_median = ev_agg_mode.startswith("Median")
                cb_ev = is_colorblind_safe_active()
                ev_colors = {
                    "Left": "#0072B2" if cb_ev else "#2563EB",
                    "Right": "#D55E00" if cb_ev else "#D97706",
                }
                ev_ribbons = {
                    "Left": (
                        "rgba(0, 114, 178, 0.14)"
                        if cb_ev
                        else "rgba(37, 99, 235, 0.14)"
                    ),
                    "Right": (
                        "rgba(213, 94, 0, 0.14)"
                        if cb_ev
                        else "rgba(217, 119, 6, 0.14)"
                    ),
                }

                # Render Before-vs-After Window Comparison Cards per Hemisphere
                card_blocks = []
                high_beta_notes = []
                for hemi, h_ev in ev_resp.get("hemispheres", {}).items():
                    n_ev = int(h_ev.get("n_events", 0))
                    mon_lbl = (
                        h_ev.get("monitor_band_label")
                        or "Configured IPG Monitor Band · 10-min Bins"
                    )
                    mon_f = h_ev.get("monitor_freq_hz")
                    if mon_f is not None and float(mon_f) > 20.5:
                        high_beta_notes.append(
                            (
                                "**"
                                f"{hemi}"
                                " (`"
                                f"{mon_f:.1f}"
                                " Hz` High-Beta Monitor):** High-Beta (`>20.5 "
                                "Hz`) typically exhibits smaller Levodopa LFP "
                                "drops than Low-Beta (`13–20 Hz`)."
                            )
                        )
                    if use_median:
                        pre_v = float(h_ev.get("pre_median_lfp", 0.0))
                        post_v = float(h_ev.get("post_median_lfp", 0.0))
                        d_au = float(
                            h_ev.get("paired_median_delta_au", post_v - pre_v)
                        )
                        win_pct = float(
                            h_ev.get("window_median_pct_change", 0.0)
                        )
                        q25_p = float(
                            h_ev.get("window_q25_pct_change", win_pct)
                        )
                        q75_p = float(
                            h_ev.get("window_q75_pct_change", win_pct)
                        )
                        spread_txt = (
                            "IQR: "
                            f"{q25_p:+.1f}"
                            "% to "
                            f"{q75_p:+.1f}"
                            "% · Paired LFP: "
                            f"{pre_v:.1f}"
                            " → "
                            f"{post_v:.1f}"
                            " a.u. ("
                            f"{d_au:+.1f}"
                            " a.u.)"
                        )
                    else:
                        pre_v = float(h_ev.get("pre_mean_lfp", 0.0))
                        post_v = float(h_ev.get("post_mean_lfp", 0.0))
                        d_au = float(
                            h_ev.get("paired_mean_delta_au", post_v - pre_v)
                        )
                        win_pct = float(h_ev.get("window_mean_pct_change", 0.0))
                        sem_p = float(h_ev.get("window_sem_pct_change", 0.0))
                        spread_txt = (
                            "±1 SEM: ±"
                            f"{sem_p:.1f}"
                            "% · Paired LFP: "
                            f"{pre_v:.1f}"
                            " → "
                            f"{post_v:.1f}"
                            " a.u. ("
                            f"{d_au:+.1f}"
                            " a.u.)"
                        )

                    nadir_min = h_ev.get("nadir_min")
                    max_supp = float(h_ev.get("max_suppression_pct", 0.0))
                    nadir_txt = (
                        f"Peak Nadir: {-max_supp:+.1f}% at +{nadir_min} min"
                        if nadir_min is not None
                        else "Peak Nadir: —"
                    )
                    accent_cls = (
                        "dbs-kpi-card--blue"
                        if hemi == "Left"
                        else "dbs-kpi-card--amber"
                    )
                    badge_cls = (
                        "dbs-kpi-badge--emerald"
                        if win_pct <= -10.0
                        else (
                            "dbs-kpi-badge--amber"
                            if win_pct < 0.0
                            else "dbs-kpi-badge--slate"
                        )
                    )
                    ev_hdr_txt = tr_text(
                        f"{hemi} Hemisphere (n = {n_ev} Events)"
                    )
                    ev_win_unit = tr_text(
                        f"in +{post_win_min[0]}–+{post_win_min[1]} min vs. "
                        f"Pre ({pre_win_min[0]}–{pre_win_min[1]} min)"
                    )
                    spread_loc = tr_text(spread_txt)
                    nadir_loc = tr_text(nadir_txt)
                    ui_frags = load_html_fragments(
                        "templates/ui_components.html"
                    )
                    card_blocks.append(
                        render_html_template(
                            ui_frags["peri_event_kpi_card"],
                            accent_cls=accent_cls,
                            ev_hdr_txt=ev_hdr_txt,
                            badge_cls=badge_cls,
                            mon_lbl_txt=tr_text(str(mon_lbl)),
                            win_pct=f"{win_pct:+.1f}",
                            ev_win_unit=ev_win_unit,
                            spread_loc=spread_loc,
                            nadir_loc=nadir_loc,
                        )
                    )
                if card_blocks:
                    st.markdown(
                        (
                            '<div class="dbs-kpi-grid dbs-kpi-grid--wide">'
                            f"{''.join(card_blocks)}"
                            "</div>"
                        ),
                        unsafe_allow_html=True,
                    )

                fig_ev = go.Figure()

                all_y_vals = [0.0]
                for hemi, h_ev in ev_resp.get("hemispheres", {}).items():
                    c_rows = h_ev.get("curve", [])
                    if not c_rows:
                        continue
                    x_min = [r["bin_min"] for r in c_rows]
                    col_hex = ev_colors.get(hemi, "#2563EB")
                    if use_median:
                        y_pct = [
                            r.get("median_pct_change", r["mean_pct_change"])
                            for r in c_rows
                        ]
                        q25_y = [
                            r.get("q25_pct_change", y)
                            for r, y in zip(c_rows, y_pct)
                        ]
                        q75_y = [
                            r.get("q75_pct_change", y)
                            for r, y in zip(c_rows, y_pct)
                        ]
                        all_y_vals.extend(q25_y + q75_y)
                        fig_ev.add_trace(
                            go.Scatter(
                                x=x_min + x_min[::-1],
                                y=q75_y + q25_y[::-1],
                                fill="toself",
                                fillcolor=ev_ribbons.get(
                                    hemi, "rgba(37, 99, 235, 0.14)"
                                ),
                                line=dict(color="rgba(255,255,255,0)"),
                                hoverinfo="skip",
                                showlegend=True,
                                name=f"{hemi} IQR (P25–P75)",
                            )
                        )
                        fig_ev.add_trace(
                            go.Scatter(
                                x=x_min,
                                y=y_pct,
                                mode="lines+markers",
                                name=(
                                    f"{hemi}"
                                    " Median % Δ (n="
                                    f"{h_ev.get('n_events', 1)}"
                                    ")"
                                ),
                                line=dict(color=col_hex, width=2.4),
                                marker=dict(size=7, color=col_hex),
                            )
                        )
                    else:
                        y_pct = [r["mean_pct_change"] for r in c_rows]
                        sem_pct = [r["sem_pct_change"] for r in c_rows]
                        all_y_vals.extend(
                            [y - s for y, s in zip(y_pct, sem_pct)]
                            + [y + s for y, s in zip(y_pct, sem_pct)]
                        )
                        fig_ev.add_trace(
                            go.Scatter(
                                x=x_min,
                                y=y_pct,
                                error_y=dict(
                                    type="data",
                                    array=sem_pct,
                                    visible=True,
                                    color=col_hex,
                                ),
                                mode="lines+markers",
                                name=(
                                    f"{hemi}"
                                    " Mean % Δ ± SEM (n="
                                    f"{h_ev.get('n_events', 1)}"
                                    ")"
                                ),
                                line=dict(color=col_hex, width=2.4),
                                marker=dict(size=7, color=col_hex),
                            )
                        )

                y_min_v = min(all_y_vals, default=-20.0)
                y_max_v = max(all_y_vals, default=20.0)
                y_span = max(y_max_v - y_min_v, 20.0)

                self._add_event_window_overlays(
                    fig_ev, pre_win_min, post_win_min, cb_ev
                )
                ev_vline_col = "#7E22CE" if cb_ev else "#DC2626"
                fig_ev.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color=ev_vline_col,
                    line_width=1.6,
                    annotation_text="Event (t=0m)",
                    annotation_position="bottom right",
                    annotation_font=dict(size=10, color=ev_vline_col),
                )
                fig_ev.add_hline(y=0, line_dash="dot", line_color="#64748B")
                span_min = int(horizon_min[1]) - int(horizon_min[0])
                ev_dtick = (
                    30 if span_min > 180 else (20 if span_min > 130 else 10)
                )
                fig_ev.update_layout(
                    template="plotly_white",
                    height=330,
                    margin=dict(t=52, b=46, l=54, r=30),
                    hovermode="x unified",
                    xaxis=dict(
                        title=(
                            "Time Relative to Logged Event (minutes, 10-min "
                            "On-Chip IPG Bins)"
                        ),
                        dtick=ev_dtick,
                    ),
                    yaxis=dict(
                        title="LFP Change vs. Pre-Event Baseline (%)",
                        range=[
                            y_min_v - y_span * 0.14,
                            y_max_v + y_span * 0.28,
                        ],
                    ),
                    legend=dict(
                        orientation="h",
                        y=1.06,
                        yanchor="bottom",
                        x=0.5,
                        xanchor="center",
                        font=dict(size=11),
                    ),
                )
                self._render_and_capture_plotly(
                    fig_ev,
                    width="stretch",
                    key=f"{key}_ev_response_plotly",
                    config=PLOTLY_CONFIG,
                )
                for hb_note in high_beta_notes:
                    st.caption(f":material/info: {hb_note}")
            else:
                st.caption(
                    ":material/info: No paired 10-minute LFP trend bins "
                    "matched the selected event filter and time horizon."
                )

        return hemi_map


TimelineView = TimelineViewMixin
