"""
Chronic LFP Timeline & Event Snapshot DSP Engine (Layer 1 — Pure DSP).

Zero UI dependencies (no streamlit, plotly, or st_aggrid imports).
"""

import re
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, TypeGuard

import numpy as np
import pandas as pd

from core.config import GAP_THRESHOLD_HOURS
from dsp.primitives import SignalPrimitivesMixin


class TimelineProcessor(SignalPrimitivesMixin):
    """Chronic 10-minute LFP Timeline, circadian, and event snapshot engine."""

    @staticmethod
    def _parse_comparable_ts(raw_val: Any) -> datetime | None:
        """Parse an ISO-8601 string or datetime into a tz-naive UTC datetime."""
        if raw_val is None or raw_val == "" or raw_val is pd.NaT:
            return None
        try:
            if isinstance(raw_val, pd.Timestamp):
                ts_utc = (
                    raw_val.tz_convert("UTC")
                    if raw_val.tzinfo is not None
                    else raw_val
                )
                return ts_utc.tz_localize(None).to_pydatetime()
            if isinstance(raw_val, datetime):
                dt_obj = raw_val
            elif isinstance(raw_val, str):
                s_val = raw_val.strip()
                if not s_val:
                    return None
                if s_val.endswith("Z"):
                    s_val = s_val[:-1] + "+00:00"
                elif "Z" in s_val:
                    s_val = s_val.replace("Z", "+00:00")
                dt_obj = datetime.fromisoformat(s_val)
            else:
                return None
            if dt_obj.tzinfo is not None:
                return dt_obj.astimezone(timezone.utc).replace(tzinfo=None)
            return dt_obj
        except (ValueError, TypeError, OverflowError):
            return None

    @staticmethod
    def _compute_day_night_modulation(dts_seq, lfp_seq) -> dict:
        """
        Compute circadian day/night LFP modulation metrics:
          - Daytime (`08:00–20:00`, hours 8 <= h < 20): `day_median`
          - Nighttime (`00:00–06:00`, hours 0 <= h < 6): `night_median`
          - `pct_delta = 100.0 * (day_median - night_median) /
            abs(night_median)`
            when `abs(night_median) > 1e-6` (else None).
        """
        empty_res = {
            "day_median": None,
            "night_median": None,
            "pct_delta": None,
            "day_n": 0,
            "night_n": 0,
            "day_hours": (8, 20),
            "night_hours": (0, 6),
        }
        if dts_seq is None or lfp_seq is None:
            return empty_res
        dts_list = list(dts_seq)
        lfp_list = list(lfp_seq)
        n_min = min(len(dts_list), len(lfp_list))
        if n_min == 0:
            return empty_res

        day_vals = []
        night_vals = []
        for idx in range(n_min):
            dt_item = dts_list[idx]
            val_item = lfp_list[idx]
            if dt_item is None or val_item is None:
                continue
            try:
                v_f = float(val_item)
            except (TypeError, ValueError, OverflowError):
                continue
            if not np.isfinite(v_f) or v_f <= 0.0 or v_f >= 4294967295.0:
                continue
            if isinstance(dt_item, datetime) and dt_item.tzinfo is not None:
                hr = dt_item.astimezone(timezone.utc).hour
            else:
                hr = getattr(dt_item, "hour", None)
            if hr is None:
                try:
                    ts = pd.to_datetime(dt_item, utc=True, errors="coerce")
                    if pd.isna(ts):
                        continue
                    hr = int(ts.hour)
                except (TypeError, ValueError, OverflowError):
                    continue
            if 8 <= int(hr) < 20:
                day_vals.append(v_f)
            elif 0 <= int(hr) < 6:
                night_vals.append(v_f)

        day_med = (
            float(np.median(np.asarray(day_vals, dtype=float)))
            if day_vals
            else None
        )
        night_med = (
            float(np.median(np.asarray(night_vals, dtype=float)))
            if night_vals
            else None
        )
        if (
            day_med is not None
            and night_med is not None
            and np.isfinite(day_med)
            and np.isfinite(night_med)
            and abs(night_med) > 1e-6
        ):
            pct_delta = round(
                float(100.0 * (day_med - night_med) / abs(night_med)), 1
            )
        else:
            pct_delta = None

        return {
            "day_median": round(day_med, 2) if day_med is not None else None,
            "night_median": (
                round(night_med, 2) if night_med is not None else None
            ),
            "pct_delta": pct_delta,
            "day_n": int(len(day_vals)),
            "night_n": int(len(night_vals)),
            "day_hours": (8, 20),
            "night_hours": (0, 6),
        }

    @classmethod
    def filter_lfp_trend_logs(
        cls,
        raw_data,
        selected_dates=None,
        active_threshold=None,
        outlier_threshold=None,
        gap_threshold_hours=None,
        raw_json=None,
    ) -> list:
        """
        Filter LFP data by selected dates and store it in the object.
        """
        filtered_data = {}
        selected_prefixes = (
            {str(d).split("T", maxsplit=1)[0] for d in selected_dates}
            if selected_dates
            else set()
        )
        for hemisphere, records in raw_data.items():
            if selected_dates:
                filtered_data[hemisphere] = {
                    date: entries
                    for date, entries in records.items()
                    if date in selected_dates
                    or str(date).split("T", maxsplit=1)[0] in selected_prefixes
                }
            else:
                filtered_data[hemisphere] = records

        plot_ready_data = cls.prepare_lfp_plot_data(
            filtered_data,
            active_threshold=active_threshold,
            outlier_threshold=outlier_threshold,
            gap_threshold_hours=gap_threshold_hours
            if gap_threshold_hours is not None
            else GAP_THRESHOLD_HOURS,
            raw_json=raw_json,
        )
        return plot_ready_data

    @classmethod
    def prepare_lfp_plot_data(
        cls,
        data_dict,
        active_threshold=None,
        outlier_threshold=None,
        gap_threshold_hours=None,
        raw_json=None,
    ) -> list:
        """Prepare unified 10-minute chronic `LFPTrendLogs` series for plotting.

        Unifies UTC timestamps across hemispheres, inserts `None` gap-break
        markers across recording breaks exceeding `gap_threshold_hours`, masks
        hardware overflow / censored values (`LFP <= 0` or `>= 2^32 - 1`), and
        aligns configured Upper/Lower aDBS thresholds (`Percept LFP LSB /
        a.u.`), stimulation amplitudes (`mA`), and monitor center frequencies
        (`Hz`; van Rheede et al., *npj Parkinsons Dis.* 2022).

        Args:
            data_dict (dict): Per-hemisphere mapping of date keys to
                `LFPTrendLogs` 10-minute bin dictionaries (`LFP` in `Percept
                LFP LSB / a.u.`, `AmplitudeInMilliAmps` in `mA`).
            active_threshold (list | None): Optional list of active-group
                threshold records (`UpperLfpThreshold`, `LowerLfpThreshold` in
                `LSB / a.u.`).
            outlier_threshold (float | None): Optional upper cutoff (`Percept
                LFP LSB / a.u.`) above which 10-minute LFP samples are masked.
            gap_threshold_hours (float | None): Minimum recording gap in hours
                before inserting a line-break `None` gap marker.
            raw_json (dict | None): Optional root Percept session JSON
                dictionary for dynamic `GroupHistory` / `EventLog`
                adaptive-mode resolution.

        Returns:
            List of per-hemisphere plot dictionaries containing `DateTime`,
            `LFP` (`Percept LFP LSB / a.u.`), `Amplitude` (`mA`),
            `MonitorFrequencyHz` (`Hz`), threshold sequences (`LSB / a.u.`),
            `adaptive_stamp` intervals, and `day_night_modulation` metrics.
        """
        # Step 1: Parse all DateTimes once per hemisphere and collect unique
        # DateTimes
        gap_h = (
            gap_threshold_hours
            if gap_threshold_hours is not None
            else GAP_THRESHOLD_HOURS
        )
        gap_delta = timedelta(hours=gap_h)
        all_datetimes = set()
        hemi_parsed_maps = {}
        for hemisphere, hemisphere_data in data_dict.items():
            dt_map = {}
            for records in hemisphere_data.values():
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    dt_raw = record.get("DateTime")
                    if not dt_raw or not isinstance(dt_raw, str):
                        continue
                    try:
                        datetime_obj = (
                            datetime.fromisoformat(dt_raw[:-1] + "+00:00")
                            if dt_raw.endswith("Z")
                            else (
                                datetime.fromisoformat(
                                    dt_raw.replace("Z", "+00:00")
                                )
                                if "Z" in dt_raw
                                else datetime.fromisoformat(dt_raw)
                            )
                        )
                    except (ValueError, TypeError, OverflowError):
                        continue
                    if datetime_obj.tzinfo is not None:
                        datetime_obj = datetime_obj.astimezone(timezone.utc)
                    lfp_v = record.get("LFP")
                    dt_map[datetime_obj] = (
                        lfp_v
                        if (
                            lfp_v is not None
                            and isinstance(lfp_v, (int, float))
                            and lfp_v >= 0
                        )
                        else None,
                        record.get("AmplitudeInMilliAmps"),
                        record.get("_source_files", None),
                    )
            hemi_parsed_maps[hemisphere] = dt_map
            all_datetimes.update(dt_map.keys())

        # Normalize mixed aware and naive timestamps to canonical UTC
        has_aware = any(dt.tzinfo is not None for dt in all_datetimes)
        has_naive = any(dt.tzinfo is None for dt in all_datetimes)
        if has_aware and has_naive:
            all_datetimes = set()
            for hemisphere, dt_map in list(hemi_parsed_maps.items()):
                norm_map = {}
                for dt_k, rec_v in dt_map.items():
                    norm_dt = (
                        dt_k.replace(tzinfo=timezone.utc)
                        if dt_k.tzinfo is None
                        else dt_k.astimezone(timezone.utc)
                    )
                    norm_map[norm_dt] = rec_v
                hemi_parsed_maps[hemisphere] = norm_map
                all_datetimes.update(norm_map.keys())

        # Sort the unified time axis
        sorted_times = sorted(all_datetimes)

        # Insert gap-bridge midpoints between consecutive timestamps far apart
        unified_time_axis = []
        for i, t in enumerate(sorted_times):
            unified_time_axis.append(t)
            if i + 1 < len(sorted_times):
                gap = sorted_times[i + 1] - t
                if gap > gap_delta:
                    unified_time_axis.append(t + gap / 2)

        # Group threshold records per hemisphere
        hemi_thresh_map = defaultdict(list)
        if active_threshold:
            for thresh in active_threshold:
                hemi = thresh.get("HemisphereLocation", "").capitalize()
                hemi_thresh_map[hemi].append(thresh)

        # Build active group resolver and AdbsEnable override resolver from
        # raw_json if available
        gid_resolver = (
            cls.build_active_group_resolver(raw_json) if raw_json else None
        )
        adbs_resolver = (
            cls.build_adbs_enable_resolver(raw_json) if raw_json else None
        )

        # Step 2: Process each hemisphere and align data to the unified time
        # axis
        plotting_data = []
        for hemisphere in data_dict:
            hemisphere_name = hemisphere.rsplit(".", maxsplit=1)[-1]
            hemi_key = hemisphere_name.capitalize()
            datetime_to_data = hemi_parsed_maps[hemisphere]

            lfp_list = []
            amplitude_list = []
            source_list = []
            for dt in unified_time_axis:
                rec_entry = datetime_to_data.get(dt)
                if rec_entry is not None:
                    lfp_list.append(rec_entry[0])
                    amplitude_list.append(rec_entry[1])
                    source_list.append(rec_entry[2])
                else:
                    lfp_list.append(None)
                    amplitude_list.append(None)
                    source_list.append(None)  # sentinel gap-bridge point

            if outlier_threshold is not None:
                lfp_list = cls.remove_outliers(lfp_list, outlier_threshold)

            recs = hemi_thresh_map.get(hemi_key, [])
            upper_seq = []
            lower_seq = []
            ch_seq = []
            freq_seq = []
            mode_seq = []
            adaptive_stamps = []

            if raw_json and gid_resolver:
                node_cache = {}
                gnode_props_cache = {}
                curr_stamp_chunk = []
                curr_stamp_mode = None
                prev_real_dt = None

                for dt in unified_time_axis:
                    gid = gid_resolver(dt)
                    node_res = node_cache.get(gid)
                    if node_res is None:
                        node_res = cls.build_group_node_resolver(
                            raw_json, gid, hemisphere_name
                        )
                        node_cache[gid] = node_res
                    gnode = node_res(dt)
                    gid_obj = id(gnode) if gnode is not None else 0
                    props = gnode_props_cache.get(gid_obj)
                    if props is None:
                        mode = cls.get_adaptive_mode_for_hemi(
                            gnode, hemisphere_name
                        )
                        base_adap = mode == "adaptive" or (
                            mode == "adaptive_suspended"
                            and cls._has_valid_adaptive_thresholds(
                                gnode, hemisphere_name
                            )
                        )
                        u_val, l_val = None, None
                        sc_ch_lbl, sc_freq_hz, sc_mode_lbl = None, None, None
                        if gnode and isinstance(gnode, dict):
                            ps = gnode.get("ProgramSettings", {}) or {}
                            for ch in ps.get("SensingChannel", []):
                                if cls._hemi_matches(ch, hemisphere_name):
                                    raw_ch_s = (ch.get("Channel") or "").rsplit(
                                        ".", maxsplit=1
                                    )[-1]
                                    if raw_ch_s:
                                        sc_ch_lbl = (
                                            cls.transform_channel(raw_ch_s)
                                            .replace("-and-", "–")
                                            .replace("_AND_", "–")
                                        )
                                    ss_d = ch.get("SensingSetup") or {}
                                    if (
                                        isinstance(ss_d, dict)
                                        and ss_d.get("FrequencyInHertz")
                                        is not None
                                    ):
                                        try:
                                            f_v = float(
                                                ss_d["FrequencyInHertz"]
                                            )
                                            if f_v > 0:
                                                sc_freq_hz = round(f_v, 2)
                                        except (
                                            ValueError,
                                            TypeError,
                                            OverflowError,
                                        ):
                                            pass
                                    avg_ms_v = (
                                        ss_d.get(
                                            "AveragingDurationInMilliSeconds"
                                        )
                                        if isinstance(ss_d, dict)
                                        else None
                                    )
                                    raw_m_s = (
                                        str(
                                            ch.get("Mode")
                                            or ch.get("StreamingAdaptiveMode")
                                            or ""
                                        )
                                        .rsplit(".", maxsplit=1)[-1]
                                        .upper()
                                    )
                                    status = str(
                                        ch.get("AdaptiveTherapyStatus", "")
                                    ).rsplit(".", maxsplit=1)[-1]
                                    if (
                                        "SINGLE" in raw_m_s
                                        and "INVERSE" not in raw_m_s
                                    ):
                                        sc_mode_lbl = (
                                            "Single Threshold (64-pt FFT)"
                                        )
                                    elif "INVERSE" in raw_m_s:
                                        sc_mode_lbl = (
                                            "Single Threshold Inverse "
                                            "(256-pt FFT)"
                                        )
                                    elif "DUAL" in raw_m_s:
                                        sc_mode_lbl = (
                                            "Dual Threshold (256-pt FFT)"
                                        )
                                    elif (
                                        avg_ms_v is not None
                                        and float(avg_ms_v) <= 500
                                    ):
                                        sc_mode_lbl = (
                                            "Single Threshold (64-pt FFT)"
                                        )
                                    else:
                                        sc_mode_lbl = (
                                            "Standard / Dual-Mode (256-pt FFT)"
                                        )
                                    if base_adap and status not in [
                                        "NOT_CONFIGURED",
                                        "DISABLED",
                                        "OFF",
                                    ]:
                                        u_val = ch.get("UpperLfpThreshold")
                                        l_val = ch.get("LowerLfpThreshold")
                                    break
                        props = (
                            base_adap,
                            u_val,
                            l_val,
                            sc_ch_lbl,
                            sc_freq_hz,
                            sc_mode_lbl,
                        )
                        gnode_props_cache[gid_obj] = props

                    (
                        base_adap,
                        u_val,
                        l_val,
                        sc_ch_lbl,
                        sc_freq_hz,
                        sc_mode_lbl,
                    ) = props
                    adbs_override = adbs_resolver(dt) if adbs_resolver else None
                    is_eff_adaptive = (adbs_override is not False) and base_adap

                    if is_eff_adaptive:
                        upper_seq.append(u_val)
                        lower_seq.append(l_val)
                    else:
                        upper_seq.append(None)
                        lower_seq.append(None)
                    ch_seq.append(sc_ch_lbl)
                    freq_seq.append(sc_freq_hz)
                    mode_seq.append(sc_mode_lbl)

                    # Simultaneously build per-hemisphere adaptive_stamps on
                    # real LFP timestamps
                    if dt in datetime_to_data:
                        is_gap = (
                            prev_real_dt is not None
                            and (dt - prev_real_dt) > gap_delta
                        )
                        if is_gap or (
                            curr_stamp_mode is not None
                            and is_eff_adaptive != curr_stamp_mode
                        ):
                            adaptive_stamps.append(
                                {
                                    "start": curr_stamp_chunk[0],
                                    "end": curr_stamp_chunk[-1],
                                    "adaptive": curr_stamp_mode,
                                }
                            )
                            curr_stamp_chunk = []
                        curr_stamp_chunk.append(dt)
                        curr_stamp_mode = is_eff_adaptive
                        prev_real_dt = dt

                if curr_stamp_chunk:
                    adaptive_stamps.append(
                        {
                            "start": curr_stamp_chunk[0],
                            "end": curr_stamp_chunk[-1],
                            "adaptive": curr_stamp_mode,
                        }
                    )
            elif recs:
                dated_recs: list[tuple[datetime, dict]] = []
                for r in recs:
                    s_dt = cls._parse_comparable_ts(r.get("SessionDate"))
                    if s_dt is not None:
                        dated_recs.append((s_dt, r))
                dated_recs.sort(key=lambda x: x[0])
                rec_ts_list = [x[0] for x in dated_recs]

                for dt in unified_time_axis:
                    dt_utc = cls._parse_comparable_ts(dt)
                    if not rec_ts_list or dt_utc is None:
                        active_r = recs[0] if recs else {}
                    else:
                        idx_r = bisect_right(rec_ts_list, dt_utc) - 1
                        active_r = dated_recs[max(0, idx_r)][1]
                    upper_seq.append(active_r.get("UpperLfpThreshold"))
                    lower_seq.append(active_r.get("LowerLfpThreshold"))
                    ch_seq.append(
                        str(active_r.get("Channel") or "")
                        .replace("-and-", "–")
                        .replace("_AND_", "–")
                        or None
                    )
                    freq_seq.append(active_r.get("FrequencyInHertz"))
                    mode_seq.append(
                        active_r.get("StreamingAdaptiveMode")
                        or active_r.get("Mode")
                    )
            else:
                upper_seq = [None] * len(unified_time_axis)
                lower_seq = [None] * len(unified_time_axis)
                ch_seq = [None] * len(unified_time_axis)
                freq_seq = [None] * len(unified_time_axis)
                mode_seq = [None] * len(unified_time_axis)

            x_up, y_up = [], []
            x_lo, y_lo = [], []
            curr_chunk = []
            prev_u, prev_l = None, None
            prev_ch, prev_freq = None, None

            def _flush_thresh_chunk(
                chunk,
                x_up_t,
                y_up_t,
                x_lo_t,
                y_lo_t,
            ):
                u0 = chunk[0][1]
                l0 = chunk[0][2]
                if len(chunk) == 1:
                    t0 = chunk[0][0]
                    t1 = (
                        t0 + timedelta(minutes=10)
                        if hasattr(t0, "__add__")
                        else t0
                    )
                    xs = [t0, t1, None]
                    if u0 is not None:
                        x_up_t.extend(xs)
                        y_up_t.extend([u0, u0, None])
                    if l0 is not None:
                        x_lo_t.extend(xs)
                        y_lo_t.extend([l0, l0, None])
                else:
                    xs = [c[0] for c in chunk] + [None]
                    if u0 is not None:
                        x_up_t.extend(xs)
                        y_up_t.extend([c[1] for c in chunk] + [None])
                    if l0 is not None:
                        x_lo_t.extend(xs)
                        y_lo_t.extend([c[2] for c in chunk] + [None])

            for dt, u_val, l_val, ch_val, freq_val in zip(
                unified_time_axis, upper_seq, lower_seq, ch_seq, freq_seq
            ):
                is_gap_sentinel = dt is not None and dt not in datetime_to_data
                if (
                    dt is not None
                    and not is_gap_sentinel
                    and curr_chunk
                    and (
                        u_val != prev_u
                        or l_val != prev_l
                        or ch_val != prev_ch
                        or freq_val != prev_freq
                    )
                ):
                    _flush_thresh_chunk(curr_chunk, x_up, y_up, x_lo, y_lo)
                    curr_chunk = []

                if (
                    dt is not None
                    and not is_gap_sentinel
                    and (u_val is not None or l_val is not None)
                ):
                    curr_chunk.append((dt, u_val, l_val))
                    prev_u, prev_l = u_val, l_val
                    prev_ch, prev_freq = ch_val, freq_val
                else:
                    if curr_chunk:
                        _flush_thresh_chunk(curr_chunk, x_up, y_up, x_lo, y_lo)
                        curr_chunk = []
                        prev_u, prev_l = None, None
                        prev_ch, prev_freq = None, None

            if curr_chunk:
                _flush_thresh_chunk(curr_chunk, x_up, y_up, x_lo, y_lo)

            first_channel = recs[0].get("Channel") if recs else None
            mon_ch = first_channel
            mon_freq_hz = None
            if isinstance(raw_json, dict) and raw_json:
                # Resolve active group SensingChannel monitor frequency &
                # channel for this hemisphere
                cand_groups = []
                for g_src in (
                    (raw_json.get("Groups") or {}).get("Final")
                    if isinstance(raw_json.get("Groups"), dict)
                    else None,
                    (raw_json.get("Groups") or {}).get("Initial")
                    if isinstance(raw_json.get("Groups"), dict)
                    else None,
                ):
                    if isinstance(g_src, list):
                        cand_groups.extend(g_src)
                if not cand_groups and isinstance(
                    raw_json.get("GroupHistory"), list
                ):
                    for gh_sess in reversed(raw_json.get("GroupHistory", [])):
                        if isinstance(gh_sess, dict) and isinstance(
                            gh_sess.get("Groups"), list
                        ):
                            cand_groups.extend(gh_sess["Groups"])
                            break
                # Prioritize ActiveGroup=True first, then any configured group
                # with FrequencyInHertz
                for pass_active_only in (True, False):
                    for g_item in cand_groups:
                        if not isinstance(g_item, dict):
                            continue
                        if pass_active_only and not g_item.get("ActiveGroup"):
                            continue
                        ps_item = g_item.get("ProgramSettings", {}) or {}
                        for sc_item in ps_item.get("SensingChannel", []) or []:
                            if not isinstance(sc_item, dict):
                                continue
                            if cls._hemi_matches(sc_item, hemisphere_name):
                                raw_sc_ch = (
                                    sc_item.get("Channel") or ""
                                ).rsplit(".", maxsplit=1)[-1]
                                if raw_sc_ch and not mon_ch:
                                    mon_ch = cls.transform_channel(raw_sc_ch)
                                ss_item = sc_item.get("SensingSetup") or {}
                                f_val = ss_item.get("FrequencyInHertz")
                                if f_val is not None:
                                    try:
                                        mon_freq_hz = float(f_val)
                                        if raw_sc_ch:
                                            mon_ch = cls.transform_channel(
                                                raw_sc_ch
                                            )
                                        break
                                    except (
                                        ValueError,
                                        TypeError,
                                        OverflowError,
                                    ):
                                        pass
                        if mon_freq_hz is not None:
                            break
                    if mon_freq_hz is not None:
                        break

            mon_band_label = cls._format_monitor_band_label(mon_ch, mon_freq_hz)

            day_night_mod = cls._compute_day_night_modulation(
                unified_time_axis, lfp_list
            )
            result = {
                "Hemisphere": hemisphere_name,
                "Channel": mon_ch or first_channel,
                "MonitorFrequencyHz": mon_freq_hz,
                "MonitorBandLabel": mon_band_label,
                "DateTime": unified_time_axis,
                "LFP": lfp_list,
                "Amplitude": amplitude_list,
                "SourceFiles": source_list,  # per-point provenance
                "UpperLfpThresholdSequence": upper_seq,
                "LowerLfpThresholdSequence": lower_seq,
                "SensingChannelSequence": ch_seq,
                "MonitorFrequencySequence": freq_seq,
                "AdaptiveModeSequence": mode_seq,
                "UpperLfpThresholdX": x_up,
                "UpperLfpThresholdY": y_up,
                "LowerLfpThresholdX": x_lo,
                "LowerLfpThresholdY": y_lo,
                "UpperLfpThreshold": y_up[-2] if len(y_up) >= 2 else None,
                "LowerLfpThreshold": y_lo[-2] if len(y_lo) >= 2 else None,
                "adaptive_stamp": adaptive_stamps,
                "day_night_modulation": day_night_mod,
            }
            plotting_data.append(result)

        return plotting_data

    @staticmethod
    def _format_monitor_band_label(mon_ch, mon_freq_hz) -> str:
        """Format canonical Medtronic ±2.5 Hz (5 Hz) BrainSense band label."""
        clean_mon_ch = (
            str(mon_ch or "").replace("-and-", "–").replace("_AND_", "–")
        )
        if mon_freq_hz is not None and np.isfinite(float(mon_freq_hz)):
            f_hz = float(mon_freq_hz)
            f_lo = max(0.0, f_hz - 2.5)
            f_hi = f_hz + 2.5
            subband_tag = (
                "Low-Beta"
                if 12.0 <= f_hz <= 20.5
                else ("High-Beta" if 20.5 < f_hz <= 35.0 else "Configured Band")
            )
            ch_prefix = f"Sense {clean_mon_ch} · " if clean_mon_ch else ""
            return (
                f"{ch_prefix}{f_hz:.2f} Hz "
                f"({f_lo:.1f}–{f_hi:.1f} Hz {subband_tag}) · "
                "10-min IPG Bins"
            )
        if clean_mon_ch:
            return (
                f"Sense {clean_mon_ch} · ±2.5 Hz (5 Hz Band) · 10-min IPG Bins"
            )
        return ""

    @classmethod
    def summarize_sensing_epochs(
        cls, hemisphere_data: dict, x_range=None
    ) -> list[dict]:
        """Summarize contiguous channel and FOI (`Hz`) sensing epochs.

        Detects cross-visit sensing contact or center-frequency (`Hz`, `+/- 2.5
        Hz` IPG passband) reprogramming across valid 10-minute `LFPTrendLogs`
        bins (`Percept LFP LSB / a.u.`) within optional `x_range` (Thenaisie et
        al., *J. Neural Eng.* 2021).

        Args:
            hemisphere_data: Single-hemisphere timeline dictionary produced by
                `prepare_lfp_plot_data`.
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` zoom
                window bounding the evaluated `LFPTrendLogs` bins.

        Returns:
            List of contiguous epoch dictionaries with `channel`, `freq_hz`
            (`Hz`), `label`, `start`, `end`, and `n_samples`.
        """
        if not isinstance(hemisphere_data, dict):
            return []
        dts = hemisphere_data.get("DateTime") or []
        lfps = hemisphere_data.get("LFP") or []
        ch_seq = hemisphere_data.get("SensingChannelSequence") or []
        hz_seq = hemisphere_data.get("MonitorFrequencySequence") or []
        n_m = min(len(dts), len(lfps))
        if n_m == 0:
            return []

        x_lo, x_hi = None, None
        if isinstance(x_range, (list, tuple)) and len(x_range) >= 2:
            x_lo = pd.to_datetime(x_range[0], errors="coerce", utc=True)
            x_hi = pd.to_datetime(x_range[1], errors="coerce", utc=True)
            if pd.notna(x_lo):
                x_lo = x_lo.tz_localize(None)
            if pd.notna(x_hi):
                x_hi = x_hi.tz_localize(None)

        fallback_ch = (
            str(hemisphere_data.get("Channel") or "")
            .replace("-and-", "–")
            .replace("_AND_", "–")
            .strip()
        )
        raw_fb_hz = hemisphere_data.get("MonitorFrequencyHz")
        fallback_hz = (
            round(float(raw_fb_hz), 2)
            if raw_fb_hz is not None and np.isfinite(float(raw_fb_hz))
            else None
        )

        epochs: list[dict] = []
        for i in range(n_m):
            dt_v = dts[i]
            lfp_v = lfps[i]
            if dt_v is None or lfp_v is None:
                continue
            try:
                fv = float(lfp_v)
            except (TypeError, ValueError, OverflowError):
                continue
            if not np.isfinite(fv):
                continue
            ts = pd.to_datetime(dt_v, errors="coerce", utc=True)
            if pd.isna(ts):
                continue
            ts_naive = ts.tz_localize(None)
            if (
                x_lo is not None
                and x_hi is not None
                and pd.notna(x_lo)
                and pd.notna(x_hi)
                and not (x_lo <= ts_naive <= x_hi)
            ):
                continue

            ch_i = (
                str(ch_seq[i] or "")
                .replace("-and-", "–")
                .replace("_AND_", "–")
                .strip()
                if i < len(ch_seq) and ch_seq[i] is not None
                else fallback_ch
            )
            hz_i = fallback_hz
            if i < len(hz_seq) and hz_seq[i] is not None:
                try:
                    hz_f = float(hz_seq[i])
                    if np.isfinite(hz_f) and hz_f > 0:
                        hz_i = round(hz_f, 2)
                except (TypeError, ValueError, OverflowError):
                    pass
            if not ch_i and hz_i is None:
                continue

            if ch_i and hz_i is not None:
                lbl = f"Contacts {ch_i} · {hz_i:.2f} Hz"
            elif hz_i is not None:
                lbl = f"{hz_i:.2f} Hz"
            else:
                lbl = f"Contacts {ch_i}"

            key = (ch_i, hz_i)
            if epochs and epochs[-1]["_key"] == key:
                epochs[-1]["end"] = dt_v
                epochs[-1]["n_samples"] += 1
            else:
                epochs.append(
                    {
                        "_key": key,
                        "channel": ch_i,
                        "freq_hz": hz_i,
                        "label": lbl,
                        "start": dt_v,
                        "end": dt_v,
                        "n_samples": 1,
                    }
                )
        for ep in epochs:
            ep.pop("_key", None)
        return epochs

    @staticmethod
    def _hemi_matches(ch, hemi_name):
        if not ch or not isinstance(ch, dict):
            return False
        loc = str(ch.get("HemisphereLocation", "")).lower()
        t_hemi = str(hemi_name).lower()
        return t_hemi in loc or loc in t_hemi

    @classmethod
    def _has_valid_adaptive_thresholds(cls, gnode, hemi_name):
        if not gnode or not isinstance(gnode, dict):
            return False
        ps = gnode.get("ProgramSettings", {}) or {}
        schans = ps.get("SensingChannel", []) or []
        if isinstance(schans, dict):
            schans = [schans]
        for ch in schans:
            if not cls._hemi_matches(ch, hemi_name):
                continue
            status = (
                str(ch.get("AdaptiveTherapyStatus", ""))
                .rsplit(".", maxsplit=1)[-1]
                .upper()
            )
            if status in ["NOT_CONFIGURED", "DISABLED", "OFF"]:
                return False
            try:
                u_thr = float(ch.get("UpperLfpThreshold"))
                l_thr = float(ch.get("LowerLfpThreshold"))
                if u_thr > l_thr and (u_thr - l_thr) > 5:
                    return True
            except (ValueError, TypeError, OverflowError):
                pass
        return False

    @staticmethod
    def build_adbs_enable_resolver(data):
        """Build a per-timestamp resolver that tracks unambiguous AdbsEnable
        transitions in DiagnosticData.EventLogs within an active therapy group.

        Args:
            data (dict | None): Parsed Percept session JSON dictionary.

        Returns:
            resolver (callable): Function returning `True` (explicitly ON),
                `False` (explicitly OFF), or `None` (defer to the active group
                node's per-hemisphere status).
        """
        if not data or not isinstance(data, dict):
            return lambda tpoint: None

        elog = (data.get("DiagnosticData", {}) or {}).get("EventLogs", []) or []
        adbs_by_ts: dict[datetime, set[str]] = defaultdict(set)
        reset_timestamps: set[datetime] = set()
        parse_ts = TimelineProcessor._parse_comparable_ts

        for item in elog:
            if not item or not isinstance(item, dict):
                continue
            ptid = str(item.get("ParameterTrendId", ""))
            dt = parse_ts(item.get("DateTime"))
            if dt is None:
                continue
            if ptid == "ParameterTrendIdDef.AdbsEnable":
                st_val = (
                    str(item.get("AdbsStatus", ""))
                    .rsplit(".", maxsplit=1)[-1]
                    .upper()
                )
                if st_val in ("ON", "OFF"):
                    adbs_by_ts[dt].add(st_val)
            elif ptid == "ParameterTrendIdDef.ActiveGroup" and item.get(
                "NewGroupId"
            ):
                reset_timestamps.add(dt)

        gh = data.get("GroupHistory", []) or []
        if isinstance(gh, dict):
            gh = [gh]
        for rec in gh:
            if not rec or not isinstance(rec, dict):
                continue
            dt = parse_ts(rec.get("SessionDate") or rec.get("DateTime"))
            if dt is not None:
                reset_timestamps.add(dt)

        events: list[tuple[datetime, bool | None]] = []
        all_ts = sorted(set(adbs_by_ts.keys()) | reset_timestamps)
        for ts in all_ts:
            if ts in adbs_by_ts:
                statuses = adbs_by_ts[ts]
                if statuses == {"OFF"}:
                    events.append((ts, False))
                elif statuses == {"ON"}:
                    events.append((ts, True))
                else:
                    # Simultaneous ON + OFF at identical timestamp (unilateral
                    # clinic change) -> defer to per-hemisphere GroupHistory
                    events.append((ts, None))
            else:
                # Group switch or new programming session resets override to the
                # group's own SensingChannel status
                events.append((ts, None))

        if not events:
            return lambda tpoint: None

        ts_list = [e[0] for e in events]
        val_list = [e[1] for e in events]
        first_ts = ts_list[0]

        def resolver(tpoint):
            tt = parse_ts(tpoint)
            if tt is None or tt < first_ts:
                return None
            return val_list[bisect_right(ts_list, tt) - 1]

        return resolver

    @staticmethod
    def build_active_group_resolver(data):
        """Build a per-timestamp resolver that returns the active group ID.

        Uses GroupHistory session records (primary source — captures brief
        per-session
        group switches such as a one-visit switch to Group A) merged with
        EventLog
        ActiveGroup change events. GroupHistory entries anchor the pre-EventLog
        timeline.
        """
        parse_ts = TimelineProcessor._parse_comparable_ts
        gh = data.get("GroupHistory", []) or []
        if isinstance(gh, dict):
            gh = [gh]

        # Collect (timestamp, gid) pairs — one entry per programming session
        session_entries: list[tuple[datetime, Any]] = []
        for rec in gh:
            if not rec or not isinstance(rec, dict):
                continue
            ts = parse_ts(rec.get("SessionDate") or rec.get("DateTime"))
            if ts is None:
                continue
            groups = rec.get("Groups", []) or []
            if isinstance(groups, dict):
                groups = [groups]
            act = [
                g
                for g in groups
                if isinstance(g, dict) and g.get("ActiveGroup")
            ]
            if act:
                gid = act[0].get("GroupId") or act[0].get("GroupID")
                if gid:
                    session_entries.append((ts, gid))
        session_entries.sort(key=lambda x: x[0])

        # Also collect EventLog group-switch events as supplementary data
        elog = (data.get("DiagnosticData", {}) or {}).get("EventLogs", []) or []
        elog_changes: list[tuple[datetime, Any]] = []
        for item in elog:
            if not item or not isinstance(item, dict):
                continue
            if item.get(
                "ParameterTrendId"
            ) == "ParameterTrendIdDef.ActiveGroup" and item.get("NewGroupId"):
                dt = parse_ts(item.get("DateTime"))
                if dt is not None:
                    elog_changes.append((dt, item.get("NewGroupId")))
        elog_changes.sort(key=lambda x: x[0])

        # Determine baseline (group active before the first EventLog event).
        # Priority: earliest GroupHistory session that has an active group.
        # Fallback: the OldGroupId of the first EventLog change, or
        # Groups.Final/Initial.
        baseline = None
        if session_entries:
            baseline = session_entries[0][1]
        elif elog_changes:
            first_ev = next(
                (
                    item
                    for item in elog
                    if item
                    and item.get("ParameterTrendId")
                    == "ParameterTrendIdDef.ActiveGroup"
                    and "NewGroupId" in item
                    and item.get("OldGroupId")
                ),
                None,
            )
            baseline = (
                first_ev.get("OldGroupId")
                if first_ev
                else (elog_changes[0][1] if elog_changes else None)
            )
        else:
            gblock = data.get("Groups", {}) or {}
            for which in ["Final", "Initial"]:
                glist = gblock.get(which, []) or []
                if isinstance(glist, dict):
                    glist = [glist]
                act = [
                    g
                    for g in glist
                    if isinstance(g, dict) and g.get("ActiveGroup")
                ]
                if act:
                    baseline = act[0].get("GroupId") or act[0].get("GroupID")
                    if baseline:
                        break

        sess_ts_list = [s[0] for s in session_entries]
        sess_gid_list = [s[1] for s in session_entries]

        def resolve_from_sessions(tt: datetime | None):
            if not sess_ts_list or tt is None:
                return baseline
            idx_s = bisect_right(sess_ts_list, tt) - 1
            return sess_gid_list[idx_s] if idx_s >= 0 else baseline

        # Build the combined timeline using EventLog group-switch events as the
        # primary source to capture moment-by-moment therapy group transitions.
        # GroupHistory sessions anchor the pre-EventLog baseline.
        combined = list(elog_changes)
        combined.sort(key=lambda x: x[0])

        if not combined:
            return lambda tpoint: resolve_from_sessions(parse_ts(tpoint))

        ts_list = [e[0] for e in combined]
        gid_list = [e[1] for e in combined]
        first_ts = ts_list[0]

        def resolver(tpoint):
            tt = parse_ts(tpoint)
            if tt is None or tt < first_ts:
                return resolve_from_sessions(tt)
            return gid_list[bisect_right(ts_list, tt) - 1]

        return resolver

    @classmethod
    def build_group_node_resolver(cls, data, gid, hemi):
        """Build an O(log M) timestamp resolver for group configuration."""
        parse_ts = cls._parse_comparable_ts

        def status_quality(g):
            if not hemi or not g:
                return 1
            ps = g.get("ProgramSettings", {}) or {}
            schans = ps.get("SensingChannel", []) or []
            if isinstance(schans, dict):
                schans = [schans]
            for ch in schans:
                if not cls._hemi_matches(ch, hemi):
                    continue
                status = str(ch.get("AdaptiveTherapyStatus", "")).rsplit(
                    ".", maxsplit=1
                )[-1]
                if status == "RUNNING":
                    return 3
                if status == "SUSPENDED":
                    return 2
                if status in ["NOT_CONFIGURED", "DISABLED", "OFF"]:
                    return 0
                try:
                    u_thr = float(ch.get("UpperLfpThreshold"))
                    l_thr = float(ch.get("LowerLfpThreshold"))
                    if u_thr > l_thr and (u_thr - l_thr) > 5:
                        return 1
                except (ValueError, TypeError, OverflowError):
                    pass
                return 0
            return 0

        def _promote_suspended_node(gnode):
            """Return a copy of gnode preserving its latest thresholds while
            promoting SUSPENDED -> RUNNING when prior RUNNING history exists."""
            g_copy = dict(gnode)
            ps = dict(g_copy.get("ProgramSettings", {}) or {})
            schans = ps.get("SensingChannel", []) or []
            if isinstance(schans, dict):
                schans = [schans]
            new_schans = []
            for ch in schans:
                if isinstance(ch, dict) and cls._hemi_matches(ch, hemi):
                    ch_copy = dict(ch)
                    if (
                        str(ch_copy.get("AdaptiveTherapyStatus", "")).rsplit(
                            ".", maxsplit=1
                        )[-1]
                        == "SUSPENDED"
                    ):
                        ch_copy["AdaptiveTherapyStatus"] = (
                            "AdaptiveTherapyStatusDef.RUNNING"
                        )
                    new_schans.append(ch_copy)
                else:
                    new_schans.append(ch)
            ps["SensingChannel"] = new_schans
            g_copy["ProgramSettings"] = ps
            return g_copy

        candidates: list[tuple[datetime, int, dict[str, Any]]] = []
        gh = data.get("GroupHistory", []) or []
        if isinstance(gh, dict):
            gh = [gh]
        for rec in gh:
            if not rec or not isinstance(rec, dict):
                continue
            ts = parse_ts(rec.get("SessionDate") or rec.get("DateTime"))
            if ts is None:
                continue
            groups = rec.get("Groups", []) or []
            if isinstance(groups, dict):
                groups = [groups]
            for g in groups:
                if not g or not isinstance(g, dict):
                    continue
                cur_gid = g.get("GroupId") or g.get("GroupID")
                if cur_gid == gid:
                    candidates.append((ts, status_quality(g), g))

        if not candidates:
            gblock = data.get("Groups", {}) or {}
            for which in ["Final", "Initial"]:
                glist = gblock.get(which, []) or []
                if isinstance(glist, dict):
                    glist = [glist]
                for g in glist:
                    if not g or not isinstance(g, dict):
                        continue
                    cur_gid = g.get("GroupId") or g.get("GroupID")
                    if cur_gid == gid:
                        return lambda t: g
            return lambda t: None

        # Pre-sort and pre-resolve the effective group node at every session
        # timestamp once
        # so per-sample lookups run in O(log M) via bisect_right without list
        # comprehensions or sorting.
        default_node = candidates[0][2]
        earliest_node = min(candidates, key=lambda x: x[0])[2]
        sorted_cands = sorted(candidates, key=lambda x: (x[0], x[1]))
        cand_ts_list = [c[0] for c in sorted_cands]
        resolved_nodes = []
        for idx_c, (_, q_val, g_node) in enumerate(sorted_cands):
            if q_val != 2:
                resolved_nodes.append(g_node)
            else:
                had_running_since_reconfig = False
                for _, prev_q, _ in reversed(sorted_cands[:idx_c]):
                    if prev_q <= 1:
                        break
                    if prev_q == 3:
                        had_running_since_reconfig = True
                        break
                if had_running_since_reconfig:
                    resolved_nodes.append(_promote_suspended_node(g_node))
                else:
                    resolved_nodes.append(g_node)

        def resolver(tpoint):
            tt = parse_ts(tpoint)
            if tt is None:
                return default_node
            idx = bisect_right(cand_ts_list, tt) - 1
            if idx < 0:
                return earliest_node
            return resolved_nodes[idx]

        return resolver

    @classmethod
    def get_adaptive_mode_for_hemi(cls, gnode, hemi):
        """Return adaptive therapy mode label for a group and hemisphere."""
        if not gnode or not isinstance(gnode, dict):
            return "nonadaptive"
        ps = gnode.get("ProgramSettings", {}) or {}
        schans = ps.get("SensingChannel", []) or []
        if isinstance(schans, dict):
            schans = [schans]
        for ch in schans:
            if not cls._hemi_matches(ch, hemi):
                continue
            status = str(ch.get("AdaptiveTherapyStatus", "")).rsplit(
                ".", maxsplit=1
            )[-1]
            if status == "RUNNING":
                return "adaptive"
            if status == "SUSPENDED":
                return "adaptive_suspended"
            if status in ["ENABLED", "ACTIVE", "ADAPTIVE"]:
                return "adaptive"
            if (
                not status
                and ps.get("SensingBlanking", {}).get(
                    "AdaptiveStartupDelayInMs"
                )
                is not None
            ):
                if cls._has_valid_adaptive_thresholds(gnode, hemi):
                    return "adaptive"
            return "nonadaptive"
        return "nonadaptive"

    @classmethod
    def filter_frequency_snapshot(cls, event_logs, selected_events) -> list:
        """
        Filter frequency snapshot data based on selected events.

        Args:
            event_logs (list): Event log entries containing snapshot payloads.
            selected_events (pd.DataFrame): Selected events from AgGrid.

        Returns:
            dict: Keys are (DateTime, EventID), values are dicts with EventName
                and left/right FFT/Frequency data.
        """
        if not event_logs or selected_events.empty:
            return []

        filtered_data = {}
        for _, sel in selected_events.iterrows():
            for event in event_logs:
                if event.get("DateTime") == sel.get("Date Time") and event.get(
                    "EventID"
                ) == sel.get("Event ID"):
                    hemi_data = event.get("LfpFrequencySnapshotEvents", {})
                    key = (
                        f"{event.get('DateTime')}|"
                        f"{event.get('EventID')}|"
                        f"{event.get('EventName')}"
                    )
                    filtered_data[key] = {"Left": {}, "Right": {}}
                    for long_key, value in hemi_data.items():
                        hemi = long_key.rsplit(".", maxsplit=1)[-1]
                        if hemi in ("Left", "Right"):
                            filtered_data[key][hemi] = {
                                "FFTBinData": value.get("FFTBinData"),
                                "Frequency": value.get("Frequency"),
                            }

        plot_ready_data = cls.prepare_frequency_snapshot_plot_data(
            filtered_data
        )
        return plot_ready_data

    @staticmethod
    def prepare_frequency_snapshot_plot_data(
        filtered_snapshot_dict: dict,
    ) -> list:
        """
        Prepare frequency snapshot data for plotting.
        Replaces negative FFTBinData values with None.

        Args:
            filtered_snapshot_dict (dict): Output from
                `filter_frequency_snapshot`.

        Returns:
            list: List of dicts with keys: DateTime, EventID, EventName,
                hemisphere, Frequency, FFTBinData.
        """
        plot_data = []
        for key, event in filtered_snapshot_dict.items():
            date_time, event_id, event_name = key.split("|")
            for hemi in ["Left", "Right"]:
                hemi_data = event.get(hemi, {})
                if (
                    hemi_data
                    and "FFTBinData" in hemi_data
                    and "Frequency" in hemi_data
                ):
                    # Replace negative values with None
                    fft = [
                        val if (val is not None and val >= 0) else None
                        for val in hemi_data["FFTBinData"]
                    ]
                    freq = hemi_data["Frequency"]
                    plot_data.append(
                        {
                            "DateTime": date_time,
                            "EventID": event_id,
                            "EventName": event_name,
                            "Hemisphere": hemi,
                            "Frequency": freq,
                            "FFTBinData": fft,
                        }
                    )
        return plot_data

    @staticmethod
    def _normalize_timeline_hemi_series(
        plotting_data: list, x_range=None
    ) -> dict:
        """
        Normalize LFP Timeline `plotting_data` into per-hemisphere DataFrames
        regardless of whether
        `plotting_data` is a list of hemisphere dicts (`[{"Hemisphere": "Left",
        "DateTime": [...], "LFP": [...]}]`)
        or a flat list of row dicts (`[{"DateTime": ..., "Left_LFP": ...,
        "Right_LFP": ...}]`).
        Returns dict mapping "Left" / "Right" -> {"df": DataFrame(_dt, lfp),
        "hw_up": list, "hw_lo": list}.
        """
        out = {}
        if not plotting_data or not isinstance(plotting_data, list):
            return out

        t0, t1 = None, None
        if (
            isinstance(x_range, (tuple, list))
            and len(x_range) == 2
            and x_range[0] is not None
            and x_range[1] is not None
        ):
            t0 = pd.to_datetime(x_range[0], errors="coerce", utc=True)
            t1 = pd.to_datetime(x_range[1], errors="coerce", utc=True)
            if pd.notna(t0):
                t0 = t0.tz_localize(None)
            if pd.notna(t1):
                t1 = t1.tz_localize(None)

        first_item = (
            plotting_data[0] if isinstance(plotting_data[0], dict) else {}
        )
        has_hemi_key = "Hemisphere" in first_item or "hemisphere" in first_item
        first_dts = (
            first_item.get("DateTime")
            if first_item.get("DateTime") is not None
            else first_item.get("timestamps")
        )
        if has_hemi_key and isinstance(
            first_dts,
            (list, tuple, np.ndarray, pd.DatetimeIndex, pd.Series),
        ):
            for h_dict in plotting_data:
                if not isinstance(h_dict, dict):
                    continue
                raw_hemi = (
                    h_dict.get("Hemisphere") or h_dict.get("hemisphere") or ""
                )
                hemi = str(raw_hemi).strip().capitalize()
                if hemi not in ("Left", "Right"):
                    continue
                raw_dts = h_dict.get("DateTime")
                dts = (
                    raw_dts
                    if raw_dts is not None
                    else (h_dict.get("timestamps") or [])
                )
                raw_lfps = h_dict.get("LFP")
                lfps = (
                    raw_lfps
                    if raw_lfps is not None
                    else (h_dict.get("lfp") or [])
                )
                n_m = min(len(dts), len(lfps))
                if n_m == 0:
                    continue
                u_seq = h_dict.get("UpperLfpThresholdSequence") or []
                l_seq = h_dict.get("LowerLfpThresholdSequence") or []
                ch_seq = h_dict.get("SensingChannelSequence") or []
                hz_seq = h_dict.get("MonitorFrequencySequence") or []
                mode_seq = h_dict.get("AdaptiveModeSequence") or []
                has_u_seq = bool(u_seq) and len(u_seq) >= n_m
                has_l_seq = bool(l_seq) and len(l_seq) >= n_m
                has_ch_seq = bool(ch_seq) and len(ch_seq) >= n_m
                has_hz_seq = bool(hz_seq) and len(hz_seq) >= n_m
                has_mode_seq = bool(mode_seq) and len(mode_seq) >= n_m
                cache_key = (
                    n_m,
                    tuple(dts[:n_m]),
                    tuple(lfps[:n_m]),
                    tuple(u_seq[:n_m]) if has_u_seq else (),
                    tuple(l_seq[:n_m]) if has_l_seq else (),
                    tuple(ch_seq[:n_m]) if has_ch_seq else (),
                    tuple(hz_seq[:n_m]) if has_hz_seq else (),
                    tuple(mode_seq[:n_m]) if has_mode_seq else (),
                )
                if h_dict.get("_cached_norm_key") == cache_key and isinstance(
                    h_dict.get("_cached_norm_df"), pd.DataFrame
                ):
                    df_h = h_dict["_cached_norm_df"]
                else:
                    dt_slice = dts[:n_m]
                    norm_slice = [
                        (
                            x.astimezone(timezone.utc).replace(tzinfo=None)
                            if isinstance(x, datetime) and x.tzinfo is not None
                            else x
                        )
                        for x in dt_slice
                    ]
                    dt_col = pd.to_datetime(
                        norm_slice, errors="coerce", utc=True
                    ).tz_localize(None)
                    df_h = pd.DataFrame(
                        {
                            "DateTime": list(dt_slice),
                            "_dt": dt_col,
                            "lfp": pd.to_numeric(
                                list(lfps[:n_m]), errors="coerce"
                            ),
                            "u_thr": pd.to_numeric(
                                list(u_seq[:n_m]), errors="coerce"
                            )
                            if has_u_seq
                            else np.nan,
                            "l_thr": pd.to_numeric(
                                list(l_seq[:n_m]), errors="coerce"
                            )
                            if has_l_seq
                            else np.nan,
                            "mon_ch_seq": list(ch_seq[:n_m])
                            if has_ch_seq
                            else [None] * n_m,
                            "mon_hz_seq": pd.to_numeric(
                                list(hz_seq[:n_m]), errors="coerce"
                            )
                            if has_hz_seq
                            else np.nan,
                            "adap_mode_seq": list(mode_seq[:n_m])
                            if has_mode_seq
                            else [None] * n_m,
                        }
                    )
                    df_h = df_h.dropna(subset=["_dt", "lfp"]).sort_values("_dt")
                    h_dict["_cached_norm_key"] = cache_key
                    h_dict["_cached_norm_df"] = df_h
                if (
                    t0 is not None
                    and t1 is not None
                    and pd.notna(t0)
                    and pd.notna(t1)
                ):
                    df_h = df_h[(df_h["_dt"] >= t0) & (df_h["_dt"] <= t1)]
                if has_u_seq:
                    hw_up = [
                        float(v)
                        for v in df_h["u_thr"].to_numpy(dtype=float)
                        if np.isfinite(v) and 0 < v < 4294967295
                    ]
                    hw_lo = [
                        float(v)
                        for v in df_h["l_thr"].to_numpy(dtype=float)
                        if np.isfinite(v) and 0 <= v < 4294967295
                    ]
                else:
                    ux_list = h_dict.get("UpperLfpThresholdX") or []
                    uy_list = h_dict.get("UpperLfpThresholdY") or []
                    lx_list = h_dict.get("LowerLfpThresholdX") or []
                    ly_list = h_dict.get("LowerLfpThresholdY") or []
                    if (
                        t0 is not None
                        and t1 is not None
                        and pd.notna(t0)
                        and pd.notna(t1)
                        and ux_list
                        and len(ux_list) == len(uy_list)
                    ):
                        ux_dt = pd.to_datetime(
                            list(ux_list), errors="coerce", utc=True
                        ).tz_localize(None)
                        hw_up = [
                            float(v)
                            for dt_u, v in zip(ux_dt, uy_list)
                            if pd.notna(dt_u)
                            and t0 <= dt_u <= t1
                            and v is not None
                            and np.isfinite(float(v))
                            and 0 < float(v) < 4294967295
                        ]
                        lx_dt = pd.to_datetime(
                            list(lx_list), errors="coerce", utc=True
                        ).tz_localize(None)
                        hw_lo = [
                            float(v)
                            for dt_l, v in zip(lx_dt, ly_list)
                            if pd.notna(dt_l)
                            and t0 <= dt_l <= t1
                            and v is not None
                            and np.isfinite(float(v))
                            and 0 <= float(v) < 4294967295
                        ]
                    else:
                        hw_up = [
                            float(v)
                            for v in uy_list
                            if v is not None
                            and np.isfinite(float(v))
                            and 0 < float(v) < 4294967295
                        ]
                        hw_lo = [
                            float(v)
                            for v in ly_list
                            if v is not None
                            and np.isfinite(float(v))
                            and 0 <= float(v) < 4294967295
                        ]
                if not df_h.empty:
                    eff_ch = h_dict.get("Channel") or ""
                    eff_hz = h_dict.get("MonitorFrequencyHz")
                    eff_band_lbl = h_dict.get("MonitorBandLabel") or ""
                    if has_ch_seq or has_hz_seq:
                        valid_chs = [
                            str(c)
                            for c in df_h["mon_ch_seq"].tolist()
                            if c is not None and str(c).strip()
                        ]
                        valid_hzs = [
                            float(f)
                            for f in df_h["mon_hz_seq"].to_numpy(dtype=float)
                            if np.isfinite(f) and f > 0
                        ]
                        if valid_chs:
                            eff_ch = valid_chs[-1]
                        if valid_hzs:
                            eff_hz = round(valid_hzs[-1], 2)
                        if valid_chs or valid_hzs:
                            eff_band_lbl = (
                                TimelineProcessor._format_monitor_band_label(
                                    eff_ch, eff_hz
                                )
                            )
                    out[hemi] = {
                        "df": df_h,
                        "hw_up": hw_up,
                        "hw_lo": hw_lo,
                        "mon_ch": eff_ch,
                        "mon_freq_hz": eff_hz,
                        "mon_band_label": eff_band_lbl,
                    }
        else:
            norm_rows = []
            for row in plotting_data:
                if not isinstance(row, dict):
                    continue
                r_copy = dict(row)
                dt_raw_v = r_copy.get("DateTime")
                if (
                    isinstance(dt_raw_v, datetime)
                    and dt_raw_v.tzinfo is not None
                ):
                    r_copy["DateTime"] = dt_raw_v.astimezone(
                        timezone.utc
                    ).replace(tzinfo=None)
                norm_rows.append(r_copy)
            df = pd.DataFrame(norm_rows)
            if df.empty or "DateTime" not in df.columns:
                return out
            df["_dt"] = pd.to_datetime(
                df["DateTime"], errors="coerce", utc=True
            ).dt.tz_localize(None)
            df = df.dropna(subset=["_dt"]).sort_values("_dt")
            if (
                t0 is not None
                and t1 is not None
                and pd.notna(t0)
                and pd.notna(t1)
            ):
                df = df[(df["_dt"] >= t0) & (df["_dt"] <= t1)]
            for hemi in ("Left", "Right"):
                lfp_col = f"{hemi}_LFP"
                if lfp_col not in df.columns:
                    continue
                u_thr_s = (
                    pd.to_numeric(
                        df[f"{hemi}_Upper_Threshold"], errors="coerce"
                    )
                    if f"{hemi}_Upper_Threshold" in df.columns
                    else np.nan
                )
                l_thr_s = (
                    pd.to_numeric(
                        df[f"{hemi}_Lower_Threshold"], errors="coerce"
                    )
                    if f"{hemi}_Lower_Threshold" in df.columns
                    else np.nan
                )
                df_h = pd.DataFrame(
                    {
                        "_dt": df["_dt"],
                        "lfp": pd.to_numeric(df[lfp_col], errors="coerce"),
                        "u_thr": u_thr_s,
                        "l_thr": l_thr_s,
                    }
                ).dropna(subset=["_dt", "lfp"])
                hw_up = (
                    pd.to_numeric(
                        df.get(
                            f"{hemi}_Upper_Threshold", pd.Series(dtype=float)
                        ),
                        errors="coerce",
                    )
                    .dropna()
                    .tolist()
                )
                hw_lo = (
                    pd.to_numeric(
                        df.get(
                            f"{hemi}_Lower_Threshold", pd.Series(dtype=float)
                        ),
                        errors="coerce",
                    )
                    .dropna()
                    .tolist()
                )
                if not df_h.empty:
                    out[hemi] = {
                        "df": df_h,
                        "hw_up": hw_up,
                        "hw_lo": hw_lo,
                        "mon_ch": "",
                        "mon_freq_hz": None,
                        "mon_band_label": "",
                    }
        return out

    @staticmethod
    def _parse_naive_utc_bounds(
        allowed_intervals,
    ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Normalize `(start, end)` timestamp pairs to tz-naive UTC."""
        parsed: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for iv in allowed_intervals or []:
            if not isinstance(iv, (list, tuple)) or len(iv) < 2:
                continue
            s_dt = pd.to_datetime(iv[0], errors="coerce", utc=True)
            e_dt = pd.to_datetime(iv[1], errors="coerce", utc=True)
            if pd.isna(s_dt) or pd.isna(e_dt):
                continue
            s_nv = s_dt.tz_localize(None)
            e_nv = e_dt.tz_localize(None)
            if e_nv >= s_nv:
                parsed.append((s_nv, e_nv))
        return parsed

    @classmethod
    def _filter_df_by_intervals(
        cls,
        df_h: pd.DataFrame,
        allowed_intervals,
    ) -> pd.DataFrame:
        """Restrict normalized timeline DataFrame to `allowed_intervals`."""
        parsed = cls._parse_naive_utc_bounds(allowed_intervals)
        if not parsed or df_h.empty or "_dt" not in df_h.columns:
            return df_h
        mask = np.zeros(len(df_h), dtype=bool)
        dt_s = df_h["_dt"]
        for s_nv, e_nv in parsed:
            mask |= ((dt_s >= s_nv) & (dt_s <= e_nv)).to_numpy(dtype=bool)
        return df_h.iloc[np.where(mask)[0]]

    @classmethod
    def extract_adaptive_therapy_bouts(
        cls,
        plotting_data: list,
        x_range=None,
    ) -> list[dict]:
        """Extract merged chronological `Adaptive ON` therapy bouts.

        Scans `adaptive_stamp` intervals across hemispheres (clipped to optional
        `x_range`), merging contiguous or near-adjacent (`<= 15 min`) active
        adaptive stimulation bouts so clinicians can isolate `Adaptive ON`
        segments when stimulation was toggled ON and OFF repeatedly.
        """
        if not plotting_data or not isinstance(plotting_data, list):
            return []
        x_lo, x_hi = None, None
        if isinstance(x_range, (list, tuple)) and len(x_range) >= 2:
            t0 = pd.to_datetime(x_range[0], errors="coerce", utc=True)
            t1 = pd.to_datetime(x_range[1], errors="coerce", utc=True)
            if pd.notna(t0) and pd.notna(t1):
                x_lo = t0.tz_localize(None)
                x_hi = t1.tz_localize(None)

        raw_ivs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for h_dict in plotting_data:
            if not isinstance(h_dict, dict):
                continue
            for st_it in h_dict.get("adaptive_stamp") or []:
                if not isinstance(st_it, dict) or not st_it.get("adaptive"):
                    continue
                s_dt = pd.to_datetime(
                    st_it.get("start"), errors="coerce", utc=True
                )
                e_dt = pd.to_datetime(
                    st_it.get("end"), errors="coerce", utc=True
                )
                if pd.isna(s_dt) or pd.isna(e_dt):
                    continue
                s_nv = s_dt.tz_localize(None)
                e_nv = e_dt.tz_localize(None)
                if x_lo is not None and x_hi is not None:
                    s_nv = max(s_nv, x_lo)
                    e_nv = min(e_nv, x_hi)
                if e_nv > s_nv:
                    raw_ivs.append((s_nv, e_nv))

        if not raw_ivs:
            return []
        raw_ivs.sort(key=lambda pair: pair[0])
        merge_tol = pd.Timedelta(minutes=15)
        merged: list[list[pd.Timestamp]] = [[raw_ivs[0][0], raw_ivs[0][1]]]
        for s_nv, e_nv in raw_ivs[1:]:
            if s_nv <= merged[-1][1] + merge_tol:
                if e_nv > merged[-1][1]:
                    merged[-1][1] = e_nv
            else:
                merged.append([s_nv, e_nv])

        bouts: list[dict] = []
        for idx, (b_s, b_e) in enumerate(merged, start=1):
            dur_h = max(0.0, (b_e - b_s).total_seconds() / 3600.0)
            dur_str = (
                f"{dur_h / 24.0:.1f}d" if dur_h >= 24.0 else f"{dur_h:.1f}h"
            )
            bouts.append(
                {
                    "bout_index": idx,
                    "start": b_s,
                    "end": b_e,
                    "duration_hours": round(dur_h, 2),
                    "label": (
                        f"Adaptive ON Bout {idx}: "
                        f"{b_s.strftime('%Y-%m-%d %H:%M')} → "
                        f"{b_e.strftime('%Y-%m-%d %H:%M')} ({dur_str})"
                    ),
                }
            )
        return bouts

    @classmethod
    def compute_threshold_zone_residency(
        cls,
        plotting_data: list,
        custom_thresholds: dict = None,
        awake_hours: tuple = (8, 22),
        x_range=None,
        allowed_intervals=None,
        explicit_window: bool = False,
    ) -> dict:
        """Compute Dual-Threshold aDBS zone residency for 24 h and awake bins.

        Quantifies percentage time spent Above Upper Threshold (high-beta / OFF,
        drives `I_max` in `mA`), Between Thresholds (target ON hold zone), and
        Below Lower Threshold (low-beta / sleep / `I_min` in `mA`) on 10-minute
        `LFPTrendLogs` (`Percept LFP LSB / a.u.`), separating Daytime Awake
        hours from nocturnal sleep beta suppression (van Rheede et al., *npj
        Parkinsons Dis.* 2022; Stanslaski et al., *npj Parkinsons Dis.* 2024).
        Simulates Daytime Awake `P75` / `P25` (`LSB / a.u.`) when hardware
        thresholds are absent.

        Args:
            plotting_data: Per-hemisphere timeline list from
                `prepare_lfp_plot_data` (`Percept LFP LSB / a.u.`).
            custom_thresholds: Optional per-hemisphere `{"upper": float,
                "lower": float}` overrides in `Percept LFP LSB / a.u.`.
            awake_hours: Tuple `(start_hour, end_hour)` defining daytime waking
                hours in 24-hour clock time (default `(8, 22)`).
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` zoom
                window filter.

        Returns:
            Dictionary with `hemispheres` residency breakdowns
            (`upper_threshold` and `lower_threshold` in `Percept LFP LSB /
            a.u.`, `all_24h`, `daytime_awake`, `night_sleep`, `monitor_freq_hz`
            in `Hz`, and `clinical_guidance`) plus `scope_span_label`.
        """
        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        if not hemi_norm:
            return {"hemispheres": {}, "scope_span_label": ""}

        parsed_ivs = cls._parse_naive_utc_bounds(allowed_intervals)
        is_explicit = bool(explicit_window or parsed_ivs)
        fallback_norm = (
            cls._normalize_timeline_hemi_series(plotting_data, x_range=None)
            if is_explicit
            else {}
        )

        hr_lo, hr_hi = int(awake_hours[0]), int(awake_hours[1])
        hemi_results = {}
        custom_cfg = (
            custom_thresholds if isinstance(custom_thresholds, dict) else {}
        )
        all_min_dt, all_max_dt = None, None

        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            df_h = hemi_norm[hemi]["df"]
            if parsed_ivs:
                df_h = cls._filter_df_by_intervals(df_h, parsed_ivs)
            if df_h.empty:
                continue
            v_lfp = df_h["lfp"].to_numpy(dtype=float)
            valid_m = np.isfinite(v_lfp) & (v_lfp > 0) & (v_lfp < 4294967295)
            if int(np.sum(valid_m)) < 1:
                continue
            dt_valid = df_h["_dt"].iloc[np.where(valid_m)[0]]
            v_lfp = v_lfp[valid_m]
            hours = dt_valid.dt.hour.to_numpy()
            v_awake = (hours >= hr_lo) & (hours < hr_hi)
            u_col = (
                df_h["u_thr"].to_numpy(dtype=float)[valid_m]
                if "u_thr" in df_h.columns
                else np.full(len(v_lfp), np.nan, dtype=float)
            )
            l_col = (
                df_h["l_thr"].to_numpy(dtype=float)[valid_m]
                if "l_thr" in df_h.columns
                else np.full(len(v_lfp), np.nan, dtype=float)
            )
            mode_col = (
                np.asarray(df_h["adap_mode_seq"].tolist(), dtype=object)[
                    valid_m
                ]
                if "adap_mode_seq" in df_h.columns
                else np.full(len(v_lfp), None, dtype=object)
            )
            win_hw_up = u_col[np.isfinite(u_col) & (u_col > 0)].tolist()
            win_hw_lo = l_col[np.isfinite(l_col) & (l_col >= 0)].tolist()

            # Determine thresholds: Custom override -> Hardware JSON ->
            # Simulated Daytime P75/P25
            h_cust = (
                custom_cfg.get(hemi, {})
                if isinstance(custom_cfg.get(hemi), dict)
                else {}
            )
            cust_up = h_cust.get("upper")
            cust_lo = h_cust.get("lower")

            hw_up_vals = list(win_hw_up)
            hw_lo_vals = list(win_hw_lo)
            inherited_hw = False
            if not hw_up_vals and is_explicit:
                cand_up = hemi_norm[hemi].get("hw_up") or []
                cand_lo = hemi_norm[hemi].get("hw_lo") or []
                if not cand_up and hemi in fallback_norm:
                    cand_up = fallback_norm[hemi].get("hw_up") or []
                    cand_lo = fallback_norm[hemi].get("hw_lo") or []
                if cand_up:
                    hw_up_vals = list(cand_up)
                    hw_lo_vals = list(cand_lo)
                    inherited_hw = True

            def _is_valid_finite_num(val: Any) -> TypeGuard[float | int]:
                if val is None or isinstance(val, bool):
                    return False
                try:
                    return bool(np.isfinite(float(val)))
                except (TypeError, ValueError, OverflowError):
                    return False

            has_custom = (
                _is_valid_finite_num(cust_up)
                and _is_valid_finite_num(cust_lo)
                and float(cust_up) > 0.0
            )

            if has_custom:
                upper_t = float(0.0 if cust_up is None else cust_up)
                lower_t = float(
                    min(float(0.0 if cust_lo is None else cust_lo), upper_t)
                )
                threshold_source = "Clinician Custom Threshold Simulator"
                is_simulated = True
            elif hw_up_vals:
                upper_t = float(hw_up_vals[-1])
                lower_t = (
                    float(hw_lo_vals[-1])
                    if hw_lo_vals
                    else float(0.65 * upper_t)
                )
                threshold_source = (
                    "Hardware Reference Thresholds (Selected Window)"
                    if inherited_hw
                    else "Hardware Configured (Percept JSON)"
                )
                is_simulated = bool(inherited_hw)
            else:
                if len(v_lfp) < 2:
                    continue
                upper_t = 0.0
                lower_t = 0.0
                threshold_source = (
                    "Simulated Dual-Threshold (Daytime Awake P75 / P25)"
                )
                is_simulated = True

            # Scope residency strictly to the matching active hardware aDBS/FOI
            # epoch unless the clinician explicitly chose an analysis window
            if not is_explicit and hw_up_vals and not inherited_hw:
                ref_hw_up = float(hw_up_vals[-1])
                ref_hw_lo = (
                    float(hw_lo_vals[-1])
                    if hw_lo_vals
                    else float(0.65 * ref_hw_up)
                )
                ep_m = np.isfinite(u_col) & (np.abs(u_col - ref_hw_up) < 1e-3)
                if np.any(np.isfinite(l_col)):
                    ep_m = (
                        ep_m
                        & np.isfinite(l_col)
                        & (np.abs(l_col - ref_hw_lo) < 1e-3)
                    )
                if "mon_hz_seq" in df_h.columns:
                    hz_col = df_h["mon_hz_seq"].to_numpy(dtype=float)[valid_m]
                    fin_hz = hz_col[ep_m & np.isfinite(hz_col)]
                    if len(fin_hz) > 0:
                        ep_m = ep_m & (np.abs(hz_col - fin_hz[-1]) < 0.05)
                if int(np.sum(ep_m)) == 0:
                    continue
                v_lfp = v_lfp[ep_m]
                hours = hours[ep_m]
                v_awake = v_awake[ep_m]
                u_col = u_col[ep_m]
                l_col = l_col[ep_m]
                mode_col = mode_col[ep_m]
                dt_valid = dt_valid.iloc[np.where(ep_m)[0]]
            elif (
                not is_explicit
                and is_simulated
                and x_range is None
                and "mon_hz_seq" in df_h.columns
            ):
                hz_col = df_h["mon_hz_seq"].to_numpy(dtype=float)[valid_m]
                fin_hz = hz_col[np.isfinite(hz_col)]
                if len(fin_hz) >= 4 and (
                    float(np.max(fin_hz) - np.min(fin_hz)) > 0.05
                ):
                    hz_m = np.isfinite(hz_col) & (
                        np.abs(hz_col - fin_hz[-1]) < 0.05
                    )
                    if int(np.sum(hz_m)) >= 4:
                        v_lfp = v_lfp[hz_m]
                        hours = hours[hz_m]
                        v_awake = v_awake[hz_m]
                        u_col = u_col[hz_m]
                        l_col = l_col[hz_m]
                        mode_col = mode_col[hz_m]
                        dt_valid = dt_valid.iloc[np.where(hz_m)[0]]

            if is_simulated and not has_custom and not hw_up_vals:
                ref_vals = v_lfp[v_awake] if np.sum(v_awake) >= 4 else v_lfp
                upper_t = float(np.percentile(ref_vals, 75.0))
                lower_t = float(np.percentile(ref_vals, 25.0))

            # Classify observed hardware closed-loop control per bin first
            # (independent of whether thresholds changed across epochs).
            non_adap_modes = {
                "NOT_CONFIGURED",
                "DISABLED",
                "OFF",
                "PASSIVE",
                "CDBS",
                "OPEN_LOOP",
                "FALSE",
                "0",
                "NONE",
            }
            mode_allows_adbs = np.array(
                [
                    False
                    if mv is False
                    else (
                        str(mv or "")
                        .strip()
                        .rsplit(".", maxsplit=1)[-1]
                        .upper()
                        not in non_adap_modes
                    )
                    for mv in mode_col
                ],
                dtype=bool,
            )
            obs_adbs_m = (
                np.isfinite(u_col)
                & (u_col > 0.0)
                & (u_col < 4294967295.0)
                & mode_allows_adbs
            )
            same_thr_m = obs_adbs_m & (np.abs(u_col - upper_t) < 1e-3)
            if np.any(np.isfinite(l_col)):
                same_thr_m = same_thr_m & (
                    ~np.isfinite(l_col) | (np.abs(l_col - lower_t) < 1e-3)
                )

            n_closed_loop_bins = int(np.sum(obs_adbs_m))
            n_open_loop_bins = int(len(v_lfp) - n_closed_loop_bins)
            if (
                not has_custom
                and hw_up_vals
                and not inherited_hw
                and n_open_loop_bins == 0
                and len(v_lfp) > 0
                and bool(np.all(same_thr_m))
            ):
                operating_regime = "closed_loop_adbs"
                is_simulated = False
            elif has_custom and n_open_loop_bins == 0 and len(v_lfp) > 0:
                operating_regime = "simulated_custom_on_adbs"
                is_simulated = True
                threshold_source = "Clinician Custom Threshold Simulator"
            elif n_open_loop_bins == 0 and len(v_lfp) > 0:
                operating_regime = "reprogrammed_closed_loop_adbs"
                is_simulated = True
                threshold_source = (
                    "Hardware Reference Thresholds (Latest Active aDBS Epoch)"
                )
            elif 0 < n_closed_loop_bins < len(v_lfp):
                operating_regime = "mixed_cdbs_adbs"
                is_simulated = True
                if not has_custom:
                    threshold_source = (
                        "Hardware Reference Thresholds "
                        "(Mixed cDBS / aDBS Window)"
                    )
            else:
                operating_regime = "counterfactual_cdbs"
                is_simulated = True
                if hw_up_vals and not has_custom:
                    threshold_source = (
                        "Hardware Reference Thresholds (Selected Window)"
                    )

            h_min_dt, h_max_dt = dt_valid.iloc[0], dt_valid.iloc[-1]
            if all_min_dt is None or h_min_dt < all_min_dt:
                all_min_dt = h_min_dt
            if all_max_dt is None or h_max_dt > all_max_dt:
                all_max_dt = h_max_dt

            def _calc_split(arr: np.ndarray, up_v: float, lo_v: float) -> dict:
                n_tot = len(arr)
                if n_tot == 0:
                    return {
                        "n_samples": 0,
                        "pct_above": 0.0,
                        "pct_between": 0.0,
                        "pct_below": 0.0,
                        "assessable": False,
                    }
                n_abv = int(np.sum(arr > up_v))
                n_blw = int(np.sum(arr < lo_v))
                n_btw = n_tot - n_abv - n_blw
                return {
                    "n_samples": n_tot,
                    "pct_above": float(100.0 * n_abv / n_tot),
                    "pct_between": float(100.0 * n_btw / n_tot),
                    "pct_below": float(100.0 * n_blw / n_tot),
                    "assessable": True,
                }

            def _calc_contemporaneous_split(
                arr: np.ndarray,
                u_vec: np.ndarray,
                l_vec: np.ndarray,
                adbs_mask: np.ndarray,
            ) -> dict:
                sub_arr = arr[adbs_mask]
                n_tot = len(sub_arr)
                if n_tot == 0:
                    return {
                        "n_samples": 0,
                        "pct_above": 0.0,
                        "pct_between": 0.0,
                        "pct_below": 0.0,
                    }
                sub_u = u_vec[adbs_mask]
                sub_l = np.where(
                    np.isfinite(l_vec[adbs_mask]),
                    l_vec[adbs_mask],
                    0.65 * sub_u,
                )
                n_abv = int(np.sum(sub_arr > sub_u))
                n_blw = int(np.sum(sub_arr < sub_l))
                n_btw = n_tot - n_abv - n_blw
                return {
                    "n_samples": n_tot,
                    "pct_above": float(100.0 * n_abv / n_tot),
                    "pct_between": float(100.0 * n_btw / n_tot),
                    "pct_below": float(100.0 * n_blw / n_tot),
                }

            res_24h = _calc_split(v_lfp, upper_t, lower_t)
            res_awake = _calc_split(v_lfp[v_awake], upper_t, lower_t)
            res_sleep = _calc_split(v_lfp[~v_awake], upper_t, lower_t)
            contemp_24h = _calc_contemporaneous_split(
                v_lfp, u_col, l_col, obs_adbs_m
            )

            low_sample_caution = bool(len(v_lfp) < 4)
            if int(res_awake["n_samples"]) == 0:
                guidance = (
                    "No daytime awake samples (08:00–22:00) in selected window "
                    "— daytime hold-zone residency is unavailable (nocturnal "
                    "bins only)."
                )
            elif operating_regime == "closed_loop_adbs":
                if res_awake["pct_above"] > 40.0:
                    pct_abv = res_awake["pct_above"]
                    guidance = (
                        f"Daytime residency is {pct_abv:.1f}% above "
                        "Upper Threshold (aDBS stays near Imax) — consider "
                        "raising Upper Threshold if symptoms are controlled."
                    )
                elif res_awake["pct_below"] > 50.0:
                    pct_blw = res_awake["pct_below"]
                    guidance = (
                        f"Daytime residency is {pct_blw:.1f}% below "
                        "Lower Threshold (aDBS stays near Imin) — consider "
                        "lowering Lower Threshold."
                    )
                else:
                    guidance = "✓ Balanced daytime hold-zone residency."
            elif operating_regime == "simulated_custom_on_adbs":
                if res_awake["pct_above"] > 40.0:
                    guidance = (
                        "Simulated daytime occupancy is "
                        f"{res_awake['pct_above']:.1f}% above candidate Upper "
                        "Threshold (closed-loop aDBS data) — consider raising "
                        "candidate Upper Threshold."
                    )
                elif res_awake["pct_below"] > 50.0:
                    guidance = (
                        "Simulated daytime occupancy is "
                        f"{res_awake['pct_below']:.1f}% below candidate Lower "
                        "Threshold (closed-loop aDBS data) — consider lowering "
                        "candidate Lower Threshold."
                    )
                else:
                    guidance = (
                        "✓ Balanced simulated daytime occupancy across "
                        "candidate hold-zone bounds (closed-loop aDBS data)."
                    )
            elif operating_regime == "reprogrammed_closed_loop_adbs":
                if res_awake["pct_above"] > 40.0:
                    guidance = (
                        "Projected daytime occupancy is "
                        f"{res_awake['pct_above']:.1f}% above Upper Threshold "
                        "(reference projection across closed-loop aDBS "
                        "epochs) — consider a higher candidate Upper Threshold."
                    )
                elif res_awake["pct_below"] > 50.0:
                    guidance = (
                        "Projected daytime occupancy is "
                        f"{res_awake['pct_below']:.1f}% below Lower Threshold "
                        "(reference projection across closed-loop aDBS "
                        "epochs) — consider a lower candidate Lower Threshold."
                    )
                else:
                    guidance = (
                        "✓ Balanced projected daytime occupancy across "
                        "reference hold-zone bounds (closed-loop aDBS epochs)."
                    )
            else:
                if res_awake["pct_above"] > 40.0:
                    guidance = (
                        "Projected daytime occupancy is "
                        f"{res_awake['pct_above']:.1f}% above Upper Threshold "
                        "(open-loop projection; no closed-loop ramping in "
                        "uncontrolled bins) — consider a higher candidate "
                        "Upper Threshold."
                    )
                elif res_awake["pct_below"] > 50.0:
                    guidance = (
                        "Projected daytime occupancy is "
                        f"{res_awake['pct_below']:.1f}% below Lower Threshold "
                        "(open-loop projection; no closed-loop ramping in "
                        "uncontrolled bins) — consider a lower candidate "
                        "Lower Threshold."
                    )
                else:
                    guidance = (
                        "✓ Balanced projected daytime occupancy across "
                        "candidate hold-zone bounds (open-loop projection)."
                    )
            if low_sample_caution:
                guidance = (
                    f"{guidance} · Low sample (n = {len(v_lfp)} bins; <40 min) "
                    "— interpret cautiously."
                )

            day_night_mod = cls._compute_day_night_modulation(dt_valid, v_lfp)
            hemi_results[hemi] = {
                "hemisphere": hemi,
                "upper_threshold": upper_t,
                "lower_threshold": lower_t,
                "threshold_source": threshold_source,
                "is_simulated": is_simulated,
                "operating_regime": operating_regime,
                "n_closed_loop_bins": n_closed_loop_bins,
                "n_open_loop_bins": n_open_loop_bins,
                "low_sample_caution": low_sample_caution,
                "all_24h": res_24h,
                "contemporaneous_24h": contemp_24h,
                "daytime_awake": res_awake,
                "night_sleep": res_sleep,
                "day_night_modulation": day_night_mod,
                "awake_hours": (hr_lo, hr_hi),
                "clinical_guidance": guidance,
                "monitor_channel": hemi_norm[hemi].get("mon_ch", ""),
                "monitor_freq_hz": hemi_norm[hemi].get("mon_freq_hz"),
                "monitor_band_label": hemi_norm[hemi].get("mon_band_label", ""),
            }

        scope_span_label = ""
        if all_min_dt is not None and all_max_dt is not None:
            if len(parsed_ivs) >= 2:
                dur_d = (
                    sum(
                        max(0.0, (b_e - b_s).total_seconds())
                        for b_s, b_e in parsed_ivs
                    )
                    / 86400.0
                )
            else:
                dur_d = max(
                    0.0, (all_max_dt - all_min_dt).total_seconds() / 86400.0
                )
            dur_str = (
                f"{dur_d:.1f}d" if dur_d >= 1.0 else f"{dur_d * 24.0:.1f}h"
            )
            if len(parsed_ivs) >= 2:
                scope_span_label = (
                    f"{len(parsed_ivs)} Bouts · "
                    f"{all_min_dt.strftime('%Y-%m-%d')} → "
                    f"{all_max_dt.strftime('%Y-%m-%d')} ({dur_str})"
                )
            elif is_explicit and dur_d < 3.0:
                scope_span_label = (
                    f"{all_min_dt.strftime('%Y-%m-%d %H:%M')} → "
                    f"{all_max_dt.strftime('%Y-%m-%d %H:%M')} ({dur_str})"
                )
            else:
                scope_span_label = (
                    f"{all_min_dt.strftime('%Y-%m-%d')} → "
                    f"{all_max_dt.strftime('%Y-%m-%d')} ({dur_str})"
                )

        return {
            "hemispheres": hemi_results,
            "scope_span_label": scope_span_label,
        }

    @classmethod
    def prepare_circadian_actigraphy_heatmap(
        cls,
        plotting_data: list,
        bin_minutes: int = 10,
        x_range=None,
        allowed_dates=None,
    ) -> dict:
        """Compute 24-hour circadian LFP profile and day/night modulation stats.

        Aggregates chronic 10-minute `LFPTrendLogs` (`Percept LFP LSB / a.u.`)
        by clock hour (`0..23`) and quantifies daytime (`08:00–20:00`) vs.
        nocturnal (`00:00–06:00`) median LFP modulation (`pct_delta` in `%`) per
        hemisphere (van Rheede et al., *npj Parkinsons Dis.* 2022).

        Args:
            plotting_data: Per-hemisphere timeline list from
                `prepare_lfp_plot_data` (`Percept LFP LSB / a.u.`).
            bin_minutes: Temporal bin resolution in minutes (default `10`).
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` zoom
                window filter.
            allowed_dates (Sequence[str] | set[str] | None): Optional subset of
                `YYYY-MM-DD` calendar dates (e.g. selected Episode or zoom).

        Returns:
            Dictionary with `available`, `bin_minutes`, and `hemispheres`
            mapping `"Left"`/`"Right"` to `hourly_medians` (`LSB / a.u.`),
            `day_median`, `night_median`, `pct_delta` (`%`), and monitor band
            metadata (`Hz`).
        """
        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        if not hemi_norm:
            return {
                "available": False,
                "hemispheres": {},
                "bin_minutes": int(max(1, bin_minutes)),
            }

        allowed_set = (
            {str(d) for d in allowed_dates if d}
            if allowed_dates is not None
            else None
        )
        eff_bin = int(max(1, bin_minutes))
        hemi_out = {}
        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            df_h = hemi_norm[hemi]["df"]
            v_lfp = df_h["lfp"].to_numpy(dtype=float)
            valid_m = np.isfinite(v_lfp) & (v_lfp > 0) & (v_lfp < 4294967295)
            if allowed_set is not None and len(df_h) > 0:
                date_strs = df_h["_dt"].dt.strftime("%Y-%m-%d")
                valid_m = valid_m & date_strs.isin(allowed_set).to_numpy()
            if int(np.sum(valid_m)) < 1:
                continue
            dt_valid = df_h["_dt"].iloc[np.where(valid_m)[0]]
            lfp_valid = v_lfp[valid_m]
            hours_arr = dt_valid.dt.hour.to_numpy()
            day_night_mod = cls._compute_day_night_modulation(
                dt_valid, lfp_valid
            )
            hourly_medians = {}
            for hr in range(24):
                hr_vals = lfp_valid[hours_arr == hr]
                hourly_medians[hr] = (
                    round(float(np.median(hr_vals)), 2)
                    if len(hr_vals) > 0
                    else None
                )
            hemi_out[hemi] = {
                "hemisphere": hemi,
                "n_samples": int(len(lfp_valid)),
                "hourly_medians": hourly_medians,
                "day_night_modulation": day_night_mod,
                "day_median": day_night_mod["day_median"],
                "night_median": day_night_mod["night_median"],
                "pct_delta": day_night_mod["pct_delta"],
                "monitor_channel": hemi_norm[hemi].get("mon_ch", ""),
                "monitor_freq_hz": hemi_norm[hemi].get("mon_freq_hz"),
                "monitor_band_label": hemi_norm[hemi].get("mon_band_label", ""),
            }

        return {
            "available": bool(hemi_out),
            "hemispheres": hemi_out,
            "bin_minutes": eff_bin,
        }

    @classmethod
    def compute_event_triggered_lfp_response(
        cls,
        plotting_data: list,
        events_df: pd.DataFrame,
        event_filter: str = None,
        window_min: tuple = (-30, 90),
        bin_min: int = 10,
        pre_window_min: tuple = (-10, 0),
        post_window_min: tuple = (30, 70),
        x_range=None,
    ) -> dict:
        """Compute peri-event LFP trajectory aligned to logged patient events.

        Aligns chronic 10-minute `LFPTrendLogs` (`Percept LFP LSB / a.u.`,
        clinician-configured `+/- 2.5 Hz` monitor band) around patient-logged
        events (e.g., oral Levodopa intake) and compares the pre-event baseline
        window (`-10..0 min`) against the post-event effect window (`+30..+70
        min`; Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J.
        Neurol.* 2021).

        Neurophysiological Note:
          - Low-Beta (`13–20 Hz`) reflects dopamine-sensitive striato-pallidal-
            STN synchrony and typically shows pronounced post-Levodopa drops.
          - High-Beta (`> 20.5 Hz`) reflects hyperdirect cortico-STN coupling
            and typically exhibits smaller Levodopa LFP modulation.

        Args:
            plotting_data: Per-hemisphere timeline list from
                `prepare_lfp_plot_data` (`Percept LFP LSB / a.u.`).
            events_df: Patient event log `DataFrame` (or list of dicts) with
                `DateTime` / `Date Time` and `EventName` / `Event Name`.
            event_filter: Optional substring or label selecting an event class.
            window_min: Peri-event alignment span `(start_min, end_min)` in
                minutes (default `(-30, 90)`).
            bin_min: Peri-event bin width in minutes (default `10`).
            pre_window_min: Pre-event baseline window `(start_min, end_min)` in
                minutes (default `(-10, 0)`).
            post_window_min: Post-event target effect window `(start_min,
                end_min)` in minutes (default `(30, 70)`).
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` zoom
                window filter.

        Returns:
            Dictionary with `has_events`, `event_type`, `n_events`, window
            bounds, and per-hemisphere `curve` trajectories (`Percept LFP LSB /
            a.u.` and `%` change from baseline), nadir latency, and paired
            pre/post summary statistics.
        """
        if not plotting_data or events_df is None:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}
        if isinstance(events_df, list):
            events_df = pd.DataFrame(events_df)
        if not isinstance(events_df, pd.DataFrame) or events_df.empty:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}

        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        if not hemi_norm:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}

        ev_df = events_df.copy()
        dt_col = (
            "DateTime"
            if "DateTime" in ev_df.columns
            else ("Date Time" if "Date Time" in ev_df.columns else None)
        )
        nm_col = (
            "EventName"
            if "EventName" in ev_df.columns
            else ("Event Name" if "Event Name" in ev_df.columns else None)
        )
        if not dt_col:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}
        ev_df["_dt"] = pd.to_datetime(
            ev_df[dt_col], errors="coerce", utc=True
        ).dt.tz_localize(None)
        ev_df = ev_df.dropna(subset=["_dt"]).sort_values("_dt")
        if (
            x_range
            and len(x_range) == 2
            and x_range[0] is not None
            and x_range[1] is not None
        ):
            try:
                xr0 = pd.to_datetime(x_range[0], utc=True).tz_localize(None)
                xr1 = pd.to_datetime(x_range[1], utc=True).tz_localize(None)
                ev_df = ev_df[(ev_df["_dt"] >= xr0) & (ev_df["_dt"] <= xr1)]
            except (ValueError, TypeError, OverflowError):
                pass
        if ev_df.empty:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}

        if event_filter and event_filter != "All Logged Events" and nm_col:
            filt_m = (
                ev_df[nm_col]
                .astype(str)
                .str.contains(event_filter, case=False, na=False, regex=False)
            )
            if not filt_m.any():
                filt_m = (
                    ev_df[nm_col]
                    .astype(str)
                    .str.contains(event_filter, case=False, na=False)
                )
            if filt_m.any():
                ev_df = ev_df[filt_m]
                matched_event_type = event_filter
            else:
                matched_event_type = "All Logged Events"
        elif nm_col:
            uniq_names = sorted(set(ev_df[nm_col].astype(str)))
            matched_event_type = (
                uniq_names[0]
                if len(uniq_names) == 1
                else (
                    "All Logged Events"
                    if event_filter == "All Logged Events"
                    else "Logged Patient Events"
                )
            )
        else:
            matched_event_type = "Logged Patient Events"

        b_step = max(1, int(bin_min))
        w_lo = int(np.floor(float(window_min[0]) / b_step) * b_step)
        w_hi = int(np.ceil(float(window_min[1]) / b_step) * b_step)
        pre_lo, pre_hi = float(pre_window_min[0]), float(pre_window_min[1])
        post_lo, post_hi = float(post_window_min[0]), float(post_window_min[1])
        bins = list(range(w_lo, w_hi + b_step, b_step))
        ev_times = ev_df["_dt"].tolist()

        hemi_curves = {}
        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            df_h = hemi_norm[hemi]["df"]
            lfp_times = df_h["_dt"].to_numpy(dtype="datetime64[ns]")
            vals_all = df_h["lfp"].to_numpy(dtype=float).copy()
            # Filter out hardware overflow & extreme artifact spikes (> Q3 + 3.0
            # * IQR)
            fin_m = np.isfinite(vals_all) & (vals_all > 0) & (vals_all < 1e6)
            if int(np.sum(fin_m)) < 3:
                continue
            q25_all, q75_all = np.percentile(vals_all[fin_m], [25.0, 75.0])
            iqr_all = max(q75_all - q25_all, 1.0)
            vals_all[~fin_m | (vals_all > (q75_all + 3.0 * iqr_all))] = np.nan

            bin_raw = {b: [] for b in bins}
            bin_pct = {b: [] for b in bins}
            ev_pre_vals = []
            ev_post_vals = []
            ev_win_pct_changes = []
            n_valid_events = 0

            for t_ev in ev_times:
                dt_mins = (lfp_times - np.datetime64(t_ev)) / np.timedelta64(
                    1, "m"
                )
                win_m = (
                    (dt_mins >= (min(w_lo, pre_lo) - 0.5 * bin_min))
                    & (dt_mins <= (max(w_hi, post_hi) + 0.5 * bin_min))
                    & np.isfinite(vals_all)
                )
                if int(np.sum(win_m)) < 2:
                    continue
                sub_t = dt_mins[win_m]
                sub_v = vals_all[win_m]

                # Pre-event baseline in [pre_lo - 5, pre_hi + 5] min
                base_m = (sub_t >= (pre_lo - 5.0)) & (sub_t <= (pre_hi + 5.0))
                if np.any(base_m):
                    base_val = float(np.median(sub_v[base_m]))
                else:
                    base_val = float(sub_v[0])
                if base_val <= 1e-9 or not np.isfinite(base_val):
                    continue

                n_valid_events += 1
                post_m = (sub_t >= (post_lo - 5.0)) & (sub_t <= (post_hi + 5.0))
                if np.any(post_m):
                    post_val = float(np.median(sub_v[post_m]))
                    ev_pre_vals.append(base_val)
                    ev_post_vals.append(post_val)
                    ev_win_pct_changes.append(
                        float(100.0 * (post_val - base_val) / base_val)
                    )

                for t_rel, v_rel in zip(sub_t, sub_v):
                    b_near = int(round(float(t_rel) / bin_min) * bin_min)
                    if b_near in bin_raw:
                        bin_raw[b_near].append(float(v_rel))
                        bin_pct[b_near].append(
                            float(100.0 * (v_rel - base_val) / base_val)
                        )

            if n_valid_events == 0:
                continue

            curve_rows = []
            for b in bins:
                r_list = bin_raw[b]
                p_list = bin_pct[b]
                if not r_list:
                    continue
                cnt = len(r_list)
                r_arr = np.asarray(r_list, dtype=float)
                p_arr = np.asarray(p_list, dtype=float)
                m_raw = float(np.mean(r_arr))
                sem_raw = (
                    float(np.std(r_arr, ddof=1) / np.sqrt(cnt))
                    if cnt > 1
                    else 0.0
                )
                med_raw = float(np.median(r_arr))
                q25_raw, q75_raw = (
                    (float(x) for x in np.percentile(r_arr, [25.0, 75.0]))
                    if cnt > 1
                    else (med_raw, med_raw)
                )

                m_pct = float(np.mean(p_arr))
                sem_pct = (
                    float(np.std(p_arr, ddof=1) / np.sqrt(cnt))
                    if cnt > 1
                    else 0.0
                )
                med_pct = float(np.median(p_arr))
                q25_pct, q75_pct = (
                    (float(x) for x in np.percentile(p_arr, [25.0, 75.0]))
                    if cnt > 1
                    else (med_pct, med_pct)
                )

                curve_rows.append(
                    {
                        "bin_min": b,
                        "n_events": cnt,
                        "mean_lfp": m_raw,
                        "sem_lfp": sem_raw,
                        "median_lfp": med_raw,
                        "q25_lfp": q25_raw,
                        "q75_lfp": q75_raw,
                        "mean_pct_change": m_pct,
                        "sem_pct_change": sem_pct,
                        "median_pct_change": med_pct,
                        "q25_pct_change": q25_pct,
                        "q75_pct_change": q75_pct,
                    }
                )

            if not curve_rows:
                continue

            post_rows = [r for r in curve_rows if r["bin_min"] > 0]
            if post_rows:
                nadir_row = min(post_rows, key=lambda r: r["median_pct_change"])
                nadir_min = int(nadir_row["bin_min"])
                max_supp_pct = float(
                    -min(r["median_pct_change"] for r in post_rows)
                )
                onset_cands = [
                    r["bin_min"]
                    for r in post_rows
                    if r["median_pct_change"] <= -12.0
                ]
                onset_min = int(onset_cands[0]) if onset_cands else None
                reb_cands = [
                    r["bin_min"]
                    for r in post_rows
                    if r["bin_min"] > nadir_min
                    and r["median_pct_change"] >= -5.0
                ]
                rebound_min = int(reb_cands[0]) if reb_cands else None
            else:
                nadir_min = None
                max_supp_pct = 0.0
                onset_min = None
                rebound_min = None

            # Compute Target Post-Window vs Pre-Window direct comparison stats
            # (strictly paired within each event)
            if ev_win_pct_changes:
                w_arr = np.asarray(ev_win_pct_changes, dtype=float)
                pre_arr = np.asarray(ev_pre_vals, dtype=float)
                post_arr = np.asarray(ev_post_vals, dtype=float)
                delta_arr = post_arr - pre_arr
                win_med_pct = float(np.median(w_arr))
                win_q25_pct, win_q75_pct = (
                    (float(x) for x in np.percentile(w_arr, [25.0, 75.0]))
                    if len(w_arr) > 1
                    else (win_med_pct, win_med_pct)
                )
                win_mean_pct = float(np.mean(w_arr))
                win_sem_pct = (
                    float(np.std(w_arr, ddof=1) / np.sqrt(len(w_arr)))
                    if len(w_arr) > 1
                    else 0.0
                )
                pre_med_lfp = float(np.median(pre_arr))
                paired_med_delta_au = float(np.median(delta_arr))
                post_med_lfp = float(
                    max(0.0, pre_med_lfp * (1.0 + win_med_pct / 100.0))
                )
                pre_mean_lfp = float(np.mean(pre_arr))
                paired_mean_delta_au = float(np.mean(delta_arr))
                post_mean_lfp = float(
                    max(0.0, pre_mean_lfp * (1.0 + win_mean_pct / 100.0))
                )
            else:
                in_post_rows = [
                    r for r in curve_rows if post_lo <= r["bin_min"] <= post_hi
                ] or post_rows
                in_pre_rows = [
                    r for r in curve_rows if pre_lo <= r["bin_min"] <= pre_hi
                ] or curve_rows[:1]
                win_med_pct = (
                    float(
                        np.median(
                            [r["median_pct_change"] for r in in_post_rows]
                        )
                    )
                    if in_post_rows
                    else 0.0
                )
                win_q25_pct = (
                    float(
                        np.median([r["q25_pct_change"] for r in in_post_rows])
                    )
                    if in_post_rows
                    else win_med_pct
                )
                win_q75_pct = (
                    float(
                        np.median([r["q75_pct_change"] for r in in_post_rows])
                    )
                    if in_post_rows
                    else win_med_pct
                )
                win_mean_pct = (
                    float(np.mean([r["mean_pct_change"] for r in in_post_rows]))
                    if in_post_rows
                    else 0.0
                )
                win_sem_pct = (
                    float(np.mean([r["sem_pct_change"] for r in in_post_rows]))
                    if in_post_rows
                    else 0.0
                )
                pre_med_lfp = (
                    float(np.median([r["median_lfp"] for r in in_pre_rows]))
                    if in_pre_rows
                    else 0.0
                )
                post_med_lfp = float(
                    max(0.0, pre_med_lfp * (1.0 + win_med_pct / 100.0))
                )
                paired_med_delta_au = post_med_lfp - pre_med_lfp
                pre_mean_lfp = (
                    float(np.mean([r["mean_lfp"] for r in in_pre_rows]))
                    if in_pre_rows
                    else 0.0
                )
                post_mean_lfp = float(
                    max(0.0, pre_mean_lfp * (1.0 + win_mean_pct / 100.0))
                )
                paired_mean_delta_au = post_mean_lfp - pre_mean_lfp

            hemi_curves[hemi] = {
                "hemisphere": hemi,
                "n_events": n_valid_events,
                "curve": curve_rows,
                "onset_min": onset_min,
                "nadir_min": nadir_min,
                "max_suppression_pct": max_supp_pct,
                "rebound_min": rebound_min,
                "pre_window_min": (int(pre_lo), int(pre_hi)),
                "post_window_min": (int(post_lo), int(post_hi)),
                "pre_median_lfp": pre_med_lfp,
                "post_median_lfp": post_med_lfp,
                "paired_median_delta_au": paired_med_delta_au,
                "pre_mean_lfp": pre_mean_lfp,
                "post_mean_lfp": post_mean_lfp,
                "paired_mean_delta_au": paired_mean_delta_au,
                "window_median_pct_change": win_med_pct,
                "window_q25_pct_change": win_q25_pct,
                "window_q75_pct_change": win_q75_pct,
                "window_mean_pct_change": win_mean_pct,
                "window_sem_pct_change": win_sem_pct,
                "monitor_channel": hemi_norm[hemi].get("mon_ch", ""),
                "monitor_freq_hz": hemi_norm[hemi].get("mon_freq_hz"),
                "monitor_band_label": hemi_norm[hemi].get("mon_band_label", ""),
            }

        return {
            "has_events": bool(hemi_curves),
            "event_type": matched_event_type,
            "n_events": len(ev_times),
            "window_min": (w_lo, w_hi),
            "pre_window_min": (int(pre_lo), int(pre_hi)),
            "post_window_min": (int(post_lo), int(post_hi)),
            "hemispheres": hemi_curves,
        }

    @staticmethod
    def parse_medication_schedule_hours(schedule_str: str) -> list:
        """
        Parse a clinician-entered comma/semicolon-separated daily medication
        intake schedule
        (e.g. '07:00, 11:30, 15:00, 19:30') into sorted validated dicts:
        `[{'label': '07:00', 'hour_float': 7.0}, ...]`.
        """
        if not schedule_str or not isinstance(schedule_str, str):
            return []
        parsed: list[dict] = []
        seen = set()
        for raw_tok in re.split(r"[,;|\s]+", schedule_str.strip()):
            tok = raw_tok.strip()
            if not tok:
                continue
            m = re.match(r"^(\d{1,2})(?::(\d{2}))?$", tok)
            if not m:
                continue
            hh = int(m.group(1))
            mm = int(m.group(2) or "0")
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                h_float = round(hh + mm / 60.0, 4)
                lbl = f"{hh:02d}:{mm:02d}"
                if lbl not in seen:
                    seen.add(lbl)
                    parsed.append({"label": lbl, "hour_float": h_float})
        parsed.sort(key=lambda x: float(x["hour_float"]))
        return parsed

    @classmethod
    def compute_adbs_threshold_proposal(
        cls,
        plotting_data: list,
        lower_pct: float = 25.0,
        upper_pct: float = 75.0,
        awake_hours: tuple = (8, 22),
        waking_only: bool = True,
        x_range: tuple | list | None = None,
        allowed_intervals: list | tuple | None = None,
        explicit_window: bool = False,
    ) -> dict:
        """Propose Dual- and Single-Threshold aDBS bounds from chronic LFP logs.

        Computes empirical Lower (`P_low`), Upper (`P_high`), and Single-
        Threshold median (`P50`) LFP cutoffs in `Percept LFP LSB / a.u.` from
        10-minute `LFPTrendLogs` across daytime waking hours (`awake_hours`,
        avoiding nocturnal sleep beta drop) or full 24-hour logs, with simulated
        zone residency percentages (Stanslaski et al., *npj Parkinsons Dis.*
        2024; van Rheede et al., *npj Parkinsons Dis.* 2022).

        Args:
            plotting_data: Per-hemisphere timeline list from
                `prepare_lfp_plot_data` (`Percept LFP LSB / a.u.`).
            lower_pct: Percentile (`5..49`) for the Dual-Threshold Lower cutoff
                (default `25.0`).
            upper_pct: Percentile (`51..95`) for the Dual-Threshold Upper cutoff
                (default `75.0`).
            awake_hours: Daytime waking window `(start_hour, end_hour)` in 24 h
                clock time (default `(8, 22)`).
            waking_only: If True, fit percentiles exclusively on waking-hour
                samples when at least 6 waking bins exist.
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` zoom
                window filter.
            allowed_intervals: Optional list of `(start_dt, end_dt)` active
                windows to include.
            explicit_window: Whether the clinician explicitly chose an analysis
                sub-window.

        Returns:
            Dictionary with `has_proposals`, percentile/hour settings, and
            `hemispheres` mapping `"Left"`/`"Right"` to `proposed_lower_au`,
            `proposed_upper_au`, `proposed_single_median_au`, `iqr_au` (`Percept
            LFP LSB / a.u.`), `monitor_freq_hz` (`Hz`), and simulated residency.
        """
        lo_p = float(np.clip(lower_pct, 5.0, 49.0))
        hi_p = float(np.clip(upper_pct, max(lo_p + 5.0, 51.0), 95.0))
        hr_lo, hr_hi = int(awake_hours[0]), int(awake_hours[1])
        parsed_ivs = cls._parse_naive_utc_bounds(allowed_intervals)
        is_explicit = bool(explicit_window or parsed_ivs)

        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        proposals = {}
        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            df_h = hemi_norm[hemi]["df"]
            if parsed_ivs:
                df_h = cls._filter_df_by_intervals(df_h, parsed_ivs)
            if df_h.empty:
                continue
            v_lfp = df_h["lfp"].to_numpy(dtype=float)
            valid_m = np.isfinite(v_lfp) & (v_lfp > 0) & (v_lfp < 4294967295)
            if int(np.sum(valid_m)) < 4:
                continue
            v_all = v_lfp[valid_m]
            hours = df_h["_dt"].dt.hour.to_numpy()[valid_m]
            if (
                not is_explicit
                and x_range is None
                and "mon_hz_seq" in df_h.columns
            ):
                hz_col = df_h["mon_hz_seq"].to_numpy(dtype=float)[valid_m]
                fin_hz = hz_col[np.isfinite(hz_col)]
                if len(fin_hz) >= 4 and (
                    float(np.max(fin_hz) - np.min(fin_hz)) > 0.05
                ):
                    hz_m = np.isfinite(hz_col) & (
                        np.abs(hz_col - fin_hz[-1]) < 0.05
                    )
                    if int(np.sum(hz_m)) >= 4:
                        v_all = v_all[hz_m]
                        hours = hours[hz_m]
            awake_m = (hours >= hr_lo) & (hours < hr_hi)
            v_awake = v_all[awake_m]

            used_waking = bool(waking_only and len(v_awake) >= 6)
            ref_arr = v_awake if used_waking else v_all

            prop_lo = float(np.percentile(ref_arr, lo_p))
            prop_hi = float(np.percentile(ref_arr, hi_p))
            prop_single_med = float(np.percentile(ref_arr, 50.0))
            iqr_val = float(
                np.percentile(ref_arr, 75.0) - np.percentile(ref_arr, 25.0)
            )

            def _zone_pcts(
                arr: np.ndarray,
                lo_v: float = prop_lo,
                hi_v: float = prop_hi,
            ) -> dict:
                n_tot = float(len(arr))
                n_blw = int(np.sum(arr < lo_v))
                n_abv = int(np.sum(arr > hi_v))
                n_in = len(arr) - n_blw - n_abv
                return {
                    "below_pct": round(100.0 * n_blw / n_tot, 1),
                    "in_window_pct": round(100.0 * n_in / n_tot, 1),
                    "above_pct": round(100.0 * n_abv / n_tot, 1),
                }

            ref_basis_str = (
                f"Daytime Waking ({hr_lo:02d}:00–{hr_hi:02d}:00)"
                if used_waking
                else "All 24h Samples"
            )
            proposals[hemi] = {
                "hemisphere": hemi,
                "reference_basis": ref_basis_str,
                "n_reference_samples": int(len(ref_arr)),
                "n_total_samples": int(len(v_all)),
                "lower_pct": lo_p,
                "upper_pct": hi_p,
                "proposed_lower_au": round(prop_lo, 1),
                "proposed_upper_au": round(prop_hi, 1),
                "proposed_single_median_au": round(prop_single_med, 1),
                "iqr_au": round(iqr_val, 1),
                "hardware_lower_au": round(
                    float(hemi_norm[hemi]["hw_lo"][-1]), 1
                )
                if hemi_norm[hemi]["hw_lo"]
                else None,
                "hardware_upper_au": round(
                    float(hemi_norm[hemi]["hw_up"][-1]), 1
                )
                if hemi_norm[hemi]["hw_up"]
                else None,
                "monitor_channel": hemi_norm[hemi].get("mon_ch", ""),
                "monitor_freq_hz": hemi_norm[hemi].get("mon_freq_hz"),
                "waking_residency": _zone_pcts(
                    v_awake if len(v_awake) > 0 else v_all
                ),
                "all_24h_residency": _zone_pcts(v_all),
            }

        return {
            "has_proposals": bool(proposals),
            "lower_pct": lo_p,
            "upper_pct": hi_p,
            "awake_hours": (hr_lo, hr_hi),
            "waking_only": waking_only,
            "hemispheres": proposals,
        }


# Required by single-file deployment bundler (`tools/build_deployment.py`).
TimelineProcessorMixin = TimelineProcessor
