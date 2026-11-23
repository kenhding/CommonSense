"""
Chronic LFP Timeline & Event Snapshot DSP Engine (Layer 1 — Pure DSP).

Zero UI dependencies (no streamlit, plotly, or st_aggrid imports).
"""

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from core.config import (
    GAP_THRESHOLD_HOURS,
    finite_float_val,
    format_utc_badge,
    parse_awake_hours_pair,
    safe_dict_list,
    sanitize_utc_offset_minutes,
    shift_datetime_obj,
)
from dsp.primitives import SignalPrimitivesMixin


class TimelineProcessor(SignalPrimitivesMixin):
    """Chronic 10-minute LFP Timeline, circadian, and event snapshot engine."""

    _NON_ADAPTIVE_MODES: frozenset[str] = frozenset(
        {
            "NOT_CONFIGURED",
            "DISABLED",
            "OFF",
            "PASSIVE",
            "CDBS",
            "OPEN_LOOP",
            "FALSE",
            "NONE",
        }
    )

    @classmethod
    def _adaptive_mode_allows_adbs(cls, mv: Any) -> bool:
        """Return True unless a bin's AdaptiveMode explicitly marks cDBS."""
        if mv is None:
            return True
        if isinstance(mv, (bool, np.bool_)):
            return bool(mv)
        s_val = str(mv).strip()
        try:
            f_val = float(s_val)
            return (not np.isfinite(f_val)) or (f_val != 0.0)
        except (ValueError, OverflowError):
            return (
                s_val.rsplit(".", maxsplit=1)[-1].upper()
                not in cls._NON_ADAPTIVE_MODES
            )

    @staticmethod
    def _coerce_seq_list(raw: Any) -> list[Any]:
        """Safely convert 1D sequence/array/Series to a plain Python list."""
        if isinstance(raw, np.ndarray) and raw.ndim == 0:
            return []
        if isinstance(
            raw, (list, tuple, np.ndarray, pd.DatetimeIndex, pd.Series)
        ):
            return list(raw)
        return []

    @classmethod
    def extract_legacy_xy_hw_thresholds(
        cls,
        h_dict: Mapping[str, Any],
        t0: pd.Timestamp | None = None,
        t1: pd.Timestamp | None = None,
    ) -> tuple[list[float], list[float]]:
        """Extract finite hardware thresholds from legacy X/Y arrays.

        When both Upper and Lower timestamp arrays match their value lengths,
        pairs the chronologically latest valid Upper timestamp with Lower
        values at that timestamp so Dual->Single legacy traces never stitch
        stale Lower values.
        """
        ux_list = cls._coerce_seq_list(h_dict.get("UpperLfpThresholdX"))
        uy_list = cls._coerce_seq_list(h_dict.get("UpperLfpThresholdY"))
        lx_list = cls._coerce_seq_list(h_dict.get("LowerLfpThresholdX"))
        ly_list = cls._coerce_seq_list(h_dict.get("LowerLfpThresholdY"))
        t0_n = (
            pd.to_datetime(t0, errors="coerce", utc=True).tz_localize(None)
            if t0 is not None
            else pd.NaT
        )
        t1_n = (
            pd.to_datetime(t1, errors="coerce", utc=True).tz_localize(None)
            if t1 is not None
            else pd.NaT
        )
        has_win = bool(pd.notna(t0_n) and pd.notna(t1_n))
        if ux_list and len(ux_list) == len(uy_list):
            ux_dt = pd.to_datetime(
                ux_list, errors="coerce", utc=True
            ).tz_localize(None)
            up_pairs: list[tuple[pd.Timestamp, float]] = []
            for dt_u, raw_v in zip(ux_dt, uy_list):
                fv = finite_float_val(raw_v)
                if (
                    pd.notna(dt_u)
                    and fv is not None
                    and 0.0 < fv < 4294967295.0
                    and (not has_win or (t0_n <= dt_u <= t1_n))
                ):
                    up_pairs.append((dt_u, fv))
            if not up_pairs:
                return [], []
            up_pairs.sort(key=lambda pair: pair[0])
            hw_up = [fv for _, fv in up_pairs]
            if lx_list and len(lx_list) == len(ly_list):
                lx_dt = pd.to_datetime(
                    lx_list, errors="coerce", utc=True
                ).tz_localize(None)
                lo_by_dt: dict[pd.Timestamp, float] = {}
                for dt_l, raw_v in zip(lx_dt, ly_list):
                    fv = finite_float_val(raw_v)
                    if (
                        pd.notna(dt_l)
                        and fv is not None
                        and 0.0 <= fv < 4294967295.0
                        and (not has_win or (t0_n <= dt_l <= t1_n))
                    ):
                        lo_by_dt[dt_l] = fv
                last_dt_u = up_pairs[-1][0]
                hw_lo = [lo_by_dt[last_dt_u]] if last_dt_u in lo_by_dt else []
                return hw_up, hw_lo
        else:
            hw_up = [
                fv
                for raw_v in uy_list
                if (fv := finite_float_val(raw_v)) is not None
                and 0.0 < fv < 4294967295.0
            ]
            if not hw_up:
                return [], []
        hw_lo = [
            fv
            for raw_v in ly_list
            if (fv := finite_float_val(raw_v)) is not None
            and 0.0 <= fv < 4294967295.0
        ]
        return hw_up, hw_lo

    @classmethod
    def extract_active_hw_thresholds(
        cls, h_dict: Mapping[str, Any]
    ) -> tuple[list[float], list[float]]:
        """Extract latest active-aDBS hardware thresholds across a hemisphere.

        Masks `UpperLfpThresholdSequence` by `AdaptiveModeSequence` when
        present so stale cached `OPEN_LOOP` thresholds never leak into active
        aDBS references or fabricate aDBS thresholds on pure cDBS timelines.
        """
        mode_list = cls._coerce_seq_list(h_dict.get("AdaptiveModeSequence"))
        u_seq_raw = h_dict.get("UpperLfpThresholdSequence")
        if u_seq_raw is not None:
            u_list = cls._coerce_seq_list(u_seq_raw)
            l_list = cls._coerce_seq_list(
                h_dict.get("LowerLfpThresholdSequence")
            )
            u_arr = pd.to_numeric(
                pd.Series(u_list, dtype=object), errors="coerce"
            ).to_numpy(dtype=float)
            if mode_list and len(mode_list) == len(u_arr):
                m_ok = np.array(
                    [cls._adaptive_mode_allows_adbs(mv) for mv in mode_list],
                    dtype=bool,
                )
                u_arr = np.where(m_ok, u_arr, np.nan)
            if len(u_arr) > 0 and len(u_arr) == len(l_list):
                l_arr = pd.to_numeric(
                    pd.Series(l_list, dtype=object), errors="coerce"
                ).to_numpy(dtype=float)
                ups, los, _ = cls.extract_paired_hw_thresholds(u_arr, l_arr)
                return ups, los
            ups = [
                float(v)
                for v in u_arr
                if np.isfinite(v) and 0.0 < v < 4294967295.0
            ]
            return ups, []
        if mode_list and not any(
            cls._adaptive_mode_allows_adbs(mv) for mv in mode_list
        ):
            return [], []
        return cls.extract_legacy_xy_hw_thresholds(h_dict)

    @staticmethod
    def extract_paired_hw_thresholds(
        u_arr: np.ndarray, l_arr: np.ndarray
    ) -> tuple[list[float], list[float], bool]:
        """Return valid Upper thresholds and paired latest Lower threshold.

        Lower thresholds are gated on a valid contemporaneous Upper threshold
        (``0 < u < 4294967295``). ``hw_lo`` holds ``[l_arr[last_u_idx]]`` only
        when the latest valid Upper bin also has a valid Lower value; otherwise
        ``hw_lo`` is empty and ``latest_has_lower`` is ``False``.
        """
        valid_u = np.isfinite(u_arr) & (u_arr > 0.0) & (u_arr < 4294967295.0)
        if not np.any(valid_u):
            return [], [], False
        valid_l = (
            valid_u
            & np.isfinite(l_arr)
            & (l_arr >= 0.0)
            & (l_arr < 4294967295.0)
        )
        hw_up = u_arr[valid_u].tolist()
        last_u_idx = int(np.flatnonzero(valid_u)[-1])
        if bool(valid_l[last_u_idx]):
            return hw_up, [float(l_arr[last_u_idx])], True
        return hw_up, [], False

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

    @classmethod
    def _compute_day_night_modulation(
        cls,
        dts_seq,
        lfp_seq,
        awake_hours: tuple[int, int] | None = None,
    ) -> dict:
        """
        Compute circadian day/night LFP modulation metrics:
          - Default (`awake_hours=None`, van Rheede 2022 index):
            Daytime (`08:00–20:00`, hours 8 <= h < 20) vs. Nighttime
            (`00:00–06:00`, hours 0 <= h < 6).
          - Custom (`awake_hours=(hr_lo, hr_hi)`):
            Awake `[hr_lo, hr_hi)` vs. complementary Sleep `[hr_hi, hr_lo)`.
          - `pct_delta = 100.0 * (day_median - night_median) /
            abs(night_median)`
            when `abs(night_median) > 1e-6` (else None).
        """
        if awake_hours is not None:
            lo_h, hi_h = parse_awake_hours_pair(awake_hours)
            day_hrs_out = (lo_h, hi_h)
            night_hrs_out = (hi_h, lo_h)
        else:
            lo_h, hi_h = 8, 20
            day_hrs_out = (8, 20)
            night_hrs_out = (0, 6)
        empty_res = {
            "day_median": None,
            "night_median": None,
            "pct_delta": None,
            "day_n": 0,
            "night_n": 0,
            "day_hours": day_hrs_out,
            "night_hours": night_hrs_out,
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
            hr_i = int(hr)
            if awake_hours is not None:
                is_day = (
                    (lo_h <= hr_i < hi_h)
                    if lo_h < hi_h
                    else (hr_i >= lo_h or hr_i < hi_h)
                )
                if is_day:
                    day_vals.append(v_f)
                else:
                    night_vals.append(v_f)
            elif 8 <= hr_i < 20:
                day_vals.append(v_f)
            elif 0 <= hr_i < 6:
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
            "day_hours": day_hrs_out,
            "night_hours": night_hrs_out,
        }

    @staticmethod
    def _build_awake_hour_mask(
        hours: np.ndarray, hr_lo: int, hr_hi: int
    ) -> np.ndarray:
        """Return boolean mask for daytime awake hours (wrap-around safe)."""
        lo_h = int(hr_lo) % 24
        hi_h = int(hr_hi) % 24
        if lo_h == hi_h:
            hi_h = (lo_h + 14) % 24
        if lo_h < hi_h:
            return (hours >= lo_h) & (hours < hi_h)
        return (hours >= lo_h) | (hours < hi_h)

    @staticmethod
    def shift_event_logs_for_display(
        event_logs: list | None, utc_offset_minutes: int = 0
    ) -> list:
        """Return shallow event dict copies shifted to display wall-clock."""
        if not event_logs or not isinstance(event_logs, list):
            return []
        mins = sanitize_utc_offset_minutes(utc_offset_minutes)
        if mins == 0:
            return list(event_logs)
        shifted: list[Any] = []
        for ev in event_logs:
            if not isinstance(ev, dict):
                shifted.append(ev)
                continue
            ev_copy = dict(ev)
            for dt_key in ("DateTime", "Date Time"):
                raw_dt = ev_copy.get(dt_key)
                if raw_dt:
                    dt_sh = shift_datetime_obj(raw_dt, offset_minutes=mins)
                    if dt_sh is not None:
                        ev_copy[dt_key] = dt_sh.strftime("%Y-%m-%dT%H:%M:%S")
            shifted.append(ev_copy)
        return shifted

    @classmethod
    def filter_lfp_trend_logs(
        cls,
        raw_data,
        selected_dates=None,
        active_threshold=None,
        outlier_threshold=None,
        gap_threshold_hours=None,
        raw_json=None,
        utc_offset_minutes: int = 0,
    ) -> list:
        """
        Filter LFP data by selected dates and store it in the object.
        """
        if not isinstance(raw_data, dict):
            return []
        filtered_data = {}
        selected_prefixes = (
            {str(d).split("T", maxsplit=1)[0] for d in selected_dates}
            if selected_dates
            else set()
        )
        for hemisphere, records in raw_data.items():
            if not isinstance(records, dict):
                continue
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
            utc_offset_minutes=utc_offset_minutes,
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
        utc_offset_minutes: int = 0,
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
        if not isinstance(data_dict, dict):
            return []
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
            if not isinstance(hemisphere_data, dict):
                continue
            dt_map = {}
            for records in hemisphere_data.values():
                if not isinstance(records, list):
                    continue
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
                    lfp_v = finite_float_val(record.get("LFP"), min_val=0.0)
                    amp_v = finite_float_val(record.get("AmplitudeInMilliAmps"))
                    dt_map[datetime_obj] = (
                        lfp_v,
                        amp_v,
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
                if not isinstance(thresh, dict):
                    continue
                hemi = str(thresh.get("HemisphereLocation") or "").capitalize()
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
        for hemisphere, datetime_to_data in hemi_parsed_maps.items():
            hemisphere_name = hemisphere.rsplit(".", maxsplit=1)[-1]
            hemi_key = hemisphere_name.capitalize()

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
            upper_amp_seq = []
            lower_amp_seq = []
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
                        u_amp_lim, l_amp_lim = None, None
                        sc_ch_lbl, sc_freq_hz, sc_mode_lbl = None, None, None
                        if gnode and isinstance(gnode, dict):
                            raw_ps = gnode.get("ProgramSettings")
                            ps = raw_ps if isinstance(raw_ps, dict) else {}
                            u_amp_lim, l_amp_lim = (
                                cls._extract_hemi_amp_limits_from_ps(
                                    ps, hemisphere_name
                                )
                            )
                            for ch in safe_dict_list(ps.get("SensingChannel")):
                                if cls._hemi_matches(ch, hemisphere_name):
                                    raw_ch_s = str(
                                        ch.get("Channel") or ""
                                    ).rsplit(".", maxsplit=1)[-1]
                                    if raw_ch_s:
                                        sc_ch_lbl = (
                                            cls.transform_channel(raw_ch_s)
                                            .replace("-and-", "–")
                                            .replace("_AND_", "–")
                                        )
                                    ss_d = ch.get("SensingSetup") or {}
                                    f_v = (
                                        finite_float_val(
                                            ss_d.get("FrequencyInHertz")
                                        )
                                        if isinstance(ss_d, dict)
                                        else None
                                    )
                                    if f_v is not None and f_v > 0:
                                        sc_freq_hz = round(f_v, 2)
                                    raw_avg = (
                                        ss_d.get(
                                            "AveragingDurationInMilliSeconds"
                                        )
                                        if isinstance(ss_d, dict)
                                        else None
                                    )
                                    avg_ms_v = finite_float_val(raw_avg)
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
                                        avg_ms_v is not None and avg_ms_v <= 500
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
                            u_amp_lim,
                            l_amp_lim,
                            sc_ch_lbl,
                            sc_freq_hz,
                            sc_mode_lbl,
                        )
                        gnode_props_cache[gid_obj] = props

                    (
                        base_adap,
                        u_val,
                        l_val,
                        u_amp_lim,
                        l_amp_lim,
                        sc_ch_lbl,
                        sc_freq_hz,
                        sc_mode_lbl,
                    ) = props
                    adbs_override = adbs_resolver(dt) if adbs_resolver else None
                    is_eff_adaptive = (adbs_override is not False) and base_adap

                    if is_eff_adaptive:
                        upper_seq.append(u_val)
                        lower_seq.append(l_val)
                        upper_amp_seq.append(u_amp_lim)
                        lower_amp_seq.append(l_amp_lim)
                    else:
                        upper_seq.append(None)
                        lower_seq.append(None)
                        upper_amp_seq.append(None)
                        lower_amp_seq.append(None)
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
                    upper_amp_seq.append(active_r.get("UpperLimitInMilliAmps"))
                    lower_amp_seq.append(active_r.get("LowerLimitInMilliAmps"))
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
                upper_amp_seq = [None] * len(unified_time_axis)
                lower_amp_seq = [None] * len(unified_time_axis)
                ch_seq = [None] * len(unified_time_axis)
                freq_seq = [None] * len(unified_time_axis)
                mode_seq = [None] * len(unified_time_axis)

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

            def _build_step_segments(
                seq_u,
                seq_l,
                ch_s,
                freq_s,
                dt_map,
                validate_amp: bool = False,
                flush_fn=_flush_thresh_chunk,
            ):
                x_u_out: list = []
                y_u_out: list = []
                x_l_out: list = []
                y_l_out: list = []
                chunk: list = []
                prev_u, prev_l = None, None
                prev_ch, prev_freq = None, None

                for dt, u_raw, l_raw, ch_val, freq_val in zip(
                    unified_time_axis, seq_u, seq_l, ch_s, freq_s
                ):
                    u_val, l_val = u_raw, l_raw
                    if validate_amp:
                        if (
                            isinstance(u_raw, (int, float))
                            and isinstance(l_raw, (int, float))
                            and np.isfinite(float(u_raw))
                            and np.isfinite(float(l_raw))
                            and 0.0 <= float(l_raw) < float(u_raw) <= 25.5
                        ):
                            u_val, l_val = float(u_raw), float(l_raw)
                        else:
                            u_val, l_val = None, None
                    is_gap_sentinel = dt is not None and dt not in dt_map
                    if (
                        dt is not None
                        and not is_gap_sentinel
                        and chunk
                        and (
                            u_val != prev_u
                            or l_val != prev_l
                            or ch_val != prev_ch
                            or freq_val != prev_freq
                        )
                    ):
                        flush_fn(chunk, x_u_out, y_u_out, x_l_out, y_l_out)
                        chunk = []

                    if (
                        dt is not None
                        and not is_gap_sentinel
                        and (u_val is not None or l_val is not None)
                    ):
                        chunk.append((dt, u_val, l_val))
                        prev_u, prev_l = u_val, l_val
                        prev_ch, prev_freq = ch_val, freq_val
                    else:
                        if chunk:
                            flush_fn(chunk, x_u_out, y_u_out, x_l_out, y_l_out)
                            chunk = []
                            prev_u, prev_l = None, None
                            prev_ch, prev_freq = None, None

                if chunk:
                    flush_fn(chunk, x_u_out, y_u_out, x_l_out, y_l_out)
                return x_u_out, y_u_out, x_l_out, y_l_out

            x_up, y_up, x_lo, y_lo = _build_step_segments(
                upper_seq, lower_seq, ch_seq, freq_seq, datetime_to_data
            )
            x_amp_up, y_amp_up, x_amp_lo, y_amp_lo = _build_step_segments(
                upper_amp_seq,
                lower_amp_seq,
                ch_seq,
                freq_seq,
                datetime_to_data,
                validate_amp=True,
            )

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
                        for sc_item in safe_dict_list(
                            ps_item.get("SensingChannel")
                            if isinstance(ps_item, dict)
                            else None
                        ):
                            if cls._hemi_matches(sc_item, hemisphere_name):
                                raw_sc_ch = str(
                                    sc_item.get("Channel") or ""
                                ).rsplit(".", maxsplit=1)[-1]
                                if raw_sc_ch and not mon_ch:
                                    mon_ch = cls.transform_channel(raw_sc_ch)
                                raw_ss_it = sc_item.get("SensingSetup")
                                ss_item = (
                                    raw_ss_it
                                    if isinstance(raw_ss_it, dict)
                                    else {}
                                )
                                f_val = finite_float_val(
                                    ss_item.get("FrequencyInHertz")
                                )
                                if f_val is not None and f_val > 0:
                                    mon_freq_hz = f_val
                                    if raw_sc_ch:
                                        mon_ch = cls.transform_channel(
                                            raw_sc_ch
                                        )
                                    break
                        if mon_freq_hz is not None:
                            break
                    if mon_freq_hz is not None:
                        break

            mon_band_label = cls._format_monitor_band_label(mon_ch, mon_freq_hz)

            tz_off_min = sanitize_utc_offset_minutes(utc_offset_minutes)
            tz_badge = format_utc_badge(tz_off_min)
            if tz_off_min != 0:
                tz_delta = timedelta(minutes=tz_off_min)

                def _shift_emit_ts(
                    val: Any,
                    delta: timedelta = tz_delta,
                ) -> Any:
                    if not isinstance(val, datetime):
                        return val
                    base_dt = (
                        val.astimezone(timezone.utc).replace(tzinfo=None)
                        if val.tzinfo is not None
                        else val
                    )
                    return base_dt + delta

                emit_dts = [_shift_emit_ts(d) for d in unified_time_axis]
                x_up = [_shift_emit_ts(d) for d in x_up]
                x_lo = [_shift_emit_ts(d) for d in x_lo]
                x_amp_up = [_shift_emit_ts(d) for d in x_amp_up]
                x_amp_lo = [_shift_emit_ts(d) for d in x_amp_lo]
                emit_stamps = [
                    {
                        **st_d,
                        "start": _shift_emit_ts(st_d.get("start")),
                        "end": _shift_emit_ts(st_d.get("end")),
                    }
                    for st_d in adaptive_stamps
                ]
            else:
                emit_dts = unified_time_axis
                emit_stamps = adaptive_stamps

            day_night_mod = cls._compute_day_night_modulation(
                emit_dts, lfp_list
            )
            result = {
                "Hemisphere": hemisphere_name,
                "Channel": mon_ch or first_channel,
                "MonitorFrequencyHz": mon_freq_hz,
                "MonitorBandLabel": mon_band_label,
                "DateTime": emit_dts,
                "LFP": lfp_list,
                "Amplitude": amplitude_list,
                "SourceFiles": source_list,  # per-point provenance
                "UpperLfpThresholdSequence": upper_seq,
                "LowerLfpThresholdSequence": lower_seq,
                "UpperAmpLimitSequence": upper_amp_seq,
                "LowerAmpLimitSequence": lower_amp_seq,
                "SensingChannelSequence": ch_seq,
                "MonitorFrequencySequence": freq_seq,
                "AdaptiveModeSequence": mode_seq,
                "UpperLfpThresholdX": x_up,
                "UpperLfpThresholdY": y_up,
                "LowerLfpThresholdX": x_lo,
                "LowerLfpThresholdY": y_lo,
                "UpperLfpThreshold": y_up[-2] if len(y_up) >= 2 else None,
                "LowerLfpThreshold": y_lo[-2] if len(y_lo) >= 2 else None,
                "UpperAmpLimitX": x_amp_up,
                "UpperAmpLimitY": y_amp_up,
                "LowerAmpLimitX": x_amp_lo,
                "LowerAmpLimitY": y_amp_lo,
                "UpperAmpLimit": y_amp_up[-2] if len(y_amp_up) >= 2 else None,
                "LowerAmpLimit": y_amp_lo[-2] if len(y_amp_lo) >= 2 else None,
                "adaptive_stamp": emit_stamps,
                "day_night_modulation": day_night_mod,
                "utc_offset_minutes": tz_off_min,
                "utc_offset_label": tz_badge,
            }
            plotting_data.append(result)

        return plotting_data

    @classmethod
    def _extract_hemi_amp_limits_from_ps(
        cls, ps: dict, hemisphere_name: str
    ) -> tuple[float | None, float | None]:
        """Extract `(upper_ma, lower_ma)` hardware bounds for a hemisphere."""
        if not isinstance(ps, dict):
            return None, None
        u_raw: Any = None
        l_raw: Any = None
        for ch in safe_dict_list(ps.get("SensingChannel")):
            if cls._hemi_matches(ch, hemisphere_name):
                u_raw = ch.get("UpperLimitInMilliAmps")
                l_raw = ch.get("LowerLimitInMilliAmps")
                break
        hemi_node = ps.get(
            f"{str(hemisphere_name).strip().capitalize()}Hemisphere"
        )
        progs = (
            safe_dict_list(hemi_node.get("Programs"))
            if isinstance(hemi_node, dict)
            else []
        )
        if u_raw is None and l_raw is None and progs:
            u_raw = progs[0].get("UpperLimitInMilliAmps")
            l_raw = progs[0].get("LowerLimitInMilliAmps")
        u_f = finite_float_val(u_raw)
        l_f = finite_float_val(l_raw)
        if u_f is not None and l_f is not None and 0.0 <= l_f < u_f <= 25.5:
            return round(u_f, 3), round(l_f, 3)
        return None, None

    @staticmethod
    def _format_monitor_band_label(mon_ch, mon_freq_hz) -> str:
        """Format canonical Medtronic ±2.5 Hz (5 Hz) BrainSense band label."""
        clean_mon_ch = (
            str(mon_ch or "").replace("-and-", "–").replace("_AND_", "–")
        )
        f_hz = finite_float_val(mon_freq_hz)
        if f_hz is not None:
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
        loc = str(ch.get("HemisphereLocation") or "").strip().lower()
        t_hemi = str(hemi_name or "").strip().lower()
        if not loc or not t_hemi:
            return False
        return t_hemi in loc or loc in t_hemi

    @classmethod
    def _has_valid_adaptive_thresholds(cls, gnode, hemi_name):
        if not gnode or not isinstance(gnode, dict):
            return False
        ps = gnode.get("ProgramSettings", {}) or {}
        schans = safe_dict_list(
            ps.get("SensingChannel") if isinstance(ps, dict) else None
        )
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
            u_thr = finite_float_val(ch.get("UpperLfpThreshold"))
            l_thr = finite_float_val(ch.get("LowerLfpThreshold"))
            if u_thr is not None and l_thr is not None and (u_thr - l_thr) > 5:
                return True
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

        raw_diag = data.get("DiagnosticData")
        raw_elog = (
            raw_diag.get("EventLogs") if isinstance(raw_diag, dict) else None
        )
        elog = raw_elog if isinstance(raw_elog, list) else []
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

        for rec in safe_dict_list(data.get("GroupHistory")):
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
        # Collect (timestamp, gid) pairs — one entry per programming session
        session_entries: list[tuple[datetime, Any]] = []
        for rec in safe_dict_list(data.get("GroupHistory")):
            ts = parse_ts(rec.get("SessionDate") or rec.get("DateTime"))
            if ts is None:
                continue
            act = [
                g
                for g in safe_dict_list(rec.get("Groups"))
                if g.get("ActiveGroup")
            ]
            if act:
                gid = act[0].get("GroupId") or act[0].get("GroupID")
                if gid:
                    session_entries.append((ts, gid))
        session_entries.sort(key=lambda x: x[0])

        # Also collect EventLog group-switch events as supplementary data
        raw_diag = data.get("DiagnosticData")
        raw_elog = (
            raw_diag.get("EventLogs") if isinstance(raw_diag, dict) else None
        )
        elog = raw_elog if isinstance(raw_elog, list) else []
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
            raw_gb = data.get("Groups")
            gblock = raw_gb if isinstance(raw_gb, dict) else {}
            for which in ["Final", "Initial"]:
                act = [
                    g
                    for g in safe_dict_list(gblock.get(which))
                    if g.get("ActiveGroup")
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
            for ch in safe_dict_list(
                ps.get("SensingChannel") if isinstance(ps, dict) else None
            ):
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
                u_thr = finite_float_val(ch.get("UpperLfpThreshold"))
                l_thr = finite_float_val(ch.get("LowerLfpThreshold"))
                if (
                    u_thr is not None
                    and l_thr is not None
                    and (u_thr - l_thr) > 5
                ):
                    return 1
                return 0
            return 0

        def _promote_suspended_node(gnode):
            """Return a copy of gnode preserving its latest thresholds while
            promoting SUSPENDED -> RUNNING when prior RUNNING history exists."""
            g_copy = dict(gnode)
            ps = dict(g_copy.get("ProgramSettings", {}) or {})
            new_schans = []
            for ch in safe_dict_list(ps.get("SensingChannel")):
                if cls._hemi_matches(ch, hemi):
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
        for rec in safe_dict_list(data.get("GroupHistory")):
            ts = parse_ts(rec.get("SessionDate") or rec.get("DateTime"))
            if ts is None:
                continue
            for g in safe_dict_list(rec.get("Groups")):
                cur_gid = g.get("GroupId") or g.get("GroupID")
                if cur_gid == gid:
                    candidates.append((ts, status_quality(g), g))

        if not candidates:
            raw_gb = data.get("Groups")
            gblock = raw_gb if isinstance(raw_gb, dict) else {}
            for which in ["Final", "Initial"]:
                for g in safe_dict_list(gblock.get(which)):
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
        schans = safe_dict_list(
            ps.get("SensingChannel") if isinstance(ps, dict) else None
        )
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
            raw_sb = ps.get("SensingBlanking")
            if (
                not status
                and isinstance(raw_sb, dict)
                and raw_sb.get("AdaptiveStartupDelayInMs") is not None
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
                dts = TimelineProcessor._coerce_seq_list(
                    raw_dts if raw_dts is not None else h_dict.get("timestamps")
                )
                raw_lfps = h_dict.get("LFP")
                lfps = TimelineProcessor._coerce_seq_list(
                    raw_lfps if raw_lfps is not None else h_dict.get("lfp")
                )
                n_m = min(len(dts), len(lfps))
                if n_m == 0:
                    continue
                raw_amps = h_dict.get("Amplitude")
                amps = TimelineProcessor._coerce_seq_list(
                    raw_amps
                    if raw_amps is not None
                    else h_dict.get("amplitude")
                )
                u_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("UpperLfpThresholdSequence")
                )
                l_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("LowerLfpThresholdSequence")
                )
                u_amp_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("UpperAmpLimitSequence")
                )
                l_amp_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("LowerAmpLimitSequence")
                )
                ch_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("SensingChannelSequence")
                )
                hz_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("MonitorFrequencySequence")
                )
                mode_seq = TimelineProcessor._coerce_seq_list(
                    h_dict.get("AdaptiveModeSequence")
                )
                has_amp_seq = len(amps) >= n_m
                has_u_seq = len(u_seq) >= n_m
                has_l_seq = len(l_seq) >= n_m
                has_u_amp_seq = len(u_amp_seq) >= n_m
                has_l_amp_seq = len(l_amp_seq) >= n_m
                has_ch_seq = len(ch_seq) >= n_m
                has_hz_seq = len(hz_seq) >= n_m
                has_mode_seq = len(mode_seq) >= n_m
                cache_key = (
                    n_m,
                    tuple(dts[:n_m]),
                    tuple(lfps[:n_m]),
                    tuple(amps[:n_m]) if has_amp_seq else (),
                    tuple(u_seq[:n_m]) if has_u_seq else (),
                    tuple(l_seq[:n_m]) if has_l_seq else (),
                    tuple(u_amp_seq[:n_m]) if has_u_amp_seq else (),
                    tuple(l_amp_seq[:n_m]) if has_l_amp_seq else (),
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
                            "amp": pd.to_numeric(
                                list(amps[:n_m]), errors="coerce"
                            )
                            if has_amp_seq
                            else np.nan,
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
                            "u_amp": pd.to_numeric(
                                list(u_amp_seq[:n_m]), errors="coerce"
                            )
                            if has_u_amp_seq
                            else np.nan,
                            "l_amp": pd.to_numeric(
                                list(l_amp_seq[:n_m]), errors="coerce"
                            )
                            if has_l_amp_seq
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
                    u_norm = df_h["u_thr"].to_numpy(dtype=float)
                    if has_mode_seq:
                        m_ok_norm = np.array(
                            [
                                TimelineProcessor._adaptive_mode_allows_adbs(mv)
                                for mv in df_h["adap_mode_seq"].tolist()
                            ],
                            dtype=bool,
                        )
                        u_norm = np.where(m_ok_norm, u_norm, np.nan)
                    hw_up, hw_lo, _ = (
                        TimelineProcessor.extract_paired_hw_thresholds(
                            u_norm,
                            df_h["l_thr"].to_numpy(dtype=float),
                        )
                    )
                else:
                    if has_mode_seq and not any(
                        TimelineProcessor._adaptive_mode_allows_adbs(mv)
                        for mv in df_h["adap_mode_seq"].tolist()
                    ):
                        hw_up, hw_lo = [], []
                    else:
                        hw_up, hw_lo = (
                            TimelineProcessor.extract_legacy_xy_hw_thresholds(
                                h_dict, t0=t0, t1=t1
                            )
                        )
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
                    tz_m_h = int(h_dict.get("utc_offset_minutes") or 0)
                    out[hemi] = {
                        "df": df_h,
                        "hw_up": hw_up,
                        "hw_lo": hw_lo,
                        "mon_ch": eff_ch,
                        "mon_freq_hz": eff_hz,
                        "mon_band_label": eff_band_lbl,
                        "utc_offset_minutes": tz_m_h,
                        "utc_offset_label": str(
                            h_dict.get("utc_offset_label")
                            or format_utc_badge(tz_m_h)
                        ),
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
                amp_s = (
                    pd.to_numeric(df[f"{hemi}_Amplitude"], errors="coerce")
                    if f"{hemi}_Amplitude" in df.columns
                    else np.nan
                )
                u_amp_s = (
                    pd.to_numeric(
                        df[f"{hemi}_Upper_Amp_Limit"], errors="coerce"
                    )
                    if f"{hemi}_Upper_Amp_Limit" in df.columns
                    else np.nan
                )
                l_amp_s = (
                    pd.to_numeric(
                        df[f"{hemi}_Lower_Amp_Limit"], errors="coerce"
                    )
                    if f"{hemi}_Lower_Amp_Limit" in df.columns
                    else np.nan
                )
                df_h = pd.DataFrame(
                    {
                        "_dt": df["_dt"],
                        "lfp": pd.to_numeric(df[lfp_col], errors="coerce"),
                        "amp": amp_s,
                        "u_thr": u_thr_s,
                        "l_thr": l_thr_s,
                        "u_amp": u_amp_s,
                        "l_amp": l_amp_s,
                    }
                ).dropna(subset=["_dt", "lfp"])
                hw_up, hw_lo, _ = (
                    TimelineProcessor.extract_paired_hw_thresholds(
                        df_h["u_thr"].to_numpy(dtype=float),
                        df_h["l_thr"].to_numpy(dtype=float),
                    )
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

    @staticmethod
    def _summarize_amp_limit_epochs(
        v_amp: np.ndarray,
        v_awake: np.ndarray,
        u_amp_col: np.ndarray,
        l_amp_col: np.ndarray,
        lim_valid_m: np.ndarray,
    ) -> tuple[list[dict[str, Any]], bool, float | None, int, str]:
        """Group chronological (Imin, Imax) epochs and audit >Imax peaks."""
        idx_valid = np.flatnonzero(lim_valid_m)
        a_24 = v_amp[idx_valid]
        u_24 = u_amp_col[idx_valid]
        l_24 = l_amp_col[idx_valid]
        aw_24 = v_awake[idx_valid]

        epochs: list[dict[str, Any]] = []
        run_start = 0
        n_v = len(idx_valid)
        for pos in range(1, n_v + 1):
            same_pair = (
                pos < n_v
                and round(float(l_24[pos]), 2)
                == round(float(l_24[run_start]), 2)
                and round(float(u_24[pos]), 2)
                == round(float(u_24[run_start]), 2)
            )
            if not same_pair:
                lo_r = round(float(l_24[run_start]), 2)
                hi_r = round(float(u_24[run_start]), 2)
                sl_a = a_24[run_start:pos]
                sl_aw = aw_24[run_start:pos]
                aw_vals = sl_a[sl_aw]
                n_aw = int(len(aw_vals))
                tol = max(0.05, 0.05 * (hi_r - lo_r))
                if n_aw > 0:
                    at_hi = aw_vals >= (hi_r - tol)
                    at_lo = (~at_hi) & (aw_vals <= (lo_r + tol))
                    pct_hi: float | None = round(
                        float(100.0 * np.mean(at_hi)), 1
                    )
                    pct_lo: float | None = round(
                        float(100.0 * np.mean(at_lo)), 1
                    )
                else:
                    pct_hi = None
                    pct_lo = None
                epochs.append(
                    {
                        "lower_limit_ma": lo_r,
                        "upper_limit_ma": hi_r,
                        "n_bins_24h": int(pos - run_start),
                        "n_bins_awake": n_aw,
                        "pct_at_imax_awake": pct_hi,
                        "pct_at_imin_awake": pct_lo,
                    }
                )
                run_start = pos

        distinct_pairs = {
            (ep["lower_limit_ma"], ep["upper_limit_ma"]) for ep in epochs
        }
        limits_reprogrammed = len(distinct_pairs) >= 2

        over_m = a_24 > (u_24 + 0.05)
        if bool(np.any(over_m)):
            peak_over: float | None = round(float(np.max(a_24[over_m])), 2)
            n_over = int(np.sum(over_m))
            latest_u = round(float(u_24[-1]), 2)
            prov_note = (
                f"Observed mA peaked at {peak_over:.2f} mA "
                f"({n_over} bins above logged Imax {latest_u:.2f} mA) "
                "— likely reflects an earlier programmed limit prior to "
                "this session's GroupHistory."
            )
        else:
            peak_over = None
            n_over = 0
            prov_note = ""
        return epochs, limits_reprogrammed, peak_over, n_over, prov_note

    @staticmethod
    def _build_residency_guidance(
        operating_regime: str,
        res_awake: dict[str, Any],
        amp_coupling: dict[str, Any],
        awake_hours: tuple[int, int] = (8, 22),
    ) -> str:
        """Build exception-only observational signal-pattern notes.

        Returns an empty string for ordinary distributions already visible in
        the Day/Night bar and KPI tiles, emitting text only for non-obvious
        data-availability or 10-minute averaging caveats:
        1. No daytime awake samples in the selected window (nocturnal only).
        2. Observed closed-loop aDBS with ``Hold >= 85%`` and non-latched
           daytime ``mA`` samples (``n_amp_awake >= 2``), distinguishing
           active sub-minute ``mA`` modulation (``span >= 0.25 mA``) from
           minimal / fixed-amplitude-like output (suppressing when already
           explained by ``ceiling_latch`` / ``floor_latch``).
        """
        hr_lo = int(awake_hours[0]) % 24
        hr_hi = int(awake_hours[1]) % 24
        win_lbl = f"{hr_lo:02d}:00–{hr_hi:02d}:00"
        if int(res_awake["n_samples"]) == 0:
            return (
                f"No daytime awake samples ({win_lbl}) in selected window "
                "— daytime summary is unavailable (nocturnal bins only)."
            )
        pct_hld = float(res_awake["pct_between"])
        if operating_regime == "closed_loop_adbs" and pct_hld >= 85.0:
            is_latched = amp_coupling.get("latch_state") in (
                "ceiling_latch",
                "floor_latch",
            )
            if (
                not amp_coupling.get("available")
                or int(amp_coupling.get("n_amp_awake") or 0) < 2
                or is_latched
            ):
                return ""
            raw_aw_mod = amp_coupling.get("awake_pct_modulating")
            aw_mod = float(raw_aw_mod or 0.0)
            aw_span = float(amp_coupling.get("awake_span_ma") or 0.0)
            if aw_span >= 0.25:
                if raw_aw_mod is not None:
                    return (
                        f"High 10-min hold-zone occupancy ({pct_hld:.1f}%) "
                        "with active sub-minute mA modulation "
                        f"(span {aw_span:.2f} mA · {aw_mod:.1f}% modulating)."
                    )
                return (
                    f"High 10-min hold-zone occupancy ({pct_hld:.1f}%) "
                    "with active sub-minute mA modulation "
                    f"(awake span {aw_span:.2f} mA)."
                )
            return (
                "Minimal mA modulation observed: daytime LFP spent "
                f"{pct_hld:.1f}% in Hold — output behaved similarly to "
                "fixed-amplitude stimulation."
            )
        return ""

    @staticmethod
    def _compute_amp_output_coupling(
        v_amp: np.ndarray,
        v_awake: np.ndarray,
        u_amp_col: np.ndarray,
        l_amp_col: np.ndarray,
        res_awake: dict,
        operating_regime: str,
        obs_adbs_m: np.ndarray,
        contemp_awake: dict,
    ) -> dict[str, Any]:
        """Quantify 10-min mA utilization, Imin/Imax pinning & sleep savings."""
        amp_fin_m = np.isfinite(v_amp) & (v_amp >= 0.0) & (v_amp <= 25.5)
        n_amp_24h = int(np.sum(amp_fin_m))
        if n_amp_24h == 0:
            return {
                "available": False,
                "n_amp_24h": 0,
                "n_amp_awake": 0,
                "n_amp_sleep": 0,
                "awake_mean_ma": None,
                "awake_median_ma": None,
                "awake_p25_ma": None,
                "awake_p75_ma": None,
                "awake_min_ma": None,
                "awake_max_ma": None,
                "awake_span_ma": None,
                "adbs_awake_mean_ma": None,
                "cdbs_awake_mean_ma": None,
                "sleep_mean_ma": None,
                "all_24h_mean_ma": None,
                "sleep_reduction_pct": None,
                "limits_source": "none",
                "lower_limit_ma": None,
                "upper_limit_ma": None,
                "limits_reprogrammed": False,
                "limit_epochs": [],
                "observed_peak_above_imax": None,
                "n_bins_above_imax": 0,
                "limit_provenance_note": "",
                "awake_pct_at_imax": None,
                "awake_pct_at_imin": None,
                "awake_pct_modulating": None,
                "all_24h_pct_at_imax": None,
                "all_24h_pct_at_imin": None,
                "all_24h_pct_modulating": None,
                "awake_kde_density": [],
                "kde_rail_frac": None,
                "awake_norm_median": None,
                "latch_state": "unavailable",
                "coupling_note": "",
            }

        amp_24h = v_amp[amp_fin_m]
        amp_awake = v_amp[amp_fin_m & v_awake]
        amp_sleep = v_amp[amp_fin_m & (~v_awake)]
        n_amp_awake = int(len(amp_awake))
        n_amp_sleep = int(len(amp_sleep))
        all_24h_mean_ma = round(float(np.mean(amp_24h)), 2)

        if n_amp_awake > 0:
            raw_awake_mean = float(np.mean(amp_awake))
            awake_mean_ma: float | None = round(raw_awake_mean, 2)
            awake_median_ma: float | None = round(
                float(np.median(amp_awake)), 2
            )
            awake_p25_ma: float | None = round(
                float(np.percentile(amp_awake, 25)), 2
            )
            awake_p75_ma: float | None = round(
                float(np.percentile(amp_awake, 75)), 2
            )
            awake_min_ma: float | None = round(float(np.min(amp_awake)), 2)
            awake_max_ma: float | None = round(float(np.max(amp_awake)), 2)
            awake_span_ma: float | None = round(
                float(np.max(amp_awake) - np.min(amp_awake)), 2
            )
        else:
            raw_awake_mean = 0.0
            awake_mean_ma = None
            awake_median_ma = None
            awake_p25_ma = None
            awake_p75_ma = None
            awake_min_ma = None
            awake_max_ma = None
            awake_span_ma = None

        if n_amp_sleep > 0:
            raw_sleep_mean = float(np.mean(amp_sleep))
            sleep_mean_ma: float | None = round(raw_sleep_mean, 2)
        else:
            raw_sleep_mean = 0.0
            sleep_mean_ma = None

        sleep_reduction_pct: float | None = (
            round(100.0 * (raw_sleep_mean - raw_awake_mean) / raw_awake_mean, 1)
            if (n_amp_awake > 0 and n_amp_sleep > 0 and raw_awake_mean > 0.05)
            else None
        )

        adbs_awake_mean_ma: float | None = None
        cdbs_awake_mean_ma: float | None = None
        if operating_regime == "mixed_cdbs_adbs":
            amp_adbs_aw = v_amp[amp_fin_m & v_awake & obs_adbs_m]
            amp_cdbs_aw = v_amp[amp_fin_m & v_awake & (~obs_adbs_m)]
            if len(amp_adbs_aw) > 0:
                adbs_awake_mean_ma = round(float(np.mean(amp_adbs_aw)), 2)
            if len(amp_cdbs_aw) > 0:
                cdbs_awake_mean_ma = round(float(np.mean(amp_cdbs_aw)), 2)

        lim_valid_m = (
            amp_fin_m
            & np.isfinite(u_amp_col)
            & np.isfinite(l_amp_col)
            & (l_amp_col >= 0.0)
            & (u_amp_col > l_amp_col)
            & (u_amp_col <= 25.5)
        )
        if operating_regime == "mixed_cdbs_adbs":
            lim_valid_m = lim_valid_m & obs_adbs_m
        if bool(np.any(lim_valid_m)):
            limits_source = "hardware_limits"
            upper_limit_ma: float | None = round(
                float(u_amp_col[lim_valid_m][-1]), 2
            )
            lower_limit_ma: float | None = round(
                float(l_amp_col[lim_valid_m][-1]), 2
            )
            (
                limit_epochs,
                limits_reprogrammed,
                observed_peak_above_imax,
                n_bins_above_imax,
                limit_provenance_note,
            ) = TimelineProcessor._summarize_amp_limit_epochs(
                v_amp, v_awake, u_amp_col, l_amp_col, lim_valid_m
            )
            a_24 = v_amp[lim_valid_m]
            u_24 = u_amp_col[lim_valid_m]
            l_24 = l_amp_col[lim_valid_m]
            tol_24 = np.maximum(0.05, 0.05 * (u_24 - l_24))
            at_max_24 = a_24 >= (u_24 - tol_24)
            at_min_24 = (~at_max_24) & (a_24 <= (l_24 + tol_24))
            pct_max_24 = round(float(100.0 * np.mean(at_max_24)), 1)
            pct_min_24 = round(float(100.0 * np.mean(at_min_24)), 1)
            all_24h_pct_at_imax: float | None = pct_max_24
            all_24h_pct_at_imin: float | None = pct_min_24
            all_24h_pct_modulating: float | None = round(
                max(0.0, 100.0 - pct_max_24 - pct_min_24), 1
            )

            lim_aw_m = lim_valid_m & v_awake
            if bool(np.any(lim_aw_m)):
                a_aw = v_amp[lim_aw_m]
                u_aw = u_amp_col[lim_aw_m]
                l_aw = l_amp_col[lim_aw_m]
                span_aw = u_aw - l_aw
                tol_aw = np.maximum(0.05, 0.05 * span_aw)
                at_max_aw = a_aw >= (u_aw - tol_aw)
                at_min_aw = (~at_max_aw) & (a_aw <= (l_aw + tol_aw))
                pct_max_aw = round(float(100.0 * np.mean(at_max_aw)), 1)
                pct_min_aw = round(float(100.0 * np.mean(at_min_aw)), 1)
                awake_pct_at_imax: float | None = pct_max_aw
                awake_pct_at_imin: float | None = pct_min_aw
                awake_pct_modulating: float | None = round(
                    max(0.0, 100.0 - pct_max_aw - pct_min_aw), 1
                )
                u_pos = np.clip((a_aw - l_aw) / span_aw, 0.0, 1.0)
                bw_u = float(
                    np.clip(
                        1.06 * float(np.std(u_pos)) * (len(u_pos) ** -0.2),
                        0.045,
                        0.14,
                    )
                )
                hist_w, _ = np.histogram(
                    u_pos,
                    bins=49,
                    range=(-1.0 / 96.0, 1.0 + 1.0 / 96.0),
                )
                bin_x = np.linspace(0.0, 1.0, 49)
                kde_grid = np.linspace(0.0, 1.0, 25)
                diff = (kde_grid[:, None] - bin_x[None, :]) / bw_u
                raw_kde = np.exp(-0.5 * (diff * diff)) @ hist_w.astype(float)
                peak_kde = float(np.max(raw_kde))
                awake_kde_density: list[float] = [
                    round(float(v / peak_kde), 3) for v in raw_kde
                ]
                kde_rail_frac: float | None = round(
                    float(np.clip(np.median(tol_aw / span_aw), 0.05, 0.45)),
                    3,
                )
                awake_norm_median: float | None = round(
                    float(np.median(u_pos)), 3
                )
            else:
                awake_pct_at_imax = None
                awake_pct_at_imin = None
                awake_pct_modulating = None
                awake_kde_density = []
                kde_rail_frac = None
                awake_norm_median = None
        else:
            limits_source = "none"
            lower_limit_ma = None
            upper_limit_ma = None
            limit_epochs = []
            limits_reprogrammed = False
            observed_peak_above_imax = None
            n_bins_above_imax = 0
            limit_provenance_note = ""
            awake_pct_at_imax = None
            awake_pct_at_imin = None
            awake_pct_modulating = None
            all_24h_pct_at_imax = None
            all_24h_pct_at_imin = None
            all_24h_pct_modulating = None
            awake_kde_density = []
            kde_rail_frac = None
            awake_norm_median = None

        hold_ref = (
            contemp_awake
            if operating_regime == "mixed_cdbs_adbs"
            else res_awake
        )
        pct_hold_aw = float(hold_ref.get("pct_between", 0.0))
        has_hold_aw = int(hold_ref.get("n_samples", 0)) > 0
        if (
            operating_regime in ("closed_loop_adbs", "mixed_cdbs_adbs")
            and has_hold_aw
            and awake_pct_at_imax is not None
            and awake_pct_at_imin is not None
            and upper_limit_ma is not None
            and lower_limit_ma is not None
        ):
            if awake_pct_at_imax >= 70.0 and pct_hold_aw >= 45.0:
                latch_state = "ceiling_latch"
                coupling_note = (
                    "Ceiling-dominant output: stimulation remained "
                    f"{awake_pct_at_imax:.1f}% at Imax "
                    f"({upper_limit_ma:.2f} mA) while daytime LFP stayed "
                    f"{pct_hold_aw:.1f}% in Hold — consistent with "
                    "dual-threshold ceiling hysteresis retention."
                )
            elif awake_pct_at_imin >= 70.0 and pct_hold_aw >= 45.0:
                latch_state = "floor_latch"
                coupling_note = (
                    "Floor-dominant output: stimulation remained "
                    f"{awake_pct_at_imin:.1f}% at Imin "
                    f"({lower_limit_ma:.2f} mA) while daytime LFP stayed "
                    f"{pct_hold_aw:.1f}% in Hold — consistent with "
                    "dual-threshold floor hysteresis retention."
                )
            else:
                latch_state = (
                    "mixed_modulation"
                    if operating_regime == "mixed_cdbs_adbs"
                    else "active_modulation"
                )
                coupling_note = ""
        else:
            latch_state = "open_or_projected"
            coupling_note = ""

        return {
            "available": True,
            "n_amp_24h": n_amp_24h,
            "n_amp_awake": n_amp_awake,
            "n_amp_sleep": n_amp_sleep,
            "awake_mean_ma": awake_mean_ma,
            "awake_median_ma": awake_median_ma,
            "awake_p25_ma": awake_p25_ma,
            "awake_p75_ma": awake_p75_ma,
            "awake_min_ma": awake_min_ma,
            "awake_max_ma": awake_max_ma,
            "awake_span_ma": awake_span_ma,
            "adbs_awake_mean_ma": adbs_awake_mean_ma,
            "cdbs_awake_mean_ma": cdbs_awake_mean_ma,
            "sleep_mean_ma": sleep_mean_ma,
            "all_24h_mean_ma": all_24h_mean_ma,
            "sleep_reduction_pct": sleep_reduction_pct,
            "limits_source": limits_source,
            "lower_limit_ma": lower_limit_ma,
            "upper_limit_ma": upper_limit_ma,
            "limits_reprogrammed": limits_reprogrammed,
            "limit_epochs": limit_epochs,
            "observed_peak_above_imax": observed_peak_above_imax,
            "n_bins_above_imax": n_bins_above_imax,
            "limit_provenance_note": limit_provenance_note,
            "awake_pct_at_imax": awake_pct_at_imax,
            "awake_pct_at_imin": awake_pct_at_imin,
            "awake_pct_modulating": awake_pct_modulating,
            "all_24h_pct_at_imax": all_24h_pct_at_imax,
            "all_24h_pct_at_imin": all_24h_pct_at_imin,
            "all_24h_pct_modulating": all_24h_pct_modulating,
            "awake_kde_density": awake_kde_density,
            "kde_rail_frac": kde_rail_frac,
            "awake_norm_median": awake_norm_median,
            "latch_state": latch_state,
            "coupling_note": coupling_note,
        }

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
        When hardware thresholds are absent and no manual reference cutoffs are
        supplied, records descriptive Daytime Awake `P25` / `P75` baseline
        quartiles (`is_unconfigured_baseline=True`) rather than a closed-loop
        prediction.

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

        hr_lo, hr_hi = parse_awake_hours_pair(awake_hours)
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
            v_amp = df_h["amp"].to_numpy(dtype=float)[valid_m]
            u_amp_col = df_h["u_amp"].to_numpy(dtype=float)[valid_m]
            l_amp_col = df_h["l_amp"].to_numpy(dtype=float)[valid_m]
            hours = dt_valid.dt.hour.to_numpy()
            v_awake = cls._build_awake_hour_mask(hours, hr_lo, hr_hi)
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
            mode_allows_adbs = np.array(
                [cls._adaptive_mode_allows_adbs(mv) for mv in mode_col],
                dtype=bool,
            )
            active_u_col = np.where(mode_allows_adbs, u_col, np.nan)
            valid_u_m = (
                mode_allows_adbs
                & np.isfinite(u_col)
                & (u_col > 0.0)
                & (u_col < 4294967295.0)
            )
            valid_l_m = (
                valid_u_m
                & np.isfinite(l_col)
                & (l_col >= 0.0)
                & (l_col < 4294967295.0)
            )
            win_hw_up, win_hw_lo, latest_has_lower = (
                cls.extract_paired_hw_thresholds(active_u_col, l_col)
            )

            # Determine thresholds: Custom override -> Hardware JSON ->
            # Unconfigured cDBS baseline quartiles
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

            cust_up_v = finite_float_val(cust_up)
            cust_lo_v = finite_float_val(cust_lo)
            if (
                cust_up_v is not None
                and cust_lo_v is not None
                and cust_up_v > 0.0
            ):
                has_custom = True
                upper_t = float(cust_up_v)
                lower_t = float(max(0.0, min(cust_lo_v, upper_t)))
                threshold_source = "Custom Reference Cutoffs (Historical Count)"
                is_simulated = True
                is_unconfigured_baseline = False
            elif hw_up_vals:
                has_custom = False
                upper_t = float(hw_up_vals[-1])
                lower_t = (
                    float(max(0.0, min(float(hw_lo_vals[-1]), upper_t)))
                    if hw_lo_vals
                    else float(0.65 * upper_t)
                )
                threshold_source = (
                    "Hardware Reference Thresholds (Selected Window)"
                    if inherited_hw
                    else "Hardware Configured (Percept JSON)"
                )
                is_simulated = bool(inherited_hw)
                is_unconfigured_baseline = False
            else:
                has_custom = False
                if len(v_lfp) < 2:
                    continue
                upper_t = 0.0
                lower_t = 0.0
                threshold_source = (
                    "Baseline Awake Quartiles (P25 / P75 — Unconfigured cDBS)"
                )
                is_simulated = True
                is_unconfigured_baseline = True

            # Scope residency strictly to the matching active hardware aDBS/FOI
            # epoch unless the clinician explicitly chose an analysis window
            if not is_explicit and hw_up_vals and not inherited_hw:
                ref_hw_up = float(hw_up_vals[-1])
                ref_hw_lo = (
                    float(hw_lo_vals[-1])
                    if hw_lo_vals
                    else float(0.65 * ref_hw_up)
                )
                ep_m = valid_u_m & (np.abs(u_col - ref_hw_up) < 1e-3)
                if latest_has_lower:
                    ep_m = ep_m & valid_l_m & (np.abs(l_col - ref_hw_lo) < 1e-3)
                else:
                    ep_m = ep_m & (~valid_l_m)
                if "mon_hz_seq" in df_h.columns:
                    hz_col = df_h["mon_hz_seq"].to_numpy(dtype=float)[valid_m]
                    fin_hz = hz_col[ep_m & np.isfinite(hz_col)]
                    if len(fin_hz) > 0:
                        ep_m = ep_m & (np.abs(hz_col - fin_hz[-1]) < 0.05)
                v_lfp = v_lfp[ep_m]
                v_amp = v_amp[ep_m]
                u_amp_col = u_amp_col[ep_m]
                l_amp_col = l_amp_col[ep_m]
                hours = hours[ep_m]
                v_awake = v_awake[ep_m]
                u_col = u_col[ep_m]
                l_col = l_col[ep_m]
                mode_allows_adbs = mode_allows_adbs[ep_m]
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
                        v_amp = v_amp[hz_m]
                        u_amp_col = u_amp_col[hz_m]
                        l_amp_col = l_amp_col[hz_m]
                        hours = hours[hz_m]
                        v_awake = v_awake[hz_m]
                        u_col = u_col[hz_m]
                        l_col = l_col[hz_m]
                        mode_allows_adbs = mode_allows_adbs[hz_m]
                        dt_valid = dt_valid.iloc[np.where(hz_m)[0]]

            n_aw_ref = int(np.sum(v_awake))
            if n_aw_ref >= 4:
                ref_vals = v_lfp[v_awake]
                baseline_scope = "awake"
            elif n_aw_ref == 0:
                ref_vals = v_lfp
                baseline_scope = "nocturnal"
            else:
                ref_vals = v_lfp
                baseline_scope = "all_24h"
            raw_p25 = float(np.percentile(ref_vals, 25.0))
            raw_p50 = float(np.percentile(ref_vals, 50.0))
            raw_p75 = float(np.percentile(ref_vals, 75.0))
            baseline_p25 = round(raw_p25, 2)
            baseline_p50 = round(raw_p50, 2)
            baseline_p75 = round(raw_p75, 2)
            baseline_iqr = round(float(raw_p75 - raw_p25), 2)
            if is_unconfigured_baseline:
                upper_t = raw_p75
                lower_t = raw_p25

            # Classify observed hardware closed-loop control per bin first
            # (independent of whether thresholds changed across epochs).
            valid_u_cur = (
                np.isfinite(u_col) & (u_col > 0.0) & (u_col < 4294967295.0)
            )
            obs_adbs_m = valid_u_cur & mode_allows_adbs
            same_thr_m = obs_adbs_m & (np.abs(u_col - upper_t) < 1e-3)
            valid_l_cur = (
                valid_u_cur
                & np.isfinite(l_col)
                & (l_col >= 0.0)
                & (l_col < 4294967295.0)
            )
            if np.any(valid_l_cur):
                clamped_l = np.where(
                    valid_l_cur,
                    np.minimum(l_col, u_col),
                    0.65 * u_col,
                )
                same_thr_m = same_thr_m & (np.abs(clamped_l - lower_t) < 1e-3)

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
                threshold_source = "Custom Reference Cutoffs (Historical Count)"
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
                sub_l_raw = l_vec[adbs_mask]
                sub_l_ok = (
                    np.isfinite(sub_l_raw)
                    & (sub_l_raw >= 0.0)
                    & (sub_l_raw < 4294967295.0)
                )
                sub_l = np.minimum(
                    np.where(sub_l_ok, sub_l_raw, 0.65 * sub_u),
                    sub_u,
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
            adbs_duty_cycle_pct = round(
                100.0 * n_closed_loop_bins / len(v_lfp), 1
            )
            contemp_24h = _calc_contemporaneous_split(
                v_lfp, u_col, l_col, obs_adbs_m
            )
            contemp_awake = _calc_contemporaneous_split(
                v_lfp[v_awake],
                u_col[v_awake],
                l_col[v_awake],
                obs_adbs_m[v_awake],
            )

            low_sample_caution = bool(len(v_lfp) < 4)
            day_night_mod = cls._compute_day_night_modulation(
                dt_valid, v_lfp, awake_hours=(hr_lo, hr_hi)
            )
            amp_coupling = cls._compute_amp_output_coupling(
                v_amp,
                v_awake,
                u_amp_col,
                l_amp_col,
                res_awake,
                operating_regime,
                obs_adbs_m,
                contemp_awake,
            )
            guidance = cls._build_residency_guidance(
                operating_regime,
                res_awake,
                amp_coupling,
                awake_hours=(hr_lo, hr_hi),
            )
            if low_sample_caution:
                low_note = (
                    f"Low sample (n = {len(v_lfp)} bins; <40 min) "
                    "— interpret cautiously."
                )
                guidance = f"{guidance} · {low_note}" if guidance else low_note
            tz_off_h = int(hemi_norm[hemi].get("utc_offset_minutes") or 0)
            tz_lbl_h = str(
                hemi_norm[hemi].get("utc_offset_label")
                or format_utc_badge(tz_off_h)
            )
            hemi_results[hemi] = {
                "hemisphere": hemi,
                "upper_threshold": upper_t,
                "lower_threshold": lower_t,
                "threshold_source": threshold_source,
                "is_simulated": is_simulated,
                "is_unconfigured_baseline": is_unconfigured_baseline,
                "baseline_scope": baseline_scope,
                "baseline_p25": baseline_p25,
                "baseline_p50": baseline_p50,
                "baseline_p75": baseline_p75,
                "baseline_iqr": baseline_iqr,
                "operating_regime": operating_regime,
                "n_closed_loop_bins": n_closed_loop_bins,
                "n_open_loop_bins": n_open_loop_bins,
                "adbs_duty_cycle_pct": adbs_duty_cycle_pct,
                "low_sample_caution": low_sample_caution,
                "all_24h": res_24h,
                "contemporaneous_24h": contemp_24h,
                "contemporaneous_awake": contemp_awake,
                "daytime_awake": res_awake,
                "night_sleep": res_sleep,
                "day_night_modulation": day_night_mod,
                "amp_coupling": amp_coupling,
                "awake_hours": (hr_lo, hr_hi),
                "utc_offset_minutes": tz_off_h,
                "utc_offset_label": tz_lbl_h,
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
    def estimate_circadian_sleep_window(
        cls,
        plotting_data: list,
        x_range=None,
        allowed_intervals=None,
        min_sleep_hours: int = 6,
        max_sleep_hours: int = 8,
        min_days: int = 3,
        min_drop_pct: float = 15.0,
        min_r2: float = 0.25,
    ) -> dict[str, Any]:
        """Estimate patient low-LFP sleep trough via circular 2-state fit.

        Fits a contiguous circular trough of physiological core sleep length
        `[min_sleep_hours, max_sleep_hours]` (default `6–8 h`, preventing the
        symmetric 12h/12h MSE split bias on smooth cosine-like circadian
        profiles while aligning with Parkinson's disease chronic LFP and
        adult sleep norms) across the bilateral z-scored 24-hour median LFP
        profile, alongside the non-parametric `L5` circadian nadir midpoint.
        Enforces a reliability gate requiring `>= min_days` calendar days,
        `>= 18` distinct clock hours, variance explained `R² >= min_r2`, and
        raw LFP drop `>= min_drop_pct`.
        """
        base_fail: dict[str, Any] = {
            "reliable": False,
            "awake_hours": (8, 22),
            "sleep_start_hour": 22,
            "wake_hour": 8,
            "sleep_duration_hours": 10,
            "nadir_hour": None,
            "r2": 0.0,
            "drop_pct": 0.0,
            "n_days": 0,
            "n_hours_covered": 0,
            "reason": (
                "Insufficient chronic LFP data — set patient sleep hours "
                "manually."
            ),
        }
        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        if not hemi_norm:
            return base_fail

        parsed_ivs = cls._parse_naive_utc_bounds(allowed_intervals)
        all_dates: set[Any] = set()
        hemi_z_rows: list[np.ndarray] = []
        hemi_raw: list[tuple[np.ndarray, np.ndarray]] = []
        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            df_h = hemi_norm[hemi]["df"]
            if parsed_ivs:
                df_h = cls._filter_df_by_intervals(df_h, parsed_ivs)
            if df_h.empty:
                continue
            v_lfp = df_h["lfp"].to_numpy(dtype=float)
            valid_m = np.isfinite(v_lfp) & (v_lfp > 0.0) & (v_lfp < 4294967295)
            if int(np.sum(valid_m)) < 4:
                continue
            dt_v = df_h["_dt"].iloc[np.where(valid_m)[0]]
            lfps_v = v_lfp[valid_m]
            hrs_v = dt_v.dt.hour.to_numpy(dtype=int)
            all_dates.update(dt_v.dt.date.tolist())
            hemi_raw.append((hrs_v, lfps_v))

            med_24 = np.full(24, np.nan, dtype=float)
            for h_idx in range(24):
                h_vals = lfps_v[hrs_v == h_idx]
                if len(h_vals) > 0:
                    med_24[h_idx] = float(np.median(h_vals))
            fin_h = med_24[np.isfinite(med_24)]
            med_ref = float(np.median(fin_h))
            q75, q25 = (
                float(np.percentile(fin_h, 75.0)),
                float(np.percentile(fin_h, 25.0)),
            )
            scale_h = (q75 - q25) / 1.349
            if scale_h <= 1e-6:
                scale_h = float(np.std(fin_h))
            if scale_h > 1e-6:
                z_row = (med_24 - med_ref) / scale_h
            else:
                z_row = np.where(np.isfinite(med_24), 0.0, np.nan)
            hemi_z_rows.append(z_row)

        if not hemi_z_rows:
            return base_fail

        n_days = len(all_dates)
        z_stack = np.vstack(hemi_z_rows)
        has_any_h = np.any(np.isfinite(z_stack), axis=0)
        joint_z = np.full(24, np.nan, dtype=float)
        for h_i in range(24):
            if has_any_h[h_i]:
                col_v = z_stack[:, h_i]
                joint_z[h_i] = float(np.mean(col_v[np.isfinite(col_v)]))
        n_hours_cov = int(np.sum(has_any_h))
        base_fail["n_days"] = n_days
        base_fail["n_hours_covered"] = n_hours_cov

        if n_days < int(min_days):
            base_fail["reason"] = (
                f"Fewer than {int(min_days)} recorded days ({n_days} day(s)) "
                "— set patient sleep hours manually."
            )
            return base_fail
        if n_hours_cov < 18:
            base_fail["reason"] = (
                f"Incomplete 24h coverage ({n_hours_cov}/24 hours) "
                "— set patient sleep hours manually."
            )
            return base_fail

        z_fin = joint_z[has_any_h]
        sst = float(np.sum((z_fin - float(np.mean(z_fin))) ** 2))
        if sst <= 1e-9:
            base_fail["reason"] = (
                "Weak circadian LFP contrast (flat 24h profile) "
                "— set patient sleep hours manually."
            )
            return base_fail

        lo_d = max(1, min(int(min_sleep_hours), 23))
        hi_d = max(lo_d, min(int(max_sleep_hours), 23))
        best_sse = float("inf")
        best_start = 22
        best_dur = 8
        found_valid = False
        for start_h in range(24):
            for dur_h in range(lo_d, hi_d + 1):
                slp_set = {(start_h + k) % 24 for k in range(dur_h)}
                in_slp = np.array(
                    [has_any_h[h] and (h in slp_set) for h in range(24)],
                    dtype=bool,
                )
                in_awk = has_any_h & (~in_slp)
                min_obs_slp = min(dur_h, max(4, (dur_h + 1) // 2))
                if int(np.sum(in_slp)) < min_obs_slp or not np.any(in_awk):
                    continue
                mu_slp = float(np.mean(joint_z[in_slp]))
                mu_awk = float(np.mean(joint_z[in_awk]))
                if mu_slp >= mu_awk:
                    continue
                sse = float(
                    np.sum((joint_z[in_slp] - mu_slp) ** 2)
                    + np.sum((joint_z[in_awk] - mu_awk) ** 2)
                )
                if sse < best_sse:
                    best_sse = sse
                    best_start = start_h
                    best_dur = dur_h
                    found_valid = True

        if not found_valid:
            base_fail["reason"] = (
                "Insufficient observed hours inside candidate sleep window "
                "— set patient sleep hours manually."
            )
            return base_fail

        wake_h = (best_start + best_dur) % 24
        l5_cands = [
            (
                float(np.nanmean([joint_z[(s + k) % 24] for k in range(5)])),
                s,
            )
            for s in range(24)
            if sum(1 for k in range(5) if has_any_h[(s + k) % 24]) >= 4
        ]
        nadir_h = (min(l5_cands)[1] + 2) % 24
        best_r2 = max(0.0, 1.0 - best_sse / sst)
        drops: list[float] = []
        for hrs_v, lfps_v in hemi_raw:
            awk_m = cls._build_awake_hour_mask(hrs_v, wake_h, best_start)
            slp_m = ~awk_m
            if np.any(awk_m) and np.any(slp_m):
                med_awk = float(np.median(lfps_v[awk_m]))
                med_slp = float(np.median(lfps_v[slp_m]))
                drops.append(100.0 * (med_awk - med_slp) / med_awk)
        drop_pct = float(np.mean(drops)) if drops else 0.0
        reliable = bool(
            best_r2 >= float(min_r2) and drop_pct >= float(min_drop_pct)
        )
        if reliable:
            reason = (
                f"Estimated low-LFP trough: {best_start:02d}:00–"
                f"{wake_h:02d}:00 ({best_dur}h · -{drop_pct:.1f}% LFP drop · "
                f"R² = {best_r2:.2f} across {n_days} days)."
            )
        else:
            drop_disp = (
                f"-{drop_pct:.1f}% drop" if drop_pct >= 0.05 else "0.0% drop"
            )
            reason = (
                f"Weak circadian LFP contrast (R² = {best_r2:.2f}, "
                f"{drop_disp}) — set patient sleep hours "
                "manually."
            )
        return {
            "reliable": reliable,
            "awake_hours": (wake_h, best_start),
            "sleep_start_hour": best_start,
            "wake_hour": wake_h,
            "sleep_duration_hours": best_dur,
            "nadir_hour": nadir_h,
            "r2": round(best_r2, 2),
            "drop_pct": round(drop_pct, 1),
            "n_days": n_days,
            "n_hours_covered": n_hours_cov,
            "reason": reason,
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

    @staticmethod
    def _compute_half_violin_kde(
        vals: np.ndarray,
        q10: float,
        q25: float,
        q75: float,
        q90: float,
        decimals: int = 2,
    ) -> tuple[list[float], list[float]]:
        """Compute tapered 32-point Gaussian KDE curve for half-violin."""
        p05, p95 = np.percentile(vals, [5.0, 95.0])
        tail_span = max(float(q90 - q10), float(q75 - q25), 0.0)
        y_lo_raw = max(
            float(q10) - 0.35 * tail_span, min(float(q10), float(p05))
        )
        y_hi_raw = min(
            float(q90) + 0.35 * tail_span, max(float(q90), float(p95))
        )
        span = y_hi_raw - y_lo_raw
        if span <= 1e-6:
            return ([round(float(y_lo_raw), decimals)] * 2, [0.0, 0.0])
        iqr_v = max(float(q75 - q25), 0.0)
        std_v = float(np.std(vals))
        scale_s = max(
            min(std_v, max(iqr_v / 1.349, std_v * 0.35)),
            span * 0.10,
        )
        bw = max(
            0.95 * scale_s * (max(len(vals), 2) ** (-0.2)),
            span * 0.09,
        )
        grid = np.linspace(
            max(0.0, y_lo_raw - 1.35 * bw),
            y_hi_raw + 1.35 * bw,
            32,
        )
        sample_v = (
            vals[np.linspace(0, len(vals) - 1, 512, dtype=int)]
            if len(vals) > 512
            else vals
        )
        z_mat = (grid[:, None] - sample_v[None, :]) / bw
        dens = np.mean(np.exp(-0.5 * z_mat * z_mat), axis=1)
        taper = np.ones_like(dens)
        taper[:4] = np.linspace(0.0, 1.0, 4) ** 1.5
        taper[-4:] = np.linspace(1.0, 0.0, 4) ** 1.5
        dens = dens * taper
        dens = dens / max(float(np.max(dens)), 1e-12)
        return (
            [round(float(v), decimals) for v in grid],
            [round(float(d), 4) for d in dens],
        )

    @staticmethod
    def _compute_raindrop_points(
        vals: np.ndarray,
        kde_y: list[float],
        kde_d: list[float],
        max_pts: int = 28,
    ) -> tuple[list[float], list[float], list[float]]:
        """Extract deterministic quantile-stratified raindrop coordinates."""
        s_vals = np.sort(vals)
        if len(s_vals) > max_pts:
            lo_i = int(0.02 * (len(s_vals) - 1))
            hi_i = max(lo_i + 1, int(0.98 * (len(s_vals) - 1)))
            q_idx = np.linspace(lo_i, hi_i, max_pts, dtype=int)
            pts = s_vals[q_idx]
        else:
            pts = s_vals
        m_cnt = len(pts)
        j_arr = ((np.arange(m_cnt, dtype=float) + 0.5) * 0.61803398875) % 1.0
        d_arr = (
            np.interp(
                pts,
                np.asarray(kde_y, dtype=float),
                np.asarray(kde_d, dtype=float),
            )
            if len(kde_y) > 2
            else np.full(m_cnt, 0.4)
        )
        return (
            [round(float(v), 2) for v in pts],
            [round(float(j), 3) for j in j_arr],
            [round(float(d), 3) for d in d_arr],
        )

    @classmethod
    def _summarize_lfp_amp_quantiles(
        cls,
        lfp_vals: np.ndarray,
        amp_vals: np.ndarray,
        adbs_state_vals: np.ndarray,
        lim_lo_vals: np.ndarray,
        lim_hi_vals: np.ndarray,
    ) -> dict[str, Any]:
        """Compute P10-P90 LFP (`a.u.`), Raincloud KDE & `aDBS` limit stats."""
        q10, q25, q50, q75, q90 = np.percentile(
            lfp_vals, [10.0, 25.0, 50.0, 75.0, 90.0]
        )
        kde_y, kde_d = cls._compute_half_violin_kde(
            lfp_vals,
            float(q10),
            float(q25),
            float(q75),
            float(q90),
            decimals=2,
        )
        rain_y, rain_j, rain_d = cls._compute_raindrop_points(
            lfp_vals, kde_y, kde_d
        )
        amp_fin = amp_vals[np.isfinite(amp_vals) & (amp_vals >= 0.0)]
        if len(amp_fin) > 0:
            a10, a25, a50, a75, a90 = np.percentile(
                amp_fin, [10.0, 25.0, 50.0, 75.0, 90.0]
            )
            adbs_m = adbs_state_vals >= 0
            st_valid = adbs_state_vals[adbs_m]
            if len(st_valid) > 0:
                n_a = float(len(st_valid))
                fl_f = round(100.0 * float(np.sum(st_valid == 0)) / n_a, 1)
                ce_f = round(100.0 * float(np.sum(st_valid == 2)) / n_a, 1)
                pct_fl: float | None = fl_f
                pct_ce: float | None = ce_f
                pct_mo: float | None = round(max(0.0, 100.0 - fl_f - ce_f), 1)
                r_min: float | None = round(
                    float(np.min(lim_lo_vals[adbs_m])), 2
                )
                r_max: float | None = round(
                    float(np.max(lim_hi_vals[adbs_m])), 2
                )
            else:
                pct_fl, pct_mo, pct_ce = None, None, None
                r_min, r_max = None, None
            amp_stats: dict[str, Any] = {
                "amp_p10": round(float(a10), 3),
                "amp_p25": round(float(a25), 3),
                "amp_p50": round(float(a50), 3),
                "amp_p75": round(float(a75), 3),
                "amp_p90": round(float(a90), 3),
                "amp_rail_min": r_min,
                "amp_rail_max": r_max,
                "amp_pct_floor": pct_fl,
                "amp_pct_mod": pct_mo,
                "amp_pct_ceil": pct_ce,
            }
        else:
            amp_stats = {
                "amp_p10": None,
                "amp_p25": None,
                "amp_p50": None,
                "amp_p75": None,
                "amp_p90": None,
                "amp_rail_min": None,
                "amp_rail_max": None,
                "amp_pct_floor": None,
                "amp_pct_mod": None,
                "amp_pct_ceil": None,
            }
        return {
            "n": int(len(lfp_vals)),
            "p10": round(float(q10), 2),
            "p25": round(float(q25), 2),
            "p50": round(float(q50), 2),
            "p75": round(float(q75), 2),
            "p90": round(float(q90), 2),
            "iqr": round(float(q75 - q25), 2),
            "kde_y": kde_y,
            "kde_d": kde_d,
            "rain_y": rain_y,
            "rain_j": rain_j,
            "rain_d": rain_d,
            **amp_stats,
        }

    DEFAULT_CIRCADIAN_WINDOW_HOURS: dict[str, tuple[int, int]] = {
        "morning": (6, 12),
        "afternoon": (12, 18),
        "evening": (18, 22),
        "night": (22, 6),
        "awake": (6, 22),
    }

    @staticmethod
    def _hour_window_mask(
        hours: np.ndarray, start_h: int, end_h: int
    ) -> np.ndarray:
        """Evaluate `[start_h, end_h)` clock mask with overnight wrap."""
        s_h = max(0, min(23, int(start_h)))
        e_h = max(0, min(24, int(end_h)))
        if s_h < e_h:
            return (hours >= s_h) & (hours < e_h)
        return (hours >= s_h) | (hours < e_h)

    @classmethod
    def compute_circadian_distribution_shifts(
        cls,
        plotting_data: list,
        x_range: tuple[Any, Any] | list[Any] | None = None,
        allowed_dates: Iterable[str] | None = None,
        gap_threshold_hours: float = 24.0,
        window_hours: Mapping[str, tuple[int, int] | list[int]] | None = None,
    ) -> dict[str, Any]:
        """Quantify circadian & cross-episode LFP (`a.u.`) and `mA` shifts.

        Partitions chronic 10-minute `LFPTrendLogs` into customizable circadian
        blocks (`Morning 06:00–12:00`, `Afternoon 12:00–18:00`,
        `Evening 18:00–22:00`, `Night 22:00–06:00` overnight wrap, and
        `Awake 06:00–22:00`) and contiguous follow-up episodes separated by
        `> gap_threshold_hours`, pairing LFP quantiles with `mA` rail residency
        and guarding against `FOI` / montage / `64-pt` vs `256-pt` changes
        (van Rheede et al., *Mov. Disord.* 2022; Stanslaski et al., 2024).

        Args:
            plotting_data: Per-hemisphere timeline list from
                `prepare_lfp_plot_data` (`Percept LFP LSB / a.u.`).
            x_range: Optional `(start_dt, end_dt)` zoom window filter.
            allowed_dates: Optional subset of `YYYY-MM-DD` calendar dates.
            gap_threshold_hours: Minimum inter-visit pause in hours separating
                contiguous follow-up episodes (default `24.0`).
            window_hours: Optional `(start_hour, end_hour)` overrides for
                `"morning"`, `"afternoon"`, `"evening"`, `"night"`, and
                `"awake"` (`"night"` supports overnight wrap `start > end`).

        Returns:
            Dictionary with `available`, `window_hours`, and `hemispheres`
            mapping `"Left"` / `"Right"` to `circadian_windows`, `episodes`,
            `scale_compatible`, and `tuning_summary`.
        """
        win_hrs: dict[str, tuple[int, int]] = {}
        src_hrs = window_hours or {}
        for w_k, (d_s, d_e) in cls.DEFAULT_CIRCADIAN_WINDOW_HOURS.items():
            pair = src_hrs.get(w_k)
            if isinstance(pair, (tuple, list)) and len(pair) >= 2:
                win_hrs[w_k] = (
                    max(0, min(23, int(pair[0]))),
                    max(0, min(24, int(pair[1]))),
                )
            else:
                win_hrs[w_k] = (d_s, d_e)

        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=x_range
        )
        if not hemi_norm:
            return {
                "available": False,
                "hemispheres": {},
                "window_hours": win_hrs,
            }

        allowed_set = (
            {str(d) for d in allowed_dates if d}
            if allowed_dates is not None
            else None
        )
        gap_hr = max(1.0, float(gap_threshold_hours))
        hemi_out: dict[str, Any] = {}

        for hemi in ("Left", "Right"):
            if hemi not in hemi_norm:
                continue
            h_inf = hemi_norm[hemi]
            df_h = h_inf["df"]
            v_lfp = df_h["lfp"].to_numpy(dtype=float)
            valid_m = (
                np.isfinite(v_lfp) & (v_lfp > 0.0) & (v_lfp < 4294967295.0)
            )
            if allowed_set is not None:
                date_strs = df_h["_dt"].dt.strftime("%Y-%m-%d")
                valid_m = valid_m & date_strs.isin(allowed_set).to_numpy()
            idx_valid = np.where(valid_m)[0]
            if len(idx_valid) < 2:
                continue

            sub_df = df_h.iloc[idx_valid]
            dt_s = sub_df["_dt"]
            lfp_v = v_lfp[valid_m]
            amp_v = sub_df["amp"].to_numpy(dtype=float)
            u_v = sub_df["u_thr"].to_numpy(dtype=float)
            l_v = sub_df["l_thr"].to_numpy(dtype=float)
            hz_v = sub_df["mon_hz_seq"].to_numpy(dtype=float)
            ch_seq = sub_df["mon_ch_seq"].tolist()
            mode_seq = sub_df["adap_mode_seq"].tolist()
            hours = dt_s.dt.hour.to_numpy(dtype=int)

            adbs_state = np.full(len(sub_df), -1, dtype=int)
            adbs_lim_lo = np.full(len(sub_df), np.nan, dtype=float)
            adbs_lim_hi = np.full(len(sub_df), np.nan, dtype=float)

            dt_diff_hr = dt_s.diff().dt.total_seconds().fillna(
                0.0
            ).to_numpy() / (3600.0)
            split_pts = np.where(dt_diff_hr > gap_hr)[0].tolist()
            bounds = [0, *split_pts, len(sub_df)]
            episodes: list[dict[str, Any]] = []
            for ep_pos in range(len(bounds) - 1):
                s_i, e_i = bounds[ep_pos], bounds[ep_pos + 1]
                if e_i - s_i < 2:
                    continue
                ep_dt = dt_s.iloc[s_i:e_i]
                ep_lfp = lfp_v[s_i:e_i]
                ep_amp = amp_v[s_i:e_i]
                ep_hr = hours[s_i:e_i]
                ep_u = u_v[s_i:e_i]
                ep_l = l_v[s_i:e_i]
                adbs_flags = [
                    cls._adaptive_mode_allows_adbs(mv)
                    for mv in mode_seq[s_i:e_i]
                ]
                adbs_ep_m = np.asarray(adbs_flags, dtype=bool)
                u_ok_ep = (
                    adbs_ep_m
                    & np.isfinite(ep_u)
                    & (ep_u > 0.0)
                    & (ep_u < 4294967295.0)
                )
                u_fin = ep_u[u_ok_ep]
                l_fin = ep_l[
                    u_ok_ep
                    & np.isfinite(ep_l)
                    & (ep_l >= 0.0)
                    & (ep_l < 4294967295.0)
                ]
                has_adbs = (len(u_fin) > 0) and (
                    int(np.sum(adbs_ep_m)) >= max(1, len(adbs_ep_m) // 2)
                )
                if has_adbs:
                    valid_aa_m = u_ok_ep & np.isfinite(ep_amp) & (ep_amp >= 0.0)
                    if np.any(valid_aa_m):
                        ep_a_fin = ep_amp[valid_aa_m]
                        r_lo, r_hi = np.percentile(ep_a_fin, [1.0, 99.0])
                        r_span = float(r_hi - r_lo)
                        ep_st = np.full(len(ep_amp), -1, dtype=int)
                        if r_span < 0.08:
                            ep_st[valid_aa_m] = 1
                        else:
                            tol = max(0.05, 0.08 * r_span)
                            v_idx = np.where(valid_aa_m)[0]
                            v_a = ep_amp[v_idx]
                            is_fl = v_a <= (float(r_lo) + tol)
                            is_ce = (~is_fl) & (v_a >= (float(r_hi) - tol))
                            ep_st[v_idx] = np.where(
                                is_fl, 0, np.where(is_ce, 2, 1)
                            )
                        adbs_state[s_i:e_i] = ep_st
                        ep_lo = np.full(len(ep_amp), np.nan, dtype=float)
                        ep_hi = np.full(len(ep_amp), np.nan, dtype=float)
                        ep_lo[valid_aa_m] = float(np.min(ep_a_fin))
                        ep_hi[valid_aa_m] = float(np.max(ep_a_fin))
                        adbs_lim_lo[s_i:e_i] = ep_lo
                        adbs_lim_hi[s_i:e_i] = ep_hi

                ep_st_slice = adbs_state[s_i:e_i]
                ep_lo_slice = adbs_lim_lo[s_i:e_i]
                ep_hi_slice = adbs_lim_hi[s_i:e_i]
                ep_aw_m = cls._hour_window_mask(ep_hr, *win_hrs["awake"])
                use_aw = int(np.sum(ep_aw_m)) >= 2
                aw_stats = cls._summarize_lfp_amp_quantiles(
                    ep_lfp[ep_aw_m] if use_aw else ep_lfp,
                    ep_amp[ep_aw_m] if use_aw else ep_amp,
                    ep_st_slice[ep_aw_m] if use_aw else ep_st_slice,
                    ep_lo_slice[ep_aw_m] if use_aw else ep_lo_slice,
                    ep_hi_slice[ep_aw_m] if use_aw else ep_hi_slice,
                )
                ep_sl_m = cls._hour_window_mask(ep_hr, *win_hrs["night"])
                sl_stats = (
                    cls._summarize_lfp_amp_quantiles(
                        ep_lfp[ep_sl_m],
                        ep_amp[ep_sl_m],
                        ep_st_slice[ep_sl_m],
                        ep_lo_slice[ep_sl_m],
                        ep_hi_slice[ep_sl_m],
                    )
                    if np.any(ep_sl_m)
                    else None
                )
                dom_mode = next(
                    (
                        str(mv).strip().rsplit(".", maxsplit=1)[-1].upper()
                        for mv in mode_seq[s_i:e_i]
                        if mv is not None
                        and not isinstance(mv, (bool, np.bool_))
                        and str(mv).strip()
                    ),
                    "",
                )
                fft_pts = (
                    64
                    if (
                        "SINGLE_THRESHOLD" in dom_mode
                        and "INVERSE" not in dom_mode
                    )
                    else 256
                )
                ep_chs = [
                    str(c).strip()
                    for c in ch_seq[s_i:e_i]
                    if c is not None and str(c).strip()
                ]
                ep_ch = ep_chs[0] if ep_chs else str(h_inf.get("mon_ch") or "")
                ep_hz_arr = hz_v[s_i:e_i]
                ep_hz_fin = ep_hz_arr[
                    np.isfinite(ep_hz_arr) & (ep_hz_arr > 0.0)
                ]
                ep_hz = (
                    round(float(np.median(ep_hz_fin)), 2)
                    if len(ep_hz_fin) > 0
                    else h_inf.get("mon_freq_hz")
                )
                st_str = ep_dt.iloc[0].strftime("%Y-%m-%d")
                en_str = ep_dt.iloc[-1].strftime("%Y-%m-%d")
                episodes.append(
                    {
                        "episode_index": len(episodes) + 1,
                        "start_date": st_str,
                        "end_date": en_str,
                        "regime": "aDBS" if has_adbs else "cDBS",
                        "scope_used": "awake" if use_aw else "all_hours",
                        "awake": aw_stats,
                        "sleep": sl_stats,
                        "upper_threshold": (
                            round(float(np.median(u_fin)), 2)
                            if has_adbs
                            else None
                        ),
                        "lower_threshold": (
                            round(float(np.median(l_fin)), 2)
                            if (has_adbs and len(l_fin) > 0)
                            else None
                        ),
                        "monitor_channel": ep_ch,
                        "monitor_freq_hz": ep_hz,
                        "fft_pts": fft_pts,
                    }
                )

            circ_windows: dict[str, dict[str, Any] | None] = {}
            for w_key in ("morning", "afternoon", "evening", "night", "awake"):
                w_mask = cls._hour_window_mask(hours, *win_hrs[w_key])
                circ_windows[w_key] = (
                    cls._summarize_lfp_amp_quantiles(
                        lfp_v[w_mask],
                        amp_v[w_mask],
                        adbs_state[w_mask],
                        adbs_lim_lo[w_mask],
                        adbs_lim_hi[w_mask],
                    )
                    if np.any(w_mask)
                    else None
                )
            circ_windows["sleep"] = circ_windows["night"]

            chs_set = {
                ep["monitor_channel"]
                for ep in episodes
                if ep["monitor_channel"]
            }
            hzs_set = {
                round(float(ep["monitor_freq_hz"]), 1)
                for ep in episodes
                if ep["monitor_freq_hz"] is not None
            }
            fft_set = {ep["fft_pts"] for ep in episodes}
            scale_compatible = (
                len(chs_set) <= 1 and len(hzs_set) <= 1 and len(fft_set) <= 1
            )

            aw_q = circ_windows["awake"]
            sl_q = circ_windows["night"]
            mor_q = circ_windows["morning"]
            aft_q = circ_windows["afternoon"]
            eve_q = circ_windows["evening"]
            sleep_drop_pct = (
                round(
                    100.0
                    * (sl_q["p50"] - aw_q["p50"])
                    / max(aw_q["p50"], 1e-6),
                    1,
                )
                if aw_q is not None and sl_q is not None
                else None
            )
            late_p90s = [q["p90"] for q in (aft_q, eve_q) if q is not None]
            aft_tail_ratio = (
                round(max(late_p90s) / max(mor_q["p90"], 1e-6), 2)
                if mor_q is not None and bool(late_p90s)
                else None
            )

            d_p50_pct: float | None = None
            d_iqr_pct: float | None = None
            d_amp_p50: float | None = None
            if len(episodes) >= 2 and scale_compatible:
                ep0 = episodes[0]["awake"]
                epn = episodes[-1]["awake"]
                d_p50_pct = round(
                    100.0 * (epn["p50"] - ep0["p50"]) / max(ep0["p50"], 1e-6),
                    1,
                )
                d_iqr_pct = round(
                    100.0 * (epn["iqr"] - ep0["iqr"]) / max(ep0["iqr"], 1e-6),
                    1,
                )
                if ep0["amp_p50"] is not None and epn["amp_p50"] is not None:
                    d_amp_p50 = round(
                        float(epn["amp_p50"]) - float(ep0["amp_p50"]), 2
                    )

            if not scale_compatible:
                tuning_code = "scale_reprogrammed"
            elif (
                d_p50_pct is not None
                and d_p50_pct <= -15.0
                and (d_amp_p50 or 0.0) >= 0.15
            ):
                tuning_code = "closed_loop_suppression"
            elif d_p50_pct is not None and d_p50_pct >= 20.0:
                tuning_code = "upward_baseline_drift"
            elif d_p50_pct is not None and d_p50_pct <= -20.0:
                tuning_code = "downward_baseline_drift"
            elif sleep_drop_pct is not None and sleep_drop_pct > -10.0:
                tuning_code = "compressed_sleep_wake_range"
            elif aft_tail_ratio is not None and aft_tail_ratio >= 1.25:
                tuning_code = "afternoon_wearing_off_tail"
            else:
                tuning_code = "stable_circadian_separation"

            adbs_all_m = np.asarray(
                [cls._adaptive_mode_allows_adbs(mv) for mv in mode_seq],
                dtype=bool,
            )
            u_all, l_all, _ = cls.extract_paired_hw_thresholds(
                np.where(adbs_all_m, u_v, np.nan), l_v
            )
            all_ep_adbs = bool(episodes) and all(
                ep["regime"] == "aDBS" for ep in episodes
            )
            u_ep_vals = [
                ep["upper_threshold"]
                for ep in episodes
                if ep["upper_threshold"] is not None
            ]
            l_ep_vals = [
                ep["lower_threshold"]
                for ep in episodes
                if ep["lower_threshold"] is not None
            ]
            circ_u_thr = (
                u_ep_vals[0]
                if (
                    scale_compatible
                    and all_ep_adbs
                    and bool(u_ep_vals)
                    and (max(u_ep_vals) - min(u_ep_vals) <= 1.0)
                )
                else None
            )
            circ_l_thr = (
                l_ep_vals[0]
                if (
                    scale_compatible
                    and all_ep_adbs
                    and bool(l_ep_vals)
                    and (max(l_ep_vals) - min(l_ep_vals) <= 1.0)
                )
                else None
            )
            hemi_out[hemi] = {
                "hemisphere": hemi,
                "n_samples": int(len(lfp_v)),
                "circadian_windows": circ_windows,
                "episodes": episodes,
                "scale_compatible": scale_compatible,
                "circadian_upper_threshold": circ_u_thr,
                "circadian_lower_threshold": circ_l_thr,
                "latest_upper_threshold": (
                    round(float(u_all[-1]), 2) if len(u_all) > 0 else None
                ),
                "latest_lower_threshold": (
                    round(float(l_all[-1]), 2) if len(l_all) > 0 else None
                ),
                "tuning_summary": {
                    "tuning_code": tuning_code,
                    "sleep_drop_pct": sleep_drop_pct,
                    "afternoon_tail_ratio": aft_tail_ratio,
                    "delta_awake_p50_pct": d_p50_pct,
                    "delta_awake_iqr_pct": d_iqr_pct,
                    "delta_awake_amp_p50": d_amp_p50,
                },
            }

        return {
            "available": bool(hemi_out),
            "hemispheres": hemi_out,
            "window_hours": win_hrs,
        }

    @classmethod
    def has_mixed_timeline_regimes(cls, plotting_data: list) -> bool:
        """Return True when plotting_data spans both Open-Loop cDBS and aDBS."""
        seen_adbs = False
        seen_cdbs = False
        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=None
        )
        for h_inf in hemi_norm.values():
            df_h = h_inf["df"]
            u_arr = df_h["u_thr"].to_numpy(dtype=float)
            if bool(np.any(np.isfinite(u_arr))):
                modes = (
                    df_h["adap_mode_seq"].tolist()
                    if "adap_mode_seq" in df_h.columns
                    else [None] * len(df_h)
                )
                mode_ok = np.array(
                    [cls._adaptive_mode_allows_adbs(mv) for mv in modes],
                    dtype=bool,
                )
                valid_adbs = (
                    np.isfinite(u_arr)
                    & (u_arr > 0.0)
                    & (u_arr < 4294967295.0)
                    & mode_ok
                )
                seen_adbs = seen_adbs or bool(np.any(valid_adbs))
                seen_cdbs = seen_cdbs or bool(np.any(~valid_adbs))
            elif h_inf.get("hw_up"):
                seen_adbs = True
            else:
                seen_cdbs = True
        for d in plotting_data or []:
            if not isinstance(d, dict):
                continue
            for st_it in d.get("adaptive_stamp") or []:
                if isinstance(st_it, dict) and "adaptive" in st_it:
                    if bool(st_it["adaptive"]):
                        seen_adbs = True
                    else:
                        seen_cdbs = True
        return bool(seen_adbs and seen_cdbs)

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
        regime_filter: str = "all",
    ) -> dict:
        """Compute peri-event LFP trajectory aligned to logged patient events.

        Aligns chronic 10-minute `LFPTrendLogs` (`Percept LFP LSB / a.u.`,
        clinician-configured `+/- 2.5 Hz` monitor band) around patient-logged
        events (e.g., oral Levodopa intake) and compares the pre-event baseline
        window (`-10..0 min`) against the post-event effect window (`+30..+70
        min`; Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J.
        Neurol.* 2021). Preserves full-buffer pre/post LFP lookaround across
        episode zoom boundaries (`x_range` scopes only `t = 0` event markers)
        and optionally stratifies open-loop `cDBS` vs. closed-loop `aDBS`
        events.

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
            x_range (tuple | list | None): Optional `(start_dt, end_dt)` scope
                filtering `t = 0` event timestamps without truncating peri-event
                LFP lookaround bins.
            regime_filter: Stimulation regime filter (`"all"`, `"cdbs"`, or
                `"adbs"`).

        Returns:
            Dictionary with `has_events`, `event_type`, `n_events`, window
            bounds, `regime_counts`, and per-hemisphere `curve` trajectories
            (`Percept LFP LSB / a.u.` and `%` change from baseline), nadir
            latency, and paired pre/post summary statistics.
        """
        raw_reg = str(regime_filter or "all").strip().lower()
        norm_regime = raw_reg if raw_reg in ("all", "cdbs", "adbs") else "all"
        if not plotting_data or events_df is None:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}
        if isinstance(events_df, list):
            events_df = pd.DataFrame(events_df)
        if not isinstance(events_df, pd.DataFrame) or events_df.empty:
            return {"has_events": False, "hemispheres": {}, "n_events": 0}

        hemi_norm = cls._normalize_timeline_hemi_series(
            plotting_data, x_range=None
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

        max_cdbs = 0
        max_adbs = 0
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

            u_arr = df_h["u_thr"].to_numpy(dtype=float)
            amp_arr = df_h["amp"].to_numpy(dtype=float)
            mode_list = (
                df_h["adap_mode_seq"].tolist()
                if "adap_mode_seq" in df_h.columns
                else [None] * len(df_h)
            )
            hz_arr = (
                df_h["mon_hz_seq"].to_numpy(dtype=float)
                if "mon_hz_seq" in df_h.columns
                else np.full(len(df_h), np.nan, dtype=float)
            )
            mode_allows_ev_adbs = np.array(
                [cls._adaptive_mode_allows_adbs(mv) for mv in mode_list],
                dtype=bool,
            )
            is_adbs_sample = (
                np.isfinite(u_arr)
                & (u_arr > 0.0)
                & (u_arr < 4294967295.0)
                & mode_allows_ev_adbs
            )

            bin_raw = {b: [] for b in bins}
            bin_pct = {b: [] for b in bins}
            ev_pre_vals = []
            ev_post_vals = []
            ev_win_pct_changes = []
            ev_amp_deltas: list[float] = []
            observed_hz_set: set[float] = set()
            n_cdbs_all = 0
            n_adbs_all = 0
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

                ev_regime = (
                    "adbs"
                    if float(np.mean(is_adbs_sample[win_m])) >= 0.5
                    else "cdbs"
                )
                if ev_regime == "adbs":
                    n_adbs_all += 1
                else:
                    n_cdbs_all += 1
                if norm_regime != "all" and ev_regime != norm_regime:
                    continue

                n_valid_events += 1
                sub_amp = amp_arr[win_m]
                sub_hz = hz_arr[win_m]
                for hz_v in sub_hz[np.isfinite(sub_hz) & (sub_hz > 0.0)]:
                    observed_hz_set.add(round(float(hz_v), 2))
                post_m = (sub_t >= (post_lo - 5.0)) & (sub_t <= (post_hi + 5.0))
                if np.any(post_m):
                    post_val = float(np.median(sub_v[post_m]))
                    ev_pre_vals.append(base_val)
                    ev_post_vals.append(post_val)
                    ev_win_pct_changes.append(
                        float(100.0 * (post_val - base_val) / base_val)
                    )
                    amp_pre_m = base_m & np.isfinite(sub_amp) & (sub_amp >= 0.0)
                    amp_post_m = (
                        post_m & np.isfinite(sub_amp) & (sub_amp >= 0.0)
                    )
                    if np.any(amp_pre_m) and np.any(amp_post_m):
                        ev_amp_deltas.append(
                            float(
                                np.median(sub_amp[amp_post_m])
                                - np.median(sub_amp[amp_pre_m])
                            )
                        )

                for t_rel, v_rel in zip(sub_t, sub_v):
                    b_near = int(round(float(t_rel) / bin_min) * bin_min)
                    if b_near in bin_raw:
                        bin_raw[b_near].append(float(v_rel))
                        bin_pct[b_near].append(
                            float(100.0 * (v_rel - base_val) / base_val)
                        )

            max_cdbs = max(max_cdbs, n_cdbs_all)
            max_adbs = max(max_adbs, n_adbs_all)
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

            paired_amp_delta_ma = (
                round(float(np.median(ev_amp_deltas)), 2)
                if ev_amp_deltas
                else None
            )
            sorted_ev_hz = sorted(observed_hz_set)
            hemi_curves[hemi] = {
                "hemisphere": hemi,
                "n_events": n_valid_events,
                "n_cdbs_events": n_cdbs_all,
                "n_adbs_events": n_adbs_all,
                "active_regime_filter": norm_regime,
                "paired_median_amp_delta_ma": paired_amp_delta_ma,
                "mixed_sensing_bands": len(sorted_ev_hz) > 1,
                "sensing_band_hz_values": sorted_ev_hz,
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
            "active_regime_filter": norm_regime,
            "regime_counts": {"cdbs": max_cdbs, "adbs": max_adbs},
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
        """Compute empirical LFP quantiles (`P_low`, `P50`, `P_high`) from logs.

        Computes descriptive Lower (`P_low`), Upper (`P_high`), and median
        (`P50`) LFP levels in `Percept LFP LSB / a.u.` from 10-minute
        `LFPTrendLogs` across daytime waking hours (`awake_hours`, excluding
        nocturnal sleep beta drop) or full 24-hour logs, alongside static
        historical bin counts (non-causal; does not model closed-loop LFP
        feedback; Stanslaski et al., *npj Parkinsons Dis.* 2024; van Rheede
        et al., *npj Parkinsons Dis.* 2022).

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
                samples when at least 4 waking bins exist.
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
            LFP LSB / a.u.`), `monitor_freq_hz` (`Hz`), and static historical
            bin counts.
        """
        lo_p = float(np.clip(lower_pct, 5.0, 49.0))
        hi_p = float(np.clip(upper_pct, max(lo_p + 5.0, 51.0), 95.0))
        hr_lo, hr_hi = parse_awake_hours_pair(awake_hours)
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
            hw_up_h = hemi_norm[hemi]["hw_up"]
            hw_lo_h = hemi_norm[hemi]["hw_lo"]
            if parsed_ivs:
                df_h = cls._filter_df_by_intervals(df_h, parsed_ivs)
            if df_h.empty:
                continue
            if parsed_ivs:
                u_iv = df_h["u_thr"].to_numpy(dtype=float)
                l_iv = df_h["l_thr"].to_numpy(dtype=float)
                mode_iv = (
                    df_h["adap_mode_seq"].tolist()
                    if "adap_mode_seq" in df_h.columns
                    else [None] * len(u_iv)
                )
                m_ok_iv = np.asarray(
                    [cls._adaptive_mode_allows_adbs(mv) for mv in mode_iv],
                    dtype=bool,
                )
                hw_up_h, hw_lo_h, _ = cls.extract_paired_hw_thresholds(
                    np.where(m_ok_iv, u_iv, np.nan), l_iv
                )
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
            awake_m = cls._build_awake_hour_mask(hours, hr_lo, hr_hi)
            v_awake = v_all[awake_m]

            used_waking = bool(waking_only and len(v_awake) >= 4)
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
                "hardware_lower_au": round(float(hw_lo_h[-1]), 1)
                if hw_lo_h
                else None,
                "hardware_upper_au": round(float(hw_up_h[-1]), 1)
                if hw_up_h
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
