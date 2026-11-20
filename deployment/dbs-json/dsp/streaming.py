"""
In-Clinic Streaming, Pre-Flight Integrity & Artifact Denoising DSP Engine (Layer
1 — Pure DSP).

Zero UI dependencies (no streamlit, plotly, or st_aggrid imports).
"""

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, stft, welch

from core.config import classify_oscillation_band
from dsp.pats import preflight_ecg_gate, run_pats
from dsp.primitives import SignalPrimitivesMixin
from dsp.stim_artifact_remover import (
    _compute_peak_attenuation_db,
    auto_detect_stim_frequency,
    compute_aliased_stim_frequencies,
    run_parrm,
)


class StreamingProcessor(SignalPrimitivesMixin):
    """In-clinic streaming, pre-flight packet integrity, artifact denoising, and
    dose-response DSP processor.
    """

    @classmethod
    def compute_brainsense_lfp_record_id(cls, rec_obj: dict) -> str:
        """Compute a deterministic content-aware SHA-256 identity for a
        `BrainSenseLfp` record.
        """
        dt = str(rec_obj.get("FirstPacketDateTime") or "").strip()
        raw_ch = str(rec_obj.get("Channel") or "").strip()
        norm_ch = (
            str(cls.transform_channel(raw_ch)).strip().upper().replace(" ", "-")
        )
        lfp_data = rec_obj.get("LfpData")
        canonical_payload = {
            "FirstPacketDateTime": dt,
            "Channel": norm_ch,
            "SampleRateInHz": rec_obj.get("SampleRateInHz"),
            "TherapySnapshot": rec_obj.get("TherapySnapshot"),
            "LfpData": lfp_data or [],
        }
        serialized = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=True,
            default=str,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def compute_timedomain_record_id(cls, rec_obj: dict) -> str:
        """Compute a deterministic content-aware SHA-256 identity for a TD rec.

        Distinguishes raw time-domain records across passes, sessions, and
        non-identical `TimeDomainData` payloads sharing the same timestamp and
        channel label.
        """
        dt = str(rec_obj.get("FirstPacketDateTime") or "").strip()
        raw_ch = str(rec_obj.get("Channel") or "").strip()
        norm_ch = (
            str(cls.transform_channel(raw_ch)).strip().upper().replace(" ", "-")
        )
        td_raw = rec_obj.get("TimeDomainData")
        td_hash = ""
        td_len = 0
        if isinstance(td_raw, (list, tuple, np.ndarray)):
            try:
                arr = np.ascontiguousarray(
                    np.asarray(td_raw, dtype=np.float64).ravel()
                )
                td_len = int(arr.size)
                td_hash = hashlib.sha256(arr.tobytes()).hexdigest()
            except (TypeError, ValueError, OverflowError):
                td_len = len(td_raw)
                td_hash = hashlib.sha256(
                    json.dumps(list(td_raw), default=str).encode("utf-8")
                ).hexdigest()
        canonical_payload = {
            "FirstPacketDateTime": dt,
            "Channel": norm_ch,
            "Pass": str(rec_obj.get("Pass") or ""),
            "SampleRateInHz": rec_obj.get("SampleRateInHz"),
            "TicksInMses": str(rec_obj.get("TicksInMses") or ""),
            "GlobalSequences": str(rec_obj.get("GlobalSequences") or ""),
            "GlobalPacketSizes": str(rec_obj.get("GlobalPacketSizes") or ""),
            "TimeDomainLen": td_len,
            "TimeDomainSha256": td_hash,
        }
        serialized = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=True,
            default=str,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def filter_brainsense_lfp(
        cls, lfp_records, selected_records: pd.DataFrame, outlier_threshold
    ) -> list:
        """
        Filter BrainSense LFP data by matching exact `_record_id` (or fallback
        'Date Time' and 'Channel') from the selected DataFrame to `lfp_records`.
        """
        if selected_records is None or selected_records.empty:
            return []

        filtered_data = {}
        matched_rec_indices = set()
        for _, sel in selected_records.iterrows():
            sel_rec_id = str(sel.get("_record_id") or "").strip()
            sel_datetime = sel.get("Date Time")
            sel_channel = (
                str(sel.get("Channel") or "").strip().upper().replace(" ", "-")
            )
            for rec_idx, rec in enumerate(lfp_records):
                if rec_idx in matched_rec_indices:
                    continue
                if sel_rec_id:
                    if cls.compute_brainsense_lfp_record_id(rec) != sel_rec_id:
                        continue
                else:
                    if rec.get("FirstPacketDateTime") != sel_datetime:
                        continue
                    if sel_channel:
                        rec_ch = (
                            str(cls.transform_channel(rec.get("Channel", "")))
                            .strip()
                            .upper()
                            .replace(" ", "-")
                        )
                        if rec_ch != sel_channel:
                            continue
                matched_rec_indices.add(rec_idx)
                base_key = str(
                    sel_datetime or rec.get("FirstPacketDateTime") or ""
                )
                dict_key = (
                    base_key
                    if base_key not in filtered_data
                    else f"{base_key} #{len(filtered_data) + 1}"
                )
                filtered_data[dict_key] = {
                    "LfpData": rec.get("LfpData", []),
                    "SampleRateInHz": rec.get("SampleRateInHz"),
                }
                break

        plot_ready_data = cls.prepare_brainsense_lfp_plot_data(
            filtered_data, outlier_threshold=outlier_threshold
        )

        return plot_ready_data

    @staticmethod
    def _finite_scalar(val: Any) -> float | None:
        """Return finite float value (excluding bool/np.bool_), else None."""
        if not isinstance(
            val, (int, float, np.integer, np.floating)
        ) or isinstance(val, (bool, np.bool_)):
            return None
        try:
            f_val = float(val)
        except OverflowError:
            return None
        return f_val if np.isfinite(f_val) else None

    @classmethod
    def _sanitize_lfp_scalar(cls, val):
        """Mask Percept negative or 4,294,967,295 censored LFP values."""
        f_val = cls._finite_scalar(val)
        if f_val is None or f_val < 0 or f_val >= 4294967295:
            return None
        return val

    @classmethod
    def prepare_brainsense_lfp_plot_data(
        cls, filtered_lfp_dict, reset_time=True, outlier_threshold=None
    ) -> list:
        """Prepare standalone 2 Hz `BrainSenseLfp` data for plotting.

        Unwraps the Percept 15-bit (`3,276,800 ms`) hardware timer rollover,
        masks firmware censored or over-range LFP values (`< 0` or
        `>= 4,294,967,295`), and produces monotonic `TicksInSec` timestamps
        preserving dropped-packet intervals.
        """
        plot_data = []
        for key, lfp_entry in filtered_lfp_dict.items():
            if isinstance(lfp_entry, dict):
                lfp_entries = lfp_entry.get("LfpData", [])
                sample_rate = lfp_entry.get("SampleRateInHz")
            else:
                lfp_entries = lfp_entry
                sample_rate = None

            if not isinstance(lfp_entries, (list, tuple)) or not lfp_entries:
                continue

            fs_val = cls._safe_sample_rate_hz(sample_rate, default=2.0)
            step_ms = 1000.0 / fs_val
            valid_rows = [
                (idx_e, entry, cls._finite_scalar(entry.get("TicksInMs")))
                for idx_e, entry in enumerate(lfp_entries)
                if isinstance(entry, dict)
            ]
            if not valid_rows:
                continue

            first_valid = next(
                (
                    (idx_e, tk_f)
                    for idx_e, _, tk_f in valid_rows
                    if tk_f is not None
                ),
                None,
            )
            has_any_tick = first_valid is not None
            wrap_offset_ms = 0.0
            prev_raw_tick: float | None = None
            prev_unwrapped_ms: float | None = None
            indexed_entries = []
            for idx_e, entry, raw_tf in valid_rows:
                if raw_tf is not None:
                    if (
                        prev_raw_tick is not None
                        and (raw_tf - prev_raw_tick) < -1600000.0
                    ):
                        wrap_offset_ms += 3276800.0
                    prev_raw_tick = raw_tf
                    unwrapped_ms = raw_tf + wrap_offset_ms
                elif first_valid is not None:
                    if prev_unwrapped_ms is not None:
                        unwrapped_ms = prev_unwrapped_ms + step_ms
                    else:
                        first_idx, first_ms = first_valid
                        unwrapped_ms = first_ms - (first_idx - idx_e) * step_ms
                else:
                    unwrapped_ms = idx_e * step_ms
                prev_unwrapped_ms = unwrapped_ms
                indexed_entries.append((unwrapped_ms, idx_e, entry))

            indexed_entries.sort(key=lambda item: (item[0], item[1]))
            base_ms = indexed_entries[0][0] if reset_time else 0.0
            tick_secs_raw = (
                [(u_ms - base_ms) / 1000.0 for u_ms, _, _ in indexed_entries]
                if has_any_tick
                else []
            )
            use_tick_secs = has_any_tick and all(
                np.isfinite(ts) for ts in tick_secs_raw
            )
            ordered_entries = (
                indexed_entries
                if use_tick_secs
                else [(0.0, idx_e, entry) for idx_e, entry, _ in valid_rows]
            )

            seq_list = []
            ticks_list = []
            right_lfp_list = []
            right_ma_list = []
            left_lfp_list = []
            left_ma_list = []

            for pos_i, (_, idx_e, entry) in enumerate(ordered_entries):
                seq_list.append(entry.get("Seq"))
                ticks_list.append(
                    tick_secs_raw[pos_i] if use_tick_secs else (idx_e / fs_val)
                )
                raw_r = entry.get("Right")
                raw_l = entry.get("Left")
                right = raw_r if isinstance(raw_r, dict) else {}
                left = raw_l if isinstance(raw_l, dict) else {}
                right_lfp_list.append(
                    cls._sanitize_lfp_scalar(right.get("LFP"))
                )
                right_ma_list.append(cls._finite_scalar(right.get("mA")))
                left_lfp_list.append(cls._sanitize_lfp_scalar(left.get("LFP")))
                left_ma_list.append(cls._finite_scalar(left.get("mA")))

            if outlier_threshold is not None:
                left_lfp_list = cls.remove_outliers(
                    left_lfp_list, outlier_threshold
                )
                right_lfp_list = cls.remove_outliers(
                    right_lfp_list, outlier_threshold
                )

            plot_data.append(
                {
                    "key": key,
                    "SampleRateInHz": fs_val,
                    "Seq": seq_list,
                    "TicksInSec": ticks_list,
                    "Right_LFP": right_lfp_list,
                    "Right_mA": right_ma_list,
                    "Left_LFP": left_lfp_list,
                    "Left_mA": left_ma_list,
                }
            )
        return plot_data

    @staticmethod
    def _parse_csv_ints(val) -> list:
        """Parse comma-separated integer strings (with optional brackets) or
        lists into a list of ints.
        """
        if not val:
            return []
        if isinstance(val, (list, tuple)):
            out = []
            for x in val:
                try:
                    out.append(int(x))
                except (ValueError, TypeError, OverflowError):
                    pass
            return out
        s = str(val).strip().lstrip("[").rstrip("]")
        if not s:
            return []
        out = []
        for x in s.split(","):
            xs = x.strip()
            if xs and (
                xs.isdigit() or (xs.startswith("-") and xs[1:].isdigit())
            ):
                out.append(int(xs))
        return out

    @staticmethod
    def find_paired_brainsense_lfp_record(
        td_rec: dict, lfp_records: list
    ) -> dict:
        """
        Find the paired BrainSenseLfp record for a BrainSenseTimeDomain
        recording.
        Per Medtronic Percept specification, BrainSenseLfp starts at packet #4
        (0.4-1.0s
        after BrainSenseTimeDomain packet #0), so FirstPacketDateTime matches
        within 0 to +3s.
        """
        if (
            not isinstance(td_rec, dict)
            or not isinstance(lfp_records, list)
            or not lfp_records
        ):
            return {}
        dt_str = td_rec.get("FirstPacketDateTime")
        if not dt_str:
            return {}
        td_ch = str(td_rec.get("Channel", "")).strip()

        # 1. Exact timestamp match
        for lrec in lfp_records:
            if not isinstance(lrec, dict):
                continue
            if lrec.get("FirstPacketDateTime") == dt_str:
                lch = str(lrec.get("Channel", ""))
                if not td_ch or not lch or (td_ch in lch.split(",")):
                    return lrec

        # 2. Within +/- 3 seconds match (interleaved packet #4 offset)
        try:
            td_dt = datetime.fromisoformat(str(dt_str).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return {}

        best_rec = {}
        best_diff = 4.0
        for lrec in lfp_records:
            if not isinstance(lrec, dict):
                continue
            ldt_str = lrec.get("FirstPacketDateTime")
            if not ldt_str:
                continue
            lch = str(lrec.get("Channel", ""))
            if td_ch and lch and (td_ch not in lch.split(",")):
                continue
            try:
                ldt = datetime.fromisoformat(
                    str(ldt_str).replace("Z", "+00:00")
                )
                diff = abs((ldt - td_dt).total_seconds())
                if diff <= 3.0 and diff < best_diff:
                    best_diff = diff
                    best_rec = lrec
            except (ValueError, TypeError):
                continue
        return best_rec

    _OFF_STIM_MODALITIES = frozenset(
        {
            "IndefiniteStreaming",
            "Indefinite Streaming",
            "LfpMontageTimeDomain",
            "LFPMontage",
            "BrainSense Survey",
        }
    )

    @classmethod
    def _annotate_snapshot_with_lfp_ma(
        cls, snap: dict | None, lfp_rec: dict | None
    ) -> dict:
        """Attach packet-level mA summary from LfpData without mutating JSON."""
        base_snap = dict(snap) if isinstance(snap, dict) else {}
        if not isinstance(lfp_rec, dict):
            return base_snap
        lfp_data = lfp_rec.get("LfpData")
        if not isinstance(lfp_data, list) or not lfp_data:
            return base_snap
        ma_samples: list[float] = []
        for pt in lfp_data:
            if not isinstance(pt, dict):
                continue
            for side in ("Left", "Right"):
                s_obj = pt.get(side)
                if not isinstance(s_obj, dict):
                    continue
                raw_ma = (
                    s_obj.get("mA")
                    if "mA" in s_obj
                    else (
                        s_obj.get("MilliAmps")
                        if "MilliAmps" in s_obj
                        else s_obj.get("AmplitudeInMilliAmps")
                    )
                )
                ma_f = cls._finite_scalar(raw_ma)
                if ma_f is not None:
                    ma_samples.append(ma_f)
        if ma_samples:
            base_snap["_has_lfp_ma_samples"] = True
            base_snap["_observed_max_ma"] = float(max(ma_samples))
        return base_snap

    @classmethod
    def resolve_recording_therapy_snapshot(
        cls,
        rec: dict,
        raw_json: dict = None,
        lfp_records: list = None,
        modality: str | None = None,
    ) -> dict:
        """
        Resolve TherapySnapshot for a recording, linking paired BrainSenseLfp
        when
        BrainSenseTimeDomain omits TherapySnapshot directly.
        """
        if not isinstance(rec, dict):
            return {}
        direct_snap = rec.get("TherapySnapshot")
        if str(modality or "").strip() in cls._OFF_STIM_MODALITIES:
            return (
                dict(direct_snap)
                if isinstance(direct_snap, dict) and direct_snap
                else {}
            )
        if lfp_records is None and isinstance(raw_json, dict):
            lfp_records = raw_json.get("BrainSenseLfp", [])
        paired: dict = {}
        if isinstance(lfp_records, list) and lfp_records:
            rec_sids = {
                str(s) for s in (rec.get("_source_session_ids") or []) if str(s)
            }
            rec_srcs = {
                str(s) for s in (rec.get("_source_files") or []) if str(s)
            }
            if rec_sids:
                pool = [
                    it
                    for it in lfp_records
                    if isinstance(it, dict)
                    and (
                        not it.get("_source_session_ids")
                        or bool(
                            {
                                str(s)
                                for s in (it.get("_source_session_ids") or [])
                            }
                            & rec_sids
                        )
                    )
                ]
            elif rec_srcs:
                pool = [
                    it
                    for it in lfp_records
                    if isinstance(it, dict)
                    and (
                        not it.get("_source_files")
                        or bool(
                            {str(s) for s in (it.get("_source_files") or [])}
                            & rec_srcs
                        )
                    )
                ]
            else:
                pool = lfp_records
            if pool:
                paired = cls.find_paired_brainsense_lfp_record(rec, pool)
        if isinstance(direct_snap, dict) and direct_snap:
            return cls._annotate_snapshot_with_lfp_ma(
                direct_snap, paired or rec
            )
        if isinstance(paired, dict) and paired:
            paired_snap = paired.get("TherapySnapshot")
            return cls._annotate_snapshot_with_lfp_ma(
                paired_snap if isinstance(paired_snap, dict) else {}, paired
            )
        return cls._annotate_snapshot_with_lfp_ma({}, rec)

    @classmethod
    def resolve_recording_hpf_hz(
        cls, rec: dict, raw_json: dict = None, lfp_records: list = None
    ) -> str:
        """
        Resolve the on-chip hardware High-Pass Filter (HighPassFilterInHertz,
        e.g. '1 Hz' or '10 Hz')
        for a recording:
          1. Direct or paired BrainSenseLfp
             TherapySnapshot.HighPassFilterInHertz
          2. GroupHistory session matching FirstPacketDateTime ->
             GroupSettings.HighPassFilterInHertz
          3. Root Groups.Final / Groups.Initial ->
             GroupSettings.HighPassFilterInHertz
        """

        def _fmt_hpf(val):
            if val is None or isinstance(val, bool) or val == "":
                return None
            try:
                fval = float(val)
                if not np.isfinite(fval):
                    return None
                return (
                    f"{int(fval)} Hz" if fval.is_integer() else f"{fval:g} Hz"
                )
            except (ValueError, TypeError, OverflowError):
                sval = str(val).strip()
                if not sval:
                    return None
                return f"{sval} Hz" if "hz" not in sval.lower() else sval

        def _parse_iso_utc(raw_str) -> datetime | None:
            if not raw_str:
                return None
            try:
                dt_obj = datetime.fromisoformat(
                    str(raw_str).strip().replace("Z", "+00:00")
                )
                if dt_obj.tzinfo is None:
                    return dt_obj.replace(tzinfo=timezone.utc)
                return dt_obj.astimezone(timezone.utc)
            except (ValueError, TypeError):
                return None

        def _hpf_from_groups_list(glist) -> str | None:
            if not isinstance(glist, list):
                return None
            for g in sorted(
                glist,
                key=lambda x: (
                    not bool(x.get("ActiveGroup"))
                    if isinstance(x, dict)
                    else True
                ),
            ):
                if isinstance(g, dict):
                    gs = g.get("GroupSettings", {})
                    if isinstance(gs, dict):
                        fmt = _fmt_hpf(gs.get("HighPassFilterInHertz"))
                        if fmt:
                            return fmt
            return None

        def _hpf_from_groups_root(groups_root) -> str | None:
            if not isinstance(groups_root, dict):
                return None
            for section in ("Final", "Initial"):
                fmt = _hpf_from_groups_list(groups_root.get(section, []))
                if fmt:
                    return fmt
            return None

        def _hpf_from_group_history(
            gh, rec_dt: datetime | None, max_diff_sec: float | None = None
        ) -> str | None:
            if not isinstance(gh, list) or not gh:
                return None
            best_groups = None
            best_diff = float("inf")
            undated_groups = None
            for sess in gh:
                if not isinstance(sess, dict):
                    continue
                s_str = sess.get("SessionDate") or sess.get("DateTime")
                s_dt = _parse_iso_utc(s_str)
                if rec_dt is not None and s_dt is not None:
                    diff = abs((s_dt - rec_dt).total_seconds())
                    if (
                        max_diff_sec is None or diff <= max_diff_sec
                    ) and diff < best_diff:
                        best_diff = diff
                        best_groups = sess.get("Groups", [])
                elif rec_dt is None and undated_groups is None:
                    undated_groups = sess.get("Groups", [])
            chosen_groups = (
                best_groups if best_groups is not None else undated_groups
            )
            return _hpf_from_groups_list(chosen_groups)

        snap = cls.resolve_recording_therapy_snapshot(
            rec, raw_json=raw_json, lfp_records=lfp_records
        )
        fmt_snap = _fmt_hpf(snap.get("HighPassFilterInHertz"))
        if fmt_snap:
            return fmt_snap

        if isinstance(raw_json, dict) and raw_json:
            dt_str = (
                rec.get("FirstPacketDateTime")
                if isinstance(rec, dict)
                else None
            )
            rec_dt = _parse_iso_utc(dt_str)

            # 1. Provenance-scoped lookup across merged multi-visit exports so a
            #    recording never inherits another visit's GroupHistory/Groups.
            resolved_source_groups = False
            if isinstance(rec, dict):
                sg_by_id = raw_json.get("_session_groups_by_id")
                st_by_id = raw_json.get("_session_therapy_by_id")
                for sid in rec.get("_source_session_ids") or []:
                    s_key = str(sid or "").strip()
                    if not s_key:
                        continue
                    if isinstance(sg_by_id, dict) and isinstance(
                        sg_by_id.get(s_key), dict
                    ):
                        resolved_source_groups = True
                        sg_entry = sg_by_id[s_key]
                        fmt_gh = _hpf_from_group_history(
                            sg_entry.get("GroupHistory", []),
                            rec_dt,
                            max_diff_sec=14.0 * 86400.0,
                        )
                        if fmt_gh:
                            return fmt_gh
                        fmt_gr = _hpf_from_groups_root(
                            sg_entry.get("Groups", {})
                        )
                        if fmt_gr:
                            return fmt_gr
                    elif isinstance(st_by_id, dict) and isinstance(
                        st_by_id.get(s_key), dict
                    ):
                        fmt_st = _hpf_from_groups_root(
                            st_by_id[s_key].get("Groups", {})
                        )
                        if fmt_st:
                            return fmt_st

            if not resolved_source_groups:
                # 2. Check GroupHistory nearest to rec_dt (bounded to 14 days
                #    when rec_dt is known so cross-visit merges cannot leak).
                fmt_gh_root = _hpf_from_group_history(
                    raw_json.get("GroupHistory", []),
                    rec_dt,
                    max_diff_sec=14.0 * 86400.0,
                )
                if fmt_gh_root:
                    return fmt_gh_root

                # 3. Fallback to Groups.Final / Groups.Initial
                fmt_gr_root = _hpf_from_groups_root(raw_json.get("Groups", {}))
                if fmt_gr_root:
                    return fmt_gr_root

        return "N/A"

    @classmethod
    def extract_paired_brainsense_lfp_for_channel(
        cls,
        rec: dict,
        raw_json: dict = None,
        lfp_records: list = None,
        ch_key: str = "",
    ) -> dict:
        """Extract and clock-align the paired 2 Hz `BrainSenseLfp` trace.

        Aligns on-chip LFP band power (`Percept LFP LSB / a.u.`), stimulation
        amplitude (`mA`), and configured Upper/Lower aDBS thresholds (`LSB /
        a.u.`) via hardware `TicksInMs` interpolation to a single `250 Hz µV`
        `BrainSenseTimeDomain` channel recording (Stanslaski et al., *npj
        Parkinsons Dis.* 2024).

        Args:
            rec: Raw or parsed `250 Hz µV` `BrainSenseTimeDomain` record dict.
            raw_json: Optional root Percept session JSON dictionary.
            lfp_records: Optional pre-extracted list of `BrainSenseLfp` dicts;
                defaults to `raw_json["BrainSenseLfp"]` when omitted.
            ch_key: Optional target bipolar channel identifier (e.g. `"0-3"`).

        Returns:
            Dictionary containing aligned `2 Hz` `points` (`sample_idx`,
            `t_sec`, `lfp` in `Percept LFP LSB / a.u.`, `ma` in `mA`),
            `sample_rate_hz` (`Hz`), FFT bin metadata (`Hz`), and configured
            aDBS thresholds (`Percept LFP LSB / a.u.`), or `{}` if unpaired.
        """
        if not isinstance(rec, dict):
            return {}
        if lfp_records is None and isinstance(raw_json, dict):
            lfp_records = raw_json.get("BrainSenseLfp", [])
        if not isinstance(lfp_records, list) or not lfp_records:
            return {}

        paired = cls.find_paired_brainsense_lfp_record(rec, lfp_records)
        if not isinstance(paired, dict) or not paired:
            return {}
        lfp_data = paired.get("LfpData")
        if not isinstance(lfp_data, list) or not lfp_data:
            return {}

        ch_upper = str(rec.get("Channel", "")).upper()
        if "Left" in str(ch_key) or "LEFT" in ch_upper:
            side = "Left"
        elif "Right" in str(ch_key) or "RIGHT" in ch_upper:
            side = "Right"
        else:
            first_entry = lfp_data[0] if isinstance(lfp_data[0], dict) else {}
            side = (
                "Left"
                if "Left" in first_entry
                else ("Right" if "Right" in first_entry else "")
            )
        if not side:
            return {}

        raw_snap = paired.get("TherapySnapshot")
        snap: dict[str, Any] = raw_snap if isinstance(raw_snap, dict) else {}
        raw_side_snap = snap.get(side)
        side_snap: dict[str, Any] = (
            raw_side_snap if isinstance(raw_side_snap, dict) else {}
        )
        freq_hz = side_snap.get("FrequencyInHertz")
        upper_thresh = side_snap.get("UpperLfpThreshold")
        lower_thresh = side_snap.get("LowerLfpThreshold")
        rate_hz = side_snap.get("RateInHertz") or side_snap.get("RateInHz")
        pulse_us = side_snap.get("PulseWidthInMicroSecond")
        adaptive_mode = str(side_snap.get("StreamingAdaptiveMode") or "")
        adaptive_status = str(
            side_snap.get("AdaptiveTherapyStatus")
            or snap.get("AdaptiveTherapyStatus")
            or ""
        )
        avg_dur_f = cls._finite_scalar(
            side_snap.get("AveragingDurationInMilliSeconds")
        )
        avg_duration_ms = (
            avg_dur_f if avg_dur_f is not None and avg_dur_f > 0.0 else None
        )

        # Per Medtronic Percept White Paper (Table 1, pp. 13-14):
        # - Dual Threshold & Single Threshold Inverse use a 256-point FFT at 250
        #   Hz (Δf = 0.98 Hz, ~5 bins = ±2.5 Hz)
        # - Single Threshold uses a 64-point FFT at 250 Hz (Δf = 3.91 Hz, wider
        #   frequency bin set)
        mode_up = adaptive_mode.upper()
        if ("SINGLE_THRESHOLD" in mode_up and "INVERSE" not in mode_up) or (
            avg_duration_ms in (100.0, 1000.0)
        ):
            fft_size = 64
            fft_bin_hz = round(250.0 / 64.0, 2)
            foi_half_bw_hz = 3.91
            threshold_mode_label = "Single Threshold (64-pt FFT · Δf 3.91 Hz)"
        elif "INVERSE" in mode_up:
            fft_size = 256
            fft_bin_hz = round(250.0 / 256.0, 2)
            foi_half_bw_hz = 2.5
            threshold_mode_label = (
                "Single Threshold Inverse (256-pt FFT · Δf 0.98 Hz)"
            )
        elif "DUAL" in mode_up:
            fft_size = 256
            fft_bin_hz = round(250.0 / 256.0, 2)
            foi_half_bw_hz = 2.5
            threshold_mode_label = "Dual Threshold (256-pt FFT · Δf 0.98 Hz)"
        else:
            fft_size = 256
            fft_bin_hz = round(250.0 / 256.0, 2)
            foi_half_bw_hz = 2.5
            threshold_mode_label = (
                "Sensing / Dual Threshold (256-pt FFT · Δf 0.98 Hz)"
            )

        td_raw = rec.get("TimeDomainData")
        td_arr = td_raw if isinstance(td_raw, (list, tuple, np.ndarray)) else []
        n_td = len(td_arr)
        fs = cls._safe_sample_rate_hz(rec.get("SampleRateInHz"), default=250.0)
        lfp_fs = cls._safe_sample_rate_hz(
            paired.get("SampleRateInHz"), default=2.0
        )

        td_ticks = cls._parse_csv_ints(rec.get("TicksInMses", ""))
        td_psizes = cls._parse_csv_ints(rec.get("GlobalPacketSizes", ""))
        use_tick_interp = bool(
            td_ticks
            and td_psizes
            and len(td_ticks) == len(td_psizes)
            and n_td > 0
        )
        ref_ticks = np.empty(0, dtype=float)
        ref_samples = np.empty(0, dtype=float)
        if use_tick_interp:
            # Build cumulative packet start sample indices corresponding to
            # td_ticks
            pkt_starts = [0]
            running_s = 0
            for ps in td_psizes[:-1]:
                running_s += int(ps)
                pkt_starts.append(running_s)
            try:
                end_tick = (
                    float(td_ticks[-1]) + (float(td_psizes[-1]) / fs) * 1000.0
                )
                ref_ticks = np.asarray(
                    [float(t) for t in td_ticks] + [end_tick], dtype=float
                )
                ref_samples = np.asarray(
                    [float(s) for s in pkt_starts] + [float(n_td)], dtype=float
                )
            except OverflowError:
                use_tick_interp = False
            # Ensure finite and non-decreasing for np.interp
            if use_tick_interp and (
                not np.all(np.isfinite(ref_ticks))
                or np.any(np.diff(ref_ticks) < 0)
            ):
                use_tick_interp = False

        # Unwrap 15-bit hardware timer rollover (3,276,800 ms = 32,768 * 100 ms)
        # between BrainSenseTimeDomain
        # and BrainSenseLfp when TD TicksInMses crosses 3,276,800 ms while
        # LfpData.TicksInMs wraps modulo 3,276,800 ms
        lfp_tick_wrap_offset = 0.0
        if use_tick_interp:
            first_lfp_tick = next(
                (
                    tk_f
                    for e in lfp_data
                    if isinstance(e, dict)
                    for tk_f in (cls._finite_scalar(e.get("TicksInMs")),)
                    if tk_f is not None
                ),
                None,
            )
            if first_lfp_tick is not None:
                diff_ms = ref_ticks[0] - first_lfp_tick
                if not np.isfinite(diff_ms):
                    use_tick_interp = False
                elif abs(diff_ms) > 10000.0:
                    cand_wrap = round(diff_ms / 3276800.0) * 3276800.0
                    if (
                        abs((first_lfp_tick + cand_wrap) - ref_ticks[0])
                        <= 5000.0
                    ):
                        lfp_tick_wrap_offset = cand_wrap
                    else:
                        lfp_tick_wrap_offset = diff_ms + (3.0 / lfp_fs) * 1000.0

        points = []
        overrange_count = 0
        prev_raw_tick_ms: float | None = None
        prev_side_unwrapped_ms: float | None = None
        expected_lfp_ms = round(1000.0 / lfp_fs)

        for idx_pt, entry in enumerate(lfp_data):
            if not isinstance(entry, dict):
                continue
            tick_ms = cls._finite_scalar(entry.get("TicksInMs"))
            if tick_ms is not None:
                if (
                    prev_raw_tick_ms is not None
                    and (tick_ms - prev_raw_tick_ms) < -1600000.0
                ):
                    lfp_tick_wrap_offset += 3276800.0
                prev_raw_tick_ms = tick_ms

            side_d = entry.get(side)
            if not isinstance(side_d, dict):
                continue
            lfp_raw = side_d.get("LFP")
            ma_raw = side_d.get("mA")
            if lfp_raw is None and ma_raw is None:
                continue

            lfp_clean = None
            lfp_f = cls._finite_scalar(lfp_raw)
            if lfp_f is not None:
                if lfp_f < 0 or lfp_f >= 4294967295:
                    overrange_count += 1
                    lfp_clean = None
                else:
                    lfp_clean = lfp_f
            ma_val = cls._finite_scalar(ma_raw)

            gap_before = False
            t_m = 0.0
            if tick_ms is not None:
                t_m = tick_ms + lfp_tick_wrap_offset
                if prev_side_unwrapped_ms is not None and (
                    t_m - prev_side_unwrapped_ms
                ) > max(1100.0, expected_lfp_ms * 2.2):
                    gap_before = True
                prev_side_unwrapped_ms = t_m

            if use_tick_interp and tick_ms is not None:
                if t_m <= ref_ticks[0]:
                    s_idx = max(0.0, (t_m - ref_ticks[0]) * (fs / 1000.0))
                elif t_m >= ref_ticks[-1]:
                    s_idx = min(
                        float(n_td),
                        ref_samples[-1] + (t_m - ref_ticks[-1]) * (fs / 1000.0),
                    )
                else:
                    s_idx = float(np.interp(t_m, ref_ticks, ref_samples))
            else:
                s_idx = min(float(n_td), float(idx_pt) * (fs / lfp_fs))

            points.append(
                {
                    "sample_idx": round(float(s_idx), 3),
                    "t_sec": round(float(s_idx / fs), 4)
                    if n_td > 0
                    else round(float(idx_pt) / lfp_fs, 4),
                    "tick_ms": int(tick_ms) if tick_ms is not None else None,
                    "lfp": lfp_clean,
                    "ma": ma_val,
                    "gap_before": bool(gap_before),
                }
            )

        if not points:
            return {}

        status_tok = adaptive_status.rsplit(".", maxsplit=1)[-1].upper()
        mode_tok = adaptive_mode.rsplit(".", maxsplit=1)[-1].upper()
        lo_lim_f = cls._finite_scalar(side_snap.get("LowerLimitInMilliAmps"))
        hi_lim_f = cls._finite_scalar(side_snap.get("UpperLimitInMilliAmps"))
        up_th_f = cls._finite_scalar(upper_thresh)
        lo_th_f = cls._finite_scalar(lower_thresh)
        thresh_unconfigured = bool(
            status_tok in ("NOT_CONFIGURED", "DISABLED", "OFF")
            or mode_tok in ("PASSIVE", "DISABLED", "OFF")
            or (
                lo_lim_f is not None
                and hi_lim_f is not None
                and abs(hi_lim_f - lo_lim_f) < 1e-6
            )
            or (
                not mode_tok
                and not status_tok
                and up_th_f is not None
                and lo_th_f is not None
                and abs(up_th_f - 30.0) < 1e-6
                and abs(lo_th_f - 20.0) < 1e-6
            )
        )
        valid_up = (
            up_th_f
            if not thresh_unconfigured
            and up_th_f is not None
            and 0.0 < up_th_f < 4294967295.0
            else None
        )
        valid_lo = (
            lo_th_f
            if not thresh_unconfigured
            and lo_th_f is not None
            and 0.0 < lo_th_f < 4294967295.0
            else None
        )
        return {
            "has_data": True,
            "side": side,
            "freq_hz": cls._finite_scalar(freq_hz),
            "upper_thresh": valid_up,
            "lower_thresh": valid_lo,
            "rate_hz": cls._finite_scalar(rate_hz),
            "pulse_us": cls._finite_scalar(pulse_us),
            "overrange_count": int(overrange_count),
            "sample_rate_hz": float(lfp_fs),
            "fft_size": int(fft_size),
            "fft_bin_hz": float(fft_bin_hz),
            "foi_half_bw_hz": float(foi_half_bw_hz),
            "threshold_mode": adaptive_mode,
            "threshold_mode_label": threshold_mode_label,
            "adaptive_status": adaptive_status,
            "avg_duration_ms": avg_duration_ms,
            "first_packet_dt": paired.get("FirstPacketDateTime"),
            "points": points,
        }

    @classmethod
    def audit_timedomain_record_integrity(
        cls, rec: dict, modality: str = "BrainSenseTimeDomain"
    ) -> dict:
        """
        Audit packet completeness, sample consistency, stimulation-switch
        blanking gaps (~6-7s),
        and hardware SQC artifact flags for a single time-domain recording dict.
        """
        if not isinstance(rec, dict):
            return {
                "is_complete": True,
                "status_badge": "100% Complete",
                "total_samples": 0,
                "expected_samples": 0,
                "sample_mismatch": False,
                "n_packets": 0,
                "missing_packets": 0,
                "missing_duration_s": 0.0,
                "stim_switch_gaps": [],
                "packet_drop_gaps": [],
                "sqc_artifact": False,
                "has_ticks": False,
            }

        td_val = rec.get("TimeDomainData")
        td = td_val if isinstance(td_val, (list, tuple, np.ndarray)) else []
        total_samples = len(td)
        fs = cls._safe_sample_rate_hz(rec.get("SampleRateInHz"), default=250.0)

        def _valid_int_vec(raw_vec: list[int]) -> list[int]:
            return (
                raw_vec
                if all(
                    (v_f := cls._finite_scalar(v)) is not None
                    and abs(v_f) <= 1e15
                    for v in raw_vec
                )
                else []
            )

        seqs = _valid_int_vec(
            cls._parse_csv_ints(rec.get("GlobalSequences", ""))
        )
        psizes = _valid_int_vec(
            cls._parse_csv_ints(rec.get("GlobalPacketSizes", ""))
        )
        ticks = _valid_int_vec(cls._parse_csv_ints(rec.get("TicksInMses", "")))

        art_status = str(rec.get("ArtifactStatus", "") or "")
        sqc_artifact = "SQC_ARTIFACT_PRESENT" in art_status.upper()

        n_packets = len(psizes) if psizes else len(seqs)
        expected_samples = sum(psizes) if psizes else total_samples
        diff_samples = total_samples - expected_samples
        has_ticks = bool(ticks and len(ticks) >= 2)

        # Survey/Calibration recordings without TicksInMses routinely include 1
        # pre-buffer packet (37, 38, 62, 63 samples)
        if has_ticks:
            sample_mismatch = bool(psizes and diff_samples != 0)
        else:
            sample_mismatch = bool(
                psizes and diff_samples not in (0, 37, 38, 62, 63)
            )

        cum_samples = np.cumsum(psizes).tolist() if psizes else []
        stim_switch_gaps = []
        packet_drop_gaps = []
        missing_packets = 0
        missing_duration_s = 0.0

        is_interleaved_bstd = modality in (
            "BrainSenseTimeDomain",
            "BrainSense Streaming",
        ) or (
            has_ticks
            and len(seqs) >= 5
            and (seqs[4] - seqs[3] == 2 if len(seqs) > 4 else False)
        )

        if has_ticks and is_interleaved_bstd:
            # BrainSenseTimeDomain: GlobalSequences increments by +1
            # (consecutive TD packets) or +2
            # (when a 2 Hz BrainSenseLfp packet is interleaved between TD
            # packets).
            # Combine GlobalSequences (d_seq > 2) and TicksInMses (dt_ms vs
            # expected_ms from GlobalPacketSizes)
            # so even 1-2 dropped 200 ms packets (e.g. dt_ms = 400-600 ms, d_seq
            # >= 3) are detected accurately.
            t0_ms = ticks[0]
            has_seqs_bstd = len(seqs) == len(ticks) and len(seqs) >= 2
            rollover_bstd = (
                (65536 if max(seqs) > 255 else 256) if has_seqs_bstd else 256
            )
            for i in range(len(ticks) - 1):
                dt_ms = ticks[i + 1] - ticks[i]
                next_psize = (
                    psizes[i + 1]
                    if (i + 1) < len(psizes)
                    else (psizes[i] if i < len(psizes) else 62)
                )
                expected_ms = round((next_psize / fs) * 1000.0)
                if expected_ms <= 0:
                    expected_ms = 250.0
                jitter_bound_ms = max(600.0, expected_ms * 2.2)
                d_seq = (
                    ((seqs[i + 1] - seqs[i]) % rollover_bstd)
                    if has_seqs_bstd
                    else 1
                )
                seq_confirmed_drop = (
                    has_seqs_bstd
                    and (d_seq > 2)
                    and (dt_ms >= expected_ms * 1.75)
                )

                if dt_ms > jitter_bound_ms or seq_confirmed_drop:
                    missing_ms = max(0.0, float(dt_ms - expected_ms))
                    sample_idx = (
                        int(cum_samples[i])
                        if i < len(cum_samples)
                        else int(round(((ticks[i] - t0_ms) / 1000.0) * fs))
                    )
                    cur_psize = psizes[i] if i < len(psizes) else 62
                    t_sec = sample_idx / fs
                    t_hw_sec = float(ticks[i] - t0_ms) / 1000.0 + (
                        cur_psize / fs
                    )

                    if 5000.0 <= dt_ms <= 8500.0:
                        stim_switch_gaps.append(
                            {
                                "packet_idx": i,
                                "sample_idx": sample_idx,
                                "time_s": round(t_sec, 3),
                                "hw_time_s": round(t_hw_sec, 3),
                                "gap_ms": float(dt_ms),
                                "missing_ms": float(missing_ms),
                                "d_seq": int(d_seq),
                            }
                        )
                    else:
                        n_miss = max(
                            1, int(round(missing_ms / max(expected_ms, 100.0)))
                        )
                        packet_drop_gaps.append(
                            {
                                "packet_idx": i,
                                "sample_idx": sample_idx,
                                "time_s": round(t_sec, 3),
                                "hw_time_s": round(t_hw_sec, 3),
                                "gap_ms": float(dt_ms),
                                "missing_ms": float(missing_ms),
                                "missing_packets": n_miss,
                                "d_seq": int(d_seq),
                            }
                        )
                        missing_packets += n_miss
                        missing_duration_s += missing_ms / 1000.0
        elif len(seqs) >= 2:
            # IndefiniteStreaming, LfpMontageTimeDomain, CalibrationTests,
            # SenseChannelTests:
            # GlobalSequences is strictly sequential modulo rollover (256 on PC,
            # 65536 on RC).
            # In IndefiniteStreaming, each 250 ms tick is transmitted as a pair
            # of sub-packets
            # (e.g. 38 samples + 24/25 samples = 62/63 samples) sharing the
            # exact same TicksInMses timestamp
            # (perceive.m lines 1205-1218: unique(TicksInS) &
            # sum(GlobalPacketSizes) per unique tick).
            rollover = 65536 if max(seqs) > 255 else 256
            avg_psize = float(np.mean(psizes)) if psizes else 62.5
            is_paired_subpackets = bool(
                has_ticks
                and len(ticks) == len(seqs)
                and any(ticks[k] == ticks[k + 1] for k in range(len(ticks) - 1))
            )
            if is_paired_subpackets and len(psizes) == len(seqs):
                even_sizes = [
                    psizes[k] for k in range(len(seqs)) if seqs[k] % 2 == 0
                ]
                odd_sizes = [
                    psizes[k] for k in range(len(seqs)) if seqs[k] % 2 == 1
                ]
                even_psize = (
                    float(np.median(even_sizes)) if even_sizes else avg_psize
                )
                odd_psize = (
                    float(np.median(odd_sizes)) if odd_sizes else avg_psize
                )
            else:
                even_psize = avg_psize
                odd_psize = avg_psize

            for i in range(len(seqs) - 1):
                d_seq = (seqs[i + 1] - seqs[i]) % rollover
                dt_ms = (
                    (ticks[i + 1] - ticks[i])
                    if (has_ticks and i + 1 < len(ticks))
                    else 0
                )
                if d_seq > 1 or dt_ms > 600:
                    if d_seq > 1:
                        dropped_seqs = [
                            (seqs[i] + m) % rollover for m in range(1, d_seq)
                        ]
                        n_miss = len(dropped_seqs)
                        miss_samples = sum(
                            (even_psize if (s_m % 2 == 0) else odd_psize)
                            for s_m in dropped_seqs
                        )
                        missing_ms = (miss_samples / fs) * 1000.0
                    else:
                        n_miss = max(1, int(round((dt_ms - 250.0) / 125.0)))
                        missing_ms = max(
                            float(dt_ms - 250.0),
                            (n_miss * avg_psize / fs) * 1000.0,
                        )
                    sample_idx = (
                        int(cum_samples[i])
                        if i < len(cum_samples)
                        else int(round((i + 1) * avg_psize))
                    )
                    t_sec = sample_idx / fs
                    packet_drop_gaps.append(
                        {
                            "packet_idx": i,
                            "sample_idx": sample_idx,
                            "time_s": round(t_sec, 3),
                            "hw_time_s": round(t_sec, 3),
                            "gap_ms": float(dt_ms if dt_ms > 0 else missing_ms),
                            "missing_ms": float(missing_ms),
                            "missing_packets": int(n_miss),
                        }
                    )
                    missing_packets += int(n_miss)
                    missing_duration_s += missing_ms / 1000.0

        # Build concise human-readable status badge for AgGrid
        badge_parts = []
        if stim_switch_gaps:
            tot_stim_s = sum(g["missing_ms"] for g in stim_switch_gaps) / 1000.0
            badge_parts.append(f"Stim-Switch Gap ({tot_stim_s:.1f}s)")
        if missing_packets > 0:
            badge_parts.append(
                f"{missing_packets} pkt drop ({missing_duration_s:.2f}s)"
            )
        if sample_mismatch:
            miss_sec = abs(diff_samples) / fs if fs > 0 else 0.0
            if diff_samples < 0:
                badge_parts.append(
                    f"Packet Header Truncation ({diff_samples:+d} samples · "
                    f"{miss_sec:.2f}s)"
                )
            else:
                badge_parts.append(
                    f"Extra Payload Samples ({diff_samples:+d} samples · "
                    f"{miss_sec:.2f}s)"
                )
        if sqc_artifact:
            badge_parts.append("SQC Artifact Flagged")

        is_complete = len(badge_parts) == 0
        status_badge = (
            "100% Complete" if is_complete else " | ".join(badge_parts)
        )

        return {
            "is_complete": is_complete,
            "status_badge": status_badge,
            "total_samples": total_samples,
            "expected_samples": expected_samples,
            "sample_mismatch": sample_mismatch,
            "n_packets": n_packets,
            "missing_packets": missing_packets,
            "missing_duration_s": round(missing_duration_s, 3),
            "stim_switch_gaps": stim_switch_gaps,
            "packet_drop_gaps": packet_drop_gaps,
            "sqc_artifact": sqc_artifact,
            "has_ticks": has_ticks,
        }

    @classmethod
    def audit_brainsense_lfp_record_integrity(cls, rec: dict) -> dict:
        """Audit packet completeness and overrange values for a BrainSenseLfp (2
        Hz) record.
        """
        if not isinstance(rec, dict):
            return {
                "is_complete": True,
                "status_badge": "100% Complete",
                "missing_packets": 0,
                "overrange_count": 0,
            }
        raw_lfp = rec.get("LfpData")
        lfp_data = raw_lfp if isinstance(raw_lfp, (list, tuple)) else []
        fs = cls._safe_sample_rate_hz(rec.get("SampleRateInHz"), default=2.0)
        expected_ms = round(1000.0 / fs)

        ticks: list[float] = []
        for entry in lfp_data:
            if not isinstance(entry, dict):
                continue
            raw_tk = entry.get("TicksInMs")
            if raw_tk is None or isinstance(raw_tk, (bool, np.bool_)):
                continue
            try:
                tk_f = float(raw_tk)
            except (TypeError, ValueError, OverflowError):
                continue
            if np.isfinite(tk_f):
                ticks.append(tk_f)
        missing_packets = 0
        stim_switch_gaps = 0
        missing_s = 0.0
        for i in range(len(ticks) - 1):
            dt_ms = ticks[i + 1] - ticks[i]
            if np.isfinite(dt_ms) and dt_ms > max(1000.0, expected_ms * 2.2):
                miss_ms = max(0.0, float(dt_ms - expected_ms))
                if 5000.0 <= dt_ms <= 8500.0:
                    stim_switch_gaps += 1
                else:
                    n_miss = max(
                        1, int(round(miss_ms / max(expected_ms, 250.0)))
                    )
                    missing_packets += n_miss
                    missing_s += miss_ms / 1000.0

        overrange_count = 0
        for entry in lfp_data:
            if not isinstance(entry, dict):
                continue
            for side in ("Left", "Right"):
                sv = entry.get(side, {})
                if isinstance(sv, dict):
                    lval = sv.get("LFP")
                    if isinstance(lval, (int, float)) and (
                        lval < 0 or lval >= 4294967295
                    ):
                        overrange_count += 1

        parts = []
        if stim_switch_gaps > 0:
            parts.append(f"Stim-Switch Gap ({stim_switch_gaps})")
        if missing_packets > 0:
            parts.append(f"{missing_packets} pkt drop ({missing_s:.1f}s)")
        if overrange_count > 0:
            parts.append(f"{overrange_count} Overrange LFP")

        is_complete = len(parts) == 0
        return {
            "is_complete": is_complete,
            "status_badge": "100% Complete"
            if is_complete
            else " | ".join(parts),
            "missing_packets": missing_packets,
            "stim_switch_gaps": stim_switch_gaps,
            "overrange_count": overrange_count,
        }

    @classmethod
    def audit_json_session_integrity(cls, raw_json: dict) -> dict:
        """Audit packet, readout, and hardware-censoring integrity on JSON.

        Performs a pre-flight Layer 1 integrity audit across the Percept JSON
        export (Thenaisie et al., *J. Neural Eng.* 2021):
          1. Session readout flags (`AbnormalEnd`, `FullyReadForSession`,
             `ReadAllStatus`).
          2. Hardware-censored negative values in `LFPTrendLogs` (`LFP < 0` in
             `Percept LFP LSB / a.u.`) and `LfpFrequencySnapshotEvents`
             (`FFTBinData < 0`).
          3. `TicksInMs` / `GlobalPacketSizes` packet drops, sample mismatches,
             ~7 s stimulation-switch gaps, overrange packets, and `SQC`
             artifact flags across `250 Hz µV` time-domain streams.

        Args:
            raw_json: Parsed Medtronic Percept session JSON dictionary.

        Returns:
            Dictionary summarizing session readout flags, censored-bin counts,
            per-modality `250 Hz µV` packet loss metrics, and warning badges.
        """
        if not isinstance(raw_json, dict) or not raw_json:
            return {
                "is_all_clean": True,
                "abnormal_end": False,
                "fully_read": True,
                "read_all_status": "COMPLETED",
                "read_all_incomplete": False,
                "censored_trend_logs_count": 0,
                "censored_snapshot_events_count": 0,
                "total_td_recordings": 0,
                "complete_td_recordings": 0,
                "n_packet_drop_recordings": 0,
                "n_stim_switch_recordings": 0,
                "n_sqc_artifact_recordings": 0,
                "n_sample_mismatch_recordings": 0,
                "modality_breakdown": [],
                "flagged_recordings": [],
            }

        abnormal_end = bool(raw_json.get("AbnormalEnd", False))
        fully_read = bool(raw_json.get("FullyReadForSession", True))
        has_read_all_key = "ReadAllStatus" in raw_json
        read_all_raw = str(
            raw_json.get("ReadAllStatus", "COMPLETED") or "COMPLETED"
        )
        read_all_status = read_all_raw.rsplit(".", maxsplit=1)[-1]
        read_all_incomplete = bool(
            has_read_all_key
            and (
                read_all_status.upper()
                not in ("COMPLETED", "NOT_STARTED", "NONE", "")
            )
        )

        # Check DiagnosticData for negative hardware-censored values
        diag = raw_json.get("DiagnosticData", {})
        censored_trend_logs_count = 0
        censored_snapshot_events_count = 0
        if isinstance(diag, dict):
            tl = diag.get("LFPTrendLogs", {})
            if isinstance(tl, dict):
                for _, ddict in tl.items():
                    if isinstance(ddict, dict):
                        for _, recs in ddict.items():
                            if isinstance(recs, list):
                                for r in recs:
                                    if isinstance(r, dict):
                                        v = r.get("LFP")
                                        if (
                                            isinstance(v, (int, float))
                                            and v < 0
                                        ):
                                            censored_trend_logs_count += 1
            snaps = diag.get("LfpFrequencySnapshotEvents", [])
            if isinstance(snaps, list):
                for ev in snaps:
                    if isinstance(ev, dict):
                        sdict = ev.get("LfpFrequencySnapshotEvents", {})
                        if isinstance(sdict, dict):
                            has_neg = False
                            for _, hv in sdict.items():
                                if isinstance(hv, dict):
                                    bins = hv.get("FFTBinData", [])
                                    if isinstance(bins, list) and any(
                                        isinstance(x, (int, float)) and x < 0
                                        for x in bins
                                    ):
                                        has_neg = True
                            if has_neg:
                                censored_snapshot_events_count += 1

        modalities = [
            ("BrainSense Streaming", "BrainSenseTimeDomain"),
            ("Indefinite Streaming", "IndefiniteStreaming"),
            ("BrainSense Survey", "LfpMontageTimeDomain"),
            ("Calibration Tests", "CalibrationTests"),
            ("Sense Channel Tests", "SenseChannelTests"),
        ]

        total_td = 0
        complete_td = 0
        n_pkt_drop = 0
        n_stim_gap = 0
        n_sqc = 0
        n_mismatch = 0
        modality_breakdown = []
        flagged_recordings = []
        lfp_records = (
            raw_json.get("BrainSenseLfp", [])
            if isinstance(raw_json.get("BrainSenseLfp"), list)
            else []
        )

        for label, key in modalities:
            recs = raw_json.get(key, [])
            if not isinstance(recs, list) or not recs:
                continue
            m_total = 0
            m_clean = 0
            m_drops = 0
            m_stim = 0
            m_sqc = 0
            m_files = set()
            m_sessions = set()
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                m_total += 1
                total_td += 1
                for sf in rec.get("_source_files") or []:
                    if sf:
                        m_files.add(str(sf))
                if rec.get("FirstPacketDateTime"):
                    m_sessions.add(str(rec.get("FirstPacketDateTime")))
                rep = cls.audit_timedomain_record_integrity(rec, modality=key)
                hpf_str = cls.resolve_recording_hpf_hz(
                    rec, raw_json=raw_json, lfp_records=lfp_records
                )
                if rep["is_complete"]:
                    m_clean += 1
                    complete_td += 1
                else:
                    if rep["missing_packets"] > 0:
                        m_drops += 1
                        n_pkt_drop += 1
                    if rep["stim_switch_gaps"]:
                        m_stim += 1
                        n_stim_gap += 1
                    if rep["sqc_artifact"]:
                        m_sqc += 1
                        n_sqc += 1
                    if rep["sample_mismatch"]:
                        n_mismatch += 1
                    flag_row = {
                        "Modality": label,
                        "Date Time": rec.get("FirstPacketDateTime", "Unknown"),
                        "Channel": cls.transform_channel(
                            str(rec.get("Channel", ""))
                        ),
                        "HPF (Hz)": hpf_str,
                        "Packets": rep["n_packets"],
                        "Samples": rep["total_samples"],
                        "Integrity Status": rep["status_badge"],
                    }
                    if rec.get("_source_files"):
                        flag_row["Source File"] = ", ".join(
                            str(s) for s in rec.get("_source_files", [])
                        )
                    flagged_recordings.append(flag_row)
            modality_breakdown.append(
                {
                    "Modality": label,
                    "Files": len(m_files) if m_files else 1,
                    "Recordings (Sessions)": len(m_sessions)
                    if m_sessions
                    else m_total,
                    "Total Channel-Recordings": m_total,
                    "100% Complete": m_clean,
                    "Packet Drops": m_drops,
                    "Stim-Switch Gaps": m_stim,
                    "SQC Artifacts": m_sqc,
                }
            )

        is_all_clean = (
            not abnormal_end
            and fully_read
            and not read_all_incomplete
            and n_pkt_drop == 0
            and n_stim_gap == 0
            and n_mismatch == 0
            and n_sqc == 0
            and censored_trend_logs_count == 0
            and censored_snapshot_events_count == 0
        )

        return {
            "is_all_clean": is_all_clean,
            "abnormal_end": abnormal_end,
            "fully_read": fully_read,
            "read_all_status": read_all_status,
            "read_all_incomplete": read_all_incomplete,
            "session_flag_stats": raw_json.get("_session_flag_stats", {}),
            "censored_trend_logs_count": censored_trend_logs_count,
            "censored_snapshot_events_count": censored_snapshot_events_count,
            "total_td_recordings": total_td,
            "complete_td_recordings": complete_td,
            "n_packet_drop_recordings": n_pkt_drop,
            "n_stim_switch_recordings": n_stim_gap,
            "n_sqc_artifact_recordings": n_sqc,
            "n_sample_mismatch_recordings": n_mismatch,
            "modality_breakdown": modality_breakdown,
            "flagged_recordings": flagged_recordings,
        }

    @staticmethod
    def _channel_reconstructed_lead_offset_s(ch_obj: dict) -> float:
        """Return leading in-gap wall offset in seconds for plot alignment."""
        if not isinstance(ch_obj, dict) or ch_obj.get("ConcatenateGaps"):
            return 0.0
        origin_s = float(ch_obj.get("FirstSampleWallSec", 0.0) or 0.0)
        raw_win_s = ch_obj.get("WallIntervalStartSec")
        win_s = float(raw_win_s if raw_win_s is not None else origin_s)
        return max(0.0, origin_s - win_s)

    channel_reconstructed_lead_offset_s = _channel_reconstructed_lead_offset_s

    @classmethod
    def reconstruct_timedomain_with_gaps(
        cls,
        side_data: dict,
        signal_override: np.ndarray = None,
        fill_mode: str = "nan",
    ) -> tuple:
        """
        Reconstruct the true hardware time axis (seconds) and signal array by
        inserting
        missing samples at detected packet drop or stimulation-switch gap
        locations.
        Args:
            side_data (dict): Channel dict containing TimeDomainData,
                SampleRateInHz, Integrity.
            signal_override (np.ndarray or None): Optional processed signal
            (e.g. PATS cleaned) of same length.
            fill_mode (str): 'nan' to insert NaNs (true visual break) or
                'linear' to linearly interpolate short drops.
        Returns:
            tuple: (time_sec_array, reconstructed_signal_array,
                gap_windows_list)
        """
        raw_td = (
            side_data.get("TimeDomainData", [])
            if isinstance(side_data, dict)
            else []
        )
        sig = cls.safe_float_signal_array(
            signal_override if signal_override is not None else raw_td
        )
        fs = cls.safe_sample_rate_hz(
            side_data.get("SampleRateInHz")
            if isinstance(side_data, dict)
            else None,
            default=250.0,
        )
        if sig.size == 0:
            return np.array([], dtype=float), sig, []

        integrity = (
            side_data.get("Integrity", {})
            if isinstance(side_data, dict)
            else {}
        )
        all_gaps = []
        for g in integrity.get("recording_stitch_gaps", []):
            all_gaps.append({**g, "type": "recording_stitch"})
        for g in integrity.get("stim_switch_gaps", []):
            all_gaps.append({**g, "type": "stim_switch"})
        for g in integrity.get("packet_drop_gaps", []):
            all_gaps.append({**g, "type": "packet_drop"})
        all_gaps.sort(key=lambda x: x.get("sample_idx", 0))

        lead_off = cls._channel_reconstructed_lead_offset_s(side_data)
        if not all_gaps:
            t_sec = lead_off + np.arange(len(sig), dtype=float) / fs
            return t_sec, sig, []

        segments = []
        t_segments = []
        gap_windows = []
        prev_idx = 0
        cum_inserted = 0

        for g in all_gaps:
            s_idx = int(min(max(0, g.get("sample_idx", 0)), len(sig)))
            g_type = g.get("type", "packet_drop")
            rec_lbl = str(g.get("rec_label", "Next Rec") or "Next Rec")
            short_t = str(g.get("short_time", "") or "")
            inter_gap_ms = float(
                g.get("inter_gap_ms", g.get("gap_ms", g.get("missing_ms", 0.0)))
            )
            inter_gap_s = round(
                float(g.get("inter_gap_s", inter_gap_ms / 1000.0)), 2
            )

            if s_idx > prev_idx:
                seg_slice = sig[prev_idx:s_idx]
                t_slice = (
                    np.arange(prev_idx, s_idx, dtype=float) + cum_inserted
                ) / fs
                segments.append(seg_slice)
                t_segments.append(t_slice)

            if g_type == "recording_stitch":
                # Stitched recording boundary: do NOT insert giant blank
                # horizontal space on the x-axis;
                # insert a single NaN break at t_stitch so traces do not draw a
                # false connecting line across sections.
                t_stitch = (s_idx + cum_inserted) / fs
                label = (
                    f"{rec_lbl} Start ({short_t}, +{inter_gap_s:.2f}s pause)"
                    if short_t
                    else f"{rec_lbl} Start (+{inter_gap_s:.2f}s pause)"
                )
                gap_windows.append(
                    {
                        "t_start": round(lead_off + t_stitch, 3),
                        "t_end": round(lead_off + t_stitch, 3),
                        "duration_s": 0.0,
                        "missing_ms": 0.0,
                        "missing_s": 0.0,
                        "inter_gap_ms": inter_gap_ms,
                        "inter_gap_s": inter_gap_s,
                        "missing_samples": 0,
                        "missing_packets": int(g.get("missing_packets", 0)),
                        "raw_t_sec": round(s_idx / fs, 3),
                        "type": "recording_stitch",
                        "label": label,
                        "rec_label": rec_lbl,
                        "short_time": short_t,
                        "rec_datetime": str(g.get("rec_datetime", "") or ""),
                    }
                )
                segments.append(np.array([np.nan], dtype=float))
                t_segments.append(np.array([t_stitch], dtype=float))
                prev_idx = s_idx
                continue

            miss_ms = float(g.get("missing_ms", 0.0))
            n_insert = max(1, int(round((miss_ms / 1000.0) * fs)))
            t_start = (s_idx + cum_inserted) / fs
            t_end = (s_idx + cum_inserted + n_insert) / fs
            miss_s_val = round(miss_ms / 1000.0, 3)
            n_pkts_val = int(g.get("missing_packets", 1))
            if g_type == "stim_switch":
                label = f"Stim-Switch Blanking ({miss_s_val:.2f}s)"
            else:
                label = f"Dropped Packets ({n_pkts_val} pkt, {miss_s_val:.2f}s)"
            gap_windows.append(
                {
                    "t_start": round(lead_off + t_start, 3),
                    "t_end": round(lead_off + t_end, 3),
                    "duration_s": miss_s_val,
                    "missing_ms": miss_ms,
                    "missing_s": miss_s_val,
                    "missing_samples": n_insert,
                    "missing_packets": n_pkts_val,
                    "raw_t_sec": round(s_idx / fs, 3),
                    "type": g_type,
                    "label": label,
                    "rec_label": "",
                    "short_time": "",
                }
            )

            t_gap = (
                np.arange(n_insert, dtype=float) + s_idx + cum_inserted
            ) / fs
            if (
                fill_mode == "linear"
                and g_type == "packet_drop"
                and 0 < s_idx < len(sig)
            ):
                v0 = float(sig[s_idx - 1])
                v1 = float(sig[s_idx])
                segments.append(np.linspace(v0, v1, n_insert + 2)[1:-1])
            else:
                segments.append(np.full(n_insert, np.nan, dtype=float))
            t_segments.append(t_gap)

            cum_inserted += n_insert
            prev_idx = s_idx

        if prev_idx < len(sig):
            segments.append(sig[prev_idx:])
            t_segments.append(
                (np.arange(prev_idx, len(sig), dtype=float) + cum_inserted) / fs
            )

        recon_sig = np.concatenate(segments) if segments else sig
        recon_t = lead_off + (
            np.concatenate(t_segments)
            if t_segments
            else (np.arange(len(recon_sig), dtype=float) / fs)
        )
        return recon_t, recon_sig, gap_windows

    @staticmethod
    def compute_timedomain_segments_and_gaps(ch_obj: dict) -> dict:
        """
        Compute the true wall-clock timeline segments and gap intervals for a
        time-domain channel dict.
        Returns a dict with:
          - n_total, fs, stored_dur_s, missing_dur_s, wall_dur_s
          - gaps: list of dicts with sample_idx, raw_time_s, wall_start_s,
            wall_end_s, missing_s, missing_packets, type
          - segments: list of contiguous gap-free segments with seg_idx,
            sample_start, sample_end,
            n_samples, dur_s, raw_start_s, raw_end_s, wall_start_s, wall_end_s
          - longest_segment: the segment dict with the largest clean duration
            `dur_s`
        """
        if not isinstance(ch_obj, dict):
            return {
                "n_total": 0,
                "fs": 250.0,
                "stored_dur_s": 0.0,
                "missing_dur_s": 0.0,
                "wall_dur_s": 0.0,
                "gaps": [],
                "segments": [],
                "longest_segment": None,
            }
        td = ch_obj.get("TimeDomainData")
        n_total = len(td) if isinstance(td, (list, np.ndarray)) else 0
        fs = StreamingProcessor.safe_sample_rate_hz(
            ch_obj.get("SampleRateInHz"), default=250.0
        )
        stored_dur_s = n_total / fs
        if n_total == 0:
            return {
                "n_total": 0,
                "fs": fs,
                "stored_dur_s": 0.0,
                "missing_dur_s": 0.0,
                "wall_dur_s": 0.0,
                "gaps": [],
                "segments": [],
                "longest_segment": None,
            }

        raw_integ = ch_obj.get("Integrity")
        integ: dict[str, Any] = raw_integ if isinstance(raw_integ, dict) else {}
        raw_gaps = []
        for g in integ.get("recording_stitch_gaps", []):
            if isinstance(g, dict):
                raw_gaps.append({**g, "type": "recording_stitch"})
        for g in integ.get("stim_switch_gaps", []):
            if isinstance(g, dict):
                raw_gaps.append({**g, "type": "stim_switch"})
        for g in integ.get("packet_drop_gaps", []):
            if isinstance(g, dict):
                raw_gaps.append({**g, "type": "packet_drop"})
        raw_gaps.sort(key=lambda x: int(x.get("sample_idx", 0)))

        gaps_out = []
        cum_missing_s = 0.0
        seen_s_idx = set()
        for g in raw_gaps:
            s_idx = int(g.get("sample_idx", 0))
            if s_idx <= 0 or s_idx >= n_total or s_idx in seen_s_idx:
                continue
            seen_s_idx.add(s_idx)
            g_type = g.get("type", "packet_drop")
            inter_gap_ms = float(
                g.get("inter_gap_ms", g.get("gap_ms", g.get("missing_ms", 0.0)))
            )
            inter_gap_s = round(
                float(g.get("inter_gap_s", inter_gap_ms / 1000.0)), 2
            )
            # Stitched recording boundaries do not expand the plotted x-axis
            # (miss_s = 0.0),
            # while all intra-section packet drops and stim-switch gaps preserve
            # their full hardware duration.
            miss_ms = (
                0.0
                if g_type == "recording_stitch"
                else float(g.get("missing_ms", 0.0))
            )
            miss_s = max(0.0, miss_ms / 1000.0)
            raw_t = s_idx / fs
            w_start = raw_t + cum_missing_s
            w_end = w_start + miss_s
            gaps_out.append(
                {
                    "sample_idx": s_idx,
                    "raw_time_s": round(raw_t, 3),
                    "wall_start_s": round(w_start, 3),
                    "wall_end_s": round(w_end, 3),
                    "wall_start_exact_s": w_start,
                    "wall_end_exact_s": w_end,
                    "missing_ms": miss_ms,
                    "missing_s": round(miss_s, 3),
                    "missing_exact_s": miss_s,
                    "inter_gap_ms": inter_gap_ms
                    if g_type == "recording_stitch"
                    else miss_ms,
                    "inter_gap_s": inter_gap_s
                    if g_type == "recording_stitch"
                    else round(miss_s, 3),
                    "missing_packets": int(g.get("missing_packets", 1)),
                    "type": g_type,
                    "rec_label": str(g.get("rec_label", "") or ""),
                    "short_time": str(g.get("short_time", "") or ""),
                    "rec_datetime": str(g.get("rec_datetime", "") or ""),
                    "orig": g,
                }
            )
            cum_missing_s += miss_s

        boundaries = [0] + [g["sample_idx"] for g in gaps_out] + [n_total]
        cum_before_seg = 0.0
        segments_out = []
        for idx in range(len(boundaries) - 1):
            a_m = boundaries[idx]
            b_m = boundaries[idx + 1]
            dur_m = (b_m - a_m) / fs
            w_s = (a_m / fs) + cum_before_seg
            w_e = (b_m / fs) + cum_before_seg
            segments_out.append(
                {
                    "seg_idx": idx + 1,
                    "sample_start": a_m,
                    "sample_end": b_m,
                    "n_samples": b_m - a_m,
                    "dur_s": round(dur_m, 3),
                    "raw_start_s": round(a_m / fs, 3),
                    "raw_end_s": round(b_m / fs, 3),
                    "wall_start_s": round(w_s, 3),
                    "wall_end_s": round(w_e, 3),
                    "wall_start_exact_s": w_s,
                    "wall_end_exact_s": w_e,
                }
            )
            if idx < len(gaps_out):
                cum_before_seg += gaps_out[idx]["missing_exact_s"]

        longest_seg = (
            max(segments_out, key=lambda s: s["dur_s"])
            if segments_out
            else None
        )
        return {
            "n_total": n_total,
            "fs": fs,
            "stored_dur_s": round(stored_dur_s, 3),
            "missing_dur_s": round(cum_missing_s, 3),
            "wall_dur_s": round(stored_dur_s + cum_missing_s, 3),
            "wall_dur_exact_s": stored_dur_s + cum_missing_s,
            "gaps": gaps_out,
            "segments": segments_out,
            "longest_segment": longest_seg,
        }

    @staticmethod
    def _wall_time_to_sample_idx(t_wall: float, seg_info: dict) -> int:
        """Map a wall-clock timestamp `t_wall` (seconds) to a stored sample
        index in [0, n_total].
        """
        n_total = int(seg_info.get("n_total", 0))
        fs = float(seg_info.get("fs", 250.0) or 250.0)
        wall_dur_s = float(
            seg_info.get("wall_dur_exact_s", seg_info.get("wall_dur_s", 0.0))
        )
        if n_total <= 0:
            return 0
        if t_wall <= 0.0:
            return 0
        if t_wall >= wall_dur_s - 1e-6:
            return n_total
        for g in seg_info.get("gaps", []):
            g_ws = float(g.get("wall_start_exact_s", g["wall_start_s"]))
            g_we = float(g.get("wall_end_exact_s", g["wall_end_s"]))
            if g_ws < t_wall < g_we:
                return int(g["sample_idx"])
        for seg in seg_info.get("segments", []):
            s_ws = float(seg.get("wall_start_exact_s", seg["wall_start_s"]))
            s_we = float(seg.get("wall_end_exact_s", seg["wall_end_s"]))
            if s_ws - 1e-6 <= t_wall <= s_we + 1e-6:
                offset = int(round((t_wall - s_ws) * fs))
                return int(
                    min(
                        seg["sample_end"],
                        max(seg["sample_start"], seg["sample_start"] + offset),
                    )
                )
        return int(min(n_total, max(0, int(round(t_wall * fs)))))

    @classmethod
    def sample_idx_to_plot_time(
        cls,
        sample_idx: float,
        ch_obj: dict,
        use_reconstructed_axis: bool = True,
        seg_info: dict = None,
    ) -> float:
        """
        Map a fractional stored sample index `sample_idx` in [0, n_total] onto
        the active plot
        time axis (reconstructed hardware wall-clock seconds when
        `use_reconstructed_axis=True`,
        or continuous raw/concatenated sample time `sample_idx / fs` when
        False).
        """
        fs = cls.safe_sample_rate_hz(
            (ch_obj or {}).get("SampleRateInHz"), default=250.0
        )
        s_val = max(0.0, float(sample_idx))
        if not use_reconstructed_axis or (
            isinstance(ch_obj, dict) and ch_obj.get("ConcatenateGaps")
        ):
            return round(s_val / fs, 4)
        lead_off = cls._channel_reconstructed_lead_offset_s(ch_obj)
        if seg_info is None:
            seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
        segments = (
            seg_info.get("segments", []) if isinstance(seg_info, dict) else []
        )
        for seg in segments:
            a_m = float(seg.get("sample_start", 0))
            b_m = float(seg.get("sample_end", 0))
            if a_m - 1e-6 <= s_val <= b_m + 1e-6:
                return round(
                    lead_off
                    + float(seg.get("wall_start_s", 0.0))
                    + (s_val - a_m) / fs,
                    4,
                )
        if segments and s_val > float(segments[-1].get("sample_end", 0)):
            last_seg = segments[-1]
            return round(
                lead_off
                + float(last_seg.get("wall_end_s", 0.0))
                + (s_val - float(last_seg.get("sample_end", 0))) / fs,
                4,
            )
        return round(lead_off + s_val / fs, 4)

    @classmethod
    def crop_timedomain_interval(
        cls,
        brainsense_td_data: list,
        start_s: float = None,
        end_s: float = None,
        concatenate_gaps: bool = False,
    ) -> list:
        """
        Crop each time-domain channel in brainsense_td_data to the selected
        [start_s, end_s]
        wall-clock time interval (in seconds), and update per-channel Integrity
        gap indices
        so only gaps with surviving samples on both sides (`s0 < gap_idx < s1`)
        remain.
        When `concatenate_gaps=True`, stitches surviving samples across any
        packet/stim-switch gaps
        into a contiguous gap-free time series for all downstream analyses and
        plots.
        """
        if not brainsense_td_data or (
            start_s is None and end_s is None and not concatenate_gaps
        ):
            return brainsense_td_data

        cropped_list = []
        for record in brainsense_td_data:
            if not isinstance(record, dict):
                cropped_list.append(record)
                continue
            rec_copy = {}
            for rk, rv in record.items():
                if isinstance(rv, dict):
                    ch_c = dict(rv)
                    if isinstance(rv.get("Integrity"), dict):
                        ch_c["Integrity"] = dict(rv["Integrity"])
                    if isinstance(rv.get("PairedLfp"), dict):
                        ch_c["PairedLfp"] = dict(rv["PairedLfp"])
                    rec_copy[rk] = ch_c
                else:
                    rec_copy[rk] = rv
            for ch_name, ch_obj in list(rec_copy.items()):
                if ch_name == "key" or not isinstance(ch_obj, dict):
                    continue
                td = ch_obj.get("TimeDomainData")
                if not isinstance(td, (list, np.ndarray)) or len(td) == 0:
                    continue
                is_concat_prior = bool(ch_obj.get("ConcatenateGaps", False))
                prior_origin = (
                    0.0
                    if is_concat_prior
                    else float(ch_obj.get("FirstSampleWallSec", 0.0) or 0.0)
                )
                lead_offset = cls._channel_reconstructed_lead_offset_s(ch_obj)
                prior_win_start = prior_origin - lead_offset
                seg_info = cls.compute_timedomain_segments_and_gaps(ch_obj)
                fs = seg_info["fs"]
                n_total = seg_info["n_total"]
                wall_dur_s = float(seg_info["wall_dur_exact_s"])
                seg_list_pre = seg_info.get("segments") or []

                req_t0 = float(start_s) if start_s is not None else 0.0
                req_t1 = (
                    float(end_s)
                    if end_s is not None
                    else (lead_offset + wall_dur_s)
                )
                t0_wall = req_t0 - lead_offset
                t1_wall = req_t1 - lead_offset
                s0 = cls._wall_time_to_sample_idx(t0_wall, seg_info)
                s1 = cls._wall_time_to_sample_idx(t1_wall, seg_info)
                if s1 <= s0:
                    if t1_wall <= t0_wall:
                        s0 = max(0, min(s0, n_total))
                        s1 = s0
                    else:
                        has_seg_overlap = any(
                            [
                                min(t1_wall, float(seg_m["wall_end_exact_s"]))
                                - max(
                                    t0_wall, float(seg_m["wall_start_exact_s"])
                                )
                                > 1e-9
                                for seg_m in seg_list_pre
                            ]
                        )
                        if has_seg_overlap:
                            s0 = max(0, min(s0, n_total - 1))
                            s1 = min(n_total, s0 + 1)
                        else:
                            s0 = max(0, min(s0, n_total))
                            s1 = s0

                eff_win_start = float(prior_win_start + max(0.0, req_t0))
                eff_win_end = float(prior_win_start + max(0.0, req_t0, req_t1))
                if concatenate_gaps:
                    ch_obj["FirstSampleWallSec"] = 0.0
                elif s1 <= s0:
                    ch_obj["FirstSampleWallSec"] = eff_win_start
                else:
                    s0_rel_wall = [
                        float(seg_m["wall_start_exact_s"])
                        + float(s0 - int(seg_m["sample_start"])) / fs
                        for seg_m in seg_list_pre
                        if int(seg_m["sample_start"])
                        <= s0
                        < int(seg_m["sample_end"])
                    ][0]
                    ch_obj["FirstSampleWallSec"] = float(
                        prior_origin + s0_rel_wall
                    )

                ch_obj["ConcatenateGaps"] = bool(concatenate_gaps)
                ch_obj["WallIntervalStartSec"] = (
                    0.0 if concatenate_gaps else eff_win_start
                )
                ch_obj["WallIntervalEndSec"] = (
                    0.0 if concatenate_gaps else eff_win_end
                )
                if s0 != 0 or s1 != n_total:
                    td_slice = np.ascontiguousarray(td[s0:s1], dtype=np.float64)
                    td_slice.setflags(write=False)
                    ch_obj["TimeDomainData"] = td_slice
                    if "data" in ch_obj and isinstance(
                        ch_obj["data"], (list, np.ndarray)
                    ):
                        d_slice = np.ascontiguousarray(
                            ch_obj["data"][s0:s1], dtype=np.float64
                        )
                        d_slice.setflags(write=False)
                        ch_obj["data"] = d_slice
                    ch_obj["IntervalStartSec"] = round(s0 / fs, 3)
                    ch_obj["IntervalEndSec"] = round(s1 / fs, 3)

                # Synchronize PairedLfp (2 Hz LFP + mA) sample indices with the
                # cropped [s0, s1] window
                paired_lfp = ch_obj.get("PairedLfp")
                if isinstance(paired_lfp, dict) and isinstance(
                    paired_lfp.get("points"), list
                ):
                    cropped_pts = []
                    for pt in paired_lfp["points"]:
                        if not isinstance(pt, dict):
                            continue
                        p_idx = float(pt.get("sample_idx", 0.0))
                        if s1 > s0 and s0 - 1e-3 <= p_idx <= s1 + 1e-3:
                            pt_new = dict(pt)
                            pt_new["sample_idx"] = round(
                                max(0.0, min(float(s1 - s0), p_idx - s0)), 3
                            )
                            if concatenate_gaps:
                                pt_new["gap_before"] = False
                            cropped_pts.append(pt_new)
                    paired_lfp_new = dict(paired_lfp)
                    paired_lfp_new["points"] = cropped_pts
                    paired_lfp_new["has_data"] = len(cropped_pts) > 0
                    ch_obj["PairedLfp"] = paired_lfp_new

                integ = ch_obj.get("Integrity")
                if isinstance(integ, dict):
                    new_stitch = []
                    stitched_starts = []
                    for g in integ.get("recording_stitch_gaps", []):
                        g_idx = int(g.get("sample_idx", 0))
                        if s0 < g_idx < s1:
                            g_new = dict(g)
                            g_new["sample_idx"] = g_idx - s0
                            g_new["time_s"] = round((g_idx - s0) / fs, 3)
                            new_stitch.append(g_new)
                            stitched_starts.append(
                                {
                                    "sample_idx": g_idx - s0,
                                    "raw_t_sec": round((g_idx - s0) / fs, 3),
                                    "inter_gap_s": round(
                                        float(g.get("missing_ms", 0.0))
                                        / 1000.0,
                                        2,
                                    ),
                                    "rec_label": str(
                                        g.get("rec_label", "Next Rec")
                                        or "Next Rec"
                                    ),
                                    "short_time": str(
                                        g.get("short_time", "") or ""
                                    ),
                                    "rec_datetime": str(
                                        g.get("rec_datetime", "") or ""
                                    ),
                                }
                            )
                    if stitched_starts or "StitchedRecordingStarts" in ch_obj:
                        ch_obj["StitchedRecordingStarts"] = stitched_starts

                    new_stim = []
                    for g in integ.get("stim_switch_gaps", []):
                        g_idx = int(g.get("sample_idx", 0))
                        if s0 < g_idx < s1:
                            g_new = dict(g)
                            g_new["sample_idx"] = g_idx - s0
                            g_new["time_s"] = round((g_idx - s0) / fs, 3)
                            new_stim.append(g_new)
                    new_pkt = []
                    miss_pkts = 0
                    miss_dur = 0.0
                    for g in integ.get("packet_drop_gaps", []):
                        g_idx = int(g.get("sample_idx", 0))
                        if s0 < g_idx < s1:
                            g_new = dict(g)
                            g_new["sample_idx"] = g_idx - s0
                            g_new["time_s"] = round((g_idx - s0) / fs, 3)
                            new_pkt.append(g_new)
                            miss_pkts += int(g.get("missing_packets", 1))
                            miss_dur += float(g.get("missing_ms", 0.0)) / 1000.0

                    if concatenate_gaps:
                        # Stitch surviving segments into one contiguous series
                        # and align each segment's
                        # DC offset to the global mean so seams do not create
                        # step discontinuities
                        # (which would leak broadband power into PSD /
                        # spectrogram / FOOOF fits).
                        seam_idx = sorted(
                            {
                                int(g["sample_idx"])
                                for g in (new_stitch + new_stim + new_pkt)
                            }
                        )
                        sig_arr = np.asarray(
                            ch_obj["TimeDomainData"], dtype=np.float64
                        ).copy()
                        if seam_idx and sig_arr.size > 0:
                            bounds = (
                                [0]
                                + [s for s in seam_idx if 0 < s < sig_arr.size]
                                + [sig_arr.size]
                            )
                            g_mean = float(np.nanmean(sig_arr))
                            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                                sig_arr[b0:b1] = (
                                    sig_arr[b0:b1]
                                    - float(np.nanmean(sig_arr[b0:b1]))
                                    + g_mean
                                )
                            sig_arr.setflags(write=False)
                            ch_obj["TimeDomainData"] = sig_arr
                        ch_obj["ConcatenatedSeamsSec"] = [
                            round(s / fs, 3) for s in seam_idx
                        ]
                        integ["concatenated_gaps_count"] = (
                            len(new_stitch) + len(new_stim) + len(new_pkt)
                        )
                        integ["recording_stitch_gaps"] = []
                        integ["stim_switch_gaps"] = []
                        integ["packet_drop_gaps"] = []
                        integ["missing_packets"] = 0
                        integ["missing_duration_s"] = 0.0
                        integ["total_samples"] = len(ch_obj["TimeDomainData"])
                        integ["is_complete"] = True
                        integ["status_badge"] = "Concatenated (No Gaps)"
                    else:
                        integ["recording_stitch_gaps"] = new_stitch
                        integ["stim_switch_gaps"] = new_stim
                        integ["packet_drop_gaps"] = new_pkt
                        integ["missing_packets"] = miss_pkts
                        integ["missing_duration_s"] = round(miss_dur, 3)
                        integ["total_samples"] = len(ch_obj["TimeDomainData"])
                        badge_parts = []
                        if new_stitch:
                            tot_stitch_s = (
                                sum(
                                    float(g.get("missing_ms", 0.0))
                                    for g in new_stitch
                                )
                                / 1000.0
                            )
                            badge_parts.append(
                                f"{len(new_stitch) + 1} Recs Stitched "
                                f"({tot_stitch_s:.1f}s inter-rec gap)"
                            )
                        if new_stim:
                            tot_stim_s = (
                                sum(
                                    float(
                                        g.get("missing_ms")
                                        or g.get("dt_ms")
                                        or 0.0
                                    )
                                    for g in new_stim
                                )
                                / 1000.0
                            )
                            badge_parts.append(
                                f"Stim-Switch Gap ({tot_stim_s:.1f}s)"
                            )
                        if miss_pkts > 0:
                            badge_parts.append(
                                f"{miss_pkts} pkt drop ({miss_dur:.2f}s)"
                            )
                        if integ.get("sqc_artifact"):
                            badge_parts.append("SQC Artifact Flagged")
                        integ["is_complete"] = len(badge_parts) == 0
                        integ["status_badge"] = (
                            "100% Complete"
                            if integ["is_complete"]
                            else " | ".join(badge_parts)
                        )

            cropped_list.append(rec_copy)
        return cropped_list

    @classmethod
    def filter_brainsense_timedomain(
        cls,
        td_records: list,
        selected_records: pd.DataFrame,
        outlier_threshold,
        bandpass_filter: dict,
        raw_json: dict = None,
        modality: str = "BrainSenseTimeDomain",
    ) -> list:
        """
        Filter BrainSense TimeDomain data by matching 'Date Time' from the
        selected DataFrame
        to 'FirstPacketDateTime' in the JSON. Returns a dict keyed by 'Date
        Time' with
        subitems 'left' and/or 'right' (based on channel), each containing:
        - 'TicksInMses'
        - 'SampleRateInHz'
        - 'TimeDomainData'
        - 'Integrity' (packet & SQC audit report)
        - 'HPF_Hz' (on-chip hardware high-pass filter setting)
        - 'PairedLfp' (synchronized 2 Hz BrainSenseLfp power + mA stimulation
          amplitude when available)
        """
        if selected_records is None or selected_records.empty:
            return []

        lfp_records = (
            raw_json.get("BrainSenseLfp", [])
            if isinstance(raw_json, dict)
            else []
        )
        filtered_data = {}
        n_selected = len(selected_records)
        for i, (_, sel) in enumerate(selected_records.iterrows()):
            rec_num = i + 1
            raw_lbl = (
                sel.get("Recording")
                if ("Recording" in sel and pd.notna(sel.get("Recording")))
                else (
                    sel.get("Rec #")
                    if ("Rec #" in sel and pd.notna(sel.get("Rec #")))
                    else None
                )
            )
            rec_label = cls._normalize_rec_label(raw_lbl, rec_num)
            sel_datetime = sel["Date Time"]

            for rec in td_records:
                if rec.get("FirstPacketDateTime") == sel_datetime:
                    channel_raw = rec.get("Channel", "")
                    ch_key = cls.transform_channel(channel_raw)
                    if isinstance(ch_key, str) and "-" in ch_key:
                        parts = ch_key.rsplit("-", 2)
                        parts[1:] = [p.capitalize() for p in parts[1:]]
                        ch_key = "-".join(parts)

                    ch_display_key = (
                        f"{rec_label} - {ch_key}" if n_selected > 1 else ch_key
                    )

                    side_str = (
                        "Left"
                        if "Left" in ch_key
                        else "Right"
                        if "Right" in ch_key
                        else ""
                    )
                    therapy = cls.resolve_recording_therapy_snapshot(
                        rec,
                        raw_json=raw_json,
                        lfp_records=lfp_records,
                        modality=modality,
                    )
                    side_th = (
                        therapy.get(side_str, {})
                        if (side_str and isinstance(therapy, dict))
                        else {}
                    )
                    if not side_th and isinstance(therapy, dict) and therapy:
                        side_th = therapy.get("Left") or therapy.get(
                            "Right", {}
                        )
                    stim_hz = (
                        (side_th.get("RateInHz") or side_th.get("RateInHertz"))
                        if isinstance(side_th, dict)
                        else None
                    )
                    stim_ma = (
                        side_th.get("AmplitudeInMilliAmps")
                        if isinstance(side_th, dict)
                        else None
                    )

                    integrity = cls.audit_timedomain_record_integrity(
                        rec, modality=modality
                    )
                    hpf_str = cls.resolve_recording_hpf_hz(
                        rec, raw_json=raw_json, lfp_records=lfp_records
                    )
                    paired_lfp = (
                        cls.extract_paired_brainsense_lfp_for_channel(
                            rec,
                            raw_json=raw_json,
                            lfp_records=lfp_records,
                            ch_key=ch_key,
                        )
                        if modality
                        in ("BrainSenseTimeDomain", "BrainSense Streaming")
                        else {}
                    )

                    if sel_datetime not in filtered_data:
                        filtered_data[sel_datetime] = {}
                    rec_id = cls.compute_timedomain_record_id(rec)
                    base_disp_key = ch_display_key
                    if base_disp_key in filtered_data[sel_datetime]:
                        existing_id = filtered_data[sel_datetime][
                            base_disp_key
                        ].get("_record_id")
                        if existing_id != rec_id:
                            dup_n = 2
                            while (
                                f"{base_disp_key} #{dup_n}"
                                in filtered_data[sel_datetime]
                                and filtered_data[sel_datetime][
                                    f"{base_disp_key} #{dup_n}"
                                ].get("_record_id")
                                != rec_id
                            ):
                                dup_n += 1
                            ch_display_key = f"{base_disp_key} #{dup_n}"
                    filtered_data[sel_datetime][ch_display_key] = {
                        "_record_id": rec_id,
                        "TicksInMses": rec.get("TicksInMses"),
                        "GlobalSequences": rec.get("GlobalSequences"),
                        "GlobalPacketSizes": rec.get("GlobalPacketSizes"),
                        "SampleRateInHz": cls.safe_sample_rate_hz(
                            rec.get("SampleRateInHz"), default=250.0
                        ),
                        "TimeDomainData": rec.get("TimeDomainData"),
                        "StimHz": stim_hz,
                        "StimMa": stim_ma,
                        "HPF_Hz": hpf_str,
                        "Integrity": integrity,
                        "RecLabel": rec_label,
                        "BaseChannel": ch_key,
                        "FirstPacketDateTime": rec.get("FirstPacketDateTime"),
                        "SurveyPass": rec.get("Pass"),
                        "PairedLfp": paired_lfp,
                        "_source_cohort": tuple(
                            rec.get("_source_session_ids")
                            or rec.get("_source_files")
                            or ()
                        ),
                    }

        plot_ready_data = cls.prepare_brainsense_timedomain_plot_data(
            filtered_data,
            outlier_threshold=outlier_threshold,
            bandpass_filter=bandpass_filter,
        )

        return plot_ready_data

    @classmethod
    def filter_lfp_montage_timedomain(
        cls,
        td_records: list,
        selected_records: pd.DataFrame,
        outlier_threshold,
        bandpass_filter: dict,
        raw_json: dict = None,
        modality: str = "LfpMontageTimeDomain",
    ) -> list:
        """
        Like filter_brainsense_timedomain but uses the FULL bipolar-pair label
        (e.g. "0-and-2-Left") as the channel key so that multiple contacts on
        the same hemisphere are stored independently and not overwritten.
        """
        if selected_records is None or selected_records.empty:
            return []

        lfp_records = (
            raw_json.get("BrainSenseLfp", [])
            if isinstance(raw_json, dict)
            else []
        )
        lfp_montage_meta = (
            raw_json.get("LFPMontage", []) if isinstance(raw_json, dict) else []
        )
        hw_meta_map = {}
        for m_item in lfp_montage_meta or []:
            if not isinstance(m_item, dict):
                continue
            hemi_m = (
                "Left"
                if "Left" in str(m_item.get("Hemisphere", ""))
                else "Right"
                if "Right" in str(m_item.get("Hemisphere", ""))
                else ""
            )
            se_raw = str(m_item.get("SensingElectrodes", "")).rsplit(
                ".", maxsplit=1
            )[-1]
            se_norm = cls.transform_channel(se_raw).lower()
            if hemi_m and se_norm:
                hw_meta_map[(hemi_m, se_norm)] = {
                    "ArtifactStatus": str(
                        m_item.get("ArtifactStatus", "")
                    ).rsplit(".", maxsplit=1)[-1],
                    "PeakFrequencyInHertz": m_item.get("PeakFrequencyInHertz"),
                    "PeakMagnitudeInMicroVolt": m_item.get(
                        "PeakMagnitudeInMicroVolt"
                    ),
                }

        filtered_data = {}
        n_selected = len(selected_records)
        for i, (_, sel) in enumerate(selected_records.iterrows()):
            rec_num = i + 1
            raw_lbl = (
                sel.get("Recording")
                if ("Recording" in sel and pd.notna(sel.get("Recording")))
                else (
                    sel.get("Rec #")
                    if ("Rec #" in sel and pd.notna(sel.get("Rec #")))
                    else None
                )
            )
            rec_label = cls._normalize_rec_label(raw_lbl, rec_num)
            sel_datetime = sel["Date Time"]
            for rec in td_records:
                if rec.get("FirstPacketDateTime") == sel_datetime:
                    channel_raw = rec.get("Channel", "")
                    ch_key = cls.transform_channel(channel_raw)
                    if isinstance(ch_key, str) and "-" in ch_key:
                        parts = ch_key.rsplit("-", 2)
                        parts[1:] = [p.capitalize() for p in parts[1:]]
                        ch_key = "-".join(parts)

                    ch_display_key = (
                        f"{rec_label} - {ch_key}" if n_selected > 1 else ch_key
                    )

                    side_str = (
                        "Left"
                        if "Left" in ch_key
                        else "Right"
                        if "Right" in ch_key
                        else ""
                    )
                    therapy = cls.resolve_recording_therapy_snapshot(
                        rec,
                        raw_json=raw_json,
                        lfp_records=lfp_records,
                        modality=modality,
                    )
                    side_th = (
                        therapy.get(side_str, {})
                        if (side_str and isinstance(therapy, dict))
                        else {}
                    )
                    if not side_th and isinstance(therapy, dict) and therapy:
                        side_th = therapy.get("Left") or therapy.get(
                            "Right", {}
                        )
                    stim_hz = (
                        (side_th.get("RateInHz") or side_th.get("RateInHertz"))
                        if isinstance(side_th, dict)
                        else None
                    )
                    stim_ma = (
                        side_th.get("AmplitudeInMilliAmps")
                        if isinstance(side_th, dict)
                        else None
                    )

                    integrity = cls.audit_timedomain_record_integrity(
                        rec, modality=modality
                    )
                    hpf_str = cls.resolve_recording_hpf_hz(
                        rec, raw_json=raw_json, lfp_records=lfp_records
                    )

                    # Match LFPMontage hardware artifact status if available
                    ch_core = re.sub(
                        r"-(left|right)(-ring|-segment)?$", "", ch_key.lower()
                    )
                    hw_info = hw_meta_map.get((side_str, ch_core), {})

                    if sel_datetime not in filtered_data:
                        filtered_data[sel_datetime] = {}
                    rec_id = cls.compute_timedomain_record_id(rec)
                    base_disp_key = ch_display_key
                    if base_disp_key in filtered_data[sel_datetime]:
                        existing_id = filtered_data[sel_datetime][
                            base_disp_key
                        ].get("_record_id")
                        if existing_id != rec_id:
                            dup_n = 2
                            while (
                                f"{base_disp_key} #{dup_n}"
                                in filtered_data[sel_datetime]
                                and filtered_data[sel_datetime][
                                    f"{base_disp_key} #{dup_n}"
                                ].get("_record_id")
                                != rec_id
                            ):
                                dup_n += 1
                            ch_display_key = f"{base_disp_key} #{dup_n}"
                    filtered_data[sel_datetime][ch_display_key] = {
                        "_record_id": rec_id,
                        "TicksInMses": rec.get("TicksInMses"),
                        "GlobalSequences": rec.get("GlobalSequences"),
                        "GlobalPacketSizes": rec.get("GlobalPacketSizes"),
                        "SampleRateInHz": cls.safe_sample_rate_hz(
                            rec.get("SampleRateInHz"), default=250.0
                        ),
                        "TimeDomainData": rec.get("TimeDomainData"),
                        "StimHz": stim_hz,
                        "StimMa": stim_ma,
                        "HPF_Hz": hpf_str,
                        "Integrity": integrity,
                        "RecLabel": rec_label,
                        "BaseChannel": ch_key,
                        "FirstPacketDateTime": rec.get("FirstPacketDateTime"),
                        "SurveyPass": rec.get("Pass"),
                        "HardwareArtifactStatus": hw_info.get("ArtifactStatus"),
                        "HardwarePeakFreqHz": hw_info.get(
                            "PeakFrequencyInHertz"
                        ),
                        "HardwarePeakMagUv": hw_info.get(
                            "PeakMagnitudeInMicroVolt"
                        ),
                    }

        return cls.prepare_brainsense_timedomain_plot_data(
            filtered_data,
            outlier_threshold=outlier_threshold,
            bandpass_filter=bandpass_filter,
        )

    @staticmethod
    def expand_survey_companion_passes(
        selected_records: pd.DataFrame,
        all_records_df: pd.DataFrame,
        max_gap_minutes: float = 20.0,
    ) -> pd.DataFrame:
        """
        In LfpMontageTimeDomain (BrainSense Surveys), Medtronic Percept records
        the 15 bipolar
        channels of a hemisphere across up to 3 sequential passes within a few
        minutes:
          - Pass 1 (Ring Survey): 6 ring channels (0-3, 1-3, 0-2, 1-2, 0-1, 2-3)
          - Pass 2 (Segment First Pass): 6 intra-level segment channels (1A-1B,
            1B-1C, 1A-1C, 2A-2B, 2B-2C, 2A-2C)
          - Pass 3 (Segment Second Pass): 3 vertical segment channels (1A-2A,
            1B-2B, 1C-2C)
        Scopes to a single active Survey session per hemisphere anchored to the
        user's selected row
        (adding the closest complementary passes within +/- `max_gap_minutes`
        that contribute new channels
        for that hemisphere, without mixing multiple sessions).
        """
        if (
            selected_records is None
            or selected_records.empty
            or all_records_df is None
            or all_records_df.empty
            or "Date Time" not in selected_records.columns
            or "Date Time" not in all_records_df.columns
        ):
            return selected_records

        def _parse_ts(val):
            try:
                return pd.to_datetime(str(val), utc=True)
            except (ValueError, TypeError, OverflowError):
                return pd.NaT

        def _extract_hemi_and_ch_set(ch_str):
            parts = [
                c.strip() for c in str(ch_str or "").split(",") if c.strip()
            ]
            hemis = set()
            for p in parts:
                if "Left" in p or "LEFT" in p:
                    hemis.add("Left")
                if "Right" in p or "RIGHT" in p:
                    hemis.add("Right")
            return hemis, set(parts)

        all_ts = all_records_df["Date Time"].apply(_parse_ts)
        sel_dts = set(selected_records["Date Time"].astype(str))
        keep_indices = []
        covered_chs = {"Left": set(), "Right": set()}
        anchor_ts_by_hemi = {}

        # Anchor on the user's selected rows (keeping at most 1 non-overlapping
        # pass per channel group per hemisphere)
        for idx_s in all_records_df.index[
            all_records_df["Date Time"].astype(str).isin(sel_dts)
        ]:
            row_s = all_records_df.loc[idx_s]
            t_s = all_ts.loc[idx_s]
            hemis_s, chs_s = _extract_hemi_and_ch_set(row_s.get("Channel", ""))
            added_any = False
            for h in hemis_s:
                h_chs = {c for c in chs_s if h.lower() in c.lower()} or chs_s
                if h not in anchor_ts_by_hemi and not pd.isna(t_s):
                    anchor_ts_by_hemi[h] = t_s
                if not h_chs <= covered_chs[h]:
                    covered_chs[h].update(h_chs)
                    added_any = True
            if added_any or not hemis_s:
                keep_indices.append(idx_s)

        # For each anchored hemisphere, sort candidate rows by temporal
        # proximity to anchor_ts
        # so the closest companion passes from the same Survey session are
        # picked first.
        for h, t_anchor in anchor_ts_by_hemi.items():
            candidates = []
            for idx_c, row_c in all_records_df.iterrows():
                if idx_c in keep_indices:
                    continue
                t_c = all_ts.loc[idx_c]
                if pd.isna(t_c):
                    continue
                dt_min = abs((t_c - t_anchor).total_seconds()) / 60.0
                if dt_min > max_gap_minutes:
                    continue
                hemis_c, chs_c = _extract_hemi_and_ch_set(
                    row_c.get("Channel", "")
                )
                if h not in hemis_c:
                    continue
                h_chs_c = {c for c in chs_c if h.lower() in c.lower()} or chs_c
                candidates.append((dt_min, idx_c, h_chs_c))

            candidates.sort(key=lambda x: x[0])
            for _, idx_c, h_chs_c in candidates:
                new_chs = h_chs_c - covered_chs[h]
                if new_chs and h_chs_c.isdisjoint(covered_chs[h]):
                    keep_indices.append(idx_c)
                    covered_chs[h].update(new_chs)

        keep_sorted = sorted(set(keep_indices))
        return all_records_df.loc[keep_sorted].reset_index(drop=True)

    @classmethod
    def prepare_brainsense_timedomain_plot_data(
        cls,
        filtered_td_dict,
        outlier_threshold=None,
        bandpass_filter=None,
    ) -> list:
        """
        Prepare BrainSense TimeDomain data for plotting.

        Args:
            filtered_td_dict (dict): Output from
                `filter_brainsense_timedomain_by_datetime`.
            outlier_threshold (float or None): Outlier removal threshold.
            bandpass_filter (dict): Dict with keys 'low_freq', 'high_freq',
                'filter_order' for Butterworth filter.

        Returns:
            list: Each item is a dict with 'key' (Date Time), and for each side
                ('left', 'right'), a dict with 'SampleRateInHz',
                'TimeDomainData', and pass-through packet metadata.
        """
        if bandpass_filter is None:
            bandpass_filter = {}
        plot_data = []
        for key, side_dict in filtered_td_dict.items():
            record = {"key": key}
            for side in side_dict:
                seq = side_dict[side].get("TimeDomainData")

                # Remove outliers if specified
                if outlier_threshold is not None:
                    seq = cls.remove_outliers(
                        seq, outlier_threshold, interpolate=True
                    )

                # Apply bandpass filter only if bandpass_filter is not an empty
                # dict
                fs_bp = cls.safe_sample_rate_hz(
                    side_dict[side].get("SampleRateInHz"), default=0.0
                )
                seq_bp = cls.safe_float_signal_array(seq)
                if (
                    isinstance(bandpass_filter, dict)
                    and bandpass_filter
                    and "low_freq" in bandpass_filter
                    and "high_freq" in bandpass_filter
                    and "filter_order" in bandpass_filter
                    and bandpass_filter["low_freq"]
                    < bandpass_filter["high_freq"]
                    and fs_bp > 0.0
                    and seq_bp.size > 0
                ):
                    fs = fs_bp
                    low = bandpass_filter["low_freq"]
                    high = bandpass_filter["high_freq"]
                    order = bandpass_filter["filter_order"]

                    try:
                        bp_seq = np.ascontiguousarray(
                            cls.bandpass(seq_bp, fs, low, high, order=order),
                            dtype=np.float64,
                        )
                        bp_seq.setflags(write=False)
                        seq = bp_seq
                    except (ValueError, TypeError, RuntimeError, OverflowError):
                        # If filtering fails, just use the original sequence
                        pass

                record[side] = {
                    "SampleRateInHz": fs_bp if fs_bp > 0.0 else None,
                    "TimeDomainData": seq,
                }
                # Pass through extra metadata fields (including TicksInMses,
                # RecLabel, BaseChannel, Integrity)
                for mk, mv in side_dict[side].items():
                    if mk not in ("SampleRateInHz", "TimeDomainData"):
                        record[side][mk] = mv
            plot_data.append(record)
        return plot_data

    @staticmethod
    def _normalize_rec_label(raw_lbl: object, fallback_num: int = 1) -> str:
        """Normalize numeric indices or legacy recording tags to 'Rec k'."""
        if isinstance(raw_lbl, (int, np.integer)):
            return f"Rec {int(raw_lbl)}"
        if isinstance(raw_lbl, (float, np.floating)) and np.isfinite(raw_lbl):
            return f"Rec {int(round(float(raw_lbl)))}"
        txt = str(raw_lbl or "").strip()
        if not txt or txt == "Rec":
            return f"Rec {fallback_num}"
        if re.fullmatch(r"\d+(?:\.0+)?", txt):
            return f"Rec {int(float(txt))}"
        m_rec = re.match(
            r"^(?:Recording|Rec)\s*#?(\d+)\b(.*)$", txt, flags=re.IGNORECASE
        )
        if m_rec:
            return f"Rec {m_rec.group(1)}{m_rec.group(2)}"
        return txt

    normalize_rec_label = _normalize_rec_label

    @classmethod
    def _extract_base_channel_and_rec_label(
        cls,
        ch_name: str,
        ch_obj: dict,
    ) -> tuple:
        """Return (base_channel, rec_label) from a channel key and dict."""
        if isinstance(ch_obj, dict):
            base_ch = ch_obj.get("BaseChannel")
            rec_lbl = ch_obj.get("RecLabel")
            if base_ch and rec_lbl:
                return str(base_ch), cls._normalize_rec_label(rec_lbl)
        s_name = str(ch_name or "")
        if " - " in s_name and re.match(
            r"^(?:Recording\s+\d+|Rec\s*#?\d+)\b", s_name, flags=re.IGNORECASE
        ):
            parts = s_name.split(" - ", 1)
            return parts[1].strip(), cls._normalize_rec_label(parts[0].strip())
        raw_obj_lbl = (
            ch_obj.get("RecLabel", "Rec") if isinstance(ch_obj, dict) else "Rec"
        )
        return s_name, (
            cls._normalize_rec_label(raw_obj_lbl)
            if str(raw_obj_lbl or "").strip() not in ("", "Rec")
            else "Rec"
        )

    @staticmethod
    def _short_utc_time(dt_str: str) -> str:
        """Format ISO UTC timestamp as compact `HH:MM:SSZ` string.

        Example: `'2025-06-02T09:09:36.000Z'` -> `'09:09:36Z'`.
        """
        s = str(dt_str or "").strip()
        if "T" in s:
            t_part = s.split("T", 1)[1]
            if "." in t_part:
                t_part = t_part.split(".", 1)[0] + (
                    "Z" if s.endswith("Z") else ""
                )
            return t_part
        return s

    @classmethod
    def annotate_consecutive_restart_rows(
        cls, df: pd.DataFrame, td_records: list
    ) -> pd.DataFrame:
        """
        Inspect consecutive rows in an AgGrid recording selection DataFrame
        (`df`) and annotate
        the `Integrity` column when a row is a rapid restart/continuation (0 <
        inter_gap_s <= 60s)
        of the immediately preceding row on the exact same channel(s).
        """
        if (
            df is None
            or df.empty
            or len(df) < 2
            or not isinstance(td_records, list)
        ):
            return df

        # Group raw td_records by FirstPacketDateTime to compute exact hardware
        # tick start/end
        dt_tick_bounds = {}
        for rec in td_records:
            if not isinstance(rec, dict):
                continue
            dt_key = rec.get("FirstPacketDateTime")
            if not dt_key:
                continue
            fs = cls._safe_sample_rate_hz(
                rec.get("SampleRateInHz"), default=250.0
            )
            ticks = cls._parse_csv_ints(rec.get("TicksInMses"))
            psizes = cls._parse_csv_ints(rec.get("GlobalPacketSizes"))
            td_b = rec.get("TimeDomainData")
            td_arr = td_b if isinstance(td_b, (list, tuple, np.ndarray)) else []
            t0_f = cls._finite_scalar(ticks[0]) if ticks else None
            t1_f = cls._finite_scalar(ticks[-1]) if ticks else None
            if t0_f is not None and t1_f is not None:
                ps_f = cls._finite_scalar(psizes[-1]) if psizes else None
                last_psize = ps_f if ps_f is not None else 250.0
                t_start_ms = t0_f
                t_end_ms = t1_f + (last_psize / fs) * 1000.0
                prev_b = dt_tick_bounds.get(dt_key)
                if prev_b is None:
                    dt_tick_bounds[dt_key] = (
                        t_start_ms,
                        t_end_ms,
                        len(td_arr) / fs,
                    )
                else:
                    dt_tick_bounds[dt_key] = (
                        min(prev_b[0], t_start_ms),
                        max(prev_b[1], t_end_ms),
                        max(prev_b[2], len(td_arr) / fs),
                    )

        df_out = df.copy()
        for i in range(1, len(df_out)):
            prev_row = df_out.iloc[i - 1]
            curr_row = df_out.iloc[i]
            if str(prev_row.get("Channel", "")) != str(
                curr_row.get("Channel", "")
            ):
                continue
            if str(prev_row.get("Sample Rate (Hz)", "")) != str(
                curr_row.get("Sample Rate (Hz)", "")
            ):
                continue
            prev_dt = prev_row.get("Date Time")
            curr_dt = curr_row.get("Date Time")
            inter_gap_s = None
            b_prev = dt_tick_bounds.get(prev_dt)
            b_curr = dt_tick_bounds.get(curr_dt)
            if b_prev and b_curr and b_curr[0] >= b_prev[0]:
                inter_gap_s = (b_curr[0] - b_prev[1]) / 1000.0
            else:
                try:
                    t0 = pd.to_datetime(prev_dt)
                    t1 = pd.to_datetime(curr_dt)
                    prev_dur = float(
                        prev_row.get("Duration (s)")
                        or (b_prev[2] if b_prev else 0.0)
                    )
                    inter_gap_s = (t1 - t0).total_seconds() - prev_dur
                except (ValueError, TypeError, OverflowError):
                    inter_gap_s = None

            if inter_gap_s is not None and 0.0 <= inter_gap_s <= 60.0:
                raw_prev_lbl = (
                    prev_row.get("Recording")
                    if (
                        "Recording" in prev_row
                        and pd.notna(prev_row.get("Recording"))
                    )
                    else prev_row.get("Rec #")
                )
                prev_rec_lbl = cls._normalize_rec_label(raw_prev_lbl, i)
                restart_tag = (
                    f"Restart (+{inter_gap_s:.1f}s after {prev_rec_lbl})"
                )
                cur_badge = str(curr_row.get("Integrity", "100% Complete"))
                if restart_tag not in cur_badge:
                    df_out.at[df_out.index[i], "Integrity"] = (
                        f"{cur_badge} | {restart_tag}"
                    )

        return df_out

    @classmethod
    def stitch_timedomain_recordings(cls, brainsense_td_data: list) -> list:
        """
        Stitch multiple selected recordings that share the same base channel(s)
        into a single
        combined recording timeline per channel.
        CRITICAL GUARANTEES:
          1. NEVER ignores or discards intra-section gaps: all
             `packet_drop_gaps` and
             `stim_switch_gaps` inside every individual recording section are
             preserved and
             their `sample_idx` / `time_s` are shifted by the cumulative sample
             offset.
          2. Inserts an explicit `recording_stitch` gap at each boundary between
             section m-1 and
             section m using the exact hardware `TicksInMses` clock difference
             (with fallback to
             `FirstPacketDateTime`), and records `StitchedRecordingStarts` so
             vertical dashed
             lines (`▶ Rec #k Start`) are rendered on both Reconstructed and
             Concatenated axes.
        """
        if (
            not isinstance(brainsense_td_data, list)
            or len(brainsense_td_data) < 2
        ):
            return brainsense_td_data

        # Collect per-base-channel sections across all selected recordings
        grouped_by_ch = {}
        ordered_keys = []
        for rec_idx, rec in enumerate(brainsense_td_data):
            if not isinstance(rec, dict):
                continue
            dt_key = str(rec.get("key", f"Rec_{rec_idx + 1}"))
            if dt_key not in ordered_keys:
                ordered_keys.append(dt_key)
            for ch_name, ch_obj in rec.items():
                if ch_name == "key" or not isinstance(ch_obj, dict):
                    continue
                base_ch, rec_lbl = cls._extract_base_channel_and_rec_label(
                    ch_name, ch_obj
                )
                if not rec_lbl or rec_lbl == "Rec":
                    rec_lbl = f"Rec {rec_idx + 1}"
                ticks_ms = cls._parse_csv_ints(ch_obj.get("TicksInMses"))
                first_tick = ticks_ms[0] if ticks_ms else None
                grouped_by_ch.setdefault(base_ch, []).append(
                    {
                        "dt_key": dt_key,
                        "rec_label": rec_lbl,
                        "orig_ch_name": ch_name,
                        "ch_obj": copy.deepcopy(ch_obj),
                        "first_tick": first_tick,
                        "order_idx": rec_idx,
                    }
                )

        # Only stitch if at least one base channel has >= 2 sections
        if not any(len(sec_list) >= 2 for sec_list in grouped_by_ch.values()):
            return brainsense_td_data

        def _sort_key(item):
            dt_s = str(item.get("dt_key", ""))
            ft = item.get("first_tick")
            return (
                dt_s,
                ft if ft is not None else float("inf"),
                item.get("order_idx", 0),
            )

        all_dt_sorted = sorted(set(ordered_keys))
        first_dt = all_dt_sorted[0] if all_dt_sorted else "Stitched"
        last_dt_short = (
            cls._short_utc_time(all_dt_sorted[-1])
            if len(all_dt_sorted) > 1
            else ""
        )
        n_total_recs = len(brainsense_td_data)
        stitched_key = (
            f"{first_dt} → {last_dt_short} ({n_total_recs} Recs Stitched)"
            if last_dt_short
            else f"{first_dt} ({n_total_recs} Recs Stitched)"
        )
        stitched_record = {"key": stitched_key}

        for base_ch, sec_list in grouped_by_ch.items():
            sec_sorted = sorted(sec_list, key=_sort_key)
            if len(sec_sorted) == 1:
                single_obj = sec_sorted[0]["ch_obj"]
                single_obj.pop("_source_cohort", None)
                stitched_record[base_ch] = single_obj
                continue

            fs = cls.safe_sample_rate_hz(
                sec_sorted[0]["ch_obj"].get("SampleRateInHz"), default=250.0
            )

            combined_td = []
            combined_ticks_ms = []
            combined_gseq = []
            combined_gpsize = []
            combined_stim_gaps = []
            combined_pkt_gaps = []
            combined_stitch_gaps = []
            stitched_starts = []
            sections_summary = []
            combined_paired_lfp_pts = []
            combined_paired_lfp_meta = None
            combined_overrange_cnt = 0

            total_expected_pkts = 0
            total_received_pkts = 0
            total_missing_pkts = 0
            total_missing_dur_s = 0.0
            any_sqc_flag = False
            sqc_channels = []

            sample_offset = 0
            cum_wall_s = 0.0

            for m_idx, sec in enumerate(sec_sorted):
                c_obj = sec["ch_obj"]
                sec_arr = cls.safe_float_signal_array(
                    c_obj.get("TimeDomainData")
                )
                sec_td = sec_arr.tolist()
                n_sec = len(sec_td)
                if n_sec == 0:
                    continue

                sec_integ = (
                    c_obj.get("Integrity")
                    if isinstance(c_obj.get("Integrity"), dict)
                    else {}
                )
                sec_ticks_ms = cls._parse_csv_ints(c_obj.get("TicksInMses"))
                sec_psizes = cls._parse_csv_ints(c_obj.get("GlobalPacketSizes"))
                sec_gseqs = cls._parse_csv_ints(c_obj.get("GlobalSequences"))
                rec_lbl = sec["rec_label"]
                dt_key = sec["dt_key"]
                short_t = cls._short_utc_time(dt_key)

                # If m_idx >= 1, compute the inter-recording pause between sec
                # m_idx-1 and sec m_idx
                inter_gap_ms = 0.0
                if m_idx >= 1:
                    prev_sec = sec_sorted[m_idx - 1]
                    prev_obj = prev_sec["ch_obj"]
                    prev_fs = cls.safe_sample_rate_hz(
                        prev_obj.get("SampleRateInHz"), default=fs
                    )
                    prev_ticks = cls._parse_csv_ints(
                        prev_obj.get("TicksInMses")
                    )
                    prev_psizes = cls._parse_csv_ints(
                        prev_obj.get("GlobalPacketSizes")
                    )
                    prev_t1 = (
                        cls._finite_scalar(prev_ticks[-1])
                        if prev_ticks
                        else None
                    )
                    sec_t0 = (
                        cls._finite_scalar(sec_ticks_ms[0])
                        if sec_ticks_ms
                        else None
                    )
                    if (
                        prev_t1 is not None
                        and sec_t0 is not None
                        and sec_t0 >= prev_t1
                    ):
                        ps_f = (
                            cls._finite_scalar(prev_psizes[-1])
                            if prev_psizes
                            else None
                        )
                        last_psize = ps_f if ps_f is not None else 250.0
                        prev_end_ms = prev_t1 + (last_psize / prev_fs) * 1000.0
                        raw_gap_ms = sec_t0 - prev_end_ms
                        inter_gap_ms = (
                            max(0.0, raw_gap_ms)
                            if (
                                np.isfinite(prev_end_ms)
                                and np.isfinite(raw_gap_ms)
                            )
                            else 0.0
                        )
                    else:
                        try:
                            t0_dt = pd.to_datetime(prev_sec["dt_key"])
                            t1_dt = pd.to_datetime(dt_key)
                            prev_seg_info = (
                                cls.compute_timedomain_segments_and_gaps(
                                    prev_obj
                                )
                            )
                            inter_gap_ms = max(
                                0.0,
                                (
                                    (t1_dt - t0_dt).total_seconds()
                                    - float(
                                        prev_seg_info.get("wall_dur_s", 0.0)
                                    )
                                )
                                * 1000.0,
                            )
                        except (ValueError, TypeError, OverflowError, KeyError):
                            inter_gap_ms = 0.0

                    # Ensure at least 1 sample of separation if two separate
                    # sessions were stitched
                    if inter_gap_ms <= 0.0:
                        inter_gap_ms = round(1000.0 / fs, 1)

                    inter_gap_s = round(inter_gap_ms / 1000.0, 2)
                    wall_stitch_pos_s = round(cum_wall_s, 3)

                    stitch_gap_entry = {
                        "type": "recording_stitch",
                        "sample_idx": int(sample_offset),
                        "time_s": round(sample_offset / fs, 3),
                        "gap_ms": round(inter_gap_ms, 1),
                        "inter_gap_ms": round(inter_gap_ms, 1),
                        "inter_gap_s": inter_gap_s,
                        "missing_ms": 0.0,
                        "missing_packets": max(
                            1, int(round(inter_gap_ms / 1000.0))
                        ),
                        "rec_label": rec_lbl,
                        "rec_datetime": dt_key,
                        "short_time": short_t,
                    }
                    combined_stitch_gaps.append(stitch_gap_entry)
                    stitched_starts.append(
                        {
                            "sample_idx": int(sample_offset),
                            "raw_t_sec": round(sample_offset / fs, 3),
                            "wall_start_s": wall_stitch_pos_s,
                            "wall_t_sec": wall_stitch_pos_s,
                            "inter_gap_s": inter_gap_s,
                            "rec_label": rec_lbl,
                            "short_time": short_t,
                            "rec_datetime": dt_key,
                        }
                    )

                sec_wall_start_s = round(cum_wall_s, 3)

                # Shift and preserve all intra-section stimulation-switch and
                # packet-drop gaps
                sec_internal_missing_s = 0.0
                for g in sec_integ.get("stim_switch_gaps", []):
                    if isinstance(g, dict):
                        g_idx = int(g.get("sample_idx", 0))
                        if 0 < g_idx < n_sec:
                            g_shifted = dict(g)
                            g_shifted["sample_idx"] = sample_offset + g_idx
                            g_shifted["time_s"] = round(
                                (sample_offset + g_idx) / fs, 3
                            )
                            g_shifted["section_rec_label"] = rec_lbl
                            combined_stim_gaps.append(g_shifted)
                            sec_internal_missing_s += (
                                float(g.get("missing_ms", 0.0)) / 1000.0
                            )

                for g in sec_integ.get("packet_drop_gaps", []):
                    if isinstance(g, dict):
                        g_idx = int(g.get("sample_idx", 0))
                        if 0 < g_idx < n_sec:
                            g_shifted = dict(g)
                            g_shifted["sample_idx"] = sample_offset + g_idx
                            g_shifted["time_s"] = round(
                                (sample_offset + g_idx) / fs, 3
                            )
                            g_shifted["section_rec_label"] = rec_lbl
                            combined_pkt_gaps.append(g_shifted)
                            m_pkts = int(g.get("missing_packets", 1))
                            m_dur = float(g.get("missing_ms", 0.0)) / 1000.0
                            total_missing_pkts += m_pkts
                            total_missing_dur_s += m_dur
                            sec_internal_missing_s += m_dur

                total_expected_pkts += int(
                    sec_integ.get("expected_packets", len(sec_ticks_ms))
                )
                total_received_pkts += int(
                    sec_integ.get("received_packets", len(sec_ticks_ms))
                )
                if sec_integ.get("sqc_artifact"):
                    any_sqc_flag = True
                    for sqc_c in sec_integ.get("sqc_channels", []):
                        if sqc_c not in sqc_channels:
                            sqc_channels.append(sqc_c)

                # Shift and append PairedLfp (2 Hz LFP + mA) points for this
                # section
                sec_plfp = c_obj.get("PairedLfp")
                if (
                    isinstance(sec_plfp, dict)
                    and sec_plfp.get("has_data")
                    and isinstance(sec_plfp.get("points"), list)
                ):
                    if combined_paired_lfp_meta is None:
                        combined_paired_lfp_meta = dict(sec_plfp)
                    combined_overrange_cnt += int(
                        sec_plfp.get("overrange_count", 0)
                    )
                    for pt_i, pt in enumerate(sec_plfp["points"]):
                        if not isinstance(pt, dict):
                            continue
                        pt_s = dict(pt)
                        pt_s["sample_idx"] = round(
                            float(pt.get("sample_idx", 0.0)) + sample_offset, 3
                        )
                        if pt_i == 0 and len(combined_paired_lfp_pts) > 0:
                            pt_s["gap_before"] = True
                        combined_paired_lfp_pts.append(pt_s)

                combined_td.extend(sec_td)
                if sec_ticks_ms:
                    combined_ticks_ms.extend(sec_ticks_ms)
                if sec_gseqs:
                    combined_gseq.extend(sec_gseqs)
                if sec_psizes:
                    combined_gpsize.extend(sec_psizes)

                sec_stored_s = n_sec / fs
                cum_wall_s += sec_stored_s + sec_internal_missing_s
                sections_summary.append(
                    {
                        "rec_label": rec_lbl,
                        "rec_datetime": dt_key,
                        "short_time": short_t,
                        "stored_dur_s": round(sec_stored_s, 2),
                        "internal_missing_s": round(sec_internal_missing_s, 2),
                        "wall_start_s": sec_wall_start_s,
                        "wall_end_s": round(cum_wall_s, 3),
                    }
                )
                sample_offset += n_sec

            first_obj = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in sec_sorted[0]["ch_obj"].items()
            }
            src_rids = list(
                dict.fromkeys(
                    str(r_tok)
                    for sec_entry in sec_sorted
                    for r_tok in (
                        *(sec_entry["ch_obj"].get("_source_record_ids") or []),
                        sec_entry["ch_obj"].get("_record_id"),
                    )
                    if r_tok
                )
            )
            first_obj.pop("_source_cohort", None)
            if src_rids:
                first_obj["_source_record_ids"] = src_rids
            comb_arr = np.ascontiguousarray(combined_td, dtype=np.float64)
            comb_arr.setflags(write=False)
            first_obj["TimeDomainData"] = comb_arr
            first_obj["TicksInMses"] = ",".join(
                str(x) for x in combined_ticks_ms
            )
            first_obj["GlobalSequences"] = ",".join(
                str(x) for x in combined_gseq
            )
            first_obj["GlobalPacketSizes"] = ",".join(
                str(x) for x in combined_gpsize
            )
            first_obj["SampleRateInHz"] = fs
            first_obj["BaseChannel"] = base_ch
            first_obj["StitchedRecordingStarts"] = stitched_starts
            first_obj["StitchedSectionsSummary"] = sections_summary
            if combined_paired_lfp_meta is not None and combined_paired_lfp_pts:
                stitched_plfp = dict(combined_paired_lfp_meta)
                stitched_plfp["points"] = combined_paired_lfp_pts
                stitched_plfp["overrange_count"] = int(combined_overrange_cnt)
                stitched_plfp["has_data"] = True
                first_obj["PairedLfp"] = stitched_plfp

            tot_stitch_s = (
                sum(
                    float(
                        g.get(
                            "inter_gap_ms",
                            g.get("gap_ms", g.get("missing_ms", 0.0)),
                        )
                    )
                    for g in combined_stitch_gaps
                )
                / 1000.0
            )
            badge_parts = [
                f"{len(sections_summary)} Recs Stitched "
                f"({tot_stitch_s:.1f}s inter-rec pause)"
            ]
            if combined_stim_gaps:
                tot_stim_s = (
                    sum(
                        float(g.get("missing_ms", 0.0))
                        for g in combined_stim_gaps
                    )
                    / 1000.0
                )
                badge_parts.append(f"Stim-Switch Gap ({tot_stim_s:.1f}s)")
            if total_missing_pkts > 0:
                badge_parts.append(
                    f"{total_missing_pkts} pkt drop "
                    f"({total_missing_dur_s:.2f}s)"
                )
            if any_sqc_flag:
                badge_parts.append("SQC Artifact Flagged")

            first_obj["Integrity"] = {
                "is_complete": False,
                "status_badge": " | ".join(badge_parts),
                "expected_packets": total_expected_pkts,
                "received_packets": total_received_pkts,
                "missing_packets": total_missing_pkts,
                "missing_duration_s": round(total_missing_dur_s, 3),
                "recording_stitch_gaps": combined_stitch_gaps,
                "stim_switch_gaps": combined_stim_gaps,
                "packet_drop_gaps": combined_pkt_gaps,
                "sqc_artifact": any_sqc_flag,
                "sqc_channels": sqc_channels,
                "total_samples": len(combined_td),
                "fs_hz": fs,
            }
            stitched_record[base_ch] = first_obj

        return [stitched_record]

    @staticmethod
    def reconstruct_indefinite_streaming_virtual_rings(
        brainsense_td_data: list,
    ) -> list:
        """Reconstruct virtual adjacent ring channels for IndefiniteStreaming.

        Derives adjacent ring channels (`0-1`, `1-2`, `2-3`) in `250 Hz µV`
        from the three simultaneously sampled wide bipolar channels (`0-3`,
        `1-3`, `0-2`) per hemisphere via Kirchhoff's Voltage Law, matching
        the Perceive Toolbox (`perceive.m`; Thenaisie et al., *J. Neural
        Eng.* 2021):
          - `0-1-{Side} (Virtual)` = `ch(0-3) - ch(1-3)` (`V0 - V1` in `µV`)
          - `1-2-{Side} (Virtual)` = `ch(0-2) - ch(0-3) + ch(1-3)` (`V1 - V2`)
          - `2-3-{Side} (Virtual)` = `ch(0-3) - ch(0-2)` (`V2 - V3` in `µV`)

        Only applicable to `IndefiniteStreaming` where `0-3`, `1-3`, and `0-2`
        share the same hardware packet clock (`250 Hz`).

        Args:
            brainsense_td_data: List of `250 Hz µV` `IndefiniteStreaming`
                channel-grouped record dictionaries.

        Returns:
            New list of `250 Hz µV` record dictionaries augmented with
            synthesized `Virtual` adjacent bipolar ring channels.
        """
        if not brainsense_td_data or not isinstance(brainsense_td_data, list):
            return brainsense_td_data

        out_records = []
        for rec in brainsense_td_data:
            if not isinstance(rec, dict):
                out_records.append(rec)
                continue

            new_rec = {
                k: copy.deepcopy(v)
                for k, v in rec.items()
                if not (isinstance(v, dict) and v.get("VirtualMontage"))
            }
            # Partition wide-ring channels into simultaneous recording cohorts
            # keyed by (prefix, bracket_suffix, src_cohort, occ_idx) so shared
            # timestamps never overwrite #1 with #2 or mix separate recordings.
            cohorts_by_side: dict[
                str,
                dict[
                    tuple[str, str, tuple[Any, ...], int],
                    dict[str, tuple[str, dict[str, Any]]],
                ],
            ] = {"Left": {}, "Right": {}}
            occ_counts: dict[tuple[str, str, tuple[Any, ...], str], int] = {}
            for k, v in new_rec.items():
                if (
                    k == "key"
                    or not isinstance(v, dict)
                    or "TimeDomainData" not in v
                ):
                    continue
                b_ch = re.sub(
                    r"\s+#\d+$",
                    "",
                    str(v.get("BaseChannel") or k.split(" [")[0]).strip(),
                )
                if b_ch not in (
                    "0-3-Left",
                    "1-3-Left",
                    "0-2-Left",
                    "0-3-Right",
                    "1-3-Right",
                    "0-2-Right",
                ):
                    continue
                side_k = "Left" if b_ch.endswith("-Left") else "Right"
                k_pos = k.find(b_ch)
                prefix = k[:k_pos] if k_pos > 0 else ""
                raw_tail = k[k_pos + len(b_ch) :] if k_pos >= 0 else ""
                bracket_suffix = re.sub(r"\s+#\d+$", "", raw_tail)
                src_cohort = tuple(v.get("_source_cohort") or ())
                occ_key = (prefix, bracket_suffix, src_cohort, b_ch)
                occ_idx = occ_counts.get(occ_key, 0)
                occ_counts[occ_key] = occ_idx + 1
                cohort_key = (prefix, bracket_suffix, src_cohort, occ_idx)
                cohorts_by_side[side_k].setdefault(cohort_key, {})[b_ch] = (
                    k,
                    v,
                )

            for side in ("Left", "Right"):
                k_03 = f"0-3-{side}"
                k_13 = f"1-3-{side}"
                k_02 = f"0-2-{side}"
                for (
                    prefix,
                    bracket_suffix,
                    _,
                    _,
                ), base_map in cohorts_by_side[side].items():
                    has_03 = k_03 in base_map
                    has_13 = k_13 in base_map
                    has_02 = k_02 in base_map
                    if not has_03 or (not has_13 and not has_02):
                        continue

                    _, obj_03 = base_map[k_03]
                    arr_03 = StreamingProcessor.safe_float_signal_array(
                        obj_03.get("TimeDomainData")
                    )
                    arr_13 = (
                        StreamingProcessor.safe_float_signal_array(
                            base_map[k_13][1].get("TimeDomainData")
                        )
                        if has_13
                        else None
                    )
                    arr_02 = (
                        StreamingProcessor.safe_float_signal_array(
                            base_map[k_02][1].get("TimeDomainData")
                        )
                        if has_02
                        else None
                    )

                    lengths = [len(arr_03)]
                    if arr_13 is not None:
                        lengths.append(len(arr_13))
                    if arr_02 is not None:
                        lengths.append(len(arr_02))
                    min_n = min(lengths)
                    if min_n <= 0:
                        continue

                    arr_03 = arr_03[:min_n]
                    if arr_13 is not None:
                        arr_13 = arr_13[:min_n]
                    if arr_02 is not None:
                        arr_02 = arr_02[:min_n]

                    # Kirchhoff linear combinations for adjacent ring pairs
                    virt_defs: list[tuple[str, Any, str, tuple[str, ...]]] = []
                    if arr_13 is not None:
                        virt_defs.append(
                            (
                                f"0-1-{side} (Virtual)",
                                arr_03 - arr_13,
                                f"(0-3-{side}) - (1-3-{side})",
                                (k_03, k_13),
                            )
                        )
                    if arr_13 is not None and arr_02 is not None:
                        virt_defs.append(
                            (
                                f"1-2-{side} (Virtual)",
                                arr_02 - arr_03 + arr_13,
                                f"(0-2-{side}) - (0-3-{side}) + (1-3-{side})",
                                (k_02, k_03, k_13),
                            )
                        )
                    if arr_02 is not None:
                        virt_defs.append(
                            (
                                f"2-3-{side} (Virtual)",
                                arr_03 - arr_02,
                                f"(0-3-{side}) - (0-2-{side})",
                                (k_03, k_02),
                            )
                        )

                    for (
                        virt_base,
                        virt_arr,
                        formula_str,
                        req_src_keys,
                    ) in virt_defs:
                        src_v_ids = list(
                            dict.fromkeys(
                                str(r_tok)
                                for k_src in req_src_keys
                                for r_tok in (
                                    *(
                                        base_map[k_src][1].get(
                                            "_source_record_ids"
                                        )
                                        or []
                                    ),
                                    base_map[k_src][1].get("_record_id"),
                                )
                                if r_tok
                            )
                        )
                        base_virt_key = f"{prefix}{virt_base}{bracket_suffix}"
                        virt_key = base_virt_key
                        if virt_key in new_rec:
                            dup_n = 2
                            while f"{base_virt_key} #{dup_n}" in new_rec:
                                dup_n += 1
                            virt_key = f"{base_virt_key} #{dup_n}"
                        virt_obj = copy.deepcopy(obj_03)
                        virt_obj.pop("_record_id", None)
                        if src_v_ids:
                            virt_obj["_source_record_ids"] = src_v_ids
                        virt_obj["TimeDomainData"] = np.round(
                            virt_arr, 6
                        ).tolist()
                        virt_obj["BaseChannel"] = virt_base
                        virt_obj["VirtualMontage"] = True
                        virt_obj["VirtualFormula"] = formula_str
                        if isinstance(virt_obj.get("Integrity"), dict):
                            virt_obj["Integrity"]["total_samples"] = int(min_n)
                        new_rec[virt_key] = virt_obj

            out_records.append(new_rec)

        return out_records

    @classmethod
    def apply_bandpass_filter(
        cls, brainsense_td_data, bandpass_filter: dict
    ) -> list:
        """
        Apply a bandpass filter to all TimeDomainData sequences in
        brainsense_td_data.

        Args:
            brainsense_td_data (list): List of dicts, each with `'key'` and
                per-channel data dictionaries.
            bandpass_filter (dict): Dict with keys 'low_freq', 'high_freq',
                'filter_order'.

        Returns:
            list: Modified brainsense_td_data with filtered TimeDomainData.
        """
        if not bandpass_filter or not isinstance(bandpass_filter, dict):
            return brainsense_td_data

        required_keys = {"low_freq", "high_freq", "filter_order"}
        if not required_keys.issubset(bandpass_filter.keys()):
            return brainsense_td_data

        low = bandpass_filter["low_freq"]
        high = bandpass_filter["high_freq"]
        order = bandpass_filter["filter_order"]

        # Group gap-free channels sharing (n_samples, fs) for 2D SIMD batching
        contiguous_batches: dict[
            tuple[int, float], list[tuple[dict, np.ndarray]]
        ] = {}

        for record in brainsense_td_data:
            channel_keys = [k for k in record if k != "key"]
            for side in channel_keys:
                if not isinstance(record[side], dict):
                    continue
                seq = record[side].get("TimeDomainData")
                fs = cls.safe_sample_rate_hz(
                    record[side].get("SampleRateInHz"), default=0.0
                )
                if (
                    seq is not None
                    and isinstance(seq, (list, np.ndarray))
                    and fs > 0.0
                    and len(seq) > 0
                    and low < high
                ):
                    try:
                        seg_info = cls.compute_timedomain_segments_and_gaps(
                            record[side]
                        )
                        gaps = seg_info.get("gaps", [])
                        if gaps and not record[side].get("ConcatenateGaps"):
                            arr_full = np.asarray(seq, dtype=np.float64).copy()
                            for seg in seg_info.get("segments", []):
                                s0, s1 = (
                                    int(seg["sample_start"]),
                                    int(seg["sample_end"]),
                                )
                                if (s1 - s0) >= 4:
                                    try:
                                        arr_full[s0:s1] = cls.bandpass(
                                            arr_full[s0:s1],
                                            fs,
                                            low,
                                            high,
                                            order=order,
                                        )
                                    except (
                                        ValueError,
                                        TypeError,
                                        RuntimeError,
                                    ):
                                        arr_full[s0:s1] = arr_full[
                                            s0:s1
                                        ] - float(np.mean(arr_full[s0:s1]))
                                elif (s1 - s0) > 1:
                                    arr_full[s0:s1] = arr_full[s0:s1] - float(
                                        np.mean(arr_full[s0:s1])
                                    )
                            arr_full.setflags(write=False)
                            record[side]["TimeDomainData"] = arr_full
                        else:
                            arr_1d = np.asarray(seq, dtype=np.float64)
                            if np.all(np.isfinite(arr_1d)):
                                batch_key = (int(arr_1d.size), float(fs))
                                contiguous_batches.setdefault(
                                    batch_key, []
                                ).append((record[side], arr_1d))
                            else:
                                bp_arr = np.ascontiguousarray(
                                    cls.bandpass(
                                        arr_1d, fs, low, high, order=order
                                    ),
                                    dtype=np.float64,
                                )
                                bp_arr.setflags(write=False)
                                record[side]["TimeDomainData"] = bp_arr
                    except (
                        ValueError,
                        TypeError,
                        RuntimeError,
                        KeyError,
                        OverflowError,
                    ):
                        pass

        for (_, fs_val), items in contiguous_batches.items():
            try:
                if len(items) == 1:
                    ch_dict, arr_1d = items[0]
                    bp_arr = np.ascontiguousarray(
                        cls.bandpass(arr_1d, fs_val, low, high, order=order),
                        dtype=np.float64,
                    )
                    bp_arr.setflags(write=False)
                    ch_dict["TimeDomainData"] = bp_arr
                else:
                    mat_2d = np.vstack([arr_1d for _, arr_1d in items])
                    filt_2d = cls.bandpass_batch_2d(
                        mat_2d, fs_val, low, high, order=order
                    )
                    for row_i, (ch_dict, _) in enumerate(items):
                        bp_arr = np.ascontiguousarray(
                            filt_2d[row_i], dtype=np.float64
                        )
                        bp_arr.setflags(write=False)
                        ch_dict["TimeDomainData"] = bp_arr
            except (ValueError, TypeError, RuntimeError, KeyError):
                for ch_dict, arr_1d in items:
                    try:
                        bp_arr = np.ascontiguousarray(
                            cls.bandpass(
                                arr_1d, fs_val, low, high, order=order
                            ),
                            dtype=np.float64,
                        )
                        bp_arr.setflags(write=False)
                        ch_dict["TimeDomainData"] = bp_arr
                    except (
                        ValueError,
                        TypeError,
                        RuntimeError,
                        KeyError,
                        OverflowError,
                    ):
                        pass
        return brainsense_td_data

    @classmethod
    def apply_pats_ecg_removal(
        cls, brainsense_td_data, params: dict = None
    ) -> dict:
        """Apply PATS cardiac ECG artifact removal with 3-tier Pre-Flight Gate.

        Screens each `250 Hz µV` `BrainSenseTimeDomain` channel with an
        automated 3-tier cardiac quality gate (`CLEAN`, `BORDERLINE`,
        `CONTAMINATED`) and applies Probabilistic Adaptive Template Subtraction
        (PATS) state-space Kalman-RTS cardiac template subtraction in `µV`
        (Petersen et al., *IEEE Access* 2020; Stam et al., *Clin.
        Neurophysiol.* 2023).

        Args:
            brainsense_td_data (list): List of `250 Hz µV`
                `BrainSenseTimeDomain` record dictionaries to screen and
                denoise.
            params: Optional PATS parameter dictionary (`fp1`/`fp2` in `Hz`,
                `thr`, `refractory_sec`, `template_mode`, `template_gain`,
                `apply_subtraction`, `channel_decisions`).

        Returns:
            Dictionary with `timedomain_data` (cleaned `250 Hz µV` records),
            `gate_summaries`, `ecg_artifacts` (`µV`), `diagnostics`, and sorted
            `components`.
        """
        if params is None:
            params = {}

        apply_sub = params.get("apply_subtraction", None)
        channel_decisions = params.get("channel_decisions", None)
        fp1 = float(params.get("fp1", 5.0))
        fp2 = float(params.get("fp2", 12.0))
        thr = float(params.get("thr", 0.20))
        refractory_sec = float(params.get("refractory_sec", 0.40))
        fast_mode = bool(params.get("fast_mode", True))
        template_mode = str(params.get("template_mode", "continuous"))
        template_gain = float(params.get("template_gain", 1.0))

        results = []
        gate_summaries = {}
        ecg_artifacts = {}
        diagnostics = {}
        components = []

        for record in brainsense_td_data:
            rec_copy: dict[str, Any] = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in record.items()
            }
            key = rec_copy.get("key", "Rec")
            for ch_name, ch_obj in list(rec_copy.items()):
                if ch_name == "key":
                    continue
                s_data = None
                fs = 250.0
                if isinstance(ch_obj, dict):
                    s_data = ch_obj.get("TimeDomainData")
                    if s_data is None:
                        s_data = ch_obj.get("data")
                    fs = cls.safe_sample_rate_hz(
                        ch_obj.get("SampleRateInHz"), default=250.0
                    )
                elif ch_name in ("data", "TimeDomainData"):
                    s_data = ch_obj
                    fs = cls.safe_sample_rate_hz(
                        rec_copy.get("SampleRateInHz"), default=250.0
                    )

                raw_arr = (
                    cls.safe_float_signal_array(s_data)
                    if isinstance(s_data, (list, np.ndarray))
                    else np.empty(0, dtype=np.float64)
                )
                lo_req = max(1.0, min(fp1, fp2 - 1.0))
                if (
                    raw_arr.size > max(16, int(np.ceil(fs * 2.0)))
                    and (fs * 0.45) > lo_req
                ):
                    sig_fp = cls._signal_cache_fingerprint(raw_arr, fs)
                    pats_cache_key = (
                        sig_fp,
                        round(fp1, 4),
                        round(fp2, 4),
                        round(thr, 4),
                        round(refractory_sec, 4),
                        bool(fast_mode),
                        str(template_mode),
                        round(template_gain, 4),
                    )
                    cached_pats = cls._cache_get(
                        cls._PATS_CHANNEL_CACHE, pats_cache_key
                    )
                    if cached_pats is not None:
                        cached_gate, cached_clean, cached_ecg = cached_pats
                        gate = dict(cached_gate)
                        cand_clean = cached_clean.copy()
                        ecg_trace = cached_ecg.copy()
                    else:
                        gate = preflight_ecg_gate(
                            raw_arr,
                            fs=fs,
                            fp1=fp1,
                            fp2=fp2,
                            thr=thr,
                            refractory_sec=refractory_sec,
                        )
                        if gate["num_peaks"] >= 3:
                            pats_res = run_pats(
                                raw_arr,
                                gate["r_peaks"],
                                fs=fs,
                                variant=4,
                                fast_mode=fast_mode,
                                template_mode=template_mode,
                                template_gain=template_gain,
                            )
                            cand_clean = pats_res["clean_signal"]
                            ecg_trace = pats_res["ecg_estimate"]
                        else:
                            cand_clean = raw_arr.copy()
                            ecg_trace = np.zeros_like(raw_arr)
                        cls._cache_put(
                            cls._PATS_CHANNEL_CACHE,
                            pats_cache_key,
                            (
                                copy.deepcopy(gate),
                                cand_clean.copy(),
                                ecg_trace.copy(),
                            ),
                        )

                    ch_id = f"{key}|{ch_name}"
                    gate_summaries[ch_id] = gate
                    components.append(f"{ch_id}|PATS_ECG")

                    # Authoritative Clinical Decision:
                    # Per-channel selection ('channel_decisions') takes top
                    # precedence, followed by global
                    # 'apply_subtraction'; if neither is provided (initial
                    # pass), use per-channel advisory gate.
                    if isinstance(channel_decisions, dict) and (
                        ch_id in channel_decisions
                        or ch_name in channel_decisions
                    ):
                        should_subtract = bool(
                            channel_decisions[ch_id]
                            if ch_id in channel_decisions
                            else channel_decisions[ch_name]
                        )
                    elif apply_sub is not None:
                        should_subtract = bool(apply_sub)
                    else:
                        should_subtract = bool(gate["gate_passed"])
                    final_sig = cand_clean if should_subtract else raw_arr

                    clean_sig = np.ascontiguousarray(
                        final_sig, dtype=np.float64
                    )
                    clean_sig.setflags(write=False)
                    raw_ro = np.ascontiguousarray(raw_arr, dtype=np.float64)
                    raw_ro.setflags(write=False)
                    cand_ro = np.ascontiguousarray(cand_clean, dtype=np.float64)
                    cand_ro.setflags(write=False)
                    ecg_ro = np.ascontiguousarray(ecg_trace, dtype=np.float64)
                    ecg_ro.setflags(write=False)
                    ecg_artifacts[ch_id] = ecg_ro

                    diagnostics[ch_id] = {
                        "raw_signal": raw_ro,
                        "clean_signal": cand_ro,
                        "ecg_artifact": ecg_ro,
                        "r_peaks": gate["r_peaks"].tolist()
                        if isinstance(gate.get("r_peaks"), np.ndarray)
                        else gate.get("r_peaks", []),
                        "heart_rate_bpm": float(
                            gate.get("heart_rate_bpm", 0.0)
                        ),
                        "autocorr_max": float(gate.get("autocorr_max", 0.0)),
                        "rr_cv_percent": float(gate.get("rr_cv", 0.0)) * 100.0,
                        "kurtosis": float(gate.get("kurtosis", 0.0)),
                        "gate_passed": bool(gate.get("gate_passed", False)),
                        "applied": bool(should_subtract),
                        "fs": float(fs),
                        "template_mode": template_mode,
                        "template_gain": template_gain,
                    }

                    if isinstance(ch_obj, dict):
                        if "TimeDomainData" in ch_obj:
                            ch_obj["TimeDomainData"] = clean_sig
                        if "data" in ch_obj:
                            ch_obj["data"] = clean_sig
                        ch_obj["ECGArtifact"] = ecg_ro
                        ch_obj["ECGGateResult"] = gate
                    else:
                        rec_copy[ch_name] = clean_sig
                        rec_copy["ECGArtifact"] = ecg_ro
                        rec_copy["ECGGateResult"] = gate

            results.append(rec_copy)

        return {
            "timedomain_data": results,
            "gate_summaries": gate_summaries,
            "ecg_artifacts": ecg_artifacts,
            "diagnostics": diagnostics,
            "components": sorted(components),
        }

    @classmethod
    def apply_stim_artifact_removal(
        cls, brainsense_td_data, params: dict = None
    ) -> dict:
        r"""Apply PARRM or Notch stimulation artifact removal to 250 Hz streams.

        Implements Period-based Artifact Reconstruction and Removal Method
        (PARRM; Dastin-van Rijn et al., *Cell Rep. Methods* 2021) on
        `250 Hz µV` `BrainSenseTimeDomain` signals:
          - Estimates exact stimulation period $T = f_s / f_{\text{stim}}$
            (with `f_s = 250 Hz` and `f_stim` in `Hz`) to sub-sample precision
            via penalized harmonic regression and Nelder-Mead simplex search.
          - Applies an edge-corrected modulo-$T$ periodic kernel averaging
            pulses across $\pm W$ seconds while omitting immediate neighbors
            ($|t| \le \delta_{\text{omit}}$) to preserve neural LFP (`µV`).
          - **Gap-Safe Segment Execution**: Denoises contiguous segments
            independently across intra-recording packet drops or stimulation
            switches when `ConcatenateGaps` is False.

        Args:
            brainsense_td_data (list): List of `250 Hz µV`
                `BrainSenseTimeDomain` record dictionaries.
            params: Optional configuration dictionary specifying `method`
                (`"parrm"` or `"notch"`), `stim_freq_mode`, `stim_freq_hz`
                (`Hz`), `win_time_sec`, `skip_time_sec`, `per_dist`,
                `direction`, and `channel_decisions`.

        Returns:
            Dictionary containing denoised `250 Hz µV` `timedomain_data`
            records, per-channel PARRM/Notch `diagnostics` (periods, aliased
            peaks in `Hz`, attenuation in `dB`), and sorted `components`.
        """
        if params is None:
            params = {}

        stim_freq_mode = (
            str(params.get("stim_freq_mode", "auto")).strip().lower()
        )
        manual_stim_freq_hz = float(params.get("stim_freq_hz", 130.0) or 130.0)
        candidate_rates = list(
            params.get("candidate_rates_hz") or [130.0, 125.0]
        )
        only_when_observed = bool(params.get("only_when_observed", True))
        raw_decisions = params.get("channel_decisions")
        channel_decisions: dict[str, Any] = (
            raw_decisions if isinstance(raw_decisions, dict) else {}
        )
        raw_sel_peaks = params.get("selected_peaks_by_channel")
        selected_peaks_by_channel: dict[str, Any] = (
            raw_sel_peaks if isinstance(raw_sel_peaks, dict) else {}
        )

        # PARRM parameters
        win_time_sec = float(params.get("win_time_sec", 2.0))
        skip_time_sec = float(params.get("skip_time_sec", 0.02))
        per_dist = float(params.get("per_dist", 0.02))
        direction = str(params.get("direction", "both")).strip().lower()
        refine_period = bool(params.get("refine_period", True))

        results = []
        diagnostics = {}
        stim_artifacts = {}

        for record in brainsense_td_data or []:
            if not isinstance(record, dict):
                results.append(record)
                continue
            rec_copy: dict[str, Any] = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in record.items()
            }
            key = rec_copy.get("key", "Rec")
            for ch_name, ch_obj in list(rec_copy.items()):
                if ch_name == "key":
                    continue
                s_data = None
                fs = 250.0
                paired_rate_hz = None
                if isinstance(ch_obj, dict):
                    s_data = ch_obj.get("TimeDomainData")
                    if s_data is None:
                        s_data = ch_obj.get("data")
                    fs = cls.safe_sample_rate_hz(
                        ch_obj.get("SampleRateInHz"), default=250.0
                    )
                    plfp = ch_obj.get("PairedLfp")
                    if isinstance(plfp, dict) and plfp.get("rate_hz"):
                        paired_rate_hz = cls._finite_scalar(plfp["rate_hz"])
                elif ch_name in ("data", "TimeDomainData"):
                    s_data = ch_obj
                    fs = cls.safe_sample_rate_hz(
                        rec_copy.get("SampleRateInHz"), default=250.0
                    )

                raw_arr = (
                    cls.safe_float_signal_array(s_data)
                    if isinstance(s_data, (list, np.ndarray))
                    else np.empty(0, dtype=np.float64)
                )
                if raw_arr.size < max(16, int(np.ceil(fs * 1.0))):
                    continue
                ch_id = f"{key}|{ch_name}"
                ch_candidates = list(candidate_rates)
                if (
                    paired_rate_hz
                    and paired_rate_hz > 0
                    and paired_rate_hz not in ch_candidates
                ):
                    ch_candidates.insert(0, paired_rate_hz)

                det_info = auto_detect_stim_frequency(
                    raw_arr,
                    fs=fs,
                    candidate_rates_hz=ch_candidates,
                    default_rate_hz=manual_stim_freq_hz,
                )
                detected_peaks = list(det_info.get("detected_peaks") or [])
                artifact_suspected = bool(
                    det_info.get("artifact_suspected", False)
                )

                # Determine target frequencies to remove (supports multiple
                # selected narrowband/subharmonic peaks)
                user_sel_peaks = (
                    selected_peaks_by_channel.get(ch_id)
                    if ch_id in selected_peaks_by_channel
                    else selected_peaks_by_channel.get(ch_name)
                )
                if stim_freq_mode == "manual":
                    raw_targets = [float(manual_stim_freq_hz)]
                elif (
                    isinstance(user_sel_peaks, (list, tuple))
                    and len(user_sel_peaks) > 0
                ):
                    raw_targets = [
                        float(f) for f in user_sel_peaks if float(f) > 0.0
                    ]
                elif detected_peaks:
                    raw_targets = [
                        float(p["freq_hz"]) for p in detected_peaks[:2]
                    ]
                else:
                    raw_targets = [float(det_info["stim_freq_hz"])]

                # Deduplicate harmonics: a PARRM comb filter at subharmonic f_1
                # already notches k*f_1
                target_freqs_to_run = []
                for f_cand in raw_targets:
                    is_redundant_harmonic = False
                    for f_prev in target_freqs_to_run:
                        for k_h in (1, 2, 3, 4):
                            f_harm_fold = abs(
                                (k_h * f_prev) - round((k_h * f_prev) / fs) * fs
                            )
                            if abs(f_cand - f_harm_fold) <= 0.65:
                                is_redundant_harmonic = True
                                break
                        if is_redundant_harmonic:
                            break
                    if not is_redundant_harmonic:
                        target_freqs_to_run.append(f_cand)

                target_stim_hz = (
                    float(target_freqs_to_run[0])
                    if target_freqs_to_run
                    else float(manual_stim_freq_hz)
                )

                # Decide whether subtraction is applied to downstream pipeline
                if ch_id in channel_decisions or ch_name in channel_decisions:
                    should_apply = bool(
                        channel_decisions[ch_id]
                        if ch_id in channel_decisions
                        else channel_decisions[ch_name]
                    )
                elif stim_freq_mode == "manual":
                    should_apply = True
                elif isinstance(user_sel_peaks, (list, tuple)):
                    should_apply = len(user_sel_peaks) > 0
                elif only_when_observed:
                    should_apply = artifact_suspected
                else:
                    should_apply = True

                # Only run multi-stage Nelder-Mead period refinement when
                # artifact is suspected or PARRM is applied
                effective_refine = bool(
                    refine_period and (should_apply or artifact_suspected)
                )

                # Resolve intra-recording segments & gaps before cache lookup
                # so PARRM never serves stale cross-gap results.
                concat_gaps = bool(
                    isinstance(ch_obj, dict) and ch_obj.get("ConcatenateGaps")
                )
                segments = [(0, len(raw_arr))]
                gap_cache_sig: tuple = ()
                if isinstance(ch_obj, dict):
                    try:
                        seg_info = cls.compute_timedomain_segments_and_gaps(
                            ch_obj
                        )
                        gaps = seg_info.get("gaps", [])
                        if gaps and not concat_gaps:
                            seg_list = seg_info.get("segments", [])
                            parsed_segs = [
                                (
                                    int(
                                        s["sample_start"]
                                        if isinstance(s, dict)
                                        else s[0]
                                    ),
                                    int(
                                        s["sample_end"]
                                        if isinstance(s, dict)
                                        else s[1]
                                    ),
                                )
                                for s in seg_list
                            ]
                            valid_segs = [
                                (s0, s1) for s0, s1 in parsed_segs if s1 > s0
                            ]
                            if valid_segs:
                                segments = valid_segs
                            gap_cache_sig = tuple(
                                (
                                    int(g.get("sample_idx", -1)),
                                    round(float(g.get("missing_ms", 0.0)), 3),
                                    str(g.get("type", "")),
                                )
                                for g in gaps
                                if isinstance(g, dict)
                            )
                    except (ValueError, TypeError, KeyError, RuntimeError):
                        segments = [(0, len(raw_arr))]
                        gap_cache_sig = ()

                sig_fp = cls._signal_cache_fingerprint(raw_arr, fs)
                seg_cache_sig = tuple((int(s0), int(s1)) for s0, s1 in segments)
                cache_key = (
                    "parrm_v2",
                    sig_fp,
                    tuple(round(f, 4) for f in target_freqs_to_run),
                    round(win_time_sec, 4),
                    round(skip_time_sec, 4),
                    round(per_dist, 4),
                    direction,
                    effective_refine,
                    concat_gaps,
                    seg_cache_sig,
                    gap_cache_sig,
                )

                cached_stim = cls._cache_get(
                    cls._STIM_ARTIFACT_CHANNEL_CACHE, cache_key
                )
                meta: dict[str, Any] = {}
                if cached_stim is not None:
                    cached_clean, cached_art, cached_meta = cached_stim
                    cand_clean_arr = cached_clean.copy()
                    cand_art_arr = cached_art.copy()
                    meta = (
                        dict(cached_meta)
                        if isinstance(cached_meta, dict)
                        else cached_meta
                    )
                else:
                    cand_clean_arr = raw_arr.copy()
                    seg_meta: dict[str, Any] | None = None
                    all_aliased_targets = []
                    total_taps = 0
                    for s0, s1 in segments:
                        if (s1 - s0) < 32:
                            continue
                        seg_work = raw_arr[s0:s1].copy()
                        seg_first_meta = None
                        for f_idx, f_target in enumerate(target_freqs_to_run):
                            res_seg = run_parrm(
                                seg_work,
                                fs=fs,
                                stim_freq_hz=f_target,
                                win_time_sec=win_time_sec,
                                skip_time_sec=skip_time_sec,
                                per_dist=per_dist,
                                direction=direction,
                                refine_period=effective_refine,
                            )
                            seg_work = res_seg["clean_signal"]
                            if f_idx == 0:
                                seg_first_meta = {
                                    k: v
                                    for k, v in res_seg.items()
                                    if k
                                    not in (
                                        "clean_signal",
                                        "artifact_estimate",
                                        "filter_kernel",
                                    )
                                }
                            for af in res_seg.get("aliased_freqs_hz", []):
                                if not any(
                                    abs(float(af) - ex) < 0.25
                                    for ex in all_aliased_targets
                                ):
                                    all_aliased_targets.append(float(af))
                            if s0 == segments[0][0]:
                                total_taps += int(
                                    res_seg.get("active_tap_count", 0)
                                )
                        cand_clean_arr[s0:s1] = seg_work
                        if seg_first_meta is not None and (
                            seg_meta is None
                            or (s1 - s0) >= (segments[0][1] - segments[0][0])
                        ):
                            seg_meta = seg_first_meta

                    if seg_meta is None:
                        meta = {}
                    else:
                        meta = seg_meta
                    if all_aliased_targets:
                        meta["aliased_freqs_hz"] = sorted(all_aliased_targets)
                        if len(target_freqs_to_run) > 1 or len(segments) > 1:
                            pk_db_comb, mn_db_comb = (
                                _compute_peak_attenuation_db(
                                    raw_arr,
                                    cand_clean_arr,
                                    fs,
                                    meta["aliased_freqs_hz"],
                                )
                            )
                            meta["peak_atten_db"] = float(pk_db_comb)
                            meta["mean_atten_db"] = float(mn_db_comb)
                    if total_taps > 0:
                        meta["active_tap_count"] = total_taps
                    cand_art_arr = raw_arr - cand_clean_arr
                    cls._cache_put(
                        cls._STIM_ARTIFACT_CHANNEL_CACHE,
                        cache_key,
                        (
                            cand_clean_arr.copy(),
                            cand_art_arr.copy(),
                            copy.deepcopy(meta),
                        ),
                    )

                final_arr = cand_clean_arr if should_apply else raw_arr
                final_art_arr = (
                    cand_art_arr if should_apply else np.zeros_like(raw_arr)
                )
                clean_ro = np.ascontiguousarray(final_arr, dtype=np.float64)
                clean_ro.setflags(write=False)
                art_ro = np.ascontiguousarray(final_art_arr, dtype=np.float64)
                art_ro.setflags(write=False)
                raw_ro = np.ascontiguousarray(raw_arr, dtype=np.float64)
                raw_ro.setflags(write=False)
                cand_clean_ro = np.ascontiguousarray(
                    cand_clean_arr, dtype=np.float64
                )
                cand_clean_ro.setflags(write=False)
                cand_art_ro = np.ascontiguousarray(
                    cand_art_arr, dtype=np.float64
                )
                cand_art_ro.setflags(write=False)
                stim_artifacts[ch_id] = art_ro

                peak_db_val = (
                    max(0.0, float(meta.get("peak_atten_db", 0.0)))
                    if should_apply
                    else 0.0
                )
                mean_db_val = (
                    max(0.0, float(meta.get("mean_atten_db", 0.0)))
                    if should_apply
                    else 0.0
                )

                diagnostics[ch_id] = {
                    "method": "parrm",
                    "raw_signal": raw_ro,
                    "clean_signal": cand_clean_ro,
                    "final_signal": clean_ro,
                    "artifact_signal": cand_art_ro,
                    "fs": float(fs),
                    "stim_freq_mode": stim_freq_mode,
                    "stim_freq_hz": float(target_stim_hz),
                    "effective_freq_hz": float(
                        meta.get("effective_freq_hz", target_stim_hz)
                    ),
                    "aliased_peak_hz": float(
                        det_info.get("aliased_peak_hz", target_stim_hz)
                    ),
                    "prominence_ratio": float(
                        det_info.get("prominence_ratio", 1.0)
                    ),
                    "artifact_suspected": bool(artifact_suspected),
                    "detected_peaks": detected_peaks,
                    "removed_peaks_hz": [
                        round(float(f), 2) for f in target_freqs_to_run
                    ]
                    if should_apply
                    else [],
                    "seed_period": float(
                        meta.get("seed_period", fs / max(target_stim_hz, 1.0))
                    ),
                    "refined_period": float(
                        meta.get(
                            "refined_period", fs / max(target_stim_hz, 1.0)
                        )
                    ),
                    "active_tap_count": int(meta.get("active_tap_count", 0)),
                    "target_frequencies_hz": list(
                        meta.get(
                            "aliased_freqs_hz",
                            compute_aliased_stim_frequencies(
                                target_stim_hz, fs
                            ),
                        )
                    ),
                    "peak_atten_db": float(peak_db_val),
                    "candidate_peak_atten_db": max(
                        0.0, float(meta.get("peak_atten_db", 0.0))
                    ),
                    "mean_atten_db": float(mean_db_val),
                    "applied": bool(should_apply),
                }

                if isinstance(ch_obj, dict):
                    if "TimeDomainData" in ch_obj:
                        ch_obj["TimeDomainData"] = clean_ro
                    if "data" in ch_obj:
                        ch_obj["data"] = clean_ro
                    ch_obj["StimArtifact"] = art_ro
                else:
                    rec_copy[ch_name] = clean_ro
                    rec_copy["StimArtifact"] = art_ro

            results.append(rec_copy)

        return {
            "timedomain_data": results,
            "stim_artifacts": stim_artifacts,
            "diagnostics": diagnostics,
        }

    @classmethod
    def compute_inspector_welch_psd(cls, signal_array, fs: float):
        """
        Compute adaptive-window Welch Power Spectral Density (PSD) for the
        Unified Signal & Spectrum Inspector.
        Returns dict with keys: f, psd, nperseg, nfft, n_segs, win_sec, f_nyq.
        """
        sig = cls.safe_float_signal_array(signal_array)
        sig = sig[np.isfinite(sig)]
        fs = cls.safe_sample_rate_hz(fs, default=250.0)
        f_nyq = fs / 2.0
        if len(sig) < max(4, int(np.ceil(fs * 2.0))):
            return None
        cache_key = cls._signal_cache_fingerprint(sig, fs)
        cached = cls._cache_get(cls._INSPECTOR_PSD_CACHE, cache_key)
        if cached is not None:
            return cached
        if len(sig) >= int(fs * 16.0):
            win_sec = 8.0
        elif len(sig) >= int(fs * 8.0):
            win_sec = 4.0
        else:
            win_sec = 2.0
        nperseg = max(2, min(len(sig), int(fs * win_sec)))
        nfft = max(nperseg, 2048)
        f_arr, psd_arr = welch(sig, fs=fs, nperseg=nperseg, nfft=nfft)
        n_segs = max(1, int((len(sig) - nperseg) / max(1, nperseg // 2)) + 1)
        res = {
            "f": f_arr,
            "psd": psd_arr,
            "nperseg": nperseg,
            "nfft": nfft,
            "n_segs": n_segs,
            "win_sec": win_sec,
            "f_nyq": f_nyq,
        }
        cls._cache_put(
            cls._INSPECTOR_PSD_CACHE,
            cache_key,
            res,
            max_entries=256,
            max_bytes=64 * 1024 * 1024,
        )
        return res

    @classmethod
    def compute_inspector_ecg_stft_pair(
        cls,
        raw_tf,
        clean_tf,
        fs: float,
        f_min: float = 1.0,
        f_max: float = 45.0,
    ):
        """
        Compute paired STFT spectrograms (1–45 Hz dB power) for Before vs. After
        PATS ECG comparison, bounding time columns for multi-hour scalability.
        Returns dict with keys: f_plot, t_stft, P_raw_db, P_clean_db, vmin,
        vmax.
        """
        raw_arr = cls.safe_float_signal_array(raw_tf)
        clean_arr = cls.safe_float_signal_array(clean_tf)
        min_len = min(len(raw_arr), len(clean_arr))
        if (
            min_len < 128
            or not np.all(np.isfinite(raw_arr))
            or not np.all(np.isfinite(clean_arr))
        ):
            return None
        raw_arr = raw_arr[:min_len]
        clean_arr = clean_arr[:min_len]
        fs = cls.safe_sample_rate_hz(fs, default=250.0)
        cache_key = (
            cls._signal_cache_fingerprint(raw_arr, fs),
            cls._signal_cache_fingerprint(clean_arr, fs),
            round(float(f_min), 2),
            round(float(f_max), 2),
        )
        cached = cls._cache_get(cls._INSPECTOR_STFT_CACHE, cache_key)
        if cached is not None:
            return cached
        nperseg = min(min_len, 192)
        base_step = max(1, nperseg - min(int(nperseg * 0.92), nperseg - 1))
        hop = max(base_step, int(np.ceil(min_len / 900.0)))
        if hop <= nperseg - 1:
            noverlap = nperseg - hop
            step_decim = 1
        else:
            noverlap = 0
            step_decim = max(1, int(np.ceil((min_len / nperseg) / 900.0)))
        nfft_len = max(512, 1 << int(np.ceil(np.log2(max(nperseg * 4, 512)))))
        f_stft, t_stft, z_raw = stft(
            raw_arr,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft_len,
        )
        _, _, z_clean = stft(
            clean_arr,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft_len,
        )
        mask_f = (f_stft >= f_min) & (f_stft <= f_max)
        if not np.any(mask_f):
            return None
        f_plot = np.round(f_stft[mask_f].astype(np.float32), 3)
        if step_decim > 1 and z_raw.shape[1] > step_decim:
            t_stft = t_stft[::step_decim]
            z_raw = z_raw[:, ::step_decim]
            z_clean = z_clean[:, ::step_decim]
        t_stft = np.round(t_stft.astype(np.float32), 3)
        p_raw_db = np.round(
            (
                20.0 * np.log10(np.maximum(1e-6, np.abs(z_raw[mask_f, :])))
            ).astype(np.float32),
            2,
        )
        p_clean_db = np.round(
            (
                20.0 * np.log10(np.maximum(1e-6, np.abs(z_clean[mask_f, :])))
            ).astype(np.float32),
            2,
        )
        if not (
            np.all(np.isfinite(p_raw_db)) and np.all(np.isfinite(p_clean_db))
        ):
            return None
        vmin = float(np.percentile(p_clean_db, 10.0))
        vmax = float(np.percentile(p_raw_db, 99.5))
        if vmax <= vmin:
            vmax = vmin + 1.0
        res = {
            "f_plot": f_plot,
            "t_stft": t_stft,
            "P_raw_db": p_raw_db,
            "P_clean_db": p_clean_db,
            "vmin": vmin,
            "vmax": vmax,
        }
        cls._cache_put(
            cls._INSPECTOR_STFT_CACHE,
            cache_key,
            res,
            max_entries=128,
            max_bytes=128 * 1024 * 1024,
        )
        return res

    @classmethod
    def _resolve_upstream_fooof_peak(
        cls,
        td_arr: np.ndarray,
        fs_use: float,
        eff_band: tuple[float, float],
    ) -> dict:
        """Resolve or reuse cached FOOOF peak on the upstream 250 Hz stream."""
        tgt_key = (float(eff_band[0]), float(eff_band[1]))
        sig_fp = cls._signal_cache_fingerprint(td_arr, float(fs_use))
        lite_key = ("fooof_peak_v1", sig_fp, tgt_key)
        cached_lite = cls._cache_get(cls._BETA_BURST_CHANNEL_CACHE, lite_key)
        if isinstance(cached_lite, dict):
            return dict(cached_lite)

        with cls._CACHE_LOCK:
            for k_c, v_c in reversed(cls._BETA_BURST_CHANNEL_CACHE.items()):
                if (
                    isinstance(k_c, tuple)
                    and len(k_c) >= 18
                    and k_c[0] == "burst_v4"
                    and k_c[1] == sig_fp
                    and k_c[7] is None
                    and k_c[16] is None
                    and k_c[17] == tgt_key
                    and isinstance(v_c, dict)
                    and isinstance(v_c.get("beta_peak"), dict)
                ):
                    pk_hit = dict(v_c["beta_peak"])
                    cls._cache_put(
                        cls._BETA_BURST_CHANNEL_CACHE, lite_key, pk_hit
                    )
                    return dict(pk_hit)

        fa_mod = cls._load_fooof_analyzer()
        sig_f = np.where(np.isfinite(td_arr), td_arr, 0.0)
        eff_f_lo = min(1.0, max(0.5, tgt_key[0] - 2.0))
        eff_f_hi = min(0.48 * float(fs_use), max(40.0, tgt_key[1] + 5.0))
        w_freqs, w_psd = fa_mod.compute_robust_welch_psd(
            sig_f,
            fs=float(fs_use),
            seg_sec=2.0,
            overlap_frac=0.5,
            average="median",
        )
        fooof_glob = fa_mod.fit_fooof(
            w_freqs,
            w_psd,
            f_range=(eff_f_lo, eff_f_hi),
            max_n_peaks=3,
            min_peak_height=0.08,
            peak_width_limits=(1.5, 12.0),
            proximity_threshold=2.0,
        )
        pk_info = dict(
            fa_mod.extract_canonical_beta_peak(fooof_glob, beta_range=tgt_key)
        )
        cls._cache_put(cls._BETA_BURST_CHANNEL_CACHE, lite_key, pk_info)
        return dict(pk_info)

    @classmethod
    def compute_streaming_dose_response(
        cls,
        paired_lfp: dict = None,
        lfp_vec=None,
        ma_vec=None,
        t_sec=None,
        fs_lfp: float = 2.0,
        td_signal=None,
        fs_td: float = 250.0,
        beta_band: tuple = (13.0, 30.0),
        sidx_vec=None,
        target_band: tuple | None = None,
        td_foi_mode: str = "programmed",
        td_custom_foi_hz: float | None = None,
    ) -> dict:
        """Compute automated mA dose-response LFP suppression curve and knees.

        Estimates stationary stimulation amplitude (`mA`) vs. LFP band-power
        suppression curves across both `2 Hz` hardware `BrainSenseLfp` (`Percept
        LFP LSB / a.u.`) and preprocessed `250 Hz µV` time-domain corridors
        (Binder et al., *Brain Stimul.* 2023; Swinnen et al., *Deep Brain
        Stimul.* 2023; Stanslaski et al., *npj Parkinsons Dis.* 2024;
        Feldmann et al., *Eur. J. Neurol.* 2021).

        Methodological Notes:
          - Stationary plateaus are isolated via causal hardware averaging-block
            attribution (`AveragingDurationInMilliSeconds`, typically `3.0 s` in
            `2 Hz` Sensing Only mode, so holding each step `>= 6.0 s` [`2 × 3`
            `s`] guarantees at least one uncontaminated hardware block). When
            clinicians sweep continuously (`< 3.0 s` per step), quasi-static
            blocks are causally attributed to their window-mean `mA` (`◇`
            `is_ramp_bin=True`).
          - All-sample plateau `mean_lfp` (`Mean ± SEM`) and `median_lfp`
            preserve genuine non-monotonic physiology (`< 0%` enhancement and
            supra-peak `has_rebound`) while tagging brief holds (`< 4` blocks /
            `< 12 s`) via `is_brief_hold`.
          - Default ED20 (`>= 20%` drop, `I_min` -> Suggested Upper aDBS LFP
            Threshold in `LSB / a.u.`) and ED75 (`>= 75%` of peak suppression
            at `mA >= I_min`, `I_max` -> Suggested Lower aDBS LFP Threshold)
            enforce `I_min < I_max` and `Upper > Lower` via post-onset remaining
            dynamic-range knees (`Case A`) and pre-cliff bracketing (`Case B`).

        Args:
            paired_lfp: Optional aligned `2 Hz` `BrainSenseLfp` dictionary from
                `extract_paired_brainsense_lfp_for_channel`.
            lfp_vec (Sequence[float] | np.ndarray | None): Optional 1D sequence
                of `2 Hz` LFP samples (`Percept LFP LSB / a.u.`).
            ma_vec (Sequence[float] | np.ndarray | None): Optional 1D sequence
                of stimulation amplitudes (`mA`).
            t_sec (Sequence[float] | np.ndarray | None): Optional 1D sequence of
                timestamps in seconds.
            fs_lfp: Sampling rate of the `BrainSenseLfp` stream in `Hz`
                (default `2.0`).
            td_signal (np.ndarray | None): Optional preprocessed `250 Hz µV`
                time-domain array.
            fs_td: Time-domain sampling rate in `Hz` (default `250.0`).
            beta_band: Fallback target band `(low_hz, high_hz)` in `Hz`.
            sidx_vec (Sequence[int] | np.ndarray | None): Optional sample-index
                alignment vector into `td_signal`.
            target_band: Explicit target oscillation band `(low_hz, high_hz)`
                in `Hz` overriding `beta_band`.
            td_foi_mode: Frequency-of-interest source for the `250 Hz`
                time-domain dose-response curve (`"programmed"` default,
                `"fooof_peak"` reusing the upstream processed stream's FOOOF
                fit, or `"custom"`).
            td_custom_foi_hz: Explicit center frequency in `Hz` when
                `td_foi_mode == "custom"`.

        Returns:
            Dictionary with `available`, `steps` (`mA`, settled LFP in `Percept
            LFP LSB / a.u.`, `%` suppression), `slope_pct_per_ma` (`% / mA`),
            `i_min_ma` and `i_max_ma` (`mA`), suggested Upper/Lower aDBS
            thresholds (`LSB / a.u.`), and `td_250hz` curve diagnostics (`µV`).
        """
        sidx_arr = None
        fft_size = 256
        fft_bin_hz = 0.98
        foi_half_bw_hz = 2.5
        threshold_mode_label = "Dual Threshold (256-pt FFT · Δf 0.98 Hz)"
        avg_duration_ms = None
        if isinstance(paired_lfp, dict):
            sr_in = cls.safe_sample_rate_hz(
                paired_lfp.get("sample_rate_hz"), default=0.0
            ) or cls.safe_sample_rate_hz(
                paired_lfp.get("SampleRateInHz"), default=0.0
            )
            if sr_in > 0.0:
                fs_lfp = sr_in
            fft_size = int(paired_lfp.get("fft_size") or 256)
            fft_bin_hz = float(
                paired_lfp.get("fft_bin_hz")
                or round(250.0 / max(fft_size, 1), 2)
            )
            foi_half_bw_hz = float(
                paired_lfp.get("foi_half_bw_hz")
                or (3.91 if fft_size == 64 else 2.5)
            )
            threshold_mode_label = str(
                paired_lfp.get("threshold_mode_label") or threshold_mode_label
            )
            avg_duration_ms = paired_lfp.get("avg_duration_ms")
            pts = paired_lfp.get("points")
            if (
                lfp_vec is not None
                and ma_vec is not None
                and len(lfp_vec) > 0
                and len(ma_vec) > 0
            ):
                lfp_arr = np.asarray(lfp_vec, dtype=float)
                ma_arr = np.asarray(ma_vec, dtype=float)
                t_arr = np.asarray(
                    t_sec if t_sec is not None else [], dtype=float
                )
                if sidx_vec is not None and len(sidx_vec) == len(lfp_arr):
                    sidx_arr = np.asarray(sidx_vec, dtype=float)
                elif isinstance(pts, list) and len(pts) == len(lfp_arr):
                    sidx_arr = np.asarray(
                        [
                            float(p.get("sample_idx", np.nan))
                            if isinstance(p, dict)
                            else np.nan
                            for p in pts
                        ],
                        dtype=float,
                    )
            elif isinstance(pts, list) and len(pts) > 0:
                lfp_arr = np.asarray(
                    [
                        float(p["lfp"])
                        if (isinstance(p, dict) and p.get("lfp") is not None)
                        else np.nan
                        for p in pts
                    ],
                    dtype=float,
                )
                ma_arr = np.asarray(
                    [
                        float(raw_ma)
                        if (
                            isinstance(p, dict)
                            and (
                                raw_ma := (
                                    p["ma"]
                                    if p.get("ma") is not None
                                    else p.get("mA")
                                )
                            )
                            is not None
                        )
                        else np.nan
                        for p in pts
                    ],
                    dtype=float,
                )
                t_arr = np.asarray(
                    [
                        float(p.get("t_sec", idx * (1.0 / max(fs_lfp, 0.5))))
                        if isinstance(p, dict)
                        else idx * (1.0 / max(fs_lfp, 0.5))
                        for idx, p in enumerate(pts)
                    ],
                    dtype=float,
                )
                sidx_arr = np.asarray(
                    [
                        float(p.get("sample_idx", np.nan))
                        if isinstance(p, dict)
                        else np.nan
                        for p in pts
                    ],
                    dtype=float,
                )
            else:
                lfp_arr = np.asarray(paired_lfp.get("lfp", []), dtype=float)
                ma_arr = np.asarray(
                    paired_lfp.get("mA", paired_lfp.get("ma", [])), dtype=float
                )
                t_arr = np.asarray(paired_lfp.get("t_sec", []), dtype=float)
            freq_hz = paired_lfp.get("freq_hz")
            rate_hz = paired_lfp.get("rate_hz")
            pw_us = paired_lfp.get("pulse_width_us") or paired_lfp.get(
                "pulse_us"
            )
        else:
            lfp_arr = np.asarray(
                lfp_vec if lfp_vec is not None else [], dtype=float
            )
            ma_arr = np.asarray(
                ma_vec if ma_vec is not None else [], dtype=float
            )
            t_arr = np.asarray(t_sec if t_sec is not None else [], dtype=float)
            if sidx_vec is not None and len(sidx_vec) == len(lfp_arr):
                sidx_arr = np.asarray(sidx_vec, dtype=float)
            freq_hz = None
            rate_hz = None
            pw_us = None

        n_pts = min(len(lfp_arr), len(ma_arr))
        if n_pts < 4:
            return {
                "has_titration": False,
                "steps": [],
                "clinical_summary": "Insufficient paired LFP/mA samples.",
            }

        lfp_arr = lfp_arr[:n_pts]
        ma_arr = ma_arr[:n_pts]
        if len(t_arr) >= n_pts:
            t_arr = t_arr[:n_pts]
            diffs = np.diff(t_arr)
            diffs_fin = diffs[np.isfinite(diffs) & (diffs > 0)]
            dt_med = (
                float(np.median(diffs_fin))
                if len(diffs_fin) > 0
                else (1.0 / max(fs_lfp, 0.5))
            )
            if dt_med <= 0 or not np.isfinite(dt_med):
                dt_med = 1.0 / max(fs_lfp, 0.5)
        else:
            dt_med = 1.0 / max(fs_lfp, 0.5)
            t_arr = np.arange(n_pts, dtype=float) * dt_med

        valid_mask = (
            np.isfinite(lfp_arr)
            & np.isfinite(ma_arr)
            & (lfp_arr >= 0.0)
            & (lfp_arr < 4294967295.0)
        )
        if np.sum(valid_mask) < 4:
            return {
                "has_titration": False,
                "steps": [],
                "clinical_summary": "No valid finite LFP/mA samples.",
            }

        # Filter out extreme hardware switch-blanking overflows (e.g. 25,000
        # a.u. spike on 800 a.u. baseline) without clipping physiological bursts
        fin_lfp = lfp_arr[valid_mask]
        med_global = float(np.median(fin_lfp)) if len(fin_lfp) > 0 else 0.0
        if med_global > 0 and float(np.max(fin_lfp)) > 15.0 * med_global:
            valid_mask = valid_mask & (lfp_arr <= 12.0 * med_global)

        # Stage 1: 100% Data-Driven Slew-vs-Dwell Segmentation & Dynamic Step
        # Resolution (0.01 mA / 0.05 mA / 0.10 mA)
        # - No hardcoded plateau duration cutoff (4.0s / 2.5s): separates
        #   in-flight ramp transitions (|dmA/dt| > 0)
        #   from stationary clinician dwell runs (dmA/dt == 0) using the
        #   recording's own dwell-length distribution.
        # - Adapts dynamically to 0.01 mA micro-steps, 0.05 mA fine tablet
        #   steps, or 0.10+ mA steps.
        # - No assumption dropping trailing return-to-baseline runs: all valid
        #   physiological dwell data is preserved.
        fin_ma_all = ma_arr[valid_mask]
        ma_total_span = (
            float(np.max(fin_ma_all) - np.min(fin_ma_all))
            if len(fin_ma_all) > 0
            else 0.0
        )
        if ma_total_span < 0.01:
            return {
                "has_titration": False,
                "steps": [],
                "clinical_summary": (
                    "Constant stimulation amplitude during streaming "
                    "(fewer than 2 distinct mA plateaus)."
                ),
            }

        # Group contiguous stationary samples within hardware DAC quantization
        # tolerance
        # (<= 0.005 mA when total span < 0.20 mA for 0.01 mA micro-step runs,
        # else <= 0.018 mA = 1/64 mA DAC LSB)
        dac_run_tol = 0.005 if ma_total_span < 0.20 else 0.018
        raw_runs = []
        run_start = 0
        for idx_pt in range(1, n_pts + 1):
            if (
                idx_pt == n_pts
                or not np.isfinite(ma_arr[idx_pt])
                or not np.isfinite(ma_arr[run_start])
                or abs(float(ma_arr[idx_pt]) - float(ma_arr[run_start]))
                > dac_run_tol
            ):
                if np.isfinite(ma_arr[run_start]):
                    seg_ma = ma_arr[run_start:idx_pt]
                    seg_ma_fin = seg_ma[np.isfinite(seg_ma)]
                    exact_run_ma = (
                        round(float(np.median(seg_ma_fin)), 2)
                        if len(seg_ma_fin) > 0
                        else round(float(ma_arr[run_start]), 2)
                    )
                    raw_runs.append((run_start, idx_pt, exact_run_ma))
                run_start = idx_pt

        # Causal hardware averaging-bucket attribution (zero heuristic ratios):
        # In Percept BrainSenseLfp, each non-overlapping hardware block of size
        # hw_block_samples (AveragingDurationInMilliSeconds, typically 3000 ms =
        # 6 samples at 2 Hz) integrates power over the preceding window of
        # length hw_block_samples. Holding an amplitude >= 2 * AveragingDuration
        # (>= 6.0 s at 3.0 s blocks) guarantees >= 1 uncontaminated block.
        hw_block_samples = max(
            2,
            int(
                round(
                    (
                        (float(avg_duration_ms) / 1000.0)
                        if avg_duration_ms
                        else (1.2 if fs_lfp >= 4.0 else 3.0)
                    )
                    / max(dt_med, 0.1)
                )
            ),
        )
        ramp_step_tol = min(0.30, max(0.05, 0.22 * ma_total_span))
        ramp_bin_w = 0.05 if ma_total_span < 0.40 else 0.25
        causal_run_blocks: dict[tuple[int, int], list[float]] = {}
        causal_ramp_blocks: list[tuple[int, int, float, float]] = []
        causal_all_blocks: list[
            tuple[int, int, float, float, tuple[int, int] | None]
        ] = []
        if (
            isinstance(avg_duration_ms, (int, float))
            and float(avg_duration_ms) > 0
        ):
            run_bounds = [(s_i, e_i) for (s_i, e_i, _) in raw_runs]
            b0 = 0
            for idx_b in range(1, n_pts + 1):
                if (
                    idx_b == n_pts
                    or not np.isfinite(lfp_arr[idx_b])
                    or not np.isfinite(lfp_arr[b0])
                    or abs(float(lfp_arr[idx_b]) - float(lfp_arr[b0])) > 1e-5
                ):
                    if np.isfinite(lfp_arr[b0]):
                        val_b = float(lfp_arr[b0])
                        k_sub = max(
                            1, int(round((idx_b - b0) / hw_block_samples))
                        )
                        for sub in range(k_sub):
                            sb0 = b0 + sub * hw_block_samples
                            if sb0 == 0:
                                w0, w1 = 0, min(n_pts, hw_block_samples)
                            elif sb0 >= hw_block_samples:
                                w0, w1 = sb0 - hw_block_samples, sb0
                            else:
                                continue
                            if bool(valid_mask[sb0]):
                                w_ma = ma_arr[w0:w1]
                                matched_run: tuple[int, int] | None = None
                                for s_i, e_i in run_bounds:
                                    if s_i <= w0 and w1 <= e_i:
                                        causal_run_blocks.setdefault(
                                            (s_i, e_i), []
                                        ).append(val_b)
                                        matched_run = (s_i, e_i)
                                        break
                                if np.all(np.isfinite(w_ma)):
                                    m_bar_b = float(np.mean(w_ma))
                                    causal_all_blocks.append(
                                        (w0, w1, m_bar_b, val_b, matched_run)
                                    )
                                    if (
                                        matched_run is None
                                        and float(np.max(np.abs(np.diff(w_ma))))
                                        <= ramp_step_tol
                                    ):
                                        causal_ramp_blocks.append(
                                            (w0, w1, m_bar_b, val_b)
                                        )
                    b0 = idx_b
            stationary_runs = [
                (s_i, e_i, m_ex)
                for (s_i, e_i, m_ex) in raw_runs
                if (s_i, e_i) in causal_run_blocks
            ]
            ramp_lvls = (
                {
                    round(round(it[2] / ramp_bin_w) * ramp_bin_w, 2)
                    for it in causal_ramp_blocks
                }
                if len(causal_ramp_blocks) >= 2
                else set()
            )
            if (
                len({m_ex for (_, _, m_ex) in stationary_runs}) < 2
                and len(ramp_lvls) < 2
            ):
                causal_run_blocks.clear()
                causal_ramp_blocks.clear()
                causal_all_blocks.clear()

        if not causal_run_blocks and len(causal_ramp_blocks) < 2:
            stationary_runs = [
                (s_i, e_i, m_ex)
                for (s_i, e_i, m_ex) in raw_runs
                if (e_i - s_i) >= hw_block_samples
            ]
            if len({m_ex for (_, _, m_ex) in stationary_runs}) < 2:
                stationary_runs = [
                    (s_i, e_i, m_ex)
                    for (s_i, e_i, m_ex) in raw_runs
                    if (e_i - s_i) >= 2
                ]

            if len({m_ex for (_, _, m_ex) in stationary_runs}) < 2:
                bin_step = 0.01 if ma_total_span < 0.25 else 0.05
                binned_runs = []
                b_start = 0
                b_cur = (
                    round(round(float(ma_arr[0]) / bin_step) * bin_step, 2)
                    if np.isfinite(ma_arr[0])
                    else np.nan
                )
                for idx_pt in range(1, n_pts + 1):
                    b_i = (
                        round(
                            round(float(ma_arr[idx_pt]) / bin_step) * bin_step,
                            2,
                        )
                        if (idx_pt < n_pts and np.isfinite(ma_arr[idx_pt]))
                        else np.nan
                    )
                    if idx_pt == n_pts or b_i != b_cur:
                        if np.isfinite(b_cur) and (idx_pt - b_start) >= 2:
                            seg_m = ma_arr[b_start:idx_pt]
                            seg_m = seg_m[np.isfinite(seg_m)]
                            ex_m = (
                                round(float(np.median(seg_m)), 2)
                                if len(seg_m) > 0
                                else b_cur
                            )
                            binned_runs.append((b_start, idx_pt, ex_m))
                        b_start = idx_pt
                        b_cur = b_i
                stationary_runs = binned_runs

            if len({m_ex for (_, _, m_ex) in stationary_runs}) < 2:
                stateless_ramp = []
                for idx_q in range(n_pts):
                    if not valid_mask[idx_q]:
                        continue
                    nb_steps = []
                    if idx_q > 0 and np.isfinite(ma_arr[idx_q - 1]):
                        nb_steps.append(
                            abs(float(ma_arr[idx_q]) - float(ma_arr[idx_q - 1]))
                        )
                    if idx_q + 1 < n_pts and np.isfinite(ma_arr[idx_q + 1]):
                        nb_steps.append(
                            abs(float(ma_arr[idx_q + 1]) - float(ma_arr[idx_q]))
                        )
                    if nb_steps and max(nb_steps) <= ramp_step_tol:
                        stateless_ramp.append(
                            (
                                idx_q,
                                idx_q + 1,
                                float(ma_arr[idx_q]),
                                float(lfp_arr[idx_q]),
                            )
                        )
                if len(stateless_ramp) >= 4:
                    causal_ramp_blocks = stateless_ramp

        if not stationary_runs and len(causal_ramp_blocks) < 2:
            return {
                "has_titration": False,
                "steps": [],
                "clinical_summary": (
                    "Constant stimulation amplitude during streaming "
                    "(fewer than 2 distinct mA plateaus)."
                ),
            }

        # Dynamic step resolution clustering:
        # Adapt merge tolerance to the recording's own step increments (0.01 mA
        # vs 0.05 mA vs 0.10+ mA)
        distinct_levels = sorted({m_ex for (_, _, m_ex) in stationary_runs})
        if len(distinct_levels) >= 2:
            adj_deltas = [
                distinct_levels[i + 1] - distinct_levels[i]
                for i in range(len(distinct_levels) - 1)
                if (distinct_levels[i + 1] - distinct_levels[i]) > 0.005
            ]
            med_step_delta = (
                float(np.median(adj_deltas)) if adj_deltas else 0.10
            )
        else:
            med_step_delta = 0.10
        merge_tol = min(0.035, max(0.004, 0.22 * med_step_delta))

        # Cluster stationary runs within merge_tol and label each cluster by its
        # exact 0.01 mA sample-weighted median
        clusters = []
        for lvl in distinct_levels:
            if not clusters or (lvl - clusters[-1][-1]) > merge_tol:
                clusters.append([lvl])
            else:
                clusters[-1].append(lvl)
        lvl_to_cluster = {}
        for c_idx, c_lvls in enumerate(clusters):
            for l_v in c_lvls:
                lvl_to_cluster[l_v] = c_idx

        cluster_samples: dict = {}
        for s_i, e_i, m_ex in stationary_runs:
            c_idx = lvl_to_cluster[m_ex]
            seg_indices = [
                idx_c for idx_c in range(s_i, e_i) if valid_mask[idx_c]
            ]
            if seg_indices:
                cluster_samples.setdefault(c_idx, []).extend(
                    ma_arr[seg_indices].tolist()
                )
            else:
                cluster_samples.setdefault(c_idx, []).append(m_ex)
        cluster_exact_ma = {
            c_idx: round(float(np.median(vals)), 2)
            for c_idx, vals in cluster_samples.items()
        }
        held_runs = [
            (s_i, e_i, cluster_exact_ma[lvl_to_cluster[m_ex]])
            for (s_i, e_i, m_ex) in stationary_runs
        ]
        min_held_ma = (
            min(m_v for (_, _, m_v) in held_runs)
            if held_runs
            else min(it[2] for it in causal_ramp_blocks)
        )

        # Data-driven post-ramp baseline equilibrium check (zero blind
        # assumptions):
        # If min_held_ma occurs both before and after a ramp, keep the post-ramp
        # run when its actual LFP
        # has recovered to within ±35% of the pre-ramp baseline median; exclude
        # it ONLY when the data itself
        # shows an unrecovered post-DBS washout lag (< 0.65x pre-ramp) or
        # switch-off rebound spike (> 1.35x pre-ramp).
        pre_base_vals = []
        seen_ramp_up = False
        for s_i, e_i, m_v in held_runs:
            if abs(m_v - min_held_ma) <= merge_tol and not seen_ramp_up:
                seg_idx = [
                    idx_c for idx_c in range(s_i, e_i) if valid_mask[idx_c]
                ]
                if seg_idx:
                    pre_base_vals.extend(lfp_arr[seg_idx].tolist())
            elif m_v > min_held_ma + max(0.05, 1.5 * merge_tol):
                seen_ramp_up = True
        if pre_base_vals and seen_ramp_up:
            med_pre_base = float(np.median(pre_base_vals))
            checked_runs = []
            passed_up = False
            for s_i, e_i, m_v in held_runs:
                if m_v > min_held_ma + max(0.05, 1.5 * merge_tol):
                    passed_up = True
                    checked_runs.append((s_i, e_i, m_v))
                elif passed_up and abs(m_v - min_held_ma) <= merge_tol:
                    seg_idx = [
                        idx_c for idx_c in range(s_i, e_i) if valid_mask[idx_c]
                    ]
                    if len(seg_idx) >= hw_block_samples and med_pre_base > 0:
                        med_post = float(np.median(lfp_arr[seg_idx]))
                        if (
                            0.65 * med_pre_base
                            <= med_post
                            <= 1.35 * med_pre_base
                        ):
                            checked_runs.append((s_i, e_i, m_v))
                else:
                    checked_runs.append((s_i, e_i, m_v))
            held_runs = checked_runs

        # Classify clinician titration trajectory (Step-Up vs Step-Down vs
        # Multi-Pass)
        run_ma_seq = (
            [m_v for (_, _, m_v) in held_runs]
            if len(held_runs) >= 2
            else [round(it[2], 2) for it in causal_ramp_blocks]
        )
        run_diffs = [
            run_ma_seq[i + 1] - run_ma_seq[i]
            for i in range(len(run_ma_seq) - 1)
            if abs(run_ma_seq[i + 1] - run_ma_seq[i]) > merge_tol
        ]
        if run_diffs and all(d < 0 for d in run_diffs):
            titration_direction = "step_down"
        elif run_diffs and all(d > 0 for d in run_diffs):
            titration_direction = "step_up"
        else:
            titration_direction = "multi_pass"

        # Stage 2: All-Sample Hardware Block Aggregation & Dwell Confidence
        # Collapses repeated 2 Hz hardware hold samples into independent
        # non-overlapping blocks without censoring intra-step surges; variance
        # appears directly in SEM error bars, brief holds (< 4 blocks) are
        # flagged via is_brief_hold, and sub-block continuous sweeps via
        # is_ramp_bin.
        def _dedup_hold_blocks(seg_vals: np.ndarray) -> np.ndarray:
            blocks = []
            cur_v = float(seg_vals[0])
            for v in seg_vals[1:]:
                fv = float(v)
                if abs(fv - cur_v) > 1e-5:
                    blocks.append(cur_v)
                    cur_v = fv
            blocks.append(cur_v)
            if float(len(seg_vals)) / max(1, len(blocks)) < 1.8:
                return seg_vals
            return np.asarray(blocks, dtype=float)

        def _pick_sustained_ed20(
            step_seq: list[dict[str, Any]], count_key: str, min_cum: int
        ) -> dict[str, Any] | None:
            cands = [s for s in step_seq[1:] if s["suppression_pct"] >= 20.0]
            if not cands:
                return None
            n_st = len(step_seq)
            for idx_s in range(1, n_st):
                st_cur = step_seq[idx_s]
                if st_cur["suppression_pct"] < 20.0:
                    continue
                if not st_cur.get("is_brief_hold", False):
                    return st_cur
                j_s = idx_s
                cum_n = 0
                while j_s < n_st and step_seq[j_s]["suppression_pct"] >= 20.0:
                    cum_n += int(step_seq[j_s].get(count_key, 1))
                    j_s += 1
                if cum_n >= min_cum or j_s == n_st:
                    return st_cur
            return cands[0]

        def _resolve_imin_imax_window(
            step_seq: list[dict[str, Any]], count_key: str, min_cum: int
        ) -> dict[str, Any]:
            non_ramp = [s for s in step_seq if not s.get("is_ramp_bin", False)]
            eval_seq = non_ramp if len(non_ramp) >= 3 else step_seq
            base_v = float(eval_seq[0]["mean_lfp"])
            base_m = float(eval_seq[0]["ma_level"])
            pk_st = max(eval_seq, key=lambda s: s["suppression_pct"])
            mx_sp = max(0.0, float(pk_st["suppression_pct"]))
            pk_m = float(pk_st["ma_level"])
            imin_st = _pick_sustained_ed20(eval_seq, count_key, min_cum)
            m_floor = (
                float(imin_st["ma_level"]) if imin_st is not None else base_m
            )
            p_cut = max(25.0, 0.75 * mx_sp)
            p_cands = [
                s
                for s in eval_seq[1:]
                if s["suppression_pct"] >= p_cut
                and m_floor - 1e-6 <= s["ma_level"] <= pk_m + 1e-6
            ]
            imax_st = (
                p_cands[0] if p_cands else (pk_st if mx_sp > 10.0 else None)
            )
            c_mode = None
            imin_m_out = (
                float(imin_st["ma_level"]) if imin_st is not None else None
            )
            imax_m_out = (
                float(imax_st["ma_level"]) if imax_st is not None else None
            )
            imin_sp_out = (
                float(imin_st["suppression_pct"])
                if imin_st is not None
                else None
            )
            imax_sp_out = (
                float(imax_st["suppression_pct"])
                if imax_st is not None
                else None
            )
            sug_up = (
                float(imin_st["mean_lfp"])
                if imin_st is not None
                else float(0.80 * base_v)
            )
            sug_lo = (
                float(imax_st["mean_lfp"])
                if imax_st is not None
                else float(0.50 * base_v)
            )
            if (
                imin_st is not None
                and imax_st is not None
                and abs(float(imax_st["ma_level"]) - float(imin_st["ma_level"]))
                < 1e-6
            ):
                k_idx = eval_seq.index(imin_st)
                higher = [
                    s
                    for s in eval_seq[k_idx + 1 :]
                    if s["ma_level"] <= pk_m + 1e-6
                    and float(s["mean_lfp"]) < float(imin_st["mean_lfp"]) - 1e-9
                ]
                if higher:
                    rem_d = float(imin_st["mean_lfp"]) - float(
                        pk_st["mean_lfp"]
                    )
                    tgt_v = float(imin_st["mean_lfp"]) - 0.50 * rem_d
                    knee_hi = [
                        s
                        for s in higher
                        if float(s["mean_lfp"]) <= tgt_v + 1e-9
                    ]
                    imax_st = knee_hi[0]
                    imax_m_out = float(imax_st["ma_level"])
                    imax_sp_out = float(imax_st["suppression_pct"])
                    sug_lo = float(imax_st["mean_lfp"])
                    c_mode = "post_onset_knee"
                elif k_idx >= 2:
                    pre_st = eval_seq[k_idx - 1]
                    imin_st = pre_st
                    imin_m_out = float(pre_st["ma_level"])
                    imin_sp_out = float(pre_st["suppression_pct"])
                    c_mode = "terminal_cliff_bracket"
                    sug_up = max(
                        min(float(pre_st["mean_lfp"]), float(0.80 * base_v)),
                        sug_lo + max(1e-6, 0.05 * base_v),
                    )
                elif mx_sp >= 35.0:
                    imin_m_out = round(
                        base_m + (20.0 / mx_sp) * (pk_m - base_m), 2
                    )
                    imin_sp_out = 20.0
                    sug_up = max(
                        float(0.80 * base_v),
                        sug_lo + max(1e-6, 0.05 * base_v),
                    )
                    c_mode = "interpolated_ed20"
                else:
                    sug_up = max(
                        float(0.85 * base_v),
                        sug_lo + max(1e-6, 0.05 * base_v),
                    )
                    c_mode = "mild_single_step"
            elif sug_up <= sug_lo and base_v > 0:
                sug_up = min(float(0.95 * base_v), sug_lo + 0.10 * base_v)
            return {
                "peak_step": pk_st,
                "max_supp": mx_sp,
                "peak_ma": pk_m,
                "i_min_step": imin_st,
                "i_max_step": imax_st,
                "i_min_ma": imin_m_out,
                "i_max_ma": imax_m_out,
                "i_min_supp": imin_sp_out,
                "i_max_supp": imax_sp_out,
                "sugg_upper": sug_up,
                "sugg_lower": sug_lo,
                "cliff_mode": c_mode,
            }

        level_blocks: dict = {}
        level_raw_counts: dict = {}
        for s_i, e_i, m_v in held_runs:
            seg_indices = [
                idx_c for idx_c in range(s_i, e_i) if valid_mask[idx_c]
            ]
            if len(seg_indices) < 2:
                continue
            c_blks = causal_run_blocks.get((s_i, e_i))
            if c_blks:
                level_blocks.setdefault(m_v, []).extend(c_blks)
            else:
                seg_v = lfp_arr[seg_indices]
                level_blocks.setdefault(m_v, []).extend(
                    _dedup_hold_blocks(seg_v).tolist()
                )
            level_raw_counts[m_v] = level_raw_counts.get(m_v, 0) + len(
                seg_indices
            )

        plat_levels = sorted(level_blocks.keys())
        min_ramp_blocks = 2 if len(plat_levels) >= 3 else 1
        eligible_ramp_items = [
            it
            for it in causal_ramp_blocks
            if all(
                min(
                    abs(it[2] - p_lv),
                    abs(
                        round(round(it[2] / ramp_bin_w) * ramp_bin_w, 2) - p_lv
                    ),
                )
                > 0.49 * ramp_bin_w
                for p_lv in plat_levels
            )
        ]

        ramp_bin_vals: dict[float, list[float]] = {}
        ramp_bin_mas: dict[float, list[float]] = {}
        ramp_bin_spans: dict[float, list[tuple[int, int]]] = {}
        ramp_bin_keys: dict[float, list[tuple[int, int]]] = {}
        for w0_r, w1_r, m_bar, v_r in eligible_ramp_items:
            b_ma = round(round(m_bar / ramp_bin_w) * ramp_bin_w, 2)
            ramp_bin_vals.setdefault(b_ma, []).append(v_r)
            ramp_bin_mas.setdefault(b_ma, []).append(float(m_bar))
            ramp_bin_keys.setdefault(b_ma, []).append((w0_r, w1_r))
            spans_b = ramp_bin_spans.setdefault(b_ma, [])
            if spans_b and w0_r <= spans_b[-1][1]:
                spans_b[-1] = (spans_b[-1][0], max(spans_b[-1][1], w1_r))
            else:
                spans_b.append((w0_r, w1_r))

        steps = []
        for ma_val in plat_levels:
            b_list = np.asarray(level_blocks[ma_val], dtype=float)
            raw_cnt = int(level_raw_counts.get(ma_val, len(b_list)))
            mean_v = float(np.mean(b_list))
            med_v = float(np.median(b_list))
            sd_v = float(np.std(b_list, ddof=1)) if len(b_list) > 1 else 0.0
            sem_v = (
                float(sd_v / np.sqrt(len(b_list))) if len(b_list) > 1 else 0.0
            )
            dur_s = float(raw_cnt * dt_med)
            steps.append(
                {
                    "ma_level": round(ma_val, 2),
                    "n_samples": raw_cnt,
                    "n_blocks": len(b_list),
                    "is_brief_hold": bool(len(b_list) < 4),
                    "is_ramp_bin": False,
                    "duration_sec": round(dur_s, 1),
                    "settled_lfp": mean_v,
                    "mean_lfp": mean_v,
                    "median_lfp": med_v,
                    "sd_lfp": sd_v,
                    "sem_lfp": sem_v,
                }
            )

        ramp_td_runs: list[tuple[int, int, float]] = []
        kept_ramp_keys: set[tuple[int, int]] = set()
        for b_ma in sorted(ramp_bin_vals.keys()):
            r_list = np.asarray(ramp_bin_vals[b_ma], dtype=float)
            m_list = ramp_bin_mas[b_ma]
            sp_list = ramp_bin_spans[b_ma]
            raw_cnt_r = sum(e_r - s_r for (s_r, e_r) in sp_list)
            if raw_cnt_r < 2 or len(r_list) < min_ramp_blocks:
                continue
            for s_r, e_r in sp_list:
                ramp_td_runs.append((s_r, e_r, b_ma))
            kept_ramp_keys.update(ramp_bin_keys[b_ma])
            mean_r = float(np.mean(r_list))
            med_r = float(np.median(r_list))
            sd_r = float(np.std(r_list, ddof=1)) if len(r_list) > 1 else 0.0
            sem_r = (
                float(sd_r / np.sqrt(len(r_list))) if len(r_list) > 1 else 0.0
            )
            steps.append(
                {
                    "ma_level": b_ma,
                    "n_samples": int(raw_cnt_r),
                    "n_blocks": len(r_list),
                    "is_brief_hold": True,
                    "is_ramp_bin": True,
                    "ramp_ma_min": round(float(min(m_list)), 2),
                    "ramp_ma_max": round(float(max(m_list)), 2),
                    "duration_sec": round(float(raw_cnt_r * dt_med), 1),
                    "settled_lfp": mean_r,
                    "mean_lfp": mean_r,
                    "median_lfp": med_r,
                    "sd_lfp": sd_r,
                    "sem_lfp": sem_r,
                }
            )

        held_run_keys = {(s_i, e_i) for (s_i, e_i, _) in held_runs}
        context_blocks = [
            {
                "ma": round(m_b, 2),
                "lfp": v_b,
                "t_sec": round(float(t_arr[w0_b]), 1),
                "included": bool(
                    (m_run in held_run_keys) or ((w0_b, w1_b) in kept_ramp_keys)
                ),
            }
            for (w0_b, w1_b, m_b, v_b, m_run) in causal_all_blocks
        ]

        steps = sorted(steps, key=lambda s: s["ma_level"])
        if len(steps) < 2 or (
            steps[-1]["ma_level"] - steps[0]["ma_level"]
        ) < max(0.01, merge_tol):
            return {
                "has_titration": False,
                "steps": steps,
                "clinical_summary": (
                    "Constant stimulation amplitude during streaming "
                    "(fewer than 2 distinct mA plateaus)."
                ),
            }

        # Stage 3: Unbiased Empirical Step Dose-Response & Landmarks
        # Preserves true non-monotonic physiology (sub-threshold enhancement
        # < 0% suppression and supra-peak high-amplitude rebounds) without
        # isotonic regression or lower-tail floor censoring.
        base_ma = float(steps[0]["ma_level"])
        base_lfp = float(steps[0]["mean_lfp"])
        for s in steps:
            if base_lfp > 1e-9:
                supp = float(100.0 * (base_lfp - s["mean_lfp"]) / base_lfp)
            else:
                supp = 0.0
            s["suppression_pct"] = supp
            s["settled_suppression_pct"] = supp

        lm_2hz = _resolve_imin_imax_window(steps, "n_blocks", 6)
        max_supp = float(lm_2hz["max_supp"])
        peak_supp_ma = float(lm_2hz["peak_ma"])
        max_tested_ma = float(steps[-1]["ma_level"])
        cliff_mode = lm_2hz["cliff_mode"]
        rebound_steps = [
            s
            for s in steps[1:]
            if s["ma_level"] > peak_supp_ma + 1e-6
            and (max_supp - s["suppression_pct"]) >= 10.0
        ]
        has_rebound = bool(max_supp >= 15.0 and rebound_steps)
        rebound_from_ma = (
            float(rebound_steps[0]["ma_level"]) if has_rebound else None
        )

        i_min_ma = lm_2hz["i_min_ma"]
        i_max_ma = lm_2hz["i_max_ma"]
        i_min_supp_pct = lm_2hz["i_min_supp"]
        i_max_supp_pct = lm_2hz["i_max_supp"]
        sugg_upper_lfp = float(lm_2hz["sugg_upper"])
        sugg_lower_lfp = float(lm_2hz["sugg_lower"])

        eff_tb = (
            target_band
            if (target_band is not None and len(target_band) == 2)
            else beta_band
        )
        ref_f = (
            float(freq_hz)
            if freq_hz is not None
            else 0.5 * (float(eff_tb[0]) + float(eff_tb[1]))
        )
        supp_band_lbl = (
            "beta"
            if 13.0 <= ref_f <= 35.0
            else classify_oscillation_band(ref_f, short=True).lower()
        )
        if max_supp >= 15.0:
            imin_str = (
                f"{i_min_ma:.2f} mA" if i_min_ma is not None else "Not Reached"
            )
            imax_str = (
                f"{i_max_ma:.2f} mA"
                if i_max_ma is not None
                else f"{max_tested_ma:.2f} mA"
            )
            rebound_note = (
                f" Non-monotonic LFP rebound observed above "
                f"{peak_supp_ma:.2f} mA (≥{rebound_from_ma:.2f} mA)."
                if has_rebound and rebound_from_ma is not None
                else ""
            )
            clin_sum = (
                f"Dose-dependent {supp_band_lbl} suppression across "
                f"{len(steps)} steps ({base_ma:.2f}–{max_tested_ma:.2f} mA): "
                f"Imin = {imin_str} · Imax = {imax_str} · "
                f"Peak = {max_supp:.1f}% at {peak_supp_ma:.2f} mA "
                f"(aDBS Window: {sugg_lower_lfp:.1f}–"
                f"{sugg_upper_lfp:.1f} a.u.).{rebound_note}"
            )
        else:
            clin_sum = (
                f"Minimal {supp_band_lbl} suppression across {len(steps)} "
                f"steps ({base_ma:.2f}–{max_tested_ma:.2f} mA, "
                f"Max Δ = {max_supp:.1f}% at {peak_supp_ma:.2f} mA). "
                "Verify FOI peak alignment or test higher amplitude steps."
            )

        # All-sample 250 Hz Sensing Time-Domain Dose-Response (1.0 s sliding
        # RMS windows across each held plateau, Mean ± SEM & Median)
        td_250hz = None
        if td_signal is not None:
            try:
                td_arr = np.asarray(td_signal, dtype=float).ravel()
                fs_use = (
                    float(fs_td)
                    if (fs_td is not None and fs_td >= 50.0)
                    else 250.0
                )
                if len(td_arr) >= int(2.0 * fs_use):
                    fin_td = np.isfinite(td_arr)
                    if np.sum(fin_td) >= int(2.0 * fs_use):
                        td_clean = td_arr.copy()
                        if not np.all(fin_td):
                            idx_all = np.arange(len(td_clean))
                            td_clean[~fin_td] = np.interp(
                                idx_all[~fin_td],
                                idx_all[fin_td],
                                td_clean[fin_td],
                            )

                        step_2hz_by_ma = {
                            round(float(s["ma_level"]), 2): s for s in steps
                        }
                        win_td = max(64, int(round(1.0 * fs_use)))
                        hop_td = max(16, win_td // 2)

                        # Pre-compute 250 Hz sample slices per held plateau
                        # (packet-drop / blanking-gap safe)
                        sidx_interp = None
                        if sidx_arr is not None and len(sidx_arr) >= n_pts:
                            fin_sidx = np.isfinite(sidx_arr[:n_pts])
                            if np.sum(fin_sidx) >= 2:
                                idx_grid = np.arange(n_pts, dtype=float)
                                sidx_interp = np.interp(
                                    idx_grid,
                                    idx_grid[fin_sidx],
                                    sidx_arr[:n_pts][fin_sidx],
                                )
                        use_prop_map = (
                            sidx_interp is None
                            and len(t_arr) >= n_pts
                            and float(t_arr[n_pts - 1]) * fs_use
                            > len(td_clean) * 1.05
                        )

                        def _map_lfp_span(
                            i_start: int, i_end_incl: int
                        ) -> tuple[int, int]:
                            if sidx_interp is not None:
                                s0_r = int(round(float(sidx_interp[i_start])))
                                s1_r = int(
                                    round(
                                        float(sidx_interp[i_end_incl])
                                        + dt_med * fs_use
                                    )
                                )
                            elif use_prop_map:
                                sc_td = float(len(td_clean)) / float(
                                    max(1, n_pts)
                                )
                                s0_r = int(round(i_start * sc_td))
                                s1_r = int(round((i_end_incl + 1) * sc_td))
                            else:
                                s0_r = int(
                                    round(float(t_arr[i_start]) * fs_use)
                                )
                                s1_r = int(
                                    round(
                                        (float(t_arr[i_end_incl]) + dt_med)
                                        * fs_use
                                    )
                                )
                            return s0_r, s1_r

                        plateau_td_slices = []
                        for s_i, e_i, m_v in [*held_runs, *ramp_td_runs]:
                            seg_indices = [
                                idx_c
                                for idx_c in range(s_i, e_i)
                                if valid_mask[idx_c]
                            ]
                            if len(seg_indices) < 2:
                                continue
                            s0_raw, s1_raw = _map_lfp_span(
                                seg_indices[0], seg_indices[-1]
                            )
                            s0_tr = max(0, min(len(td_clean), s0_raw))
                            s1_tr = max(s0_tr, min(len(td_clean), s1_raw))
                            if s1_tr > s0_tr:
                                plateau_td_slices.append(
                                    (s0_tr, s1_tr, float(m_v))
                                )

                        ctx_td_slices = []
                        for w0_b, w1_b, m_b, _, m_run in causal_all_blocks:
                            s0_c_raw, s1_c_raw = _map_lfp_span(w0_b, w1_b - 1)
                            s0_c = max(0, min(len(td_clean) - 1, s0_c_raw))
                            s1_c = max(s0_c + 1, min(len(td_clean), s1_c_raw))
                            ctx_td_slices.append(
                                (
                                    s0_c,
                                    s1_c,
                                    round(m_b, 2),
                                    round(float(t_arr[w0_b]), 1),
                                    bool(
                                        (m_run in held_run_keys)
                                        or ((w0_b, w1_b) in kept_ramp_keys)
                                    ),
                                )
                            )

                        def _eval_td_band(
                            f_lo_b: float,
                            f_hi_b: float,
                            b_label: str,
                            b_center: float | None = None,
                        ) -> dict | None:
                            f_lo_c = max(1.0, float(f_lo_b))
                            f_hi_c = min(fs_use * 0.48, float(f_hi_b))
                            if f_hi_c <= f_lo_c + 0.5:
                                return None
                            sos_b = butter(
                                4,
                                [f_lo_c, f_hi_c],
                                btype="bandpass",
                                fs=fs_use,
                                output="sos",
                            )
                            x_bp = sosfiltfilt(sos_b, td_clean)
                            td_level_wins: dict = {}
                            td_level_durs: dict = {}
                            for s0_tr, s1_tr, m_v in plateau_td_slices:
                                seg_bp = x_bp[s0_tr:s1_tr]
                                if len(seg_bp) < win_td:
                                    if len(seg_bp) >= int(0.4 * fs_use):
                                        rms_v = float(
                                            np.sqrt(np.mean(seg_bp**2))
                                        )
                                        td_level_wins.setdefault(
                                            m_v, []
                                        ).append(rms_v)
                                        td_level_durs[m_v] = (
                                            td_level_durs.get(m_v, 0.0)
                                            + len(seg_bp) / fs_use
                                        )
                                    continue
                                w_rms = [
                                    float(
                                        np.sqrt(
                                            np.mean(
                                                seg_bp[w0 : w0 + win_td] ** 2
                                            )
                                        )
                                    )
                                    for w0 in range(
                                        0, len(seg_bp) - win_td + 1, hop_td
                                    )
                                ]
                                td_level_wins.setdefault(m_v, []).extend(w_rms)
                                td_level_durs[m_v] = (
                                    td_level_durs.get(m_v, 0.0)
                                    + len(seg_bp) / fs_use
                                )

                            td_steps_b = []
                            sorted_mas = sorted(td_level_wins.keys())
                            for ma_val in sorted_mas:
                                w_arr = np.asarray(
                                    td_level_wins[ma_val], dtype=float
                                )
                                med_uv = float(np.median(w_arr))
                                mean_uv = float(np.mean(w_arr))
                                sd_uv = (
                                    float(np.std(w_arr, ddof=1))
                                    if len(w_arr) > 1
                                    else 0.0
                                )
                                n_eff_w = max(1.0, 0.5 * (len(w_arr) + 1))
                                sem_uv = (
                                    float(sd_uv / np.sqrt(n_eff_w))
                                    if len(w_arr) > 1
                                    else 0.0
                                )
                                s2_ref = step_2hz_by_ma.get(
                                    round(ma_val, 2), {}
                                )
                                dur_td = round(
                                    float(td_level_durs.get(ma_val, 0.0)), 1
                                )
                                td_steps_b.append(
                                    {
                                        "ma_level": round(ma_val, 2),
                                        "n_windows": len(w_arr),
                                        "is_brief_hold": bool(
                                            s2_ref.get(
                                                "is_brief_hold", dur_td < 12.0
                                            )
                                        ),
                                        "is_ramp_bin": bool(
                                            s2_ref.get("is_ramp_bin", False)
                                        ),
                                        "ramp_ma_min": float(
                                            s2_ref.get(
                                                "ramp_ma_min", round(ma_val, 2)
                                            )
                                        ),
                                        "ramp_ma_max": float(
                                            s2_ref.get(
                                                "ramp_ma_max", round(ma_val, 2)
                                            )
                                        ),
                                        "duration_sec": dur_td,
                                        "settled_lfp": mean_uv,
                                        "mean_lfp": mean_uv,
                                        "median_lfp": med_uv,
                                        "raw_median_uv": med_uv,
                                        "raw_mean_uv": mean_uv,
                                        "sem_lfp": sem_uv,
                                        "sd_lfp": sd_uv,
                                        "mapped_au_lfp": float(
                                            s2_ref.get("mean_lfp", 0.0)
                                        ),
                                    }
                                )
                            if len(td_steps_b) < 2:
                                return None

                            base_td_uv = float(td_steps_b[0]["mean_lfp"])
                            for ts in td_steps_b:
                                if base_td_uv > 1e-9:
                                    supp_td = float(
                                        100.0
                                        * (base_td_uv - ts["mean_lfp"])
                                        / base_td_uv
                                    )
                                else:
                                    supp_td = 0.0
                                ts["suppression_pct"] = supp_td
                                ts["settled_suppression_pct"] = supp_td

                            lm_td = _resolve_imin_imax_window(
                                td_steps_b, "n_windows", 18
                            )
                            max_supp_td = float(lm_td["max_supp"])
                            pk_ma_td = float(lm_td["peak_ma"])
                            imin_td_step = lm_td["i_min_step"]
                            imax_td_step = lm_td["i_max_step"]
                            rebound_td = [
                                s
                                for s in td_steps_b[1:]
                                if s["ma_level"] > pk_ma_td + 1e-6
                                and (max_supp_td - s["suppression_pct"]) >= 10.0
                            ]
                            has_rebound_td = bool(
                                max_supp_td >= 15.0 and rebound_td
                            )
                            rebound_ma_td = (
                                float(rebound_td[0]["ma_level"])
                                if has_rebound_td
                                else None
                            )
                            td_lo_au = (
                                float(imax_td_step["mapped_au_lfp"])
                                if imax_td_step is not None
                                and float(
                                    imax_td_step.get("mapped_au_lfp", 0.0)
                                )
                                > 0.0
                                else sugg_lower_lfp
                            )
                            td_up_au = (
                                float(imin_td_step["mapped_au_lfp"])
                                if imin_td_step is not None
                                and lm_td["cliff_mode"]
                                not in (
                                    "terminal_cliff_bracket",
                                    "interpolated_ed20",
                                    "mild_single_step",
                                )
                                and float(
                                    imin_td_step.get("mapped_au_lfp", 0.0)
                                )
                                > td_lo_au
                                else max(
                                    sugg_upper_lfp,
                                    td_lo_au + max(1.0, 0.05 * base_lfp),
                                )
                            )
                            td_context_blocks = [
                                {
                                    "ma": c_ma,
                                    "lfp": float(
                                        np.sqrt(np.mean(x_bp[c_s0:c_s1] ** 2))
                                    ),
                                    "t_sec": c_t,
                                    "included": c_inc,
                                }
                                for (
                                    c_s0,
                                    c_s1,
                                    c_ma,
                                    c_t,
                                    c_inc,
                                ) in ctx_td_slices
                            ]
                            return {
                                "steps": td_steps_b,
                                "context_blocks": td_context_blocks,
                                "band_label": b_label,
                                "center_hz": round(float(b_center), 2)
                                if b_center is not None
                                else None,
                                "f_lo": round(f_lo_c, 2),
                                "f_hi": round(f_hi_c, 2),
                                "baseline_ma": float(td_steps_b[0]["ma_level"]),
                                "baseline_lfp": base_td_uv,
                                "max_tested_ma": float(
                                    td_steps_b[-1]["ma_level"]
                                ),
                                "max_suppression_pct": max_supp_td,
                                "peak_suppression_ma": pk_ma_td,
                                "has_rebound": has_rebound_td,
                                "rebound_from_ma": rebound_ma_td,
                                "cliff_mode": lm_td["cliff_mode"],
                                "i_min_ma": lm_td["i_min_ma"],
                                "i_max_ma": lm_td["i_max_ma"],
                                "i_min_suppression_pct": lm_td["i_min_supp"],
                                "i_max_suppression_pct": lm_td["i_max_supp"],
                                "suggested_upper_uv": float(
                                    lm_td["sugg_upper"]
                                ),
                                "suggested_lower_uv": float(
                                    lm_td["sugg_lower"]
                                ),
                                "suggested_upper_au": td_up_au,
                                "suggested_lower_au": td_lo_au,
                            }

                        eff_band = (
                            target_band
                            if (
                                target_band is not None
                                and len(target_band) >= 2
                            )
                            else beta_band
                        )
                        upstream_fooof = cls._resolve_upstream_fooof_peak(
                            td_arr,
                            fs_use,
                            (float(eff_band[0]), float(eff_band[1])),
                        )
                        fooof_cf = float(upstream_fooof["cf"])
                        mode_s = str(td_foi_mode or "programmed").lower()
                        if "fooof" in mode_s:
                            foi_src_mode = "fooof_peak"
                            c_hz = min(max(2.0, fooof_cf), fs_use * 0.45)
                            foi_lo = max(1.0, c_hz - float(foi_half_bw_hz))
                            foi_hi = min(
                                fs_use * 0.48, c_hz + float(foi_half_bw_hz)
                            )
                            foi_lbl = (
                                f"FOOOF {c_hz:.2f} Hz "
                                f"({foi_lo:.1f}–{foi_hi:.1f} Hz · "
                                f"{fft_size}-pt FFT)"
                            )
                            td_250hz = _eval_td_band(
                                foi_lo, foi_hi, foi_lbl, b_center=c_hz
                            )
                        elif "custom" in mode_s:
                            foi_src_mode = "custom"
                            raw_c = (
                                td_custom_foi_hz
                                if td_custom_foi_hz is not None
                                else (
                                    freq_hz if freq_hz is not None else fooof_cf
                                )
                            )
                            c_hz = min(max(2.0, float(raw_c)), fs_use * 0.45)
                            foi_lo = max(1.0, c_hz - float(foi_half_bw_hz))
                            foi_hi = min(
                                fs_use * 0.48, c_hz + float(foi_half_bw_hz)
                            )
                            foi_lbl = (
                                f"Custom FOI {c_hz:.2f} Hz "
                                f"({foi_lo:.1f}–{foi_hi:.1f} Hz · "
                                f"{fft_size}-pt FFT)"
                            )
                            td_250hz = _eval_td_band(
                                foi_lo, foi_hi, foi_lbl, b_center=c_hz
                            )
                        elif freq_hz is not None and 2.0 <= float(freq_hz) <= (
                            fs_use * 0.45
                        ):
                            foi_src_mode = "programmed"
                            foi_lo = max(
                                1.0, float(freq_hz) - float(foi_half_bw_hz)
                            )
                            foi_hi = min(
                                fs_use * 0.48,
                                float(freq_hz) + float(foi_half_bw_hz),
                            )
                            foi_lbl = (
                                f"FOI {float(freq_hz):.2f} Hz "
                                f"({foi_lo:.1f}–{foi_hi:.1f} Hz · "
                                f"{fft_size}-pt FFT)"
                            )
                            td_250hz = _eval_td_band(
                                foi_lo,
                                foi_hi,
                                foi_lbl,
                                b_center=float(freq_hz),
                            )
                        else:
                            foi_src_mode = "programmed"
                            b_lo = float(eff_band[0])
                            b_hi = float(eff_band[1])
                            b_name = classify_oscillation_band(
                                0.5 * (b_lo + b_hi), short=True
                            )
                            b_lbl = (
                                f"Beta Band ({b_lo:.1f}–{b_hi:.1f} Hz)"
                                if (
                                    abs(b_lo - 13.0) < 1e-6
                                    and abs(b_hi - 30.0) < 1e-6
                                )
                                else f"{b_name} Band ({b_lo:.1f}–{b_hi:.1f} Hz)"
                            )
                            td_250hz = _eval_td_band(
                                b_lo,
                                b_hi,
                                b_lbl,
                                b_center=None,
                            )
                        if isinstance(td_250hz, dict):
                            td_250hz["foi_source_mode"] = foi_src_mode
                            td_250hz["programmed_foi_hz"] = (
                                round(float(freq_hz), 2)
                                if freq_hz is not None
                                else None
                            )
                            td_250hz["fooof_peak_hz"] = round(fooof_cf, 2)
                            td_250hz["fooof_peak_pw_db"] = float(
                                upstream_fooof.get("pw_db", 0.0)
                            )
                            td_250hz["fooof_peak_detected"] = bool(
                                upstream_fooof.get("detected", False)
                            )
            except (
                ValueError,
                TypeError,
                RuntimeError,
                ZeroDivisionError,
                KeyError,
            ):
                td_250hz = None

        return {
            "has_titration": True,
            "titration_direction": titration_direction,
            "steps": steps,
            "context_blocks": context_blocks,
            "baseline_ma": base_ma,
            "baseline_lfp": base_lfp,
            "max_tested_ma": max_tested_ma,
            "max_suppression_pct": float(max_supp),
            "peak_suppression_ma": peak_supp_ma,
            "has_rebound": has_rebound,
            "rebound_from_ma": rebound_from_ma,
            "cliff_mode": cliff_mode,
            "i_min_ma": i_min_ma,
            "i_max_ma": i_max_ma,
            "i_min_suppression_pct": i_min_supp_pct,
            "i_max_suppression_pct": i_max_supp_pct,
            "suggested_upper_lfp": sugg_upper_lfp,
            "suggested_lower_lfp": sugg_lower_lfp,
            "freq_hz": freq_hz,
            "rate_hz": rate_hz,
            "pulse_width_us": pw_us,
            "fs_lfp": float(fs_lfp),
            "fft_size": int(fft_size),
            "fft_bin_hz": float(fft_bin_hz),
            "foi_half_bw_hz": float(foi_half_bw_hz),
            "threshold_mode_label": threshold_mode_label,
            "avg_duration_ms": avg_duration_ms,
            "avg_block_sec": round(float(hw_block_samples * dt_med), 1),
            "min_guaranteed_hold_sec": round(
                float(2.0 * hw_block_samples * dt_med), 1
            ),
            "clinical_summary": clin_sum,
            "td_250hz": td_250hz,
        }


# Required by single-file deployment bundler (tools/build_deployment.py).
StreamingProcessorMixin = StreamingProcessor
