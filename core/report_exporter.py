"""Session Snapshot, EMR Summary, and Interactive Summary Report exporter.

Strictly separates business/data serialization logic from presentation:
all HTML document structure, repeatable UI fragments, and CSS rules live
exclusively under `assets/templates/clinical_report.html`,
`assets/templates/clinical_report_fragments.html`, and
`assets/templates/clinical_report.css`.
"""

import base64
import copy
import html
import json
import os
import re
import sys as _sys
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.io as pio

from core.asset_loader import (
    load_asset_text,
    load_html_fragments,
    render_html_template,
    resolve_asset_path,
)
from core.config import (
    combine_clinician_and_patient_context_notes,
    format_streaming_summary_lines,
    is_non_assignable_widget_state_key,
    normalize_bedside_tw_entries,
    parse_awake_hours_pair,
    resolve_canonical_mcr_method,
    resolve_summary_lfp_plot_data,
    resolve_summary_timezone_info,
    shift_iso_timestamp_str,
    summarize_model_events_and_modalities,
)
from core.i18n import (
    KEY_UI_LANG,
    clone_plotly_figure_with_i18n_base,
    get_ui_lang,
    localize_plotly_figure,
    normalize_ui_lang,
    tr_html_fragment,
    tr_text,
)
from core.session_store import (
    KEY_ACTIVE_DATASET_FP,
    KEY_DATA_SUMMARY_DRAFT_ENABLED,
    KEY_DATA_SUMMARY_DRAFT_LANG,
    KEY_DATA_SUMMARY_DRAFT_TEXT,
    KEY_PATIENT_CLINICAL_NOTE,
    KEY_PATIENT_CLINICAL_TAGS,
    KEY_RESIDENCY_AWAKE_HOURS,
    is_patient_scoped_ui_state_key,
    is_ui_state_owner_matching_model,
    normalize_dataset_fingerprint,
)
from processor import DataProcessor

_LOGO_DATA_URI_CACHE: dict[str, str] = {}
_TRANSPARENT_1X1_GIF_URI = (
    "data:image/gif;base64,"
    "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
)


def _resolve_offline_logo_data_uri(logo_file: str | None = None) -> str:
    """Embed report footer logo as an offline `data:image/...;base64` URI."""
    if isinstance(logo_file, str):
        cleaned = logo_file.strip()
        if cleaned.startswith("data:image/"):
            return cleaned
    else:
        cleaned = ""

    candidates: list[str] = []
    if (
        cleaned
        and not cleaned.startswith(("http://", "https://"))
        and os.path.isfile(cleaned)
    ):
        candidates.append(cleaned)
    candidates.append(resolve_asset_path("logo.jpg"))
    candidates.append(resolve_asset_path("ico/favicon.svg"))

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            mtime = os.path.getmtime(path)
            cache_key = f"{path}:{mtime}"
            cached = _LOGO_DATA_URI_CACHE.get(cache_key)
            if cached is not None:
                return cached
            with open(path, "rb") as fh:
                raw_bytes = fh.read()
            ext = os.path.splitext(path)[1].lower()
            mime_map = {
                ".svg": "image/svg+xml",
                ".png": "image/png",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }
            mime = mime_map.get(ext, "image/jpeg")
            encoded = base64.b64encode(raw_bytes).decode("ascii")
            uri = f"data:{mime};base64,{encoded}"
            _LOGO_DATA_URI_CACHE[cache_key] = uri
            return uri
        except OSError:
            continue
    return _TRANSPARENT_1X1_GIF_URI


_SURVEY_MODALITY_NAMES = (
    "BrainSense Survey",
    "LFP Montage Time Domain (Brainsense Surveys)",
)
_STREAMING_MODALITY_NAMES = (
    "BrainSense Streaming",
    "Indefinite Streaming",
    "BrainSense Survey",
    "LFP Montage Time Domain (Brainsense Surveys)",
    "Calibration Tests",
)
_BURST_INFO_LABELS = {
    "Beta Burst & FOOOF Peak Trends",
    "Oscillatory Burst & FOOOF Peak Trends",
    "Aperiodic (1/f) Peak Fit & Oscillatory Burst Quantification",
}


def _as_map(val: Any) -> Mapping[str, Any]:
    """Return ``val`` if it is a ``Mapping``, else an empty dict."""
    return val if isinstance(val, Mapping) else {}


def _is_scalar_na(val: Any) -> bool:
    """Return True if ``val`` is None or a scalar NA/NaN/NaT value."""
    if val is None:
        return True
    if isinstance(
        val,
        (
            dict,
            list,
            tuple,
            set,
            np.ndarray,
            pd.Series,
            pd.DataFrame,
            pd.Index,
        ),
    ):
        return False
    res = pd.isna(val)
    return bool(res) if np.isscalar(res) else False


def _as_seq(val: Any) -> list[Any]:
    """Coerce sequence/Series/ndarray/non-empty str to a non-NA list."""
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _as_seq(val.item())
    if isinstance(val, (list, tuple, set)):
        return [x for x in val if not _is_scalar_na(x)]
    if isinstance(val, (pd.Series, np.ndarray)):
        return [x for x in val.tolist() if not _is_scalar_na(x)]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _finite_num(val: Any) -> float | None:
    """Return finite float (excluding bool/np.bool_) or None."""
    if not isinstance(val, (int, float, np.integer, np.floating)) or isinstance(
        val, (bool, np.bool_)
    ):
        return None
    try:
        f_val = float(val)
    except OverflowError:
        return None
    return f_val if np.isfinite(f_val) else None


def _fmt_clean_num(val: Any, min_val: float = 0.0) -> str | None:
    """Format finite number >= min_val cleanly (int-preserving), else None."""
    f_val = _finite_num(val)
    if f_val is None or f_val < min_val:
        return None
    return str(int(f_val)) if f_val.is_integer() else str(round(f_val, 2))


def _num_or(val: Any, default: float) -> float:
    """Return finite float value or ``default``."""
    num = _finite_num(val)
    return default if num is None else num


class ClinicalReportExporter:
    """Domain service for JSON snapshots, EMR notes, and HTML reports."""

    @staticmethod
    def build_pruned_dataset(
        orig_json: dict[str, Any],
        fields_to_check: dict[str, str],
        export_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a pruned Medtronic-compatible JSON dataset for export.

        Contains only the modalities, dates, recordings, events, and channels
        currently selected in `export_context`. Deselected items are stripped
        so they cannot be recovered when reloading the snapshot.
        """
        ctx_in = _as_map(export_context)
        orig = orig_json if isinstance(orig_json, dict) else {}
        pruned: dict[str, Any] = {}

        # 1. Preserve patient, device, battery, lead, and active group metadata
        meta_keys = (
            "PatientInformation",
            "DeviceInformation",
            "BatteryInformation",
            "BatteryReminder",
            "LeadConfiguration",
            "Stimulation",
            "Groups",
            "SessionDate",
            "AbnormalEnd",
            "FullyReadForSession",
            "ReadAllStatus",
            "ProgrammerTimezone",
            "ProgrammerUtcOffset",
            "ProgrammerLocale",
            "ProgrammerVersion",
            "DeviceName",
            "ProgrammerName",
            "_loaded_file_names",
        )
        for mk in meta_keys:
            if mk in orig:
                pruned[mk] = copy.deepcopy(orig[mk])

        selected_modalities = _as_seq(ctx_in.get("selected_data"))
        norm_modalities = set()
        for mod_label in selected_modalities:
            if not isinstance(mod_label, str):
                continue
            if mod_label in (
                "Chronic LFP Timeline (Trend Logs)",
                "LFP Trend Logs",
            ):
                norm_modalities.add("LFP Timeline")
            else:
                norm_modalities.add(mod_label)

        raw_orig_diag = orig.get("DiagnosticData")
        orig_diag: dict[str, Any] = (
            raw_orig_diag if isinstance(raw_orig_diag, dict) else {}
        )
        pruned_diag: dict[str, Any] = {}

        # 2. LFP Timeline pruning (strip deselected dates & deselected events)
        if "LFP Timeline" in norm_modalities:
            tl_ctx = _as_map(ctx_in.get("lfp_timeline"))
            sel_dates = _as_seq(tl_ctx.get("selected_dates")) or _as_seq(
                ctx_in.get("lfp_selected_dates")
            )

            def _norm_utc_date(raw_dt: Any) -> str:
                s_dt = str(raw_dt or "").strip()
                if not s_dt:
                    return ""
                if len(s_dt) == 10 and s_dt[4:5] == "-" and s_dt[7:8] == "-":
                    return s_dt
                iso_val = (
                    f"{s_dt[:-1]}+00:00" if s_dt.endswith(("Z", "z")) else s_dt
                )
                try:
                    parsed_dt = datetime.fromisoformat(iso_val)
                    if parsed_dt.tzinfo is not None:
                        parsed_dt = parsed_dt.astimezone(timezone.utc)
                    return parsed_dt.strftime("%Y-%m-%d")
                except ValueError:
                    return s_dt.split("T", maxsplit=1)[0].split(
                        " ", maxsplit=1
                    )[0]

            sel_date_prefixes = {
                d_pref
                for d_pref in (_norm_utc_date(d) for d in sel_dates)
                if d_pref
            }

            orig_lfp_logs = orig_diag.get("LFPTrendLogs")
            if isinstance(orig_lfp_logs, dict):
                pruned_lfp_logs = {}
                for hemi_key, date_dict in orig_lfp_logs.items():
                    if isinstance(date_dict, dict):
                        kept_dates = {}
                        for dt_k, entries in date_dict.items():
                            dt_prefix = _norm_utc_date(dt_k)
                            if (
                                not sel_dates
                                or dt_k in sel_dates
                                or dt_prefix in sel_date_prefixes
                            ):
                                kept_dates[dt_k] = copy.deepcopy(entries)
                        if kept_dates:
                            pruned_lfp_logs[hemi_key] = kept_dates
                if pruned_lfp_logs:
                    pruned_diag["LFPTrendLogs"] = pruned_lfp_logs

            sel_events_df = tl_ctx.get("selected_events")
            if sel_events_df is None:
                sel_events_df = ctx_in.get("lfp_selected_events")
            add_info = _as_seq(tl_ctx.get("selected_additional_info"))
            include_all_in_range = (
                "Event Frequency Snapshots (All in Date Range)" in add_info
            )
            orig_snaps = orig_diag.get("LfpFrequencySnapshotEvents")
            if isinstance(orig_snaps, list):
                allowed_ev_sigs = set()
                if (
                    isinstance(sel_events_df, pd.DataFrame)
                    and not sel_events_df.empty
                ):
                    for _, erow in sel_events_df.iterrows():
                        allowed_ev_sigs.add(
                            (
                                str(erow.get("Date Time") or ""),
                                str(erow.get("Event ID") or ""),
                                str(erow.get("Event Name") or ""),
                            )
                        )
                kept_snaps = []
                for ev in orig_snaps:
                    if not isinstance(ev, dict):
                        continue
                    ev_dt = str(ev.get("DateTime") or "")
                    ev_dt_prefix = _norm_utc_date(ev_dt)
                    ev_sig = (
                        ev_dt,
                        str(ev.get("EventID") or ""),
                        str(ev.get("EventName") or ""),
                    )
                    in_date_scope = (
                        not sel_date_prefixes
                        or ev_dt_prefix in sel_date_prefixes
                    )
                    if ev_sig in allowed_ev_sigs or (
                        include_all_in_range
                        and in_date_scope
                        and ev.get("LfpFrequencySnapshotEvents")
                    ):
                        kept_snaps.append(copy.deepcopy(ev))
                if kept_snaps:
                    pruned_diag["LfpFrequencySnapshotEvents"] = kept_snaps

            orig_elogs = orig_diag.get("EventLogs")
            if isinstance(orig_elogs, list):
                if sel_date_prefixes:
                    kept_elogs = [
                        copy.deepcopy(elog)
                        for elog in orig_elogs
                        if isinstance(elog, dict)
                        and _norm_utc_date(
                            elog.get("DateTime") or elog.get("SessionDate")
                        )
                        in sel_date_prefixes
                    ]
                else:
                    kept_elogs = copy.deepcopy(orig_elogs)
                if kept_elogs:
                    pruned_diag["EventLogs"] = kept_elogs

            if (
                "GroupHistory" in orig
                and "Group History" not in norm_modalities
            ):
                pruned["GroupHistory"] = copy.deepcopy(orig["GroupHistory"])

        # 3. Standalone LFP Frequency Snapshot Events pruning
        if "LFP Frequency Snapshot Events" in norm_modalities:
            snap_ctx = _as_map(ctx_in.get("lfp_frequency_snapshot"))
            sel_events_df = snap_ctx.get("selected_events")
            if sel_events_df is None:
                sel_events_df = ctx_in.get("lfp_freq_selected_events")
            orig_snaps = orig_diag.get("LfpFrequencySnapshotEvents")
            if isinstance(orig_snaps, list):
                allowed_ev_sigs = set()
                if (
                    isinstance(sel_events_df, pd.DataFrame)
                    and not sel_events_df.empty
                ):
                    for _, erow in sel_events_df.iterrows():
                        allowed_ev_sigs.add(
                            (
                                str(erow.get("Date Time") or ""),
                                str(erow.get("Event ID") or ""),
                                str(erow.get("Event Name") or ""),
                            )
                        )
                kept_snaps = [
                    copy.deepcopy(ev)
                    for ev in orig_snaps
                    if isinstance(ev, dict)
                    and (
                        str(ev.get("DateTime") or ""),
                        str(ev.get("EventID") or ""),
                        str(ev.get("EventName") or ""),
                    )
                    in allowed_ev_sigs
                ]
                existing_snaps = pruned_diag.get(
                    "LfpFrequencySnapshotEvents", []
                )
                existing_sigs = {
                    (
                        str(e.get("DateTime") or ""),
                        str(e.get("EventID") or ""),
                        str(e.get("EventName") or ""),
                    )
                    for e in existing_snaps
                    if isinstance(e, dict)
                }
                for ks in kept_snaps:
                    ks_sig = (
                        str(ks.get("DateTime") or ""),
                        str(ks.get("EventID") or ""),
                        str(ks.get("EventName") or ""),
                    )
                    if ks_sig not in existing_sigs:
                        existing_snaps.append(ks)
                        existing_sigs.add(ks_sig)
                pruned_diag["LfpFrequencySnapshotEvents"] = existing_snaps

        if pruned_diag:
            pruned["DiagnosticData"] = pruned_diag

        # 4. Streaming modalities pruning (strip unselected recordings/channels)
        streaming_ctx_map = _as_map(ctx_in.get("streaming"))
        for disp_name in _STREAMING_MODALITY_NAMES:
            if disp_name not in norm_modalities:
                continue
            fallback_key = (
                "LfpMontageTimeDomain" if "Survey" in disp_name else None
            )
            json_key = (fields_to_check or {}).get(disp_name) or fallback_key
            if not json_key:
                continue
            raw_list = orig.get(json_key)
            if not isinstance(raw_list, list):
                continue

            st_ctx = _as_map(streaming_ctx_map.get(disp_name))
            sel_rec_df = st_ctx.get("selected_records")
            raw_sel_channels = st_ctx.get("selected_channels")
            sel_channels = _as_seq(raw_sel_channels)
            virt_ring_enabled = bool(st_ctx.get("virtual_ring_enabled", False))
            explicit_empty_selection = (
                st_ctx.get("selection_valid") is False
                or st_ctx.get("selection_state")
                in ("empty", "empty_records", "empty_channels")
                or (
                    "selected_records" in st_ctx
                    and (
                        sel_rec_df is None
                        or (
                            isinstance(sel_rec_df, pd.DataFrame)
                            and sel_rec_df.empty
                        )
                    )
                )
                or (
                    "selected_channels" in st_ctx
                    and raw_sel_channels is not None
                    and len(sel_channels) == 0
                )
            )
            if explicit_empty_selection:
                pruned[json_key] = []
                continue

            allowed_dts: set[str] = set()
            rec_label_to_dts: dict[str, set[str]] = {}
            if (
                isinstance(sel_rec_df, pd.DataFrame)
                and not sel_rec_df.empty
                and "Date Time" in sel_rec_df.columns
            ):
                for idx_r, (_, sel_row) in enumerate(sel_rec_df.iterrows()):
                    dt_val = sel_row.get("Date Time")
                    if dt_val is None or pd.isna(dt_val):
                        continue
                    dt_s = str(dt_val)
                    allowed_dts.add(dt_s)
                    raw_lbl = (
                        sel_row.get("Recording")
                        if (
                            "Recording" in sel_row
                            and pd.notna(sel_row.get("Recording"))
                        )
                        else (
                            sel_row.get("Rec #")
                            if (
                                "Rec #" in sel_row
                                and pd.notna(sel_row.get("Rec #"))
                            )
                            else None
                        )
                    )
                    norm_lbl = re.sub(
                        r"\s+",
                        " ",
                        DataProcessor.normalize_rec_label(
                            raw_lbl, idx_r + 1
                        ).strip(),
                    ).upper()
                    rec_label_to_dts.setdefault(norm_lbl, set()).add(dt_s)

            raw_rec_ids = st_ctx.get("selected_record_ids")
            id_ch_snap = st_ctx.get("selected_channels_for_record_ids")
            use_exact_ids = isinstance(raw_rec_ids, (list, tuple, set)) and (
                id_ch_snap is None
                or _as_seq(raw_sel_channels) == _as_seq(id_ch_snap)
            )

            kept_records = []
            seen_kept_ids: set[str] = set()
            if use_exact_ids:
                allowed_rec_ids = {
                    str(rid) for rid in (raw_rec_ids or ()) if rid
                }
                for rec in raw_list:
                    if not isinstance(rec, dict):
                        continue
                    rec_dt = str(rec.get("FirstPacketDateTime") or "")
                    if "selected_records" in st_ctx and (
                        not allowed_dts or rec_dt not in allowed_dts
                    ):
                        continue
                    rid = DataProcessor.compute_timedomain_record_id(rec)
                    if rid not in allowed_rec_ids or rid in seen_kept_ids:
                        continue
                    seen_kept_ids.add(rid)
                    rec_copy = copy.deepcopy(rec)
                    if isinstance(rec_copy.get("TimeDomainData"), np.ndarray):
                        rec_copy["TimeDomainData"] = rec_copy[
                            "TimeDomainData"
                        ].tolist()
                    kept_records.append(rec_copy)
            else:
                channel_specs: list[
                    tuple[frozenset[str] | None, str, int | None]
                ] = []
                virt_specs: list[
                    tuple[
                        frozenset[str] | None,
                        str,
                        str,
                        int,
                        tuple[str, ...],
                    ]
                ] = []
                for raw_c in sel_channels:
                    c_str = str(raw_c or "").strip()
                    if not c_str:
                        continue
                    m_rec = re.match(
                        r"^(Rec\s+\d+)\s*-\s*(.+)$",
                        c_str,
                        flags=re.IGNORECASE,
                    )
                    if m_rec:
                        lbl_k = re.sub(
                            r"\s+", " ", m_rec.group(1).strip()
                        ).upper()
                        scoped_dts: frozenset[str] | None = (
                            frozenset(rec_label_to_dts.get(lbl_k, ()))
                            if rec_label_to_dts
                            else None
                        )
                        ch_body = m_rec.group(2).strip()
                    else:
                        scoped_dts = None
                        ch_body = c_str
                    m_dup = re.match(r"^(.+?)\s+#(\d+)$", ch_body)
                    if m_dup:
                        base_c = m_dup.group(1).strip()
                        req_ord: int | None = int(m_dup.group(2))
                    else:
                        base_c = ch_body
                        req_ord = None
                    base_norm = base_c.upper().replace(" ", "-")
                    channel_specs.append((scoped_dts, base_norm, req_ord))
                    if virt_ring_enabled and "VIRTUAL" in base_norm:
                        hemi_v = "LEFT" if "LEFT" in base_norm else "RIGHT"
                        req_pairs = (
                            ("0-3", "1-3")
                            if base_norm.startswith("0-1-")
                            else (
                                ("0-3", "0-2")
                                if base_norm.startswith("2-3-")
                                else ("0-2", "0-3", "1-3")
                            )
                        )
                        virt_specs.append(
                            (
                                scoped_dts,
                                base_norm.split("-(", maxsplit=1)[0],
                                hemi_v,
                                1 if req_ord is None else req_ord,
                                req_pairs,
                            )
                        )

                candidate_recs: list[tuple[dict[str, Any], str, str]] = []
                for rec in raw_list:
                    if not isinstance(rec, dict):
                        continue
                    rec_dt = str(rec.get("FirstPacketDateTime") or "")
                    if "selected_records" in st_ctx and (
                        not allowed_dts or rec_dt not in allowed_dts
                    ):
                        continue
                    rid = DataProcessor.compute_timedomain_record_id(rec)
                    candidate_recs.append((rec, rec_dt, rid))

                virt_matched_rids: set[str] = set()
                vr_active_scopes: set[tuple[str, str]] = set()
                if virt_specs and candidate_recs:
                    vr_df = pd.DataFrame(
                        [
                            {"Recording": idx + 1, "Date Time": dt_v}
                            for idx, dt_v in enumerate(
                                dict.fromkeys(
                                    r_dt for _, r_dt, _ in candidate_recs
                                )
                            )
                        ]
                    )
                    vr_filtered = DataProcessor.filter_brainsense_timedomain(
                        [r_obj for r_obj, _, _ in candidate_recs],
                        vr_df,
                        outlier_threshold=None,
                        bandpass_filter={},
                        raw_json=orig,
                        modality=json_key,
                    )
                    dp = DataProcessor
                    vr_td = dp.reconstruct_indefinite_streaming_virtual_rings(
                        vr_filtered
                    )
                    for vr_rec in vr_td:
                        vr_dt = str(vr_rec.get("key") or "")
                        for vr_k, vr_obj in vr_rec.items():
                            if not isinstance(vr_obj, dict) or not vr_obj.get(
                                "VirtualMontage"
                            ):
                                continue
                            vr_pair = (
                                str(vr_obj.get("BaseChannel") or "")
                                .strip()
                                .upper()
                                .replace(" ", "-")
                                .split("-(", maxsplit=1)[0]
                            )
                            vr_hemi = "LEFT" if "LEFT" in vr_pair else "RIGHT"
                            vr_active_scopes.add((vr_dt, vr_hemi))
                            m_vdup = re.search(r"\s+#(\d+)$", str(vr_k))
                            vr_ord = int(m_vdup.group(1)) if m_vdup else 1
                            for (
                                sc_dts,
                                req_pair,
                                _,
                                req_v_ord,
                                _,
                            ) in virt_specs:
                                if (
                                    (sc_dts is None or vr_dt in sc_dts)
                                    and vr_pair == req_pair
                                    and vr_ord == req_v_ord
                                ):
                                    virt_matched_rids.update(
                                        vr_obj.get("_source_record_ids") or ()
                                    )
                                    break

                ord_tracker: dict[tuple[str, str], list[str]] = {}
                for rec, rec_dt, rid in candidate_recs:
                    if rid in seen_kept_ids:
                        continue
                    ch_trans = DataProcessor.transform_channel(
                        rec.get("Channel", "")
                    )
                    ch_survey = ch_trans
                    if isinstance(ch_trans, str) and "-" in ch_trans:
                        parts = ch_trans.rsplit("-", 2)
                        parts[1:] = [p.capitalize() for p in parts[1:]]
                        ch_survey = "-".join(parts)

                    ch_t_norm = str(ch_trans).strip().upper().replace(" ", "-")
                    ch_s_norm = str(ch_survey).strip().upper().replace(" ", "-")
                    ord_key = (rec_dt, ch_s_norm)
                    seen_for_ch = ord_tracker.setdefault(ord_key, [])
                    if rid not in seen_for_ch:
                        seen_for_ch.append(rid)
                    distinct_ord = seen_for_ch.index(rid) + 1

                    if channel_specs:
                        ch_match = False
                        for sc_dts, b_norm, r_ord in channel_specs:
                            if sc_dts is not None and rec_dt not in sc_dts:
                                continue
                            if b_norm not in (ch_t_norm, ch_s_norm):
                                continue
                            target_ord = 1 if r_ord is None else r_ord
                            if distinct_ord == target_ord:
                                ch_match = True
                                break
                        if not ch_match and rid in virt_matched_rids:
                            ch_match = True
                        elif not ch_match and virt_specs:
                            for (
                                sc_dts,
                                _,
                                hemi_v,
                                req_v_ord,
                                req_pairs,
                            ) in virt_specs:
                                if (
                                    (sc_dts is None or rec_dt in sc_dts)
                                    and (rec_dt, hemi_v) not in vr_active_scopes
                                    and distinct_ord == req_v_ord
                                    and any(
                                        ch_t_norm
                                        in (
                                            f"{rp}-{hemi_v}",
                                            f"{rp}-{hemi_v}-RING",
                                        )
                                        for rp in req_pairs
                                    )
                                ):
                                    ch_match = True
                                    break
                        if not ch_match:
                            continue
                    seen_kept_ids.add(rid)
                    rec_copy = copy.deepcopy(rec)
                    if isinstance(rec_copy.get("TimeDomainData"), np.ndarray):
                        rec_copy["TimeDomainData"] = rec_copy[
                            "TimeDomainData"
                        ].tolist()
                    kept_records.append(rec_copy)

            pruned[json_key] = kept_records

            if disp_name == "BrainSense Streaming" and isinstance(
                orig.get("BrainSenseLfp"), list
            ):
                has_filter = bool(
                    "selected_records" in st_ctx
                    or "selected_channels" in st_ctx
                    or use_exact_ids
                )
                if has_filter:
                    paired_ids = {
                        id(
                            DataProcessor.find_paired_brainsense_lfp_record(
                                td_r, orig["BrainSenseLfp"]
                            )
                        )
                        for td_r in kept_records
                    }
                    companion_lfp = [
                        copy.deepcopy(lrec)
                        for lrec in orig["BrainSenseLfp"]
                        if isinstance(lrec, dict) and id(lrec) in paired_ids
                    ]
                else:
                    companion_lfp = [
                        copy.deepcopy(lrec)
                        for lrec in orig["BrainSenseLfp"]
                        if isinstance(lrec, dict)
                    ]
                if companion_lfp:
                    pruned["BrainSenseLfp"] = companion_lfp

        # 5. Standalone BrainSense LFP pruning
        if "BrainSense LFP" in norm_modalities:
            bslfp_ctx = _as_map(ctx_in.get("brainsense_lfp"))
            sel_rec_df = bslfp_ctx.get("selected_records")
            if sel_rec_df is None:
                sel_rec_df = ctx_in.get("brainsense_lfp_selected_records")
            orig_bslfp = orig.get("BrainSenseLfp")
            if isinstance(orig_bslfp, list):
                explicit_empty_bslfp = (
                    bslfp_ctx.get("selection_valid") is False
                    or bslfp_ctx.get("selection_state")
                    in ("empty", "empty_records")
                    or (
                        (
                            "selected_records" in bslfp_ctx
                            or "brainsense_lfp_selected_records" in ctx_in
                        )
                        and (
                            sel_rec_df is None
                            or (
                                isinstance(sel_rec_df, pd.DataFrame)
                                and sel_rec_df.empty
                            )
                        )
                    )
                )
                if explicit_empty_bslfp:
                    pruned.setdefault("BrainSenseLfp", [])
                else:
                    allowed_record_ids = set()
                    allowed_pairs = set()
                    if (
                        isinstance(sel_rec_df, pd.DataFrame)
                        and not sel_rec_df.empty
                    ):
                        for _, rrow in sel_rec_df.iterrows():
                            rid = str(rrow.get("_record_id") or "").strip()
                            if rid:
                                allowed_record_ids.add(rid)
                            else:
                                allowed_pairs.add(
                                    (
                                        str(rrow.get("Date Time") or ""),
                                        str(rrow.get("Channel") or "")
                                        .strip()
                                        .upper()
                                        .replace(" ", "-"),
                                    )
                                )
                    kept_bslfp = list(pruned.get("BrainSenseLfp") or [])
                    existing_identities = {
                        DataProcessor.compute_brainsense_lfp_record_id(er)
                        for er in kept_bslfp
                        if isinstance(er, dict)
                    }
                    for lrec in orig_bslfp:
                        if not isinstance(lrec, dict):
                            continue
                        rec_id = DataProcessor.compute_brainsense_lfp_record_id(
                            lrec
                        )
                        if allowed_record_ids:
                            is_allowed = rec_id in allowed_record_ids
                        elif allowed_pairs:
                            ch_str = DataProcessor.transform_channel(
                                lrec.get("Channel", "")
                            )
                            pair = (
                                str(lrec.get("FirstPacketDateTime") or ""),
                                str(ch_str).strip().upper().replace(" ", "-"),
                            )
                            is_allowed = pair in allowed_pairs
                        else:
                            is_allowed = True
                        if is_allowed and rec_id not in existing_identities:
                            kept_bslfp.append(copy.deepcopy(lrec))
                            existing_identities.add(rec_id)
                    pruned["BrainSenseLfp"] = kept_bslfp

        # 6. Group History pruning
        if "Group History" in norm_modalities:
            gh_ctx = _as_map(ctx_in.get("group_history"))
            sel_gh_df = gh_ctx.get("selected_records")
            if sel_gh_df is None:
                sel_gh_df = ctx_in.get("group_history_selected_records")
            orig_gh = orig.get("GroupHistory")
            if isinstance(orig_gh, list):
                explicit_empty_gh = (
                    gh_ctx.get("selection_valid") is False
                    or gh_ctx.get("selection_state")
                    in ("empty", "empty_records")
                    or (
                        (
                            "selected_records" in gh_ctx
                            or "group_history_selected_records" in ctx_in
                        )
                        and (
                            sel_gh_df is None
                            or (
                                isinstance(sel_gh_df, pd.DataFrame)
                                and sel_gh_df.empty
                            )
                        )
                    )
                )
                if explicit_empty_gh:
                    pruned["GroupHistory"] = []
                else:
                    allowed_gh_dts = set()
                    if (
                        isinstance(sel_gh_df, pd.DataFrame)
                        and not sel_gh_df.empty
                        and "Date Time" in sel_gh_df.columns
                    ):
                        allowed_gh_dts = {
                            str(dt)
                            for dt in sel_gh_df["Date Time"].tolist()
                            if dt is not None
                        }
                    pruned["GroupHistory"] = [
                        copy.deepcopy(sess)
                        for sess in orig_gh
                        if isinstance(sess, dict)
                        and (
                            not allowed_gh_dts
                            or str(
                                sess.get("SessionDate")
                                or sess.get("DateTime")
                                or ""
                            )
                            in allowed_gh_dts
                        )
                    ]

        # 7. Impedance pruning
        if "Impedance" in norm_modalities and "Impedance" in orig:
            pruned["Impedance"] = copy.deepcopy(orig["Impedance"])

        # 8. Preserve per-visit therapy provenance only for retained records so
        # reloaded snapshots / pruned datasets keep exact visit-level OFF/ON Hz
        # labels without leaking deselected visits.
        retained_sids: set[str] = set()
        retained_sfiles: set[str] = set()

        def _collect_rec_provenance(rec_obj: Any) -> None:
            if not isinstance(rec_obj, dict):
                return
            for sid in rec_obj.get("_source_session_ids") or []:
                s_clean = str(sid or "").strip()
                if s_clean:
                    retained_sids.add(s_clean)
            for sf in rec_obj.get("_source_files") or []:
                f_clean = str(sf or "").strip()
                if f_clean:
                    retained_sfiles.add(f_clean)

        diag_p = pruned.get("DiagnosticData")
        if isinstance(diag_p, dict):
            lfp_p = diag_p.get("LFPTrendLogs")
            if isinstance(lfp_p, dict):
                for date_map in lfp_p.values():
                    for entries in date_map.values():
                        if isinstance(entries, list):
                            for r_it in entries:
                                _collect_rec_provenance(r_it)
            for dkey in ("LfpFrequencySnapshotEvents", "EventLogs"):
                dlist = diag_p.get(dkey)
                if isinstance(dlist, list):
                    for r_it in dlist:
                        _collect_rec_provenance(r_it)
        for p_key, p_val in pruned.items():
            if p_key.startswith("_") or not isinstance(p_val, list):
                continue
            for r_it in p_val:
                _collect_rec_provenance(r_it)

        orig_by_id = orig.get("_session_therapy_by_id")
        if isinstance(orig_by_id, dict) and retained_sids:
            kept_by_id = {
                str(k): copy.deepcopy(v)
                for k, v in orig_by_id.items()
                if str(k) in retained_sids and isinstance(v, dict)
            }
            if kept_by_id:
                pruned["_session_therapy_by_id"] = kept_by_id

        orig_grp_by_id = orig.get("_session_groups_by_id")
        if isinstance(orig_grp_by_id, dict) and retained_sids:
            kept_grp_by_id = {
                str(k): copy.deepcopy(v)
                for k, v in orig_grp_by_id.items()
                if str(k) in retained_sids and isinstance(v, dict)
            }
            if kept_grp_by_id:
                pruned["_session_groups_by_id"] = kept_grp_by_id

        orig_by_file = orig.get("_session_therapy_by_file")
        if isinstance(orig_by_file, dict) and retained_sfiles:
            kept_by_file = {
                str(k): copy.deepcopy(v)
                for k, v in orig_by_file.items()
                if str(k) in retained_sfiles and isinstance(v, dict)
            }
            if kept_by_file:
                pruned["_session_therapy_by_file"] = kept_by_file

        return pruned

    @classmethod
    def build_snapshot_export_bytes(
        cls,
        model: Any,
        export_context: dict[str, Any],
        ui_state: dict[str, Any] | None = None,
        aggrid_selected_rows: dict[str, Any] | None = None,
        clinician_notes: str = "",
    ) -> bytes:
        """Serialize active UI state and pruned dataset to Snapshot JSON bytes.

        Packages a self-contained CommonSense clinical session snapshot that can
        be reloaded deterministically in read-only or interactive review mode
        without re-uploading the full raw Percept JSON archive.

        Args:
            model: Active `DataModel` instance providing `build_pruned_dataset`,
                loaded filenames, patient metadata, and neurostimulator info.
            export_context: Dictionary specifying `selected_data` modalities,
                table selections, and optional `precomputed_plot_data`.
            ui_state: Optional dictionary of serializable Streamlit widget keys
                and active clinical review settings.
            aggrid_selected_rows: Optional mapping of modality table identifiers
                to selected AgGrid row payloads.
            clinician_notes: Optional free-text clinician annotation embedded in
                the exported `SnapshotMeta` header.

        Returns:
            UTF-8 encoded JSON `bytes` containing the pruned Percept dataset,
            `SnapshotMeta` provenance block, `ui_state`, `aggrid_selected_rows`,
            and cached `precomputed_plot_data`.
        """
        pruned_dataset = model.build_pruned_dataset(export_context)
        selected_modalities = _as_seq(
            (export_context or {}).get("selected_data")
        )
        precomputed_plot_data = copy.deepcopy(
            (export_context or {}).get("precomputed_plot_data") or {}
        )
        if getattr(model, "is_snapshot_mode", False):
            snap_pre = getattr(model, "snapshot_precomputed", None)
            if isinstance(snap_pre, dict):
                arch_from_snap: dict[str, Any] = {}
                for slot_key in ("archived_mcr", "mcr"):
                    raw_slot = snap_pre.get(slot_key)
                    if isinstance(raw_slot, dict):
                        for k_s, v_s in raw_slot.items():
                            if isinstance(v_s, dict) and v_s.get(
                                "archived_experimental_result"
                            ):
                                arch_from_snap.setdefault(
                                    str(k_s), copy.deepcopy(v_s)
                                )
                if arch_from_snap:
                    dest_arch = precomputed_plot_data.setdefault(
                        "archived_mcr", {}
                    )
                    for k_a, v_a in arch_from_snap.items():
                        dest_arch.setdefault(k_a, copy.deepcopy(v_a))
        src_files = list(
            getattr(model, "loaded_file_names", None)
            or getattr(model, "_loaded_file_names", None)
            or ["session.json"]
        )
        pat_info = getattr(model, "patient_info", None) or getattr(
            model, "_patient_info", {}
        )
        dev_info = getattr(model, "dev_info", None) or getattr(
            model, "_dev_info", {}
        )
        akku_info = getattr(model, "akku_info", None) or getattr(
            model, "_akku_info", {}
        )
        lead_info = getattr(model, "lead_config_info", None) or getattr(
            model, "_lead_config_info", {}
        )
        integrity_rep = getattr(
            model, "session_integrity_report", None
        ) or getattr(model, "_session_integrity_report", {})

        snapshot_payload = {
            "_dbs_app_snapshot_meta": {
                "format": "commonsense_app_snapshot",
                "schema_version": "1.0",
                "exported_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_files": src_files,
                "selected_modalities": DataProcessor.encode_for_snapshot(
                    selected_modalities
                ),
                "clinician_notes": str(clinician_notes or "").strip(),
            },
            "patient_and_device": DataProcessor.encode_for_snapshot(
                {
                    "patient_info": copy.deepcopy(pat_info),
                    "dev_info": copy.deepcopy(dev_info),
                    "akku_info": copy.deepcopy(akku_info),
                    "lead_config_info": copy.deepcopy(lead_info),
                }
            ),
            "session_integrity_report": DataProcessor.encode_for_snapshot(
                integrity_rep
            ),
            "ui_state": DataProcessor.encode_for_snapshot(ui_state or {}),
            "aggrid_selected_rows": DataProcessor.encode_for_snapshot(
                aggrid_selected_rows or {}
            ),
            "precomputed_plot_data": DataProcessor.encode_for_snapshot(
                precomputed_plot_data
            ),
            "pruned_dataset": DataProcessor.encode_for_snapshot(pruned_dataset),
        }
        return json.dumps(
            snapshot_payload,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    @staticmethod
    def collect_exportable_ui_state(
        session_state_mapping: Any,
    ) -> dict[str, Any]:
        """Extract clean, deterministic widget state for Snapshot persistence.

        Excludes internal caches, raw file uploaders, AgGrid iframe payloads,
        and ephemeral button triggers.
        """
        ui_state: dict[str, Any] = {}
        skip_prefixes = (
            "_lfp_cached_",
            "_lfp_fig_",
            "_lfp_data_",
            "_multi_file_cache_",
            "_active_dataset_",
            "ecg_removed_data_",
            "ecg_diagnostics_",
            "ecg_gate_",
            "ecg_full_cache_",
            "ecg_upstream_",
            "stim_removed_data_",
            "stim_diagnostics_",
            "stim_full_cache_",
            "stim_upstream_",
            "aggrid_selection_",
            "_snapshot_",
            "_hydrated_",
            "_active_aggrid_",
            "_commonsense_",
            "_i18n_",
            "bug_report_",
            "FormSubmitter",
            "export_",
            "download_",
            "percept_json_file_uploader",
        )
        skip_exact = {
            "file_uploader",
            "percept_json_uploader",
            "percept_json_file_uploader",
            "load_demo_dataset_btn",
            "_use_demo_file",
            "commonsense_ui_lang",
            "_top_ui_lang_selector",
            "_sb_ui_lang_selector",
            "_last_synced_emr_ui_lang",
            "_clinician_notes_owner_id",
            "_uploader_widget_gen",
        }
        active_fp = normalize_dataset_fingerprint(
            session_state_mapping.get(KEY_ACTIVE_DATASET_FP)
        )
        for k, v in session_state_mapping.items():
            if not isinstance(k, str):
                continue
            if (
                k in skip_exact
                or any(k.startswith(pfx) for pfx in skip_prefixes)
                or "_stream_ctx_" in k
                or "_patient_ctx_flash" in k
                or k.endswith("__owner_fp")
                or k.endswith("_last_scope_sig")
                or (
                    "_tw_table_" in k
                    and normalize_dataset_fingerprint(
                        session_state_mapping.get(f"{k}__owner_fp", active_fp)
                    )
                    != active_fp
                )
            ):
                continue
            if is_non_assignable_widget_state_key(k, v):
                continue
            if hasattr(v, "to_plotly_json"):
                continue
            if k.endswith("_mcr_extension_protocol"):
                continue
            if k.endswith("_mcr_experimental_extensions"):
                ui_state[k] = False
                continue
            if (
                k.endswith("_mcr_method")
                and resolve_canonical_mcr_method(v) == "behnke_ring_normalized"
            ):
                continue
            try:
                ui_state[k] = copy.deepcopy(v)
            except TypeError:
                continue
        return ui_state

    @classmethod
    def detach_export_value(cls, val: Any) -> Any:
        """Detach mutable export containers while sharing immutable buffers."""
        if isinstance(val, dict):
            return {k: cls.detach_export_value(v) for k, v in val.items()}
        if isinstance(val, list):
            return [cls.detach_export_value(item) for item in val]
        if isinstance(val, tuple):
            return tuple(cls.detach_export_value(item) for item in val)
        if isinstance(val, set):
            return {cls.detach_export_value(item) for item in val}
        if isinstance(val, pd.DataFrame):
            return val.copy(deep=True)
        if isinstance(val, np.ndarray):
            return val if not val.flags.writeable else val.copy()
        return val

    @classmethod
    def capture_detached_export_packet(
        cls,
        model: Any,
        export_context: dict[str, Any] | None,
        session_state_mapping: Any,
        clinician_notes: str = "",
        captured_figures: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Snapshot render-thread UI, selection, figure, and model state."""
        owner_matches = is_ui_state_owner_matching_model(
            session_state_mapping, model
        )
        ui_state = cls.collect_exportable_ui_state(session_state_mapping)
        if not owner_matches:
            for k_scrub in list(ui_state.keys()):
                if is_patient_scoped_ui_state_key(k_scrub):
                    ui_state.pop(k_scrub, None)
        raw_aggrid = (
            session_state_mapping.get("_active_aggrid_selections", {})
            if owner_matches
            else {}
        )
        aggrid_rows = (
            cls.detach_export_value(raw_aggrid)
            if isinstance(raw_aggrid, dict)
            else {}
        )
        live_notes = str(
            (
                session_state_mapping.get("export_report_clinician_notes")
                if owner_matches
                else ""
            )
            or clinician_notes
            or ""
        ).strip()
        ui_lang = get_ui_lang(session_state_mapping)
        detached_ctx = (
            cls.detach_export_value(export_context)
            if isinstance(export_context, dict)
            else {}
        )
        detached_model = (
            model.clone_detached_for_export()
            if isinstance(getattr(model, "_json_data", None), dict)
            and hasattr(model, "clone_detached_for_export")
            else model
        )
        detached_figs: list[dict[str, Any]] = []
        for item in list(captured_figures or []):
            if isinstance(item, dict):
                entry = dict(item)
                entry["fig"] = clone_plotly_figure_with_i18n_base(
                    item.get("fig")
                )
                detached_figs.append(entry)
        return {
            "model": detached_model,
            "patient_info": cls.detach_export_value(
                getattr(detached_model, "patient_info", None) or {}
            ),
            "dev_info": cls.detach_export_value(
                getattr(detached_model, "dev_info", None) or {}
            ),
            "akku_info": cls.detach_export_value(
                getattr(detached_model, "akku_info", None) or {}
            ),
            "lead_config_info": cls.detach_export_value(
                getattr(detached_model, "lead_config_info", None) or {}
            ),
            "export_context": detached_ctx,
            "ui_state": ui_state,
            "aggrid_selected_rows": aggrid_rows,
            "clinician_notes": live_notes,
            "ui_lang": ui_lang,
            "captured_figures": detached_figs,
        }

    @staticmethod
    def build_section_readonly_config_badges(
        section_name: str, export_context: dict[str, Any] | None
    ) -> list[tuple[str, str]]:
        """Build `(label, value_str)` badges for a modality in HTML exports."""
        if not isinstance(export_context, Mapping):
            return []

        def _fmt_outlier_lbl(val: Any) -> str:
            num = _finite_num(val)
            return (
                f"{num:.1f}× IQR" if num is not None else "Disabled (No filter)"
            )

        badges: list[tuple[str, str]] = []
        is_tl = section_name in (
            "Chronic LFP Timeline (Trend Logs)",
            "LFP Trend Logs",
        )
        norm_sec = "LFP Timeline" if is_tl else section_name

        if norm_sec == "LFP Timeline":
            tz_badge = str(export_context.get("display_tz_label") or "").strip()
            if tz_badge:
                badges.append(("Display Time Zone", tz_badge))
            tl = _as_map(export_context.get("lfp_timeline"))
            sel_dates = _as_seq(tl.get("selected_dates")) or _as_seq(
                export_context.get("lfp_selected_dates")
            )
            if sel_dates:
                fmt_d = [str(d).split("T", maxsplit=1)[0] for d in sel_dates]
                d_str = (
                    f"{len(fmt_d)} date(s) ({', '.join(fmt_d)})"
                    if len(fmt_d) <= 4
                    else f"{len(fmt_d)} date(s) ({fmt_d[0]} → {fmt_d[-1]})"
                )
                badges.append(("Selected Dates", d_str))
            sel_ev = tl.get("selected_events")
            if sel_ev is None:
                sel_ev = export_context.get("lfp_selected_events")
            if isinstance(sel_ev, pd.DataFrame) and not sel_ev.empty:
                badges.append(
                    ("Event Markers Selected", f"{len(sel_ev)} event(s)")
                )
            else:
                badges.append(("Event Markers Selected", "None"))
            badges.append(
                (
                    "Outlier Removal (IQR)",
                    _fmt_outlier_lbl(tl.get("outlier_threshold")),
                )
            )
            gap_h = _num_or(tl.get("gap_threshold_hours"), 4.0)
            badges.append(("Gap Threshold", f"{gap_h:.1f} hours"))
            layout_lbl = (
                "Vertical Subplots"
                if tl.get("use_subplots", True)
                else "Merged Overlay"
            )
            badges.append(("Layout Mode", layout_lbl))
            thr_lbl = "Shown" if tl.get("show_thresholds", True) else "Hidden"
            badges.append(("Sensing Threshold Lines", thr_lbl))
            if tl.get("show_rolling_trend", True):
                sm_win = tl.get("smooth_window", "24h")
                sm_meth = str(tl.get("smooth_method", "median")).capitalize()
                badges.append(
                    ("Smoothed Baseline Trend", f"Enabled ({sm_win} {sm_meth})")
                )
            else:
                badges.append(("Smoothed Baseline Trend", "Disabled"))
            nav_mode = _as_map(tl.get("nav_res")).get("mode", "full")
            badges.append(
                ("Timeline Navigation Mode", str(nav_mode).capitalize())
            )
            add_info = _as_seq(tl.get("selected_additional_info"))
            if add_info:
                badges.append(
                    ("Additional Views", ", ".join(str(x) for x in add_info))
                )

        elif norm_sec in _STREAMING_MODALITY_NAMES:
            st_ctx = _as_map(
                _as_map(export_context.get("streaming")).get(section_name)
            )
            sel_rec = st_ctx.get("selected_records")
            if isinstance(sel_rec, pd.DataFrame) and not sel_rec.empty:
                dts = [str(x) for x in sel_rec.get("Date Time", []) if x]
                suffix = "…" if len(dts) > 4 else ""
                rec_str = (
                    f"{len(sel_rec)} recording(s): "
                    + ", ".join(dts[:4])
                    + suffix
                )
                badges.append(("Selected Recordings", rec_str))
            badges.append(
                (
                    "Outlier Removal (IQR)",
                    _fmt_outlier_lbl(st_ctx.get("outlier_threshold")),
                )
            )
            if st_ctx.get("stitch_enabled"):
                badges.append(
                    ("Multi-Recording Stitching", "Enabled (Back-to-Back)")
                )
            if st_ctx.get("virtual_ring_enabled"):
                badges.append(
                    ("Virtual Ring Montage (0-1, 1-2, 2-3)", "Enabled")
                )
            sel_chs = _as_seq(st_ctx.get("selected_channels"))
            if sel_chs:
                badges.append(
                    ("Selected Channels", ", ".join(str(c) for c in sel_chs))
                )
            iv = st_ctx.get("interval_range")
            if isinstance(iv, (tuple, list)) and len(iv) == 2:
                iv0, iv1 = _finite_num(iv[0]), _finite_num(iv[1])
                if iv0 is not None and iv1 is not None:
                    concat_str = (
                        " · Concatenate across gaps"
                        if st_ctx.get("concatenate_gaps")
                        else ""
                    )
                    iv_str = f"{iv0:.1f}s – {iv1:.1f}s{concat_str}"
                    badges.append(("Time-Interval Window", iv_str))
            denoise = [
                str(x)
                for x in _as_seq(st_ctx.get("selected_denoising_methods"))
            ]
            denoise_lbl = (
                " → ".join(denoise) if denoise else "None (Raw Signal)"
            )
            badges.append(("Denoising Pipeline Order", denoise_lbl))
            ep = _as_map(st_ctx.get("ecg_params"))
            if "ECG Removal" in denoise and ep:
                pats_str = (
                    f"mode={ep.get('template_mode', 'continuous')}, "
                    f"gain={_num_or(ep.get('template_gain'), 1.0):.2f}, "
                    f"band={_num_or(ep.get('fp1'), 5.0):.1f}–"
                    f"{_num_or(ep.get('fp2'), 12.0):.1f} Hz, "
                    f"thr={_num_or(ep.get('thr'), 0.20):.2f}, "
                    f"refrac={_num_or(ep.get('refractory_sec'), 0.40):.2f}s"
                )
                badges.append(("PATS ECG Parameters", pats_str))
                ch_dec = _as_map(ep.get("channel_decisions"))
                if ch_dec:
                    dec_str = ", ".join(
                        f"{k}: {'Subtracted' if v else 'Retained'}"
                        for k, v in ch_dec.items()
                    )
                    badges.append(("Per-Channel ECG Decisions", dec_str))
            has_bp = (
                "Bandpass Filter" in denoise or "Band-pass Filter" in denoise
            )
            bp = _as_map(st_ctx.get("bandpass_params"))
            if has_bp and bp:
                lf = _num_or(bp.get("low_freq", bp.get("lowcut")), 1.0)
                hf = _num_or(bp.get("high_freq", bp.get("highcut")), 100.0)
                fo = int(_num_or(bp.get("filter_order", bp.get("order")), 4.0))
                bp_str = f"{lf:.1f}–{hf:.1f} Hz (Order {fo})"
                badges.append(("Bandpass Filter", bp_str))
            add_info = _as_seq(st_ctx.get("selected_additional_info"))
            if add_info:
                badges.append(
                    (
                        "Spectral Analyses Enabled",
                        ", ".join(str(x) for x in add_info),
                    )
                )
            sp = _as_map(st_ctx.get("spectrogram_params"))
            if "Spectrogram" in add_info and sp:
                sp_str = (
                    f"nperseg={sp.get('nperseg')}, "
                    f"noverlap={sp.get('noverlap')}, "
                    f"colorscale={sp.get('colorscale', 'Turbo')}"
                )
                badges.append(("Spectrogram Settings", sp_str))
            sc = _as_map(st_ctx.get("scalogram_params"))
            if "Scalogram" in add_info and sc:
                sc_str = (
                    f"B={sc.get('B')}, C={sc.get('C')}, "
                    f"colorscale={sc.get('colorscale', 'Turbo')}"
                )
                badges.append(("Scalogram (CWT) Settings", sc_str))
            bp_f = _as_map(st_ctx.get("burst_params"))
            if any(x in _BURST_INFO_LABELS for x in add_info) and bp_f:
                t_band = bp_f.get("target_band", (13.0, 30.0))
                d_mode = bp_f.get("burst_duration_mode", "ms")
                if d_mode == "cycles":
                    dur_desc = (
                        f"min_cycles={bp_f.get('min_burst_cycles', 2.0)}, "
                        f"prolonged_cycles="
                        f"{bp_f.get('prolonged_burst_cycles', 8.0)}"
                    )
                else:
                    dur_desc = f"min_dur={bp_f.get('min_burst_ms', 100.0)} ms"
                burst_str = (
                    f"band={t_band} Hz, "
                    f"f_range={bp_f.get('f_range', (1.0, 40.0))} Hz, "
                    f"max_peaks={bp_f.get('max_n_peaks', 3)}, "
                    f"aperiodic={bp_f.get('aperiodic_mode', 'fixed')}, "
                    f"burst_pct={bp_f.get('percentile_threshold', 75.0)}%, "
                    f"{dur_desc}, "
                    f"win={bp_f.get('window_sec', 4.0)}s/"
                    f"{bp_f.get('step_sec', 1.0)}s"
                )
                badges.append(("FOOOF & Oscillatory Burst Settings", burst_str))
            if "Cross-Frequency Coupling" in add_info:
                p2 = _as_map(st_ctx.get("pac2d_params"))
                if p2:
                    p2_str = (
                        f"phase={p2.get('phase_range')} Hz, "
                        f"amp={p2.get('amp_range')} Hz, "
                        f"bins={p2.get('n_bins')}, "
                        f"surrogates={p2.get('n_surrogates')}"
                    )
                    badges.append(("2D PAC Comodulogram", p2_str))
                cf = _as_map(st_ctx.get("cfc_params"))
                if cf:
                    cf_str = (
                        f"method={cf.get('method', 'pac')}, "
                        f"low={cf.get('low_freq')} Hz, "
                        f"high={cf.get('high_freq')} Hz, "
                        f"win={cf.get('window_sec')}s"
                    )
                    badges.append(("Time-Resolved CFC", cf_str))
            pre_all = _as_map(export_context.get("precomputed_plot_data"))
            pre_sec = _as_map(pre_all.get(section_name))
            mcr_d = _as_map(pre_sec.get("mcr_data"))
            mcr_p_raw = (
                st_ctx.get("mcr_params")
                or pre_sec.get("active_mcr_params")
                or mcr_d.get("params")
            )
            added_exp_badge = False
            has_arch_param = False
            if isinstance(mcr_p_raw, Mapping):
                mp = mcr_p_raw
                m_id = resolve_canonical_mcr_method(
                    mp.get("method") or "comparison"
                )
                has_arch_param = bool(mp.get("archived_experimental_result"))
                if (
                    bool(mp.get("experimental_extensions_enabled"))
                    and m_id == "behnke_ring_normalized"
                ):
                    badges.append(
                        (
                            "Experimental method extensions",
                            (
                                "Behnke-derived normalized ring estimate — "
                                "Experimental (01 · 12 · 23, Inverse-square "
                                "midpoint weighted average, Clinical "
                                "validation not established)"
                            ),
                        )
                    )
                    added_exp_badge = True
            arch_sec = pre_sec.get("archived_mcr_data") or _as_map(
                pre_all.get("archived_mcr")
            ).get(section_name)
            if not added_exp_badge and (
                has_arch_param
                or bool(mcr_d.get("archived_experimental_result"))
                or (
                    isinstance(arch_sec, Mapping)
                    and bool(arch_sec.get("archived_experimental_result"))
                )
            ):
                badges.append(
                    (
                        "Archived experimental method extension",
                        (
                            "Behnke-derived normalized ring estimate — "
                            "Experimental (Archived snapshot, Clinical "
                            "validation not established)"
                        ),
                    )
                )

        elif norm_sec == "LFP Frequency Snapshot Events":
            sn = _as_map(export_context.get("lfp_frequency_snapshot"))
            sel_ev = sn.get("selected_events")
            if sel_ev is None:
                sel_ev = export_context.get("lfp_freq_selected_events")
            if isinstance(sel_ev, pd.DataFrame) and not sel_ev.empty:
                badges.append(
                    ("Selected Snapshot Events", f"{len(sel_ev)} event(s)")
                )

        elif norm_sec == "BrainSense LFP":
            bl = _as_map(export_context.get("brainsense_lfp"))
            sel_rec = bl.get("selected_records")
            if sel_rec is None:
                sel_rec = export_context.get("brainsense_lfp_selected_records")
            if isinstance(sel_rec, pd.DataFrame) and not sel_rec.empty:
                badges.append(
                    (
                        "Selected BrainSense LFP Records",
                        f"{len(sel_rec)} record(s)",
                    )
                )
            badges.append(
                (
                    "Outlier Removal (IQR)",
                    _fmt_outlier_lbl(bl.get("outlier_threshold")),
                )
            )
            layout_lbl = (
                "Vertical Subplots"
                if bl.get("use_subplots", True)
                else "Merged Overlay"
            )
            badges.append(("Layout Mode", layout_lbl))

        elif norm_sec == "Group History":
            gh = _as_map(export_context.get("group_history"))
            sel_rec = gh.get("selected_records")
            if sel_rec is None:
                sel_rec = export_context.get("group_history_selected_records")
            if isinstance(sel_rec, pd.DataFrame) and not sel_rec.empty:
                badges.append(
                    (
                        "Selected Programming Sessions",
                        f"{len(sel_rec)} session(s)",
                    )
                )

        elif norm_sec == "Impedance":
            badges.append(
                (
                    "Impedance Matrix Mode",
                    "Bipolar & Monopolar Contact Heatmaps",
                )
            )

        return badges

    @classmethod
    def generate_readonly_html_report(
        cls,
        patient_info: dict[str, Any] | None = None,
        dev_info: dict[str, Any] | None = None,
        akku_info: dict[str, Any] | None = None,
        lead_config_info: dict[str, Any] | None = None,
        export_context: dict[str, Any] | None = None,
        clinician_notes: str = "",
        captured_figures: list[dict[str, Any]] | None = None,
        logo_file: str | None = None,
        model: Any = None,
        ui_state: dict[str, Any] | None = None,
        lang: str | None = None,
    ) -> bytes:
        """Generate a standalone, interactive, read-only HTML summary report.

        Renders HTML-escaped patient, device, battery, and lead metadata, an
        embedded clinical EMR summary card, modality configuration pills, and
        responsive Plotly figures into externalized templates under
        `assets/templates/`.

        Args:
            patient_info: Optional key-value mapping of patient and diagnosis
                display fields (resolved from `model` when `None`).
            dev_info: Optional key-value mapping of IPG model, serial, and
                implant metadata (resolved from `model` when `None`).
            akku_info: Optional battery capacity and longevity summary mapping
                (resolved from `model` when `None`).
            lead_config_info: Optional implanted lead model and target summary
                mapping (resolved from `model` when `None`).
            export_context: Optional dictionary describing `source_files`,
                `selected_data` modalities, and `precomputed_plot_data`.
            clinician_notes: Free-text clinical interpretation banner rendered
                at the top of the report and passed to the EMR summary card.
            captured_figures: Optional list of dicts (`section`, `subsection`,
                `fig`) holding Plotly figure objects to serialize via HTML divs.
            logo_file: Optional HTTP(S) or root-relative URI overriding the
                default institutional report header logo.
            model: Optional `DataModel` instance used to populate missing
                header metadata and synthesize the clinical EMR summary block.
            ui_state: Optional Streamlit widget state dictionary accepted for
                export pipeline signature symmetry.

        Returns:
            UTF-8 encoded standalone HTML document `bytes` suitable for browser
            archiving or clinical chart attachment.
        """
        if isinstance(lang, str) and lang.strip():
            report_lang = normalize_ui_lang(lang)
        elif isinstance(ui_state, Mapping) and KEY_UI_LANG in ui_state:
            report_lang = get_ui_lang(ui_state)
        else:
            report_lang = get_ui_lang()
        if model is not None:
            if patient_info is None:
                patient_info = getattr(model, "patient_info", {}) or {}
            if dev_info is None:
                dev_info = getattr(model, "dev_info", {}) or {}
            if akku_info is None:
                akku_info = (
                    getattr(model, "akku_info", None)
                    or getattr(model, "_akku_info", {})
                    or {}
                )
            if lead_config_info is None:
                lead_config_info = (
                    getattr(model, "lead_config_info", None)
                    or getattr(model, "_lead_config_info", {})
                    or {}
                )

        logo_uri = _resolve_offline_logo_data_uri(logo_file)

        export_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ctx_map = _as_map(export_context)
        ui_map = _as_map(ui_state)
        src_files = _as_seq(ctx_map.get("source_files")) or ["session.json"]
        src_files_str = ", ".join(str(s) for s in src_files)
        selected_modalities = [
            m
            for m in _as_seq(ctx_map.get("selected_data"))
            if isinstance(m, str) and m.strip()
        ]

        fragments = load_html_fragments(
            "templates/clinical_report_fragments.html"
        )
        fragments = {
            key: tr_html_fragment(value, lang=report_lang)
            for key, value in fragments.items()
        }

        verbatim_kv_keys = frozenset(
            {
                "first name",
                "last name",
                "full name",
                "name",
                "patient name",
                "patient id",
                "id",
                "birthday",
                "date of birth",
                "clinician notes",
                "notes",
                "neurostimulator serial number",
                "serial number",
                "serial",
                "device name",
                "implant date",
                "device date time",
                "eri date",
                "programmer version",
                "programmer utc offset",
                "programmer locale",
                "programmer time zone",
            }
        )
        translatable_placeholders = frozenset(
            {
                "unknown",
                "undefined",
                "none",
                "n/a",
                "not reported",
                "anonymized patient",
                "anonymized clinical showcase",
            }
        )

        def _render_kv_rows(data_map: Mapping[str, Any] | None) -> str:
            if not isinstance(data_map, Mapping) or not data_map:
                return fragments["empty_metadata"]
            parts = []
            for k, v in data_map.items():
                k_norm = str(k).strip().lower()
                if isinstance(v, Mapping):
                    sub_items = []
                    for sk, sv in v.items():
                        sk_norm = str(sk).strip().lower()
                        sv_str = (
                            ", ".join(map(str, sv))
                            if isinstance(sv, list)
                            else str(sv)
                        )
                        sk_esc = html.escape(tr_text(str(sk), lang=report_lang))
                        if (
                            sk_norm in verbatim_kv_keys
                            and sv_str.strip().lower()
                            not in translatable_placeholders
                        ):
                            sv_esc = html.escape(sv_str)
                        else:
                            sv_esc = html.escape(
                                tr_text(sv_str, lang=report_lang)
                            )
                        sub_items.append(f"{sk_esc}: {sv_esc}")
                    val_escaped = ", ".join(sub_items)
                else:
                    v_str = str(v)
                    if (
                        k_norm in verbatim_kv_keys
                        and v_str.strip().lower()
                        not in translatable_placeholders
                    ):
                        val_escaped = html.escape(v_str)
                    else:
                        val_escaped = html.escape(
                            tr_text(v_str, lang=report_lang)
                        )
                parts.append(
                    render_html_template(
                        fragments["kv_row"],
                        key=html.escape(tr_text(str(k), lang=report_lang)),
                        val=val_escaped,
                    )
                )
            return "".join(parts)

        figs_by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in _as_seq(captured_figures):
            if not isinstance(item, Mapping):
                continue
            raw_sec = item.get("section")
            sec = (
                raw_sec
                if isinstance(raw_sec, str) and raw_sec.strip()
                else "General"
            )
            figs_by_section[sec].append(dict(item))

        sections_to_render = list(selected_modalities)
        for sec_k in figs_by_section:
            if sec_k not in sections_to_render:
                sections_to_render.append(sec_k)

        plotlyjs_included = False
        sections_rendered = []

        for sec_name in sections_to_render:
            badges = cls.build_section_readonly_config_badges(
                sec_name,
                ctx_map,  # type: ignore[arg-type]
            )
            sec_figs = figs_by_section.get(sec_name, [])

            badges_block = ""
            if badges:
                pills_str = "".join(
                    render_html_template(
                        fragments["config_pill"],
                        label=html.escape(tr_text(str(lbl), lang=report_lang)),
                        value=html.escape(tr_text(str(val), lang=report_lang)),
                    )
                    for lbl, val in badges
                )
                badges_block = render_html_template(
                    fragments["config_box"], pills=pills_str
                )

            charts_parts = []
            for f_item in sec_figs:
                fig_obj = f_item.get("fig")
                raw_sub = f_item.get("subsection")
                sub_title = str(raw_sub).strip() if raw_sub is not None else ""
                if fig_obj is None or not hasattr(fig_obj, "to_plotly_json"):
                    continue
                try:
                    fig_export = clone_plotly_figure_with_i18n_base(fig_obj)
                    localize_plotly_figure(fig_export, lang=report_lang)
                    inc_js: bool | str = not plotlyjs_included
                    chart_div = pio.to_html(
                        fig_export,
                        full_html=False,
                        include_plotlyjs=inc_js,
                        config={"responsive": True, "displaylogo": False},
                    )
                    subtitle_block = (
                        render_html_template(
                            fragments["chart_subtitle"],
                            subtitle=html.escape(
                                tr_text(sub_title, lang=report_lang)
                            ),
                        )
                        if sub_title
                        else ""
                    )
                    charts_parts.append(
                        render_html_template(
                            fragments["chart_card"],
                            subtitle_block=subtitle_block,
                            chart_div=chart_div,
                        )
                    )
                    plotlyjs_included = True
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    charts_parts.append(
                        render_html_template(
                            fragments["chart_error"],
                            error=html.escape(str(exc)),
                        )
                    )

            if not charts_parts and not badges_block:
                continue

            sections_rendered.append(
                render_html_template(
                    fragments["modality_section"],
                    section_name=html.escape(
                        tr_text(str(sec_name), lang=report_lang)
                    ),
                    badges_block=badges_block,
                    charts_block=(
                        "".join(charts_parts)
                        if charts_parts
                        else fragments["empty_charts"]
                    ),
                )
            )

        owner_ok = is_ui_state_owner_matching_model(ui_map, model)
        notes_clean = str(clinician_notes or "").strip()
        notes_display = combine_clinician_and_patient_context_notes(
            notes_clean,
            ui_map.get(KEY_PATIENT_CLINICAL_TAGS) if owner_ok else None,
            (ui_map.get(KEY_PATIENT_CLINICAL_NOTE) or "") if owner_ok else "",
            tr_fn=lambda s: tr_text(s, lang=report_lang),
        )
        notes_block = (
            render_html_template(
                fragments["notes_banner"], notes=html.escape(notes_display)
            )
            if notes_display
            else ""
        )

        emr_html_block = ""
        draft_lang = (
            str(ui_map.get(KEY_DATA_SUMMARY_DRAFT_LANG) or "").strip().upper()
        )
        draft_override_txt = (
            str(ui_map.get(KEY_DATA_SUMMARY_DRAFT_TEXT) or "").strip()
            if owner_ok
            and bool(ui_map.get(KEY_DATA_SUMMARY_DRAFT_ENABLED))
            and draft_lang in ("", report_lang.upper())
            else ""
        )
        if draft_override_txt:
            emr_html_block = render_html_template(
                fragments["emr_card"],
                emr_text=html.escape(draft_override_txt),
            )
        elif model is not None:
            try:
                active_lang = report_lang
                emr_txt_val = ""
                if active_lang in ("de", "zh"):
                    emr_txt_val = cls.generate_emr_clinical_note(
                        model=model,
                        export_context=ctx_map,  # type: ignore[arg-type]
                        clinician_notes=notes_clean,
                        lang=active_lang.upper(),
                        ui_state=ui_map,  # type: ignore[arg-type]
                    ).strip()
                else:
                    dp_cls = (
                        globals().get("DataProcessor")
                        or __import__("processor").DataProcessor
                    )
                    if dp_cls is not None and hasattr(
                        dp_cls, "generate_clinical_emr_note_summary"
                    ):
                        emr_info = dp_cls.generate_clinical_emr_note_summary(
                            model=model,
                            export_context=ctx_map,
                            clinician_notes=notes_clean,
                            ui_state=ui_map,
                        )
                        emr_txt_val = str(
                            emr_info.get("emr_plain_text", "") or ""
                        ).strip()
                if emr_txt_val:
                    emr_html_block = render_html_template(
                        fragments["emr_card"],
                        emr_text=html.escape(emr_txt_val),
                    )
            except (
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
            ):
                emr_html_block = ""

        report_css = load_asset_text("templates/clinical_report.css")
        header_icon_svg = ""
        try:
            raw_icon_svg = load_asset_text("ico/favicon.svg")
            svg_compact = " ".join(
                line.strip()
                for line in raw_icon_svg.splitlines()
                for _ in (0,)
                if line.strip()
            )
            header_icon_svg = svg_compact.replace(
                'width="512" height="512"',
                'class="report-header-icon"',
            )
        except (FileNotFoundError, OSError, ValueError):
            header_icon_svg = ""

        doc_template = load_asset_text("templates/clinical_report.html")
        doc_template = tr_html_fragment(doc_template, lang=report_lang)
        html_doc = render_html_template(
            doc_template,
            ui_lang=report_lang,
            export_ts=html.escape(export_ts),
            report_css=report_css,
            header_icon_svg=header_icon_svg,
            src_files_str=html.escape(src_files_str),
            notes_block=notes_block,
            patient_rows=_render_kv_rows(patient_info),
            device_rows=_render_kv_rows(dev_info),
            battery_rows=_render_kv_rows(akku_info),
            lead_rows=_render_kv_rows(lead_config_info),
            emr_html_block=emr_html_block,
            sections_block=(
                "".join(sections_rendered)
                if sections_rendered
                else fragments["empty_sections"]
            ),
            logo_uri=html.escape(logo_uri, quote=True),
        )
        return html_doc.encode("utf-8")

    _EMR_LEXICON: dict[str, dict[str, str]] = {
        "EN": {
            "status_lbl": "Status",
            "unknown": "UNKNOWN",
            "initial": "vs. Initial",
            "limits": "Limits",
            "threshold": "Thr",
            "above": ">Upper",
            "between": "In-Window",
            "below": "<Lower",
            "score": "Score",
            "sense": "Sense",
            "effect": "Eff",
            "side_effect": "SE",
            "window": "TW",
            "banner": (
                "=== OUTPATIENT DBS PROGRAMMING & LFP BIOMARKER NOTE "
                "(Medtronic Percept™) ==="
            ),
            "pat_lbl": "Patient",
            "dob_lbl": "DOB/Age",
            "diag_lbl": "Diagnosis & Target",
            "span_lbl": "Session / Longitudinal Span",
            "default_diag": "Neuromodulation / DBS",
            "mos": "mos",
            "imp_alert": "ALERT",
            "imp_ok": "Intact",
            "imp_none": "Not measured in session",
            "hw_hdr": "HARDWARE & IMPEDANCES",
            "batt_lbl": "Battery",
            "imp_lbl": "Impedances",
            "safety_pfx": "SAFETY ALERT",
            "stim_hdr": "ACTIVE STIMULATION",
            "active_grp": "Active Group",
            "empty_grp": "No active group parameters found",
            "left": "Left",
            "right": "Right",
            "lfp_hdr": "[CHRONIC LFP & aDBS THRESHOLD RESIDENCY]",
            "daytime": "Daytime",
            "daytime_unavail": "Daytime unavailable (nocturnal bins only)",
            "nighttime": "Night",
            "awake_lbl": "Awake",
            "events_lbl": "Patient-Logged Events",
            "mods_lbl": "Recorded Modalities",
            "stream_hdr": (
                "[ACUTE ON-STATE BRAINSENSE STREAMING & THERAPEUTIC RANGE]"
            ),
            "regime_cdbs_proj": "Open-Loop Reference Overlay",
            "regime_mixed_proj": "Mixed cDBS / aDBS Overlay",
            "regime_sim_proj": "Static Reference Overlay",
            "regime_unconfigured": "Open-Loop cDBS — Unconfigured",
            "baseline_lfp_lbl": "Awake LFP P25–P75",
            "baseline_lfp_nocturnal": "Nocturnal LFP P25–P75",
            "baseline_lfp_24h": "24h LFP P25–P75",
            "median_lbl": "Median",
            "night_med_lbl": "Night Median",
            "awake_ma": "Awake Mean",
            "pinning_lbl": "Imax/Imin Pinning",
            "sleep_ma_delta": "Sleep mA Δ",
            "tw_hdr": "Bedside Therapeutic Window",
            "mcr_hdr": (
                "[ELECTROPHYSIOLOGICAL MCR RANKING & THERAPEUTIC WINDOW]"
            ),
            "plan_hdr": "[CLINICAL ASSESSMENT & PLAN]",
            "plan_empty": "  [Enter clinical assessment & follow-up plan]",
        },
        "DE": {
            "status_lbl": "Status",
            "unknown": "Unbekannt",
            "initial": "ggü. Beginn",
            "limits": "Grenzen",
            "threshold": "Schwellen",
            "above": "Über oberer Schwelle",
            "between": "Zwischen den Schwellen",
            "below": "Unter unterer Schwelle",
            "score": "Score",
            "sense": "Sensing",
            "effect": "Wirkschwelle",
            "side_effect": "NW-Schwelle",
            "window": "TW",
            "banner": (
                "=== THS-AMBULANZBEFUND (Medtronic Percept™ BrainSense™) ==="
            ),
            "pat_lbl": "Patient",
            "dob_lbl": "Geb./Alter",
            "diag_lbl": "Diagnose & Zielgebiet",
            "span_lbl": "Sitzung / Zeitraum",
            "default_diag": "THS-Indikation / Neuromodulation",
            "mos": "Mon.",
            "imp_alert": "AUFFÄLLIG",
            "imp_ok": "Regelrecht",
            "imp_none": "Nicht gemessen",
            "hw_hdr": "AGGREGAT & IMPEDANZEN",
            "batt_lbl": "Batterie",
            "imp_lbl": "Impedanzen",
            "safety_pfx": "WARNUNG",
            "stim_hdr": "AKTIVE STIMULATION",
            "active_grp": "Aktive Gruppe",
            "empty_grp": "Keine aktiven Gruppenparameter",
            "left": "Links",
            "right": "Rechts",
            "lfp_hdr": "[CHRONISCHE LFP-TIMELINE & aDBS-SCHWELLENANALYSE]",
            "daytime": "Tagsüber",
            "daytime_unavail": "Wachphase nicht verfügbar (nur Nacht-Bins)",
            "nighttime": "Nachts",
            "awake_lbl": "Wachzeit",
            "events_lbl": "Patientenereignisse",
            "mods_lbl": "Aufgezeichnete Modalitäten",
            "stream_hdr": (
                "[AKUTES ON-STATE BRAINSENSE-STREAMING & THERAPIEFENSTER]"
            ),
            "regime_cdbs_proj": "Open-Loop-Referenzüberlagerung",
            "regime_mixed_proj": "Gemischte cDBS-/aDBS-Überlagerung",
            "regime_sim_proj": "Statische Referenzüberlagerung",
            "regime_unconfigured": "Open-Loop-cDBS — Nicht konfiguriert",
            "baseline_lfp_lbl": "Wach-LFP P25–P75",
            "baseline_lfp_nocturnal": "Nacht-LFP P25–P75",
            "baseline_lfp_24h": "24h-LFP P25–P75",
            "median_lbl": "Median",
            "night_med_lbl": "Nacht-Median",
            "awake_ma": "Wach-Mittel",
            "pinning_lbl": "Imax/Imin-Fixierung",
            "sleep_ma_delta": "Nacht-mA-Δ",
            "tw_hdr": "Klinisches Therapiefenster",
            "mcr_hdr": (
                "[ELEKTROPHYSIOLOGISCHES KONTAKTRANKING (MCR) & "
                "THERAPIEFENSTER]"
            ),
            "plan_hdr": "[BEURTEILUNG & PROZEDERE]",
            "plan_empty": (
                "  [Klinische Beurteilung / weiteres Prozedere ergänzen]"
            ),
        },
        "ZH": {
            "status_lbl": "状态",
            "unknown": "未知",
            "initial": "较初始值",
            "limits": "限值",
            "threshold": "阈值",
            "above": "高于上阈值",
            "between": "阈值之间",
            "below": "低于下阈值",
            "score": "评分",
            "sense": "感知",
            "effect": "起效阈值",
            "side_effect": "副作用阈值",
            "window": "治疗窗",
            "banner": (
                "=== 脑深部电刺激（DBS）门诊程控与 LFP 生物标志物病历记录 "
                "(Medtronic Percept™) ==="
            ),
            "pat_lbl": "患者",
            "dob_lbl": "出生日期/年龄",
            "diag_lbl": "临床诊断与核团靶点",
            "span_lbl": "程控会话 / 随访跨度",
            "default_diag": "神经调控 / 脑深部电刺激（DBS）",
            "mos": "个月",
            "imp_alert": "异常告警",
            "imp_ok": "正常",
            "imp_none": "本次未测阻抗",
            "hw_hdr": "脉冲发生器与电极阻抗",
            "batt_lbl": "电池状态",
            "imp_lbl": "电极阻抗",
            "safety_pfx": "安全警示",
            "stim_hdr": "当前刺激与感知参数",
            "active_grp": "当前激活组",
            "empty_grp": "未检出激活组参数",
            "left": "左侧",
            "right": "右侧",
            "lfp_hdr": "[慢性 LFP 时间轴与 aDBS 双阈值驻留率]",
            "daytime": "日间",
            "daytime_unavail": "日间数据不可用（仅夜间时段）",
            "nighttime": "夜间",
            "awake_lbl": "清醒时段",
            "events_lbl": "患者标记事件",
            "mods_lbl": "已记录数据模态",
            "stream_hdr": "[开机态 BrainSense 实时流滴定与治疗窗]",
            "regime_cdbs_proj": "开环参考区间统计",
            "regime_mixed_proj": "cDBS/aDBS 混合区间统计",
            "regime_sim_proj": "静态参考区间统计",
            "regime_unconfigured": "开环 cDBS — 未配置阈值",
            "baseline_lfp_lbl": "清醒期 LFP P25–P75",
            "baseline_lfp_nocturnal": "夜间 LFP P25–P75",
            "baseline_lfp_24h": "全天 24h LFP P25–P75",
            "median_lbl": "中位数",
            "night_med_lbl": "夜间中位数",
            "awake_ma": "清醒均值",
            "pinning_lbl": "Imax/Imin 触顶触底",
            "sleep_ma_delta": "夜间电流变化",
            "tw_hdr": "床旁临床治疗窗",
            "mcr_hdr": "[电生理单极触点排序（MCR）与治疗窗]",
            "plan_hdr": "[临床评估与随访计划]",
            "plan_empty": "  [请补充临床评估印象与下次随访方案]",
        },
    }

    @classmethod
    def generate_emr_clinical_note(
        cls,
        model: Any,
        export_context: dict[str, Any] | None = None,
        clinician_notes: str = "",
        lang: str = "EN",
        ui_state: dict[str, Any] | None = None,
    ) -> str:
        """Generate a trilingual plain-text Hospital EMR progress note.

        Synthesizes hardware status, battery longevity, monopolar impedance
        ranges (`Ω` / Ohm) with safety alerts, active stimulation parameters
        (`mA`, `µs`, `Hz`, and Initial-to-Final `Δ mA`), BrainSense FOI (`Hz`)
        and aDBS threshold residency (`a.u.` Percept LFP LSB), MCR contact
        rankings, bedside therapeutic windows (`mA`), and clinician plans.
        Supports English (`"EN"`), German (`"DE"`), and Simplified Chinese
        (`"ZH"`) for 1-click EHR clipboard export.
        """
        ctx = export_context if isinstance(export_context, Mapping) else {}
        ui = ui_state if isinstance(ui_state, Mapping) else {}
        raw_lang = str(lang or "EN").strip().upper()
        if raw_lang.startswith("DE"):
            lang_key = "DE"
        elif raw_lang.startswith("ZH"):
            lang_key = "ZH"
        else:
            lang_key = "EN"
        lex = cls._EMR_LEXICON[lang_key]

        summary = getattr(model, "_clinical_sidebar_summary", None) or (
            model.get_clinical_sidebar_summary()
            if hasattr(model, "get_clinical_sidebar_summary")
            else {}
        )
        triage = (
            model.get_clinical_triage_alerts()
            if hasattr(model, "get_clinical_triage_alerts")
            else {}
        )

        summary_map = _as_map(summary)
        triage_map = _as_map(triage)
        pat = _as_map(summary_map.get("patient"))
        th = _as_map(summary_map.get("therapy"))
        hw = _as_map(summary_map.get("hardware"))
        imp = _as_map(hw.get("impedance"))

        full_name = pat.get("full_name") or tr_text(
            "Anonymized Patient", lang=lang_key
        )
        pat_id = pat.get("patient_id") or "—"
        age_disp = (
            tr_text(str(pat["age"]), lang=lang_key) if pat.get("age") else ""
        )
        dob_age = " · ".join(x for x in (pat.get("dob"), age_disp) if x) or "—"
        diag = tr_text(
            pat.get("diagnosis") or lex["default_diag"], lang=lang_key
        )
        target_str = (
            " · ".join(
                tr_text(str(x), lang=lang_key)
                for x in (pat.get("target_badge"), pat.get("lead_model_badge"))
                if x
            )
            or "—"
        )
        visit_span = pat.get("visit_span") or "—"
        owner_matches_model = is_ui_state_owner_matching_model(ui, model)
        tz_off_min, tz_lbl = resolve_summary_timezone_info(
            model, ctx, ui if owner_matches_model else None
        )
        if tz_off_min != 0:
            raw_sess_list = pat.get("session_dates_raw")
            raw_sess_single = pat.get("session_date_raw")
            if (
                isinstance(raw_sess_list, (list, tuple))
                and len(raw_sess_list) >= 2
            ):
                shifted_days = sorted(
                    {
                        shift_iso_timestamp_str(str(s), tz_off_min)[:10]
                        for s in raw_sess_list
                        if str(s).strip()
                    }
                )
                if shifted_days:
                    rng_s = (
                        f"{shifted_days[0]} → {shifted_days[-1]}"
                        if shifted_days[0] != shifted_days[-1]
                        else shifted_days[0]
                    )
                    visit_span = (
                        f"{len(raw_sess_list)} Files · "
                        f"{len(shifted_days)} Days ({rng_s})"
                    )
            elif isinstance(raw_sess_single, str) and raw_sess_single.strip():
                visit_span = shift_iso_timestamp_str(
                    raw_sess_single.strip(), tz_off_min
                )[:16]
        visit_span_disp = tr_text(str(visit_span), lang=lang_key)
        avail_mods, ev_counts = summarize_model_events_and_modalities(model)

        lines = [
            lex["banner"],
            (
                f"{lex['pat_lbl']}: {full_name} "
                f"(ID: {pat_id} | {lex['dob_lbl']}: {dob_age})"
            ),
            f"{lex['diag_lbl']}: {diag} | {target_str}",
            f"{lex['span_lbl']}: {visit_span_disp} ({tz_lbl})",
        ]
        if avail_mods:
            loc_mods = " · ".join(
                tr_text(m_n, lang=lang_key) for m_n in avail_mods
            )
            lines.append(f"{lex['mods_lbl']}: {loc_mods}")

        # 1. Hardware, Battery & Impedance
        ipg_str = (
            " ".join(x for x in (hw.get("ipg_name"), hw.get("ipg_model")) if x)
            or "Percept™ IPG"
        )
        if hw.get("ipg_sn"):
            ipg_str += f" (SN: {hw['ipg_sn']})"
        if hw.get("ipg_location"):
            loc_disp = tr_text(str(hw["ipg_location"]), lang=lang_key)
            ipg_str += f" [{loc_disp}]"

        batt_parts = []
        if hw.get("battery_status"):
            batt_parts.append(tr_text(str(hw["battery_status"]), lang=lang_key))
        batt_pct_f = _finite_num(hw.get("battery_pct"))
        if batt_pct_f is not None:
            batt_parts.append(f"{batt_pct_f:.0f}%")
        batt_mos_f = _finite_num(hw.get("battery_months"))
        if batt_mos_f is not None:
            batt_parts.append(f"~{int(batt_mos_f)} {lex['mos']}")
        if not batt_parts:
            batt_v_f = _finite_num(hw.get("battery_voltage"))
            if batt_v_f is not None:
                batt_parts.append(f"{batt_v_f:.2f} V")
        batt_str = ", ".join(batt_parts) or lex["unknown"]

        if imp.get("available"):
            lo_o = _finite_num(imp.get("min_mono_ohm"))
            hi_o = _finite_num(imp.get("max_mono_ohm"))
            rng_s = (
                f"{int(round(lo_o)):,}–{int(round(hi_o)):,} Ω"
                if (lo_o is not None and hi_o is not None)
                else ""
            )
            flagged_c = [
                str(x) for x in _as_seq(imp.get("flagged_contacts")) if str(x)
            ]
            is_imp_alert = (
                str(imp.get("status") or "").strip().upper() == "ALERT"
            )
            if flagged_c:
                pfx = f"{rng_s}; " if rng_s else ""
                imp_str = (
                    f"{lex['imp_alert']} ({pfx}{', '.join(flagged_c[:6])})"
                )
            elif is_imp_alert:
                raw_st = str(imp.get("raw_status") or "ALERT").strip()
                detail_s = f"{rng_s}; {raw_st}" if rng_s else raw_st
                imp_str = f"{lex['imp_alert']} ({detail_s})"
            else:
                imp_str = (
                    f"{lex['imp_ok']} ({rng_s})" if rng_s else lex["imp_ok"]
                )
        else:
            imp_str = lex["imp_none"]

        lines.append("")
        lines.append(
            f"[{lex['hw_hdr']}] {ipg_str} | "
            f"{lex['batt_lbl']}: {batt_str} | {lex['imp_lbl']}: {imp_str}"
        )

        for al in _as_seq(triage_map.get("alerts")):
            if isinstance(al, Mapping) and al.get("severity") in (
                "critical",
                "warning",
            ):
                lines.append(
                    f"  ! {lex['safety_pfx']}: "
                    f"{tr_text(str(al.get('title') or ''), lang=lang_key)} — "
                    f"{tr_text(str(al.get('detail') or ''), lang=lang_key)}"
                )

        # 2. Active Stimulation & BrainSense Settings
        lines.append("")
        stim_st = tr_text(
            str(th.get("stim_status") or lex["unknown"]), lang=lang_key
        )
        act_grp = _as_map(th.get("active_group"))
        if act_grp:
            gid = act_grp.get("group_id", "?")
            gname = (
                f" ({act_grp['group_name']})"
                if act_grp.get("group_name")
                else ""
            )
            lines.append(
                f"[{lex['stim_hdr']}] {lex['status_lbl']}: {stim_st} | "
                f"{lex['active_grp']} {gid}{gname}:"
            )
            for h_lbl in ("Left", "Right"):
                hd = _as_map(act_grp.get("hemispheres")).get(h_lbl)
                if not isinstance(hd, Mapping):
                    continue
                h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                amp_f = _finite_num(hd.get("amp_ma"))
                amp_s = f"{amp_f:.2f} mA" if amp_f is not None else "—"
                delta_amp = _finite_num(hd.get("delta_amp_ma"))
                if delta_amp is not None and abs(delta_amp) >= 0.05:
                    amp_s += f" (Δ {delta_amp:+.2f} mA {lex['initial']})"
                pw_clean = _fmt_clean_num(hd.get("pw_us"), min_val=1e-9)
                pw_s = f"{pw_clean} µs" if pw_clean is not None else "—"
                rt_clean = _fmt_clean_num(hd.get("rate_hz"), min_val=1e-9)
                rt_s = f"{rt_clean} Hz" if rt_clean is not None else "—"
                circ_s = hd.get("circuit") or "—"
                lim_s = (
                    f" [{lex['limits']}: {hd['limits']}]"
                    if hd.get("limits")
                    else ""
                )
                s_info = hd.get("sensing")
                sense_part = ""
                if isinstance(s_info, dict) and (
                    s_info.get("channel") or s_info.get("foi_hz") is not None
                ):
                    foi_f = _finite_num(s_info.get("foi_hz"))
                    foi_s = f" @ {foi_f:.2f} Hz" if foi_f is not None else ""
                    lo_th_s = _fmt_clean_num(s_info.get("lower_thr"))
                    up_th_s = _fmt_clean_num(s_info.get("upper_thr"))
                    thr_s = (
                        f", {lex['threshold']} [{lo_th_s}–{up_th_s} a.u.]"
                        if (lo_th_s is not None and up_th_s is not None)
                        else ""
                    )
                    ad_s = (
                        f" ({s_info['adaptive_status']})"
                        if s_info.get("adaptive_status")
                        else ""
                    )
                    ch_lbl = s_info.get("channel", "?")
                    sense_part = f" | BrainSense: {ch_lbl}{foi_s}{thr_s}{ad_s}"
                lines.append(
                    f"  - {h_disp}: {circ_s} | {amp_s}, {pw_s}, "
                    f"{rt_s}{lim_s}{sense_part}"
                )
        else:
            lines.append(
                f"[{lex['stim_hdr']}] {lex['status_lbl']}: "
                f"{stim_st} ({lex['empty_grp']})"
            )

        # 3. Chronic LFP & MCR Electrophysiology Summary (modality-invariant)
        raw_precomp = ctx.get("precomputed_plot_data")
        precomp = raw_precomp if isinstance(raw_precomp, Mapping) else {}
        lfp_plot = resolve_summary_lfp_plot_data(
            model, precomp, tz_offset_minutes=tz_off_min
        )
        emitted_events = False
        if lfp_plot:
            try:
                emr_ah = parse_awake_hours_pair(
                    ui.get(KEY_RESIDENCY_AWAKE_HOURS)
                    if owner_matches_model
                    else None
                )
                res_zone = DataProcessor.compute_threshold_zone_residency(
                    lfp_plot, awake_hours=emr_ah
                )
                h_zones = _as_map(res_zone.get("hemispheres"))
                lfp_lines: list[str] = []
                for h_lbl in ("Left", "Right"):
                    hz = h_zones.get(h_lbl)
                    if not isinstance(hz, Mapping):
                        continue
                    lo_q = _finite_num(hz.get("lower_threshold"))
                    up_q = _finite_num(hz.get("upper_threshold"))
                    if lo_q is None or up_q is None:
                        continue
                    h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                    aw = _as_map(hz.get("daytime_awake"))
                    nt = _as_map(hz.get("night_sleep"))
                    amp_c = _as_map(hz.get("amp_coupling"))
                    amp_sfx = ""
                    aw_ma_f = _finite_num(amp_c.get("awake_mean_ma"))
                    if amp_c.get("available") and aw_ma_f is not None:
                        a_bits = [f"{lex['awake_ma']} {aw_ma_f:.2f} mA"]
                        p_hi = _finite_num(amp_c.get("awake_pct_at_imax"))
                        p_lo = _finite_num(amp_c.get("awake_pct_at_imin"))
                        if (
                            amp_c.get("limits_source") == "hardware_limits"
                            and p_hi is not None
                            and p_lo is not None
                        ):
                            a_bits.append(
                                f"{lex['pinning_lbl']} {p_hi:.1f}%/{p_lo:.1f}%"
                            )
                        s_red = _finite_num(amp_c.get("sleep_reduction_pct"))
                        if s_red is not None:
                            a_bits.append(
                                f"{lex['sleep_ma_delta']} {s_red:+.1f}%"
                            )
                        amp_sfx = f" | {' · '.join(a_bits)}"
                    if hz.get("is_unconfigured_baseline"):
                        dn_m = _as_map(hz.get("day_night_modulation"))
                        d_med = _finite_num(dn_m.get("day_median"))
                        n_med = _finite_num(dn_m.get("night_median"))
                        b_scope = (
                            str(hz.get("baseline_scope") or "").strip().lower()
                        )
                        b_lbl = {
                            "nocturnal": lex["baseline_lfp_nocturnal"],
                            "all_24h": lex["baseline_lfp_24h"],
                        }.get(b_scope, lex["baseline_lfp_lbl"])
                        b_p50 = _finite_num(hz.get("baseline_p50"))
                        if b_scope == "nocturnal":
                            p50_disp = None
                        elif b_scope == "all_24h":
                            p50_disp = b_p50
                        else:
                            p50_disp = b_p50 if b_p50 is not None else d_med
                        med_s = (
                            f" ({lex['median_lbl']} {p50_disp:.1f} a.u.)"
                            if p50_disp is not None
                            else ""
                        )
                        nt_m_s = (
                            f" | {lex['night_med_lbl']} {n_med:.1f} a.u."
                            if n_med is not None
                            else ""
                        )
                        lfp_lines.append(
                            f"  - {h_disp} "
                            f"[{lex['regime_unconfigured']}]: "
                            f"{b_lbl} {lo_q:.1f}–{up_q:.1f} a.u."
                            f"{med_s}{nt_m_s}{amp_sfx}"
                        )
                        continue
                    threshold_source = tr_text(
                        str(hz.get("threshold_source") or ""), lang=lang_key
                    )
                    op_reg = str(hz.get("operating_regime") or "")
                    if op_reg == "counterfactual_cdbs":
                        reg_lbl = f" [{lex['regime_cdbs_proj']}]"
                    elif op_reg == "mixed_cdbs_adbs":
                        reg_lbl = f" [{lex['regime_mixed_proj']}]"
                    elif op_reg != "closed_loop_adbs" or bool(
                        hz.get("is_simulated")
                    ):
                        reg_lbl = f" [{lex['regime_sim_proj']}]"
                    else:
                        reg_lbl = ""
                    nt_n_f = _finite_num(nt.get("n_samples"))
                    nt_abv = _finite_num(nt.get("pct_above")) or 0.0
                    nt_btw = _finite_num(nt.get("pct_between")) or 0.0
                    nt_blw = _finite_num(nt.get("pct_below")) or 0.0
                    nt_sfx = (
                        f" | {lex['nighttime']} {lex['above']} "
                        f"{nt_abv:.1f}% / "
                        f"{lex['between']} {nt_btw:.1f}% / "
                        f"{lex['below']} {nt_blw:.1f}%"
                        if (nt_n_f is not None and int(nt_n_f) > 0)
                        else ""
                    )
                    aw_n_raw = aw.get("n_samples")
                    aw_n_f = _finite_num(aw_n_raw)
                    has_aw = aw_n_raw is None or (
                        aw_n_f is not None and int(aw_n_f) > 0
                    )
                    aw_abv = _finite_num(aw.get("pct_above")) or 0.0
                    aw_btw = _finite_num(aw.get("pct_between")) or 0.0
                    aw_blw = _finite_num(aw.get("pct_below")) or 0.0
                    aw_part = (
                        f"{lex['daytime']} {lex['above']} "
                        f"{aw_abv:.1f}% | "
                        f"{lex['between']} {aw_btw:.1f}% | "
                        f"{lex['below']} {aw_blw:.1f}%"
                        if has_aw
                        else lex["daytime_unavail"]
                    )
                    lfp_lines.append(
                        f"  - {h_disp}{reg_lbl} ({lex['threshold']} "
                        f"{lo_q:.1f}–{up_q:.1f} a.u., "
                        f"{threshold_source}): "
                        f"{aw_part}{nt_sfx}{amp_sfx}"
                    )
                if lfp_lines:
                    lines.append("")
                    lines.append(
                        f"{lex['lfp_hdr']} ({lex['awake_lbl']} "
                        f"{emr_ah[0]:02d}:00–{emr_ah[1]:02d}:00, {tz_lbl})"
                    )
                    lines.extend(lfp_lines)
                    if ev_counts:
                        ev_str = ", ".join(
                            f"{tr_text(nm, lang=lang_key)} ×{cnt}"
                            for nm, cnt in ev_counts
                        )
                        lines.append(f"  - {lex['events_lbl']}: {ev_str}")
                        emitted_events = True
            except (KeyError, TypeError, ValueError, OverflowError):
                pass

        if ev_counts and not emitted_events:
            ev_str = ", ".join(
                f"{tr_text(nm, lang=lang_key)} ×{cnt}" for nm, cnt in ev_counts
            )
            lines.append("")
            lines.append(f"[{lex['events_lbl']}] {ev_str}")

        # MCR / Bedside Therapeutic Window entries in ui_state or precomputed
        mcr_lines = []
        mcr_candidates: list[dict[str, Any]] = []
        archived_mcr_candidates: list[dict[str, Any]] = []
        raw_mcr_map = precomp.get("mcr")
        mcr_map: dict[str, Any] = (
            raw_mcr_map if isinstance(raw_mcr_map, dict) else {}
        )
        for _, v_m in sorted(mcr_map.items(), key=lambda kv: str(kv[0])):
            if (
                isinstance(v_m, dict)
                and isinstance(v_m.get("hemispheres"), dict)
                and v_m["hemispheres"]
            ):
                if v_m.get("archived_experimental_result"):
                    archived_mcr_candidates.append(v_m)
                else:
                    mcr_candidates.append(v_m)
        for k_mod, v_mod in sorted(precomp.items(), key=lambda kv: str(kv[0])):
            if k_mod == "archived_mcr" or not isinstance(v_mod, dict):
                continue
            arch_d = v_mod.get("archived_mcr_data")
            if (
                isinstance(arch_d, dict)
                and isinstance(arch_d.get("hemispheres"), dict)
                and arch_d["hemispheres"]
            ):
                archived_mcr_candidates.append(arch_d)
            if not mcr_candidates:
                cand_m = v_mod.get("mcr_data") or v_mod.get("mcr_ranking")
                if (
                    isinstance(cand_m, dict)
                    and isinstance(cand_m.get("hemispheres"), dict)
                    and cand_m["hemispheres"]
                ):
                    if cand_m.get("archived_experimental_result"):
                        archived_mcr_candidates.append(cand_m)
                    else:
                        mcr_candidates.append(cand_m)
        snap_arch_src = (
            (getattr(model, "snapshot_precomputed", None) or {}).get(
                "archived_mcr"
            )
            if getattr(model, "is_snapshot_mode", False)
            and isinstance(getattr(model, "snapshot_precomputed", None), dict)
            else None
        )
        for raw_arch_mcr in (precomp.get("archived_mcr"), snap_arch_src):
            if isinstance(raw_arch_mcr, dict):
                for _, v_am in sorted(
                    raw_arch_mcr.items(), key=lambda kv: str(kv[0])
                ):
                    if isinstance(v_am, dict) and "hemispheres" in v_am:
                        archived_mcr_candidates.append(v_am)
        if (
            not mcr_candidates
            and model is not None
            and callable(
                getattr(
                    model, "extract_unfiltered_mcr_timedomain_records", None
                )
            )
        ):
            try:
                raw_sr = model.extract_unfiltered_mcr_timedomain_records()
                if isinstance(raw_sr, list) and raw_sr:
                    mcr_candidates.append(
                        DataProcessor.prepare_monopolar_review_ranking(
                            raw_sr, raw_json=getattr(model, "_json_data", None)
                        )
                    )
            except (
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
                OverflowError,
            ):
                pass

        ag_tr_map = {
            "EN": {
                "3/3 methods agree": "3/3 methods agree",
                "2/3 methods agree": "2/3 methods agree",
                "2/2 methods agree": "2/2 methods agree",
                "2/2 available methods agree": "2/2 available methods agree",
                "3/3 methods agree (incl. Experimental)": (
                    "3/3 methods agree (incl. Experimental)"
                ),
                "2/3 methods agree (incl. Experimental)": (
                    "2/3 methods agree (incl. Experimental)"
                ),
                "2/2 available methods agree (incl. Experimental)": (
                    "2/2 available methods agree (incl. Experimental)"
                ),
                "Single-method estimate (Experimental)": (
                    "Single-method estimate (Experimental)"
                ),
                "No contact consensus": "No contact consensus",
                "Single-method estimate": "Single-method estimate",
                "Estimate unavailable": "Estimate unavailable",
                "agree_lbl": "Method agreement",
                "tied_lbl": "Tied highest scores",
                "missing_seg": "Missing segment recordings",
                "exp_ring_lbl": (
                    "Behnke-derived normalized ring estimate — Experimental"
                ),
                "arch_exp_ring_lbl": (
                    "Archived snapshot — Behnke-derived normalized ring "
                    "estimate — Experimental"
                ),
                "clin_unest": "Clinical validation not established",
            },
            "DE": {
                "3/3 methods agree": "3/3 Methoden stimmen überein",
                "2/3 methods agree": "2/3 Methoden stimmen überein",
                "2/2 methods agree": "2/2 Methoden stimmen überein",
                "2/2 available methods agree": (
                    "2/2 verfügbaren Methoden stimmen überein"
                ),
                "3/3 methods agree (incl. Experimental)": (
                    "3/3 Methoden stimmen überein (inkl. experimentell)"
                ),
                "2/3 methods agree (incl. Experimental)": (
                    "2/3 Methoden stimmen überein (inkl. experimentell)"
                ),
                "2/2 available methods agree (incl. Experimental)": (
                    "2/2 verfügbaren Methoden stimmen überein "
                    "(inkl. experimentell)"
                ),
                "Single-method estimate (Experimental)": (
                    "Schätzung mit einer Methode (experimentell)"
                ),
                "No contact consensus": (
                    "Keine Übereinstimmung bei der Kontaktwahl"
                ),
                "Single-method estimate": "Schätzung mit einer Methode",
                "Estimate unavailable": "Schätzung nicht verfügbar",
                "agree_lbl": "Methodenübereinstimmung",
                "tied_lbl": "Gleichstand beim höchsten Wert",
                "missing_seg": "Segmentierte Ableitungen fehlen",
                "exp_ring_lbl": (
                    "Behnke-abgeleitete normalisierte Ringschätzung — "
                    "experimentell"
                ),
                "arch_exp_ring_lbl": (
                    "Archivierter Schnappschuss — Behnke-abgeleitete "
                    "normalisierte Ringschätzung — experimentell"
                ),
                "clin_unest": "Klinische Validierung nicht belegt",
            },
            "ZH": {
                "3/3 methods agree": "3/3 方法一致",
                "2/3 methods agree": "2/3 方法一致",
                "2/2 methods agree": "2/2 方法一致",
                "2/2 available methods agree": "2/2 可用方法一致",
                "3/3 methods agree (incl. Experimental)": (
                    "3/3 方法一致（含实验性扩展）"
                ),
                "2/3 methods agree (incl. Experimental)": (
                    "2/3 方法一致（含实验性扩展）"
                ),
                "2/2 available methods agree (incl. Experimental)": (
                    "2/2 可用方法一致（含实验性扩展）"
                ),
                "Single-method estimate (Experimental)": (
                    "单一方法估计（实验性）"
                ),
                "No contact consensus": "触点选择无共识",
                "Single-method estimate": "单一方法估计",
                "Estimate unavailable": "估计不可用",
                "agree_lbl": "方法一致性",
                "tied_lbl": "最高得分并列",
                "missing_seg": "缺少分段触点记录",
                "exp_ring_lbl": "Behnke 衍生归一化环形层级估计（实验性）",
                "arch_exp_ring_lbl": (
                    "归档快照 — Behnke 衍生归一化环形层级估计（实验性）"
                ),
                "clin_unest": "尚未建立临床有效性证据",
            },
        }[lang_key]

        seen_mcr_hemis: set[str] = set()
        for mcr_res in mcr_candidates:
            for h_lbl in ("Left", "Right"):
                if h_lbl in seen_mcr_hemis:
                    continue
                h_res = (mcr_res.get("hemispheres") or {}).get(h_lbl)
                if not isinstance(h_res, dict):
                    continue
                seen_mcr_hemis.add(h_lbl)
                h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                ag_obj = h_res.get("agreement") or {}
                raw_ag_lbl = str(
                    ag_obj.get("presentation_label") or "Estimate unavailable"
                )
                loc_ag_lbl = ag_tr_map.get(raw_ag_lbl, raw_ag_lbl)
                m_map = h_res.get("methods") or {}
                scope_v = str(h_res.get("contact_scope") or "")
                m_order = (
                    ("strelow_ring", "muller_ring", "behnke_ring_normalized")
                    if (
                        scope_v == "ring_4"
                        and bool(h_res.get("experimental_extensions_enabled"))
                    )
                    else (
                        ("strelow_ring", "muller_ring")
                        if scope_v == "ring_4"
                        else ("behnke", "strelow", "busch")
                    )
                )
                m_parts = []
                for mk in m_order:
                    mo = m_map.get(mk)
                    if not isinstance(mo, dict):
                        continue
                    if mo.get("status") == "available":
                        u_top = mo.get("unique_top_contact")
                        t_list = mo.get("top_contacts") or []
                        if u_top:
                            m_parts.append(f"{mk}: {u_top}")
                        elif t_list:
                            m_parts.append(
                                f"{mk}: {ag_tr_map['tied_lbl']} "
                                f"({', '.join(t_list)})"
                            )
                    else:
                        rcodes = mo.get("reason_codes") or []
                        if "missing_segment_recordings" in rcodes:
                            m_parts.append(f"{mk}: {ag_tr_map['missing_seg']}")
                        else:
                            rc0 = rcodes[0] if rcodes else "unavailable"
                            m_parts.append(f"{mk}: {rc0}")
                detail_s = f" [{' | '.join(m_parts)}]" if m_parts else ""
                mcr_lines.append(
                    f"  - {h_disp}: {ag_tr_map['agree_lbl']}: "
                    f"{loc_ag_lbl}{detail_s}"
                )
                ext_mo = m_map.get("behnke_ring_normalized")
                if (
                    bool(h_res.get("experimental_extensions_enabled"))
                    and str(
                        h_res.get("method")
                        or h_res.get("active_single_method")
                        or ""
                    )
                    == "behnke_ring_normalized"
                    and isinstance(ext_mo, dict)
                ):
                    if ext_mo.get("status") == "available":
                        ext_top = ext_mo.get("unique_top_contact")
                        ext_ties = ext_mo.get("top_contacts") or []
                        ext_val_s = (
                            str(ext_top)
                            if ext_top
                            else (
                                f"{ag_tr_map['tied_lbl']} "
                                f"({', '.join(ext_ties)})"
                            )
                        )
                    else:
                        ext_rc = (
                            ext_mo.get("reason_codes") or ["unavailable"]
                        )[0]
                        ext_val_s = str(ext_rc)
                    mcr_lines.append(
                        f"  - {h_disp} ({ag_tr_map['exp_ring_lbl']}; "
                        f"{ag_tr_map['clin_unest']}): {ext_val_s}"
                    )

        for arch_res in archived_mcr_candidates:
            for h_lbl in ("Left", "Right"):
                h_arch = (arch_res.get("hemispheres") or {}).get(h_lbl)
                if not isinstance(h_arch, dict):
                    continue
                raw_ext_mo = (h_arch.get("methods") or {}).get(
                    "behnke_ring_normalized"
                )
                ext_mo = (
                    raw_ext_mo
                    if isinstance(raw_ext_mo, dict)
                    else (
                        h_arch
                        if isinstance(h_arch.get("raw_scores"), dict)
                        else None
                    )
                )
                if ext_mo is None:
                    continue
                h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                arch_proto = str(
                    ext_mo.get("protocol_id")
                    or h_arch.get("protocol_id")
                    or "—"
                )
                arch_ok = ext_mo.get("status") == "available" or (
                    ext_mo.get("status") is None
                    and bool(
                        ext_mo.get("unique_top_contact")
                        or ext_mo.get("top_contacts")
                    )
                )
                if arch_ok:
                    ext_top = ext_mo.get("unique_top_contact")
                    ext_ties = ext_mo.get("top_contacts") or []
                    ext_val_s = (
                        str(ext_top)
                        if ext_top
                        else (
                            f"{ag_tr_map['tied_lbl']} ({', '.join(ext_ties)})"
                        )
                    )
                else:
                    ext_rc = (ext_mo.get("reason_codes") or ["unavailable"])[0]
                    ext_val_s = str(ext_rc)
                line_s = (
                    f"  - {h_disp} ({ag_tr_map['arch_exp_ring_lbl']}; "
                    f"{arch_proto}; {ag_tr_map['clin_unest']}): {ext_val_s}"
                )
                if line_s not in mcr_lines:
                    mcr_lines.append(line_s)

        # Append deduplicated bedside TW entries logged in st.session_state
        if owner_matches_model:
            for h_lbl, rows_h in normalize_bedside_tw_entries(ui).items():
                if h_lbl == "Left":
                    h_disp = lex["left"]
                elif h_lbl == "Right":
                    h_disp = lex["right"]
                else:
                    h_disp = h_lbl
                tw_parts = []
                for row in rows_h:
                    eff = float(row["Effect_mA"])
                    se = float(row["SE_mA"])
                    tw_v = se - eff
                    side_effect = tr_text(
                        str(row.get("SE_Type") or ""), lang=lang_key
                    )
                    se_t = f" ({side_effect})" if side_effect else ""
                    tw_parts.append(
                        f"{row['Contact']}: "
                        f"{lex['effect']} {eff:.1f} / "
                        f"{lex['side_effect']} {se:.1f} mA -> "
                        f"{lex['window']} {tw_v:.1f} mA{se_t}"
                    )
                mcr_lines.append(
                    f"  - {h_disp} {lex['tw_hdr']}: " + "; ".join(tw_parts)
                )

        if mcr_lines:
            lines.append("")
            lines.append(lex["mcr_hdr"])
            lines.extend(mcr_lines)

        stream_lines = format_streaming_summary_lines(
            ui,
            owner_matches_model,
            lang=lang_key,
            tr_fn=lambda s: tr_text(s, lang=lang_key),
        )
        if stream_lines:
            lines.append("")
            lines.append(lex["stream_hdr"])
            lines.extend(stream_lines)

        # 4. Clinician Assessment & Plan
        eff_notes = combine_clinician_and_patient_context_notes(
            str(clinician_notes or pat.get("clinician_notes") or "").strip(),
            ui.get(KEY_PATIENT_CLINICAL_TAGS) if owner_matches_model else None,
            (ui.get(KEY_PATIENT_CLINICAL_NOTE) or "")
            if owner_matches_model
            else "",
            tr_fn=lambda s: tr_text(s, lang=lang_key),
        )
        lines.append("")
        lines.append(lex["plan_hdr"])
        if eff_notes:
            lines.extend(f"  {ln}" for ln in eff_notes.splitlines())
        else:
            lines.append(lex["plan_empty"])

        return "\n".join(lines)


if __name__ == "core.report_exporter":
    _sys.modules.setdefault("report_exporter", _sys.modules[__name__])
