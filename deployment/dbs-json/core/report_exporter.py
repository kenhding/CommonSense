"""Clinical Snapshot, EMR Clinical Note, and Interactive HTML Report exporter.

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
import sys as _sys
from collections import defaultdict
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
from core.i18n import (
    KEY_UI_LANG,
    get_ui_lang,
    localize_plotly_figure,
    tr_html_fragment,
    tr_text,
)
from core.session_store import (
    KEY_ACTIVE_DATASET_FP,
    is_clinician_notes_owner_matching_model,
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
        if not isinstance(export_context, dict):
            export_context = {}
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

        selected_modalities = list(export_context.get("selected_data") or [])
        norm_modalities = set()
        for mod_label in selected_modalities:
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
            tl_ctx = export_context.get("lfp_timeline") or {}
            sel_dates = list(
                tl_ctx.get("selected_dates")
                or export_context.get("lfp_selected_dates")
                or []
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
                sel_events_df = export_context.get("lfp_selected_events")
            add_info = list(tl_ctx.get("selected_additional_info") or [])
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
            snap_ctx = export_context.get("lfp_frequency_snapshot") or {}
            sel_events_df = snap_ctx.get("selected_events")
            if sel_events_df is None:
                sel_events_df = export_context.get("lfp_freq_selected_events")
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
        streaming_ctx_map = export_context.get("streaming") or {}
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

            st_ctx = streaming_ctx_map.get(disp_name) or {}
            sel_rec_df = st_ctx.get("selected_records")
            raw_sel_channels = st_ctx.get("selected_channels")
            sel_channels = list(raw_sel_channels or [])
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

            allowed_dts = set()
            if (
                isinstance(sel_rec_df, pd.DataFrame)
                and not sel_rec_df.empty
                and "Date Time" in sel_rec_df.columns
            ):
                allowed_dts = {
                    str(dt)
                    for dt in sel_rec_df["Date Time"].tolist()
                    if dt is not None
                }

            sel_channels_norm = {
                str(c).strip().upper().replace(" ", "-")
                for c in sel_channels
                if c
            }
            include_left_base = virt_ring_enabled and any(
                "LEFT" in c for c in sel_channels_norm
            )
            include_right_base = virt_ring_enabled and any(
                "RIGHT" in c for c in sel_channels_norm
            )

            kept_records = []
            for rec in raw_list:
                if not isinstance(rec, dict):
                    continue
                rec_dt = str(rec.get("FirstPacketDateTime") or "")
                if allowed_dts and rec_dt not in allowed_dts:
                    continue
                ch_trans = DataProcessor.transform_channel(
                    rec.get("Channel", "")
                )
                ch_survey = ch_trans
                if (
                    disp_name in _SURVEY_MODALITY_NAMES
                    and isinstance(ch_trans, str)
                    and "-" in ch_trans
                ):
                    parts = ch_trans.rsplit("-", 2)
                    parts[1:] = [p.capitalize() for p in parts[1:]]
                    ch_survey = "-".join(parts)

                if sel_channels_norm:
                    ch_t_norm = str(ch_trans).strip().upper().replace(" ", "-")
                    ch_s_norm = str(ch_survey).strip().upper().replace(" ", "-")
                    ch_t_up = str(ch_trans).upper()
                    ch_match = (
                        ch_t_norm in sel_channels_norm
                        or ch_s_norm in sel_channels_norm
                        or (include_left_base and "LEFT" in ch_t_up)
                        or (include_right_base and "RIGHT" in ch_t_up)
                    )
                    if not ch_match:
                        continue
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
                companion_lfp = [
                    copy.deepcopy(lrec)
                    for lrec in orig["BrainSenseLfp"]
                    if isinstance(lrec, dict)
                    and (
                        not allowed_dts
                        or str(lrec.get("FirstPacketDateTime") or "")
                        in allowed_dts
                    )
                ]
                if companion_lfp:
                    pruned["BrainSenseLfp"] = companion_lfp

        # 5. Standalone BrainSense LFP pruning
        if "BrainSense LFP" in norm_modalities:
            bslfp_ctx = export_context.get("brainsense_lfp") or {}
            sel_rec_df = bslfp_ctx.get("selected_records")
            if sel_rec_df is None:
                sel_rec_df = export_context.get(
                    "brainsense_lfp_selected_records"
                )
            orig_bslfp = orig.get("BrainSenseLfp")
            if isinstance(orig_bslfp, list):
                explicit_empty_bslfp = (
                    bslfp_ctx.get("selection_valid") is False
                    or bslfp_ctx.get("selection_state")
                    in ("empty", "empty_records")
                    or (
                        (
                            "selected_records" in bslfp_ctx
                            or "brainsense_lfp_selected_records"
                            in export_context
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
            gh_ctx = export_context.get("group_history") or {}
            sel_gh_df = gh_ctx.get("selected_records")
            if sel_gh_df is None:
                sel_gh_df = export_context.get("group_history_selected_records")
            orig_gh = orig.get("GroupHistory")
            if isinstance(orig_gh, list):
                explicit_empty_gh = (
                    gh_ctx.get("selection_valid") is False
                    or gh_ctx.get("selection_state")
                    in ("empty", "empty_records")
                    or (
                        (
                            "selected_records" in gh_ctx
                            or "group_history_selected_records"
                            in export_context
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
        selected_modalities = list(
            (export_context or {}).get("selected_data") or []
        )
        precomputed_plot_data = (export_context or {}).get(
            "precomputed_plot_data"
        ) or {}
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
                "selected_modalities": selected_modalities,
                "clinician_notes": str(clinician_notes or "").strip(),
            },
            "patient_and_device": {
                "patient_info": copy.deepcopy(pat_info),
                "dev_info": copy.deepcopy(dev_info),
                "akku_info": copy.deepcopy(akku_info),
                "lead_config_info": copy.deepcopy(lead_info),
            },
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
            snapshot_payload, indent=2, ensure_ascii=False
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
                or k.endswith("__owner_fp")
                or (
                    "_tw_table_" in k
                    and normalize_dataset_fingerprint(
                        session_state_mapping.get(f"{k}__owner_fp", active_fp)
                    )
                    != active_fp
                )
            ):
                continue
            if "_iv_btn_" in k or k.endswith("_btn"):
                continue
            if hasattr(v, "to_plotly_json"):
                continue
            ui_state[k] = copy.deepcopy(v)
        return ui_state

    @staticmethod
    def build_section_readonly_config_badges(
        section_name: str, export_context: dict[str, Any] | None
    ) -> list[tuple[str, str]]:
        """Build `(label, value_str)` badges for a modality in HTML exports."""
        if not isinstance(export_context, dict):
            return []
        badges: list[tuple[str, str]] = []
        is_tl = section_name in (
            "Chronic LFP Timeline (Trend Logs)",
            "LFP Trend Logs",
        )
        norm_sec = "LFP Timeline" if is_tl else section_name

        if norm_sec == "LFP Timeline":
            tl = export_context.get("lfp_timeline") or {}
            sel_dates = (
                tl.get("selected_dates")
                or export_context.get("lfp_selected_dates")
                or []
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
            out_thr = tl.get("outlier_threshold")
            out_lbl = (
                "Disabled (No filter)"
                if out_thr is None
                else f"{out_thr:.1f}× IQR"
            )
            badges.append(("Outlier Removal (IQR)", out_lbl))
            gap_h = tl.get("gap_threshold_hours", 4.0)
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
            nav_mode = (tl.get("nav_res") or {}).get("mode", "full")
            badges.append(
                ("Timeline Navigation Mode", str(nav_mode).capitalize())
            )
            add_info = tl.get("selected_additional_info") or []
            if add_info:
                badges.append(
                    ("Additional Views", ", ".join(str(x) for x in add_info))
                )

        elif norm_sec in _STREAMING_MODALITY_NAMES:
            st_ctx = (export_context.get("streaming") or {}).get(
                section_name
            ) or {}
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
            out_thr = st_ctx.get("outlier_threshold")
            out_lbl = (
                "Disabled (No filter)"
                if out_thr is None
                else f"{out_thr:.1f}× IQR"
            )
            badges.append(("Outlier Removal (IQR)", out_lbl))
            if st_ctx.get("stitch_enabled"):
                badges.append(
                    ("Multi-Recording Stitching", "Enabled (Back-to-Back)")
                )
            if st_ctx.get("virtual_ring_enabled"):
                badges.append(
                    ("Virtual Ring Montage (0-1, 1-2, 2-3)", "Enabled")
                )
            sel_chs = st_ctx.get("selected_channels") or []
            if sel_chs:
                badges.append(
                    ("Selected Channels", ", ".join(str(c) for c in sel_chs))
                )
            iv = st_ctx.get("interval_range")
            if (
                isinstance(iv, (tuple, list))
                and len(iv) == 2
                and iv[1] is not None
            ):
                concat_str = (
                    " · Concatenate across gaps"
                    if st_ctx.get("concatenate_gaps")
                    else ""
                )
                iv_str = (
                    f"{float(iv[0]):.1f}s – {float(iv[1]):.1f}s{concat_str}"
                )
                badges.append(("Time-Interval Window", iv_str))
            denoise = st_ctx.get("selected_denoising_methods") or []
            denoise_lbl = (
                " → ".join(denoise) if denoise else "None (Raw Signal)"
            )
            badges.append(("Denoising Pipeline Order", denoise_lbl))
            if "ECG Removal" in denoise and isinstance(
                st_ctx.get("ecg_params"), dict
            ):
                ep = st_ctx["ecg_params"]
                pats_str = (
                    f"mode={ep.get('template_mode', 'continuous')}, "
                    f"gain={ep.get('template_gain', 1.0):.2f}, "
                    f"band={ep.get('fp1', 5.0):.1f}–"
                    f"{ep.get('fp2', 12.0):.1f} Hz, "
                    f"thr={ep.get('thr', 0.20):.2f}, "
                    f"refrac={ep.get('refractory_sec', 0.40):.2f}s"
                )
                badges.append(("PATS ECG Parameters", pats_str))
                ch_dec = ep.get("channel_decisions") or {}
                if ch_dec:
                    dec_str = ", ".join(
                        f"{k}: {'Subtracted' if v else 'Retained'}"
                        for k, v in ch_dec.items()
                    )
                    badges.append(("Per-Channel ECG Decisions", dec_str))
            has_bp = (
                "Bandpass Filter" in denoise or "Band-pass Filter" in denoise
            )
            if has_bp and isinstance(st_ctx.get("bandpass_params"), dict):
                bp = st_ctx["bandpass_params"]
                lf = bp.get("low_freq", bp.get("lowcut", 1.0))
                hf = bp.get("high_freq", bp.get("highcut", 100.0))
                fo = bp.get("filter_order", bp.get("order", 4))
                bp_str = f"{float(lf):.1f}–{float(hf):.1f} Hz (Order {int(fo)})"
                badges.append(("Bandpass Filter", bp_str))
            add_info = st_ctx.get("selected_additional_info") or []
            if add_info:
                badges.append(
                    (
                        "Spectral Analyses Enabled",
                        ", ".join(str(x) for x in add_info),
                    )
                )
            if "Spectrogram" in add_info and isinstance(
                st_ctx.get("spectrogram_params"), dict
            ):
                sp = st_ctx["spectrogram_params"]
                sp_str = (
                    f"nperseg={sp.get('nperseg')}, "
                    f"noverlap={sp.get('noverlap')}, "
                    f"colorscale={sp.get('colorscale', 'Turbo')}"
                )
                badges.append(("Spectrogram Settings", sp_str))
            if "Scalogram" in add_info and isinstance(
                st_ctx.get("scalogram_params"), dict
            ):
                sc = st_ctx["scalogram_params"]
                sc_str = (
                    f"B={sc.get('B')}, C={sc.get('C')}, "
                    f"colorscale={sc.get('colorscale', 'Turbo')}"
                )
                badges.append(("Scalogram (CWT) Settings", sc_str))
            if any(x in _BURST_INFO_LABELS for x in add_info) and isinstance(
                st_ctx.get("burst_params"), dict
            ):
                bp_f = st_ctx["burst_params"]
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
                if isinstance(st_ctx.get("pac2d_params"), dict):
                    p2 = st_ctx["pac2d_params"]
                    p2_str = (
                        f"phase={p2.get('phase_range')} Hz, "
                        f"amp={p2.get('amp_range')} Hz, "
                        f"bins={p2.get('n_bins')}, "
                        f"surrogates={p2.get('n_surrogates')}"
                    )
                    badges.append(("2D PAC Comodulogram", p2_str))
                if isinstance(st_ctx.get("cfc_params"), dict):
                    cf = st_ctx["cfc_params"]
                    cf_str = (
                        f"method={cf.get('method', 'pac')}, "
                        f"low={cf.get('low_freq')} Hz, "
                        f"high={cf.get('high_freq')} Hz, "
                        f"win={cf.get('window_sec')}s"
                    )
                    badges.append(("Time-Resolved CFC", cf_str))

        elif norm_sec == "LFP Frequency Snapshot Events":
            sn = export_context.get("lfp_frequency_snapshot") or {}
            sel_ev = sn.get("selected_events")
            if sel_ev is None:
                sel_ev = export_context.get("lfp_freq_selected_events")
            if isinstance(sel_ev, pd.DataFrame) and not sel_ev.empty:
                badges.append(
                    ("Selected Snapshot Events", f"{len(sel_ev)} event(s)")
                )

        elif norm_sec == "BrainSense LFP":
            bl = export_context.get("brainsense_lfp") or {}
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
            out_thr = bl.get("outlier_threshold")
            out_lbl = (
                "Disabled (No filter)"
                if out_thr is None
                else f"{out_thr:.1f}× IQR"
            )
            badges.append(("Outlier Removal (IQR)", out_lbl))
            layout_lbl = (
                "Vertical Subplots"
                if bl.get("use_subplots", True)
                else "Merged Overlay"
            )
            badges.append(("Layout Mode", layout_lbl))

        elif norm_sec == "Group History":
            gh = export_context.get("group_history") or {}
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
    ) -> bytes:
        """Generate a standalone, interactive, read-only HTML clinical report.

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
        report_lang = (
            get_ui_lang(ui_state)
            if isinstance(ui_state, dict) and KEY_UI_LANG in ui_state
            else get_ui_lang()
        )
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
        src_files = (export_context or {}).get("source_files") or [
            "session.json"
        ]
        src_files_str = ", ".join(str(s) for s in src_files)
        selected_modalities = list(
            (export_context or {}).get("selected_data") or []
        )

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

        def _render_kv_rows(data_map: dict[str, Any] | None) -> str:
            if not isinstance(data_map, dict) or not data_map:
                return fragments["empty_metadata"]
            parts = []
            for k, v in data_map.items():
                k_norm = str(k).strip().lower()
                if isinstance(v, dict):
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
        for item in list(captured_figures or []):
            sec = item.get("section") or "General"
            figs_by_section[sec].append(item)

        sections_to_render = list(selected_modalities)
        for sec_k in figs_by_section:
            if sec_k not in sections_to_render:
                sections_to_render.append(sec_k)

        plotlyjs_included = False
        sections_rendered = []

        for sec_name in sections_to_render:
            badges = cls.build_section_readonly_config_badges(
                sec_name, export_context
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
                sub_title = f_item.get("subsection") or ""
                if fig_obj is None or not hasattr(fig_obj, "to_plotly_json"):
                    continue
                try:
                    localize_plotly_figure(fig_obj, lang=report_lang)
                    inc_js: bool | str = not plotlyjs_included
                    chart_div = pio.to_html(
                        fig_obj,
                        full_html=False,
                        include_plotlyjs=inc_js,
                        config={"responsive": True, "displaylogo": False},
                    )
                    plotlyjs_included = True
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

        notes_clean = str(clinician_notes or "").strip()
        notes_block = (
            render_html_template(
                fragments["notes_banner"], notes=html.escape(notes_clean)
            )
            if notes_clean
            else ""
        )

        emr_html_block = ""
        if model is not None:
            try:
                active_lang = report_lang
                emr_txt_val = ""
                if active_lang in ("de", "zh"):
                    emr_txt_val = cls.generate_emr_clinical_note(
                        model=model,
                        export_context=export_context,
                        clinician_notes=notes_clean,
                        lang=active_lang.upper(),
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
                            export_context=export_context,
                            clinician_notes=notes_clean,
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
            "regime_cdbs_proj": "Counterfactual cDBS Projection",
            "regime_mixed_proj": "Mixed cDBS / aDBS Projection",
            "regime_sim_proj": "Projected / Simulated",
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
            "regime_cdbs_proj": "Kontrafaktische cDBS-Projektion",
            "regime_mixed_proj": "Gemischte cDBS-/aDBS-Projektion",
            "regime_sim_proj": "Projiziert / Simuliert",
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
            "imp_lbl": "单极阻抗",
            "safety_pfx": "安全警示",
            "stim_hdr": "当前刺激与感知参数",
            "active_grp": "当前激活组",
            "empty_grp": "未检出激活组参数",
            "left": "左侧",
            "right": "右侧",
            "lfp_hdr": "[慢性 LFP 时间轴与 aDBS 双阈值驻留率]",
            "daytime": "日间",
            "regime_cdbs_proj": "cDBS 开环反事实投影",
            "regime_mixed_proj": "cDBS/aDBS 混合投影",
            "regime_sim_proj": "投影 / 模拟",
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
        ctx = export_context if isinstance(export_context, dict) else {}
        ui = ui_state if isinstance(ui_state, dict) else {}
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

        pat = summary.get("patient", {}) if isinstance(summary, dict) else {}
        th = summary.get("therapy", {}) if isinstance(summary, dict) else {}
        hw = summary.get("hardware", {}) if isinstance(summary, dict) else {}
        imp = hw.get("impedance", {}) if isinstance(hw, dict) else {}

        full_name = pat.get("full_name") or tr_text(
            "Anonymized Patient", lang=lang_key
        )
        pat_id = pat.get("patient_id") or "—"
        dob_age = (
            " · ".join(x for x in (pat.get("dob"), pat.get("age")) if x) or "—"
        )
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

        lines = [
            lex["banner"],
            (
                f"{lex['pat_lbl']}: {full_name} "
                f"(ID: {pat_id} | {lex['dob_lbl']}: {dob_age})"
            ),
            f"{lex['diag_lbl']}: {diag} | {target_str}",
            f"{lex['span_lbl']}: {visit_span}",
        ]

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
        if isinstance(hw.get("battery_pct"), (int, float)):
            batt_parts.append(f"{hw['battery_pct']:.0f}%")
        if isinstance(hw.get("battery_months"), (int, float)):
            batt_parts.append(f"~{int(hw['battery_months'])} {lex['mos']}")
        batt_str = ", ".join(batt_parts) or "OK"

        if imp.get("available"):
            lo_o, hi_o = imp.get("min_mono_ohm"), imp.get("max_mono_ohm")
            rng_s = (
                f"{lo_o:,}–{hi_o:,} Ω"
                if (lo_o is not None and hi_o is not None)
                else imp.get("status", "OK")
            )
            flagged_c = imp.get("flagged_contacts") or []
            if flagged_c:
                imp_str = (
                    f"{lex['imp_alert']} ({rng_s}; {', '.join(flagged_c[:6])})"
                )
            else:
                imp_str = f"{lex['imp_ok']} ({rng_s})"
        else:
            imp_str = lex["imp_none"]

        lines.append("")
        lines.append(
            f"[{lex['hw_hdr']}] {ipg_str} | "
            f"{lex['batt_lbl']}: {batt_str} | {lex['imp_lbl']}: {imp_str}"
        )

        for al in triage.get("alerts") or []:
            if al.get("severity") in ("critical", "warning"):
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
        act_grp = th.get("active_group")
        if isinstance(act_grp, dict):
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
                hd = (act_grp.get("hemispheres") or {}).get(h_lbl)
                if not isinstance(hd, dict):
                    continue
                h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                amp_s = (
                    f"{hd['amp_ma']:.2f} mA"
                    if isinstance(hd.get("amp_ma"), (int, float))
                    else "—"
                )
                delta_amp = hd.get("delta_amp_ma")
                if (
                    isinstance(delta_amp, (int, float))
                    and abs(delta_amp) >= 0.05
                ):
                    amp_s += f" (Δ {delta_amp:+.2f} mA {lex['initial']})"
                pw_s = (
                    f"{hd.get('pw_us')} µs"
                    if hd.get("pw_us") is not None
                    else "—"
                )
                rt_s = (
                    f"{hd.get('rate_hz')} Hz"
                    if hd.get("rate_hz") is not None
                    else "—"
                )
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
                    foi_s = (
                        f" @ {s_info['foi_hz']:.2f} Hz"
                        if s_info.get("foi_hz") is not None
                        else ""
                    )
                    has_thr = (
                        s_info.get("lower_thr") is not None
                        and s_info.get("upper_thr") is not None
                    )
                    thr_s = (
                        f", {lex['threshold']} [{s_info['lower_thr']}–"
                        f"{s_info['upper_thr']} a.u.]"
                        if has_thr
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

        # 3. Chronic LFP & MCR Electrophysiology Summary (when available)
        precomp = ctx.get("precomputed_plot_data") or {}
        lfp_plot = precomp.get("lfp_timeline")
        if isinstance(lfp_plot, list) and lfp_plot:
            try:
                res_zone = DataProcessor.compute_threshold_zone_residency(
                    lfp_plot
                )
                h_zones = res_zone.get("hemispheres") or {}
                if h_zones:
                    lines.append("")
                    lines.append(lex["lfp_hdr"])
                    for h_lbl in ("Left", "Right"):
                        hz = h_zones.get(h_lbl)
                        if not isinstance(hz, dict):
                            continue
                        h_disp = (
                            lex["left"] if h_lbl == "Left" else lex["right"]
                        )
                        aw = hz.get("daytime_awake", {})
                        threshold_source = tr_text(
                            hz.get("threshold_source", ""), lang=lang_key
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
                        lines.append(
                            f"  - {h_disp}{reg_lbl} ({lex['threshold']} "
                            f"{hz.get('lower_threshold', 0):.1f}–"
                            f"{hz.get('upper_threshold', 0):.1f} a.u., "
                            f"{threshold_source}): "
                            f"{lex['daytime']} {lex['above']} "
                            f"{aw.get('pct_above', 0):.1f}% | "
                            f"{lex['between']} "
                            f"{aw.get('pct_between', 0):.1f}% | "
                            f"{lex['below']} {aw.get('pct_below', 0):.1f}%"
                        )
            except (KeyError, TypeError, ValueError):
                pass

        # MCR / Bedside Therapeutic Window entries in ui_state or precomputed
        mcr_lines = []
        mcr_candidates: list[dict[str, Any]] = []
        raw_mcr_map = precomp.get("mcr")
        mcr_map: dict[str, Any] = (
            raw_mcr_map if isinstance(raw_mcr_map, dict) else {}
        )
        for v_m in mcr_map.values():
            if isinstance(v_m, dict) and "hemispheres" in v_m:
                mcr_candidates.append(v_m)
        if not mcr_candidates:
            for v_mod in precomp.values():
                if not isinstance(v_mod, dict):
                    continue
                cand_m = v_mod.get("mcr_data") or v_mod.get("mcr_ranking")
                if isinstance(cand_m, dict) and "hemispheres" in cand_m:
                    mcr_candidates.append(cand_m)

        ag_tr_map = {
            "EN": {
                "3/3 methods agree": "3/3 methods agree",
                "2/3 methods agree": "2/3 methods agree",
                "2/2 available methods agree": "2/2 available methods agree",
                "No contact consensus": "No contact consensus",
                "Single-method estimate": "Single-method estimate",
                "Estimate unavailable": "Estimate unavailable",
                "agree_lbl": "Method agreement",
                "tied_lbl": "Tied highest scores",
                "missing_seg": "Missing segment recordings",
            },
            "DE": {
                "3/3 methods agree": "3/3 Methoden stimmen überein",
                "2/3 methods agree": "2/3 Methoden stimmen überein",
                "2/2 available methods agree": (
                    "2/2 verfügbaren Methoden stimmen überein"
                ),
                "No contact consensus": (
                    "Keine Übereinstimmung bei der Kontaktwahl"
                ),
                "Single-method estimate": "Schätzung mit einer Methode",
                "Estimate unavailable": "Schätzung nicht verfügbar",
                "agree_lbl": "Methodenübereinstimmung",
                "tied_lbl": "Gleichstand beim höchsten Wert",
                "missing_seg": "Segmentierte Ableitungen fehlen",
            },
            "ZH": {
                "3/3 methods agree": "3/3 方法一致",
                "2/3 methods agree": "2/3 方法一致",
                "2/2 available methods agree": "2/2 可用方法一致",
                "No contact consensus": "触点选择无共识",
                "Single-method estimate": "单一方法估计",
                "Estimate unavailable": "估计不可用",
                "agree_lbl": "方法一致性",
                "tied_lbl": "最高得分并列",
                "missing_seg": "缺少分段触点记录",
            },
        }[lang_key]

        for mcr_res in mcr_candidates:
            for h_lbl in ("Left", "Right"):
                h_res = (mcr_res.get("hemispheres") or {}).get(h_lbl)
                if not isinstance(h_res, dict):
                    continue
                h_disp = lex["left"] if h_lbl == "Left" else lex["right"]
                ag_obj = h_res.get("agreement") or {}
                raw_ag_lbl = str(
                    ag_obj.get("presentation_label") or "Estimate unavailable"
                )
                loc_ag_lbl = ag_tr_map.get(raw_ag_lbl, raw_ag_lbl)
                m_map = h_res.get("methods") or {}
                scope_v = str(h_res.get("contact_scope") or "")
                m_order = (
                    ("strelow_ring",)
                    if scope_v == "ring_4"
                    else ("behnke", "strelow", "busch")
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

        # Append any bedside TW entries logged in st.session_state
        owner_matches_model = is_clinician_notes_owner_matching_model(
            ui.get("_clinician_notes_owner_id"), model
        )
        for k_ui, v_ui in ui.items() if owner_matches_model else ():
            if (
                isinstance(k_ui, str)
                and "_tw_table_" in k_ui
                and isinstance(v_ui, list)
            ):
                if k_ui.endswith("Left"):
                    h_disp = lex["left"]
                elif k_ui.endswith("Right"):
                    h_disp = lex["right"]
                else:
                    h_disp = k_ui
                tw_parts = []
                for row in v_ui:
                    if not isinstance(row, dict):
                        continue
                    eff, se = row.get("Effect_mA"), row.get("SE_mA")
                    if (
                        isinstance(eff, (int, float))
                        and isinstance(se, (int, float))
                        and (eff > 0 or se > 0)
                    ):
                        tw_v = se - eff
                        side_effect = tr_text(
                            str(row.get("SE_Type") or ""), lang=lang_key
                        )
                        se_t = f" ({side_effect})" if side_effect else ""
                        tw_parts.append(
                            f"{row.get('Contact')}: "
                            f"{lex['effect']} {eff:.1f} / "
                            f"{lex['side_effect']} {se:.1f} mA -> "
                            f"{lex['window']} {tw_v:.1f} mA{se_t}"
                        )
                if tw_parts:
                    mcr_lines.append(
                        f"  - {h_disp} {lex['tw_hdr']}: " + "; ".join(tw_parts)
                    )

        if mcr_lines:
            lines.append("")
            lines.append(lex["mcr_hdr"])
            lines.extend(mcr_lines)

        # 4. Clinician Assessment & Plan
        eff_notes = str(
            clinician_notes or pat.get("clinician_notes") or ""
        ).strip()
        lines.append("")
        lines.append(lex["plan_hdr"])
        lines.append(f"  {eff_notes}" if eff_notes else lex["plan_empty"])

        return "\n".join(lines)


if __name__ == "core.report_exporter":
    _sys.modules.setdefault("report_exporter", _sys.modules[__name__])
