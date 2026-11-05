"""Domain data model, longitudinal JSON merger, and caching layer."""

from collections import defaultdict
import concurrent.futures
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core.config import format_dbs_target, resolve_lead_spec
from core.report_exporter import ClinicalReportExporter
from core.session_store import compact_json_timedomain_buffers
from processor import DataProcessor


def _cached_compute_2d_pac(
    brainsense_td_data,
    phase_range,
    amp_range,
    phase_step,
    amp_step,
    n_bins,
    z_score_norm,
    n_surrogates,
    smooth_sigma,
    method: str = "pac",
):
    """Delegate directly to DataProcessor's bounded zero-pickle 2D CFC cache."""
    return DataProcessor.prepare_2d_pac_comodulogram(
        brainsense_td_data,
        phase_range=phase_range,
        amp_range=amp_range,
        phase_step=phase_step,
        amp_step=amp_step,
        n_bins=n_bins,
        z_score_norm=z_score_norm,
        n_surrogates=n_surrogates,
        smooth_sigma=smooth_sigma,
        method=method,
    )


def _cached_compute_spectrogram(
    brainsense_td_data,
    nperseg,
    noverlap,
    interval,
    target_band: tuple[float, float] = (13.0, 30.0),
):
    """Delegate directly to DataProcessor's bounded zero-pickle STFT cache."""
    return DataProcessor.prepare_brainsense_timedomain_spectrogram(
        brainsense_td_data,
        nperseg=nperseg,
        noverlap=noverlap,
        interval=interval,
        target_band=(float(target_band[0]), float(target_band[1])),
    )


def _cached_compute_scalogram(  # pylint: disable=invalid-name
    brainsense_td_data,
    B,
    C,
    interval,
    target_band: tuple[float, float] = (13.0, 30.0),
):
    """Delegate directly to DataProcessor's bounded zero-pickle CWT cache."""
    return DataProcessor.prepare_brainsense_timedomain_scalogram(
        brainsense_td_data,
        B=B,
        C=C,
        interval=interval,
        target_band=(float(target_band[0]), float(target_band[1])),
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_compute_cfc(
    brainsense_td_data,
    low_freq,
    high_freq,
    n_bins,
    method,
    interval,
    window_sec,
    step_sec,
    cache_ver: str = "cfc1d_v2",
):
    _ = cache_ver
    return DataProcessor.prepare_brainsense_timedomain_cfc(
        brainsense_td_data,
        low_freq=tuple(low_freq),
        high_freq=tuple(high_freq),
        n_bins=int(n_bins),
        method=str(method),
        interval=int(interval),
        window_sec=float(window_sec),
        step_sec=float(step_sec),
    )


DataProcessor.register_cache_clear_hook(_cached_compute_cfc.clear)


def _parse_json_bytes(uploaded_file_content: bytes | bytearray) -> dict:
    """Parse raw JSON bytes and compact streaming TimeDomainData buffers."""
    try:
        parsed = json.loads(uploaded_file_content.decode("utf-8"))
        if isinstance(parsed, dict) and "_dbs_app_snapshot_meta" not in parsed:
            compact_json_timedomain_buffers(parsed)
        return parsed
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return {}


@st.cache_data(show_spinner="Loading and processing data...", max_entries=6)
def _cached_parse_json_bytes(uploaded_file_content: bytes) -> dict:
    """Parse and compact uploaded JSON bytes inside pure Streamlit cache."""
    return _parse_json_bytes(uploaded_file_content)


def _cached_load_and_process_data(uploaded_file_content: bytes) -> dict:
    """Load data from an uploaded JSON file using Streamlit cache."""
    data = _cached_parse_json_bytes(uploaded_file_content)
    if not data:
        st.error("Invalid JSON file. Please upload a valid JSON.")
    return data


_cached_load_and_process_data.clear = _cached_parse_json_bytes.clear  # type: ignore[attr-defined]


class DataModel:
    """State container, multi-session merger, and DSP orchestrator."""

    FIELD_PROCESSORS: dict[str, Any] = {
        "LFP Timeline": DataProcessor.filter_lfp_trend_logs,
        "Chronic LFP Timeline (Trend Logs)": (
            DataProcessor.filter_lfp_trend_logs
        ),
        "LFP Trend Logs": DataProcessor.filter_lfp_trend_logs,
        "LFP Frequency Snapshot Events": (
            DataProcessor.filter_frequency_snapshot
        ),
        "BrainSense LFP": DataProcessor.filter_brainsense_lfp,
        "BrainSense Streaming": DataProcessor.filter_brainsense_timedomain,
        "Indefinite Streaming": DataProcessor.filter_brainsense_timedomain,
        "BrainSense Survey": DataProcessor.filter_lfp_montage_timedomain,
        "LFP Montage Time Domain (Brainsense Surveys)": (
            DataProcessor.filter_lfp_montage_timedomain
        ),
        "Impedance": DataProcessor.process_impedance_data,
        "Calibration Tests": DataProcessor.filter_brainsense_timedomain,
        "Group History": DataProcessor.filter_group_history,
    }

    FIELDS_TO_CHECK = {
        "LFP Timeline": "DiagnosticData.LFPTrendLogs",
        "LFP Frequency Snapshot Events": (
            "DiagnosticData.LfpFrequencySnapshotEvents"
        ),
        "BrainSense LFP": "BrainSenseLfp",
        "BrainSense Streaming": "BrainSenseTimeDomain",
        "Indefinite Streaming": "IndefiniteStreaming",
        "BrainSense Survey": "LfpMontageTimeDomain",
        "Impedance": "Impedance",
        "Calibration Tests": "CalibrationTests",
        "Group History": "GroupHistory",
        "Groups": "Groups.Final",
    }

    def __init__(self):
        self._json_data = dict()
        self._patient_info = dict()
        self._dev_info = dict()
        self._akku_info = dict()
        self._lead_config_info = dict()

        self._data_summary = list()
        self._selected_lfp_log_dates = list()
        self._spectrogram_interval = 0
        self._spectrogram_nperseg = (
            256  # Default value for nperseg (~1.02 s at 250 Hz)
        )
        self._spectrogram_noverlap = 230  # Default noverlap (~90% overlap)
        self._scalogram_B = 1.0  # pylint: disable=invalid-name
        self._scalogram_C = 6.0  # pylint: disable=invalid-name
        self._scalogram_interval = 0
        self._cfc_low_freq = (13, 30)
        self._cfc_high_freq = (60, 120)
        self._cfc_n_bins = 18
        self._cfc_method = "pac"  # Default method for CFC
        self._cfc_interval = 0
        self._cfc_window_sec = (
            4  # Default window size in seconds (~80 beta cycles at 20 Hz)
        )
        self._cfc_step_sec = 0.5
        self._session_integrity_report = dict()
        self._loaded_file_names = list()
        self._modality_file_summary = list()
        self._clinical_sidebar_summary = dict()
        self._is_snapshot_mode = False
        self._snapshot_meta = dict()
        self._snapshot_ui_state = dict()
        self._snapshot_aggrid_rows = dict()
        self._snapshot_precomputed = dict()
        self._mcr_ranking_cache = dict()

    @property
    def clinical_sidebar_summary(self) -> dict:
        """Return structured sidebar clinical summary metadata."""
        return self._clinical_sidebar_summary

    @property
    def is_snapshot_mode(self) -> bool:
        """Return True when hydrated from an App Snapshot JSON."""
        return bool(self._is_snapshot_mode)

    @property
    def snapshot_meta(self) -> dict:
        """Return exported App Snapshot header metadata dictionary."""
        return self._snapshot_meta

    @property
    def snapshot_ui_state(self) -> dict:
        """Return saved Streamlit widget state from App Snapshot."""
        return self._snapshot_ui_state

    @property
    def snapshot_aggrid_rows(self) -> dict:
        """Return saved AgGrid row selections from App Snapshot."""
        return self._snapshot_aggrid_rows

    @property
    def snapshot_precomputed(self) -> dict:
        """Return precomputed DSP payloads embedded in App Snapshot."""
        return self._snapshot_precomputed

    @staticmethod
    def is_app_snapshot(data: dict) -> bool:
        """Return True if parsed JSON dictionary is an exported CommonSense App
        Snapshot.
        """
        return (
            isinstance(data, dict)
            and isinstance(data.get("_dbs_app_snapshot_meta"), dict)
            and data["_dbs_app_snapshot_meta"].get("format")
            == "commonsense_app_snapshot"
        )

    @property
    def json_data(self) -> dict:
        """Return the active merged Percept session JSON dictionary."""
        return self._json_data

    @json_data.setter
    def json_data(self, value: dict) -> None:
        self._json_data = value

    @property
    def akku_info(self) -> dict:
        """Return parsed IPG battery and recharge status metadata."""
        return self._akku_info

    @property
    def lead_config_info(self) -> dict:
        """Return parsed lead model, target, and contact metadata."""
        return self._lead_config_info

    @property
    def session_integrity_report(self):
        """Return the pre-flight JSON session integrity audit report."""
        return self._session_integrity_report

    @property
    def loaded_file_names(self):
        """Return chronologically ordered filenames of loaded JSONs."""
        return self._loaded_file_names

    @property
    def modality_file_summary(self):
        """Return per-modality file and merged record summary rows."""
        return self._modality_file_summary

    @property
    def patient_info(self):
        """Return parsed patient demographic and diagnosis fields."""
        return self._patient_info

    @property
    def dev_info(self):
        """Return parsed neurostimulator and programmer metadata."""
        return self._dev_info

    @property
    def data_summary(self):
        """Return list of detected data modalities in active JSON."""
        return self._data_summary

    def safe_split(self, val, sep, idx):
        """Split string by separator and safely return token at idx."""
        try:
            parts = val.split(sep)
            return parts[idx] if len(parts) > idx else val
        except (AttributeError, TypeError, ValueError, IndexError):
            return val

    @classmethod
    def _tag_json_source_file(cls, data: dict, fname: str):
        """Tag records across modalities in a parsed JSON dict with filename."""
        if not isinstance(data, dict) or not fname:
            return
        try:
            sess_dt = str(data.get("SessionDate") or "") or str(
                (data.get("DeviceInformation", {}).get("Final", {}) or {}).get(
                    "DeviceDateTime"
                )
                or ""
            )
            preserve_existing = bool(
                isinstance(data.get("_session_therapy_by_id"), dict)
                and data.get("_session_therapy_by_id")
            )
            diag = data.get("DiagnosticData", {})
            if isinstance(diag, dict):
                lfp_logs = diag.get("LFPTrendLogs", {})
                if isinstance(lfp_logs, dict):
                    for date_dict in lfp_logs.values():
                        if isinstance(date_dict, dict):
                            for entries in date_dict.values():
                                if isinstance(entries, list):
                                    for rec in entries:
                                        if isinstance(rec, dict) and not (
                                            preserve_existing
                                            and rec.get("_source_files")
                                        ):
                                            rec["_source_files"] = [fname]
                for dkey in ("LfpFrequencySnapshotEvents", "EventLogs"):
                    dlist = diag.get(dkey, [])
                    if isinstance(dlist, list):
                        for rec in dlist:
                            if isinstance(rec, dict) and not (
                                preserve_existing and rec.get("_source_files")
                            ):
                                rec["_source_files"] = [fname]
            for key in cls._APPENDABLE_LIST_KEYS:
                klist = data.get(key, [])
                if isinstance(klist, list):
                    for rec in klist:
                        if isinstance(rec, dict):
                            if not (
                                preserve_existing and rec.get("_source_files")
                            ):
                                rec["_source_files"] = [fname]
                            if (
                                key == "Impedance"
                                and sess_dt
                                and "_session_date" not in rec
                            ):
                                rec["_session_date"] = sess_dt

            # Ensure each session file's active Groups.Final is represented in
            # GroupHistory across multi-visit uploads.
            final_groups = (data.get("Groups", {}) or {}).get("Final", [])
            if (
                sess_dt
                and isinstance(final_groups, list)
                and len(final_groups) > 0
            ):
                gh_list = data.get("GroupHistory")
                if not isinstance(gh_list, list):
                    gh_list = []
                existing_gh_dates = {
                    str(item.get("SessionDate") or item.get("DateTime") or "")
                    for item in gh_list
                    if isinstance(item, dict)
                }
                if sess_dt not in existing_gh_dates:
                    gh_list.append(
                        {
                            "SessionDate": sess_dt,
                            "Groups": final_groups,
                            "_source_files": [fname],
                        }
                    )
                    data["GroupHistory"] = gh_list
        except (AttributeError, KeyError, TypeError, ValueError):
            pass

    def _load_from_snapshot_dict(
        self, snapshot_dict: dict, file_name: str = None
    ):
        """Restore DataModel state from an exported App Snapshot dictionary."""
        self._is_snapshot_mode = True
        self._snapshot_meta = dict(
            snapshot_dict.get("_dbs_app_snapshot_meta") or {}
        )
        self._snapshot_ui_state = DataProcessor.decode_from_snapshot(
            snapshot_dict.get("ui_state") or {}
        )
        self._snapshot_aggrid_rows = DataProcessor.decode_from_snapshot(
            snapshot_dict.get("aggrid_selected_rows") or {}
        )
        self._snapshot_precomputed = DataProcessor.decode_from_snapshot(
            snapshot_dict.get("precomputed_plot_data") or {}
        )

        pruned = snapshot_dict.get("pruned_dataset")
        if not isinstance(pruned, dict):
            pruned = {}
        self._json_data = copy.deepcopy(pruned)

        fname = file_name or "snapshot.json"
        src_files = self._snapshot_meta.get("source_files")
        self._loaded_file_names = (
            list(src_files)
            if isinstance(src_files, list) and src_files
            else [fname]
        )

        self.get_patient_info()
        self.get_device_info()
        self.get_data_summary()
        self._modality_file_summary = self._compute_modality_file_summary(
            [self._json_data], self._loaded_file_names
        )
        self._json_data["_modality_file_summary"] = self._modality_file_summary
        self._json_data["_loaded_file_names"] = list(self._loaded_file_names)
        if isinstance(
            snapshot_dict.get("session_integrity_report"), dict
        ) and snapshot_dict.get("session_integrity_report"):
            self._session_integrity_report = dict(
                snapshot_dict["session_integrity_report"]
            )
        else:
            self._session_integrity_report = (
                DataProcessor.audit_json_session_integrity(self._json_data)
            )
        self._mcr_ranking_cache = {}
        self._upgrade_or_flag_snapshot_mcr_payloads()

    def _upgrade_or_flag_snapshot_mcr_payloads(self) -> None:
        """Recompute legacy snapshot MCR payloads or flag for rerun."""
        if not isinstance(self._snapshot_precomputed, dict):
            return

        def _handle_one_payload(
            mod_name: str, m_obj: dict[str, Any]
        ) -> dict[str, Any]:
            if m_obj.get("schema_version") == "2.0":
                return m_obj
            raw_recs: list[Any] = []
            for cand_mod in (
                mod_name,
                "BrainSense Survey",
                "LFP Montage Time Domain",
                "Indefinite Streaming",
            ):
                try:
                    r_list = self.get_data(cand_mod)
                    if isinstance(r_list, list) and r_list:
                        raw_recs = r_list
                        break
                except (AttributeError, KeyError, TypeError, ValueError):
                    pass
            if raw_recs:
                return self.get_brainsense_monopolar_review_data(
                    raw_recs, params=m_obj.get("params") or {}
                )
            flagged = copy.deepcopy(m_obj)
            flagged["legacy_mcr_snapshot"] = True
            flagged["schema_version"] = str(
                m_obj.get("schema_version") or "1.0"
            )
            return flagged

        for mod_k, mod_v in list(self._snapshot_precomputed.items()):
            if not isinstance(mod_v, dict):
                continue
            if mod_k == "mcr":
                for sub_k, sub_v in list(mod_v.items()):
                    if isinstance(sub_v, dict) and "hemispheres" in sub_v:
                        mod_v[sub_k] = _handle_one_payload(sub_k, sub_v)
                continue
            for m_field in ("mcr_data", "mcr_ranking"):
                sub_m = mod_v.get(m_field)
                if isinstance(sub_m, dict) and "hemispheres" in sub_m:
                    mod_v[m_field] = _handle_one_payload(mod_k, sub_m)

    def load_and_process_data(
        self, uploaded_file_content: bytes, file_name: str = None
    ):
        """Load a single JSON file (bytes) — used internally.
        Auto-detects whether the file is a raw Medtronic Percept JSON or an App
        Snapshot JSON.
        file_name: original filename to tag LFP records for hover provenance
        tooltips.
        """
        cached_data = _cached_load_and_process_data(uploaded_file_content)
        if not cached_data:
            raise ValueError("No data loaded. Please check the uploaded file.")
        if self.is_app_snapshot(cached_data):
            self._load_from_snapshot_dict(cached_data, file_name=file_name)
            return
        self._is_snapshot_mode = False
        self._snapshot_meta = {}
        self._snapshot_ui_state = {}
        self._snapshot_aggrid_rows = {}
        self._snapshot_precomputed = {}
        self._json_data = dict(cached_data)
        fname = file_name or "session.json"
        self._loaded_file_names = [fname]
        if file_name:
            self._tag_json_source_file(self._json_data, file_name)
        self.get_patient_info()
        self.get_device_info()
        self.get_data_summary()
        self._modality_file_summary = self._compute_modality_file_summary(
            [self._json_data], [fname]
        )
        self._json_data["_modality_file_summary"] = self._modality_file_summary
        self._json_data["_loaded_file_names"] = list(self._loaded_file_names)
        self._session_integrity_report = (
            DataProcessor.audit_json_session_integrity(self._json_data)
        )

    @classmethod
    def detect_multi_file_snapshot_conflict(
        cls, file_contents: list, file_names: list = None
    ) -> tuple:
        """
        Check whether a multi-file upload contains any App Snapshot JSON(s).
        Returns (has_conflict: bool, snapshot_files: list, raw_files: list).
        """
        if not file_contents or len(file_contents) <= 1:
            return (False, [], [])
        snapshot_files = []
        raw_files = []
        for idx, content in enumerate(file_contents):
            fname = (
                file_names[idx]
                if file_names and idx < len(file_names)
                else f"file_{idx + 1}.json"
            )
            if isinstance(content, (bytes, bytearray)):
                if b"_dbs_app_snapshot_meta" not in content:
                    raw_files.append(fname)
                    continue
                parsed = _parse_json_bytes(content)
            elif isinstance(content, dict):
                parsed = content
            else:
                parsed = {}
            if cls.is_app_snapshot(parsed):
                snapshot_files.append(fname)
            else:
                raw_files.append(fname)
        return (len(snapshot_files) > 0, snapshot_files, raw_files)

    def export_loaded_state(self, patient_names: list = None) -> dict:
        """Export merged DataModel state for fast session_state caching across
        widget reruns.
        """
        return {
            "json_data": self._json_data,
            "patient_info": self._patient_info,
            "dev_info": self._dev_info,
            "akku_info": self._akku_info,
            "lead_config_info": self._lead_config_info,
            "data_summary": self._data_summary,
            "session_integrity_report": self._session_integrity_report,
            "loaded_file_names": self._loaded_file_names,
            "modality_file_summary": self._modality_file_summary,
            "clinical_sidebar_summary": self._clinical_sidebar_summary,
            "is_snapshot_mode": self._is_snapshot_mode,
            "snapshot_meta": self._snapshot_meta,
            "snapshot_ui_state": self._snapshot_ui_state,
            "snapshot_aggrid_rows": self._snapshot_aggrid_rows,
            "snapshot_precomputed": self._snapshot_precomputed,
            "patient_names": list(patient_names or []),
        }

    def restore_loaded_state(self, state: dict) -> list:
        """Restore merged DataModel state from cache in O(1) time."""
        self._json_data = state["json_data"]
        self._patient_info = state["patient_info"]
        self._dev_info = state["dev_info"]
        self._akku_info = state["akku_info"]
        self._lead_config_info = state["lead_config_info"]
        self._data_summary = state["data_summary"]
        self._session_integrity_report = state["session_integrity_report"]
        self._loaded_file_names = state["loaded_file_names"]
        self._modality_file_summary = state["modality_file_summary"]
        self._clinical_sidebar_summary = state["clinical_sidebar_summary"]
        self._is_snapshot_mode = state["is_snapshot_mode"]
        self._snapshot_meta = state["snapshot_meta"]
        self._snapshot_ui_state = state["snapshot_ui_state"]
        self._snapshot_aggrid_rows = state["snapshot_aggrid_rows"]
        self._snapshot_precomputed = state["snapshot_precomputed"]
        return list(state.get("patient_names", []))

    def load_and_process_multi(
        self,
        file_contents: list,
        file_names: list = None,
        skip_conflict_check: bool = False,
    ) -> list:
        """
        Load multiple JSON files and merge them into a single longitudinal
        dataset.
        Returns a list of patient full-name strings (one per file) for
        consistency check.
        file_names: original filenames (parallel list) used for hover provenance
        tooltips.
        """
        if not skip_conflict_check:
            has_conflict, snap_files, _ = (
                self.detect_multi_file_snapshot_conflict(
                    file_contents, file_names
                )
            )
            if has_conflict:
                raise ValueError(
                    "Cannot merge an App Snapshot JSON "
                    f"({', '.join(snap_files)}) with multiple files. "
                    "Please upload a single App Snapshot file on its own, or "
                    "upload only raw Medtronic Percept JSON files."
                )
        if len(file_contents or []) == 1:
            parsed_s = _parse_json_bytes(file_contents[0])
            if self.is_app_snapshot(parsed_s):
                fname_s = file_names[0] if file_names else "snapshot.json"
                self._load_from_snapshot_dict(parsed_s, file_name=fname_s)
                p_first = str(
                    self._patient_info.get("First Name", "") or ""
                ).strip()
                p_last = str(
                    self._patient_info.get("Last Name", "") or ""
                ).strip()
                return [f"{p_first} {p_last}".strip()]

        self._is_snapshot_mode = False
        self._snapshot_meta = {}
        self._snapshot_ui_state = {}
        self._snapshot_aggrid_rows = {}
        self._snapshot_precomputed = {}

        def _load_and_tag(args):
            i, content, fname = args
            data = _parse_json_bytes(content)
            if not data:
                return None
            pat = data.get("PatientInformation", {}).get("Final", {})
            if not isinstance(pat, dict) or not pat:
                pat = (
                    data.get("PatientInformation", {}).get("Initial", {}) or {}
                )
            first = str(pat.get("PatientFirstName", "") or "").strip()
            last = str(pat.get("PatientLastName", "") or "").strip()
            pname = f"{first} {last}".strip()
            self._tag_json_source_file(data, fname)
            sort_dt = self._extract_effective_session_dt(data)
            return (sort_dt, i, data, fname, pname)

        items = []
        for i, content in enumerate(file_contents):
            fname = (
                file_names[i]
                if file_names and i < len(file_names)
                else f"file_{i + 1}"
            )
            items.append((i, content, fname))

        if len(items) > 1:
            max_workers = min(len(items), os.cpu_count() or 4)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                results = list(executor.map(_load_and_tag, items))
        else:
            results = [_load_and_tag(items[0])] if items else []

        valid_results = [r for r in results if r is not None]
        if not valid_results:
            raise ValueError("No valid JSON data found in uploaded files.")

        # Sort chronologically by SessionDate (fallback to DeviceDateTime, then
        # upload index)
        valid_results.sort(key=lambda r: (r[0] == "", r[0], r[1]))

        json_list = [r[2] for r in valid_results]
        names_list = [r[3] for r in valid_results]
        patient_names = [r[4] for r in valid_results]
        self._loaded_file_names = list(names_list)

        # Merge all files and compute per-modality file/record counts
        self._json_data = self._merge_json_list(json_list, names_list)
        self._modality_file_summary = self._compute_modality_file_summary(
            json_list, names_list
        )
        self._json_data["_modality_file_summary"] = self._modality_file_summary
        self._json_data["_loaded_file_names"] = list(names_list)
        self.get_patient_info()
        self.get_device_info()
        self.get_data_summary()
        self._session_integrity_report = (
            DataProcessor.audit_json_session_integrity(self._json_data)
        )
        return patient_names

    # ------------------------------------------------------------------
    # List-type JSON keys that can be appended across visits
    # ------------------------------------------------------------------
    _APPENDABLE_LIST_KEYS = [
        "BrainSenseLfp",
        "BrainSenseTimeDomain",
        "IndefiniteStreaming",
        "LfpMontageTimeDomain",
        "Impedance",
        "CalibrationTests",
        "SenseChannelTests",
        "GroupHistory",
        "LFPMontage",
        "MostRecentInSessionSignalCheck",
    ]

    @staticmethod
    def _extract_effective_session_dt(data: dict) -> str:
        """
        Return the effective session timestamp for a JSON dict.
        Falls back to DeviceInformation.Final.DeviceDateTime when SessionDate is
        missing,
        corrupted with a pre-2005 year (e.g. overwritten by PatientDateOfBirth),
        or equals PatientDateOfBirth.
        """
        if not isinstance(data, dict):
            return ""
        sd = str(data.get("SessionDate") or "").strip()
        ddt = str(
            ((data.get("DeviceInformation") or {}).get("Final") or {}).get(
                "DeviceDateTime"
            )
            or ""
        ).strip()
        dob = str(
            ((data.get("PatientInformation") or {}).get("Final") or {}).get(
                "PatientDateOfBirth"
            )
            or ""
        ).strip()
        sd_invalid = (
            not sd
            or (len(sd) >= 4 and sd[:4].isdigit() and int(sd[:4]) < 2005)
            or (dob and len(dob) >= 10 and sd[:10] == dob[:10])
        )
        if (
            sd_invalid
            and ddt
            and (len(ddt) < 4 or not ddt[:4].isdigit() or int(ddt[:4]) >= 2005)
        ):
            return ddt
        return sd or ddt

    @staticmethod
    def _record_dedup_key(modality_key: str, item: dict):
        """Return a hashable deduplication key for a record, or None."""
        if not isinstance(item, dict):
            return None
        if modality_key in (
            "BrainSenseTimeDomain",
            "IndefiniteStreaming",
            "LfpMontageTimeDomain",
            "CalibrationTests",
            "SenseChannelTests",
        ):
            fp = item.get("FirstPacketDateTime")
            ch = item.get("Channel")
            td = item.get("TimeDomainData")
            if fp:
                return (
                    "td",
                    str(fp),
                    str(ch),
                    len(td) if isinstance(td, (list, np.ndarray)) else 0,
                )
            return None
        if modality_key == "BrainSenseLfp":
            fp = item.get("FirstPacketDateTime")
            if fp:
                return (
                    "lfp",
                    DataProcessor.compute_brainsense_lfp_record_id(item),
                )
            return None
        if modality_key == "GroupHistory":
            dt = item.get("SessionDate") or item.get("DateTime")
            if dt:
                return ("gh", str(dt))
            return None
        if modality_key == "Impedance":
            dt = (
                item.get("_session_date")
                or item.get("SessionDate")
                or item.get("DateTime")
            )
            tc = item.get("TestCurrentMA")
            if dt:
                return ("imp", str(dt), str(tc))
            return None
        dt = item.get("DateTime") or item.get("SessionDate")
        if dt:
            return ("dt", str(dt))
        return None

    def _merge_json_list(
        self, json_list: list, file_names: list = None
    ) -> dict:
        """Merge multiple JSON dicts into one. LFP trend logs are merged by
        deduplicating on timestamp keys; all other list-type fields are
        merged across all files (including modalities absent in json_list[0]);
        metadata fields are merged from non-empty files."""
        if len(json_list) == 1:
            if (
                file_names
                and len(file_names) >= 1
                and isinstance(json_list[0], dict)
            ):
                fn0 = str(file_names[0] or "file_1")
                for m_key in self._APPENDABLE_LIST_KEYS:
                    m_list = json_list[0].get(m_key)
                    if isinstance(m_list, list):
                        for rec_item in m_list:
                            if isinstance(rec_item, dict) and not rec_item.get(
                                "_source_files"
                            ):
                                rec_item["_source_files"] = [fn0]
            return json_list[0]

        session_therapy_by_id: dict[str, dict[str, Any]] = {}
        session_groups_by_id: dict[str, dict[str, Any]] = {}
        session_therapy_by_file: dict[str, dict[str, Any]] = {}
        resolved_fnames: list[str] = [
            str(
                file_names[idx_s]
                if file_names and idx_s < len(file_names)
                else f"file_{idx_s + 1}"
            )
            for idx_s in range(len(json_list))
        ]
        fname_counts: dict[str, int] = {}
        for fn_c in resolved_fnames:
            fname_counts[fn_c] = fname_counts.get(fn_c, 0) + 1

        for idx_src, d_src in enumerate(json_list):
            if not isinstance(d_src, dict):
                continue
            fn_src = resolved_fnames[idx_src]
            ns_prefix = f"src{idx_src}:"
            prefixed_existing_ids: set[str] = set()
            existing_id_map = d_src.get("_session_therapy_by_id")
            has_existing_id_map = bool(
                isinstance(existing_id_map, dict) and existing_id_map
            )
            if isinstance(existing_id_map, dict):
                for ex_sid, ex_val in existing_id_map.items():
                    if isinstance(ex_val, dict):
                        ns_key = f"{ns_prefix}{ex_sid}"
                        prefixed_existing_ids.add(ns_key)
                        session_therapy_by_id[ns_key] = copy.deepcopy(ex_val)

            existing_grp_map = d_src.get("_session_groups_by_id")
            has_existing_grp_map = bool(
                isinstance(existing_grp_map, dict) and existing_grp_map
            )
            if isinstance(existing_grp_map, dict):
                for ex_sid, ex_val in existing_grp_map.items():
                    if isinstance(ex_val, dict):
                        ns_key = f"{ns_prefix}{ex_sid}"
                        prefixed_existing_ids.add(ns_key)
                        session_groups_by_id[ns_key] = copy.deepcopy(ex_val)

            sid = f"{ns_prefix}raw_{idx_src}:{fn_src}"
            disambig_idx = 1
            while (
                sid in prefixed_existing_ids
                or sid in session_therapy_by_id
                or sid in session_groups_by_id
            ):
                sid = f"{ns_prefix}raw_{idx_src}_{disambig_idx}:{fn_src}"
                disambig_idx += 1

            used_default_sid = False

            def _tag_multi_rec(
                rec_item: dict[str, Any],
                fn_val: str = fn_src,
                ns_val: str = ns_prefix,
                sid_val: str = sid,
            ) -> bool:
                if not rec_item.get("_source_files"):
                    rec_item["_source_files"] = [fn_val]
                cur_sids = rec_item.get("_source_session_ids")
                if isinstance(cur_sids, list):
                    valid_cur = [str(s) for s in cur_sids if s]
                    if valid_cur:
                        rec_item["_source_session_ids"] = [
                            f"{ns_val}{s}" for s in valid_cur
                        ]
                        return False
                rec_item["_source_session_ids"] = [sid_val]
                return True

            diag_src = d_src.get("DiagnosticData")
            if isinstance(diag_src, dict):
                lfp_src = diag_src.get("LFPTrendLogs")
                if isinstance(lfp_src, dict):
                    for date_map in lfp_src.values():
                        if isinstance(date_map, dict):
                            for entries in date_map.values():
                                if isinstance(entries, list):
                                    for rec_item in entries:
                                        if isinstance(rec_item, dict):
                                            if _tag_multi_rec(rec_item):
                                                used_default_sid = True
                for dkey in ("LfpFrequencySnapshotEvents", "EventLogs"):
                    dlist = diag_src.get(dkey)
                    if isinstance(dlist, list):
                        for rec_item in dlist:
                            if isinstance(rec_item, dict):
                                if _tag_multi_rec(rec_item):
                                    used_default_sid = True
            for m_key in self._APPENDABLE_LIST_KEYS:
                m_list = d_src.get(m_key)
                if isinstance(m_list, list):
                    for rec_item in m_list:
                        if isinstance(rec_item, dict):
                            if _tag_multi_rec(rec_item):
                                used_default_sid = True
            therapy_entry = {
                "Stimulation": copy.deepcopy(d_src.get("Stimulation") or {})
                if isinstance(d_src.get("Stimulation"), dict)
                else {},
                "Groups": copy.deepcopy(d_src.get("Groups") or {})
                if isinstance(d_src.get("Groups"), dict)
                else {},
            }
            groups_entry = {
                "GroupHistory": copy.deepcopy(d_src.get("GroupHistory") or [])
                if isinstance(d_src.get("GroupHistory"), list)
                else [],
                "Groups": copy.deepcopy(d_src.get("Groups") or {})
                if isinstance(d_src.get("Groups"), dict)
                else {},
            }
            if not has_existing_id_map or used_default_sid:
                session_therapy_by_id[sid] = therapy_entry
            if not has_existing_grp_map or used_default_sid:
                session_groups_by_id[sid] = groups_entry
            if fname_counts.get(fn_src, 0) == 1 and not has_existing_id_map:
                session_therapy_by_file[fn_src] = therapy_entry

        # Shallow-copy mutable dictionary structures
        base = dict(json_list[0])
        base["_session_therapy_by_id"] = session_therapy_by_id
        base["_session_groups_by_id"] = session_groups_by_id
        base["_session_therapy_by_file"] = session_therapy_by_file
        if not isinstance(base.get("DiagnosticData"), dict):
            base["DiagnosticData"] = {}
        else:
            base["DiagnosticData"] = dict(base["DiagnosticData"])
        if isinstance(base["DiagnosticData"].get("LFPTrendLogs"), dict):
            base["DiagnosticData"]["LFPTrendLogs"] = {
                h: {d: list(entries) for d, entries in dates.items()}
                for h, dates in base["DiagnosticData"]["LFPTrendLogs"].items()
                if isinstance(dates, dict)
            }
        else:
            base["DiagnosticData"]["LFPTrendLogs"] = {}
        if isinstance(
            base["DiagnosticData"].get("LfpFrequencySnapshotEvents"), list
        ):
            base["DiagnosticData"]["LfpFrequencySnapshotEvents"] = list(
                base["DiagnosticData"]["LfpFrequencySnapshotEvents"]
            )
        else:
            base["DiagnosticData"]["LfpFrequencySnapshotEvents"] = []
        if isinstance(base["DiagnosticData"].get("EventLogs"), list):
            base["DiagnosticData"]["EventLogs"] = list(
                base["DiagnosticData"]["EventLogs"]
            )
        else:
            base["DiagnosticData"]["EventLogs"] = []

        for key in self._APPENDABLE_LIST_KEYS:
            if isinstance(base.get(key), list):
                base[key] = list(base[key])

        abnormal_end_files = []
        not_fully_read_files = []
        read_all_counts = defaultdict(int)
        session_dates_list = []
        dev_history_by_sn = {}
        for idx, d in enumerate(json_list):
            if not isinstance(d, dict):
                continue
            fn = (
                file_names[idx]
                if file_names and idx < len(file_names)
                else f"file_{idx + 1}"
            )
            s_dt = self._extract_effective_session_dt(d)
            if s_dt:
                session_dates_list.append(s_dt)
            if bool(d.get("AbnormalEnd", False)):
                abnormal_end_files.append(fn)
            if "FullyReadForSession" in d and not bool(
                d.get("FullyReadForSession", True)
            ):
                not_fully_read_files.append(fn)
            if "ReadAllStatus" in d and d.get("ReadAllStatus") is not None:
                st_val = (
                    str(d.get("ReadAllStatus"))
                    .rsplit(".", maxsplit=1)[-1]
                    .upper()
                )
                read_all_counts[st_val] += 1

            # Track per-IPG device history across uploaded JSON files
            dev_f = (
                (d.get("DeviceInformation") or {}).get("Final")
                if isinstance(d.get("DeviceInformation"), dict)
                else None
            )
            bat_f = (
                d.get("BatteryInformation")
                if isinstance(d.get("BatteryInformation"), dict)
                else {}
            )
            if isinstance(dev_f, dict) and dev_f:
                sn_v = self._clean_clinical_value(
                    dev_f.get("NeurostimulatorSerialNumber")
                )
                nm_v = self._clean_clinical_value(dev_f.get("Neurostimulator"))
                md_v = self._clean_clinical_value(
                    dev_f.get("NeurostimulatorModel")
                )
                imp_v = self._format_clean_date(
                    dev_f.get("ImplantDate"), include_time=False
                )
                loc_v = (
                    self.safe_split(
                        str(dev_f.get("NeurostimulatorLocation") or ""), ".", -1
                    )
                    .replace("_", " ")
                    .title()
                )
                dev_key = sn_v or f"{nm_v}|{md_v}|{imp_v}"
                if dev_key and dev_key != "||":
                    s_day = self._format_clean_date(s_dt, include_time=False)
                    entry = dev_history_by_sn.get(dev_key)
                    if entry is None:
                        entry = {
                            "device_key": dev_key,
                            "serial_number": sn_v,
                            "ipg_name": nm_v or "Percept™ IPG",
                            "ipg_model": md_v,
                            "ipg_location": loc_v
                            if loc_v.lower() != "unknown"
                            else "",
                            "implant_date": imp_v,
                            "first_date": s_day,
                            "last_date": s_day,
                            "n_files": 0,
                            "unique_days": set(),
                            "session_timestamps": set(),
                            "battery_pct": None,
                            "battery_months": None,
                            "battery_voltage": None,
                            "eri_date": "",
                            "battery_status": "",
                            "overdischarge_count": 0,
                            "_latest_dev_final": dict(dev_f),
                            "_latest_bat": dict(bat_f)
                            if isinstance(bat_f, dict)
                            else {},
                        }
                        dev_history_by_sn[dev_key] = entry
                    entry["n_files"] += 1
                    if s_day:
                        entry["unique_days"].add(s_day)
                        if (
                            not entry["first_date"]
                            or s_day < entry["first_date"]
                        ):
                            entry["first_date"] = s_day
                        if (
                            not entry["last_date"]
                            or s_day >= entry["last_date"]
                        ):
                            entry["last_date"] = s_day
                    if s_dt:
                        entry["session_timestamps"].add(s_dt)
                    if nm_v:
                        entry["ipg_name"] = nm_v
                    if md_v:
                        entry["ipg_model"] = md_v
                    if imp_v:
                        entry["implant_date"] = imp_v
                    if loc_v and loc_v.lower() != "unknown":
                        entry["ipg_location"] = loc_v
                    try:
                        od_v = dev_f.get("OverdischargeCount")
                        if od_v not in (None, "", "Unknown"):
                            entry["overdischarge_count"] = int(float(od_v))
                    except (TypeError, ValueError):
                        pass
                    if isinstance(bat_f, dict) and bat_f:
                        bp_v = bat_f.get("BatteryPercentage")
                        if isinstance(bp_v, (int, float)):
                            entry["battery_pct"] = float(bp_v)
                        bm_v = bat_f.get("EstimatedBatteryLifeMonths")
                        if isinstance(bm_v, (int, float)):
                            entry["battery_months"] = int(round(bm_v))
                        bv_v = bat_f.get("BatteryVoltage")
                        if isinstance(bv_v, (int, float)):
                            entry["battery_voltage"] = float(bv_v)
                        eri_v = self._format_clean_date(
                            bat_f.get("ERIDate"), include_time=False
                        )
                        if eri_v:
                            entry["eri_date"] = eri_v
                        bst_v = self.safe_split(
                            str(bat_f.get("BatteryStatus") or ""), ".", -1
                        ).upper()
                        if bst_v and bst_v != "UNKNOWN":
                            entry["battery_status"] = bst_v
                        entry["_latest_bat"] = dict(bat_f)
                    entry["_latest_dev_final"] = dict(dev_f)

        # Sort IPG devices chronologically by (implant_date or first_date,
        # last_date)
        sorted_dev_entries = sorted(
            dev_history_by_sn.values(),
            key=lambda e: (
                e.get("implant_date") or e.get("first_date") or "",
                e.get("last_date") or "",
            ),
        )
        serialized_dev_history = []
        for e in sorted_dev_entries:
            serialized_dev_history.append(
                {
                    "serial_number": e["serial_number"],
                    "ipg_name": e["ipg_name"],
                    "ipg_model": e["ipg_model"],
                    "ipg_location": e["ipg_location"],
                    "implant_date": e["implant_date"],
                    "first_date": e["first_date"],
                    "last_date": e["last_date"],
                    "n_files": e["n_files"],
                    "n_unique_days": len(e["unique_days"]),
                    "n_unique_exports": len(e["session_timestamps"]),
                    "battery_pct": e["battery_pct"],
                    "battery_months": e["battery_months"],
                    "battery_voltage": e["battery_voltage"],
                    "eri_date": e["eri_date"],
                    "battery_status": e["battery_status"],
                    "overdischarge_count": e["overdischarge_count"],
                }
            )

        base["_session_dates_list"] = session_dates_list
        base["_device_history"] = serialized_dev_history
        base["_session_flag_stats"] = {
            "total_files": len(json_list),
            "abnormal_end_files": abnormal_end_files,
            "not_fully_read_files": not_fully_read_files,
            "read_all_counts": dict(read_all_counts),
        }

        def _norm_trend_dt(raw_dt: Any) -> str:
            s_dt = str(raw_dt or "").strip()
            if not s_dt:
                return ""
            try:
                dt_obj = datetime.fromisoformat(s_dt.replace("Z", "+00:00"))
                if dt_obj.tzinfo is not None:
                    return dt_obj.astimezone(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                return dt_obj.strftime("%Y-%m-%dT%H:%M:%S")
            except (ValueError, TypeError):
                return s_dt

        for fi, other in enumerate(json_list[1:], start=1):
            if not isinstance(other, dict):
                continue
            other_fname = (
                file_names[fi]
                if file_names and fi < len(file_names)
                else f"file_{fi + 1}"
            )
            eff_other_dt = self._extract_effective_session_dt(other)
            if eff_other_dt:
                base["SessionDate"] = eff_other_dt
            elif other.get("SessionDate"):
                base["SessionDate"] = other["SessionDate"]
            if other.get("SessionEndDate"):
                base["SessionEndDate"] = other["SessionEndDate"]
            if (
                isinstance(other.get("Stimulation"), dict)
                and other["Stimulation"]
            ):
                base["Stimulation"] = dict(other["Stimulation"])
            # Propagate session-level recording status flags if any file had an
            # incomplete/abnormal end
            if bool(other.get("AbnormalEnd", False)):
                base["AbnormalEnd"] = True
            if "FullyReadForSession" in other and not bool(
                other.get("FullyReadForSession", True)
            ):
                base["FullyReadForSession"] = False
            if "ReadAllStatus" in other:
                ras_up = (
                    str(other.get("ReadAllStatus", "COMPLETED"))
                    .rsplit(".", maxsplit=1)[-1]
                    .upper()
                )
                if ras_up not in ("COMPLETED", "NOT_STARTED", "NONE", ""):
                    base["ReadAllStatus"] = other.get("ReadAllStatus")

            # --- Merge Metadata (PatientInformation, DeviceInformation,
            # BatteryInformation, LeadConfiguration, Groups) ---
            for top_scalar in (
                "ProgrammerTimezone",
                "ProgrammerUtcOffset",
                "ProgrammerLocale",
                "ProgrammerVersion",
                "DeviceName",
                "ProgrammerName",
            ):
                if other.get(top_scalar) and not base.get(top_scalar):
                    base[top_scalar] = other[top_scalar]

            other_pat = (
                (other.get("PatientInformation") or {}).get("Final")
                if isinstance(other.get("PatientInformation"), dict)
                else None
            )
            base_pat = (
                (base.get("PatientInformation") or {}).get("Final")
                if isinstance(base.get("PatientInformation"), dict)
                else None
            )
            if isinstance(other_pat, dict) and other_pat:
                if not isinstance(base_pat, dict) or not base_pat:
                    base["PatientInformation"] = dict(
                        other["PatientInformation"]
                    )
                else:
                    merged_pat = dict(base_pat)
                    for pk, pv in other_pat.items():
                        if pv not in (None, "", "Unknown") and merged_pat.get(
                            pk
                        ) in (None, "", "Unknown"):
                            merged_pat[pk] = pv
                    base["PatientInformation"] = dict(
                        base.get("PatientInformation", {})
                    )
                    base["PatientInformation"]["Final"] = merged_pat

            # For DeviceInformation & BatteryInformation: never
            # cross-contaminate across different IPG serial numbers
            other_dev = (
                (other.get("DeviceInformation") or {}).get("Final")
                if isinstance(other.get("DeviceInformation"), dict)
                else None
            )
            if isinstance(other_dev, dict) and other_dev:
                base_dev = (
                    (base.get("DeviceInformation") or {}).get("Final")
                    if isinstance(base.get("DeviceInformation"), dict)
                    else {}
                )
                base_sn = str(
                    (base_dev or {}).get("NeurostimulatorSerialNumber") or ""
                ).strip()
                other_sn = str(
                    other_dev.get("NeurostimulatorSerialNumber") or ""
                ).strip()
                if base_sn and other_sn and base_sn != other_sn:
                    base["DeviceInformation"] = dict(
                        other.get("DeviceInformation", {})
                    )
                    base["DeviceInformation"]["Final"] = dict(other_dev)
                    base["BatteryInformation"] = dict(
                        other.get("BatteryInformation") or {}
                    )
                else:
                    merged_dev = (
                        dict(base_dev) if isinstance(base_dev, dict) else {}
                    )
                    for dk, dv in other_dev.items():
                        if dv not in (None, "", "Unknown"):
                            merged_dev[dk] = dv
                    base["DeviceInformation"] = dict(
                        other.get("DeviceInformation", {})
                    )
                    base["DeviceInformation"]["Final"] = merged_dev
                    other_bat = other.get("BatteryInformation")
                    if isinstance(other_bat, dict) and other_bat:
                        base["BatteryInformation"] = dict(other_bat)

            other_lead = (
                (other.get("LeadConfiguration") or {}).get("Final")
                if isinstance(other.get("LeadConfiguration"), dict)
                else None
            )
            if isinstance(other_lead, (list, dict)) and other_lead:
                base["LeadConfiguration"] = dict(other["LeadConfiguration"])

            other_groups = (
                (other.get("Groups") or {}).get("Final")
                if isinstance(other.get("Groups"), dict)
                else None
            )
            if isinstance(other_groups, list) and other_groups:
                base["Groups"] = dict(other["Groups"])

            # --- LFP Trend Logs: dict-of-dict-of-dict keyed by hemisphere →
            # date → entries ---
            other_diag = (
                other.get("DiagnosticData", {})
                if isinstance(other.get("DiagnosticData"), dict)
                else {}
            )
            base_lfp = base["DiagnosticData"].get("LFPTrendLogs", {})
            other_lfp = other_diag.get("LFPTrendLogs", {})
            if isinstance(other_lfp, dict):
                for hemisphere, date_dict in other_lfp.items():
                    if not isinstance(date_dict, dict):
                        continue
                    if hemisphere not in base_lfp:
                        base_lfp[hemisphere] = {}
                    for date_key, entries in date_dict.items():
                        if date_key not in base_lfp[hemisphere]:
                            base_lfp[hemisphere][date_key] = (
                                list(entries)
                                if isinstance(entries, list)
                                else entries
                            )
                        elif isinstance(
                            base_lfp[hemisphere][date_key], list
                        ) and isinstance(entries, list):
                            # Intra-day merge: preserve existing epochs, append
                            # unseen UTC DateTime epochs (e.g. afternoon/evening
                            # bins captured in later interrogations), and record
                            # provenance on overlapping timestamps.
                            merged_day: list[Any] = list(
                                base_lfp[hemisphere][date_key]
                            )
                            by_norm_dt: dict[str, dict[str, Any]] = {}
                            for rec in merged_day:
                                if isinstance(rec, dict):
                                    ndt = _norm_trend_dt(rec.get("DateTime"))
                                    if ndt and ndt not in by_norm_dt:
                                        by_norm_dt[ndt] = rec

                            appended_new = False
                            for cand in entries:
                                if not isinstance(cand, dict):
                                    continue
                                ndt = _norm_trend_dt(cand.get("DateTime"))
                                if ndt and ndt in by_norm_dt:
                                    ex_rec = by_norm_dt[ndt]
                                    ex_files = list(
                                        ex_rec.get("_source_files", [])
                                    )
                                    for sf in cand.get(
                                        "_source_files", [other_fname]
                                    ):
                                        if sf and sf not in ex_files:
                                            ex_files.append(sf)
                                    ex_rec["_source_files"] = ex_files
                                    ex_sids = list(
                                        ex_rec.get("_source_session_ids", [])
                                    )
                                    for c_sid in cand.get(
                                        "_source_session_ids", []
                                    ):
                                        if c_sid and c_sid not in ex_sids:
                                            ex_sids.append(c_sid)
                                    ex_rec["_source_session_ids"] = ex_sids
                                else:
                                    new_rec = dict(cand)
                                    merged_day.append(new_rec)
                                    if ndt:
                                        by_norm_dt[ndt] = new_rec
                                    appended_new = True

                            if appended_new:
                                merged_day.sort(
                                    key=lambda r: (
                                        _norm_trend_dt(r.get("DateTime"))
                                        if isinstance(r, dict)
                                        else ""
                                    )
                                )
                            base_lfp[hemisphere][date_key] = merged_day
            base["DiagnosticData"]["LFPTrendLogs"] = base_lfp

            # --- LFP Frequency Snapshot Events ---
            base_snap = base["DiagnosticData"].get(
                "LfpFrequencySnapshotEvents", []
            )
            other_snap = other_diag.get("LfpFrequencySnapshotEvents", [])
            if isinstance(base_snap, list) and isinstance(other_snap, list):
                existing_snap_map = {
                    e.get("DateTime"): e
                    for e in base_snap
                    if isinstance(e, dict) and e.get("DateTime")
                }
                for ev in other_snap:
                    if not isinstance(ev, dict):
                        continue
                    dt = ev.get("DateTime")
                    if dt not in existing_snap_map:
                        base_snap.append(ev)
                        if dt:
                            existing_snap_map[dt] = ev
                    else:
                        ex_ev = existing_snap_map[dt]
                        ex_files = list(ex_ev.get("_source_files", []))
                        for sf in ev.get("_source_files", [other_fname]):
                            if sf not in ex_files:
                                ex_files.append(sf)
                        ex_ev["_source_files"] = ex_files
                base["DiagnosticData"]["LfpFrequencySnapshotEvents"] = base_snap

            # --- DiagnosticData.EventLogs ---
            base_elog = base["DiagnosticData"].get("EventLogs", [])
            other_elog = other_diag.get("EventLogs", [])
            if isinstance(base_elog, list) and isinstance(other_elog, list):
                existing_ts = {
                    (e.get("DateTime"), e.get("EventID"), e.get("EventName"))
                    for e in base_elog
                    if isinstance(e, dict) and e.get("DateTime")
                }
                for ev in other_elog:
                    if isinstance(ev, dict):
                        sig = (
                            (
                                ev.get("DateTime"),
                                ev.get("EventID"),
                                ev.get("EventName"),
                            )
                            if ev.get("DateTime")
                            else None
                        )
                        if sig is None or sig not in existing_ts:
                            base_elog.append(ev)
                            if sig:
                                existing_ts.add(sig)
                base["DiagnosticData"]["EventLogs"] = base_elog

            # --- Generic list-type modalities (never drop when absent in
            # json_list[0]) ---
            for key in self._APPENDABLE_LIST_KEYS:
                other_val = other.get(key)
                if not isinstance(other_val, list) or not other_val:
                    continue
                base_val = base.get(key)
                if not isinstance(base_val, list):
                    base_val = []
                    base[key] = base_val

                existing_map = {}
                for e in base_val:
                    if isinstance(e, dict):
                        dk = self._record_dedup_key(key, e)
                        if dk is not None:
                            existing_map[dk] = e

                for item in other_val:
                    if not isinstance(item, dict):
                        base_val.append(item)
                        continue
                    dk = self._record_dedup_key(key, item)
                    if dk is None or dk not in existing_map:
                        base_val.append(item)
                        if dk is not None:
                            existing_map[dk] = item
                    else:
                        ex_item = existing_map[dk]
                        ex_files = list(ex_item.get("_source_files", []))
                        for sf in item.get("_source_files", [other_fname]):
                            if sf not in ex_files:
                                ex_files.append(sf)
                        ex_item["_source_files"] = ex_files
                        ex_sids = list(ex_item.get("_source_session_ids", []))
                        for sid in item.get("_source_session_ids", []):
                            if sid and sid not in ex_sids:
                                ex_sids.append(sid)
                        ex_item["_source_session_ids"] = ex_sids
                base[key] = base_val

        # Ensure top-level DeviceInformation and BatteryInformation reflect the
        # chronologically newest IPG
        if sorted_dev_entries:
            newest_ipg = sorted_dev_entries[-1]
            base["DeviceInformation"] = dict(base["DeviceInformation"])
            base["DeviceInformation"]["Final"] = dict(
                newest_ipg["_latest_dev_final"]
            )
            base["BatteryInformation"] = dict(newest_ipg["_latest_bat"])

        return base

    def _compute_modality_file_summary(
        self, json_list: list, file_names: list
    ) -> list:
        """
        Compute per-modality file counts, merged record counts, and contributing
        filenames
        across all uploaded JSON files.
        """
        total_files = len(json_list) if json_list else 1
        summary_rows = []
        for field_name, field_path in self.FIELDS_TO_CHECK.items():
            if field_name == "Groups":
                continue
            mod_fnames = []
            for idx, d in enumerate(json_list or []):
                fname = (
                    file_names[idx]
                    if file_names and idx < len(file_names)
                    else f"file_{idx + 1}"
                )
                val = self.get_nested_field(d, field_path)
                has_data = False
                if field_path == "DiagnosticData.LFPTrendLogs" and isinstance(
                    val, dict
                ):
                    n_pts = sum(
                        len(pts)
                        for h in val.values()
                        if isinstance(h, dict)
                        for pts in h.values()
                        if isinstance(pts, list)
                    )
                    has_data = n_pts > 0
                elif isinstance(val, (list, dict)):
                    has_data = len(val) > 0
                if has_data:
                    mod_fnames.append(fname)

            merged_val = self.get_nested_field(self._json_data, field_path)
            n_records_primary = 0
            merged_desc = "0"
            if field_path == "DiagnosticData.LFPTrendLogs" and isinstance(
                merged_val, dict
            ):
                dates_set = set()
                n_pts = 0
                for h in merged_val.values():
                    if isinstance(h, dict):
                        for dt_k, pts in h.items():
                            if isinstance(pts, list) and pts:
                                dates_set.add(dt_k)
                                n_pts += len(pts)
                n_records_primary = len(dates_set)
                merged_desc = (
                    f"{len(dates_set)} date block(s) ({n_pts:,} pts)"
                    if n_pts > 0
                    else "0"
                )
            elif field_path in (
                "BrainSenseTimeDomain",
                "IndefiniteStreaming",
                "LfpMontageTimeDomain",
                "CalibrationTests",
            ):
                if isinstance(merged_val, list) and merged_val:
                    n_ch = len(merged_val)
                    n_sess = (
                        len(
                            {
                                r.get("FirstPacketDateTime")
                                for r in merged_val
                                if isinstance(r, dict)
                                and r.get("FirstPacketDateTime")
                            }
                        )
                        or n_ch
                    )
                    n_records_primary = n_sess
                    merged_desc = f"{n_sess} recording(s) ({n_ch} ch-traces)"
            elif field_path == "BrainSenseLfp":
                if isinstance(merged_val, list) and merged_val:
                    n_records_primary = len(merged_val)
                    merged_desc = f"{len(merged_val)} recording(s)"
            elif field_path == "DiagnosticData.LfpFrequencySnapshotEvents":
                if isinstance(merged_val, list) and merged_val:
                    n_with_fft = sum(
                        1
                        for e in merged_val
                        if isinstance(e, dict)
                        and e.get("LfpFrequencySnapshotEvents")
                    )
                    n_records_primary = len(merged_val)
                    merged_desc = (
                        f"{len(merged_val)} event(s) ({n_with_fft} with FFT)"
                    )
            elif field_path == "GroupHistory":
                if isinstance(merged_val, list) and merged_val:
                    n_sess = len(
                        {
                            r.get("SessionDate")
                            for r in merged_val
                            if isinstance(r, dict) and r.get("SessionDate")
                        }
                    ) or len(merged_val)
                    n_records_primary = n_sess
                    merged_desc = f"{n_sess} session(s)"
            elif field_path == "Impedance":
                if isinstance(merged_val, list) and merged_val:
                    n_records_primary = len(merged_val)
                    merged_desc = f"{len(merged_val)} test(s)"
            elif isinstance(merged_val, list) and merged_val:
                n_records_primary = len(merged_val)
                merged_desc = f"{len(merged_val)} item(s)"

            n_mod_files = len(mod_fnames)
            is_found = (n_mod_files > 0) or (n_records_primary > 0)
            if len(mod_fnames) <= 3:
                src_preview = ", ".join(mod_fnames) if mod_fnames else "—"
            else:
                src_preview = (
                    ", ".join(mod_fnames[:3])
                    + f" (+{len(mod_fnames) - 3} more)"
                )

            summary_rows.append(
                {
                    "Modality": field_name,
                    "Status": "Found" if is_found else "Missing",
                    "Files": f"{n_mod_files} / {total_files}",
                    "n_files": n_mod_files,
                    "total_files": total_files,
                    "Merged Records": merged_desc,
                    "n_records": n_records_primary,
                    "Source Files": src_preview,
                    "source_file_list": mod_fnames,
                }
            )
        return summary_rows

    def get_patient_info(self):
        """Extract patient demographic metadata from Final JSON node."""
        pat_info = (
            self._json_data.get("PatientInformation", {}).get("Final", {})
            if isinstance(self._json_data, dict)
            else {}
        )
        if not pat_info:
            self._patient_info = {
                "First Name": "Unknown",
                "Last Name": "Unknown",
                "Gender": "Unknown",
                "Birthday": "Unknown",
                "Diagnosis": "Unknown",
                "Patient ID": "Unknown",
                "Clinician Notes": "Unknown",
            }
            return
        self._patient_info = {
            "First Name": pat_info.get("PatientFirstName", "Unknown"),
            "Last Name": pat_info.get("PatientLastName", "Unknown"),
            "Gender": self.safe_split(
                pat_info.get("PatientGender", "Unknown"), ".", -1
            ),
            "Birthday": pat_info.get("PatientDateOfBirth", "Unknown"),
            "Diagnosis": self.safe_split(
                pat_info.get("Diagnosis", "Unknown"), ".", 1
            )
            if "." in pat_info.get("Diagnosis", "Unknown")
            else pat_info.get("Diagnosis", "Unknown"),
            "Patient ID": pat_info.get("PatientId", "Unknown")
            if pat_info.get("PatientId", "Unknown") != ""
            else "undefined",
            "Clinician Notes": pat_info.get("ClinicianNotes", "Unknown")
            if pat_info.get("ClinicianNotes", "Unknown") != ""
            else "undefined",
        }

    def get_device_info(self):
        """Extract programmer and IPG device metadata from JSON."""
        self._dev_info["Programmer Time Zone"] = self._json_data.get(
            "ProgrammerTimezone", "Unknown"
        )
        self._dev_info["Programmer UTC Offset"] = self._json_data.get(
            "ProgrammerUtcOffset", "Unknown"
        )
        self._dev_info["Programmer Locale"] = (
            self._json_data.get("ProgrammerLocale")
            or self._json_data.get("DeviceName")
            or "Unknown"
        )
        self._dev_info["Programmer Version"] = (
            self._json_data.get("ProgrammerVersion")
            or self._json_data.get("ProgrammerName")
            or "Unknown"
        )

        tmp_dev_info = self._json_data.get("DeviceInformation", {}).get(
            "Final", {}
        )
        self._dev_info["Neurostimulator"] = tmp_dev_info.get(
            "Neurostimulator", "Unknown"
        )
        self._dev_info["Neurostimulator Model"] = tmp_dev_info.get(
            "NeurostimulatorModel", "Unknown"
        )
        self._dev_info["Neurostimulator Serial Number"] = tmp_dev_info.get(
            "NeurostimulatorSerialNumber", "Unknown"
        )
        self._dev_info["Neurostimulator Location"] = self.safe_split(
            tmp_dev_info.get("NeurostimulatorLocation", "Unknown"), ".", -1
        ).replace("_", " ")
        self._dev_info["Implant Date"] = tmp_dev_info.get(
            "ImplantDate", "Unknown"
        )
        self._dev_info["Device Date Time"] = tmp_dev_info.get(
            "DeviceDateTime", "Unknown"
        )
        self._dev_info["Overdischarge Count"] = tmp_dev_info.get(
            "OverdischargeCount", "Unknown"
        )
        self._dev_info["Device Name"] = (
            tmp_dev_info.get("DeviceName", "Unknown")
            if tmp_dev_info.get("DeviceName", "Unknown") != ""
            else "undefined"
        )

        tmp_battery_info = self._json_data.get("BatteryInformation", {})
        self._akku_info["Battery Percentage"] = tmp_battery_info.get(
            "BatteryPercentage", "Unknown"
        )
        self._akku_info["Estimated Battery Life Months"] = tmp_battery_info.get(
            "EstimatedBatteryLifeMonths", "Unknown"
        )
        self._akku_info["Battery Voltage"] = tmp_battery_info.get(
            "BatteryVoltage", "Unknown"
        )
        self._akku_info["ERI Date"] = tmp_battery_info.get("ERIDate", "Unknown")
        self._akku_info["Battery Status"] = self.safe_split(
            tmp_battery_info.get("BatteryStatus", "Unknown"), ".", -1
        )

        # Robustly handle LeadConfiguration as a list of dicts (for left/right
        # hemispheres)
        tmp_lead_info = self._json_data.get("LeadConfiguration", {}).get(
            "Final", []
        )
        self._lead_config_info = {}

        if isinstance(tmp_lead_info, dict):
            # If it's a single dict, wrap in a list for uniformity
            tmp_lead_info = [tmp_lead_info]

        for lead in tmp_lead_info:
            hemi = self.safe_split(lead.get("Hemisphere", "Unknown"), ".", -1)
            hemi_key = None
            if hemi.lower() == "left":
                hemi_key = "Left hemisphere"
            elif hemi.lower() == "right":
                hemi_key = "Right hemisphere"
            else:
                hemi_key = hemi.capitalize()

            lead_info = {
                "Model": self.safe_split(lead.get("Model", "Unknown"), ".", -1)
                or "Unknown",
                "Lead Location": (
                    self.safe_split(
                        lead.get("LeadLocation", "Unknown"), ".", -1
                    )
                    or "Unknown"
                ).upper(),
                "Electrode Number": DataProcessor.transform_channel(
                    self.safe_split(
                        lead.get("ElectrodeNumber", "Unknown"), ".", -1
                    )
                    or "Unknown"
                )
                or "Unknown",
                "Tip Offset": DataProcessor.transform_channel(
                    self.safe_split(lead.get("TipOffset", "Unknown"), ".", -1)
                    or "Unknown"
                )
                or "Unknown",
                "Orientation In Degrees": lead.get(
                    "OrientationInDegrees", "Unknown"
                )
                or "Unknown",
            }

            self._lead_config_info[hemi_key] = lead_info

        self.get_clinical_sidebar_summary()

    @staticmethod
    def _clean_clinical_value(val) -> str:
        """Return empty string if val is None, empty, or 'Unknown'."""
        if val is None:
            return ""
        s = str(val).strip()
        if s.lower() in ("", "unknown", "undefined", "none", "null", "n/a"):
            return ""
        return s

    @classmethod
    def _format_diagnosis_label(cls, raw_diag) -> str:
        s = cls._clean_clinical_value(raw_diag)
        if not s:
            return ""
        if "." in s:
            s = s.rsplit(".", maxsplit=1)[-1].strip()
        diag_map = {
            "parkinsonsdisease": "Parkinson's Disease",
            "parkinsondisease": "Parkinson's Disease",
            "parkinsons": "Parkinson's Disease",
            "essentialtremor": "Essential Tremor",
            "dystonia": "Dystonia",
            "primarydystonia": "Primary Dystonia",
            "epilepsy": "Epilepsy",
            "obsessivecompulsivedisorder": "OCD",
            "ocd": "OCD",
        }
        key_low = re.sub(r"[^a-z0-9]", "", s.lower())
        if key_low in diag_map:
            return diag_map[key_low]
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).replace("_", " ").strip()

    @classmethod
    def _format_clean_date(cls, raw_dt, include_time: bool = False) -> str:
        s = cls._clean_clinical_value(raw_dt)
        if not s:
            return ""
        s_clean = s.replace(".000Z", "").replace("Z", "").strip()
        if "T" in s_clean:
            d_part, t_part = s_clean.split("T", 1)
            if include_time and t_part and not t_part.startswith("00:00:00"):
                return f"{d_part} {t_part[:5]}"
            return d_part
        return s_clean[:16] if include_time else s_clean[:10]

    @staticmethod
    def _format_electrode_circuit_clean(elec_list) -> str:
        """Format Medtronic ElectrodeState list into clean clinical circuit
        notation (e.g. '2a·2b⁻ → Case⁺').
        """
        if not isinstance(elec_list, list):
            return ""
        caths, anodes, case_pos = [], [], False
        for el in elec_list:
            if not isinstance(el, dict):
                continue
            st_e = str(
                el.get("ElectrodeStateResult") or el.get("ElectrodeState") or ""
            )
            raw_nm = str(el.get("Electrode", "")).rsplit(".", maxsplit=1)[-1]
            nm_e = re.sub(
                r"^(?:Sensight|SenSight|Electrode|Lead1|Lead2)_",
                "",
                raw_nm,
                flags=re.IGNORECASE,
            ).strip()
            if (
                nm_e
                and nm_e[-1].upper() in ("A", "B", "C")
                and len(nm_e) >= 2
                and nm_e[:-1].isdigit()
            ):
                nm_e = f"{nm_e[:-1]}{nm_e[-1].lower()}"
            if "NEGATIVE" in st_e.upper() and nm_e and nm_e.upper() != "CASE":
                caths.append(nm_e)
            elif "POSITIVE" in st_e.upper():
                if "CASE" in nm_e.upper():
                    case_pos = True
                elif nm_e:
                    anodes.append(nm_e)
        if not caths:
            return ""
        ret_s = (
            "+".join(anodes) + ("+Case" if case_pos else "")
            if anodes
            else ("Case" if case_pos else "?")
        )
        return f"{'·'.join(caths)}⁻ → {ret_s}⁺"

    def get_clinical_sidebar_summary(self) -> dict:
        """
        Synthesize clinician-oriented daily clinic summary for the sidebar:
          1. Patient identity, human-readable diagnosis, age at session, and
             session/multi-visit span
          2. Active DBS Therapy (Stim ON/OFF, Active Group, L/R mA/µs/Hz,
             contact circuit, Initial->Final ΔmA,
             BrainSense FOI & adaptive threshold window) + all configured groups
             (A-D)
          3. Implant hardware (IPG model, pocket, SN, implant duration), battery
             health, and impedance safety check
        """
        raw = self._json_data if isinstance(self._json_data, dict) else {}
        pat = self._patient_info if isinstance(self._patient_info, dict) else {}
        dev = self._dev_info if isinstance(self._dev_info, dict) else {}
        akku = self._akku_info if isinstance(self._akku_info, dict) else {}
        leads = (
            self._lead_config_info
            if isinstance(self._lead_config_info, dict)
            else {}
        )

        # 1. Patient Identity & Demographics
        first_nm = self._clean_clinical_value(pat.get("First Name"))
        last_nm = self._clean_clinical_value(pat.get("Last Name"))
        full_name = f"{first_nm} {last_nm}".strip() or "Anonymized Patient"
        pat_id = self._clean_clinical_value(pat.get("Patient ID"))
        gender_raw = self._clean_clinical_value(pat.get("Gender"))
        gender_str = gender_raw.capitalize() if gender_raw else ""
        dob_str = self._format_clean_date(
            pat.get("Birthday"), include_time=False
        )
        diag_str = self._format_diagnosis_label(pat.get("Diagnosis"))
        notes_str = self._clean_clinical_value(pat.get("Clinician Notes"))

        # Session date & multi-file / export / calendar-day scope
        sess_raw = self._extract_effective_session_dt(raw) or (
            self._clean_clinical_value(raw.get("SessionDate"))
            or self._clean_clinical_value(dev.get("Device Date Time"))
        )
        sess_dt_str = self._format_clean_date(sess_raw, include_time=True)
        sess_date_only = self._format_clean_date(sess_raw, include_time=False)

        raw_sess_list = [
            str(s).strip()
            for s in (raw.get("_session_dates_list") or [])
            if str(s).strip()
        ]
        sess_dates_list = [
            self._format_clean_date(d, include_time=False)
            for d in raw_sess_list
            if self._format_clean_date(d, include_time=False)
        ]
        n_loaded_files = max(
            len(getattr(self, "_loaded_file_names", []) or []),
            len(raw_sess_list),
            1,
        )
        n_unique_exports = (
            max(len(set(raw_sess_list)), 1) if raw_sess_list else n_loaded_files
        )
        unique_days_sorted = (
            sorted(set(sess_dates_list))
            if sess_dates_list
            else ([sess_date_only] if sess_date_only else [])
        )
        n_unique_days = max(len(unique_days_sorted), 1)
        n_visits_count = n_loaded_files

        if n_loaded_files >= 2 and unique_days_sorted:
            date_range_short = (
                f"{unique_days_sorted[0]} → {unique_days_sorted[-1]}"
                if unique_days_sorted[0] != unique_days_sorted[-1]
                else unique_days_sorted[0]
            )
            visit_span_str = (
                f"{n_loaded_files} Files · {n_unique_days} Days "
                f"({date_range_short})"
            )
            ref_date_str = unique_days_sorted[-1]
        elif n_loaded_files >= 2:
            date_range_short = sess_date_only or f"{n_loaded_files} Files"
            visit_span_str = f"{n_loaded_files} Files" + (
                f" (Latest: {sess_date_only})" if sess_date_only else ""
            )
            ref_date_str = sess_date_only
        else:
            date_range_short = sess_dt_str or "Single Session"
            visit_span_str = sess_dt_str or "Single Session"
            ref_date_str = sess_date_only

        # Age at session & Implant duration
        age_str = ""
        if dob_str and len(dob_str) >= 10:
            try:
                dob_dt = datetime.strptime(dob_str[:10], "%Y-%m-%d")
                ref_dt = (
                    datetime.strptime(ref_date_str[:10], "%Y-%m-%d")
                    if (ref_date_str and len(ref_date_str) >= 10)
                    else datetime.now()
                )
                age_yrs = (ref_dt - dob_dt).days / 365.2425
                if 1.0 <= age_yrs <= 115.0:
                    age_str = f"{int(age_yrs)} yrs"
            except (TypeError, ValueError, OverflowError):
                pass

        implant_raw = self._clean_clinical_value(dev.get("Implant Date"))
        implant_date_str = self._format_clean_date(
            implant_raw, include_time=False
        )
        implant_duration_str = ""
        if implant_date_str and len(implant_date_str) >= 10:
            try:
                imp_dt = datetime.strptime(implant_date_str[:10], "%Y-%m-%d")
                ref_dt = (
                    datetime.strptime(ref_date_str[:10], "%Y-%m-%d")
                    if (ref_date_str and len(ref_date_str) >= 10)
                    else datetime.now()
                )
                diff_days = (ref_dt - imp_dt).days
                if diff_days >= 0:
                    if diff_days < 365:
                        implant_duration_str = (
                            f"{diff_days / 30.4375:.1f} mos post-op"
                        )
                    else:
                        implant_duration_str = (
                            f"{diff_days / 365.2425:.1f} yrs post-op"
                        )
            except (TypeError, ValueError, OverflowError):
                pass

        # Target & Lead summary (canonical Medtronic Percept lead & target
        # catalog from core.config)
        lead_targets = []
        lead_models = []
        clean_leads = {}
        for h_key, l_dict in leads.items():
            if not isinstance(l_dict, dict):
                continue
            m_raw = self._clean_clinical_value(l_dict.get("Model"))
            lead_spec = resolve_lead_spec(m_raw) if m_raw else None
            if lead_spec is not None:
                m_disp = lead_spec.display_name
                m_spacing = lead_spec.spacing_badge
            else:
                m_disp = (
                    m_raw.rsplit(".", maxsplit=1)[-1].replace("LEAD_", "")
                    if m_raw
                    else ""
                )
                m_spacing = ""
            loc_raw = self._clean_clinical_value(l_dict.get("Lead Location"))
            loc_disp = format_dbs_target(loc_raw) if loc_raw else ""
            el_num = self._clean_clinical_value(l_dict.get("Electrode Number"))
            tip_off = self._clean_clinical_value(l_dict.get("Tip Offset"))
            orient = self._clean_clinical_value(
                l_dict.get("Orientation In Degrees")
            )
            if loc_disp:
                lead_targets.append(loc_disp)
            if m_disp:
                lead_models.append(m_disp)
            clean_leads[h_key] = {
                "code": lead_spec.code if lead_spec is not None else "",
                "model": m_disp or "—",
                "spacing": m_spacing,
                "contact_length_mm": lead_spec.contact_length_mm
                if lead_spec is not None
                else None,
                "edge_spacing_mm": lead_spec.edge_spacing_mm
                if lead_spec is not None
                else None,
                "center_pitch_mm": lead_spec.center_pitch_mm
                if lead_spec is not None
                else None,
                "active_span_mm": lead_spec.active_span_mm
                if lead_spec is not None
                else None,
                "is_directional": lead_spec.is_directional
                if lead_spec is not None
                else None,
                "percept_rc_compatible": lead_spec.percept_rc_compatible
                if lead_spec is not None
                else True,
                "target": loc_disp or "—",
                "contacts": el_num or "—",
                "tip_offset": tip_off,
                "orientation": f"{orient}°" if orient else "",
            }

        uniq_targets = list(dict.fromkeys(lead_targets))
        uniq_models = list(dict.fromkeys(lead_models))
        if len(lead_targets) == 2 and len(uniq_targets) == 1:
            target_badge = f"Bilateral {uniq_targets[0]}"
        elif uniq_targets:
            target_badge = " / ".join(uniq_targets)
        else:
            target_badge = ""
        lead_model_badge = (
            uniq_models[0]
            if len(uniq_models) == 1
            else (" / ".join(uniq_models) if uniq_models else "")
        )

        # 2. Stimulation Status & Therapy Groups (Final vs Initial)
        stim_obj = (
            raw.get("Stimulation", {})
            if isinstance(raw.get("Stimulation"), dict)
            else {}
        )
        init_stim = (
            str(stim_obj.get("InitialStimStatus", ""))
            .rsplit(".", maxsplit=1)[-1]
            .upper()
        )
        final_stim = (
            str(stim_obj.get("FinalStimStatus", ""))
            .rsplit(".", maxsplit=1)[-1]
            .upper()
        )
        stim_status = final_stim or init_stim or ""
        stim_changed = bool(
            init_stim and final_stim and init_stim != final_stim
        )

        def _parse_group_list(grp_list: list) -> list:
            parsed = []
            if not isinstance(grp_list, list):
                return parsed
            for g in grp_list:
                if not isinstance(g, dict):
                    continue
                gid_raw = str(g.get("GroupId") or "")
                gid_short = (
                    gid_raw.rsplit(".", maxsplit=1)[-1]
                    .replace("GROUP_", "")
                    .strip()
                    or "?"
                )
                gname = self._clean_clinical_value(g.get("GroupName"))
                is_act = bool(g.get("ActiveGroup") or g.get("Active"))
                ps = (
                    g.get("ProgramSettings", {})
                    if isinstance(g.get("ProgramSettings"), dict)
                    else {}
                )
                grp_rate = ps.get("RateInHertz")
                hemis_data = {}
                for h_lbl, h_json_k in (
                    ("Left", "LeftHemisphere"),
                    ("Right", "RightHemisphere"),
                ):
                    h_prog_list = (
                        (ps.get(h_json_k) or {}).get("Programs", [])
                        if isinstance(ps.get(h_json_k), dict)
                        else []
                    )
                    if (
                        isinstance(h_prog_list, list)
                        and h_prog_list
                        and isinstance(h_prog_list[0], dict)
                    ):
                        p0 = h_prog_list[0]
                        amp = p0.get("AmplitudeInMilliAmps")
                        pw = (
                            p0.get("PulseWidthInMicroSecond")
                            if p0.get("PulseWidthInMicroSecond") is not None
                            else p0.get("PulseWidthInMicroSeconds")
                        )
                        rt = p0.get("RateInHertz") or grp_rate
                        circ = self._format_electrode_circuit_clean(
                            p0.get("ElectrodeState")
                        )
                        lo_lim = p0.get("LowerLimitInMilliAmps")
                        up_lim = p0.get("UpperLimitInMilliAmps")
                        lim_s = (
                            f"{lo_lim}–{up_lim} mA"
                            if (lo_lim is not None and up_lim is not None)
                            else ""
                        )
                        hemis_data[h_lbl] = {
                            "amp_ma": float(amp)
                            if isinstance(amp, (int, float))
                            else None,
                            "pw_us": pw,
                            "rate_hz": rt,
                            "circuit": circ,
                            "limits": lim_s,
                            "sensing": None,
                        }
                for sc in ps.get("SensingChannel") or []:
                    if not isinstance(sc, dict):
                        continue
                    h_loc = str(sc.get("HemisphereLocation", "")).upper()
                    h_lbl = (
                        "Left"
                        if "LEFT" in h_loc
                        else ("Right" if "RIGHT" in h_loc else "")
                    )
                    if not h_lbl:
                        continue
                    if h_lbl not in hemis_data:
                        amp = sc.get("SuspendAmplitudeInMilliAmps")
                        pw = (
                            sc.get("PulseWidthInMicroSecond")
                            if sc.get("PulseWidthInMicroSecond") is not None
                            else sc.get("PulseWidthInMicroSeconds")
                        )
                        rt = sc.get("RateInHertz") or grp_rate
                        circ = self._format_electrode_circuit_clean(
                            sc.get("ElectrodeState")
                        )
                        hemis_data[h_lbl] = {
                            "amp_ma": float(amp)
                            if isinstance(amp, (int, float))
                            else None,
                            "pw_us": pw,
                            "rate_hz": rt,
                            "circuit": circ,
                            "limits": "",
                            "sensing": None,
                        }
                    ch_s = DataProcessor.transform_channel(
                        str(sc.get("Channel", "")).rsplit(".", maxsplit=1)[-1]
                    ).replace("-and-", "-")
                    bs_st = (
                        str(sc.get("BrainSensingStatus", ""))
                        .rsplit(".", maxsplit=1)[-1]
                        .upper()
                    )
                    ad_st = (
                        str(sc.get("AdaptiveTherapyStatus", ""))
                        .rsplit(".", maxsplit=1)[-1]
                        .upper()
                    )
                    ss = (
                        sc.get("SensingSetup", {})
                        if isinstance(sc.get("SensingSetup"), dict)
                        else {}
                    )
                    foi = ss.get("FrequencyInHertz")
                    lo_th = sc.get("LowerLfpThreshold")
                    up_th = sc.get("UpperLfpThreshold")
                    hemis_data[h_lbl]["sensing"] = {
                        "channel": ch_s,
                        "brain_sensing_status": bs_st,
                        "adaptive_status": ad_st,
                        "foi_hz": float(foi)
                        if isinstance(foi, (int, float))
                        else None,
                        "lower_thr": lo_th,
                        "upper_thr": up_th,
                    }
                parsed.append(
                    {
                        "group_id": gid_short,
                        "group_name": gname,
                        "active": is_act,
                        "rate_hz": grp_rate,
                        "hemispheres": hemis_data,
                    }
                )
            return parsed

        groups_obj = (
            raw.get("Groups", {}) if isinstance(raw.get("Groups"), dict) else {}
        )
        init_groups = _parse_group_list(groups_obj.get("Initial") or [])
        final_groups = _parse_group_list(groups_obj.get("Final") or [])
        if not final_groups and init_groups:
            final_groups = init_groups
        if not final_groups:
            gh = raw.get("GroupHistory", [])
            if isinstance(gh, list) and gh and isinstance(gh[-1], dict):
                final_groups = _parse_group_list(gh[-1].get("Groups") or [])

        active_final_grp = next(
            (g for g in final_groups if g.get("active")),
            final_groups[0] if final_groups else None,
        )
        active_init_grp = next(
            (g for g in init_groups if g.get("active")),
            init_groups[0] if init_groups else None,
        )

        # Attach Initial -> Final amplitude deltas onto active_final_grp
        if active_final_grp and active_init_grp:
            for h_lbl in ("Left", "Right"):
                fh = active_final_grp["hemispheres"].get(h_lbl)
                ih = active_init_grp["hemispheres"].get(h_lbl)
                if (
                    fh
                    and ih
                    and fh.get("amp_ma") is not None
                    and ih.get("amp_ma") is not None
                ):
                    d_ma = round(float(fh["amp_ma"]) - float(ih["amp_ma"]), 2)
                    fh["initial_amp_ma"] = float(ih["amp_ma"])
                    fh["delta_amp_ma"] = d_ma

        if not stim_status and active_final_grp:
            has_any_amp = any(
                (h_d.get("amp_ma") or 0) > 0
                for h_d in active_final_grp.get("hemispheres", {}).values()
            )
            stim_status = "ON" if has_any_amp else "OFF"

        # Find any other group with sensing configured if active group has no
        # sensing
        other_sensing_groups = []
        for g in final_groups:
            if active_final_grp and g.get("group_id") == active_final_grp.get(
                "group_id"
            ):
                continue
            for h_lbl, h_d in g.get("hemispheres", {}).items():
                s_info = h_d.get("sensing")
                if isinstance(s_info, dict) and (
                    s_info.get("foi_hz") is not None or s_info.get("channel")
                ):
                    foi_part = (
                        f" @ {s_info['foi_hz']:.2f} Hz"
                        if s_info.get("foi_hz") is not None
                        else ""
                    )
                    thr_part = (
                        f" [{s_info['lower_thr']}–{s_info['upper_thr']}]"
                        if (
                            s_info.get("lower_thr") is not None
                            and s_info.get("upper_thr") is not None
                        )
                        else ""
                    )
                    other_sensing_groups.append(
                        f"Group {g['group_id']} ({h_lbl[0]} "
                        f"{s_info.get('channel', '')}{foi_part}{thr_part})"
                    )

        # 3. Hardware, Battery, Multi-IPG Device History & Impedance Quick-Check
        ipg_name = (
            self._clean_clinical_value(dev.get("Neurostimulator"))
            or "Percept™ IPG"
        )
        ipg_model = self._clean_clinical_value(dev.get("Neurostimulator Model"))
        ipg_sn = self._clean_clinical_value(
            dev.get("Neurostimulator Serial Number")
        )
        ipg_loc_raw = self._clean_clinical_value(
            dev.get("Neurostimulator Location")
        )
        ipg_loc = ipg_loc_raw.title() if ipg_loc_raw else ""
        overdischarge_raw = self._clean_clinical_value(
            dev.get("Overdischarge Count")
        )
        try:
            overdischarge_int = (
                int(float(overdischarge_raw)) if overdischarge_raw else 0
            )
        except (TypeError, ValueError, OverflowError):
            overdischarge_int = 0

        batt_pct_raw = akku.get("Battery Percentage")
        try:
            batt_pct = (
                float(batt_pct_raw)
                if batt_pct_raw not in (None, "Unknown", "")
                else None
            )
        except (TypeError, ValueError, OverflowError):
            batt_pct = None
        batt_months_raw = akku.get("Estimated Battery Life Months")
        try:
            batt_months = (
                int(float(batt_months_raw))
                if batt_months_raw not in (None, "Unknown", "")
                else None
            )
        except (TypeError, ValueError, OverflowError):
            batt_months = None
        batt_volt_raw = akku.get("Battery Voltage")
        try:
            batt_voltage = (
                float(batt_volt_raw)
                if batt_volt_raw not in (None, "Unknown", "")
                else None
            )
        except (TypeError, ValueError, OverflowError):
            batt_voltage = None
        eri_date_str = self._format_clean_date(
            akku.get("ERI Date"), include_time=False
        )
        batt_status = self._clean_clinical_value(
            akku.get("Battery Status")
        ) or (
            "OK"
            if (batt_pct and batt_pct >= 20)
            or (batt_voltage and batt_voltage >= 2.6)
            else ""
        )

        dev_history_list = list(raw.get("_device_history") or [])
        if not dev_history_list and (ipg_sn or ipg_model or ipg_name):
            dev_history_list = [
                {
                    "serial_number": ipg_sn,
                    "ipg_name": ipg_name,
                    "ipg_model": ipg_model,
                    "ipg_location": ipg_loc,
                    "implant_date": implant_date_str,
                    "first_date": unique_days_sorted[0]
                    if unique_days_sorted
                    else sess_date_only,
                    "last_date": unique_days_sorted[-1]
                    if unique_days_sorted
                    else sess_date_only,
                    "n_files": n_loaded_files,
                    "n_unique_days": n_unique_days,
                    "n_unique_exports": n_unique_exports,
                    "battery_pct": batt_pct,
                    "battery_months": batt_months,
                    "battery_voltage": batt_voltage,
                    "eri_date": eri_date_str,
                    "battery_status": batt_status,
                    "overdischarge_count": overdischarge_int,
                }
            ]
        current_device_info = dev_history_list[-1] if dev_history_list else None
        previous_devices_info = (
            list(reversed(dev_history_list[:-1]))
            if len(dev_history_list) > 1
            else []
        )

        # Impedance quick-check from latest session in raw["Impedance"]
        imp_list = raw.get("Impedance", [])
        imp_summary = {
            "available": False,
            "status": "",
            "min_mono_ohm": None,
            "max_mono_ohm": None,
            "flagged_contacts": [],
            "n_visits": len(imp_list) if isinstance(imp_list, list) else 0,
        }
        if isinstance(imp_list, list) and imp_list:
            latest_imp = imp_list[-1] if isinstance(imp_list[-1], dict) else {}
            imp_st = (
                str(latest_imp.get("ImpedanceStatus", ""))
                .rsplit(".", maxsplit=1)[-1]
                .upper()
                or "OK"
            )
            mono_vals = []
            flagged = []
            for h_entry in latest_imp.get("Hemisphere") or []:
                if not isinstance(h_entry, dict):
                    continue
                h_nm = (
                    str(h_entry.get("Hemisphere", ""))
                    .rsplit(".", maxsplit=1)[-1]
                    .capitalize()
                )
                s_imp = (
                    h_entry.get("SessionImpedance", {})
                    if isinstance(h_entry.get("SessionImpedance"), dict)
                    else {}
                )
                for m_item in s_imp.get("Monopolar") or []:
                    if not isinstance(m_item, dict):
                        continue
                    rv = m_item.get("ResultValue")
                    if isinstance(rv, (int, float)):
                        mono_vals.append(float(rv))
                        if rv > 4000 or rv < 250:
                            e2_raw = str(m_item.get("Electrode2", "")).rsplit(
                                ".", maxsplit=1
                            )[-1]
                            c_lbl = re.sub(
                                r"^(?:Sensight|SenSight|Electrode|Lead1|"
                                r"Lead2)_",
                                "",
                                e2_raw,
                                flags=re.IGNORECASE,
                            )
                            flagged.append(f"{h_nm[0]}:{c_lbl} ({int(rv):,} Ω)")
            imp_summary["available"] = True
            imp_summary["status"] = (
                "ALERT" if (flagged or imp_st not in ("OK", "")) else "OK"
            )
            imp_summary["raw_status"] = imp_st
            imp_summary["min_mono_ohm"] = (
                int(min(mono_vals)) if mono_vals else None
            )
            imp_summary["max_mono_ohm"] = (
                int(max(mono_vals)) if mono_vals else None
            )
            imp_summary["flagged_contacts"] = flagged

        self._clinical_sidebar_summary = {
            "patient": {
                "full_name": full_name,
                "patient_id": pat_id,
                "gender": gender_str,
                "dob": dob_str,
                "age": age_str,
                "diagnosis": diag_str,
                "clinician_notes": notes_str,
                "target_badge": target_badge,
                "lead_model_badge": lead_model_badge,
                "n_visits": n_visits_count,
                "n_uploaded_files": n_loaded_files,
                "n_unique_exports": n_unique_exports,
                "n_unique_days": n_unique_days,
                "date_range_short": date_range_short,
                "visit_span": visit_span_str,
                "implant_date": implant_date_str,
                "implant_duration": implant_duration_str,
            },
            "therapy": {
                "stim_status": stim_status,
                "stim_changed": stim_changed,
                "init_stim_status": init_stim,
                "active_group": active_final_grp,
                "initial_active_group_id": active_init_grp.get("group_id")
                if active_init_grp
                else None,
                "all_groups": final_groups,
                "other_sensing_groups": other_sensing_groups,
            },
            "hardware": {
                "ipg_name": ipg_name,
                "ipg_model": ipg_model,
                "ipg_sn": ipg_sn,
                "ipg_location": ipg_loc,
                "overdischarge_count": overdischarge_int,
                "battery_pct": batt_pct,
                "battery_months": batt_months,
                "battery_voltage": batt_voltage,
                "eri_date": eri_date_str,
                "battery_status": batt_status,
                "device_history": dev_history_list,
                "current_device": current_device_info,
                "previous_devices": previous_devices_info,
                "impedance": imp_summary,
                "leads": clean_leads,
                "programmer_version": self._clean_clinical_value(
                    dev.get("Programmer Version")
                ),
                "programmer_tz": self._clean_clinical_value(
                    dev.get("Programmer Time Zone")
                ),
                "programmer_utc": self._clean_clinical_value(
                    dev.get("Programmer UTC Offset")
                ),
            },
        }
        return self._clinical_sidebar_summary

    def get_nested_field(self, data, field_path) -> Any:
        """
        Helper function to retrieve a nested field from a dictionary using a
        dot-separated path.
        Returns {} if the path is invalid or data is not a dict.
        Returns the original data if the path is empty.
        """
        if not field_path:
            return data
        if not isinstance(data, dict):
            return {}
        keys = field_path.split(".")
        for key in keys:
            if isinstance(data, dict) and key in data:
                data = data[key]
            else:
                return {}
        return data

    def get_data(self, field_name, **filters):
        """
        Given a display name, return the corresponding value from the loaded
        JSON data.
        """
        if field_name in (
            "LFP Trend Logs",
            "Chronic LFP Timeline (Trend Logs)",
        ):
            field_name = "LFP Timeline"
        elif field_name == "LFP Montage Time Domain (Brainsense Surveys)":
            field_name = "BrainSense Survey"
        json_path = self.FIELDS_TO_CHECK.get(
            field_name,
            "DiagnosticData.LFPTrendLogs"
            if "Timeline" in str(field_name) or "Trend" in str(field_name)
            else None,
        )
        processor = self.FIELD_PROCESSORS.get(
            field_name,
            DataProcessor.filter_lfp_trend_logs
            if "Timeline" in str(field_name) or "Trend" in str(field_name)
            else None,
        )
        # Default: just extract the field
        if not processor:
            raise ValueError(f"No processor for {field_name}")
        raw_data = self.get_nested_field(self._json_data, json_path)
        if processor in (
            DataProcessor.filter_brainsense_timedomain,
            DataProcessor.filter_lfp_montage_timedomain,
        ):
            filters.setdefault("raw_json", self._json_data)
            filters.setdefault("modality", json_path or "BrainSenseTimeDomain")
        elif field_name in ("Impedance", "LFP Timeline"):
            filters.setdefault("raw_json", self._json_data)
        return processor(raw_data, **filters)

    def get_data_summary(self):
        """
        Summarize the available fields in the JSON data, streamlined into the
        4-Pillar Clinical Workflow Architecture:
          - Hide 'Groups' (internal helper) and 'Calibration Tests' (hardware
            diagnostic artifact)
          - Keep 'LFP Frequency Snapshot Events' accessible both standalone and
            inline inside 'LFP Timeline'
          - Merge 'BrainSense LFP' into 'BrainSense Streaming' when Streaming is
            present
        """
        found_fields = []
        summary = []
        for field_name, field_path in self.FIELDS_TO_CHECK.items():
            value = self.get_nested_field(self._json_data, field_path)
            status = "Found" if value else "Missing"
            summary.append({"Field": field_name, "Status": status})
            if value:
                found_fields.append(field_name)

        for hidden_field in ("Groups", "Calibration Tests"):
            if hidden_field in found_fields:
                found_fields.remove(hidden_field)

        if (
            "BrainSense Streaming" in found_fields
            and "BrainSense LFP" in found_fields
        ):
            found_fields.remove("BrainSense LFP")

        if self._is_snapshot_mode and isinstance(self._snapshot_meta, dict):
            snap_mods = self._snapshot_meta.get("selected_modalities")
            if isinstance(snap_mods, list) and snap_mods:
                found_fields = [
                    m
                    for m in snap_mods
                    if m in found_fields or m in self.FIELD_PROCESSORS
                ]

        self._data_summary = found_fields

    def get_lfp_log_dates(self, field_name="LFP Timeline") -> list:
        """
        Extract unique LFP Trend Logs dates from both hemispheres.

        Returns:
            list: A sorted list of unique timestamps from both hemispheres.

        Raises:
            ValueError: If no dates are found in the LFP Trend Logs.
        """
        # Try to get the LFP Trend Logs using the mapping from FIELDS_TO_CHECK
        field_path = self.FIELDS_TO_CHECK.get(
            field_name, "DiagnosticData.LFPTrendLogs"
        )
        lfp_trend_logs = self.get_nested_field(self._json_data, field_path)
        if not lfp_trend_logs:
            lfp_trend_logs = {}

        combined_records = []
        # Combine records from both hemispheres
        if isinstance(lfp_trend_logs, dict):
            for records in lfp_trend_logs.values():
                if isinstance(records, dict):
                    for date in records:
                        combined_records.append(date)
        else:
            raise ValueError(
                "LFP Trend Logs data is not in the expected format."
            )

        unique_dates = sorted(set(combined_records))

        if not unique_dates:
            raise ValueError("No dates found in LFP Trend Logs.")

        return unique_dates

    def update_selected_lfp_dates(self, selected_dates: list):
        """
        Update the unique LFP log dates with the selected dates.

        Args:
            selected_dates (list): List of selected dates to update.
        """
        if not selected_dates:
            self._selected_lfp_log_dates = []
            return

        # Keep only the date part (before 'T') for each selected date
        self._selected_lfp_log_dates = [d.split("T")[0] for d in selected_dates]

    def update_spectrogram_params(self, params):
        """
        Update the parameters for spectrogram processing.

        Args:
            params (dict): Dictionary with keys 'interval', 'nperseg', and
                'noverlap'.
        """
        self._spectrogram_interval = params.get(
            "interval", self._spectrogram_interval
        )
        self._spectrogram_nperseg = params.get(
            "nperseg", self._spectrogram_nperseg
        )
        self._spectrogram_noverlap = params.get(
            "noverlap", self._spectrogram_noverlap
        )

    def get_event_log_dates(
        self,
        fieldname="LFP Frequency Snapshot Events",
        snapshot_only=None,
        filter_by_selected_dates=True,
    ) -> list:
        """Extract patient event log rows with optional date filter."""
        event_logs = self.get_nested_field(
            self._json_data, self.FIELDS_TO_CHECK[fieldname]
        )

        # Extract relevant fields
        event_data = []
        if isinstance(event_logs, list):
            has_any_source = any(
                isinstance(ev, dict) and ev.get("_source_files")
                for ev in event_logs
            )
            for event in event_logs:
                if (
                    not filter_by_selected_dates
                    or (event.get("DateTime") or "").split("T")[0]
                    in self._selected_lfp_log_dates
                ):
                    # LfpFrequencySnapshotEvents may contain hemisphere keys
                    # (e.g., "HemisphereLocationDef.Left",
                    # "HemisphereLocationDef.Right")
                    lfp_snapshot = event.get("LfpFrequencySnapshotEvents", {})
                    sense_ids = []
                    if isinstance(lfp_snapshot, dict):
                        for hemi_key, hemi_val in lfp_snapshot.items():
                            hemi_name = hemi_key.split(".")[
                                -1
                            ]  # e.g., "Left" or "Right"
                            sense_id = (
                                DataProcessor.transform_channel(
                                    hemi_val.get("SenseID", "").split(".")[-1]
                                )
                                if hemi_val.get("SenseID")
                                else ""
                            )
                            if sense_id:
                                sense_ids.append(f"{hemi_name}:{sense_id}")
                    sense_id_str = ",".join(sense_ids) if sense_ids else None

                    row_dict = {
                        "Date Time": event.get("DateTime"),
                        "Event ID": event.get("EventID"),
                        "Event Name": event.get("EventName"),
                        "Sense ID": sense_id_str,
                        "Frequency Snapshot": bool(lfp_snapshot),
                    }
                    if has_any_source:
                        src_list = event.get("_source_files", [])
                        row_dict["Source File"] = (
                            ", ".join(str(s) for s in src_list)
                            if isinstance(src_list, list) and src_list
                            else None
                        )
                    event_data.append(row_dict)
            if snapshot_only:
                event_data = [e for e in event_data if e["Frequency Snapshot"]]
        return event_data

    def get_lfp_threshold_in_active_group(self, field_name="Groups") -> list:
        """
        Extract the UpperLfpThreshold and LowerLfpThreshold across GroupHistory
        (with fallback to Groups.Final/Initial) for active or configured sensing
        channels.

        Returns:
            List[dict]: Each dict contains SessionDate, HemisphereLocation,
            Channel, UpperLfpThreshold, LowerLfpThreshold.
        """
        threshold_records = []

        # 1. Try GroupHistory first for dynamic session threshold history
        group_history = self._json_data.get("GroupHistory", [])
        if isinstance(group_history, list) and len(group_history) > 0:
            for session in group_history:
                session_date = session.get("SessionDate") or session.get(
                    "DateTime"
                )
                groups = session.get("Groups", [])
                for group in groups:
                    if group.get("ActiveGroup"):
                        sensing_channels = group.get("ProgramSettings", {}).get(
                            "SensingChannel", []
                        )
                        for sc in sensing_channels:
                            status = (
                                (sc.get("AdaptiveTherapyStatus") or "")
                                .split(".")[-1]
                                .upper()
                            )
                            if status in ["NOT_CONFIGURED", "DISABLED", "OFF"]:
                                continue
                            upper = sc.get("UpperLfpThreshold")
                            lower = sc.get("LowerLfpThreshold")
                            if upper is not None or lower is not None:
                                ch_tok = (sc.get("Channel") or "").rsplit(
                                    ".", maxsplit=1
                                )[-1]
                                threshold_records.append(
                                    {
                                        "SessionDate": session_date,
                                        "HemisphereLocation": sc.get(
                                            "HemisphereLocation", ""
                                        )
                                        .rsplit(".", maxsplit=1)[-1]
                                        .capitalize(),
                                        "Channel": (
                                            DataProcessor.transform_channel(
                                                ch_tok
                                            )
                                        ),
                                        "UpperLfpThreshold": upper,
                                        "LowerLfpThreshold": lower,
                                    }
                                )

        # 2. Fallback to Groups.Final / Groups.Initial if GroupHistory yields no
        # active threshold records
        if not threshold_records:
            groups = self.get_nested_field(
                self._json_data,
                self.FIELDS_TO_CHECK.get(field_name, "Groups.Final"),
            )
            if not groups:
                groups = self.get_nested_field(
                    self._json_data, "Groups.Initial"
                )
            if isinstance(groups, list):
                for group in groups:
                    if group.get("ActiveGroup"):
                        sensing_channels = group.get("ProgramSettings", {}).get(
                            "SensingChannel", []
                        )
                        for sc in sensing_channels:
                            status = (
                                (sc.get("AdaptiveTherapyStatus") or "")
                                .rsplit(".", maxsplit=1)[-1]
                                .upper()
                            )
                            if status in ["NOT_CONFIGURED", "DISABLED", "OFF"]:
                                continue
                            upper = sc.get("UpperLfpThreshold")
                            lower = sc.get("LowerLfpThreshold")
                            if upper is not None or lower is not None:
                                ch_tok = (sc.get("Channel") or "").rsplit(
                                    ".", maxsplit=1
                                )[-1]
                                threshold_records.append(
                                    {
                                        "SessionDate": None,
                                        "HemisphereLocation": sc.get(
                                            "HemisphereLocation", ""
                                        )
                                        .rsplit(".", maxsplit=1)[-1]
                                        .capitalize(),
                                        "Channel": (
                                            DataProcessor.transform_channel(
                                                ch_tok
                                            )
                                        ),
                                        "UpperLfpThreshold": upper,
                                        "LowerLfpThreshold": lower,
                                    }
                                )

        return threshold_records

    def merge_active_groups(self, series):
        """Join unique non-null active group IDs with commas."""
        # Filter out None and NaN (NaN is a float, so 'x is not None' misses it)
        clean = [
            x
            for x in series
            if x is not None and not (isinstance(x, float) and pd.isna(x))
        ]
        unique = sorted(set(str(x) for x in clean))
        if not unique:
            return ""
        return ",".join(unique)

    def merge_or_single(self, series):
        """Collapse unique non-null values to a scalar or CSV string."""
        # Filter out None and NaN (NaN is a float, so 'x is not None' misses it)
        clean = [
            x
            for x in series
            if x is not None and not (isinstance(x, float) and pd.isna(x))
        ]
        unique = sorted(set(str(x) for x in clean))
        if len(unique) == 1:
            return unique[0]
        return ",".join(unique)

    def get_group_history(self) -> pd.DataFrame:
        """
        Extract group history records with Date Time, Group ID, Group Name,
        Active Group,
        Hemisphere, Channel, Adaptive Running Group, Stim Parameters (Active),
        aDBS Thresholds, Frequency Spectrum, and Source File as a DataFrame for
        user selection.
        """
        group_history = self._json_data.get("GroupHistory", [])

        rows = []

        for session in group_history:
            if not isinstance(session, dict):
                continue
            session_date = session.get("SessionDate") or session.get("DateTime")
            src_files = session.get("_source_files", [])
            src_str = (
                ", ".join(str(s) for s in src_files)
                if isinstance(src_files, list) and src_files
                else None
            )
            groups = session.get("Groups", [])
            # Check if any SensingChannel in any group has SensingSetup with
            # non-empty SignalFrequencies
            has_freq_spectrum = any(
                any(
                    sc.get("SensingSetup")
                    and sc["SensingSetup"].get("ChannelSignalResult")
                    and sc["SensingSetup"]["ChannelSignalResult"].get(
                        "SignalFrequencies"
                    )
                    and len(
                        sc["SensingSetup"]["ChannelSignalResult"][
                            "SignalFrequencies"
                        ]
                    )
                    > 0
                    for sc in group.get("ProgramSettings", {}).get(
                        "SensingChannel", []
                    )
                )
                for group in groups
                if isinstance(group, dict)
            )
            for group in groups:
                if not isinstance(group, dict):
                    continue
                group_id = str(group.get("GroupId") or "")
                group_name = group.get("GroupName", None)
                active = bool(group.get("ActiveGroup", False))
                program_settings = group.get("ProgramSettings", {}) or {}
                sensing_channels = (
                    program_settings.get("SensingChannel", []) or []
                )
                group_id_short = group_id.split("_")[-1] if group_id else ""

                # Summarize active group stimulation & aDBS parameters if this
                # group is active
                stim_summary_parts = []
                adbs_summary_parts = []
                if active:

                    def _fmt_elec_circuit(elec_list):
                        c_str = self._format_electrode_circuit_clean(
                            elec_list
                        ).replace(" → ", "→")
                        return f" [{c_str}]" if c_str else ""

                    grp_rate = program_settings.get("RateInHertz")
                    for hemi_label, hemi_key in (
                        ("L", "LeftHemisphere"),
                        ("R", "RightHemisphere"),
                    ):
                        hemi_prog = (program_settings.get(hemi_key) or {}).get(
                            "Programs", []
                        )
                        if (
                            isinstance(hemi_prog, list)
                            and len(hemi_prog) > 0
                            and isinstance(hemi_prog[0], dict)
                        ):
                            p0 = hemi_prog[0]
                            amp = p0.get("AmplitudeInMilliAmps")
                            pw = p0.get("PulseWidthInMicroSecond")
                            rt = p0.get("RateInHertz") or grp_rate
                            circ_s = _fmt_elec_circuit(p0.get("ElectrodeState"))
                            bits = []
                            if amp is not None:
                                bits.append(f"{amp} mA")
                            if pw is not None:
                                bits.append(f"{pw} µs")
                            if rt is not None:
                                bits.append(f"{rt} Hz")
                            if bits or circ_s:
                                stim_summary_parts.append(
                                    f"{hemi_label}({group_id_short}): "
                                    + "/".join(bits)
                                    + circ_s
                                )
                    for sc in sensing_channels:
                        if not isinstance(sc, dict):
                            continue
                        h_short = (
                            "L"
                            if "LEFT"
                            in str(sc.get("HemisphereLocation", "")).upper()
                            else (
                                "R"
                                if "RIGHT"
                                in str(sc.get("HemisphereLocation", "")).upper()
                                else ""
                            )
                        )
                        if not stim_summary_parts:
                            amp = sc.get("SuspendAmplitudeInMilliAmps")
                            pw = sc.get("PulseWidthInMicroSecond")
                            rt = sc.get("RateInHertz") or grp_rate
                            circ_s = _fmt_elec_circuit(sc.get("ElectrodeState"))
                            bits = []
                            if amp is not None:
                                bits.append(f"{amp} mA")
                            if pw is not None:
                                bits.append(f"{pw} µs")
                            if rt is not None:
                                bits.append(f"{rt} Hz")
                            if (bits or circ_s) and h_short:
                                stim_summary_parts.append(
                                    f"{h_short}({group_id_short}): "
                                    + "/".join(bits)
                                    + circ_s
                                )
                        up_th = sc.get("UpperLfpThreshold")
                        lo_th = sc.get("LowerLfpThreshold")
                        f_hz = (sc.get("SensingSetup") or {}).get(
                            "FrequencyInHertz"
                        )
                        if up_th is not None or lo_th is not None:
                            f_str = f" @ {f_hz} Hz" if f_hz is not None else ""
                            adbs_summary_parts.append(
                                f"{h_short}: [{lo_th}–{up_th}]{f_str}"
                            )

                stim_summary_str = (
                    " | ".join(stim_summary_parts)
                    if stim_summary_parts
                    else None
                )
                adbs_summary_str = (
                    " | ".join(adbs_summary_parts)
                    if adbs_summary_parts
                    else None
                )

                # Check if any channel in this group is running
                running = False
                if sensing_channels:
                    for sc in sensing_channels:
                        adaptive_therapy = sc.get("AdaptiveTherapyStatus")
                        if adaptive_therapy:
                            adaptive_therapy = adaptive_therapy.split(".")[
                                -1
                            ].lower()
                        else:
                            adaptive_therapy = ""
                        if adaptive_therapy == "running":
                            running = True
                    for sc in sensing_channels:
                        rows.append(
                            {
                                "Date Time": session_date,
                                "Group ID": group_id_short,
                                "Group Name": group_name,
                                "Active Group": group_id_short
                                if active
                                else None,
                                "Hemisphere": sc.get(
                                    "HemisphereLocation", ""
                                ).split(".")[-1],
                                "Channel": DataProcessor.transform_channel(
                                    sc.get("Channel", "").split(".")[-1]
                                ).lower(),
                                "Adaptive Running Group": group_id_short
                                if running
                                else None,
                                "Stim Parameters": stim_summary_str,
                                "aDBS Thresholds": adbs_summary_str,
                                "Frequency Spectrum": has_freq_spectrum,
                                "Source File": src_str,
                            }
                        )
                else:
                    # No sensing channels, append None for those fields
                    rows.append(
                        {
                            "Date Time": session_date,
                            "Group ID": group_id_short,
                            "Group Name": group_name,
                            "Active Group": group_id_short if active else None,
                            "Hemisphere": None,
                            "Channel": None,
                            "Adaptive Running Group": group_id_short
                            if running
                            else None,
                            "Stim Parameters": stim_summary_str,
                            "aDBS Thresholds": adbs_summary_str,
                            "Frequency Spectrum": has_freq_spectrum,
                            "Source File": src_str,
                        }
                    )

        df = pd.DataFrame(rows)
        if not df.empty:
            agg_dict = {
                "Group ID": lambda x: ",".join(sorted(set(filter(None, x)))),
                "Active Group": self.merge_active_groups,
                "Hemisphere": self.merge_or_single,
                "Channel": self.merge_or_single,
                "Adaptive Running Group": self.merge_or_single,
                "Stim Parameters": self.merge_or_single,
                "aDBS Thresholds": self.merge_or_single,
                "Frequency Spectrum": "max",  # If any is True, keep True
            }
            if "Source File" in df.columns and df["Source File"].notna().any():
                agg_dict["Source File"] = self.merge_or_single
            df = df.groupby(["Date Time"], as_index=False).agg(agg_dict)
        return df

    def merge_integrity_badges(self, series):
        """Aggregate per-channel integrity badges across a timestamp."""
        clean = [
            str(x).strip()
            for x in series
            if x is not None
            and not (isinstance(x, float) and pd.isna(x))
            and str(x).strip()
        ]
        if not clean:
            return "100% Complete"
        warnings = [x for x in clean if x != "100% Complete"]
        if not warnings:
            return "100% Complete"
        unique_warnings = list(dict.fromkeys(warnings))
        return " | ".join(unique_warnings)

    def get_brainsense_lfp_records(self, field_name="BrainSense LFP") -> list:
        """
        Extract BrainSense LFP records for user selection.
        Returns a list of dicts with columns: Date Time, Channel, Duration (s),
        HPF (Hz),
        Left/Right Adaptive Mode/Therapy, Sample Rate (Hz), and Integrity.
        """
        lfp_records = self.get_nested_field(
            self._json_data, self.FIELDS_TO_CHECK[field_name]
        )
        rows = []

        for rec in lfp_records:
            snapshot = rec.get("TherapySnapshot", {})
            left = snapshot.get("Left", {})
            right = snapshot.get("Right", {})
            sample_rate = rec.get("SampleRateInHz", None)
            lfp_data = rec.get("LfpData", [])
            duration = (
                len(lfp_data) / sample_rate
                if sample_rate and lfp_data
                else None
            )
            hpf_str = DataProcessor.resolve_recording_hpf_hz(
                rec, raw_json=self._json_data, lfp_records=lfp_records
            )
            integrity_rep = DataProcessor.audit_brainsense_lfp_record_integrity(
                rec
            )

            row_item = {
                "Date Time": rec.get("FirstPacketDateTime"),
                "Channel": DataProcessor.transform_channel(
                    rec.get("Channel", "")
                ),
                "Duration (s)": duration,
                "HPF (Hz)": hpf_str,
                "Left Adaptive Mode": left.get(
                    "StreamingAdaptiveMode", ""
                ).split(".")[-1],
                "Left Adaptive Therapy": left.get(
                    "AdaptiveTherapyStatus", ""
                ).split(".")[-1],
                "Right Adaptive Mode": right.get(
                    "StreamingAdaptiveMode", ""
                ).split(".")[-1],
                "Right Adaptive Therapy": right.get(
                    "AdaptiveTherapyStatus", ""
                ).split(".")[-1],
                "Sample Rate (Hz)": sample_rate,
                "Integrity": integrity_rep.get("status_badge", "100% Complete"),
                "_record_id": DataProcessor.compute_brainsense_lfp_record_id(
                    rec
                ),
            }
            if rec.get("_source_files"):
                row_item["Source File"] = ", ".join(
                    str(s) for s in rec.get("_source_files", [])
                )
            rows.append(row_item)
        return rows

    def _build_timedomain_records_df(
        self,
        td_records: list,
        include_dbs_settings: bool = True,
        modality: str = "BrainSenseTimeDomain",
        lfp_records: list | None = None,
        resolve_lfp_therapy: bool = False,
    ) -> pd.DataFrame:
        """Build a deduplicated AgGrid selection DataFrame for TimeDomain."""
        rows = []
        records_list = td_records or []
        has_src = any(
            isinstance(r, dict) and r.get("_source_files") for r in records_list
        )

        for rec in records_list:
            date_time = rec.get("FirstPacketDateTime")
            channel = DataProcessor.transform_channel(rec.get("Channel", ""))
            sample_rate = rec.get("SampleRateInHz", None)
            time_domain_data = rec.get("TimeDomainData", [])
            duration = (
                len(time_domain_data) / sample_rate
                if sample_rate
                and time_domain_data is not None
                and len(time_domain_data) > 0
                else None
            )
            if resolve_lfp_therapy:
                snap = DataProcessor.resolve_recording_therapy_snapshot(
                    rec,
                    raw_json=self._json_data,
                    lfp_records=lfp_records or [],
                    modality=modality,
                )
            else:
                snap = rec.get("TherapySnapshot")
            stim_str = self.format_therapy_snapshot(
                snap,
                modality=modality,
                source_files=rec.get("_source_files")
                if isinstance(rec, dict)
                else None,
                source_session_ids=rec.get("_source_session_ids")
                if isinstance(rec, dict)
                else None,
            )
            if lfp_records is not None:
                hpf_str = DataProcessor.resolve_recording_hpf_hz(
                    rec, raw_json=self._json_data, lfp_records=lfp_records
                )
            else:
                hpf_str = DataProcessor.resolve_recording_hpf_hz(
                    rec, raw_json=self._json_data
                )
            integrity_rep = DataProcessor.audit_timedomain_record_integrity(
                rec, modality=modality
            )
            row_item: dict[str, Any] = {
                "Date Time": date_time,
                "Channel": channel,
            }
            if include_dbs_settings:
                row_item["DBS Settings"] = stim_str
            row_item.update(
                {
                    "HPF (Hz)": hpf_str,
                    "Duration (s)": duration,
                    "Sample Rate (Hz)": sample_rate,
                    "Integrity": integrity_rep.get(
                        "status_badge", "100% Complete"
                    ),
                }
            )
            if has_src:
                row_item["Source File"] = ", ".join(
                    str(s) for s in (rec.get("_source_files") or [])
                )
            rows.append(row_item)

        df = pd.DataFrame(rows)
        if not df.empty:
            agg_spec: dict[str, Any] = {
                "Channel": lambda x: ",".join(sorted(set(x))),
            }
            if include_dbs_settings:
                agg_spec["DBS Settings"] = self.merge_or_single
            agg_spec.update(
                {
                    "HPF (Hz)": self.merge_or_single,
                    "Duration (s)": self.merge_or_single,
                    "Sample Rate (Hz)": self.merge_or_single,
                    "Integrity": self.merge_integrity_badges,
                }
            )
            if "Source File" in df.columns:
                agg_spec["Source File"] = self.merge_or_single
            df = df.groupby("Date Time", as_index=False).agg(agg_spec)
            df.insert(0, "Recording", list(range(1, len(df) + 1)))
            df = DataProcessor.annotate_consecutive_restart_rows(
                df, records_list
            )
        return df

    def get_brainsense_timedomain_records(
        self, field_name="BrainSense Streaming"
    ) -> pd.DataFrame:
        """Extract BrainSense TimeDomain records for user selection."""
        td_records = self.get_nested_field(
            self._json_data, self.FIELDS_TO_CHECK[field_name]
        )
        lfp_records = (
            self._json_data.get("BrainSenseLfp", [])
            if isinstance(self._json_data, dict)
            else []
        )
        return self._build_timedomain_records_df(
            td_records,
            include_dbs_settings=True,
            modality="BrainSenseTimeDomain",
            lfp_records=lfp_records,
            resolve_lfp_therapy=True,
        )

    def get_brainsense_spectrogram_data(
        self,
        brainsense_td_data: list,
        target_band: tuple[float, float] = (13.0, 30.0),
    ) -> list:
        """Extract spectrogram data for BrainSense records with caching."""
        return _cached_compute_spectrogram(
            brainsense_td_data,
            nperseg=self._spectrogram_nperseg,
            noverlap=self._spectrogram_noverlap,
            interval=self._spectrogram_interval,
            target_band=(float(target_band[0]), float(target_band[1])),
        )

    def apply_pats_ecg_removal(
        self, brainsense_td_data: list, params: dict = None
    ) -> dict:
        """
        Apply PATS ECG artifact removal with 3-tier Pre-Flight Quality Gate.
        """
        return DataProcessor.apply_pats_ecg_removal(brainsense_td_data, params)

    def apply_stim_artifact_removal(
        self, brainsense_td_data: list, params: dict = None
    ) -> dict:
        """
        Apply Stimulation Artifact Removal (PARRM) to BrainSense TimeDomain
        data.
        Automatically supplies session therapy group stimulation rates
        (`RateInHertz`) as candidate seed frequencies.
        """
        merged_params = dict(params or {})
        if not merged_params.get("candidate_rates_hz"):
            cand_rates = []
            groups_obj = (self._json_data or {}).get("Groups", {})
            if isinstance(groups_obj, dict):
                # Prioritize active groups first, then inactive groups
                for phase in ("Initial", "Final"):
                    g_list = groups_obj.get(phase, [])
                    if isinstance(g_list, list):
                        for active_flag in (True, False):
                            for g in g_list:
                                if (
                                    not isinstance(g, dict)
                                    or bool(g.get("ActiveGroup")) != active_flag
                                ):
                                    continue
                                ps = g.get("ProgramSettings", {})
                                if isinstance(ps, dict):
                                    r_hz = ps.get("RateInHertz") or ps.get(
                                        "RateInHz"
                                    )
                                    if r_hz is not None:
                                        try:
                                            rf = float(r_hz)
                                            if rf > 0 and rf not in cand_rates:
                                                cand_rates.append(rf)
                                        except (TypeError, ValueError):
                                            pass
            if cand_rates:
                merged_params["candidate_rates_hz"] = cand_rates
        return DataProcessor.apply_stim_artifact_removal(
            brainsense_td_data, merged_params
        )

    def get_bandpass_filtered_timedomain_data(
        self, brainsense_td_data: list, params: dict
    ) -> list:
        """Apply bandpass filter to BrainSense TimeDomain record dicts."""
        return DataProcessor.apply_bandpass_filter(brainsense_td_data, params)

    def update_scalogram_params(self, params):
        """
        Update the parameters for scalogram processing.

        Args:
            params (dict): Dictionary with keys 'B', 'C', and 'interval'.
        """
        self._scalogram_B = params.get("B", self._scalogram_B)
        self._scalogram_C = params.get("C", self._scalogram_C)
        self._scalogram_interval = params.get(
            "interval", self._scalogram_interval
        )

    def get_brainsense_scalogram_data(
        self,
        brainsense_td_data: list,
        target_band: tuple[float, float] = (13.0, 30.0),
    ) -> list:
        """Extract scalogram data for BrainSense records with caching."""
        return _cached_compute_scalogram(
            brainsense_td_data,
            B=self._scalogram_B,
            C=self._scalogram_C,
            interval=self._scalogram_interval,
            target_band=(float(target_band[0]), float(target_band[1])),
        )

    def get_brainsense_beta_burst_data(
        self,
        brainsense_td_data: list,
        params: dict = None,
    ) -> list:
        """
        Compute unified FOOOF / SpecParam model fit, Oscillatory Burst
        Quantification, and Sliding-Window Peak Trends.
        """
        if params is None:
            params = {}
        return DataProcessor.prepare_brainsense_beta_burst_and_trends(
            brainsense_td_data,
            percentile_threshold=float(
                params.get("percentile_threshold", 75.0)
            ),
            min_burst_ms=float(params.get("min_burst_ms", 100.0)),
            window_sec=float(params.get("window_sec", 4.0)),
            step_sec=float(params.get("step_sec", 1.0)),
            manual_cf=params.get("manual_cf", None),
            f_range=tuple(params.get("f_range", (1.0, 40.0))),
            max_n_peaks=int(params.get("max_n_peaks", 3)),
            min_peak_height=float(params.get("min_peak_height", 0.08)),
            peak_width_limits=tuple(
                params.get("peak_width_limits", (1.5, 12.0))
            ),
            proximity_threshold=float(params.get("proximity_threshold", 2.0)),
            aperiodic_mode=str(params.get("aperiodic_mode", "fixed")),
            opt_model=str(params.get("opt_model", "default")),
            ignore_line_hz=params.get("ignore_line_hz", None),
            sort_peaks_by=str(params.get("sort_peaks_by", "frequency")),
            display_mode=str(
                params.get("display_mode", "Overlay (Spectrum + Model + 1/f)")
            ),
            channel_params=params.get("channel_params", None),
            target_band=tuple(params.get("target_band", (13.0, 30.0))),
            burst_duration_mode=str(params.get("burst_duration_mode", "ms")),
            min_burst_cycles=float(params.get("min_burst_cycles", 2.0)),
            prolonged_burst_cycles=float(
                params.get("prolonged_burst_cycles", 8.0)
            ),
            prolonged_burst_ms=float(params.get("prolonged_burst_ms", 400.0)),
        )

    def update_cfc_params(self, params):
        """
        Update the parameters for cross-frequency coupling (CFC) processing.

        Args:
            params (dict): Dictionary with optional keys 'low_freq',
                'high_freq', 'n_bins', 'method', 'interval', 'window_sec',
                and 'step_sec'.
        """
        self._cfc_low_freq = params.get("low_freq", self._cfc_low_freq)
        self._cfc_high_freq = params.get("high_freq", self._cfc_high_freq)
        self._cfc_n_bins = params.get("n_bins", self._cfc_n_bins)
        self._cfc_method = params.get("method", self._cfc_method)
        self._cfc_interval = params.get("interval", self._cfc_interval)
        self._cfc_window_sec = params.get("window_sec", self._cfc_window_sec)
        self._cfc_step_sec = params.get("step_sec", self._cfc_step_sec)

    def get_brainsense_cfc_data(self, brainsense_td_data: list) -> list:
        """
        Extracts CFC data for BrainSense records with Streamlit in-memory
        caching.
        Returns a list of dicts with time-resolved CFC matrices and coupling
        traces.
        """
        return _cached_compute_cfc(
            brainsense_td_data,
            low_freq=tuple(self._cfc_low_freq),
            high_freq=tuple(self._cfc_high_freq),
            n_bins=int(self._cfc_n_bins),
            method=str(self._cfc_method),
            interval=int(self._cfc_interval),
            window_sec=float(self._cfc_window_sec),
            step_sec=float(self._cfc_step_sec),
        )

    def update_pac_2d_params(self, params: dict):
        """
        Update the parameters for 2D PAC Comodulogram processing.
        """
        self._pac_2d_params = params

    def get_brainsense_2d_pac_data(self, brainsense_td_data: list) -> dict:
        """
        Extract 2D CFC Comodulogram matrices (PAC, PPC, or AAC) with bounded
        zero-pickle per-channel LRU caching.
        Instantaneous response on downstream widget changes without recomputing
        from scratch.
        """
        params = getattr(self, "_pac_2d_params", {})
        return _cached_compute_2d_pac(
            brainsense_td_data,
            phase_range=tuple(params.get("phase_range", (13, 35))),
            amp_range=tuple(params.get("amp_range", (60, 120))),
            phase_step=float(params.get("phase_step", 1.0)),
            amp_step=float(params.get("amp_step", 2.0)),
            n_bins=int(params.get("n_bins", 18)),
            z_score_norm=bool(params.get("z_score_norm", True)),
            n_surrogates=int(params.get("n_surrogates", 100)),
            smooth_sigma=float(params.get("smooth_sigma", 0.8)),
            method=str(params.get("method", "pac")),
        )

    OFF_STIM_MODALITIES: frozenset[str] = frozenset(
        {
            "IndefiniteStreaming",
            "Indefinite Streaming",
            "LfpMontageTimeDomain",
            "LFPMontage",
            "BrainSense Survey",
        }
    )

    def format_therapy_snapshot(
        self,
        therapy_snapshot=None,
        modality: str | None = None,
        source_files: list[str] | None = None,
        source_session_ids: list[str] | None = None,
    ) -> str:
        """Format bilateral TherapySnapshot stimulation settings as text."""
        mod_norm = str(modality or "").strip()
        is_off_modality = mod_norm in self.OFF_STIM_MODALITIES
        is_survey_modality = mod_norm in (
            "LfpMontageTimeDomain",
            "LFPMontage",
            "BrainSense Survey",
        )
        off_fallback = (
            "DBS-OFF Survey" if is_survey_modality else "DBS-OFF / 0 mA"
        )

        snapshot_confirmed_on = False
        if therapy_snapshot and isinstance(therapy_snapshot, dict):
            left_th = (
                therapy_snapshot.get("Left", {})
                if isinstance(therapy_snapshot.get("Left"), dict)
                else {}
            )
            right_th = (
                therapy_snapshot.get("Right", {})
                if isinstance(therapy_snapshot.get("Right"), dict)
                else {}
            )

            raw_hz = (
                left_th.get("RateInHz")
                or left_th.get("RateInHertz")
                or right_th.get("RateInHz")
                or right_th.get("RateInHertz")
            )
            hz: float | None = None
            if raw_hz is not None:
                try:
                    hz_f = float(raw_hz)
                    if np.isfinite(hz_f):
                        hz = hz_f
                except (TypeError, ValueError):
                    hz = None

            snap_amps: list[float] = []
            for raw_amp in (
                left_th.get("AmplitudeInMilliAmps"),
                right_th.get("AmplitudeInMilliAmps"),
            ):
                if raw_amp is not None:
                    try:
                        amp_f = float(raw_amp)
                        if np.isfinite(amp_f):
                            snap_amps.append(amp_f)
                    except (TypeError, ValueError):
                        pass

            has_lfp_ma = bool(therapy_snapshot.get("_has_lfp_ma_samples"))
            obs_max_ma_raw = therapy_snapshot.get("_observed_max_ma")
            obs_max_ma: float | None = None
            if obs_max_ma_raw is not None:
                try:
                    obs_f = float(obs_max_ma_raw)
                    if np.isfinite(obs_f):
                        obs_max_ma = obs_f
                except (TypeError, ValueError):
                    obs_max_ma = None

            explicit_off_status = any(
                "OFF" in str(d_obj.get(st_key) or "").upper()
                for d_obj in (therapy_snapshot, left_th, right_th)
                for st_key in (
                    "TherapyStatus",
                    "StimStatus",
                    "StimulationStatus",
                )
                if d_obj.get(st_key) is not None
            )

            explicit_amp_known = bool(snap_amps) or has_lfp_ma
            positive_ma = any(a > 0.0 for a in snap_amps) or (
                obs_max_ma is not None and obs_max_ma > 0.0
            )

            if is_off_modality:
                if positive_ma:
                    if hz is not None and hz > 0:
                        return f"{hz:.0f} Hz DBS"
                    return "STIM-ON"
                return off_fallback

            if explicit_amp_known:
                if positive_ma:
                    if hz is not None and hz > 0:
                        return f"{hz:.0f} Hz DBS"
                    snapshot_confirmed_on = True
                else:
                    return off_fallback

            if not snapshot_confirmed_on:
                if explicit_off_status:
                    return off_fallback
                if hz is not None and hz > 0:
                    return f"{hz:.0f} Hz DBS"

        # Hardware-enforced OFF-stimulation modalities (IndefiniteStreaming,
        # BrainSense Survey) must never inherit session-entry/exit root
        # Stimulation / Groups ON flags.
        if is_off_modality:
            return off_fallback

        # Fallback to source-session metadata first (for multi-visit merges),
        # then root JSON metadata (Stimulation & Groups) for single sessions.
        json_data = getattr(self, "_json_data", {})
        if isinstance(json_data, dict) and json_data:
            stim_info = json_data.get("Stimulation", {})
            groups = json_data.get("Groups", {})
            resolved_session_entry = False
            per_id_map = json_data.get("_session_therapy_by_id")
            if isinstance(per_id_map, dict) and source_session_ids:
                for sid in source_session_ids:
                    sid_key = str(sid or "").strip()
                    if sid_key and sid_key in per_id_map:
                        sid_entry = per_id_map[sid_key]
                        if isinstance(sid_entry, dict):
                            stim_info = sid_entry.get("Stimulation", {})
                            groups = sid_entry.get("Groups", {})
                            resolved_session_entry = True
                        break
            per_file_map = json_data.get("_session_therapy_by_file")
            if (
                not resolved_session_entry
                and isinstance(per_file_map, dict)
                and source_files
            ):
                for sf in source_files:
                    sf_key = str(sf or "").strip()
                    if sf_key and sf_key in per_file_map:
                        sf_entry = per_file_map[sf_key]
                        if isinstance(sf_entry, dict):
                            stim_info = sf_entry.get("Stimulation", {})
                            groups = sf_entry.get("Groups", {})
                        break

            init_status = (
                stim_info.get("InitialStimStatus")
                if isinstance(stim_info, dict)
                else ""
            )
            final_status = (
                stim_info.get("FinalStimStatus")
                if isinstance(stim_info, dict)
                else ""
            )

            is_on = (
                snapshot_confirmed_on
                or ("ON" in str(init_status).upper())
                or ("ON" in str(final_status).upper())
            )

            rate_hz = None
            if isinstance(groups, dict):
                g_list = groups.get("Initial") or groups.get("Final") or []
                if isinstance(g_list, list):
                    for g in g_list:
                        ps = (
                            g.get("ProgramSettings", {})
                            if isinstance(g, dict)
                            else {}
                        )
                        if ps.get("RateInHertz"):
                            rate_hz = ps.get("RateInHertz")
                            if bool(g.get("ActiveGroup")):
                                break
            if is_on:
                if rate_hz and rate_hz > 0:
                    return f"{rate_hz:.0f} Hz DBS"
                return "STIM-ON"

        if snapshot_confirmed_on:
            return "STIM-ON"
        return off_fallback

    def get_indefinite_streaming_records(
        self, field_name="Indefinite Streaming"
    ) -> pd.DataFrame:
        """Extract Indefinite Streaming records for user selection."""
        streaming_records = self.get_nested_field(
            self._json_data, self.FIELDS_TO_CHECK[field_name]
        )
        return self._build_timedomain_records_df(
            streaming_records,
            include_dbs_settings=True,
            modality="IndefiniteStreaming",
        )

    def get_lfp_montage_timedomain_records(
        self, field_name="BrainSense Survey"
    ) -> pd.DataFrame:
        """Extract BrainSense Survey records for user selection."""
        json_path = self.FIELDS_TO_CHECK.get(field_name, "LfpMontageTimeDomain")
        streaming_records = self.get_nested_field(self._json_data, json_path)
        rows = []
        has_src = any(
            isinstance(r, dict) and r.get("_source_files")
            for r in (streaming_records or [])
        )

        for rec in streaming_records or []:
            date_time = rec.get("FirstPacketDateTime")
            raw_ch = str(rec.get("Channel", "") or "")
            raw_ch_u = raw_ch.upper()
            pass_u = (
                str(rec.get("Pass") or "").rsplit(".", maxsplit=1)[-1].upper()
            )
            hemi_str = (
                "Left"
                if "LEFT" in raw_ch_u
                else "Right"
                if "RIGHT" in raw_ch_u
                else ""
            )

            if "RING" in raw_ch_u:
                sweep_stage_desc = "Pass 1/3: Rings"
            elif "SEGMENT" in raw_ch_u:
                is_vert = "SECOND" in pass_u or (
                    "ONE_" in raw_ch_u and "TWO_" in raw_ch_u
                )
                sweep_stage_desc = (
                    "Pass 3/3: Vert Segments"
                    if is_vert
                    else "Pass 2/3: Horiz Segments"
                )
            else:
                sweep_stage_desc = (
                    pass_u.replace("_", " ").title()
                    if pass_u
                    else "Survey Pass"
                )

            survey_pass_label = (
                f"{hemi_str} · {sweep_stage_desc}"
                if hemi_str
                else sweep_stage_desc
            )

            channel = DataProcessor.transform_channel(raw_ch)
            if isinstance(channel, str) and "-" in channel:
                parts = channel.rsplit("-", 2)
                parts[1:] = [p.capitalize() for p in parts[1:]]
                channel = "-".join(parts)

            sample_rate = rec.get("SampleRateInHz", None)
            time_domain_data = rec.get("TimeDomainData", [])
            duration = (
                len(time_domain_data) / sample_rate
                if sample_rate
                and time_domain_data is not None
                and len(time_domain_data) > 0
                else None
            )
            stim_str = self.format_therapy_snapshot(
                rec.get("TherapySnapshot"),
                modality="LfpMontageTimeDomain",
            )
            hpf_str = DataProcessor.resolve_recording_hpf_hz(
                rec, raw_json=self._json_data
            )
            integrity_rep = DataProcessor.audit_timedomain_record_integrity(
                rec, modality="LfpMontageTimeDomain"
            )
            row_item = {
                "Date Time": date_time,
                "Survey Pass": survey_pass_label,
                "Channel": channel,
                "DBS Settings": stim_str,
                "HPF (Hz)": hpf_str,
                "Duration (s)": duration,
                "Sample Rate (Hz)": sample_rate,
                "Integrity": integrity_rep.get("status_badge", "100% Complete"),
            }
            if has_src:
                row_item["Source File"] = ", ".join(
                    str(s) for s in (rec.get("_source_files") or [])
                )
            rows.append(row_item)

        df = pd.DataFrame(rows)
        if not df.empty:
            agg_spec = {
                "Survey Pass": self.merge_or_single,
                "Channel": lambda x: ",".join(sorted(set(x))),
                "DBS Settings": self.merge_or_single,
                "HPF (Hz)": self.merge_or_single,
                "Duration (s)": self.merge_or_single,
                "Sample Rate (Hz)": self.merge_or_single,
                "Integrity": self.merge_integrity_badges,
            }
            if "Source File" in df.columns:
                agg_spec["Source File"] = self.merge_or_single
            df = df.groupby("Date Time", as_index=False).agg(agg_spec)
            df.insert(0, "Recording", list(range(1, len(df) + 1)))
            df = DataProcessor.annotate_consecutive_restart_rows(
                df, streaming_records
            )
        return df

    def get_calibration_timedomain_records(
        self, field_name="Calibration Tests"
    ) -> pd.DataFrame:
        """Extract Calibration Tests TimeDomain records for user selection."""
        streaming_records = self.get_nested_field(
            self._json_data, self.FIELDS_TO_CHECK[field_name]
        )
        return self._build_timedomain_records_df(
            streaming_records,
            include_dbs_settings=True,
            modality="CalibrationTests",
        )

    def stitch_timedomain_recordings(self, brainsense_td_data: list) -> list:
        """Stitch multiple selected time-domain recordings on matching channels
        into a single combined timeline.
        """
        return DataProcessor.stitch_timedomain_recordings(brainsense_td_data)

    def get_brainsense_monopolar_review_data(
        self, brainsense_td_data: list, params: dict = None
    ) -> dict:
        """Compute and cache MCR v2 rankings keyed by signal and hardware."""
        p_in = dict(params or {})
        p_cache = {
            k: v
            for k, v in p_in.items()
            if k not in ("ui_lang", "lang", "language")
        }
        h_sig = hashlib.sha256()
        h_sig.update(b"mcr_v2_cache:")
        if isinstance(brainsense_td_data, list):
            for rec in brainsense_td_data:
                if not isinstance(rec, dict):
                    continue
                h_sig.update(str(rec.get("key", "")).encode("utf-8"))
                for ch_k in sorted(rec.keys()):
                    if ch_k == "key":
                        continue
                    ch_v = rec[ch_k]
                    if not isinstance(ch_v, dict):
                        continue
                    h_sig.update(ch_k.encode("utf-8"))
                    for meta_k in (
                        "SampleRateInHz",
                        "FirstPacketDateTime",
                        "Pass",
                        "SurveyPass",
                        "StimStatus",
                        "TherapyAmplitude_mA",
                        "is_virtual",
                        "SQCFlag",
                        "HardwareArtifactStatus",
                        "_source_session_ids",
                        "_source_files",
                    ):
                        if meta_k in ch_v:
                            h_sig.update(
                                f"{meta_k}={ch_v[meta_k]};".encode("utf-8")
                            )
                    seq = ch_v.get("TimeDomainData")
                    if seq is not None:
                        arr = np.ascontiguousarray(
                            np.asarray(seq, dtype=np.float64).ravel()
                        )
                        h_sig.update(arr.tobytes())
        raw_j = self._json_data if isinstance(self._json_data, dict) else {}
        hw_subset = {
            k: raw_j.get(k)
            for k in (
                "LeadConfiguration",
                "PatientInformation",
                "Groups",
                "MostRecentInSessionSignalCheck",
            )
            if k in raw_j
        }
        h_sig.update(
            json.dumps(hw_subset, sort_keys=True, default=str).encode("utf-8")
        )
        h_sig.update(
            json.dumps(p_cache, sort_keys=True, default=str).encode("utf-8")
        )
        cache_key = h_sig.hexdigest()

        cache_store = self.__dict__.setdefault("_mcr_ranking_cache", {})
        if cache_key in cache_store:
            return copy.deepcopy(cache_store[cache_key])

        res = DataProcessor.prepare_monopolar_review_ranking(
            brainsense_td_data,
            params=p_in,
            raw_json=self._json_data,
        )
        if len(cache_store) >= 32:
            cache_store.pop(next(iter(cache_store)))
        cache_store[cache_key] = copy.deepcopy(res)
        return res

    def reconstruct_indefinite_streaming_virtual_rings(
        self, brainsense_td_data: list
    ) -> list:
        """Reconstruct adjacent virtual ring channels (0-1, 1-2, 2-3) for
        IndefiniteStreaming.
        """
        return DataProcessor.reconstruct_indefinite_streaming_virtual_rings(
            brainsense_td_data
        )

    def crop_timedomain_interval(
        self,
        brainsense_td_data: list,
        start_s: float = None,
        end_s: float = None,
        concatenate_gaps: bool = False,
    ) -> list:
        """Crop each time-domain channel to [start_s, end_s] seconds; optionally
        concatenate across gaps.
        """
        return DataProcessor.crop_timedomain_interval(
            brainsense_td_data,
            start_s=start_s,
            end_s=end_s,
            concatenate_gaps=concatenate_gaps,
        )

    def build_pruned_dataset(self, export_context: dict) -> dict:
        """
        Build a pruned Medtronic-compatible JSON dataset containing ONLY the
        modalities,
        dates, recordings, events, and channels that are currently selected in
        export_context.
        Delegates to ClinicalReportExporter.
        """
        return ClinicalReportExporter.build_pruned_dataset(
            self._json_data, self.FIELDS_TO_CHECK, export_context
        )

    def build_snapshot_export_bytes(
        self,
        export_context: dict,
        ui_state: dict = None,
        aggrid_selected_rows: dict = None,
        clinician_notes: str = "",
    ) -> bytes:
        """
        Serialize the active configuration, widget state, AgGrid selections,
        precomputed plot data,
        and pruned source dataset into a reloadable CommonSense App Snapshot
        JSON (bytes).
        Delegates to ClinicalReportExporter.
        """
        return ClinicalReportExporter.build_snapshot_export_bytes(
            self,
            export_context,
            ui_state=ui_state,
            aggrid_selected_rows=aggrid_selected_rows,
            clinician_notes=clinician_notes,
        )

    def get_clinical_triage_alerts(self) -> dict:
        """
        Synthesize an at-a-glance clinical safety & hardware triage summary upon
        session load:
          1. Electrode Impedance Triage: Open circuit (>4,000 Ω), Elevated
             (3,000–4,000 Ω), or Short (<250 Ω)
             across both Monopolar and Bipolar measurements in the latest
             Impedance log.
          2. Battery & ERI Triage: Low charge (<15%), short remaining longevity
             (<6 mos), or ERI/EOS status.
          3. Left-Subclavicular IPG Cardiac Artifact Advisory: When IPG pocket
             is Left-sided and 250 Hz
             streaming modalities are present.
        """
        summary = (
            getattr(self, "_clinical_sidebar_summary", None)
            or self.get_clinical_sidebar_summary()
        )
        raw = self._json_data if isinstance(self._json_data, dict) else {}
        hw = summary.get("hardware", {}) if isinstance(summary, dict) else {}
        th = summary.get("therapy", {}) if isinstance(summary, dict) else {}

        alerts = []
        flagged_by_hemi = {"Left": {}, "Right": {}}

        # 1. Electrode Impedance Triage (Monopolar & Bipolar)
        imp_list = raw.get("Impedance", [])
        if isinstance(imp_list, list) and imp_list:
            latest_imp = imp_list[-1] if isinstance(imp_list[-1], dict) else {}
            open_items, short_items, elev_items = [], [], []
            for h_entry in latest_imp.get("Hemisphere") or []:
                if not isinstance(h_entry, dict):
                    continue
                h_raw = str(h_entry.get("Hemisphere", "")).upper()
                h_lbl = (
                    "Left"
                    if "LEFT" in h_raw
                    else ("Right" if "RIGHT" in h_raw else "")
                )
                if not h_lbl:
                    continue
                s_imp = (
                    h_entry.get("SessionImpedance", {})
                    if isinstance(h_entry.get("SessionImpedance"), dict)
                    else {}
                )
                for mode_key in ("Monopolar", "Bipolar"):
                    for item in s_imp.get(mode_key) or []:
                        if not isinstance(item, dict):
                            continue
                        rv = item.get("ResultValue")
                        if not isinstance(rv, (int, float)):
                            continue
                        e1_raw = str(item.get("Electrode1", "")).rsplit(
                            ".", maxsplit=1
                        )[-1]
                        e2_raw = str(item.get("Electrode2", "")).rsplit(
                            ".", maxsplit=1
                        )[-1]
                        c1 = re.sub(
                            r"^(?:Sensight|SenSight|Electrode|Lead1|Lead2)_",
                            "",
                            e1_raw,
                            flags=re.IGNORECASE,
                        ).upper()
                        c2 = re.sub(
                            r"^(?:Sensight|SenSight|Electrode|Lead1|Lead2)_",
                            "",
                            e2_raw,
                            flags=re.IGNORECASE,
                        ).upper()
                        pair_lbl = (
                            c2
                            if (mode_key == "Monopolar" or "CASE" in c1)
                            else f"{c1}-{c2}"
                        )
                        tag = f"{h_lbl[0]}:{pair_lbl} ({int(rv):,} Ω)"
                        if rv < 250:
                            short_items.append(tag)
                            if mode_key == "Monopolar":
                                flagged_by_hemi[h_lbl][c2] = int(rv)
                        elif rv > 4000:
                            open_items.append(tag)
                            if mode_key == "Monopolar":
                                flagged_by_hemi[h_lbl][c2] = int(rv)
                        elif rv > 3000 and mode_key == "Monopolar":
                            elev_items.append(tag)
                            flagged_by_hemi[h_lbl][c2] = int(rv)

            if short_items or open_items:
                parts = []
                if open_items:
                    parts.append(
                        f"Open/High (>4,000 Ω): {', '.join(open_items[:6])}"
                    )
                if short_items:
                    parts.append(
                        f"Short (<250 Ω): {', '.join(short_items[:6])}"
                    )
                alerts.append(
                    {
                        "category": "impedance",
                        "severity": "critical",
                        "title": "Electrode Impedance Alert",
                        "detail": (
                            " · ".join(parts)
                            + " — avoid flagged contacts for stimulation or "
                            "bipolar sensing."
                        ),
                    }
                )
            elif elev_items:
                alerts.append(
                    {
                        "category": "impedance",
                        "severity": "warning",
                        "title": "Elevated Monopolar Impedance (>3,000 Ω)",
                        "detail": (
                            f"{', '.join(elev_items[:6])} — verify compliance "
                            "limit and asymmetric sensing balance."
                        ),
                    }
                )

        # 2. Battery & ERI Triage
        batt_pct = hw.get("battery_pct")
        batt_mos = hw.get("battery_months")
        batt_st = str(hw.get("battery_status") or "").upper()
        eri_dt = str(hw.get("eri_date") or "").strip()
        is_eri = ("ERI" in batt_st) or ("EOS" in batt_st)
        if (
            is_eri
            or (isinstance(batt_pct, (int, float)) and batt_pct < 15.0)
            or (isinstance(batt_mos, (int, float)) and batt_mos < 6)
        ):
            sev = (
                "critical"
                if (
                    is_eri
                    or (isinstance(batt_pct, (int, float)) and batt_pct < 10.0)
                    or (isinstance(batt_mos, (int, float)) and batt_mos <= 3)
                )
                else "warning"
            )
            b_parts = []
            if batt_st and batt_st != "OK":
                b_parts.append(f"Status: {batt_st}")
            if isinstance(batt_pct, (int, float)):
                b_parts.append(f"Charge: {batt_pct:.0f}%")
            if isinstance(batt_mos, (int, float)):
                b_parts.append(f"Est. Life: {int(batt_mos)} mos")
            if eri_dt:
                b_parts.append(f"ERI: {eri_dt}")
            alerts.append(
                {
                    "category": "battery",
                    "severity": sev,
                    "title": "IPG Battery / ERI Replacement Advisory",
                    "detail": (
                        " · ".join(b_parts)
                        + " — schedule recharge counseling or generator "
                        "replacement."
                    ),
                }
            )

        # 3. Left-Subclavicular IPG Cardiac Artifact Advisory
        ipg_loc = str(hw.get("ipg_location") or "").lower()
        left_ipg = "left" in ipg_loc
        avail_mods = set(self._data_summary or [])
        has_streaming = bool(
            avail_mods
            & {
                "BrainSense Streaming",
                "Indefinite Streaming",
                "BrainSense Survey",
                "LFP Montage Time Domain (Brainsense Surveys)",
                "Calibration Tests",
            }
        )
        if left_ipg and has_streaming:
            alerts.append(
                {
                    "category": "ecg_pocket",
                    "severity": "advisory",
                    "title": "Left-Chest IPG Cardiac R-Wave Advisory",
                    "detail": (
                        f"IPG pocket ({hw.get('ipg_location')}) sits over the "
                        "cardiac dipole vector — "
                        "verify PATS ECG Subtraction Gate on wide bipolar "
                        "channels (especially 0–3 / 0–2) before interpreting "
                        "low-beta peaks."
                    ),
                }
            )

        # 4. Medtronic Model 3391 Lead vs. Percept RC (B35300) Compatibility
        # Check (UC202012929dEN p. 16)
        ipg_combined = (
            f"{hw.get('ipg_name', '')} {hw.get('ipg_model', '')}".upper()
        )
        is_percept_rc = ("B35300" in ipg_combined) or bool(
            re.search(r"\bRC\b", ipg_combined)
        )
        raw_leads_hw = hw.get("leads")
        leads_hw: dict[str, Any] = (
            raw_leads_hw if isinstance(raw_leads_hw, dict) else {}
        )
        has_3391_lead = any(
            isinstance(ld, dict)
            and (ld.get("code") == "3391" or "3391" in str(ld.get("model", "")))
            for ld in leads_hw.values()
        )
        if is_percept_rc and has_3391_lead:
            alerts.append(
                {
                    "category": "lead_ipg_compatibility",
                    "severity": "warning",
                    "title": (
                        "Lead Model 3391 / Percept™ RC (B35300) Compatibility "
                        "Warning"
                    ),
                    "detail": (
                        "Medtronic Model 3391 (Reclaim™ OCD / AIC-ALIC lead: "
                        "3.0 mm contacts, 4.0 mm spacing, 24.0 mm span) "
                        "is indicated for OCD with Percept™ PC (B35200) + A610 "
                        "v5.0+, and is not indicated for Percept™ RC (B35300)."
                    ),
                }
            )

        act_grp = th.get("active_group") if isinstance(th, dict) else None
        act_grp_str = ""
        if isinstance(act_grp, dict):
            gid = act_grp.get("group_id", "?")
            g_parts = []
            for h_lbl in ("Left", "Right"):
                hd = (act_grp.get("hemispheres") or {}).get(h_lbl)
                if isinstance(hd, dict) and hd.get("amp_ma") is not None:
                    g_parts.append(
                        f"{h_lbl[0]}: {hd.get('circuit') or '?'} @ "
                        f"{hd['amp_ma']:.2f} mA / {hd.get('pw_us') or '?'} µs "
                        f"/ {hd.get('rate_hz') or '?'} Hz"
                    )
            act_grp_str = f"Group {gid}" + (
                f" ({' · '.join(g_parts)})" if g_parts else ""
            )

        n_crit = sum(1 for a in alerts if a["severity"] == "critical")
        n_warn = sum(1 for a in alerts if a["severity"] == "warning")
        return {
            "has_alerts": len(alerts) > 0,
            "critical_count": n_crit,
            "warning_count": n_warn,
            "alerts": alerts,
            "flagged_contacts_by_hemi": flagged_by_hemi,
            "left_ipg_pocket": left_ipg,
            "active_group_summary": act_grp_str,
        }

    def generate_emr_clinical_note(
        self,
        export_context: dict = None,
        clinician_notes: str = "",
        lang: str = "EN",
        ui_state: dict = None,
    ) -> str:
        """
        Generate a structured plain-text Hospital EMR Clinical Note (`EN`,
        `DE`, or `ZH`) ready for 1-click Copy-to-Clipboard into Epic / Cerner /
        SAP i.s.h.med / Orbis.
        """
        return ClinicalReportExporter.generate_emr_clinical_note(
            self,
            export_context=export_context or {},
            clinician_notes=clinician_notes,
            lang=lang,
            ui_state=ui_state,
        )
