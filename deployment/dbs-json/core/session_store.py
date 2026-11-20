"""Typed session-state schema and zero-copy pipeline buffer store.

Provides:
1. Strongly-typed `@dataclass(slots=True)` schemas (`PatsWidgetConfig`,
   `StimArtifactWidgetConfig`) replacing ad-hoc stringly-typed access while
   preserving 100% key compatibility with Snapshot JSON hydration.
2. Zero-copy read-only `np.float64` buffer utilities
   (`as_readonly_float64_array`, `clone_timedomain_records_shallow`,
   `compact_json_timedomain_buffers`) reducing per-sample `list[float]`
   memory overhead by ~4x (32 B -> 8 B).
3. Automatic dataset-fingerprint cache eviction (`sync_dataset_fingerprint`).
"""

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.config import resolve_canonical_mcr_method

# Canonical session-state keys (backward-compatible with Snapshot exporter).
KEY_ACTIVE_DATASET_FP = "_active_dataset_fingerprint"
KEY_MULTI_FILE_CACHE_FP = "_multi_file_cache_fp"
KEY_MULTI_FILE_CACHE_STATE = "_multi_file_cache_state"
KEY_HYDRATED_SNAPSHOT_ID = "_hydrated_snapshot_id"
KEY_SNAPSHOT_AGGRID_PRESELECT = "_snapshot_aggrid_preselect"
KEY_DEFAULT_BAND_CODE = "_inferred_default_band_code"

KEY_LFP_DATA_CACHE_KEY = "_lfp_data_cache_key"
KEY_LFP_CACHED_PLOT_DATA = "_lfp_cached_plot_data"
KEY_LFP_SELECTED_EVENTS = "_lfp_timeline_selected_events"
KEY_LFP_FIG_CACHE_KEY = "_lfp_fig_cache_key"
KEY_LFP_CACHED_BASE_FIG = "_lfp_cached_base_fig"
KEY_LFP_LAST_X_RANGE = "_lfp_last_rendered_x_range"

KEY_ECG_REMOVED_LATEST = "ecg_removed_data_latest"
KEY_ECG_SETTINGS_KEY = "ecg_removal_settings_key"
KEY_ECG_FULL_CACHE_KEY = "ecg_full_cache_key"
KEY_ECG_UPSTREAM_SIG = "ecg_upstream_sig"
KEY_ECG_DIAGNOSTICS_LATEST = "ecg_diagnostics_latest"
KEY_ECG_GATE_SUMMARIES = "ecg_gate_summaries"

KEY_STIM_REMOVED_LATEST = "stim_removed_data_latest"
KEY_STIM_SETTINGS_KEY = "stim_settings_key"
KEY_STIM_FULL_CACHE_KEY = "stim_full_cache_key"
KEY_STIM_UPSTREAM_SIG = "stim_upstream_sig"
KEY_STIM_DIAGNOSTICS_LATEST = "stim_diagnostics_latest"

KEY_BANDPASS_SETTINGS_KEY = "bandpass_settings_key"
KEY_VISIT_PRESET = "clinical_visit_preset_mode"
KEY_CLINICIAN_NOTES = "export_report_clinician_notes"

KEY_DISPLAY_TZ_MODE = "_dbs_display_tz_mode"
KEY_DISPLAY_TZ_OFFSET_MIN = "_dbs_display_tz_offset_min"
KEY_DISPLAY_TZ_LABEL = "_dbs_display_tz_label"
KEY_DISPLAY_TZ_SOURCE = "_dbs_display_tz_source"
KEY_RESIDENCY_AWAKE_HOURS = "_dbs_residency_awake_hours"
KEY_RESIDENCY_SLEEP_SOURCE = "_dbs_residency_sleep_source"
KEY_PATIENT_CLINICAL_NOTE = "_dbs_patient_clinical_note"
KEY_PATIENT_CLINICAL_TAGS = "_dbs_patient_clinical_tags"
KEY_STREAMING_CLINICAL_FINDINGS = "_dbs_streaming_clinical_findings"
KEY_STREAMING_TITRATION_CACHE = "_dbs_streaming_titration_cache"
KEY_DATA_SUMMARY_DRAFT_ENABLED = "_dbs_data_summary_draft_enabled"
KEY_DATA_SUMMARY_DRAFT_TEXT = "_dbs_data_summary_draft_text"
KEY_DATA_SUMMARY_DRAFT_BASE_HASH = "_dbs_data_summary_draft_base_hash"
KEY_DATA_SUMMARY_DRAFT_LANG = "_dbs_data_summary_draft_lang"

PATIENT_SCOPED_UI_STATE_KEYS: frozenset[str] = frozenset(
    {
        KEY_DISPLAY_TZ_MODE,
        KEY_DISPLAY_TZ_OFFSET_MIN,
        KEY_DISPLAY_TZ_LABEL,
        KEY_DISPLAY_TZ_SOURCE,
        KEY_RESIDENCY_AWAKE_HOURS,
        KEY_RESIDENCY_SLEEP_SOURCE,
        KEY_PATIENT_CLINICAL_NOTE,
        KEY_PATIENT_CLINICAL_TAGS,
        KEY_STREAMING_CLINICAL_FINDINGS,
        KEY_STREAMING_TITRATION_CACHE,
        KEY_DATA_SUMMARY_DRAFT_ENABLED,
        KEY_DATA_SUMMARY_DRAFT_TEXT,
        KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
        KEY_DATA_SUMMARY_DRAFT_LANG,
        "impedance_visit_selector",
        "imp_traj_focus_select",
    }
)


def is_patient_scoped_ui_state_key(key: str) -> bool:
    """Return True if a session-state key carries patient-scoped context."""
    return (
        key in PATIENT_SCOPED_UI_STATE_KEYS
        or "_tw_table_" in key
        or "_tw_editor_" in key
        or "_tw_fused_grid_" in key
        or "_patient_ctx_" in key
        or "_stream_ctx_" in key
        or "_sleep_fit_" in key
        or key.endswith(
            (
                "_wake_hour",
                "_bedtime_hour",
                "_last_scope_sig",
                "_thr_src_mode",
                "_up_Left",
                "_up_Right",
                "_lo_Left",
                "_lo_Right",
                "_analysis_win_mode",
                "_win_scope_cat",
                "_win_episode_sel",
                "_win_bout_sel",
                "_custom_ts_idx",
                "_last_win_mode",
                "_was_cmp",
                "_last_cmp_target",
            )
        )
        or key.startswith("_data_summary_draft")
    )


ALL_ECG_CACHE_KEYS: tuple[str, ...] = (
    KEY_ECG_REMOVED_LATEST,
    KEY_ECG_SETTINGS_KEY,
    KEY_ECG_FULL_CACHE_KEY,
    KEY_ECG_UPSTREAM_SIG,
    KEY_ECG_DIAGNOSTICS_LATEST,
    KEY_ECG_GATE_SUMMARIES,
)

_LEGACY_ECG_SNAPSHOT_KEYS: tuple[str, ...] = (
    "ecg_diag_cache_tag",
    "ecg_removal_mode_list",
)

ALL_STIM_CACHE_KEYS: tuple[str, ...] = (
    KEY_STIM_REMOVED_LATEST,
    KEY_STIM_SETTINGS_KEY,
    KEY_STIM_FULL_CACHE_KEY,
    KEY_STIM_UPSTREAM_SIG,
    KEY_STIM_DIAGNOSTICS_LATEST,
)

DATASET_SCOPED_HEAVY_KEYS: tuple[str, ...] = (
    *ALL_ECG_CACHE_KEYS,
    *ALL_STIM_CACHE_KEYS,
    KEY_BANDPASS_SETTINGS_KEY,
    KEY_LFP_DATA_CACHE_KEY,
    KEY_LFP_CACHED_PLOT_DATA,
    KEY_LFP_SELECTED_EVENTS,
    KEY_LFP_FIG_CACHE_KEY,
    KEY_LFP_CACHED_BASE_FIG,
    KEY_LFP_LAST_X_RANGE,
    KEY_DEFAULT_BAND_CODE,
    KEY_CLINICIAN_NOTES,
    "_clinician_notes_owner_id",
    "_active_aggrid_selections",
    KEY_DISPLAY_TZ_MODE,
    KEY_DISPLAY_TZ_OFFSET_MIN,
    KEY_DISPLAY_TZ_LABEL,
    KEY_DISPLAY_TZ_SOURCE,
    KEY_RESIDENCY_AWAKE_HOURS,
    KEY_RESIDENCY_SLEEP_SOURCE,
    KEY_PATIENT_CLINICAL_NOTE,
    KEY_PATIENT_CLINICAL_TAGS,
    KEY_STREAMING_CLINICAL_FINDINGS,
    KEY_STREAMING_TITRATION_CACHE,
    KEY_DATA_SUMMARY_DRAFT_ENABLED,
    KEY_DATA_SUMMARY_DRAFT_TEXT,
    KEY_DATA_SUMMARY_DRAFT_BASE_HASH,
    KEY_DATA_SUMMARY_DRAFT_LANG,
    "impedance_visit_selector",
    "imp_traj_focus_select",
)

_STREAMING_JSON_MODALITY_KEYS: tuple[str, ...] = (
    "BrainSenseTimeDomain",
    "IndefiniteStreaming",
    "LfpMontageTimeDomain",
    "CalibrationTests",
)


def as_readonly_float64_array(seq: Any) -> Any:
    """Convert a numeric sequence into a contiguous read-only float64 array."""
    if seq is None:
        return None
    if isinstance(seq, np.ndarray):
        if seq.dtype == np.float64 and seq.flags.c_contiguous:
            if seq.flags.writeable:
                view = seq.view()
                view.setflags(write=False)
                return view
            return seq
        try:
            arr = np.ascontiguousarray(seq, dtype=np.float64)
            arr.setflags(write=False)
            return arr
        except (TypeError, ValueError, OverflowError):
            return seq
    if isinstance(seq, (list, tuple)):
        if len(seq) == 0:
            arr_empty = np.empty(0, dtype=np.float64)
            arr_empty.setflags(write=False)
            return arr_empty
        try:
            arr_conv = np.asarray(seq, dtype=np.float64)
            if not arr_conv.flags.c_contiguous:
                arr_conv = np.ascontiguousarray(arr_conv, dtype=np.float64)
            arr_conv.setflags(write=False)
            return arr_conv
        except (TypeError, ValueError, OverflowError):
            return list(seq)
    return seq


def _clone_channel_dict_shallow(
    ch_obj: dict[str, Any], compact_readonly: bool = True
) -> dict[str, Any]:
    """Clone a channel dictionary while sharing read-only signal arrays."""
    cloned: dict[str, Any] = {}
    for k, v in ch_obj.items():
        if k in ("TimeDomainData", "data") and v is not None:
            if compact_readonly:
                cloned[k] = as_readonly_float64_array(v)
            else:
                cloned[k] = v.copy() if isinstance(v, np.ndarray) else list(v)
        elif k == "Integrity" and isinstance(v, dict):
            cloned[k] = dict(v)
        elif k == "PairedLfp" and isinstance(v, dict):
            plfp_copy = dict(v)
            if isinstance(v.get("points"), list):
                plfp_copy["points"] = list(v["points"])
            cloned[k] = plfp_copy
        elif isinstance(v, dict):
            cloned[k] = dict(v)
        else:
            cloned[k] = v
    return cloned


def clone_timedomain_records_shallow(
    records: list[dict[str, Any]] | None,
    compact_readonly: bool = True,
) -> list[dict[str, Any]]:
    """Zero-copy replacement for `copy.deepcopy` on BrainSense record lists."""
    if not records:
        return []
    out: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            out.append(rec)
            continue
        rec_copy: dict[str, Any] = {}
        for ch_key, ch_val in rec.items():
            if ch_key == "key":
                rec_copy["key"] = ch_val
            elif isinstance(ch_val, dict):
                rec_copy[ch_key] = _clone_channel_dict_shallow(
                    ch_val, compact_readonly=compact_readonly
                )
            elif ch_key in ("TimeDomainData", "data") and ch_val is not None:
                rec_copy[ch_key] = (
                    as_readonly_float64_array(ch_val)
                    if compact_readonly
                    else ch_val
                )
            else:
                rec_copy[ch_key] = ch_val
        out.append(rec_copy)
    return out


def compact_json_timedomain_buffers(
    json_data: dict[str, Any],
) -> dict[str, Any]:
    """Convert raw `TimeDomainData` lists into read-only float64 arrays."""
    if not isinstance(json_data, dict):
        return json_data
    for mod_key in _STREAMING_JSON_MODALITY_KEYS:
        mod_list = json_data.get(mod_key)
        if not isinstance(mod_list, list):
            continue
        for rec in mod_list:
            if isinstance(rec, dict) and isinstance(
                rec.get("TimeDomainData"), list
            ):
                rec["TimeDomainData"] = as_readonly_float64_array(
                    rec["TimeDomainData"]
                )
    return json_data


@dataclass(slots=True, frozen=True)
class PatsWidgetConfig:
    """Typed widget state snapshot for PATS cardiac artifact removal."""

    apply_subtraction: bool | None = None
    channel_decisions: dict[str, bool] = field(default_factory=dict)
    fp1: float = 5.0
    fp2: float = 12.0
    thr: float = 0.20
    refractory_sec: float = 0.40
    fast_mode: bool = True
    template_mode: str = "continuous"
    template_gain: float = 1.00

    def to_dict(self) -> dict[str, Any]:
        """Serialize PATS widget configuration to a plain dictionary."""
        return {
            "apply_subtraction": self.apply_subtraction,
            "channel_decisions": dict(self.channel_decisions),
            "fp1": self.fp1,
            "fp2": self.fp2,
            "thr": self.thr,
            "refractory_sec": self.refractory_sec,
            "fast_mode": self.fast_mode,
            "template_mode": self.template_mode,
            "template_gain": self.template_gain,
        }


@dataclass(slots=True, frozen=True)
class StimArtifactWidgetConfig:
    """Typed widget state snapshot for PARRM / Notch stimulation removal."""

    method: str = "parrm"
    stim_freq_mode: str = "auto"
    stim_freq_hz: float = 130.0
    win_time_sec: float = 2.0
    skip_time_sec: float = 0.02
    per_dist: float = 0.02
    direction: str = "both"
    refine_period: bool = True
    only_when_observed: bool = True
    channel_decisions: dict[str, bool] = field(default_factory=dict)
    selected_peaks_by_channel: dict[str, list[float]] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize stimulation artifact widget config to a dict."""
        return {
            "method": self.method,
            "stim_freq_mode": self.stim_freq_mode,
            "stim_freq_hz": self.stim_freq_hz,
            "win_time_sec": self.win_time_sec,
            "skip_time_sec": self.skip_time_sec,
            "per_dist": self.per_dist,
            "direction": self.direction,
            "refine_period": self.refine_period,
            "only_when_observed": self.only_when_observed,
            "channel_decisions": dict(self.channel_decisions),
            "selected_peaks_by_channel": {
                k: list(v) for k, v in self.selected_peaks_by_channel.items()
            },
        }


class SessionStateStore:
    """Strongly-typed facade around `st.session_state` or test mappings."""

    __slots__ = ("_state",)

    def __init__(
        self,
        backing_state: MutableMapping[str, Any]
        | MutableMapping[str | int, Any],
    ) -> None:
        self._state = backing_state

    def sync_dataset_fingerprint(self, dataset_fp: tuple[Any, ...]) -> bool:
        """Evict dataset-scoped caches whenever the active dataset changes."""
        prev_fp = self._state.get(KEY_ACTIVE_DATASET_FP)
        if prev_fp == dataset_fp:
            return False
        self.evict_heavy_pipeline_caches()
        if prev_fp is not None:
            self._state.pop(KEY_SNAPSHOT_AGGRID_PRESELECT, None)
        if self._state.get(KEY_MULTI_FILE_CACHE_FP) != dataset_fp:
            self._state.pop(KEY_MULTI_FILE_CACHE_FP, None)
            self._state.pop(KEY_MULTI_FILE_CACHE_STATE, None)
        self._state[KEY_ACTIVE_DATASET_FP] = dataset_fp
        return True

    def evict_heavy_pipeline_caches(self) -> None:
        """Remove heavy streaming and timeline signal caches from state."""
        for k in DATASET_SCOPED_HEAVY_KEYS:
            self._state.pop(k, None)
        for k in _LEGACY_ECG_SNAPSHOT_KEYS:
            self._state.pop(k, None)
        for k in [
            key
            for key in list(self._state.keys())
            if isinstance(key, str)
            and any(
                tok in key
                for tok in (
                    "_tw_table_",
                    "_tw_editor_",
                    "_tw_fused_grid_",
                    "_mcr_experimental_extensions",
                    "_mcr_extension_protocol",
                    "_mcr_last_standard_method",
                    "_mcr_scope_pill",
                    "_mcr_last_method_seen",
                    "_step2_m_pill_",
                    "_aggrid_prev_slot_",
                    "_aggrid_prev_lang_",
                    "_aggrid_prev_tz_",
                    "_aggrid_sync_rev_",
                    "_aggrid_sync_just_applied_",
                    "_prev_survey_dt_set_",
                    "_prev_survey_auto_tog_",
                    "_wake_hour",
                    "_bedtime_hour",
                    "_sleep_fit_msg",
                    "_sleep_fit_ok",
                    "_sleep_fit_tz",
                    "_patient_ctx_tags",
                    "_patient_ctx_note",
                    "_patient_ctx_flash",
                    "_stream_ctx_",
                    "_data_summary_draft",
                    "_last_scope_sig",
                    "_thr_src_mode",
                    "_up_Left",
                    "_up_Right",
                    "_lo_Left",
                    "_lo_Right",
                    "_analysis_win_mode",
                    "_win_scope_cat",
                    "_win_episode_sel",
                    "_win_bout_sel",
                    "_custom_ts_idx",
                    "_last_win_mode",
                    "_was_cmp",
                    "_last_cmp_target",
                )
            )
        ]:
            self._state.pop(k, None)
        for k in [
            key
            for key in list(self._state.keys())
            if isinstance(key, str)
            and key.endswith("_mcr_method")
            and resolve_canonical_mcr_method(self._state.get(key))
            == "behnke_ring_normalized"
        ]:
            self._state.pop(k, None)

    def clear_ecg_cache(self) -> None:
        """Remove all cached PATS cardiac removal entries from state."""
        for k in ALL_ECG_CACHE_KEYS:
            self._state.pop(k, None)
        for k in _LEGACY_ECG_SNAPSHOT_KEYS:
            self._state.pop(k, None)

    def clear_stim_cache(self) -> None:
        """Remove all cached PARRM/Notch artifact entries from state."""
        for k in ALL_STIM_CACHE_KEYS:
            self._state.pop(k, None)

    def clear_timeline_figure_cache(self) -> None:
        """Evict only the rendered base Plotly figure when Timeline closes."""
        for k in (
            KEY_LFP_FIG_CACHE_KEY,
            KEY_LFP_CACHED_BASE_FIG,
            KEY_LFP_LAST_X_RANGE,
        ):
            self._state.pop(k, None)

    def set_default_band_code(self, band_code: str) -> None:
        """Store inferred dataset-level default frequency band preset code."""
        self._state[KEY_DEFAULT_BAND_CODE] = str(band_code or "beta_13_30")

    def get_default_band_code(self) -> str:
        """Return inferred dataset-level default frequency band preset code."""
        return str(self._state.get(KEY_DEFAULT_BAND_CODE) or "beta_13_30")

    def get_multi_file_cache(
        self, cache_fp: tuple[Any, ...]
    ) -> dict[str, Any] | None:
        """Return cached multi-file dataset payload on matching key."""
        if self._state.get(KEY_MULTI_FILE_CACHE_FP) == cache_fp:
            cached = self._state.get(KEY_MULTI_FILE_CACHE_STATE)
            if isinstance(cached, dict):
                return cached
        return None

    def set_multi_file_cache(
        self, cache_fp: tuple[Any, ...], payload: dict[str, Any]
    ) -> None:
        """Store merged multi-file dataset payload under cache_fp."""
        self._state[KEY_MULTI_FILE_CACHE_FP] = cache_fp
        self._state[KEY_MULTI_FILE_CACHE_STATE] = payload

    get_loaded_dataset_cache = get_multi_file_cache
    set_loaded_dataset_cache = set_multi_file_cache

    def get_lfp_timeline_cache(
        self, cache_key: tuple[Any, ...]
    ) -> list[dict[str, Any]] | None:
        """Return cached LFP timeline plot records on matching key."""
        if (
            self._state.get(KEY_LFP_DATA_CACHE_KEY) == cache_key
            and KEY_LFP_CACHED_PLOT_DATA in self._state
        ):
            data = self._state.get(KEY_LFP_CACHED_PLOT_DATA)
            if isinstance(data, list):
                return data
        return None

    def set_lfp_timeline_cache(
        self, cache_key: tuple[Any, ...], plot_data: list[dict[str, Any]]
    ) -> None:
        """Store prepared LFP timeline plot records under cache_key."""
        self._state[KEY_LFP_DATA_CACHE_KEY] = cache_key
        self._state[KEY_LFP_CACHED_PLOT_DATA] = plot_data

    def _overlay_editor_checkbox_decisions(
        self,
        *,
        active_key_name: str,
        row_keys_name: str,
        bool_col_name: str,
        ch_prefix: str,
        true_label: str,
        false_label: str,
        ch_decisions: dict[str, bool],
    ) -> None:
        """Overlay pending `st.data_editor` checkbox edits on decisions."""
        tbl_key = self._state.get(active_key_name)
        row_keys = self._state.get(row_keys_name)
        if not isinstance(tbl_key, str) or not isinstance(row_keys, list):
            return
        ed_state = self._state.get(tbl_key)
        edited_rows = (
            ed_state.get("edited_rows") if isinstance(ed_state, dict) else None
        )
        if not isinstance(edited_rows, dict):
            return
        for r_idx_raw, row_patch in edited_rows.items():
            if not isinstance(row_patch, dict) or (
                bool_col_name not in row_patch
            ):
                continue
            r_idx = int(r_idx_raw)
            if 0 <= r_idx < len(row_keys):
                ch_k = str(row_keys[r_idx])
                is_on = bool(row_patch[bool_col_name])
                ch_decisions[ch_k] = is_on
                self._state[f"{ch_prefix}{ch_k}"] = (
                    true_label if is_on else false_label
                )

    def read_pats_widget_config(self, field_name: str) -> PatsWidgetConfig:
        """Read PATS cardiac removal widget controls for field_name."""
        raw_mode = self._state.get(
            f"{field_name}_template_mode_seg", "Continuous (Default)"
        )
        if "Aggressive" in str(raw_mode):
            t_mode = "aggressive"
        elif "Windowed" in str(raw_mode):
            t_mode = "windowed"
        else:
            t_mode = "continuous"

        ch_decisions: dict[str, bool] = {}
        ch_prefix = f"{field_name}_ch_decision_"
        for k_st, v_st in list(self._state.items()):
            if isinstance(k_st, str) and k_st.startswith(ch_prefix):
                ch_name = k_st[len(ch_prefix) :]
                ch_decisions[ch_name] = "Apply PATS" in str(v_st)
        self._overlay_editor_checkbox_decisions(
            active_key_name=f"{field_name}_ecg_table_active_key",
            row_keys_name=f"{field_name}_ecg_table_row_keys",
            bool_col_name="Apply PATS",
            ch_prefix=ch_prefix,
            true_label="Apply PATS ECG Subtraction",
            false_label="Retain Original Raw Signal",
            ch_decisions=ch_decisions,
        )

        apply_sub = any(ch_decisions.values()) if ch_decisions else None
        return PatsWidgetConfig(
            apply_subtraction=apply_sub,
            channel_decisions=ch_decisions,
            fp1=float(self._state.get(f"{field_name}_fp1", 5.0)),
            fp2=float(self._state.get(f"{field_name}_fp2", 12.0)),
            thr=float(self._state.get(f"{field_name}_thr", 0.20)),
            refractory_sec=float(self._state.get(f"{field_name}_refrac", 0.40)),
            fast_mode=bool(self._state.get(f"{field_name}_fast_mode", True)),
            template_mode=t_mode,
            template_gain=float(
                self._state.get(f"{field_name}_template_gain", 1.00)
            ),
        )

    def read_stim_artifact_widget_config(
        self, field_name: str
    ) -> StimArtifactWidgetConfig:
        """Read PARRM/Notch artifact widget controls for field_name."""
        raw_stim_method = str(
            self._state.get(
                f"{field_name}_stim_method_seg",
                "PARRM (Periodic Reconstruction)",
            )
        )
        stim_method = "notch" if "Notch" in raw_stim_method else "parrm"
        raw_freq_mode = str(
            self._state.get(
                f"{field_name}_stim_freq_mode_seg",
                "Auto (JSON / Spectral Peak)",
            )
        )
        stim_freq_mode = "manual" if "Manual" in raw_freq_mode else "auto"

        raw_dir = str(
            self._state.get(
                f"{field_name}_parrm_dir", "Symmetric (Past + Future)"
            )
        )
        if "Past Only" in raw_dir:
            parrm_dir = "past"
        elif "Future Only" in raw_dir:
            parrm_dir = "future"
        else:
            parrm_dir = "both"

        ch_decisions: dict[str, bool] = {}
        for stim_ch_prefix in (
            f"{field_name}_stim_ch_dec_",
            f"{field_name}_parrm_ch_dec_",
        ):
            for k_st, v_st in list(self._state.items()):
                if isinstance(k_st, str) and k_st.startswith(stim_ch_prefix):
                    ch_name = k_st[len(stim_ch_prefix) :]
                    ch_decisions[ch_name] = "Apply" in str(v_st)
        self._overlay_editor_checkbox_decisions(
            active_key_name=f"{field_name}_parrm_table_active_key",
            row_keys_name=f"{field_name}_parrm_table_row_keys",
            bool_col_name="Apply PARRM",
            ch_prefix=f"{field_name}_parrm_ch_dec_",
            true_label="Apply PARRM Subtraction",
            false_label="Retain Original Raw Signal",
            ch_decisions=ch_decisions,
        )

        peaks_by_ch: dict[str, list[float]] = {}
        peaks_prefix = f"{field_name}_parrm_peaks_"
        for k_st, v_st in self._state.items():
            if (
                isinstance(k_st, str)
                and k_st.startswith(peaks_prefix)
                and isinstance(v_st, list)
            ):
                ch_name = k_st[len(peaks_prefix) :]
                parsed_hz: list[float] = []
                for lbl in v_st:
                    try:
                        parsed_hz.append(
                            float(str(lbl).split(" Hz", maxsplit=1)[0].strip())
                        )
                    except (TypeError, ValueError):
                        continue
                peaks_by_ch[ch_name] = parsed_hz

        return StimArtifactWidgetConfig(
            method=stim_method,
            stim_freq_mode=stim_freq_mode,
            stim_freq_hz=float(
                self._state.get(f"{field_name}_stim_freq_hz", 130.0)
            ),
            win_time_sec=float(
                self._state.get(f"{field_name}_parrm_win_sec", 2.0)
            ),
            skip_time_sec=float(
                self._state.get(f"{field_name}_parrm_skip_sec", 0.02)
            ),
            per_dist=float(
                self._state.get(f"{field_name}_parrm_per_dist", 0.02)
            ),
            direction=parrm_dir,
            refine_period=bool(
                self._state.get(f"{field_name}_parrm_refine", True)
            ),
            only_when_observed=True,
            channel_decisions=ch_decisions,
            selected_peaks_by_channel=peaks_by_ch,
        )

    def get_ecg_cache_if_valid(
        self,
        full_cache_key: str,
        upstream_sig: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        """Return cached `(cleaned_records, diagnostics)` if keys match."""
        if upstream_sig is not None and (
            self._state.get(KEY_ECG_UPSTREAM_SIG) != upstream_sig
        ):
            return None
        if (
            self._state.get(KEY_ECG_FULL_CACHE_KEY) == full_cache_key
            and KEY_ECG_REMOVED_LATEST in self._state
            and KEY_ECG_DIAGNOSTICS_LATEST in self._state
        ):
            return (
                clone_timedomain_records_shallow(
                    self._state[KEY_ECG_REMOVED_LATEST]
                ),
                dict(self._state.get(KEY_ECG_DIAGNOSTICS_LATEST) or {}),
            )
        return None

    def set_ecg_cache(
        self,
        *,
        full_cache_key: str,
        upstream_sig: str,
        cleaned_records: list[dict[str, Any]],
        diagnostics: dict[str, Any],
        gate_summaries: dict[str, Any] | None = None,
        settings_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Persist zero-copy compacted ECG-cleaned records and diagnostics."""
        compact_records = clone_timedomain_records_shallow(
            cleaned_records, compact_readonly=True
        )
        self._state[KEY_ECG_REMOVED_LATEST] = compact_records
        self._state[KEY_ECG_DIAGNOSTICS_LATEST] = dict(diagnostics or {})
        self._state[KEY_ECG_FULL_CACHE_KEY] = full_cache_key
        self._state[KEY_ECG_UPSTREAM_SIG] = upstream_sig
        if settings_key is not None:
            self._state[KEY_ECG_SETTINGS_KEY] = settings_key
        if gate_summaries is not None:
            self._state[KEY_ECG_GATE_SUMMARIES] = gate_summaries
        return compact_records

    def get_stim_cache_if_valid(
        self,
        full_cache_key: str,
        upstream_sig: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        """Return cached `(cleaned_records, diagnostics)` if keys match."""
        if upstream_sig is not None and (
            self._state.get(KEY_STIM_UPSTREAM_SIG) != upstream_sig
        ):
            return None
        if (
            self._state.get(KEY_STIM_FULL_CACHE_KEY) == full_cache_key
            and KEY_STIM_REMOVED_LATEST in self._state
            and KEY_STIM_DIAGNOSTICS_LATEST in self._state
        ):
            return (
                clone_timedomain_records_shallow(
                    self._state[KEY_STIM_REMOVED_LATEST]
                ),
                dict(self._state.get(KEY_STIM_DIAGNOSTICS_LATEST) or {}),
            )
        return None

    def set_stim_cache(
        self,
        *,
        full_cache_key: str,
        upstream_sig: str,
        cleaned_records: list[dict[str, Any]],
        diagnostics: dict[str, Any],
        settings_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Persist zero-copy compacted PARRM-cleaned records and diagnostics."""
        compact_records = clone_timedomain_records_shallow(
            cleaned_records, compact_readonly=True
        )
        self._state[KEY_STIM_REMOVED_LATEST] = compact_records
        self._state[KEY_STIM_DIAGNOSTICS_LATEST] = dict(diagnostics or {})
        self._state[KEY_STIM_FULL_CACHE_KEY] = full_cache_key
        self._state[KEY_STIM_UPSTREAM_SIG] = upstream_sig
        if settings_key is not None:
            self._state[KEY_STIM_SETTINGS_KEY] = settings_key
        return compact_records


def normalize_dataset_fingerprint(fp: Any) -> Any:
    """Normalize list/tuple dataset fingerprints into hashable tuples."""
    if isinstance(fp, (list, tuple)):
        return tuple(normalize_dataset_fingerprint(item) for item in fp)
    return fp


_PLACEHOLDER_IDENTITY_TOKENS: frozenset[str] = frozenset(
    {"", "—", "unknown", "undefined", "none", "n/a"}
)


def _clean_identity_token(val: Any) -> str:
    """Normalize clinical identity tokens, treating placeholders as empty."""
    s = str(val or "").strip()
    return "" if s.lower() in _PLACEHOLDER_IDENTITY_TOKENS else s


def is_clinician_notes_owner_matching_model(
    raw_owner_id: Any, model: Any
) -> bool:
    """Return True if ``raw_owner_id`` matches ``model``'s patient identity."""
    if not raw_owner_id:
        return True
    pat_info = getattr(model, "patient_info", None) or {}
    summary = getattr(model, "_clinical_sidebar_summary", None) or (
        model.get_clinical_sidebar_summary()
        if hasattr(model, "get_clinical_sidebar_summary")
        else {}
    )
    raw_pat_s = summary.get("patient") if isinstance(summary, dict) else None
    pat_summary = raw_pat_s if isinstance(raw_pat_s, dict) else {}
    pat_id = _clean_identity_token(
        pat_info.get("Patient ID") or pat_summary.get("patient_id")
    )
    first_name = _clean_identity_token(pat_info.get("First Name"))
    last_name = _clean_identity_token(pat_info.get("Last Name"))

    if isinstance(raw_owner_id, (tuple, list)):
        owner_fp = raw_owner_id[0] if len(raw_owner_id) > 0 else None
        model_fp = getattr(model, "dataset_fingerprint", None)
        if model_fp is None:
            model_fp = getattr(model, "_dataset_fingerprint", None)
        if owner_fp is not None and model_fp is not None:
            if normalize_dataset_fingerprint(
                owner_fp
            ) != normalize_dataset_fingerprint(model_fp):
                return False
        owner_first = (
            _clean_identity_token(raw_owner_id[1])
            if len(raw_owner_id) > 1
            else ""
        )
        owner_last = (
            _clean_identity_token(raw_owner_id[2])
            if len(raw_owner_id) > 2
            else ""
        )
        owner_pat_id = (
            _clean_identity_token(raw_owner_id[3])
            if len(raw_owner_id) > 3
            else ""
        )
        if pat_id or owner_pat_id:
            if owner_pat_id != pat_id:
                return False
        if (owner_first or owner_last) or (first_name or last_name):
            return (owner_first, owner_last) == (first_name, last_name)
        return owner_fp is not None and model_fp is not None

    owner_str = str(raw_owner_id).strip()
    if not pat_id:
        return False
    return (
        owner_str == pat_id
        or f"|{pat_id}|" in owner_str
        or owner_str.endswith(f"|{pat_id}")
        or owner_str.startswith(f"{pat_id}|")
    )


def is_ui_state_owner_matching_model(ui_state: Any, model: Any) -> bool:
    """Return True if ``ui_state``/``session_state`` matches ``model``."""
    if not isinstance(ui_state, Mapping) or model is None:
        return True
    ss_fp = ui_state.get(KEY_ACTIVE_DATASET_FP)
    if ss_fp is not None:
        model_fp = getattr(model, "dataset_fingerprint", None)
        if model_fp is None:
            model_fp = getattr(model, "_dataset_fingerprint", None)
        if model_fp is None or (
            normalize_dataset_fingerprint(ss_fp)
            != normalize_dataset_fingerprint(model_fp)
        ):
            return False
    raw_owner_id = ui_state.get("_clinician_notes_owner_id")
    if raw_owner_id:
        return is_clinician_notes_owner_matching_model(raw_owner_id, model)
    return True
