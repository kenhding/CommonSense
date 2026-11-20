"""JSON-Schema Function-Calling Registry & Serializer for Headless Engine Calls.

Provides OpenAI/Gemini/MCP compatible tool definitions (`ENGINE_TOOL_SCHEMAS`)
across all 10 Medtronic Percept modalities and DSP pipelines, plus a
deterministic dispatcher (`invoke_engine_tool`) that converts NumPy, pandas,
and timestamp outputs into strict JSON-serializable primitives.
"""

from collections.abc import Callable, Mapping
import copy
from datetime import date, datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from commonsense_dbs.engine import PerceptSession

_FILE_PATHS_PROP: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string"},
    "description": (
        "Optional list of Percept JSON file paths when no in-memory "
        "PerceptSession is supplied."
    ),
}

_MODALITY_PROP: dict[str, Any] = {
    "type": "string",
    "enum": [
        "BrainSense Streaming",
        "Indefinite Streaming",
        "BrainSense Survey",
        "Calibration Tests",
    ],
    "default": "BrainSense Streaming",
}

_REC_INDICES_PROP: dict[str, Any] = {
    "type": "array",
    "items": {"type": "integer"},
}


def to_json_safe(obj: Any, max_array_len: int | None = None) -> Any:
    """Recursively convert scientific Python containers to JSON-safe values.

    Guarantees strict `json.dumps(..., allow_nan=False)` compatibility by
    mapping `NaN`/`±Inf` floats to `None`, `pd.DataFrame` objects to row-record
    lists, timestamps/dates to ISO-8601 strings, and large `np.ndarray` buffers
    exceeding `max_array_len` into compact shape/dtype preview envelopes.

    Args:
        obj: Arbitrary nested Python / NumPy / pandas return structure.
        max_array_len: Optional maximum element count for `np.ndarray`
            serialization (`None` serializes full arrays without truncation).

    Returns:
        Strict RFC 8259 JSON-serializable Python structure.

    Examples:
        ```python
        safe = to_json_safe({"x": np.nan, "arr": np.arange(1000)}, 16)
        json.dumps(safe, allow_nan=False)
        ```
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f_val = float(obj)
        return f_val if math.isfinite(f_val) else None
    if isinstance(obj, np.ndarray):
        if max_array_len is not None and obj.size > max_array_len:
            return {
                "_ndarray_truncated": True,
                "shape": [int(dim) for dim in obj.shape],
                "dtype": str(obj.dtype),
                "preview": to_json_safe(
                    obj.ravel()[:max_array_len].tolist(),
                    max_array_len=None,
                ),
            }
        return to_json_safe(obj.tolist(), max_array_len=max_array_len)
    if isinstance(obj, pd.DataFrame):
        return [
            to_json_safe(row, max_array_len=max_array_len)
            for row in obj.to_dict(orient="records")
        ]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        return {
            str(key): to_json_safe(val, max_array_len=max_array_len)
            for key, val in obj.items()
        }
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(item, max_array_len=max_array_len) for item in obj]
    return str(obj)


ENGINE_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": "inspect_session",
        "description": (
            "Return patient/device metadata, available clinical modalities, "
            "battery longevity, lead configuration, and hardware triage alerts."
        ),
        "parameters": {
            "type": "object",
            "properties": {"file_paths": _FILE_PATHS_PROP},
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_longitudinal_delta",
        "description": (
            "Compute multi-visit longitudinal impedance drift and stimulation "
            "parameter deltas across loaded Percept sessions."
        ),
        "parameters": {
            "type": "object",
            "properties": {"file_paths": _FILE_PATHS_PROP},
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_group_history",
        "description": (
            "Extract longitudinal Group History (Groups A-D) stimulation "
            "settings, adaptive thresholds, and stored FFT spectra."
        ),
        "parameters": {
            "type": "object",
            "properties": {"file_paths": _FILE_PATHS_PROP},
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_timeline_residency",
        "description": (
            "Compute observed Dual-Threshold LFP zone residency, adaptive "
            "therapy bouts, mixed cDBS+aDBS stratification, and closed-loop "
            "mA output coupling (Imin/Imax pinning, hysteresis latch, sleep "
            "mA). Note: custom_thresholds or unconfigured cDBS baselines "
            "yield static historical bin counts / descriptive quantiles only "
            "(non-causal; no closed-loop LFP feedback model)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "awake_start_hour": {"type": "integer", "default": 8},
                "awake_end_hour": {"type": "integer", "default": 22},
                "explicit_window": {"type": "boolean", "default": False},
                "custom_thresholds": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "estimate_circadian_sleep_window",
        "description": (
            "Estimate patient low-LFP nocturnal sleep trough via circular "
            "2-state fit across multi-day chronic 10-min LFP logs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "utc_offset_minutes": {"type": "integer"},
                "min_sleep_hours": {"type": "integer", "default": 6},
                "max_sleep_hours": {"type": "integer", "default": 8},
                "min_days": {"type": "integer", "default": 3},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "propose_adbs_thresholds",
        "description": (
            "Compute descriptive empirical LFP baseline quantiles "
            "(P_low, P50, P_high, IQR) from chronic waking logs with static "
            "historical bin counts (non-causal; does not predict closed-loop "
            "residency)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "lower_pct": {"type": "number", "default": 25.0},
                "upper_pct": {"type": "number", "default": 75.0},
                "awake_start_hour": {"type": "integer", "default": 8},
                "awake_end_hour": {"type": "integer", "default": 22},
                "waking_only": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_event_lfp_response",
        "description": (
            "Compute peri-event LFP response around logged patient events "
            "(e.g., medication intake or dyskinesia markers), optionally "
            "stratified by open-loop cDBS vs. closed-loop aDBS regime."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "event_filter": {"type": "string"},
                "regime_filter": {
                    "type": "string",
                    "enum": ["all", "cdbs", "adbs"],
                    "default": "all",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_circadian_heatmap",
        "description": (
            "Compute 24-hour by multi-day circadian LFP actigraphy heatmap, "
            "5-window circadian distribution shifts, and chronic sensing "
            "epoch summaries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "bin_minutes": {"type": "integer", "default": 10},
                "window_hours": {
                    "type": "object",
                    "description": (
                        "Optional [start_hour, end_hour] clock overrides for "
                        "morning, afternoon, evening, night, and awake."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_frequency_snapshots",
        "description": (
            "Extract on-chip 0-96.68 Hz LFP Frequency Snapshot Event PSD "
            "spectra captured at patient-marked clinical events."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "event_name_filter": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_streaming_recordings",
        "description": (
            "List selectable 250 Hz time-domain recordings across BrainSense "
            "Streaming, Indefinite Streaming, BrainSense Survey, or "
            "Calibration Tests."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "clean_streaming_artifacts",
        "description": (
            "Denoise 250 Hz time-domain recordings using PATS cardiac ECG "
            "subtraction, PARRM stimulation artifact removal, bandpass "
            "filtering, cropping, and virtual-ring reconstruction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "clean_ecg": {"type": "boolean", "default": True},
                "clean_stim": {"type": "boolean", "default": True},
                "stim_freq_hz": {"type": "number"},
                "bandpass_low_hz": {"type": "number"},
                "bandpass_high_hz": {"type": "number"},
                "crop_start_sec": {"type": "number"},
                "crop_end_sec": {"type": "number"},
                "concatenate_gaps": {"type": "boolean", "default": False},
                "reconstruct_virtual_rings": {
                    "type": "boolean",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "extract_brainsense_lfp",
        "description": (
            "Extract acute 2 Hz on-chip BrainSense LFP power and paired "
            "stimulation amplitude (mA) traces."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "recording_indices": _REC_INDICES_PROP,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_streaming_dose_response",
        "description": (
            "Compute acute in-clinic LFP vs. mA titration dose-response "
            "curves (percent suppression/mA, Imin onset, Imax plateau)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "band_low_hz": {"type": "number", "default": 13.0},
                "band_high_hz": {"type": "number", "default": 30.0},
                "td_foi_mode": {
                    "type": "string",
                    "enum": ["programmed", "fooof_peak", "custom"],
                    "default": "programmed",
                },
                "td_custom_foi_hz": {"type": "number"},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "recommend_sensing_foi",
        "description": (
            "Recommend optimal +-2.5 Hz Percept BrainSense sensing center "
            "frequencies (FOI) and check for folded stimulation aliases."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "band_low_hz": {"type": "number", "default": 13.0},
                "band_high_hz": {"type": "number", "default": 30.0},
                "nominal_stim_rate_hz": {"type": "number"},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "analyze_streaming_fooof_bursts",
        "description": (
            "Parameterize 1/f aperiodic + periodic spectral peaks (FOOOF) and "
            "quantify beta burst rate/duration on 250 Hz streaming LFP."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "band_low_hz": {"type": "number", "default": 13.0},
                "band_high_hz": {"type": "number", "default": 30.0},
                "percentile_threshold": {"type": "number", "default": 75.0},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_spectrogram",
        "description": (
            "Compute gap-aware STFT spectrogram matrices on 250 Hz streaming "
            "LFP with optional PATS/PARRM pre-cleaning."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "nperseg": {"type": "integer", "default": 256},
                "noverlap": {"type": "integer", "default": 192},
                "band_low_hz": {"type": "number", "default": 13.0},
                "band_high_hz": {"type": "number", "default": 30.0},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_scalogram",
        "description": (
            "Compute Complex Morlet CWT scalograms on 250 Hz streaming LFP "
            "with optional PATS/PARRM pre-cleaning."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "bandwidth": {"type": "number", "default": 1.5},
                "center_freq": {"type": "number", "default": 1.0},
                "band_low_hz": {"type": "number", "default": 13.0},
                "band_high_hz": {"type": "number", "default": 30.0},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_cfc",
        "description": (
            "Compute 1D sliding-window cross-frequency coupling (PAC, PPC, "
            "AAC) trajectories on 250 Hz streaming LFP."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "method": {"type": "string", "default": "pac"},
                "window_sec": {"type": "number", "default": 4.0},
                "step_sec": {"type": "number", "default": 0.5},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_pac_comodulogram",
        "description": (
            "Compute 2D cross-frequency coupling comodulogram (PAC, PPC, AAC) "
            "across phase and amplitude frequencies on 250 Hz streaming LFP."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "modality": _MODALITY_PROP,
                "recording_indices": _REC_INDICES_PROP,
                "method": {"type": "string", "default": "pac"},
                "n_surrogates": {"type": "integer", "default": 0},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "rank_monopolar_contacts",
        "description": (
            "Rank directional (1A-2C) and ring (0-3) DBS contacts using MCR "
            "v2.1 multi-method consensus (Behnke, Strelow, Busch, Muller) "
            "with optional experimental extensions and TW fusion."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "preferred_modality": {"type": "string", "default": ""},
                "method": {"type": "string", "default": "comparison"},
                "feature_mode": {
                    "type": "string",
                    "default": "fooof_periodic_13_30",
                },
                "contact_scope": {"type": "string", "default": "auto"},
                "experimental_extensions_enabled": {
                    "type": "boolean",
                    "default": False,
                },
                "strelow_variant": {"type": "string"},
                "clean_ecg": {"type": "boolean", "default": False},
                "clean_stim": {"type": "boolean", "default": False},
                "therapeutic_windows": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "analyze_impedance",
        "description": (
            "Extract monopolar and bipolar electrode impedance matrices and "
            "open/short circuit hardware integrity flags."
        ),
        "parameters": {
            "type": "object",
            "properties": {"file_paths": _FILE_PATHS_PROP},
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_emr_summary",
        "description": (
            "Generate structured plain-text clinical EMR summary across "
            "device, impedance, chronic timeline, and contact ranking."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_paths": _FILE_PATHS_PROP,
                "clinician_notes": {"type": "string", "default": ""},
            },
            "additionalProperties": False,
        },
    },
)


def list_engine_tools() -> list[dict[str, Any]]:
    """Return deep-copied JSON-Schema definitions for all 22 engine tools.

    Returns:
        List of 22 OpenAI / Gemini / MCP compatible function-calling tool
        dictionaries (`name`, `description`, `parameters`).

    Examples:
        ```python
        tools = list_engine_tools()
        print([t["name"] for t in tools])
        ```
    """
    return copy.deepcopy(list(ENGINE_TOOL_SCHEMAS))


def _run_inspect_session(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    del args
    return session.session_summary()


def _run_longitudinal_delta(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    del args
    return session.compute_longitudinal_delta()


def _run_group_history(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    del args
    return session.extract_group_history()


def _run_timeline_residency(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    hr_lo = int(args.get("awake_start_hour", 8))
    hr_hi = int(args.get("awake_end_hour", 22))
    return session.compute_timeline_residency(
        custom_thresholds=args.get("custom_thresholds"),
        awake_hours=(hr_lo, hr_hi),
        explicit_window=bool(args.get("explicit_window", False)),
    )


def _run_estimate_sleep_window(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    raw_tz = args.get("utc_offset_minutes")
    tz_min = int(raw_tz) if raw_tz is not None else None
    return session.estimate_circadian_sleep_window(
        utc_offset_minutes=tz_min,
        min_sleep_hours=int(args.get("min_sleep_hours", 6)),
        max_sleep_hours=int(args.get("max_sleep_hours", 8)),
        min_days=int(args.get("min_days", 3)),
    )


def _run_propose_thresholds(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    hr_lo = int(args.get("awake_start_hour", 8))
    hr_hi = int(args.get("awake_end_hour", 22))
    return session.propose_adbs_thresholds(
        lower_pct=float(args.get("lower_pct", 25.0)),
        upper_pct=float(args.get("upper_pct", 75.0)),
        awake_hours=(hr_lo, hr_hi),
        waking_only=bool(args.get("waking_only", True)),
    )


def _run_event_response(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.compute_event_lfp_response(
        event_filter=args.get("event_filter"),
        regime_filter=str(args.get("regime_filter", "all")),
    )


def _run_circadian_heatmap(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.compute_circadian_heatmap(
        bin_minutes=int(args.get("bin_minutes", 10)),
        window_hours=args.get("window_hours"),
    )


def _run_frequency_snapshots(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.extract_frequency_snapshots(
        event_name_filter=args.get("event_name_filter")
    )


def _run_list_recordings(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.list_streaming_recordings(
        modality=str(args.get("modality", "BrainSense Streaming"))
    )


def _run_clean_artifacts(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    bp_low = args.get("bandpass_low_hz")
    bp_high = args.get("bandpass_high_hz")
    bp_hz = (
        (float(bp_low), float(bp_high))
        if bp_low is not None and bp_high is not None
        else None
    )
    c_start = args.get("crop_start_sec")
    c_end = args.get("crop_end_sec")
    crop_sec = (
        (
            float(c_start) if c_start is not None else None,
            float(c_end) if c_end is not None else None,
        )
        if c_start is not None or c_end is not None
        else None
    )
    return session.clean_streaming_artifacts(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        clean_ecg=bool(args.get("clean_ecg", True)),
        clean_stim=bool(args.get("clean_stim", True)),
        stim_freq_hz=args.get("stim_freq_hz"),
        bandpass_hz=bp_hz,
        crop_sec=crop_sec,
        concatenate_gaps=bool(args.get("concatenate_gaps", False)),
        reconstruct_virtual_rings=bool(
            args.get("reconstruct_virtual_rings", False)
        ),
    )


def _run_brainsense_lfp(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.extract_brainsense_lfp(
        recording_indices=args.get("recording_indices")
    )


def _run_dose_response(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    low_hz = float(args.get("band_low_hz", 13.0))
    high_hz = float(args.get("band_high_hz", 30.0))
    raw_cust = args.get("td_custom_foi_hz")
    cust_hz = float(raw_cust) if raw_cust is not None else None
    return session.compute_streaming_dose_response(
        recording_indices=args.get("recording_indices"),
        target_band=(low_hz, high_hz),
        td_foi_mode=str(args.get("td_foi_mode", "programmed")),
        td_custom_foi_hz=cust_hz,
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_sensing_foi(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    low_hz = float(args.get("band_low_hz", 13.0))
    high_hz = float(args.get("band_high_hz", 30.0))
    return session.recommend_sensing_foi(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        freq_band=(low_hz, high_hz),
        nominal_stim_rate_hz=args.get("nominal_stim_rate_hz"),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_fooof_bursts(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    low_hz = float(args.get("band_low_hz", 13.0))
    high_hz = float(args.get("band_high_hz", 30.0))
    return session.analyze_streaming_fooof_bursts(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        target_band=(low_hz, high_hz),
        percentile_threshold=float(args.get("percentile_threshold", 75.0)),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_spectrogram(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    low_hz = float(args.get("band_low_hz", 13.0))
    high_hz = float(args.get("band_high_hz", 30.0))
    return session.compute_spectrogram(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        nperseg=int(args.get("nperseg", 256)),
        noverlap=int(args.get("noverlap", 192)),
        target_band=(low_hz, high_hz),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_scalogram(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    low_hz = float(args.get("band_low_hz", 13.0))
    high_hz = float(args.get("band_high_hz", 30.0))
    return session.compute_scalogram(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        bandwidth=float(args.get("bandwidth", 1.5)),
        center_freq=float(args.get("center_freq", 1.0)),
        target_band=(low_hz, high_hz),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_cfc(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    return session.compute_cfc(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        method=str(args.get("method", "pac")),
        window_sec=float(args.get("window_sec", 4.0)),
        step_sec=float(args.get("step_sec", 0.5)),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_pac_comodulogram(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    return session.compute_pac_comodulogram(
        modality=str(args.get("modality", "BrainSense Streaming")),
        recording_indices=args.get("recording_indices"),
        method=str(args.get("method", "pac")),
        n_surrogates=int(args.get("n_surrogates", 0)),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
    )


def _run_rank_contacts(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    return session.rank_monopolar_contacts(
        preferred_modality=str(args.get("preferred_modality", "")),
        method=str(args.get("method", "comparison")),
        feature_mode=str(args.get("feature_mode", "fooof_periodic_13_30")),
        contact_scope=str(args.get("contact_scope", "auto")),
        experimental_extensions_enabled=bool(
            args.get("experimental_extensions_enabled", False)
        ),
        strelow_variant=args.get("strelow_variant"),
        clean_ecg=bool(args.get("clean_ecg", False)),
        clean_stim=bool(args.get("clean_stim", False)),
        therapeutic_windows=args.get("therapeutic_windows"),
    )


def _run_analyze_impedance(
    session: PerceptSession, args: Mapping[str, Any]
) -> Any:
    del args
    return session.analyze_impedance()


def _run_emr_summary(session: PerceptSession, args: Mapping[str, Any]) -> Any:
    return session.generate_emr_summary(
        clinician_notes=str(args.get("clinician_notes", "")),
    )


_ToolHandler = Callable[[PerceptSession, Mapping[str, Any]], Any]

_TOOL_DISPATCH: dict[str, _ToolHandler] = {
    "inspect_session": _run_inspect_session,
    "compute_longitudinal_delta": _run_longitudinal_delta,
    "extract_group_history": _run_group_history,
    "compute_timeline_residency": _run_timeline_residency,
    "estimate_circadian_sleep_window": _run_estimate_sleep_window,
    "propose_adbs_thresholds": _run_propose_thresholds,
    "compute_event_lfp_response": _run_event_response,
    "compute_circadian_heatmap": _run_circadian_heatmap,
    "extract_frequency_snapshots": _run_frequency_snapshots,
    "list_streaming_recordings": _run_list_recordings,
    "clean_streaming_artifacts": _run_clean_artifacts,
    "extract_brainsense_lfp": _run_brainsense_lfp,
    "compute_streaming_dose_response": _run_dose_response,
    "recommend_sensing_foi": _run_sensing_foi,
    "analyze_streaming_fooof_bursts": _run_fooof_bursts,
    "compute_spectrogram": _run_spectrogram,
    "compute_scalogram": _run_scalogram,
    "compute_cfc": _run_cfc,
    "compute_pac_comodulogram": _run_pac_comodulogram,
    "rank_monopolar_contacts": _run_rank_contacts,
    "analyze_impedance": _run_analyze_impedance,
    "generate_emr_summary": _run_emr_summary,
}


def invoke_engine_tool(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    session: PerceptSession | None = None,
    max_array_len: int | None = 512,
) -> dict[str, Any]:
    """Execute a named engine processing tool and return JSON-safe output.

    Supports both **stateful** calls (passing a pre-loaded `session` across
    multiple agent turns) and **stateless** calls (passing `arguments={
    "file_paths": [...]}`).

    Args:
        tool_name: Name of one of the 22 tools in `ENGINE_TOOL_SCHEMAS`.
        arguments: Tool input dictionary matching the tool's JSON Schema.
        session: Optional pre-loaded `PerceptSession` instance.
        max_array_len: Maximum array length before preview truncation (default
            `512`; pass `None` to retain full NumPy arrays as lists).

    Returns:
        Dictionary `{"tool": tool_name, "ok": True, "result": ...}` guaranteed
        to pass `json.dumps(..., allow_nan=False)`.

    Raises:
        ValueError: If `tool_name` is unknown or neither `session` nor
            `arguments["file_paths"]` is supplied.

    Examples:
        ```python
        resp = invoke_engine_tool(
            "compute_timeline_residency",
            arguments={"file_paths": ["visit3_chronic_adbs.json"]},
        )
        assert resp["ok"]
        ```
    """
    handler = _TOOL_DISPATCH.get(tool_name)
    if handler is None:
        raise ValueError(f"Unknown engine tool: {tool_name!r}")
    args = dict(arguments or {})
    file_paths = args.pop("file_paths", None)
    if session is None:
        if not file_paths:
            raise ValueError(
                "Either `session` or `arguments['file_paths']` is required."
            )
        active_session = PerceptSession.from_files(file_paths)
    else:
        active_session = session
    raw_result = handler(active_session, args)
    return {
        "tool": tool_name,
        "ok": True,
        "result": to_json_safe(raw_result, max_array_len=max_array_len),
    }
