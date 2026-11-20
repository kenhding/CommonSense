"""Headless Percept JSON Session Loader & Pure Clinical/DSP Processing Facade.

Zero UI dependencies (`streamlit`, `plotly`, and `st_aggrid` are never
imported). Wraps `DataModel` and `DataProcessor` across all 10 Medtronic
Percept JSON modalities for batch research pipelines, Jupyter notebooks, and
structured function-calling agents.
"""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import pandas as pd

from model import DataModel
from processor import DataProcessor


class PerceptSession:
    """Headless session facade over single- or multi-visit Percept JSON data.

    Provides 1-call access to longitudinal JSON merging, packet-integrity and
    hardware triage, 10-minute chronic `LFP Timeline` residency and `mA` output
    coupling, `250 Hz` streaming `PATS`/`PARRM` denoising, `FOOOF`/beta bursts,
    `STFT`/`CWT` time-frequency, 1D/2D `PAC`/`PPC`/`AAC`, acute `2 Hz`
    `BrainSense LFP` titration dose-response, Monopolar Contact Review (`MCR`
    v2.1), electrode impedance, and plain-text EMR note generation.

    Args:
        model: Populated `DataModel` instance holding parsed Percept JSON state.

    Examples:
        ```python
        import commonsense_dbs as csd

        session = csd.PerceptSession.from_files([
            "visit1_mapping.json",
            "visit2_titration.json",
            "visit3_chronic_adbs.json",
        ])
        summary = session.session_summary()
        residency = session.compute_timeline_residency(awake_hours=(8, 22))
        ```
    """

    def __init__(self, model: DataModel) -> None:
        """Initialize from a populated `DataModel` instance."""
        self._model = model

    @property
    def model(self) -> DataModel:
        """Underlying `DataModel` instance for low-level domain access."""
        return self._model

    @property
    def json_data(self) -> dict[str, Any]:
        """Merged and deduplicated Medtronic Percept JSON dictionary."""
        return self._model.json_data

    @classmethod
    def from_files(
        cls, paths: str | Path | Sequence[str | Path]
    ) -> "PerceptSession":
        """Load and chronologically merge one or more Percept JSON files.

        Args:
            paths: Single file path or sequence of `.json` paths exported from
                the Medtronic A610 clinician programmer.

        Returns:
            Initialized `PerceptSession` with deduplicated longitudinal trends
            and merged streaming/survey/impedance records.

        Raises:
            ValueError: If `paths` is an empty sequence.

        Examples:
            ```python
            sess = PerceptSession.from_files(["v1.json", "v2.json"])
            ```
        """
        path_list = (
            [Path(paths)]
            if isinstance(paths, (str, Path))
            else [Path(item) for item in paths]
        )
        if not path_list:
            raise ValueError("At least one JSON file path is required.")
        blobs = [p_item.read_bytes() for p_item in path_list]
        names = [p_item.name for p_item in path_list]
        return cls.from_bytes(blobs, file_names=names)

    @classmethod
    def from_bytes(
        cls,
        payloads: bytes | Sequence[bytes],
        file_names: Sequence[str] | None = None,
    ) -> "PerceptSession":
        """Load one or more raw UTF-8 Percept JSON byte payloads in memory.

        Args:
            payloads: Single `bytes` buffer or sequence of `bytes` buffers.
            file_names: Optional display filenames matching `payloads`
                (defaults to `["session_1.json", ...]`).

        Returns:
            Initialized `PerceptSession`.

        Raises:
            ValueError: If `payloads` is empty.

        Examples:
            ```python
            sess = PerceptSession.from_bytes(Path("visit.json").read_bytes())
            ```
        """
        blob_list = (
            [payloads] if isinstance(payloads, bytes) else list(payloads)
        )
        if not blob_list:
            raise ValueError("At least one JSON byte payload is required.")
        names = (
            list(file_names)
            if file_names is not None
            else [f"session_{idx + 1}.json" for idx in range(len(blob_list))]
        )
        dm = DataModel()
        if len(blob_list) == 1:
            dm.load_and_process_data(blob_list[0], file_name=names[0])
        else:
            dm.load_and_process_multi(
                blob_list, file_names=names, skip_conflict_check=True
            )
        return cls(dm)

    @classmethod
    def from_dicts(
        cls,
        payloads: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        file_names: Sequence[str] | None = None,
    ) -> "PerceptSession":
        """Load one or more already-parsed Percept JSON dictionaries.

        Args:
            payloads: Single dictionary or sequence of Percept JSON dicts.
            file_names: Optional source label list matching `payloads`.

        Returns:
            Initialized `PerceptSession`.

        Raises:
            ValueError: If `payloads` is an empty sequence.

        Examples:
            ```python
            sess = PerceptSession.from_dicts(raw_dict, file_names=["mem.json"])
            ```
        """
        dict_list = (
            [payloads] if isinstance(payloads, Mapping) else list(payloads)
        )
        if not dict_list:
            raise ValueError("At least one JSON dictionary is required.")
        blobs = [json.dumps(dict(item)).encode("utf-8") for item in dict_list]
        return cls.from_bytes(blobs, file_names=file_names)

    def available_modalities(self) -> list[str]:
        """List canonical Percept modalities present in the loaded session.

        Returns:
            List of present modality names among `"LFP Timeline"`,
            `"LFP Frequency Snapshot Events"`, `"BrainSense LFP"`,
            `"BrainSense Streaming"`, `"Indefinite Streaming"`,
            `"BrainSense Survey"`, `"Calibration Tests"`, `"Impedance"`, and
            `"Group History"`.
        """
        return list(self._model.data_summary)

    def session_summary(self) -> dict[str, Any]:
        """Return structured patient, device, battery, lead, and triage info.

        Returns:
            Dictionary containing `loaded_files`, `available_modalities`,
            `patient_info`, `device_info`, `battery_info`, `lead_config`,
            `session_integrity` (`AbnormalEnd` / packet loss audit), and
            `triage_alerts` (open/short impedance, battery ERI, chest-left ECG
            advisory).

        Examples:
            ```python
            info = session.session_summary()
            print(info["device_info"], info["triage_alerts"])
            ```
        """
        return {
            "loaded_files": list(self._model.loaded_file_names),
            "available_modalities": self.available_modalities(),
            "patient_info": dict(self._model.patient_info),
            "device_info": dict(self._model.dev_info),
            "battery_info": dict(self._model.akku_info),
            "lead_config": dict(self._model.lead_config_info),
            "session_integrity": dict(self._model.session_integrity_report),
            "triage_alerts": self._model.get_clinical_triage_alerts(),
        }

    def export_merged_json(self, indent: int | None = None) -> bytes:
        """Serialize the merged/deduplicated Percept JSON dataset to bytes.

        Args:
            indent: Optional pretty-print JSON indentation level (`None` for
                compact serialization).

        Returns:
            UTF-8 encoded JSON bytes suitable for archiving or re-loading via
            `PerceptSession.from_bytes`.
        """
        return json.dumps(
            self._model.json_data, indent=indent, default=str
        ).encode("utf-8")

    def compute_longitudinal_delta(self) -> dict[str, Any]:
        """Compute cross-visit impedance drift (`Ω`) and therapy deltas.

        Returns:
            Dictionary summarizing visit-to-visit monopolar/bipolar impedance
            changes (`ΔΩ`), newly flagged contacts, and stimulation amplitude /
            pulse-width / rate shifts across merged sessions.
        """
        imp = self.analyze_impedance()
        return DataProcessor.compute_longitudinal_session_delta(
            raw_json=self._model.json_data,
            impedance_data=imp or None,
        )

    def extract_group_history(self) -> dict[str, Any]:
        """Extract `Group History` (`Groups A–D`) settings and FFT spectra.

        Returns:
            Dictionary with `"records"` (list of historical group programming
            rows including `Stim Parameters` and `aDBS Thresholds`) and
            `"spectra"` (per-group `Frequency` in `Hz` and `FFTBinData`).
        """
        df = self._model.get_group_history()
        if df.empty:
            return {"records": [], "spectra": []}
        spectra = self._model.get_data("Group History", selected_records=df)
        return {
            "records": df.to_dict(orient="records"),
            "spectra": spectra,
        }

    def prepare_timeline(
        self,
        selected_dates: Sequence[str] | None = None,
        outlier_threshold: float | None = None,
        gap_threshold_hours: float = 0.5,
        utc_offset_minutes: int | None = None,
    ) -> list[dict[str, Any]]:
        """Extract unified 10-minute chronic `LFPTrendLogs` (`LSB / a.u.`).

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset (`None` selects
                all recorded dates).
            outlier_threshold: Optional `IQR` fence multiplier (e.g., `1.5`) to
                suppress transient motion spikes; `None` retains all valid
                non-censored firmware bins.
            gap_threshold_hours: Minimum gap in hours (`>= 0.5` default) at
                which `NaN` discontinuities are inserted.
            utc_offset_minutes: Optional signed UTC offset in minutes for
                wall-clock alignment; `None` (default) auto-resolves the JSON's
                `ProgrammerUtcOffset` with safe `0` (UTC) fallback.

        Returns:
            Per-hemisphere list of timeline dictionaries with `DateTime`,
            `LFP` (`Percept LFP a.u.`), `AmplitudeInMilliAmps` (`mA`), active
            `UpperLfpThreshold` / `LowerLfpThreshold`, and adaptive mode state.
        """
        raw_logs = self._model.get_nested_field(
            self._model.json_data, "DiagnosticData.LFPTrendLogs"
        )
        if not isinstance(raw_logs, dict) or not raw_logs:
            return []
        if selected_dates is not None:
            dates = list(selected_dates)
        else:
            try:
                dates = self._model.get_lfp_log_dates()
            except ValueError:
                return []
        eff_off = (
            int(utc_offset_minutes)
            if utc_offset_minutes is not None
            else self._model.resolve_display_timezone("auto")[0]
        )
        active_thresholds = self._model.get_lfp_threshold_in_active_group()
        return self._model.get_data(
            "LFP Timeline",
            selected_dates=dates,
            active_threshold=active_thresholds,
            outlier_threshold=outlier_threshold,
            gap_threshold_hours=float(gap_threshold_hours),
            raw_json=self._model.json_data,
            utc_offset_minutes=eff_off,
        )

    def estimate_circadian_sleep_window(
        self,
        selected_dates: Sequence[str] | None = None,
        utc_offset_minutes: int | None = None,
        min_sleep_hours: int = 6,
        max_sleep_hours: int = 8,
        min_days: int = 3,
    ) -> dict[str, Any]:
        """Estimate patient low-LFP sleep trough via circular 2-state fit.

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset.
            utc_offset_minutes: Optional signed UTC offset override in minutes
                (`None` uses the JSON's valid `ProgrammerUtcOffset` or UTC).
            min_sleep_hours: Minimum candidate sleep block length (hours).
            max_sleep_hours: Maximum candidate sleep block length (hours).
            min_days: Minimum distinct recorded days required for reliability.

        Returns:
            Reliability-gated trough estimate dictionary (`reliable`,
            `awake_hours`, `sleep_start_hour`, `wake_hour`, `r2`, `drop_pct`,
            `n_days`, `reason`).
        """
        tl_data = self.prepare_timeline(
            selected_dates=selected_dates,
            utc_offset_minutes=utc_offset_minutes,
        )
        return DataProcessor.estimate_circadian_sleep_window(
            tl_data,
            min_sleep_hours=int(min_sleep_hours),
            max_sleep_hours=int(max_sleep_hours),
            min_days=int(min_days),
        )

    def compute_timeline_residency(
        self,
        selected_dates: Sequence[str] | None = None,
        custom_thresholds: dict[str, dict[str, float]] | None = None,
        awake_hours: tuple[int, int] = (8, 22),
        x_range: tuple[str, str] | list[str] | None = None,
        allowed_intervals: list[tuple[str, str]] | None = None,
        explicit_window: bool = False,
    ) -> dict[str, Any]:
        """Compute Dual-Threshold LFP zone residency, bouts & `mA` coupling.

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset.
            custom_thresholds: Optional per-hemisphere `{"Left": {"lower": ...,
                "upper": ...}}` overrides in `Percept LFP a.u.`.
            awake_hours: `(start_hour, end_hour)` clock window defining daytime
                waking hours (default `(8, 22)`).
            x_range: Optional `(start_iso, end_iso)` timestamp crop.
            allowed_intervals: Optional list of `(start_iso, end_iso)` bouts.
            explicit_window: If `False` (default), automatically isolates the
                latest active `aDBS` epoch; if `True`, evaluates mixed
                `cDBS + aDBS` windows with stratified duty-cycle and `mA`
                reporting.

        Returns:
            Dictionary with `hemispheres` (`all_24h`, `daytime_awake`,
            `night_sleep`, `adbs_duty_cycle_pct`, `is_unconfigured_baseline`,
            `baseline_scope`, `amp_coupling` including `I_min`/`I_max` pinning
            `%`, `sleep_reduction_pct`, and `latch_state`, plus exception-only
            `clinical_guidance`), `scope_span_label`, and `adaptive_bouts`.
            When `custom_thresholds` is supplied or hardware thresholds are
            absent, zone percentages reflect static historical bin counts only
            (non-causal; no closed-loop LFP feedback model).

        Examples:
            ```python
            res = session.compute_timeline_residency(awake_hours=(8, 22))
            left = res["hemispheres"]["Left"]
            print(left["daytime_awake"], left["amp_coupling"]["latch_state"])
            ```
        """
        tl_data = self.prepare_timeline(selected_dates=selected_dates)
        res = DataProcessor.compute_threshold_zone_residency(
            tl_data,
            custom_thresholds=custom_thresholds,
            awake_hours=awake_hours,
            x_range=x_range,
            allowed_intervals=allowed_intervals,
            explicit_window=explicit_window,
        )
        res["adaptive_bouts"] = DataProcessor.extract_adaptive_therapy_bouts(
            tl_data
        )
        return res

    def propose_adbs_thresholds(
        self,
        selected_dates: Sequence[str] | None = None,
        lower_pct: float = 25.0,
        upper_pct: float = 75.0,
        awake_hours: tuple[int, int] = (8, 22),
        waking_only: bool = True,
        explicit_window: bool = False,
    ) -> dict[str, Any]:
        """Compute empirical LFP baseline quantiles (`P_low`, `P50`, `P_high`).

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset.
            lower_pct: Lower percentile for `P_low` (`0–100`, default `25.0`).
            upper_pct: Upper percentile for `P_high` (`0–100`, default `75.0`).
            awake_hours: Clock window `(start_hour, end_hour)` used when
                `waking_only=True` (default `(8, 22)`).
            waking_only: Exclude nocturnal sleep beta drop when `True`.
            explicit_window: Evaluate full window without active-epoch clipping
                when `True`.

        Returns:
            Per-hemisphere descriptive LFP quantiles (`P_low`, `P50`, `P_high`,
            `IQR`) in `Percept LFP a.u.` alongside static historical bin counts
            (non-causal; does not model closed-loop LFP feedback).
        """
        tl_data = self.prepare_timeline(selected_dates=selected_dates)
        return DataProcessor.compute_adbs_threshold_proposal(
            tl_data,
            lower_pct=float(lower_pct),
            upper_pct=float(upper_pct),
            awake_hours=awake_hours,
            waking_only=bool(waking_only),
            explicit_window=bool(explicit_window),
        )

    def compute_event_lfp_response(
        self,
        selected_dates: Sequence[str] | None = None,
        event_filter: str | None = None,
        window_min: tuple[int, int] = (-30, 90),
        pre_window_min: tuple[int, int] = (-10, 0),
        post_window_min: tuple[int, int] = (30, 70),
        regime_filter: str = "all",
    ) -> dict[str, Any]:
        """Compute peri-event LFP response aligned to logged patient events.

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset.
            event_filter: Optional event name filter (e.g., `"Medication"` or
                `"Wearing-Off"`; `None` pools all event types).
            window_min: Peri-event alignment horizon in minutes relative to
                `t = 0` (default `(-30, 90)`).
            pre_window_min: Baseline reference window in minutes (default
                `(-10, 0)`).
            post_window_min: Post-event evaluation window in minutes (default
                `(30, 70)`).
            regime_filter: Therapy regime filter: `"all"`, `"cdbs"`, or
                `"adbs"`.

        Returns:
            Dictionary of peri-event median/IQR and mean/SEM trajectories,
            event counts, and pre- vs. post-event `%` change per hemisphere.
        """
        tl_data = self.prepare_timeline(selected_dates=selected_dates)
        eff_off = (
            int(tl_data[0].get("utc_offset_minutes") or 0) if tl_data else 0
        )
        event_rows = DataProcessor.shift_event_logs_for_display(
            self._model.get_event_log_dates(filter_by_selected_dates=False),
            utc_offset_minutes=eff_off,
        )
        return DataProcessor.compute_event_triggered_lfp_response(
            tl_data,
            pd.DataFrame(event_rows),
            event_filter=event_filter,
            window_min=window_min,
            pre_window_min=pre_window_min,
            post_window_min=post_window_min,
            regime_filter=regime_filter,
        )

    def compute_circadian_heatmap(
        self,
        selected_dates: Sequence[str] | None = None,
        bin_minutes: int = 10,
        window_hours: Mapping[str, tuple[int, int] | list[int]] | None = None,
    ) -> dict[str, Any]:
        """Compute `24 h × day` circadian LFP heatmap and sensing epochs.

        Args:
            selected_dates: Optional `YYYY-MM-DD` date subset.
            bin_minutes: Clock-time bin width in minutes (`10`, `15`, `30`, or
                `60`; default `10`).
            window_hours: Optional `(start_hour, end_hour)` overrides for
                `"morning"` (`06–12`), `"afternoon"` (`12–18`), `"evening"`
                (`18–22`), `"night"` (`22–06` overnight wrap), and `"awake"`
                (`06–22`).

        Returns:
            Dictionary with `"heatmap"` (`day_median` `08:00–20:00`,
            `night_median` `00:00–06:00`, `% Day-Night Delta`, and `Date ×
            Clock-Hour` matrices), `"distribution_shifts"` (circadian &
            cross-episode `P10–P90` LFP/`mA` quantile shifts and tuning
            guidance), and `"sensing_epochs"` (chronological `FOI` and
            contact-pair segments per hemisphere).
        """
        tl_data = self.prepare_timeline(selected_dates=selected_dates)
        heatmap = DataProcessor.prepare_circadian_actigraphy_heatmap(
            tl_data, bin_minutes=int(bin_minutes)
        )
        dist_shifts = DataProcessor.compute_circadian_distribution_shifts(
            tl_data, window_hours=window_hours
        )
        sensing_epochs: dict[str, list[dict[str, Any]]] = {}
        for entry in tl_data:
            hemi = str(entry.get("Hemisphere") or "Unknown")
            sensing_epochs[hemi] = DataProcessor.summarize_sensing_epochs(entry)
        return {
            "heatmap": heatmap,
            "distribution_shifts": dist_shifts,
            "sensing_epochs": sensing_epochs,
        }

    def extract_frequency_snapshots(
        self, event_name_filter: str | None = None
    ) -> dict[str, Any]:
        """Extract on-chip `0–96.68 Hz` `LFP Frequency Snapshot Events` PSDs.

        Args:
            event_name_filter: Optional case-insensitive substring matching
                `"Event Name"` (e.g., `"Dyskinesia"` or `"Good Motor"`).

        Returns:
            Dictionary with `"events"` metadata rows and `"spectra"` (`256-pt`
            `0.98 Hz/bin` or `64-pt` `3.91 Hz/bin` on-chip `FFTBinData` in
            `µVp`).
        """
        rows = self._model.get_event_log_dates(
            snapshot_only=True, filter_by_selected_dates=False
        )
        if event_name_filter:
            needle = event_name_filter.strip().lower()
            rows = [
                row
                for row in rows
                if needle in str(row.get("Event Name", "")).lower()
            ]
        if not rows:
            return {"events": [], "spectra": []}
        spectra = self._model.get_data(
            "LFP Frequency Snapshot Events",
            selected_events=pd.DataFrame(rows),
        )
        return {"events": rows, "spectra": spectra}

    def list_streaming_recordings(
        self, modality: str = "BrainSense Streaming"
    ) -> list[dict[str, Any]]:
        """List selectable `250 Hz` time-domain recordings for `modality`.

        Args:
            modality: One of `"BrainSense Streaming"`,
                `"Indefinite Streaming"`, `"BrainSense Survey"`, or
                `"Calibration Tests"`.

        Returns:
            List of recording metadata dicts (`Recording` 1-based integer index,
            `Date Time`, `Channel`, `Duration (s)`, `Sample Rate (Hz)`,
            `Integrity`, and therapy settings).

        Raises:
            ValueError: If `modality` is not one of the four `250 Hz` streams.
        """
        dm = self._model
        getters = {
            "BrainSense Streaming": dm.get_brainsense_timedomain_records,
            "Indefinite Streaming": dm.get_indefinite_streaming_records,
            "BrainSense Survey": dm.get_lfp_montage_timedomain_records,
            "Calibration Tests": dm.get_calibration_timedomain_records,
        }
        getter = getters.get(modality)
        if getter is None:
            raise ValueError(f"Unsupported time-domain modality: {modality!r}")
        return getter().to_dict(orient="records")

    def preprocess_timedomain(
        self,
        td_data: list[dict[str, Any]],
        *,
        reconstruct_virtual_rings: bool = False,
        clean_ecg: bool = False,
        clean_stim: bool = False,
        stim_freq_hz: float | None = None,
        bandpass_hz: tuple[float, float] | None = None,
        bandpass_order: int = 3,
        crop_sec: tuple[float | None, float | None] | None = None,
        concatenate_gaps: bool = False,
    ) -> dict[str, Any]:
        """Run virtual-ring, PATS ECG, PARRM stim, bandpass & crop stages.

        Executes stages in CommonSense's canonical order:
        1. Kirchhoff virtual-ring reconstruction (`0-1`, `1-2`, `2-3`)
        2. `PATS` state-space cardiac ECG subtraction (`5–12 Hz` QRS + RTS)
        3. `PARRM` periodic stimulation & subharmonic subtraction
        4. Zero-phase Butterworth bandpass filtering (`sosfiltfilt`)
        5. Time-window cropping (`[start_s, end_s]`) and optional gap joining.

        Args:
            td_data: List of `250 Hz` time-domain record dictionaries (`µV`).
            reconstruct_virtual_rings: Derive `0-1`, `1-2`, `2-3` from
                `Indefinite Streaming` wide pairs when `True`.
            clean_ecg: Run `PATS` cardiac ECG subtraction when `True`.
            clean_stim: Run `PARRM` stimulation artifact removal when `True`.
            stim_freq_hz: Optional manual stimulation rate in `Hz` (`None` uses
                automatic narrowband/alias period detection).
            bandpass_hz: Optional `(low_hz, high_hz)` passband in `Hz`.
            bandpass_order: Butterworth filter order (default `3`).
            crop_sec: Optional `(start_sec, end_sec)` crop bounds in seconds.
            concatenate_gaps: Concatenate contiguous segments across packet
                drops when `True` (default `False` preserves `NaN` wall-clock
                boundaries).

        Returns:
            Dictionary with `"timedomain_data"`, `"ecg_cleaning"` (`PATS` gate
            and R-peak diagnostics), and `"stim_cleaning"` (`PARRM` periods and
            dB attenuation).
        """
        if not td_data:
            return {
                "timedomain_data": [],
                "ecg_cleaning": None,
                "stim_cleaning": None,
            }
        cur = td_data
        if reconstruct_virtual_rings:
            cur = self._model.reconstruct_indefinite_streaming_virtual_rings(
                cur
            )
        ecg_info: dict[str, Any] | None = None
        if clean_ecg:
            ecg_out = self._model.apply_pats_ecg_removal(cur)
            cur = ecg_out["timedomain_data"]
            ecg_info = {
                k: v for k, v in ecg_out.items() if k != "timedomain_data"
            }
        stim_info: dict[str, Any] | None = None
        if clean_stim:
            stim_params: dict[str, Any] = (
                {
                    "stim_freq_mode": "manual",
                    "stim_freq_hz": float(stim_freq_hz),
                }
                if stim_freq_hz is not None
                else {}
            )
            stim_out = self._model.apply_stim_artifact_removal(
                cur, params=stim_params
            )
            cur = stim_out["timedomain_data"]
            stim_info = {
                k: v for k, v in stim_out.items() if k != "timedomain_data"
            }
        if bandpass_hz is not None:
            cur = self._model.get_bandpass_filtered_timedomain_data(
                cur,
                {
                    "low_freq": float(bandpass_hz[0]),
                    "high_freq": float(bandpass_hz[1]),
                    "filter_order": int(bandpass_order),
                },
            )
        if crop_sec is not None or concatenate_gaps:
            s_sec = (
                float(crop_sec[0])
                if crop_sec is not None and crop_sec[0] is not None
                else None
            )
            e_sec = (
                float(crop_sec[1])
                if crop_sec is not None and crop_sec[1] is not None
                else None
            )
            cur = self._model.crop_timedomain_interval(
                cur,
                start_s=s_sec,
                end_s=e_sec,
                concatenate_gaps=bool(concatenate_gaps),
            )
        return {
            "timedomain_data": cur,
            "ecg_cleaning": ecg_info,
            "stim_cleaning": stim_info,
        }

    def extract_streaming_timedomain(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        stitch: bool = False,
        outlier_threshold: float | None = None,
        *,
        reconstruct_virtual_rings: bool = False,
        clean_ecg: bool = False,
        clean_stim: bool = False,
        stim_freq_hz: float | None = None,
        bandpass_hz: tuple[float, float] | None = None,
        crop_sec: tuple[float | None, float | None] | None = None,
        concatenate_gaps: bool = False,
    ) -> list[dict[str, Any]]:
        """Extract `250 Hz` LFP waveforms (`µV`) with optional denoising.

        Args:
            modality: `"BrainSense Streaming"`, `"Indefinite Streaming"`,
                `"BrainSense Survey"`, or `"Calibration Tests"`.
            recording_indices: Optional 1-based `"Recording"` indices from
                `list_streaming_recordings` (`None` extracts all passes).
            stitch: Stitch sequential passes onto a unified timeline with
                explicit `NaN` packet-drop gaps when `True`.
            outlier_threshold: Optional `IQR` outlier fence multiplier.
            reconstruct_virtual_rings: Reconstruct `0-1`, `1-2`, `2-3` virtual
                rings on `Indefinite Streaming`.
            clean_ecg: Apply `PATS` cardiac ECG subtraction when `True`.
            clean_stim: Apply `PARRM` stimulation removal when `True`.
            stim_freq_hz: Optional manual stimulation rate in `Hz`.
            bandpass_hz: Optional `(low_hz, high_hz)` Butterworth passband.
            crop_sec: Optional `(start_sec, end_sec)` crop window in seconds.
            concatenate_gaps: Join segments across dropped packets when `True`.

        Returns:
            List of `250 Hz` record dicts containing channel `TimeDomainData`
            (`np.ndarray` in `µV`), `Time` (`s`), `SampleRateInHz`, and packet
            `Integrity` metadata.
        """
        rows = self.list_streaming_recordings(modality=modality)
        if not rows:
            return []
        df = pd.DataFrame(rows)
        if recording_indices is not None:
            idx_set = {int(idx) for idx in recording_indices}
            df = df[df["Recording"].isin(idx_set)].reset_index(drop=True)
            if df.empty:
                return []
        td_data = self._model.get_data(
            modality,
            selected_records=df,
            outlier_threshold=outlier_threshold,
            bandpass_filter={},
        )
        if stitch and len(td_data) > 1:
            td_data = self._model.stitch_timedomain_recordings(td_data)
        has_preproc = any(
            (
                reconstruct_virtual_rings,
                clean_ecg,
                clean_stim,
                bandpass_hz is not None,
                crop_sec is not None,
                concatenate_gaps,
            )
        )
        if has_preproc:
            td_data = self.preprocess_timedomain(
                td_data,
                reconstruct_virtual_rings=reconstruct_virtual_rings,
                clean_ecg=clean_ecg,
                clean_stim=clean_stim,
                stim_freq_hz=stim_freq_hz,
                bandpass_hz=bandpass_hz,
                crop_sec=crop_sec,
                concatenate_gaps=concatenate_gaps,
            )["timedomain_data"]
        return td_data

    def clean_streaming_artifacts(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        clean_ecg: bool = True,
        clean_stim: bool = True,
        stim_freq_hz: float | None = None,
        bandpass_hz: tuple[float, float] | None = None,
        crop_sec: tuple[float | None, float | None] | None = None,
        concatenate_gaps: bool = False,
        reconstruct_virtual_rings: bool = False,
    ) -> dict[str, Any]:
        """Denoise `250 Hz` streams and return both signals & QA diagnostics.

        Args:
            modality: `"BrainSense Streaming"`, `"Indefinite Streaming"`,
                `"BrainSense Survey"`, or `"Calibration Tests"`.
            recording_indices: Optional 1-based recording indices.
            clean_ecg: Run `PATS` cardiac subtraction (default `True`).
            clean_stim: Run `PARRM` stimulation subtraction (default `True`).
            stim_freq_hz: Optional manual stimulation rate in `Hz`.
            bandpass_hz: Optional `(low_hz, high_hz)` Butterworth passband.
            crop_sec: Optional `(start_sec, end_sec)` crop window in seconds.
            concatenate_gaps: Join segments across dropped packets when `True`.
            reconstruct_virtual_rings: Reconstruct `0-1`, `1-2`, `2-3` virtual
                rings on `Indefinite Streaming`.

        Returns:
            Dictionary with `"timedomain_data"`, `"ecg_cleaning"` (`PATS` gate
            scores, R-peaks, variance reduction), and `"stim_cleaning"` (`PARRM`
            cycle period, aliased peaks, and dB attenuation).

        Examples:
            ```python
            cleaned = session.clean_streaming_artifacts(
                recording_indices=[1], clean_ecg=True, clean_stim=True
            )
            print(cleaned["ecg_cleaning"]["gate_summaries"])
            ```
        """
        td_raw = self.extract_streaming_timedomain(
            modality=modality, recording_indices=recording_indices
        )
        return self.preprocess_timedomain(
            td_raw,
            reconstruct_virtual_rings=reconstruct_virtual_rings,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
            stim_freq_hz=stim_freq_hz,
            bandpass_hz=bandpass_hz,
            crop_sec=crop_sec,
            concatenate_gaps=concatenate_gaps,
        )

    def extract_brainsense_lfp(
        self,
        recording_indices: Sequence[int] | None = None,
        outlier_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Extract acute `2 Hz` / `20 Hz` on-chip `BrainSense LFP` & `mA`.

        Args:
            recording_indices: Optional 1-based `"Recording"` indices.
            outlier_threshold: Optional `IQR` outlier fence multiplier.

        Returns:
            Dictionary with `"records"` metadata rows and `"traces"` containing
            synchronized `TicksInSec`, `Left_LFP` / `Right_LFP` (`LSB / a.u.`),
            and `Left_mA` / `Right_mA` (`mA`).
        """
        raw_rows = self._model.get_brainsense_lfp_records()
        if not raw_rows:
            return {"records": [], "traces": []}
        indexed = [
            {**row, "Recording": idx + 1} for idx, row in enumerate(raw_rows)
        ]
        df = pd.DataFrame(indexed)
        if recording_indices is not None:
            idx_set = {int(idx) for idx in recording_indices}
            df = df[df["Recording"].isin(idx_set)].reset_index(drop=True)
            if df.empty:
                return {"records": [], "traces": []}
        traces = self._model.get_data(
            "BrainSense LFP",
            selected_records=df,
            outlier_threshold=outlier_threshold,
        )
        return {
            "records": df.to_dict(orient="records"),
            "traces": traces,
        }

    def compute_streaming_dose_response(
        self,
        recording_indices: Sequence[int] | None = None,
        target_band: tuple[float, float] = (13.0, 30.0),
        td_foi_mode: str = "programmed",
        td_custom_foi_hz: float | None = None,
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Compute acute `LFP vs. mA` titration dose-response curves.

        Isolates steady-state current plateaus (symmetric `1.5 s` post-switch
        transition trim), computes unbiased per-step `Mean ± SEM` and `Median`
        responses preserving non-monotonic enhancement (`< 0%`) and rebounds,
        and identifies `ED20` (`I_min` onset) and `ED75` (`I_max` plateau knee).

        Args:
            recording_indices: Optional 1-based `BrainSense` recording indices.
            target_band: Reference biomarker band `(low_hz, high_hz)` in `Hz`
                (default `(13.0, 30.0)`).
            td_foi_mode: `250 Hz` time-domain FOI source (`"programmed"`,
                `"fooof_peak"`, or `"custom"`).
            td_custom_foi_hz: Optional center frequency in `Hz` when
                `td_foi_mode == "custom"`.
            clean_ecg: Apply PATS cardiac subtraction upstream before `250 Hz`
                FOOOF / RMS evaluation.
            clean_stim: Apply PARRM stimulation artifact removal upstream before
                `250 Hz` FOOOF / RMS evaluation.

        Returns:
            List of per-recording, per-hemisphere dictionaries with `"key"`,
            `"hemisphere"`, and `"dose_response"` (`has_titration`, `steps`,
            `i_min_ma`, `i_max_ma`, and `td_250hz`).
        """
        band = (float(target_band[0]), float(target_band[1]))
        results: list[dict[str, Any]] = []
        td_recs = self._model.get_brainsense_timedomain_records()
        if isinstance(td_recs, pd.DataFrame) and not td_recs.empty:
            td_bundle = self.clean_streaming_artifacts(
                modality="BrainSense Streaming",
                recording_indices=recording_indices,
                clean_ecg=clean_ecg,
                clean_stim=clean_stim,
            )
            for rec in td_bundle["timedomain_data"]:
                r_key = str(rec.get("key", ""))
                for ch_name, ch_obj in rec.items():
                    if ch_name == "key" or not isinstance(ch_obj, dict):
                        continue
                    paired = ch_obj.get("PairedLfp")
                    if not isinstance(paired, dict) or not paired.get("points"):
                        continue
                    hemi = "Left" if "LEFT" in ch_name.upper() else "Right"
                    dr = DataProcessor.compute_streaming_dose_response(
                        paired_lfp=paired,
                        td_signal=ch_obj.get("TimeDomainData"),
                        fs_td=DataProcessor.safe_sample_rate_hz(
                            ch_obj.get("SampleRateInHz"), default=250.0
                        ),
                        target_band=band,
                        td_foi_mode=td_foi_mode,
                        td_custom_foi_hz=td_custom_foi_hz,
                    )
                    results.append(
                        {
                            "key": r_key,
                            "channel": ch_name,
                            "hemisphere": hemi,
                            "dose_response": dr,
                        }
                    )
            if results or recording_indices is not None:
                return results

        bundle = self.extract_brainsense_lfp(
            recording_indices=recording_indices
        )
        for rec in bundle["traces"]:
            sr = DataProcessor.safe_sample_rate_hz(
                rec.get("SampleRateInHz"), default=2.0
            )
            for hemi, l_col, m_col in (
                ("Left", "Left_LFP", "Left_mA"),
                ("Right", "Right_LFP", "Right_mA"),
            ):
                l_vals = rec.get(l_col) or ()
                m_vals = rec.get(m_col) or ()
                has_pair = any(v is not None for v in l_vals) and any(
                    v is not None for v in m_vals
                )
                if has_pair:
                    dr = DataProcessor.compute_streaming_dose_response(
                        lfp_vec=l_vals,
                        ma_vec=m_vals,
                        fs_lfp=sr,
                        target_band=band,
                        td_foi_mode=td_foi_mode,
                        td_custom_foi_hz=td_custom_foi_hz,
                    )
                    results.append(
                        {
                            "key": str(rec.get("key", "")),
                            "hemisphere": hemi,
                            "dose_response": dr,
                        }
                    )
        return results

    def analyze_streaming_fooof_bursts(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        freq_range: tuple[float, float] = (1.0, 40.0),
        target_band: tuple[float, float] = (13.0, 30.0),
        percentile_threshold: float = 75.0,
        aperiodic_mode: str = "fixed",
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Run `FOOOF` (`specparam`) `1/f` + peak fit and Tinkhauser bursts.

        Args:
            modality: `250 Hz` stream modality (default `"BrainSense
                Streaming"`).
            recording_indices: Optional 1-based recording indices.
            freq_range: Spectral fit range `(f_min, f_max)` in `Hz` (default
                `(1.0, 40.0)`).
            target_band: Target oscillation band `(f_low, f_high)` in `Hz`
                (default `(13.0, 30.0)`).
            percentile_threshold: Hilbert amplitude percentile cutoff for burst
                segmentation (default `75.0`).
            aperiodic_mode: `"fixed"` (no knee) or `"knee"`.
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            Per-channel list of dicts containing `fooof_global` (`offset`,
            `exponent`, `peaks`, `r2`, `bayes_factor`), `beta_peak`,
            `burst_rate_per_min`, `mean_duration_ms`, `prolonged_burst_pct`
            (`>= 400 ms`), and sliding-window peak trends.
        """
        td_data = self.extract_streaming_timedomain(
            modality=modality,
            recording_indices=recording_indices,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        return self._model.get_brainsense_beta_burst_data(
            td_data,
            params={
                "f_range": (float(freq_range[0]), float(freq_range[1])),
                "target_band": (float(target_band[0]), float(target_band[1])),
                "percentile_threshold": float(percentile_threshold),
                "aperiodic_mode": str(aperiodic_mode),
            },
        )

    def recommend_sensing_foi(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        freq_band: tuple[float, float] = (13.0, 30.0),
        nominal_stim_rate_hz: float | None = None,
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Recommend Percept `±2.5 Hz` sensing `FOI` & check folded aliases.

        Args:
            modality: `250 Hz` stream modality.
            recording_indices: Optional 1-based recording indices.
            freq_band: Candidate frequency search band `(f_low, f_high)` in
                `Hz` (default `(13.0, 30.0)`).
            nominal_stim_rate_hz: Optional active stimulation rate in `Hz`
                (e.g., `130.0` or `145.0`) to flag Nyquist-folded aliases
                colliding with `FOI ± 2.5 Hz`.
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            Per-channel list with `"key"`, `"channel"`, and `"recommendation"`
            (quantized Percept `FOI` in `Hz`, SNR in `dB`, and alias warnings).
        """
        band = (float(freq_band[0]), float(freq_band[1]))
        burst_items = self.analyze_streaming_fooof_bursts(
            modality=modality,
            recording_indices=recording_indices,
            target_band=band,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        out: list[dict[str, Any]] = []
        for item in burst_items:
            fg = item.get("fooof_global") or {}
            rec = DataProcessor.recommend_brainsense_foi_and_check_aliases(
                fg.get("freqs", []),
                fg.get("psd", []),
                peaks_list=fg.get("peaks"),
                nominal_stim_rate_hz=nominal_stim_rate_hz,
                fs=float(item.get("fs") or 250.0),
                freq_band=band,
            )
            out.append(
                {
                    "key": str(item.get("key", "")),
                    "channel": str(item.get("channel", "")),
                    "recommendation": rec,
                }
            )
        return out

    def compute_spectrogram(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        nperseg: int = 256,
        noverlap: int = 192,
        interval: int = 0,
        target_band: tuple[float, float] = (13.0, 30.0),
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Compute gap-aware `STFT` spectrograms on `250 Hz` LFP streams.

        Args:
            modality: `250 Hz` stream modality.
            recording_indices: Optional 1-based recording indices.
            nperseg: `STFT` window length in samples (`256` = `1.024 s` at
                `250 Hz`).
            noverlap: Overlap in samples (`192` = `75%` overlap).
            interval: Optional sub-interval index (`0` = full recording).
            target_band: Highlighted band `(f_low, f_high)` in `Hz`.
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            List of per-recording spectrogram dictionaries preserving `NaN`
            columns across packet-drop gaps.
        """
        td_data = self.extract_streaming_timedomain(
            modality=modality,
            recording_indices=recording_indices,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        return DataProcessor.prepare_brainsense_timedomain_spectrogram(
            td_data,
            nperseg=int(nperseg),
            noverlap=int(noverlap),
            interval=int(interval),
            target_band=(float(target_band[0]), float(target_band[1])),
        )

    def compute_scalogram(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        bandwidth: float = 1.5,
        center_freq: float = 1.0,
        interval: int = 0,
        target_band: tuple[float, float] = (13.0, 30.0),
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Compute Complex Morlet `CWT` scalograms (`cmorB-C`) on `250 Hz` LFP.

        Args:
            modality: `250 Hz` stream modality.
            recording_indices: Optional 1-based recording indices.
            bandwidth: Morlet time-decay bandwidth `B` (default `1.5`).
            center_freq: Normalized wavelet center freq `C` (default `1.0`).
            interval: Optional sub-interval index (`0` = full recording).
            target_band: Highlighted band `(f_low, f_high)` in `Hz`.
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            List of per-recording `CWT` scalogram matrices with segment-isolated
            cone-of-influence and gap handling.
        """
        td_data = self.extract_streaming_timedomain(
            modality=modality,
            recording_indices=recording_indices,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        return DataProcessor.prepare_brainsense_timedomain_scalogram(
            td_data,
            B=float(bandwidth),
            C=float(center_freq),
            interval=int(interval),
            target_band=(float(target_band[0]), float(target_band[1])),
        )

    def compute_cfc(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        low_freq: tuple[float, float] = (13.0, 30.0),
        high_freq: tuple[float, float] = (60.0, 120.0),
        n_bins: int = 18,
        method: str = "pac",
        window_sec: float = 4.0,
        step_sec: float = 0.5,
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> list[dict[str, Any]]:
        """Compute 1D sliding-window cross-frequency coupling (`PAC/PPC/AAC`).

        Args:
            modality: `250 Hz` stream modality.
            recording_indices: Optional 1-based recording indices.
            low_freq: Modulating phase frequency band `(f_low, f_high)` in `Hz`
                (default `(13.0, 30.0)`).
            high_freq: Modulated amplitude frequency band `(f_low, f_high)` in
                `Hz` (default `(60.0, 120.0)`).
            n_bins: Number of phase bins for Tort KL Modulation Index (`18` =
                `20°/bin`).
            method: Coupling metric: `"pac"`, `"ppc"`, or `"aac"`.
            window_sec: Sliding window duration in seconds (default `4.0`).
            step_sec: Sliding window step in seconds (default `0.5`).
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            List of per-recording sliding-window coupling trajectories.
        """
        td_data = self.extract_streaming_timedomain(
            modality=modality,
            recording_indices=recording_indices,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        self._model.update_cfc_params(
            {
                "low_freq": (float(low_freq[0]), float(low_freq[1])),
                "high_freq": (float(high_freq[0]), float(high_freq[1])),
                "n_bins": int(n_bins),
                "method": str(method),
                "interval": 0,
                "window_sec": float(window_sec),
                "step_sec": float(step_sec),
            }
        )
        return self._model.get_brainsense_cfc_data(td_data)

    def compute_pac_comodulogram(
        self,
        modality: str = "BrainSense Streaming",
        recording_indices: Sequence[int] | None = None,
        phase_range: tuple[float, float] = (4.0, 35.0),
        amp_range: tuple[float, float] = (45.0, 120.0),
        phase_step: float = 2.0,
        amp_step: float = 5.0,
        n_bins: int = 18,
        n_surrogates: int = 0,
        method: str = "pac",
        *,
        clean_ecg: bool = False,
        clean_stim: bool = False,
    ) -> dict[str, Any]:
        """Compute 2D cross-frequency coupling comodulogram (`PAC/PPC/AAC`).

        Args:
            modality: `250 Hz` stream modality.
            recording_indices: Optional 1-based recording indices.
            phase_range: Phase grid `(f_min, f_max)` in `Hz` (default
                `(4.0, 35.0)`).
            amp_range: Amplitude grid `(f_min, f_max)` in `Hz` (default
                `(45.0, 120.0)`).
            phase_step: Phase frequency grid step in `Hz` (default `2.0`).
            amp_step: Amplitude frequency grid step in `Hz` (default `5.0`).
            n_bins: Number of phase bins for Tort `MI` (default `18`).
            n_surrogates: Number of block time-shift surrogates (`> 0` returns
                `Z`-scored comodulograms; `0` returns raw `MI`).
            method: `"pac"`, `"ppc"`, or `"aac"`.
            clean_ecg: Pre-clean with `PATS` cardiac subtraction when `True`.
            clean_stim: Pre-clean with `PARRM` stim subtraction when `True`.

        Returns:
            Dictionary mapping each channel to its 2D `(amp_freqs ×
            phase_freqs)` comodulogram matrix and peak coordinates.
        """
        td_data = self.extract_streaming_timedomain(
            modality=modality,
            recording_indices=recording_indices,
            clean_ecg=clean_ecg,
            clean_stim=clean_stim,
        )
        return DataProcessor.prepare_2d_pac_comodulogram(
            td_data,
            phase_range=(float(phase_range[0]), float(phase_range[1])),
            amp_range=(float(amp_range[0]), float(amp_range[1])),
            phase_step=float(phase_step),
            amp_step=float(amp_step),
            n_bins=int(n_bins),
            z_score_norm=int(n_surrogates) > 0,
            n_surrogates=int(n_surrogates),
            smooth_sigma=0.0,
            method=str(method),
        )

    def rank_monopolar_contacts(
        self,
        preferred_modality: str = "",
        method: str = "comparison",
        feature_mode: str = "fooof_periodic_13_30",
        custom_band: tuple[float, float] = (13.0, 30.0),
        *,
        contact_scope: str = "auto",
        experimental_extensions_enabled: bool = False,
        selected_extension_protocol_id: str = "",
        strelow_variant: str | None = None,
        clean_ecg: bool = False,
        clean_stim: bool = False,
        therapeutic_windows: (
            Mapping[str, Sequence[Mapping[str, Any]]] | None
        ) = None,
    ) -> dict[str, Any]:
        """Rank directional (`1A–2C`) and ring (`0–3`) contacts via MCR v2.1.

        Args:
            preferred_modality: Optional OFF-stim source override (`"BrainSense
                Survey"`, `"Indefinite Streaming"`, or `"Calibration Tests"`;
                `""` auto-selects).
            method: `"comparison"` (multi-method consensus, default),
                `"behnke"`, `"strelow"`, `"busch"`, `"strelow_ring"`,
                `"muller_ring"`, or `"behnke_ring_normalized"`.
            feature_mode: `"fooof_periodic_13_30"` (default),
                `"fooof_periodic_13_35"`, `"raw_beta"`, `"burst_long_pct"`, or
                `"complexity_fallback"`.
            custom_band: Target oscillation band `(f_low, f_high)` in `Hz`
                (default `(13.0, 30.0)`).
            contact_scope: `"auto"`, `"directional_6"` (`1A–2C`, `/3`
                agreement), or `"ring_4"` (`0–3`, `/2` published or `/3` with
                experimental extension).
            experimental_extensions_enabled: Enable mode-compatible
                experimental extensions (`behnke_ring_normalized` in `ring_4`,
                dynamically expanding ring agreement `/2 -> /3`).
            selected_extension_protocol_id: Optional explicit protocol ID such
                as `"commonsense_behnke_derived_ring3_normalized_v1"`.
            strelow_variant: Optional `"endpoint_all"` or
                `"horizontal_only_2026"`.
            clean_ecg: Pre-clean survey waveforms with `PATS` when `True`.
            clean_stim: Pre-clean survey waveforms with `PARRM` when `True`.
            therapeutic_windows: Optional per-hemisphere bedside `mA` threshold
                lists (`{"Left": [{"Contact": "1B", "Effect_mA": 1.5,
                "SE_mA": 4.0}]}`; aliases `EffectThreshold_mA` /
                `SideEffectThreshold_mA` also accepted) to attach
                `"therapeutic_window_fusion"`.

        Returns:
            MCR v2.1 dictionary with `"hemispheres"` (`methods`, `agreement`,
            `top1_contact`, `top2_contact`, `contact_rows`, `fractional_split`,
            `adbs_compatibility`, `foi_recommendation`, `stability`, and
            optional `therapeutic_window_fusion`).

        Examples:
            ```python
            mcr = session.rank_monopolar_contacts(
                method="comparison",
                contact_scope="directional_6",
            )
            print(mcr["hemispheres"]["Left"]["agreement"])
            ```
        """
        td_records = self._model.extract_unfiltered_mcr_timedomain_records(
            preferred_mod=preferred_modality
        )
        if clean_ecg or clean_stim:
            td_records = self.preprocess_timedomain(
                td_records, clean_ecg=clean_ecg, clean_stim=clean_stim
            )["timedomain_data"]
        band = (float(custom_band[0]), float(custom_band[1]))
        mcr_params: dict[str, Any] = {
            "method": str(method),
            "feature_mode": str(feature_mode),
            "freq_band": band,
            "custom_band": band,
            "contact_scope": str(contact_scope),
            "experimental_extensions_enabled": bool(
                experimental_extensions_enabled
            ),
            "selected_extension_protocol_id": str(
                selected_extension_protocol_id
            ),
        }
        if strelow_variant is not None:
            mcr_params["strelow_variant"] = str(strelow_variant)
        res = self._model.get_brainsense_monopolar_review_data(
            td_records, params=mcr_params
        )
        if therapeutic_windows:
            hemispheres = res.get("hemispheres", {})
            for h_key, tw_rows in therapeutic_windows.items():
                if h_key in hemispheres:
                    hemispheres[h_key]["therapeutic_window_fusion"] = (
                        DataProcessor.fuse_mcr_with_therapeutic_window(
                            hemispheres[h_key].get("contact_rows", []),
                            [dict(r) for r in tw_rows],
                        )
                    )
        return res

    def analyze_impedance(self) -> dict[str, Any]:
        """Extract monopolar & bipolar contact impedance matrices (`Ω`).

        Returns:
            Dictionary of monopolar contact values, bipolar `Contact × Contact`
            matrices, chronological multi-visit trajectories, and low (`< 250
            Ω`), elevated (`3,000–4,000 Ω`), or high (`> 4,000 Ω`) review flags.
        """
        raw_imp = self._model.get_nested_field(
            self._model.json_data, self._model.FIELDS_TO_CHECK["Impedance"]
        )
        if not raw_imp:
            return {}
        return self._model.get_data("Impedance")

    def generate_emr_summary(self, clinician_notes: str = "") -> dict[str, Any]:
        """Generate structured plain-text EMR note & clinical section dict.

        Args:
            clinician_notes: Optional free-text clinical note appended verbatim.

        Returns:
            Dictionary containing `"emr_plain_text"` and structured hardware,
            stimulation, impedance, chronic residency, and MCR summary sections.
        """
        tl_data = self.prepare_timeline()
        export_ctx: dict[str, Any] = {
            "precomputed_plot_data": (
                {"LFP Timeline": {"lfp_log_plot_data": tl_data}}
                if tl_data
                else {}
            )
        }
        return DataProcessor.generate_clinical_emr_note_summary(
            model=self._model,
            export_context=export_ctx,
            clinician_notes=clinician_notes,
        )
