# Headless Python Toolbox & Agent Function-Calling SDK (`commonsense_dbs`)

CommonSense ships as **both** an interactive clinical web workstation and a standalone, zero-UI Python package (**`commonsense_dbs`**). Every data-extraction, artifact-denoising, and clinical/DSP calculation across **all 10 Medtronic Percept™ JSON modalities** is available headlessly for Jupyter notebooks, multi-center batch pipelines, and LLM/MCP function-calling agents—producing **bit-identical results** to the clinical UI without importing `streamlit`, `plotly`, or `st_aggrid`.

---

## 1. Architecture & Two-Tier Installation

```mermaid
flowchart TB
    subgraph Consumers["Research, Batch & Agent Consumers"]
        NB["Jupyter / Cohort Python Scripts<br/>import commonsense_dbs as csd"]
        MCP["LLM / MCP Function-Calling Agents<br/>ENGINE_TOOL_SCHEMAS + invoke_engine_tool"]
        APP["Streamlit Clinical Workstation<br/>main.py + controller.py + views/*"]
    end

    subgraph SDK["Public Headless API (commonsense_dbs/)"]
        INIT["__init__.py (Top-level exports)"]
        ENG["engine.py (PerceptSession — 32 public members)"]
        TOOLS["tools_api.py (22 JSON-Schema tools + to_json_safe)"]
    end

    subgraph Core["Zero-UI Domain & DSP Engine (pip install -e .)"]
        MOD["model.py (DataModel: multi-JSON merge, gap audit, LRU caches)"]
        PROC["processor.py + dsp/* (Timeline, Streaming, PATS, PARRM, FOOOF/Bursts, TF, PAC/CFC, MCR v2.1, Impedance)"]
    end

    NB --> INIT --> ENG
    MCP --> TOOLS --> ENG
    ENG --> MOD --> PROC
    APP --> MOD
```

### Two-Tier Package Installation (`pyproject.toml`)

| Installation Mode | Command | Installed Dependencies | Target Environment |
|---|---|---|---|
| **Headless Python Toolbox (Core)** | `pip install -e .` | `numpy`, `scipy`, `pandas`, `PyWavelets`, `fooof`, `matplotlib` (**`0` web/UI libraries**) | HPC clusters, Jupyter notebooks, automated cohort pipelines, MCP servers |
| **Interactive Clinical Workstation** | `pip install -e ".[ui]"` | Core + `streamlit`, `plotly`, `streamlit-aggrid` | Desktop clinical review (`streamlit run main.py`) |

!!! tip "Strict Zero-UI Isolation Guarantee"
    Importing and executing `commonsense_dbs` never loads `streamlit`, `plotly`, or `st_aggrid` (verified in CI both via AST analysis and subprocess execution with `sys.modules["streamlit" | "plotly" | "st_aggrid"] = None`). Instead of `@st.cache_data`, `model.py` uses deterministic thread-safe bounded LRU caches (`OrderedDict` + `RLock` + `SHA-256` waveform hashing).

---

## 2. End-to-End Research & Agent Example Use Cases

### Use Case 1 · Multi-Patient Longitudinal Chronic `aDBS` Cohort Pipeline
Merge sequential Percept™ `.json` visits per patient, quantify daytime (`08:00–22:00`) vs. 24-hour Dual-Threshold residency, closed-loop `mA` output coupling (`I_min`/`I_max` pinning, nocturnal sleep `mA` reduction, hysteresis latch state), and circadian modulation into a tidy `pandas.DataFrame`:

```python
from pathlib import Path
import pandas as pd
import commonsense_dbs as csd

cohort_rows = []
for subj_dir in sorted(Path("cohort_exports").glob("sub-*")):
    json_files = sorted(subj_dir.glob("*.json"))
    session = csd.PerceptSession.from_files(json_files)

    res = session.compute_timeline_residency(awake_hours=(8, 22))
    circ = session.compute_circadian_heatmap(bin_minutes=10)

    for hemi, h_res in res["hemispheres"].items():
        awake = h_res.get("daytime_awake") or {}
        amp = h_res.get("amp_coupling") or {}
        c_hemi = (circ["heatmap"].get("hemispheres") or {}).get(hemi, {})
        cohort_rows.append(
            {
                "subject": subj_dir.name,
                "hemisphere": hemi,
                "operating_regime": h_res.get("operating_regime"),
                "adbs_duty_cycle_pct": h_res.get("adbs_duty_cycle_pct"),
                "awake_above_upper_pct": awake.get("pct_above"),
                "awake_in_zone_pct": awake.get("pct_between"),
                "awake_below_lower_pct": awake.get("pct_below"),
                "awake_mean_ma": amp.get("awake_mean_ma"),
                "sleep_reduction_pct": amp.get("sleep_reduction_pct"),
                "latch_state": amp.get("latch_state"),
                "circadian_day_night_delta_pct": c_hemi.get("pct_delta"),
            }
        )

df_cohort = pd.DataFrame(cohort_rows)
df_cohort.to_csv("chronic_adbs_cohort_summary.csv", index=False)
```

### Use Case 2 · `250 Hz` Artifact Denoising (`PATS` + `PARRM`) → `FOOOF`, Beta Bursts, `FOI` & `2D PAC`
Clean left-chest cardiac QRS harmonics (`PATS`) and folded high-frequency stimulation aliases (`PARRM`), inspect cleaning QA diagnostics, and run `FOOOF` (`specparam`), Tinkhauser beta bursts, sensing `FOI` alias checks, and `2D PAC`:

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    "demo_data/demo_visit2_titration_calibration.json"
)

# 1. Inspect available 250 Hz recordings (BrainSense Streaming, Survey, Indefinite, Calibration)
recs = session.list_streaming_recordings("BrainSense Streaming")
rec_id = [recs[0]["Recording"]]

# 2. Run PATS cardiac + PARRM stimulation subtraction & inspect QA diagnostics
cleaned = session.clean_streaming_artifacts(
    modality="BrainSense Streaming",
    recording_indices=rec_id,
    clean_ecg=True,
    clean_stim=True,
)
print("ECG gate:", cleaned["ecg_cleaning"]["gate_summaries"])
print("PARRM diagnostics:", cleaned["stim_cleaning"]["diagnostics"])

# 3. Run FOOOF (1/f + periodic peaks), Beta Bursts, FOI check & 2D PAC on cleaned streams
bursts = session.analyze_streaming_fooof_bursts(
    recording_indices=rec_id,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
    clean_ecg=True,
    clean_stim=True,
)
foi = session.recommend_sensing_foi(
    recording_indices=rec_id,
    nominal_stim_rate_hz=130.0,
    clean_ecg=True,
    clean_stim=True,
)
pac_2d = session.compute_pac_comodulogram(
    recording_indices=rec_id,
    phase_range=(13.0, 35.0),
    amp_range=(60.0, 120.0),
    n_surrogates=100,
    clean_ecg=True,
    clean_stim=True,
)
```

### Use Case 3 · Post-Op Directional (`1A–2C`) & Ring (`0–3`) Contact Ranking (`MCR v2.1`) + `TW` Fusion
Evaluate published directional consensus (`3/3` across Behnke 2025, Strelow 2022, Busch 2023), switch to `4 Rings (0–3)` with opt-in experimental normalized Behnke ring adaptation (`3/3 (incl. Experimental)`), and fuse LFP rankings with bedside therapeutic windows (`mA`):

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files("demo_data/demo_visit1_mapping.json")

# 1. Standard 6-Segment Directional Consensus (/3) + Ranked Bedside TW Fusion
mcr_seg = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
)
left_seg = mcr_seg["hemispheres"]["Left"]
print(
    "6-Segment #1:",
    left_seg["top1_contact"],
    left_seg["agreement"]["presentation_label"],
)

mcr_tw = session.rank_monopolar_contacts(
    method="behnke",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
    therapeutic_windows={
        "Left": [
            {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 4.2},
            {"Contact": "1B", "Effect_mA": 1.8, "SE_mA": 3.6},
        ]
    },
)
print("TW Fusion:", mcr_tw["hemispheres"]["Left"]["therapeutic_window_fusion"])

# 2. 4-Ring Scope (0-3) with Experimental Normalized Behnke Ring Extension (/2 -> /3)
mcr_ring = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="ring_4",
    experimental_extensions_enabled=True,
)
print(
    "4-Ring Agreement:",
    mcr_ring["hemispheres"]["Left"]["agreement"]["presentation_label"],
)
```

### Use Case 4 · Acute Stepped `mA` Dose–Response & Empirical `aDBS` Threshold Calibration

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    [
        "demo_data/demo_visit2_titration_calibration.json",
        "demo_data/demo_visit3_chronic_adbs.json",
    ]
)

# Acute 2 Hz BrainSense LFP -> Unbiased step Mean ± SEM & ED20 (I_min) / ED75 (I_max) landmarks
dose_curves = session.compute_streaming_dose_response(target_band=(13.0, 30.0))
for item in dose_curves:
    dr = item["dose_response"]
    if dr.get("has_titration"):
        print(
            item["hemisphere"],
            "I_min:",
            dr.get("i_min_ma"),
            "I_max:",
            dr.get("i_max_ma"),
        )

# Descriptive chronic waking baseline quantiles (P25 / P50 / P75 — historical reference only)
proposal = session.propose_adbs_thresholds(
    lower_pct=25.0, upper_pct=75.0, waking_only=True
)
print(proposal["hemispheres"])
```

### Use Case 5 · LLM / MCP Function-Calling Agent Integration (`ENGINE_TOOL_SCHEMAS`)
Expose all `22` deterministic DSP & clinical tools to OpenAI, Gemini, Anthropic, or an MCP server with guaranteed `allow_nan=False` JSON safety and waveform preview truncation:

```python
import json
import commonsense_dbs as csd

# 1. Pass JSON-Schema definitions to your LLM / MCP server
tools = csd.list_engine_tools()  # 22 strict JSON-Schema tool definitions

# 2. Stateful execution (reuse pre-loaded PerceptSession across multiple agent turns)
session = csd.PerceptSession.from_files(
    ["demo_data/demo_visit3_chronic_adbs.json"]
)
resp = csd.invoke_engine_tool(
    "compute_event_lfp_response",
    arguments={"event_filter": "Medication", "regime_filter": "adbs"},
    session=session,
    max_array_len=256,
)
payload_json = json.dumps(
    resp, allow_nan=False
)  # Guaranteed valid JSON (no NaN/Inf)

# 3. Stateless execution (pass file_paths directly inside arguments)
stateless_resp = csd.invoke_engine_tool(
    "inspect_session",
    arguments={"file_paths": ["demo_data/demo_visit1_mapping.json"]},
)
```

---

## 3. Complete `PerceptSession` Function-by-Function Reference

All methods below live on `commonsense_dbs.PerceptSession` (`commonsense_dbs/engine.py`).

### 3.1 Session Loading, Metadata, Longitudinal Delta & Export

| Function / Property | Parameters & Defaults | Returns | Typical Usage & Clinical Purpose |
|---|---|---|---|
| `PerceptSession.from_files(paths)` | `paths: str \| Path \| Sequence[str \| Path]` | `PerceptSession` | Load 1 or multiple Percept `.json` files from disk, chronologically sort by `SessionDate`, and deduplicate overlapping `LFPTrendLogs`.<br>`sess = csd.PerceptSession.from_files(["v1.json", "v2.json"])` |
| `PerceptSession.from_bytes(payloads, file_names=None)` | `payloads: bytes \| Sequence[bytes]`, `file_names: Sequence[str] \| None = None` | `PerceptSession` | Construct a session directly from raw in-memory UTF-8 JSON bytes (e.g., encrypted archive streams or web uploads). |
| `PerceptSession.from_dicts(payloads, file_names=None)` | `payloads: Mapping \| Sequence[Mapping]`, `file_names: Sequence[str] \| None = None` | `PerceptSession` | Construct a session from pre-parsed Python `dict` payloads or synthetic test fixtures. |
| `session.model` *(property)* | — | `DataModel` | Direct access to the underlying `DataModel` instance for advanced internal queries. |
| `session.json_data` *(property)* | — | `dict[str, Any]` | Merged, deduplicated Percept JSON dictionary. |
| `session.available_modalities()` | — | `list[str]` | List present modalities among the 9 selectable clinical views (`"LFP Timeline"`, `"BrainSense Survey"`, `"Impedance"`, etc.). |
| `session.session_summary()` | — | `dict[str, Any]` | Returns `loaded_files`, `available_modalities`, `patient_info`, `device_info`, `battery_info`, `lead_config`, `session_integrity` (`AbnormalEnd` & packet checks), and `triage_alerts`. |
| `session.export_merged_json(indent=None)` | `indent: int \| None = None` | `bytes` | Serialize the merged multi-visit Percept JSON dictionary into UTF-8 bytes (`indent=2` for human-readable archival). |
| `session.compute_longitudinal_delta()` | — | `dict[str, Any]` | Compute visit-to-visit monopolar/bipolar impedance drift (`ΔΩ`, flagging `>= 400 Ω`) and stimulation parameter shifts (`mA`, `µs`, `Hz`) across merged files. |
| `session.extract_group_history()` | — | `dict[str, Any]` | Returns `{"records": [...], "spectra": [...]}` for `Group History` (`Groups A–D` longitudinal parameters, `aDBS` bounds, and stored FFT spectra). |
| `session.analyze_impedance()` | — | `dict[str, Any]` | Extract monopolar values (`Ω`), bipolar `Contact × Contact` matrices, multi-visit trajectories, and `< 250 Ω` / `3,000–4,000 Ω` / `> 4,000 Ω` review flags. |
| `session.generate_emr_summary(clinician_notes="")` | `clinician_notes: str = ""` | `dict[str, Any]` | Generate `"emr_plain_text"` and structured hardware, stimulation, impedance, chronic residency, and MCR clinical sections. |

### 3.2 Chronic `10-Min` `LFP Timeline`, `aDBS` Residency, Circadian & Event Snapshots

| Function | Parameters & Defaults | Returns | Typical Usage & Clinical Purpose |
|---|---|---|---|
| `session.prepare_timeline(...)` | `selected_dates: Sequence[str] \| None = None`, `outlier_threshold: float \| None = None`, `gap_threshold_hours: float = 0.5`, `utc_offset_minutes: int \| None = None` | `list[dict[str, Any]]` | Extract unified 10-minute `LFPTrendLogs` (`Percept LFP LSB / a.u.`) and `mA` traces per hemisphere, excluding firmware-censored values (`< 0`, `71,582,788`) and inserting `NaN` breaks across gaps `>= gap_threshold_hours`. |
| `session.estimate_circadian_sleep_window(...)` | `selected_dates=None`, `utc_offset_minutes=None`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `dict[str, Any]` | Fit a reliability-gated circular 2-state low-LFP sleep trough (`reliable`, `awake_hours`, `sleep_start_hour`, `wake_hour`, `r2`, `drop_pct`, `n_days`) across multi-day `10-min` LFP logs. |
| `session.compute_timeline_residency(...)` | `selected_dates=None`, `custom_thresholds=None`, `awake_hours=(8, 22)`, `x_range=None`, `allowed_intervals=None`, `explicit_window=False` | `dict[str, Any]` | Quantify 24h, daytime awake (`08:00–22:00`), and sleep zone counts (`pct_below`, `pct_between`, `pct_above`), `adaptive_bouts`, mixed `cDBS + aDBS` duty cycle, `amp_coupling` (`I_min`/`I_max` pinning `%`, `sleep_reduction_pct`, `latch_state`), and descriptive baseline quantiles (`is_unconfigured_baseline`, `baseline_scope`, `baseline_p25`/`p50`/`p75`/`iqr`). `custom_thresholds` performs static historical bin counting only (no closed-loop feedback model). |
| `session.propose_adbs_thresholds(...)` | `selected_dates=None`, `lower_pct=25.0`, `upper_pct=75.0`, `awake_hours=(8, 22)`, `waking_only=True`, `explicit_window=False` | `dict[str, Any]` | Compute descriptive daytime waking baseline LFP quantiles (`P_low`, `P50`, `P_high` in `a.u.`, unskewed by nocturnal sleep beta drop). Historical distribution summary only — does not model post-adjustment closed-loop LFP feedback. |
| `session.compute_event_lfp_response(...)` | `selected_dates=None`, `event_filter=None`, `window_min=(-30, 90)`, `pre_window_min=(-10, 0)`, `post_window_min=(30, 70)`, `regime_filter="all"` | `dict[str, Any]` | Align chronic LFP around patient-logged events (`"Medication"`, `"Wearing-Off"`, `"Dyskinesia"`), comparing baseline (`-10..0 min`) vs. post-event (`+30..+70 min`) stratified by `"all"`, `"cdbs"`, or `"adbs"`. |
| `session.compute_circadian_heatmap(...)` | `selected_dates=None`, `bin_minutes: int = 10`, `window_hours: dict[str, tuple[int, int]] \| None = None` | `dict[str, Any]` | Fold chronic LFP onto a `Date × Clock-Hour` actigraphy matrix (`day_median`, `night_median`, `% Day–Night Delta`) plus `distribution_shifts` (`P10–P90` LFP & `mA` episode/circadian shifts + `tuning_summary`) and per-hemisphere `sensing_epochs`. |
| `session.extract_frequency_snapshots(...)` | `event_name_filter: str \| None = None` | `dict[str, Any]` | Extract on-chip `0–96.68 Hz` `LFP Frequency Snapshot Events` PSDs (`µVp`, auto-resolving `256-pt` `0.98 Hz/bin` vs. `64-pt` `3.91 Hz/bin` modes). |

### 3.3 `250 Hz` Time-Domain Waveforms, Artifact Cleaning & Acute `2 Hz` Titration

| Function | Parameters & Defaults | Returns | Typical Usage & Clinical Purpose |
|---|---|---|---|
| `session.list_streaming_recordings(modality="BrainSense Streaming")` | `modality: str` (`"BrainSense Streaming"`, `"Indefinite Streaming"`, `"BrainSense Survey"`, `"Calibration Tests"`) | `list[dict[str, Any]]` | List 1-based `"Recording"` indices, timestamps, channels, durations (`s`), active DBS parameters, and packet integrity badges. |
| `session.preprocess_timedomain(td_data, ...)` | `td_data`, `*, reconstruct_virtual_rings=False`, `clean_ecg=False`, `clean_stim=False`, `stim_freq_hz=None`, `bandpass_hz=None`, `bandpass_order=3`, `crop_sec=None`, `concatenate_gaps=False` | `dict[str, Any]` | Run sequential Kirchhoff virtual rings → `PATS` cardiac subtraction → `PARRM` stim removal → zero-phase Butterworth bandpass → interval cropping on already-extracted `td_data`. |
| `session.extract_streaming_timedomain(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `stitch=False`, `outlier_threshold=None`, `*, reconstruct_virtual_rings=False`, `clean_ecg=False`, `clean_stim=False`, `stim_freq_hz=None`, `bandpass_hz=None`, `crop_sec=None`, `concatenate_gaps=False` | `list[dict[str, Any]]` | Extract `250 Hz` waveforms (`µV`), optionally stitching multi-pass sessions with `NaN` packet-drop boundaries and running full `PATS`/`PARRM`/bandpass/crop preprocessing in 1 call. |
| `session.clean_streaming_artifacts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz=None`, `bandpass_hz=None`, `crop_sec=None`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `dict[str, Any]` | 1-call denoiser returning `"timedomain_data"` together with `"ecg_cleaning"` (`PATS` 3-tier gate, R-peaks, `%` variance removed) and `"stim_cleaning"` (`PARRM` cycle period in `ms`/samples & `dB` attenuation). |
| `session.extract_brainsense_lfp(...)` | `recording_indices: Sequence[int] \| None = None`, `outlier_threshold: float \| None = None` | `dict[str, Any]` | Extract acute in-clinic `2 Hz` / `20 Hz` on-chip `BrainSense LFP` (`LSB / a.u.`) and synchronized `Left_mA` / `Right_mA` traces. |
| `session.compute_streaming_dose_response(...)` | `recording_indices=None`, `target_band=(13.0, 30.0)`, `td_foi_mode="programmed"`, `td_custom_foi_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Evaluate stepped or continuous `mA` ramps via causal `3.0 s` block attribution (`>= 6 s` guarantees plateau tick; `< 3 s/step` sweeps binned as `◇`), all-sample `Mean ± SEM` (zero smoothing), and non-degenerate `I_min < I_max` (`Upper > Lower`). |

### 3.4 Spectral Parameterization (`FOOOF`), Bursts, `STFT`/`CWT`, `PAC`/`CFC` & `MCR v2.1`

| Function | Parameters & Defaults | Returns | Typical Usage & Clinical Purpose |
|---|---|---|---|
| `session.analyze_streaming_fooof_bursts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_range=(1.0, 40.0)`, `target_band=(13.0, 30.0)`, `percentile_threshold=75.0`, `aperiodic_mode="fixed"`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Fit Median-Welch + `FOOOF` (`1/f` exponent/offset, periodic peak `CF`/`PW`/`BW`, `R²`, `BF_01`) and quantify Tinkhauser Hilbert bursts (`bursts/min`, mean/median/P90 `ms`, prolonged `>= 400 ms %`). |
| `session.recommend_sensing_foi(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_band=(13.0, 30.0)`, `nominal_stim_rate_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Recommend optimal quantized Percept `±2.5 Hz` sensing center frequency (`FOI Hz`), verify SNR `>= 1.2 dB`, and check for Nyquist-folded stimulation alias collisions. |
| `session.compute_spectrogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `nperseg=256`, `noverlap=192`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Compute gap-safe `STFT` spectrograms (`1.024 s` window, `75%` overlap at `250 Hz`), preserving `NaN` columns across dropped-packet gaps. |
| `session.compute_scalogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `bandwidth=1.5`, `center_freq=1.0`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Compute segment-isolated Complex Morlet `CWT` (`cmor1.5-1.0`) time-frequency scalograms. |
| `session.compute_cfc(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `low_freq=(13.0, 30.0)`, `high_freq=(60.0, 120.0)`, `n_bins=18`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Compute 1D sliding-window cross-frequency coupling (`"pac"`, `"ppc"`, or `"aac"`) over contiguous finite segments. |
| `session.compute_pac_comodulogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `phase_range=(4.0, 35.0)`, `amp_range=(45.0, 120.0)`, `phase_step=2.0`, `amp_step=5.0`, `n_bins=18`, `n_surrogates=0`, `method="pac"`, `*, clean_ecg=False`, `clean_stim=False` | `dict[str, Any]` | Compute 2D Tort KL Modulation Index comodulograms with sideband-preserving bandwidths (`BW_A >= 2 * f_phase`) and optional block time-shift surrogate `Z`-scores (`n_surrogates=100`). |
| `session.rank_monopolar_contacts(...)` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `custom_band=(13.0, 30.0)`, `*, contact_scope="auto"`, `experimental_extensions_enabled=False`, `selected_extension_protocol_id=""`, `strelow_variant=None`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows=None` | `dict[str, Any]` | Full MCR v2.1 ranking across `directional_6` (`Behnke 2025`, `Strelow 2022`, `Busch 2023` -> `/3`) and `ring_4` (`Strelow Ring`, `Muller 2025` -> `/2`, or `/3` with `behnke_ring_normalized`), returning consensus status, `#1`/`#2` contacts, `5%` fractional split, `0–2`/`1–3` sensing readiness, sliding-window stability, and optional `therapeutic_window_fusion`. |

---

## 4. Complete `ENGINE_TOOL_SCHEMAS` (`22` Agent Tools) Reference

All `22` tools in `commonsense_dbs.ENGINE_TOOL_SCHEMAS` (`commonsense_dbs/tools_api.py`) accept an optional `"file_paths": list[str]` property (for stateless execution) or an in-memory `session=PerceptSession(...)` via `invoke_engine_tool(tool_name, arguments, session=..., max_array_len=512)`:

| # | Tool Name | Schema Arguments (in addition to optional `file_paths`) | Maps To |
|---|---|---|---|
| 1 | `inspect_session` | *(none)* | `session.session_summary()` |
| 2 | `compute_longitudinal_delta` | *(none)* | `session.compute_longitudinal_delta()` |
| 3 | `extract_group_history` | *(none)* | `session.extract_group_history()` |
| 4 | `compute_timeline_residency` | `awake_start_hour=8`, `awake_end_hour=22`, `explicit_window=False`, `custom_thresholds` | `session.compute_timeline_residency(...)` |
| 5 | `estimate_circadian_sleep_window` | `utc_offset_minutes`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `session.estimate_circadian_sleep_window(...)` |
| 6 | `propose_adbs_thresholds` | `lower_pct=25.0`, `upper_pct=75.0`, `awake_start_hour=8`, `awake_end_hour=22`, `waking_only=True` | `session.propose_adbs_thresholds(...)` |
| 7 | `compute_event_lfp_response` | `event_filter`, `regime_filter="all"` (`"all" \| "cdbs" \| "adbs"`) | `session.compute_event_lfp_response(...)` |
| 8 | `compute_circadian_heatmap` | `bin_minutes=10`, `window_hours` | `session.compute_circadian_heatmap(...)` |
| 9 | `extract_frequency_snapshots` | `event_name_filter` | `session.extract_frequency_snapshots(...)` |
| 10 | `list_streaming_recordings` | `modality="BrainSense Streaming"` (`4` `250 Hz` modalities) | `session.list_streaming_recordings(...)` |
| 11 | `clean_streaming_artifacts` | `modality`, `recording_indices`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz`, `bandpass_low_hz`, `bandpass_high_hz`, `crop_start_sec`, `crop_end_sec`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `session.clean_streaming_artifacts(...)` |
| 12 | `extract_brainsense_lfp` | `recording_indices` | `session.extract_brainsense_lfp(...)` |
| 13 | `compute_streaming_dose_response` | `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `td_foi_mode="programmed"`, `td_custom_foi_hz`, `clean_ecg=False`, `clean_stim=False` | `session.compute_streaming_dose_response(...)` |
| 14 | `recommend_sensing_foi` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `nominal_stim_rate_hz`, `clean_ecg=False`, `clean_stim=False` | `session.recommend_sensing_foi(...)` |
| 15 | `analyze_streaming_fooof_bursts` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `percentile_threshold=75.0`, `clean_ecg=False`, `clean_stim=False` | `session.analyze_streaming_fooof_bursts(...)` |
| 16 | `compute_spectrogram` | `modality`, `recording_indices`, `nperseg=256`, `noverlap=192`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_spectrogram(...)` |
| 17 | `compute_scalogram` | `modality`, `recording_indices`, `bandwidth=1.5`, `center_freq=1.0`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_scalogram(...)` |
| 18 | `compute_cfc` | `modality`, `recording_indices`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `clean_ecg=False`, `clean_stim=False` | `session.compute_cfc(...)` |
| 19 | `compute_pac_comodulogram` | `modality`, `recording_indices`, `method="pac"`, `n_surrogates=0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_pac_comodulogram(...)` |
| 20 | `rank_monopolar_contacts` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `contact_scope="auto"`, `experimental_extensions_enabled=False`, `strelow_variant`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows` | `session.rank_monopolar_contacts(...)` |
| 21 | `analyze_impedance` | *(none)* | `session.analyze_impedance()` |
| 22 | `generate_emr_summary` | `clinician_notes=""` | `session.generate_emr_summary(...)` |

---

## 5. Stateless Array-Level DSP Usage (Without Percept JSON Files)

Researchers working with external LFP recordings (e.g., BrainVision, EDF, NWB, or custom NumPy arrays) can call CommonSense's stateless DSP modules directly from `commonsense_dbs`:

```python
import numpy as np
from commonsense_dbs import (
    DataProcessor,
    fooof_analyzer,
    pats,
    stim_artifact_remover,
)

fs = 250.0
raw_lfp_uv = np.random.default_rng(42).normal(0.0, 5.0, size=15000)

# 1. PATS ECG screening & state-space cardiac template subtraction
gate = pats.preflight_ecg_gate(raw_lfp_uv, fs=fs)
pats_out = pats.run_pats(raw_lfp_uv, gate["r_peaks"], fs=fs)

# 2. PARRM sub-sample stimulation period estimation & periodic kernel removal
parrm_out = stim_artifact_remover.run_parrm(
    pats_out["clean_signal"], fs=fs, stim_freq_hz=130.0
)

# 3. Median-Welch + FOOOF (1/f + Gaussian peaks) & Tinkhauser Beta Bursts
freqs, psd = fooof_analyzer.compute_robust_welch_psd(
    parrm_out["clean_signal"], fs=fs
)
fit = fooof_analyzer.fit_fooof(freqs, psd, f_range=(2.0, 45.0), opt_model="bic")
bursts = fooof_analyzer.quantify_beta_bursts_and_trends(
    parrm_out["clean_signal"],
    fs=fs,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
)

# 4. Direct spatial MCR estimators on custom bipolar feature dictionaries
muller_res = DataProcessor.compute_muller_ring_level_estimates(
    {"01": 12.4, "02": 18.1, "03": 9.5, "12": 24.0, "13": 15.2, "23": 8.7},
    lead_model_or_pitch="B33005",
)
```

For standalone Autosummary API pages across every `commonsense_dbs`, `dsp`, and `core` class and function, see [**API Reference**](../api/index.md).
