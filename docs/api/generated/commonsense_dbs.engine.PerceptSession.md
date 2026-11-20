# `commonsense_dbs.engine.PerceptSession`

```python
from commonsense_dbs import PerceptSession
```

::: commonsense_dbs.engine.PerceptSession
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: true
      show_root_toc_entry: false
      members: false

---

## Methods & Properties

<div class="cs-autosummary" markdown>

| Member | Summary |
|---|---|
| [`PerceptSession.from_files`](commonsense_dbs.engine.PerceptSession.from_files.md) | Load and chronologically merge one or more Percept JSON files. |
| [`PerceptSession.from_bytes`](commonsense_dbs.engine.PerceptSession.from_bytes.md) | Load one or more raw UTF-8 Percept JSON byte payloads in memory. |
| [`PerceptSession.from_dicts`](commonsense_dbs.engine.PerceptSession.from_dicts.md) | Load one or more already-parsed Percept JSON dictionaries. |
| [`PerceptSession.model`](commonsense_dbs.engine.PerceptSession.model.md) | Underlying `DataModel` instance for low-level domain access. |
| [`PerceptSession.json_data`](commonsense_dbs.engine.PerceptSession.json_data.md) | Merged and deduplicated Medtronic Percept JSON dictionary. |
| [`PerceptSession.available_modalities`](commonsense_dbs.engine.PerceptSession.available_modalities.md) | List canonical Percept modalities present in the loaded session. |
| [`PerceptSession.session_summary`](commonsense_dbs.engine.PerceptSession.session_summary.md) | Return structured patient, device, battery, lead, and triage info. |
| [`PerceptSession.export_merged_json`](commonsense_dbs.engine.PerceptSession.export_merged_json.md) | Serialize the merged/deduplicated Percept JSON dataset to bytes. |
| [`PerceptSession.compute_longitudinal_delta`](commonsense_dbs.engine.PerceptSession.compute_longitudinal_delta.md) | Compute cross-visit impedance drift (`Ω`) and therapy deltas. |
| [`PerceptSession.extract_group_history`](commonsense_dbs.engine.PerceptSession.extract_group_history.md) | Extract `Group History` (`Groups A–D`) settings and FFT spectra. |
| [`PerceptSession.prepare_timeline`](commonsense_dbs.engine.PerceptSession.prepare_timeline.md) | Extract unified 10-minute chronic `LFPTrendLogs` (`LSB / a.u.`). |
| [`PerceptSession.estimate_circadian_sleep_window`](commonsense_dbs.engine.PerceptSession.estimate_circadian_sleep_window.md) | Estimate patient low-LFP sleep trough via circular 2-state fit. |
| [`PerceptSession.compute_timeline_residency`](commonsense_dbs.engine.PerceptSession.compute_timeline_residency.md) | Compute Dual-Threshold LFP zone residency, bouts & `mA` coupling. |
| [`PerceptSession.propose_adbs_thresholds`](commonsense_dbs.engine.PerceptSession.propose_adbs_thresholds.md) | Compute empirical LFP baseline quantiles (`P_low`, `P50`, `P_high`). |
| [`PerceptSession.compute_event_lfp_response`](commonsense_dbs.engine.PerceptSession.compute_event_lfp_response.md) | Compute peri-event LFP response aligned to logged patient events. |
| [`PerceptSession.compute_circadian_heatmap`](commonsense_dbs.engine.PerceptSession.compute_circadian_heatmap.md) | Compute `24 h × day` circadian LFP heatmap and sensing epochs. |
| [`PerceptSession.extract_frequency_snapshots`](commonsense_dbs.engine.PerceptSession.extract_frequency_snapshots.md) | Extract on-chip `0–96.68 Hz` `LFP Frequency Snapshot Events` PSDs. |
| [`PerceptSession.list_streaming_recordings`](commonsense_dbs.engine.PerceptSession.list_streaming_recordings.md) | List selectable `250 Hz` time-domain recordings for `modality`. |
| [`PerceptSession.preprocess_timedomain`](commonsense_dbs.engine.PerceptSession.preprocess_timedomain.md) | Run virtual-ring, PATS ECG, PARRM stim, bandpass & crop stages. |
| [`PerceptSession.extract_streaming_timedomain`](commonsense_dbs.engine.PerceptSession.extract_streaming_timedomain.md) | Extract `250 Hz` LFP waveforms (`µV`) with optional denoising. |
| [`PerceptSession.clean_streaming_artifacts`](commonsense_dbs.engine.PerceptSession.clean_streaming_artifacts.md) | Denoise `250 Hz` streams and return both signals & QA diagnostics. |
| [`PerceptSession.extract_brainsense_lfp`](commonsense_dbs.engine.PerceptSession.extract_brainsense_lfp.md) | Extract acute `2 Hz` / `20 Hz` on-chip `BrainSense LFP` & `mA`. |
| [`PerceptSession.compute_streaming_dose_response`](commonsense_dbs.engine.PerceptSession.compute_streaming_dose_response.md) | Compute acute `LFP vs. mA` titration dose-response curves. |
| [`PerceptSession.analyze_streaming_fooof_bursts`](commonsense_dbs.engine.PerceptSession.analyze_streaming_fooof_bursts.md) | Run `FOOOF` (`specparam`) `1/f` + peak fit and Tinkhauser bursts. |
| [`PerceptSession.recommend_sensing_foi`](commonsense_dbs.engine.PerceptSession.recommend_sensing_foi.md) | Recommend Percept `±2.5 Hz` sensing `FOI` & check folded aliases. |
| [`PerceptSession.compute_spectrogram`](commonsense_dbs.engine.PerceptSession.compute_spectrogram.md) | Compute gap-aware `STFT` spectrograms on `250 Hz` LFP streams. |
| [`PerceptSession.compute_scalogram`](commonsense_dbs.engine.PerceptSession.compute_scalogram.md) | Compute Complex Morlet `CWT` scalograms (`cmorB-C`) on `250 Hz` LFP. |
| [`PerceptSession.compute_cfc`](commonsense_dbs.engine.PerceptSession.compute_cfc.md) | Compute 1D sliding-window cross-frequency coupling (`PAC/PPC/AAC`). |
| [`PerceptSession.compute_pac_comodulogram`](commonsense_dbs.engine.PerceptSession.compute_pac_comodulogram.md) | Compute 2D cross-frequency coupling comodulogram (`PAC/PPC/AAC`). |
| [`PerceptSession.rank_monopolar_contacts`](commonsense_dbs.engine.PerceptSession.rank_monopolar_contacts.md) | Rank directional (`1A–2C`) and ring (`0–3`) contacts via MCR v2.1. |
| [`PerceptSession.analyze_impedance`](commonsense_dbs.engine.PerceptSession.analyze_impedance.md) | Extract monopolar & bipolar contact impedance matrices (`Ω`). |
| [`PerceptSession.generate_emr_summary`](commonsense_dbs.engine.PerceptSession.generate_emr_summary.md) | Generate structured plain-text EMR note & clinical section dict. |

</div>
