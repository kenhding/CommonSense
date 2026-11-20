# `commonsense_dbs.engine`

覆盖全部 10 类 Medtronic Percept JSON 数据模态的无界面会话门面类（`PerceptSession`）。

```python
from commonsense_dbs import PerceptSession
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`PerceptSession`](../generated/commonsense_dbs.engine.PerceptSession.md) | Headless session facade over single- or multi-visit Percept JSON data. |

</div>

## 会话构建、属性与跨随访导出

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`PerceptSession.from_files`](../generated/commonsense_dbs.engine.PerceptSession.from_files.md) | Load and chronologically merge one or more Percept JSON files. |
| [`PerceptSession.from_bytes`](../generated/commonsense_dbs.engine.PerceptSession.from_bytes.md) | Load one or more raw UTF-8 Percept JSON byte payloads in memory. |
| [`PerceptSession.from_dicts`](../generated/commonsense_dbs.engine.PerceptSession.from_dicts.md) | Load one or more already-parsed Percept JSON dictionaries. |
| [`PerceptSession.model`](../generated/commonsense_dbs.engine.PerceptSession.model.md) | Underlying `DataModel` instance for low-level domain access. |
| [`PerceptSession.json_data`](../generated/commonsense_dbs.engine.PerceptSession.json_data.md) | Merged and deduplicated Medtronic Percept JSON dictionary. |
| [`PerceptSession.available_modalities`](../generated/commonsense_dbs.engine.PerceptSession.available_modalities.md) | List canonical Percept modalities present in the loaded session. |
| [`PerceptSession.session_summary`](../generated/commonsense_dbs.engine.PerceptSession.session_summary.md) | Return structured patient, device, battery, lead, and triage info. |
| [`PerceptSession.export_merged_json`](../generated/commonsense_dbs.engine.PerceptSession.export_merged_json.md) | Serialize the merged/deduplicated Percept JSON dataset to bytes. |
| [`PerceptSession.compute_longitudinal_delta`](../generated/commonsense_dbs.engine.PerceptSession.compute_longitudinal_delta.md) | Compute cross-visit impedance drift (`Ω`) and therapy deltas. |
| [`PerceptSession.extract_group_history`](../generated/commonsense_dbs.engine.PerceptSession.extract_group_history.md) | Extract `Group History` (`Groups A–D`) settings and FFT spectra. |

</div>

## 慢性 10 分钟 LFP 时间轴、aDBS 驻留率与事件快照频谱

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`PerceptSession.prepare_timeline`](../generated/commonsense_dbs.engine.PerceptSession.prepare_timeline.md) | Extract unified 10-minute chronic `LFPTrendLogs` (`LSB / a.u.`). |
| [`PerceptSession.estimate_circadian_sleep_window`](../generated/commonsense_dbs.engine.PerceptSession.estimate_circadian_sleep_window.md) | Estimate patient low-LFP sleep trough via circular 2-state fit. |
| [`PerceptSession.compute_timeline_residency`](../generated/commonsense_dbs.engine.PerceptSession.compute_timeline_residency.md) | Compute Dual-Threshold LFP zone residency, bouts & `mA` coupling. |
| [`PerceptSession.propose_adbs_thresholds`](../generated/commonsense_dbs.engine.PerceptSession.propose_adbs_thresholds.md) | Compute empirical LFP baseline quantiles (`P_low`, `P50`, `P_high`). |
| [`PerceptSession.compute_event_lfp_response`](../generated/commonsense_dbs.engine.PerceptSession.compute_event_lfp_response.md) | Compute peri-event LFP response aligned to logged patient events. |
| [`PerceptSession.compute_circadian_heatmap`](../generated/commonsense_dbs.engine.PerceptSession.compute_circadian_heatmap.md) | Compute `24 h × day` circadian LFP heatmap and sensing epochs. |
| [`PerceptSession.extract_frequency_snapshots`](../generated/commonsense_dbs.engine.PerceptSession.extract_frequency_snapshots.md) | Extract on-chip `0–96.68 Hz` `LFP Frequency Snapshot Events` PSDs. |

</div>

## 250 Hz 时域波形、PATS/PARRM 伪迹去噪与急性 2 Hz 滴定

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`PerceptSession.list_streaming_recordings`](../generated/commonsense_dbs.engine.PerceptSession.list_streaming_recordings.md) | List selectable `250 Hz` time-domain recordings for `modality`. |
| [`PerceptSession.preprocess_timedomain`](../generated/commonsense_dbs.engine.PerceptSession.preprocess_timedomain.md) | Run virtual-ring, PATS ECG, PARRM stim, bandpass & crop stages. |
| [`PerceptSession.extract_streaming_timedomain`](../generated/commonsense_dbs.engine.PerceptSession.extract_streaming_timedomain.md) | Extract `250 Hz` LFP waveforms (`µV`) with optional denoising. |
| [`PerceptSession.clean_streaming_artifacts`](../generated/commonsense_dbs.engine.PerceptSession.clean_streaming_artifacts.md) | Denoise `250 Hz` streams and return both signals & QA diagnostics. |
| [`PerceptSession.extract_brainsense_lfp`](../generated/commonsense_dbs.engine.PerceptSession.extract_brainsense_lfp.md) | Extract acute `2 Hz` / `20 Hz` on-chip `BrainSense LFP` & `mA`. |
| [`PerceptSession.compute_streaming_dose_response`](../generated/commonsense_dbs.engine.PerceptSession.compute_streaming_dose_response.md) | Compute acute `LFP vs. mA` titration dose-response curves. |

</div>

## 频谱参数化 (FOOOF)、簇发、时频、跨频耦合、MCR v2.1 与阻抗

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`PerceptSession.analyze_streaming_fooof_bursts`](../generated/commonsense_dbs.engine.PerceptSession.analyze_streaming_fooof_bursts.md) | Run `FOOOF` (`specparam`) `1/f` + peak fit and Tinkhauser bursts. |
| [`PerceptSession.recommend_sensing_foi`](../generated/commonsense_dbs.engine.PerceptSession.recommend_sensing_foi.md) | Recommend Percept `±2.5 Hz` sensing `FOI` & check folded aliases. |
| [`PerceptSession.compute_spectrogram`](../generated/commonsense_dbs.engine.PerceptSession.compute_spectrogram.md) | Compute gap-aware `STFT` spectrograms on `250 Hz` LFP streams. |
| [`PerceptSession.compute_scalogram`](../generated/commonsense_dbs.engine.PerceptSession.compute_scalogram.md) | Compute Complex Morlet `CWT` scalograms (`cmorB-C`) on `250 Hz` LFP. |
| [`PerceptSession.compute_cfc`](../generated/commonsense_dbs.engine.PerceptSession.compute_cfc.md) | Compute 1D sliding-window cross-frequency coupling (`PAC/PPC/AAC`). |
| [`PerceptSession.compute_pac_comodulogram`](../generated/commonsense_dbs.engine.PerceptSession.compute_pac_comodulogram.md) | Compute 2D cross-frequency coupling comodulogram (`PAC/PPC/AAC`). |
| [`PerceptSession.rank_monopolar_contacts`](../generated/commonsense_dbs.engine.PerceptSession.rank_monopolar_contacts.md) | Rank directional (`1A–2C`) and ring (`0–3`) contacts via MCR v2.1. |
| [`PerceptSession.analyze_impedance`](../generated/commonsense_dbs.engine.PerceptSession.analyze_impedance.md) | Extract monopolar & bipolar contact impedance matrices (`Ω`). |
| [`PerceptSession.generate_emr_summary`](../generated/commonsense_dbs.engine.PerceptSession.generate_emr_summary.md) | Generate structured plain-text EMR note & clinical section dict. |

</div>
