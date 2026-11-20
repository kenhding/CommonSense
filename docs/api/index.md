# API Reference

Browse CommonSense's public Python modules below. Click any module to view its **Autosummary Function & Class Table**, then click any function or method to open its standalone parameter, return-value, and usage reference page. For end-to-end cohort & AI-agent workflows, see the [**Python Toolbox & Agent SDK Guide**](../technical/python-toolbox-and-api.md).

---

## 1. Headless Python Toolbox & Agent SDK (`commonsense_dbs`)

<div class="cs-autosummary" markdown>

| Module | Description | Entries |
|---|---|---|
| [`commonsense_dbs.engine`](commonsense_dbs-engine/index.md) | Object-oriented headless session facade across all 10 Medtronic Percept JSON modalities (`PerceptSession`). | `33` |
| [`commonsense_dbs.tools_api`](commonsense_dbs-tools_api/index.md) | OpenAI / Gemini / MCP JSON-Schema tool registry (`22` tools), dispatcher, and strict `allow_nan=False` serializer. | `3` |

</div>

---

## 2. Core Signal-Processing Modules (`dsp`)

<div class="cs-autosummary" markdown>

| Module | Description | Entries |
|---|---|---|
| [`dsp.timeline`](dsp-timeline/index.md) | Chronic 10-minute `LFPTrendLogs` residency, mixed `cDBS + aDBS` stratification, circadian heatmaps, and peri-event trajectories. | `10` |
| [`dsp.streaming`](dsp-streaming/index.md) | `250 Hz` packet-integrity auditing, Kirchhoff virtual rings, `PATS`/`PARRM` orchestration, and stepped `mA` dose-response. | `9` |
| [`dsp.pats`](dsp-pats/index.md) | Probabilistic Adaptive Template Subtraction (`PATS`) Kalman-RTS state-space cardiac ECG artifact removal engine. | `6` |
| [`dsp.stim_artifact_remover`](dsp-stim_artifact_remover/index.md) | Period-based Artifact Reconstruction and Removal Method (`PARRM`) and narrowband folded stimulation alias scanner. | `7` |
| [`dsp.fooof_analyzer`](dsp-fooof_analyzer/index.md) | Outlier-resistant Median-Welch PSD, `1/f` + Gaussian peak fitting (`FOOOF` / `ms-specparam`), and Tinkhauser Hilbert burst engine. | `4` |
| [`dsp.monopolar_review`](dsp-monopolar_review/index.md) | Directional (`1A–2C`) and ring (`0–3`) Monopolar Contact Review (`MCR v2.1`), consensus agreement, `5%` steering, and `FOI` check. | `12` |
| [`dsp.time_frequency`](dsp-time_frequency/index.md) | Gap-safe Short-Time Fourier Transform (`STFT`) spectrograms and segment-isolated Complex Morlet Wavelet (`CWT`) scalograms. | `3` |
| [`dsp.pac_cfc`](dsp-pac_cfc/index.md) | Tort Kullback-Leibler Modulation Index (`PAC` / `PPC` / `AAC`) sliding trajectories and `2D` surrogate-normalized comodulograms. | `3` |
| [`dsp.device_lead`](dsp-device_lead/index.md) | Monopolar/bipolar electrode impedance matrices (`Ω`), multi-visit drift deltas (`ΔΩ`), and headless plain-text EMR note synthesis. | `4` |

</div>

---

## 3. Summary Report Export & Zero-PHI Diagnostics (`core`)

<div class="cs-autosummary" markdown>

| Module | Description | Entries |
|---|---|---|
| [`core.report_exporter`](core-report_exporter/index.md) | Pruned dataset builder, reloadable `.json` session snapshots, offline interactive `.html` summary reports, and EMR summaries. | `5` |
| [`core.diagnostics`](core-diagnostics/index.md) | Deterministic Zero-PHI text scrubber and flight-recorder diagnostic crash envelope builder. | `2` |

</div>
