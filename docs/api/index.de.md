# API-Referenz

Übersicht aller öffentlichen Python-Module von CommonSense. Wählen Sie ein Modul für die kompakte **Autosummary-Funktionstabelle** und klicken Sie auf eine Klasse oder Funktion für deren eigene Parameter- und Beispielseite. Praxisnahe Komplettbeispiele finden Sie im [**Python-Toolbox- & Agenten-SDK-Leitfaden**](../technical/python-toolbox-and-api.md).

---

## 1. Headless-Python-Toolbox & Agenten-SDK (`commonsense_dbs`)

<div class="cs-autosummary" markdown>

| Modul | Kurzbeschreibung | Einträge |
|---|---|---|
| [`commonsense_dbs.engine`](commonsense_dbs-engine/index.md) | Objektorientierte UI-freie Sitzungs-Fassade über alle 10 Medtronic Percept JSON-Modalitäten (`PerceptSession`). | `33` |
| [`commonsense_dbs.tools_api`](commonsense_dbs-tools_api/index.md) | OpenAI- / Gemini- / MCP-kompatible JSON-Schema-Tool-Registry (`22` Tools), Dispatcher und `allow_nan=False`-Serialisierer. | `3` |

</div>

---

## 2. Signalverarbeitungs-Kernmodule (`dsp`)

<div class="cs-autosummary" markdown>

| Modul | Kurzbeschreibung | Einträge |
|---|---|---|
| [`dsp.timeline`](dsp-timeline/index.md) | Chronische 10-Minuten-`LFPTrendLogs`-Verweildauer, `cDBS + aDBS`-Stratifizierung, zirkadiane Heatmaps und Peri-Ereignis-Verläufe. | `10` |
| [`dsp.streaming`](dsp-streaming/index.md) | `250 Hz`-Paketintegritätsprüfung, virtuelle Kirchhoff-Ringe, `PATS`/`PARRM`-Steuerung und gestufte `mA`-Dosis-Wirkungs-Analyse. | `9` |
| [`dsp.pats`](dsp-pats/index.md) | Probabilistic Adaptive Template Subtraction (`PATS`) Kalman-RTS-Zustandsraum-Engine zur kardialen EKG-Artefaktbereinigung. | `6` |
| [`dsp.stim_artifact_remover`](dsp-stim_artifact_remover/index.md) | Period-based Artifact Reconstruction and Removal Method (`PARRM`) und Schmalband-Scanner für gefaltete Stimulationsaliase. | `7` |
| [`dsp.fooof_analyzer`](dsp-fooof_analyzer/index.md) | Ausreißerrobustes Median-Welch-PSD, `1/f`- & Gauß-Peak-Anpassung (`FOOOF` / `ms-specparam`) und Tinkhauser-Hilbert-Burst-Engine. | `4` |
| [`dsp.monopolar_review`](dsp-monopolar_review/index.md) | Direktionales (`1A–2C`) und ringbasiertes (`0–3`) Monopolares Kontaktranking (`MCR v2.1`), Methodenabgleich und `FOI`-Prüfung. | `12` |
| [`dsp.time_frequency`](dsp-time_frequency/index.md) | Lückensichere Kurzzeit-Fourier-Spektrogramme (`STFT`) und segmentisolierte komplexe Morlet-Wavelet-Skalogramme (`CWT`). | `3` |
| [`dsp.pac_cfc`](dsp-pac_cfc/index.md) | Tort-Kullback-Leibler-Modulationsindex (`PAC` / `PPC` / `AAC`) im Gleitfenster und `2D`-Surrogat-normierte Komodulogramme. | `3` |
| [`dsp.device_lead`](dsp-device_lead/index.md) | Monopolare/bipolare Elektrodenimpedanzen (`Ω`), longitudinale Drifts (`ΔΩ`) und UI-freie Klartext-EMR-Zusammenfassungen. | `4` |

</div>

---

## 3. Berichts-/Snapshot-Export & Zero-PHI-Diagnostik (`core`)

<div class="cs-autosummary" markdown>

| Modul | Kurzbeschreibung | Einträge |
|---|---|---|
| [`core.report_exporter`](core-report_exporter/index.md) | Pruned-Dataset-Export, wiederladbare `.json`-Sitzungs-Snapshots, interaktive Offline-`.html`-Zusammenfassungsberichte & EMR-Texte. | `5` |
| [`core.diagnostics`](core-diagnostics/index.md) | Deterministischer Zero-PHI-Text-Scrubber und Flight-Recorder-Diagnosepaket-Generator. | `2` |

</div>
