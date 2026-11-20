# Summary Reports, Session Snapshots & Accessibility

At the conclusion of an outpatient programming review or multidisciplinary case conference, scroll to **Export Summary Report & Session Snapshot** at the bottom of the workspace to archive your session as a reloadable `.json` session snapshot, a standalone interactive `.html` summary report, or an optional plain-text parameter summary.

---

## 1. Reloadable `.json` Session Snapshots (Primary State Archive)

Optionally enter multi-line session & follow-up notes in **`Optional Session & Follow-Up Notes (embedded in Session Snapshot & Summary Report)`**, then click **`Export Session Snapshot (.json — Reloadable in App)`** to save a compact, reproducible session file:

- **Pruned Signal Footprint:** Retains only the active/selected recordings alongside compact `float64` signal buffers (`core/report_exporter.py`) and exact UI widget state (`snapshot_ui_state`, selected AgGrid rows, `PATS` / `PARRM` denoising settings, custom `aDBS` thresholds, and optional session notes).
- **Instant Exact Reload:** Dragging a `.json` Session Snapshot back onto CommonSense's upload area restores the exact visual workspace in seconds—ideal for longitudinal follow-up comparisons, multidisciplinary DBS boards, or teaching libraries.

---

## 2. Standalone Interactive `.html` Summary Report

Click **Export Read-Only Summary Report (`.html`)** to compile a **single, self-contained `.html` file** containing:

- Escaped patient/session metadata cards, lead geometry, and active therapy summary
- Every interactive **Plotly** chart rendered during your session (preserving zoom, hover tooltips, legend toggles, and active **Colorblind-Safe Mode** styling)
- Read-only configuration badges documenting the exact filter cutoffs, `FOOOF` settings, `PATS` / `PARRM` flags, and hardware `aDBS` / reference thresholds used to produce each figure

Colleagues can open the `.html` file in any standard desktop browser completely offline—no CommonSense or Python installation required.

---

## 3. Cross-Modality Data Summary (`EN` / `DE` / `中文`)

When running CommonSense on a clinical workstation where you want to paste exact hardware, stimulation, chronic residency, and acute bedside titration numbers into your documentation without manual re-typing from the Medtronic tablet:

1. Expand **Data Summary (`EN` / `DE` / `中文`)** beneath the two primary export buttons.
2. Choose **English (`EN`)**, **German (`DE` *Deutsche Zusammenfassung*)**, or **Simplified Chinese (`ZH` *中文病历参数摘要*)** (automatically pre-selected to match your active UI language).
3. By default, **Data Summary** stays live-synced across all modalities (even if you stack, reorder, or close individual panels) with full line wrapping enabled (`wrap_lines=True`). Click the **Copy** icon in the top-right corner to paste active stimulation (`Contacts`, `mA`, `µs`, `Hz`, `Δ mA`), monopolar impedances (`Ω`), `LFP Timeline` residency (day/night + sleep schedule + patient events), `ON-State BrainSense Streaming` titration & bedside therapeutic range/side-effects, `MCR` rankings, and patient/clinician notes.
4. Click **`Append to Data Summary`** inside **Patient & Clinical Context Note** (Timeline) to push contextual observations into the bottom notes log, click **`Update Data Summary`** inside **ON-State Therapeutic Range & Side-Effect Log** (BrainSense Streaming) to sync titration/side-effect thresholds into the dedicated ON-State Streaming section, or toggle **`Edit Summary Draft`** to customize the wrapped summary text before copying or `.html` export (with **`Reset to Live Sync`** and stale-telemetry detection).

*(For detailed visit-to-visit contact impedance trajectories and `ΔΩ` tables, use **`Impedance -> Multi-Visit Trajectory`** directly in the main workspace.)*

---

## 4. Offline Multilingual Interface (`EN` · `DE` · `中文`) & Visual Accessibility

### 100% Offline Clinical UI Localization (`EN` · `DE` · `中文`)
Use the **Language (`EN` · `DE` · `中文`)** switch in the top-right header (before upload) or in the left sidebar footer (during analysis) to switch the entire interface, Plotly chart labels, `.html` report headers, and clinical parameter summaries between **English**, **German (*Deutsch*)**, and **Simplified Chinese (*简体中文*)**:

- **Zero Network Calls & Instant Cache Preservation:** Backed by local static JSON catalogs (`assets/locales/`), switching languages updates the UI and figures in `< 1 ms` without recomputing `PATS`, `PARRM`, `FOOOF`, `MCR`, `CWT`, or `PAC` pipelines.
- **Cross-Language `.json` Snapshot Compatibility:** Internal Percept modality keys and exported `.json` Session Snapshots remain language-independent—a Snapshot saved in German or Chinese opens seamlessly on an English workstation (and vice versa) in the recipient's active UI language.

### Colorblind-Safe Mode (`Okabe–Ito` + `Cividis`)
Roughly `8%` of male clinicians and researchers have red–green color vision deficiency (deuteranomaly/protanomaly). CommonSense implements a **two-layer accessibility design** (`core/plot_style.py`):

1. **Accessible-by-Default Multi-Line Traces (Always Active):** Multi-channel PSDs (`MCR`, Event Snapshots), `FOOOF` overlays, and `PATS` inspector curves use the *Nature Methods* **Okabe–Ito** qualitative palette (`#0072B2`, `#D55E00`, `#009E73`, `#CC79A7`, `#E69F00`, `#56B4E9`; Wong, 2011) paired with line-dash cycling beyond 8 traces.
2. **One-Switch `Colorblind-Safe Mode` (Left Sidebar Footer):** Toggle **Colorblind-Safe Mode** at the bottom of the left sidebar (`Patient & Hardware` panel) to:
    - Seed all **2D Continuous Heatmaps** (`STFT` Spectrograms, `CWT` Scalograms, `2D PAC`, `Circadian Actigraphy`, and `MCR` matrices) to **`Cividis`** (Nuñez et al., 2018), guaranteeing monotonic luminance contrast even in grayscale printouts.
    - Remap semantic red/green clinical zones across the **Chronic LFP Timeline**, **Dual-Threshold Residency** cards, and **3D Lead & Axial SVGs** to Okabe–Ito **Vermilion (`#D55E00`)**, **Bluish-Teal (`#009E73`)**, and **Cool Blue (`#0072B2`)** (Wong, 2011).
    - Pair color with pure centered anatomical contact IDs (`1B`, `2A`) and explicit `Rank #1` legend/inspector badges rather than cluttered on-lead symbols.

Your **Colorblind-Safe Mode** state is preserved inside exported `.json` Session Snapshots and standalone `.html` summary reports.

---

## 5. Zero-PHI Clinical Error Recovery

If a corrupted `.json` export or unexpected edge case triggers an error inside a visualization panel (`core/diagnostics.py`):

1. **Panel-Scoped Isolation:** CommonSense catches the exception inside that single panel so the rest of your clinical session (timeline, impedance, snapshot/HTML export) continues running without losing unsaved work.
2. **Deterministic Zero-PHI Scrubber (`scrub_zero_phi_text`):** Before showing any diagnostic traceback or optional bug-report payload, CommonSense strips all patient names, IDs, dates of birth, hospital/clinician strings, device serial numbers, calendar dates, filenames, and local OS username paths—retaining only structural array shapes (`shape=(15000,)`, `dtype=float64`) and anonymized stack line numbers.
3. **Full Clinician Transparency:** Nothing is ever sent automatically. You can inspect the exact anonymized `JSON` diagnostic payload on screen before choosing whether to download it or submit an optional developer issue.

---

## References

1. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618).
2. **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
