---
hide:
  - navigation
  - toc
---

<div class="cs-hero" markdown>

<div class="cs-hero__eyebrow">Medtronic Percept™ PC / RC · User Manual · v{{ app_version }}</div>

# CommonSense

<p class="cs-hero__lead">
Clinical visualization, physics-based artifact subtraction, and longitudinal Adaptive DBS analytics for Deep Brain Stimulation programmer exports—designed for movement disorders neurologists, functional neurosurgeons, DBS nurses, and translational neurophysiologists.
</p>

<div class="cs-hero__actions" markdown>
[Installation & Launch](getting-started/installation.md){ .cs-btn .cs-btn--primary }
[5-Minute Demo Dataset Tour](getting-started/demo-tour.md){ .cs-btn .cs-btn--tonal }
[Open Live Web Demo ↗](https://percept-dbs-json.streamlit.app/){ .cs-btn .cs-btn--ghost target="_blank" }
</div>

<div class="cs-spec-strip">
  <div>
    <span class="cs-spec-item__k">Data Privacy</span>
    <span class="cs-spec-item__v">100% Local Offline (GDPR)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Supported Devices</span>
    <span class="cs-spec-item__v">Percept™ PC (B35200) & RC (B35300)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Lead Geometry</span>
    <span class="cs-spec-item__v">SenSight™ B33005 / B33015 & Quadripolar</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Signal Engines</span>
    <span class="cs-spec-item__v">PATS · PARRM · FOOOF · MCR v2.1 · Python/AI SDK</span>
  </div>
</div>

</div>

## Explore by Workflow

<div class="grid cards" markdown>

-   **:material-download-circle-outline: Installation & First Launch**

    ---

    Run CommonSense offline on Windows, macOS, or Linux hospital workstations with zero Python setup, or install the headless `commonsense_dbs` Python toolbox.

    [:octicons-arrow-right-24: Installation & Launch](getting-started/installation.md)

-   **:material-compass-outline: 3-Visit Clinical Demo Tour**

    ---

    Walk through a realistic bilateral STN patient journey across `cDBS` baseline, stepped `mA` titration, `aDBS` activation, and home fallback.

    [:octicons-arrow-right-24: 3-Visit Demo Dataset Tour](getting-started/demo-tour.md)

-   **:material-stethoscope: User Manual**

    ---

    Feature-by-feature clinical workflows with interactive controls, exact parameter tables, concise calculation methods, and white-paper citations.

    [:octicons-arrow-right-24: Open User Manual](clinical-manual/workspace-and-upload.md)

-   **:material-code-braces: Python Toolbox & Agent SDK (`commonsense_dbs`)**

    ---

    Run 100% of CommonSense's DSP & clinical pipelines headlessly (`0` UI dependencies) in Jupyter, cohort scripts, or `22` LLM/MCP function-calling tools.

    [:octicons-arrow-right-24: Python Toolbox & Agent SDK](technical/python-toolbox-and-api.md)

-   **:material-function-variant: Signal Physics & Validation**

    ---

    Inspect Percept dual-path hardware physics (`250 Hz µV` vs. `LSB/a.u.`), `PATS` / `PARRM` / `FOOOF` / `MCR` formulations, and `n = 420` hemisphere benchmarks.

    [:octicons-arrow-right-24: Technical & Methods](technical/methods-and-validation.md)

</div>

---

## Clinical Capabilities Matrix

| Clinical Stage | CommonSense Module | Key Clinical Questions Answered |
|---|---|---|
| **Session Triage & Multi-Visit Merge** | [Workspace & Integrity Check](clinical-manual/workspace-and-upload.md) | Was telemetry interrupted (**Interrupted Session Flag** / `AbnormalEnd`) or did wireless packets transfer cleanly (`GlobalPacketSizes`, `TicksInMses`)? How do LFP biomarkers and impedances evolve across clinic visits? |
| **Post-Op Contact Mapping** | [Directional Contact Ranking (`MCR`)](clinical-manual/directional-mcr-and-impedance.md) | Which directional segment (`1A–1C`, `2A–2C`) sits closest to the sweet-spot oscillation source? What `5%` current split and `0–2` / `1–3` sensing pair should be programmed? |
| **Signal Verification & Denoising** | [`250 Hz` Streaming & Denoising](clinical-manual/streaming-and-titration.md) | Is a low-beta peak genuine neural activity or a left-chest cardiac R-wave harmonic (`PATS`) or timer-quantized stimulation alias (`PARRM`)? |
| **Amplitude Titration & Biomarkers** | [Dose-Response, Aperiodic (`1/f`) & Peak Fit & `PAC`](clinical-manual/streaming-and-titration.md) | At what exact `mA` plateau (I<sub>min</sub> to I<sub>max</sub>) does stimulation suppress prolonged beta bursts (`>= 400 ms`) or shift `1/f`-separated peaks (`dB` above `1/f`, `FOOOF` / `specparam`) and `2D PAC`? |
| **Chronic Home Monitoring & `aDBS`** | [Chronic LFP Timeline & `aDBS`](clinical-manual/chronic-lfp-and-adbs.md) | How much waking time (`08:00–22:00`) is spent above, inside, or below **Upper / Lower LFP Thresholds** (`UpperLfpThreshold` / `LowerLfpThreshold`)? Did the patient switch to `cDBS` at home? How does LFP respond post-medication? |
| **Lead Safety & Session Archival** | [Impedance, Snapshots & Summary Reports](clinical-manual/reports-and-accessibility.md) | Are any contacts approaching open (`> 4,000 Ω`) or short (`< 250 Ω`) limits? Archive reloadable `.json` session snapshots, standalone `.html` summary reports, or `EN`/`DE`/`中文` parameter summaries. |

---

## 100% Local Processing & Clinical Data Privacy (GDPR)

!!! info "Zero Cloud Telemetry in Standalone Desktop Mode"
    When running the standalone desktop installer (Windows, macOS, Linux) or local Python deployment, **100% of JSON parsing, signal processing, and report generation executes locally in memory on your hospital workstation**. No patient identifiers, waveforms, or session files are ever transmitted to external servers.

    Even if an unexpected software exception occurs, CommonSense's optional [Zero-PHI Clinical Error Recovery](clinical-manual/reports-and-accessibility.md#5-zero-phi-clinical-error-recovery) deterministically strips all patient names, IDs, dates of birth, device serial numbers, timestamps, and file paths before presenting a transparent text preview for clinician inspection.

---

## Supported Hardware & Biomarker Presets

- **Neurostimulators:** Medtronic Percept™ PC (`B35200`) and Percept™ RC (`B35300`) (`ReportJson` `.json` exports)
- **Directional & Cylindrical Leads:** SenSight™ `B33005` (`0.5 mm`) & `B33015` (`1.5 mm` `1-3-3-1`), plus legacy quadripolar `3389`, `3387`, and `3391`
- **Oscillation Presets:** **Beta (`13–30 Hz`)**, **Low-Beta (`13–20 Hz`, PD Bradykinesia/Rigidity)**, **High-Beta (`20–30 Hz`)**, **Extended Beta (`13–35 Hz`)**, **Theta–Alpha (`4–12 Hz`, Dystonia / Tremor)**, **Theta (`4–8 Hz`, Dystonia / Tremor)**, **Finely-Tuned Gamma (`60–90 Hz`, Levodopa ON / Dyskinesia)**, and **Custom Band (`Hz`)**

---

*Developed by **Neural Engineering with Signal Analytics and Artificial Intelligence (NESA-AI)**, Department of Neurology, University Hospital Würzburg.*
