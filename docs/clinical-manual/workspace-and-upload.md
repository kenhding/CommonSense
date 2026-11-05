# Workspace, Multi-JSON Upload & Layout

CommonSense is organized around a single-screen clinical cockpit designed to minimize scrolling, alert fatigue, and repetitive table setup during outpatient DBS programming visits.

---

## 1. Uploading Percept™ `.json` Session Files

Export one or more `ReportJson` `.json` files from the **Medtronic clinician programmer running the A610 application**, then drag them into the CommonSense upload area.

**Programmer terminology:** A610 identifies the clinician programmer application, not the tablet model. Medtronic lists CT900 as a tablet platform. Check the installed application version and regional device instructions when matching labels or settings. [Medtronic system components](https://europe.medtronic.com/uk-en/healthcare-professionals/products/neurological/deep-brain-stimulation-systems/percept-pc.html).

### Longitudinal Multi-JSON Merge
When you upload **multiple `.json` files from sequential visits** of the same patient:

- **Chronological Ordering & Deduplication:** CommonSense automatically sorts sessions by `SessionDate`, deduplicates overlapping 10-minute `LFPTrendLogs` bins (common when two clinic interrogations occur within Percept's rolling 35–60 day memory buffer), and merges `LfpFrequencySnapshotEvents`, `GroupHistory`, streaming passes, and `Impedance` measurements into one unified longitudinal record.
- **Patient & Serial-Number Mismatch Guard:** If two uploaded `.json` files contain mismatching `PatientId`, neurostimulator serial numbers, or lead models, CommonSense displays a prominent **Patient Mismatch Warning** before analysis so clinicians never accidentally pool two different patients.
- **Snapshot Reloading:** Uploading a previously exported CommonSense `.json` **Clinical Snapshot** restores the pruned dataset together with exact filter settings, selected recording rows, `PATS`/`PARRM` denoising toggles, and clinician notes.

---

## 2. Pre-Flight Session & Packet Integrity Triage

Immediately upon upload, CommonSense audits every recording stream before any spectral or clinical metric is computed:

| Integrity Check | What CommonSense Detects | Automated Safeguard |
|---|---|---|
| **Interrupted Session Flag** | **`AbnormalEnd = True`** (evaluated alongside **`FullyReadForSession = False`** and incomplete **`ReadAllStatus`** before reaching `COMPLETED`) in the Percept™ `.json` root metadata when a Clinician Programmer (`A610`) tablet telemetry session terminated prematurely or lost wireless link | Surfaces a session-level warning badge in the Pre-Flight Data Integrity summary while preserving all complete recordings written prior to interruption. |
| **Censored / Over-Range LFP Values** | Negative `LFPTrendLogs` / `LfpFrequencySnapshotEvents` entries (`< 0`), `4,294,967,295` (`2^32 − 1`) over-range `2 Hz` `BrainSenseLfp` packets, or `71,582,788` (`4,294,967,295 / 60`) scaled `10-min` bins written during stimulation blanking, amplifier saturation, recharging, or unilateral sensing (Medtronic plc, `UC202012929dEN`, p. 22) | Automatically excludes censored and over-range bins from trend medians, circadian heatmaps, event spectra, and `aDBS` percentile calculations. |
| **Expected Packet Count & Hardware Packet Timestamps (`250 Hz`)** | Discontinuities in **Expected Packet Count** (`GlobalPacketSizes` vs. `TimeDomainData` sample counts and `GlobalSequences` continuity) and **Hardware Packet Timestamps** (`TicksInMses` / `TicksInSec`, including exact unwrapping of the `15-bit` `3,276,800 ms` [`54.6 min`] `TicksInMsec` rollover; Thenaisie et al., 2021) across wireless drops and `~6–7 s` stimulation-switch pauses | Inserts explicit `NaN` gap boundaries rather than linearly interpolating across missing packets, preventing synthetic spectral artifacts. |
| **Lead Impedance Alerts** | Monopolar or bipolar contacts `< 250 Ω` (low / short review), `> 4,000 Ω` (high / open review), elevated `3,000 < Z ≤ 4,000 Ω`, or longitudinal shifts `abs(ΔZ) >= 400 Ω` | Displays a concise clinical triage banner distinguishing **active stimulation/sensing contacts** from **unused contacts**. |

!!! info "Understanding the Interrupted Session Flag (`AbnormalEnd = True`)"
    The **Interrupted Session Flag** in the Pre-Flight Data Integrity check directly reflects `"AbnormalEnd": true` (checked alongside `"FullyReadForSession": false` and incomplete `"ReadAllStatus"`) in the Medtronic Percept™ `.json` root metadata when a Clinician Programmer tablet telemetry session was terminated prematurely—for example, closing the programmer app without clicking *End Session* or losing the wireless communicator connection before full readout finished. Because completed telemetry records are serialized sequentially, **clinically valid packets and `100%`-complete `250 Hz` recordings already written prior to the interruption remain intact and usable**, whereas incomplete historical log transfers (`ReadAllStatus != COMPLETED`) or trailing truncated packet blocks (`TimeDomainData` shorter than `GlobalPacketSizes`) should be interpreted with caution.

---

## 3. Patient & Hardware Sidebar

The left sidebar remains visible throughout the session as an at-a-glance clinical anchor:

- **Patient & Target Summary:** Anonymised/loaded subject label, neurological indication (`PD`, `ET`, `Dystonia`, `OCD`, `Epilepsy`), anatomical target (`STN`, `GPi`, `VIM`), and IPG pocket location (`Chest Left` / `Chest Right` / `Abdomen`).
- **Neurostimulator & Battery Status:** Device model (`Percept PC` vs. `Percept RC`), recharge/battery state, and active therapy group (`Group A–D`).
- **Active Therapy & Sensing Card:** Current Left and Right stimulation configurations (active contacts, amplitude in `mA`, pulse width in `µs`, rate in `Hz`), active sensing dipole (`0–3`, `0–2`, `1–3`), center frequency (`FOI Hz`), and `cDBS` vs. `aDBS` mode.
- **Page Order, Language & Accessibility Footer:** Displays the live **Page Order** jump-link outline whenever multiple modalities are stacked, plus the synced **100% Offline Language Switcher (`EN · DE · 中文`)** (also accessible in the top-right header before upload) and the 1-line **Colorblind-Safe Mode** switch at the bottom of the sidebar.

---

## 4. Workflow Presets, Data Modalities & Navigation Modes

### 1-Click `Clinical Visit Workflow Preset` Bar
Directly above the modality selector, choose a clinical visit preset to automatically open the matching primary modalities and secondary sub-panels:

| Workflow Preset | Auto-Configured Workspace Panels |
|---|---|
| **`Custom Selection` (Default)** | Manual selection of any single modality or custom multi-modality stack. |
| **`Initial Monopolar Review`** | Opens **`Impedance`** + **`BrainSense Survey`** (or **`Indefinite Streaming`**) with **`Monopolar Review (MCR) & Lead Map`** pre-enabled. |
| **`Outpatient Follow-Up`** | Opens **`LFP Timeline`** (with **`Circadian Actigraphy Heatmap`**), **`LFP Frequency Snapshot Events`**, **`Group History`**, and **`Impedance`**. |
| **`aDBS Calibration & Audit`** | Opens **`LFP Timeline`**, **`BrainSense Streaming`**, **`Calibration Tests`**, and **`BrainSense LFP`**. |

### Focus Mode vs. `Stack Multiple Modalities`

=== "Focus Mode (`1-Click Switch`, Default)"

    Displays **one top-level data modality at a time** via **Choose Active Modality (`1-Click Switch`)** (only modalities actually present in your uploaded `.json` file are shown):

    1. **`LFP Timeline`** — Chronic `10-min` LFP trends (`Percept LFP LSB / a.u.`, where `1 LSB ≈ 0.01 µV²`), `cDBS` / `aDBS` residency, and peri-event trajectories *(secondary sub-panels under `View Additional Information`: **`Circadian Actigraphy Heatmap`**, **`Patient Event Frequency Snapshot Spectrum (PSD)`**)*
    2. **`LFP Frequency Snapshot Events`** — Patient-marked on-chip event spectra (`0–96.68 Hz` in `µVp`; `256-pt` [`0.98 Hz/bin`] in Sensing-Only / Dual-Threshold / Inverse modes or `64-pt` [`3.91 Hz/bin`] in Single-Threshold `aDBS`)
    3. **`BrainSense LFP`** — In-clinic `2 Hz` / `20 Hz` on-chip LFP band power (`LSB / a.u.`) and synchronized `mA` trace
    4. **`BrainSense Streaming`** — ON-stimulation `250 Hz` streaming (`µV`), `PATS` / `PARRM` denoising, and Dual-Tab `mA` Dose-Response
    5. **`Indefinite Streaming`** — Simultaneous 6-channel `250 Hz` ring streaming (`µV`) with `Virtual Ring (0-1, 1-2, 2-3)` Kirchhoff reconstruction
    6. **`BrainSense Survey`** — OFF-stimulation `15-channel` directional/ring survey (`µV`) with auto-grouped 3-pass selection
    7. **`Calibration Tests`** — `250 Hz` calibration pass recordings (`µV`)
    8. **`Impedance`** — **`Lead Contact Inspector`**, **`Bipolar Pair Matrix`**, and **`Multi-Visit Trajectory`** (`Ω`) tabs
    9. **`Group History`** — Longitudinal `Groups A–D` therapy and stimulation parameter history

    Inside any `250 Hz` time-domain modality (`4–7`), use **View Additional Information** to open secondary spectral sub-panels: **`Monopolar Review (MCR) & Lead Map`** *(restricted to OFF-stimulation multi-contact modalities: `BrainSense Survey`, `Indefinite Streaming`, `Calibration Tests`)*, **`Spectrogram`** (`STFT`), **`Scalogram`** (`Morlet CWT`), **`Aperiodic (1/f) & Peak Fit`** / **`Oscillatory Burst`** (`FOOOF` / `specparam` & `ms-specparam` **BIC Peak Model Selection**), and **`Cross-Frequency Coupling`** (`2D PAC` & time-resolved `CFC`).

=== "Ordered Stack Mode (`Stack Multiple Modalities`)"

    Enable **Stack Multiple Modalities** next to `Select Data Access` to pin **multiple modalities vertically on the same canvas** in the exact order you select them:

    - Displays a live **Page Order** outline card in the left sidebar with numbered jump links (`1 · Impedance`, `2 · LFP Timeline`, ...) so you can jump straight to any stacked section.
    - Turning **Stack Modalities** off closes all open modality sections and collapses inner **Additional Information** sub-panels back to a clean 1-click switcher state.
    - Works seamlessly even when toggled on before any modality is selected—picking your first modality immediately adds and renders it as `1 ·`.
    - All stacked panels are captured together in order when exporting a **Standalone `.html` Report**.

---

## 5. Interactive Recording Tables & Visual Accessibility

- **Recording Selection Tables (`AgGrid`):** Multi-pass streaming sessions (`BrainSenseTimeDomain`, `IndefiniteStreaming`, `LFPMontage`, `CalibrationTests`) are presented in compact, sortable tables showing recording timestamp, duration, channel, active `mA` / `Hz` / `µs` therapy snapshot, and packet integrity status.
- **Two-Layer Colorblind Accessibility:** Multi-line spectral overlays use the **Okabe–Ito** color-vision-safe qualitative palette by default (Wong, 2011), and a quiet 1-line **Colorblind-Safe Mode** toggle anchored at the bottom of the left sidebar switches all 2D heatmaps to **`Cividis`** (Nuñez et al., 2018) and remaps semantic red/green clinical zones to vermilion/bluish-teal.

---

## References

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618).
4. **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
