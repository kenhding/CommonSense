# 3-Visit Demo Dataset Tour

CommonSense ships with a built-in, **100% anonymised (Zero-PHI) 3-visit longitudinal bilateral STN dataset** (`DEMO_SUBJECT, STN_01`) so clinicians can test every diagnostic and programming workflow with a single click—no external `.json` file needed.

---

## Clinical Case Profile

- **Subject Placeholder:** `DEMO_SUBJECT, STN_01` (`PatientId: DEMO-STN-001`)
- **Lead & IPG Hardware:** Bilateral **STN** · Medtronic **SenSight™ `B33005`** (`1-3-3-1`, `0.5 mm` spacing) · **Percept™ RC (`B35300`)** implanted in **`CHEST_LEFT`**
- **Longitudinal Sensing Montage:** Constant bilateral **`1–3` (`19.53 Hz` Low-Beta)** across all three visits (`38` unique days spanning Month 1, Month 4, and Month 7), allowing direct cross-visit amplitude comparison without `FOI` reprogramming discontinuities.

```mermaid
flowchart LR
    V1["Visit 1 (Jan 2025)<br/>30-Ch Survey MCR<br/>60s Indefinite Stream<br/>8d Baseline cDBS"] --> V2["Visit 2 (Apr 2025)<br/>Stepped mA Titration<br/>PATS & PARRM Cleaning<br/>In-Clinic cDBS to aDBS"]
    V2 --> V3["Visit 3 (Jul 2025)<br/>Recalibrated Chronic aDBS<br/>48h Home cDBS Fallback<br/>Circadian & EMR Handoff"]
```

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/chronic_adbs_timeline.svg" alt="3-Visit Longitudinal cDBS to Dual-Threshold aDBS Timeline">
  </div>
  <figcaption>
    <strong>Figure 1 · Merged 3-Visit Longitudinal Clinical Trajectory (<code>DEMO_SUBJECT, STN_01</code>, Left STN <code>1–3</code>).</strong>
    Visit 1 establishes an open-loop <code>cDBS</code> baseline (unshaded); Visit 2 activates closed-loop <code>Dual-Threshold aDBS</code> (<code>[382, 969] a.u.</code>, shaded blue with emerald bounds); Visit 3 captures recalibrated chronic <code>aDBS</code> (<code>[409, 1,100] a.u.</code>) interrupted by a 48-hour outpatient fallback to constant <code>cDBS</code>.
  </figcaption>
</figure>

---

## Launching the Demo

1. Open CommonSense and locate the **Try Built-in Longitudinal STN Demo** card on the upload screen.
2. Leave **Demo Visit Scope** set to **`All 3 Visits — Full Longitudinal STN Showcase (Default)`** (or select `Visit 1`, `Visit 2`, or `Visit 3` to inspect a single appointment in isolation).
3. Click **`Load Demo Dataset`**.

CommonSense merges `demo_visit1_mapping.json`, `demo_visit2_titration_calibration.json`, and `demo_visit3_chronic_adbs.json` chronologically, runs the Pre-Flight Data Integrity check (**Interrupted Session Flag** [`AbnormalEnd` / `FullyReadForSession` / `ReadAllStatus`], **Expected Packet Count** [`GlobalPacketSizes` / `GlobalSequences`], and **Hardware Packet Timestamps** [`TicksInMses` / `TicksInSec`]), populates the **Patient & Hardware Sidebar**, and unlocks the 1-click **`Clinical Visit Workflow Preset`** bar (`Monopolar Review`, `Outpatient Follow-Up`, `aDBS Calibration & Audit`).

---

## Step 1 — Visit 1: Directional Contact Mapping (`MCR`) & Baseline `cDBS`

*(Tip: Click **`Monopolar Review`** in the `Clinical Visit Workflow Preset` bar to open Steps 1A–1B automatically.)*

### 1A. Inspect Hardware & Elevated Contact Impedance
1. Select **`Impedance`** under **Select Data Access** and inspect **`Lead Contact Inspector`** and **`Multi-Visit Trajectory`**.
2. Notice the safety triage alert flagging **Right Contact `3` (`3,480 Ω`)**—an elevated monopolar impedance on an unused dorsal ring—and a longitudinal **`+620 Ω`** shift on **Left `1B`** (`1,120 Ω` to `1,740 Ω`) by Visit 3, while all active stimulation and sensing contacts remain safely inside normal clinical bounds.

### 1B. Rank Directional Contacts from the 30-Channel Survey
1. Select **`BrainSense Survey`** (`Auto-Select Companion Survey Passes` automatically merges all 3 sequential passes into `15 Left + 15 Right` channels) and enable **`Monopolar Review (MCR) & Lead Map`** under **View Additional Information**.
2. Inspect the **Clinical Monopolar Review Summary Card**, **3D SenSight Lead Schematic**, and default **Method agreement** view (`Behnke 1/d²`, `Strelow 1/d`, `Busch Vertical×Ring` over `1A–2C`):
    - **Left STN:** Directional segment **`1B` (`#1`)** leads under `Strelow 1/d` and `Busch`, while `Behnke 1/d²` nominates **`1A`**, yielding **`2/3 methods agree`** on **`1B`** (`3/3 Level 1`); clinicians can switch between the multi-method comparison matrix and any individual published estimator (`Behnke`, `Strelow`, `Busch`), and the **`Medtronic Percept™ Tablet Programming & Sensing Action`** badge maps Level `1` stimulation to **`Sense 0–2`** (or Level `2` to **`Sense 1–3`**).
    - **Right STN:** Directional segment **`1A` (`#1`)** leads across all three directional estimators (`Behnke`, `Strelow`, and `Busch`) with **`3/3 methods agree`** on **`1A`**.
3. Review the **3D Center-of-Gravity & Fractional Current Steering (`5%` Programmer Steps)** split and `180° Phase Reversal` / `Within-Pass wPLI` checks, or expand **`Bedside Clinical Therapeutic Window (mA) & Side-Effect Fusion`** in Tab 1 to fuse LFP scores with bedside `mA` thresholds.

### 1C. Explore `60 s` Indefinite Streaming (`FOOOF`, Bursts & `PAC`)
1. Switch to **`Indefinite Streaming`** and select the Visit 1 `60 s` streaming session (`6` wide ring channels).
2. In the 4-column toolbar under **`Data Filters`**, enable **`Virtual Ring (0-1, 1-2, 2-3)`** to reconstruct adjacent local ring channels via Kirchhoff subtraction.
3. Under **View Additional Information**, enable **Aperiodic (`1/f`) & Peak Fit** & **Beta Bursts** (*`Oscillatory Burst & FOOOF Peak Trends`*)—optionally toggling **BIC Peak Model Selection** (`FOOOF` / `specparam`, Donoghue et al., 2020; `ms-specparam`)—to inspect `1/f`-separated periodic beta peaks (`19–25 Hz`, prominence up to `+15.9 dB` above `1/f`) and prolonged Tinkhauser bursts (`>= 400 ms`).
4. Enable **`Cross-Frequency Coupling`** to view the **2D Tort Modulation Index Comodulogram** (`13–30 Hz` phase modulating high-frequency amplitude).

---

## Step 2 — Visit 2: Unilateral `L` & `R` Titration, Clean Cardiac `PATS` Denoising & `aDBS` Activation

### 2A. `PATS` Cardiac ECG Subtraction Without Low-Frequency Bumps (`Rec 12 · 0-2-Left`)
1. Select **`BrainSense Streaming`** and pick **`Rec 12 · 0-2-Left`** (`167.5 s`, `110 Hz DBS`).
2. Observe the regular `75.7 bpm` cardiac QRS rhythm (`autocorr = 0.600`, `rr_cv = 0.063`) producing sharp `4–15 Hz` harmonic comb teeth in the raw spectrum without slow movement or drift bumps.
3. In the 4-column toolbar under **`Denoising Pipeline (Sequential)`** (where the zero-phase **`Bandpass Filter`** `1.0–100.0 Hz` is enabled by default):
    - Enable **`ECG Removal`** and expand **`ECG Artifact Suppression (PATS)`** to inspect all 3 screening tiers passing, raw vs. cleaned waveform (`−66.2%` variance reduction), QRS template, Welch PSD (collapsing every cardiac comb tooth onto a smooth `1/f` floor while preserving a `+6.1 dB` beta peak at `22.7 Hz`), and **`Before vs. After Spectrogram Comparison`**.

### 2B. `PARRM` Narrowband Stimulation Artifact Removal
1. Stay on **`Rec 12 · 0-2-Left`** (`110 Hz DBS` in-band stimulation line).
2. Enable **`Stimulation Artifact Removal`** in **`Denoising Pipeline (Sequential)`** and expand **`Stimulation Artifact Suppression (PARRM)`** to inspect sub-sample period-refined harmonic subtraction without notch-filter phase ringing.

### 2C. DBS-ON Changing-`mA` Dose-Response Titration (`Rec 1 · 0-2-Left` & `Rec 2 · 1-3-Right`)
1. Select **`Rec 1 · 0-2-Left`** (`354.2 s`, `125 Hz DBS`) or **`Rec 2 · 1-3-Right`** (`270.5 s`, `125 Hz DBS`) from the 12 bundled unilateral `BrainSense Streaming` titration recordings.
2. Scroll to **`Stimulation Dose-Response Beta Suppression`** and compare its two synchronized tabs across **`Rec 1 · Left` (`10` steps `0.00 → 3.50 mA`, `91.1%` peak suppression, I<sub>min</sub> = 1.00 mA, I<sub>max</sub> = 2.00 mA)** and **`Rec 2 · Right` (`7` steps `0.00 → 2.50 mA`, `93.5%` peak suppression, I<sub>min</sub> = 1.00 mA, I<sub>max</sub> = 1.50 mA)**:
    - **Tab 1 (`2 Hz On-Chip LFP [a.u. · 256-pt FFT]`):** Evaluates unbiased post-switch-trimmed step **Mean ± SEM** (`Step Median` shown in hover) on hardware narrowband accumulator samples.
    - **Tab 2 (`250 Hz Sensing Time-Domain LFP [µV_rms]`):** Evaluates `1.0 s` sliding RMS steady-state plateaus (`1.5 s` post-switch transients trimmed) and maps `µV_rms` landmarks back to equivalent Percept `a.u.` thresholds.
3. Switch **I<sub>min</sub> / I<sub>max</sub> Strategy** between **`LFP Curve Landmarks`** (`ED20` onset / `ED75` knee), **Peak Suppression Step as I<sub>max</sub>**, and **`Manual Clinician Step Selection`**.

---

## Step 3 — Visits 1–3 Merged: Chronic LFP Timeline & Adaptive DBS

Switch to **`LFP Timeline`** (or click the **`Outpatient Follow-Up`** workflow preset) to inspect all **6 contiguous `cDBS <-> Dual-Threshold Direct aDBS` therapy intervals** across the 7-month follow-up:

| Timeline Epoch | Therapy Mode | What to Observe on the Plot |
|---|---|---|
| **Jan 08 – Jan 15 (Visit 1)** | Pure `Group A` **`cDBS`** (`3.30 -> 3.80 mA` L / `2.30 mA` R) | Flat constant-current `mA` trace alongside afternoon **`Wearing-Off`** LFP surges and `Medication` event markers—motivating closed-loop therapy. |
| **Apr 01 – Apr 04 `16:24 UTC`** | Pre-Visit 2 **`cDBS`** run-in | `~3.4` days of continuous constant-current baseline immediately preceding the clinic appointment. |
| **Apr 04 `16:24 UTC` – Apr 15** | In-Clinic **`Dual-Threshold aDBS`** activation (`Group D`) | Step transition into closed-loop stimulation (`Left 2.50–4.00 mA` `[382, 969] a.u.`; `Right 1.30–3.30 mA` conservative wide `[709, 2,003] a.u.`) with blue background shading and active `mA` tracking. |
| **Jul 01 – Jul 08 `09:00 UTC`** | Recalibrated **`Dual-Threshold aDBS`** | Tightened Visit 3 thresholds (`Left [409, 1,100] a.u.`, `Right [305, 951] a.u.`) actively adapting to daytime beta fluctuations (`> 40%` daytime excursions on Right). |
| **Jul 08 `09:00` – Jul 10 `09:00 UTC`** | **`48h` Outpatient `cDBS` Fallback** | Following a patient-logged **`Dyskinesia`** event, the patient switches via handheld programmer to `Group A` `cDBS` for 48 hours (unshaded interval, flat `mA`, suppressed thresholds) before resuming `Group D` `aDBS`. |
| **Jul 10 `09:00` – Jul 15** | Resumed **`Dual-Threshold aDBS`** | Closed-loop dual-threshold tracking resumes cleanly through Visit 3 interrogation. |

Scroll down inside **Chronic LFP Timeline** to inspect:

- **Adaptive DBS Zone Residency & Open-Loop Baseline Quantiles:** Compare `Daytime Awake (08:00–22:00)` vs. `Nocturnal Sleep (22:00–08:00)` observed hardware zone residency across configured **Upper / Lower LFP Thresholds** (`UpperLfpThreshold` and `LowerLfpThreshold` in `Groups` / `SensingConfig`, in `Percept LFP a.u.`, where `1 LSB ≈ 0.01 µV²`; Medtronic plc, `UC202012929dEN`; Stanslaski et al., 2024). During unconfigured open-loop `cDBS` episodes, CommonSense displays pure descriptive baseline quantiles (`Awake P25 / P50 / P75` and nocturnal shift) rather than a tautological percentile simulation, with optional static `Custom Reference` cutoffs clearly labeled as historical bin counts (no closed-loop feedback model).
- **24-Hour Circadian Actigraphy Heatmap:** Confirm physiological nighttime beta suppression (`00:00–06:00` vs. `08:00–20:00`; van Rheede et al., 2022).
- **Peri-Event LFP Response (`-30` to `+90 min`):** Quantify post-medication LFP suppression aligned to patient-logged `Medication` events (Feldmann et al., 2021).
- **Patient Event Snapshot PSDs (`256-pt FFT`):** Overlay full `0–96.68 Hz` spectra (`µVp` peak magnitude) captured during `Wearing-Off`, `Good Motor State`, and `Dyskinesia` (18 bundled FFT snapshots; `Medication` entries are timestamped marker logs evaluated in Peri-Event LFP Response above).

---

## Step 4 — Export Session Snapshot, Summary Report, or Parameter Summary

1. Toggle **Colorblind-Safe Mode** at the bottom of the left sidebar to preview accessible Okabe–Ito semantic remapping (Wong, 2011) and `Cividis` 2D heatmaps (Nuñez et al., 2018).
2. Scroll to **Export Summary Report & Session Snapshot** at the bottom of the workspace:
    - Download a **Reloadable `.json` Session Snapshot** preserving exact filter, denoising, and threshold states for instant future reload.
    - Download a **Standalone Interactive `.html` Summary Report** for offline multidisciplinary DBS board review.
    - Optionally expand **Data Summary (`EN` / `DE` / `中文`)** to review or copy wrapped cross-modality stimulation, sensing, residency, titration, and impedance summaries in English, German, or Simplified Chinese.

---

## References

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
3. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
4. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169); **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
5. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
6. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
7. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
8. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
9. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
10. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
11. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
12. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
13. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618); **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
