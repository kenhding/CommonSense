# Chronic LFP Timeline & Adaptive DBS (`aDBS`)

The **Chronic LFP Timeline** module analyzes out-of-clinic **10-minute `LFPTrendLogs`**, **stimulation amplitude (`mA`) traces**, **patient-logged events**, and **`LfpFrequencySnapshotEvents`** recorded continuously by the Percept™ neurostimulator over weeks to months at home.

---

## 1. Bilateral 10-Minute LFP & Stimulation Amplitude Timeline

For each hemisphere (Left and Right), CommonSense aligns chronic LFP band power (**`Percept LFP LSB / a.u.`**, summed across FFT bins inside the clinician-selected `FOI ± 2.5 Hz` `5 Hz` band, where **`1 LSB ≈ 0.01 µV²`**; Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021) with concurrent delivered stimulation current (`mA`) and programmed therapy groups (`Groups A–D`) via a compact **5-Column Timeline Workbench Toolbar** (`Scope / Episode Comparison`, `Time Window`, `Data Filters`, `Event Markers`, and `Chart Layers`):

- **Gap-Aware Longitudinal Plotting & Multi-Day Gap Collapse:** Multi-visit interrogation gaps (`> 4.0 h` session gap threshold by default) are broken cleanly via `NaN` / `None` gap markers rather than connected by misleading straight lines, and **Chart Layers -> `Collapse multi-day gaps (>48h)`** compresses multi-month pauses between visits onto a compact axis.
- **Censored Value & Outlier Protection:** Firmware-censored or over-range bins (`< 0`, `4,294,967,295`, or `71,582,788` written during stimulation blanking, amplifier saturation, recharging, or unilateral sensing; Medtronic plc, `UC202012929dEN`, p. 22) are automatically excluded, and **`Data Filters`** provides date-range cropping plus an optional **`1.5× IQR` outlier fence** to suppress transient movement spikes while preserving genuine wearing-off surges.
- **Rolling Trend & Layer Toggles:** Toggle **`24h` Rolling Trend**, **`Upper / Lower LFP Thresholds`**, stimulation amplitude subplots, and the interactive bottom **`Timeline scrubber`** directly from **`Chart Layers`**.

### Automatic `cDBS` vs. `Dual-Threshold aDBS` Epoch Detection

Patients frequently switch between **continuous DBS (`cDBS`)** and **Adaptive DBS (`aDBS`)** either in clinic (`GroupHistory`) or at home using their handheld patient programmer. CommonSense resolves the exact active therapy mode at every 10-minute timestamp:

| Active Therapy State | Visual Encoding on Timeline | Clinical Meaning |
|---|---|---|
| **Active `aDBS` (`Single` or `Dual-Threshold`)** | Tonal clinical blue surface (`#E8F0FE`) + dashed emerald **Upper (`P_high`, `#047857`)** & dotted teal-emerald **Lower (`P_low`, `#0D9488`)** threshold bounds + dynamic `mA` trace | Closed-loop controller is actively adapting current between I<sub>min</sub> and I<sub>max</sub> in response to LFP band power (`#0B57D0` Left / `#BE123C` Right rolling trend). |
| **Pure `cDBS` (or Outpatient `cDBS` Fallback)** | Unshaded white background + suppressed `aDBS` threshold lines + flat constant `mA` trace | Stimulator is delivering fixed open-loop current (e.g., baseline `cDBS` run-in or patient-initiated fallback after dyskinesia). |
| **Collapsed Inter-Visit Recording Gap (`> 48 h`)** | Neutral cool-slate band (`#F1F5F9`) with dashed slate borders (`#94A3B8`) | Visually distinguishes unrecorded pauses between clinic appointments from active blue `aDBS` epochs. |
| **Cross-Visit `FOI` or Contact Reprogramming** | Vertical dashed epoch boundary + **Sensing Reprogramming Banner** | Alerts the clinician that the sensing contact pair (e.g., `0–3 -> 1–3`) or center frequency (`FOI Hz`) changed between visits, so raw `a.u.` amplitudes before vs. after the boundary must not be directly equated. |

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/chronic_adbs_timeline.svg" alt="Chronic LFP Timeline and Dual-Threshold Adaptive DBS">
  </div>
  <figcaption>
    <strong>Figure 1 · Multi-Visit 10-Minute LFP Trend &amp; Closed-Loop Stimulation Timeline.</strong>
    Tonal clinical blue regions (<code>#E8F0FE</code>) indicate active <code>Dual-Threshold aDBS</code> epochs bounded by dashed emerald Upper (<code>P_high</code>) and dotted teal-emerald Lower (<code>P_low</code>) Percept <code>a.u.</code> thresholds alongside dynamic <code>mA</code> adaptation, whereas unshaded spans denote open-loop <code>cDBS</code> baseline or patient-initiated fallback.
  </figcaption>
</figure>

---

## 2. Adaptive DBS Zone Residency & Threshold Simulator

Located directly beneath the chronic timeline, this panel quantifies closed-loop controller behavior and helps calibrate Percept™ **Dual-Threshold** or **Single-Threshold** bounds:

- **Percept™ JSON Mapping (`Upper / Lower LFP Thresholds`):** The UI's **Upper / Lower LFP Thresholds** (`P_high` and `P_low`, in `Percept LFP a.u.`) correspond directly to **`UpperLfpThreshold`** and **`LowerLfpThreshold`** in the Percept™ `.json` `Groups` / `SensingConfig` dual-threshold adaptive DBS configuration. When `UpperLfpThreshold` and `LowerLfpThreshold` are unconfigured in the session `.json` (for example during an open-loop `cDBS` sensing run-in), CommonSense automatically falls back to empirical **Daytime Awake (`08:00–22:00`) `P75` (Upper) and `P25` (Lower)** reference bounds so nocturnal sleep beta drop does not skew daytime calibration.

### Threshold Zone Residency (`All 24h` vs. `Daytime Awake 08:00–22:00`)

CommonSense computes the percentage of valid 10-minute bins spent in each threshold zone separately for **All 24 Hours** and **Daytime Awake Hours (`08:00–22:00`, default)**:

1. **Above the upper threshold (`> P_high`):** Higher measured LFP power relative to the configured threshold.
2. **Between thresholds (`P_low` to `P_high`):** Measured LFP power within the configured interval.
3. **Below the lower threshold (`< P_low`):** Lower measured LFP power relative to the configured threshold.

These percentages describe sampled LFP power, not observed medication ON/OFF status or sleep. In a direct dual-threshold controller, above/below-threshold power drives current toward I<sub>max</sub>/I<sub>min</sub>, respectively; interpret results with the actual programmed mode.

!!! tip "Daytime clock filter (`08:00–22:00`)"
    The default `08:00–22:00` filter selects samples by local clock hour. It does not detect wakefulness or sleep. Daytime and 24-hour distributions can differ; compare both and interpret them with the patient’s recorded sleep and medication schedule. The calculator proposes empirical percentiles, not validated patient-specific treatment thresholds.

### Interactive Percentile Simulator (`P25` / `P75`)
Adjust the **Lower Percentile** (default `P25`) and **Upper Percentile** (default `P75`) sliders to preview proposed Percept `a.u.` thresholds on top of the patient's empirical waking LFP distribution before programming them on the clinician tablet.

---

## 3. 24-Hour Circadian Actigraphy Heatmap

Enable **`Circadian Actigraphy Heatmap`** under **View Additional Information** inside **`LFP Timeline`** to fold multi-day `LFPTrendLogs` onto a `Date × Clock-Hour (00:00–23:50)` matrix:

- **Layout, Binning & Medication Schedule Controls:** Switch between **`Compact — Collapsed Gaps`** and **`Continuous Calendar Grid`**, adjust temporal resolution (`10`, `15`, `30`, or `60 min` bins), toggle the **`24-Hour Daily LFP & Stimulation Profile`** summary curve, and overlay scheduled intake lines via **`Daily Medication Schedule Overlay (HH:MM)`**.
- **Day / Night Modulation Index (`prepare_circadian_actigraphy_heatmap`):** Automatically computes **`day_median` (`08:00–20:00`)**, **`night_median` (`00:00–06:00`)**, and **`% Day–Night Delta`** (`100 × [Day − Night] / |Night|`) across valid bins (van Rheede et al., *npj Parkinson's Dis.* 2022).
- **Clinical Interpretation:**
    - A positive day–night delta reflects physiological daytime beta elevation relative to nocturnal sleep suppression (van Rheede et al., 2022), though temporal variation alone does not establish suitability for `aDBS`.
    - A flat or inverted pattern warrants review of recording quality (such as unmasked cardiac ECG pickup), stimulation settings, medication timing, and sleep logs; the heatmap alone does not identify its cause.

---

## 4. Peri-Event LFP Trajectory (`-30` to `+90 min` Default)

When patients log clinical events on their handheld programmer (such as **`Medication` / *Medikament***, **`Wearing-Off`**, **`Dyskinesia`**, or **`Tremor`**):

- CommonSense aligns all matching chronic LFP trajectories to event onset (`t = 0 min`) across a customizable peri-event horizon (default **`-30 to +90 min`**, or selectable **`-30 to +60`**, **`-40 to +120`**, **`-60 to +180`**, and **`-60 to +240 min`** to capture a full 4-hour levodopa cycle).
- Compares LFP in the **pre-event baseline (`-10..0 min`)** and **post-event window (`+30..+70 min`)** (Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021). The robust display plots the event-wise median line with a **`P25–P75` interquartile shaded band**, while `Mean ± 1 SEM` shows parametric uncertainty (`SD / √N`) around the mean curve. Event-associated changes alone do not establish a causal medication effect.

---

## 5. Patient Event Snapshot PSDs (`LfpFrequencySnapshotEvents`)

Whenever a patient triggers a marked event on the Percept™ patient app, the neurostimulator stores an on-chip power spectrum (`0–96.68 Hz` in **peak microvolts `µVp`**, `FFTBinData`) across the sensing channels (Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021):

- **Mode-Specific Hardware FFT Binning:** Automatically detects and renders both **`256-point` (`0.98 Hz/bin`, `99` bins)** snapshots acquired in **Sensing Only**, **Dual-Threshold `aDBS`**, and **Single-Threshold Inverse** modes and **`64-point` (`3.91 Hz/bin`, `25` bins)** snapshots acquired in fast **Single-Threshold `aDBS`** mode across both Percept™ PC (`B35200`) and Percept™ RC (`B35300`) devices (Medtronic plc, `UC202012929dEN`, Table 1; Busch et al., *Brain Stimul.* 2024).
- **State-Overlay Comparison:** Overlay multiple event types (e.g., **`Wearing-Off`** vs. **`Good Motor State`** vs. **`Dyskinesia`**) to verify whether the programmed `±2.5 Hz` `aDBS` monitor band (`FOI`) sits squarely over the state-reactive spectral peak while avoiding the front-end anti-aliasing roll-off above `96.68 Hz`.

---

## References

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
4. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
5. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
6. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
7. **Kühn AA, Kupsch A, Schneider GH, Brown P.** (2006). *Reduction in subthalamic 8–35 Hz oscillatory activity correlates with clinical improvement in Parkinson's disease.* **European Journal of Neuroscience**, 23(7), 1956–1960. DOI: [10.1111/j.1460-9568.2006.04717.x](https://doi.org/10.1111/j.1460-9568.2006.04717.x).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
