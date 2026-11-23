# Chronic LFP Timeline & Adaptive DBS (`aDBS`)

The **Chronic LFP Timeline** module analyzes out-of-clinic **10-minute `LFPTrendLogs`**, **stimulation amplitude (`mA`) traces**, **patient-logged events**, and **`LfpFrequencySnapshotEvents`** recorded continuously by the Percept™ neurostimulator over weeks to months at home.

---

## 1. Bilateral 10-Minute LFP & Stimulation Amplitude Timeline

For each hemisphere (Left and Right), CommonSense aligns chronic LFP band power (**`Percept LFP LSB / a.u.`**, summed across FFT bins inside the clinician-selected `FOI ± 2.5 Hz` `5 Hz` band, where **`1 LSB ≈ 0.01 µV²`**; Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021) with concurrent delivered stimulation current (`mA`) and programmed therapy groups (`Groups A–D`) via a compact **5-Column Timeline Workbench Toolbar** (`Scope / Episode Comparison`, `Time Window`, `Data Filters`, `Event Markers`, and `Chart Layers`):

- **Gap-Aware Longitudinal Plotting & Multi-Day Gap Collapse:** Multi-visit interrogation gaps (`> 4.0 h` session gap threshold by default) are broken cleanly via `NaN` / `None` gap markers rather than connected by misleading straight lines, and **Chart Layers -> `Collapse multi-day gaps (>48h)`** compresses multi-month pauses between visits onto a compact axis.
- **Censored Value & Outlier Protection:** Firmware-censored or over-range bins (`< 0`, `4,294,967,295`, or `71,582,788` written during stimulation blanking, amplifier saturation, recharging, or unilateral sensing; Medtronic plc, `UC202012929dEN`, p. 22) are automatically excluded, and **`Data Filters`** provides date-range cropping plus an optional **`1.5× IQR` outlier fence** to suppress transient movement spikes while preserving genuine wearing-off surges.
- **Rolling Trend & Layer Toggles:** Toggle **`24h` Rolling Trend**, **`Upper / Lower LFP Thresholds`**, **`Show adaptive amplitude limits (Imin / Imax)`** (opt-in step-changing `I_max(t)` ceiling & `I_min(t)` floor dashed rails overlaid strictly on active `aDBS` intervals on the `Stim Amplitude (mA)` subplot and Episode Compare), stimulation amplitude subplots, and the interactive bottom **`Timeline scrubber`** directly from **`Chart Layers`**.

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

## 2. Flush Docked Lens Bar & Dual-Threshold Zone Residency

Directly beneath the chronic timeline sits the **Flush Docked Lens Bar** (`Threshold Residency & Output` | `Peri-Event Response` | `Circadian Heatmap` | `Event Snapshot Spectrum` + `Hide Lens`), keeping the primary timeline uncluttered by default while opening any secondary analysis in 1 click:

- **2-Step `Analysis Time Window` Progressive Disclosure:** Select **`Match Timeline`** (synchronizes with the active timeline zoom/date scope and isolates the latest active `aDBS` epoch), **`Episode`** (picks an individual continuous recording episode), **`aDBS Bouts`** (isolates a specific `Adaptive ON Bout 1..N`), or **`Custom`** (`Start → End` timestamp picker).
- **Live-Reactive `Threshold Source` Switcher & Open-Loop `cDBS` Baseline Card:** Switch cleanly between **`Hardware IPG`** (`UpperLfpThreshold` / `LowerLfpThreshold` in `Groups` / `SensingConfig`), **`Patient aDBS Group`** (reference hardware bounds from another episode), and **`Custom Reference`** (manual static reference cutoffs). For pure open-loop sessions without configured adaptive bounds, CommonSense defaults to **`Not Configured`** and displays an explicit **`Open-Loop Stimulation — Adaptive Thresholds Not Configured`** card reporting descriptive **Daytime Awake `Awake P25` / `Awake Median (P50)` (`IQR`) / `Awake P75`** and **Nocturnal Sleep Median `% vs. Day`** — without a tautological percentile residency simulation. Any non-hardware overlay (`Custom Reference` or `Patient aDBS Group`) is explicitly framed as a **Historical LFP Band Distribution (Reference Overlay Only — No Closed-Loop Model)** because changing thresholds alters stimulation current and closed-loop LFP feedback.

### Threshold Zone Residency, Unified Day/Night Bars, Editable Sleep Schedule & Point-by-Point Closed-Loop `mA` Coupling

CommonSense aligns all Percept™ UTC timestamps (`...Z`) to local patient wall-clock time automatically via the device's `ProgrammerUtcOffset` (with safe `UTC` fallback when redacted/missing and a **Display Time Zone** city-named manual override in the sidebar that updates every modality consistently without altering exported canonical UTC data). Using the resolved wall-clock hour, CommonSense computes the percentage of valid 10-minute bins spent in each threshold zone separately for **All 24 Hours**, **Daytime Awake Hours** (default `08:00–22:00`), and **Nocturnal Sleep Hours** (`22:00–08:00`), rendering an **equal-height Unified 2-Row Stacked Bar** (`Day` vs. `Night`, pixel-aligned `100%` tracks) with **`Night XX.X%` directly inside each Zone KPI tile**:

1. **Above the upper threshold (`> P_high`):** Higher measured LFP power relative to the configured threshold (drives current toward I<sub>max</sub> in direct dual-threshold mode).
2. **Between thresholds (`P_low` to `P_high`):** Measured LFP power within the configured hold corridor (real-time dual-threshold IPG holds current constant with `ΔmA = 0`; Velisar et al., 2019; Stanslaski et al., 2024).
3. **Below the lower threshold (`< P_low`):** Lower measured LFP power relative to the configured threshold (drives current toward I<sub>min</sub>).

- **Editable Sleep Schedule & Guarded Circadian LFP Trough Fit (`Sleep Schedule`):** Open **`Sleep Schedule`** in the Residency toolbar to adjust **`Wake Hour`** and **`Bedtime Hour`** (including midnight-wrapping shift schedules), or click **`Estimate from LFP`** to run a guarded circular 2-state trough fit across `6–8 h` core sleep durations with non-parametric `L5` circadian nadir reporting (`estimate_circadian_sleep_window`, accepted only when `>= 3` days, `>= 18/24` clock hours, `R² >= 0.25`, and `>= 15%` raw diurnal drop are satisfied; otherwise the active schedule stays unchanged).
- **Point-by-Point Closed-Loop `mA` Output Coupling, Inline Micro-KDE & Multi-Epoch `I_max(t)` / `I_min(t)` Tracking (`amp_coupling`):** Evaluates every 10-minute bin strictly against its own contemporaneous active limits `[I_min(t), I_max(t)]`, renders an inline **Awake mA Distribution** micro-KDE curve anchored from `I_min` (left) to `I_max` (right) with left-to-right **`I_min · Mid · I_max`** shares and hover/focus **`?`** definition tooltips (documenting the tolerance band `τ = max(0.05 mA, 5% of span)` and 10-minute averaging caveat), compares **`Mean Awake mA`** against **`Night Sleep mA`** (`Sleep mA Δ %`), and reports factual **Output Coupling Patterns** (`ceiling_latch`, `floor_latch`, or `mixed_modulation`). When clinician limits changed mid-window (e.g., tightening `I_max` from `3.30 → 2.80 mA`), the card displays the directional transition badge (`I_min · I_max 3.30 → 2.80 mA`) plus a **per-limit reprogramming split** (`Limit reprogrammed:`), and if an incomplete hospital JSON export contains bins exceeding the logged ceiling, CommonSense preserves the hardware limit unmodified and surfaces a **`Limit Provenance:`** safety note.
- **Exception-Only Neutral Signal Observations (`Hold ≥ 85%`) & Human-in-the-Loop Clinical Context Note:** Residency banners (`Signal Pattern:` and `Output Coupling Pattern:`) are strictly factual and **never emit prescriptive tuning directives** or parrot percentages already shown in the bars/tiles. `Signal Pattern:` appears **only for non-obvious exceptions** — nocturnal-only windows (`n_awake = 0`), active `closed_loop_adbs` with `Hold ≥ 85%` (distinguishing **Wide Deadband / Minimal Modulation** from **High 10-min Hold Occupancy with Active Sub-Minute Modulation**), or `< 40 min` low-sample windows. Directly below the Residency cards, clinicians can expand **`Patient & Clinical Context Note`** to log symptom tags and free-text notes (persisted in Session Snapshots, exported to HTML Summary Reports & EMR Notes, auto-cleared on patient switch, and excluded from Zero-PHI bug reports).
- **Mixed `cDBS + aDBS` Window Stratification:** When an explicit Episode or Custom window spans both open-loop `cDBS` and closed-loop `aDBS` intervals (`operating_regime = "mixed_cdbs_adbs"`), CommonSense reports the exact **Duty-Cycle Split** (`adbs_duty_cycle_pct`: `% Adaptive ON` vs. `% Open-Loop cDBS`), evaluates pure daytime closed-loop residency (`contemporaneous_awake`), and separates **`adbs_awake_mean_ma`** from tonic **`cdbs_awake_mean_ma`** so open-loop `cDBS` bins never dilute closed-loop `mA` coupling or mask a latched `aDBS` bout.

!!! tip "Clock-based Day/Night window & Display Time Zone"
    The default `08:00–22:00` daytime window (or an optional LFP-fitted / manually edited schedule) filters samples by resolved local display clock hour (`Auto` from `ProgrammerUtcOffset`, or a manual city-named override in the sidebar). It does not replace sleep polysomnography or patient-reported symptom context; interpret residency metrics alongside the patient's recorded sleep, medication schedule, and clinical context note. Baseline quantiles and static reference overlays are descriptive only—not validated thresholds or closed-loop predictions.

---

## 3. 24-Hour Circadian Actigraphy Heatmap

Select **`Circadian Heatmap`** on the Flush Docked Lens Bar beneath **`LFP Timeline`** to fold multi-day `LFPTrendLogs` onto a `Date × Clock-Hour (00:00–23:50)` matrix:

- **Layout, Binning & Medication Schedule Controls:** Switch between **`Compact — Collapsed Gaps`** and **`Continuous Calendar Grid`**, adjust temporal resolution (`10`, `15`, `30`, or `60 min` bins), toggle the **`24-Hour Daily LFP & Stimulation Profile`** summary curve, and overlay scheduled intake lines via **`Daily Medication Schedule Overlay (HH:MM)`**.
- **Day / Night Modulation Index (`prepare_circadian_actigraphy_heatmap`):** Automatically computes **`day_median` (`08:00–20:00`)**, **`night_median` (`00:00–06:00`)**, and **`% Day–Night Delta`** (`100 × [Day − Night] / |Night|`) across valid bins (van Rheede et al., *npj Parkinson's Dis.* 2022).
- **Circadian & Cross-Episode LFP / Stimulation Distribution Shifts (`compute_circadian_distribution_shifts`):** Pairs `P10–P90` LFP quantiles (`a.u.`) with delivered stimulation quantiles (`mA`) across contiguous **Follow-Up Episodes (`> 24 h` gap, Awake `08:00–22:00`)** and **5 Customizable 24-Hour Circadian Windows (`Morning 06–12`, `Afternoon 12–18`, `Evening 18–22`, `Night 22–06`, `Awake 06–22`)**, automatically guarding against cross-visit sensing contact, `FOI Hz`, or `64-pt` vs. `256-pt` FFT scale changes (`scale_compatible`) to distinguish closed-loop `mA` suppression from baseline threshold drift or afternoon wearing-off tails.
- **Clinical Interpretation:**
    - A positive day–night delta reflects physiological daytime beta elevation relative to nocturnal sleep suppression (van Rheede et al., 2022), though temporal variation alone does not establish suitability for `aDBS`.
    - A flat or inverted pattern warrants review of recording quality (such as unmasked cardiac ECG pickup), stimulation settings, medication timing, and sleep logs; the heatmap alone does not identify its cause.

---

## 4. Peri-Event LFP Trajectory (`-30` to `+90 min` Default)

When patients log clinical events on their handheld programmer (such as **`Medication` / *Medikament***, **`Wearing-Off`**, **`Dyskinesia`**, or **`Tremor`**):

- CommonSense aligns all matching chronic LFP trajectories to event onset (`t = 0 min`) across a customizable peri-event horizon (default **`-30 to +90 min`**, or selectable **`-30 to +60`**, **`-40 to +120`**, **`-60 to +180`**, and **`-60 to +240 min`** to capture a full 4-hour levodopa cycle).
- Compares LFP in the **pre-event baseline (`-10..0 min`)** and **post-event window (`+30..+70 min`)** (Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021), with an independent **Therapy Regime Filter** (`All Regimes`, `Open-Loop cDBS Only`, or `Closed-Loop aDBS Only` via `regime_filter`) and full-buffer boundary lookaround. The robust display plots the event-wise median line with a **`P25–P75` interquartile shaded band**, while `Mean ± 1 SEM` shows parametric uncertainty (`SD / √N`) around the mean curve. Event-associated changes alone do not establish a causal medication effect.

---

## 5. Patient Event Snapshot PSDs (`LfpFrequencySnapshotEvents`)

Whenever a patient triggers a marked event on the Percept™ patient app, the neurostimulator stores an on-chip power spectrum (`0–96.68 Hz` in **peak microvolts `µVp`**, `FFTBinData`) across the sensing channels (Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021):

- **Mode-Specific Hardware FFT Binning:** Automatically detects and renders both **`256-point` (`0.98 Hz/bin`, `99` bins)** snapshots acquired in **Sensing Only**, **Dual-Threshold `aDBS`**, and **Single-Threshold Inverse** modes and **`64-point` (`3.91 Hz/bin`, `25` bins)** snapshots acquired in fast **Single-Threshold `aDBS`** mode across both Percept™ PC (`B35200`) and Percept™ RC (`B35300`) devices (Medtronic plc, `UC202012929dEN`, Table 1; Busch et al., *Brain Stimul.* 2024).
- **State-Overlay Comparison:** Overlay multiple event types (e.g., **`Wearing-Off`** vs. **`Good Motor State`** vs. **`Dyskinesia`**) to verify whether the programmed `±2.5 Hz` `aDBS` monitor band (`FOI`) sits squarely over the state-reactive spectral peak while avoiding the front-end anti-aliasing roll-off above `96.68 Hz`.

---

## 6. Chronic Timeline Parameter Reference (`dsp/timeline.py` & `PerceptSession`)

| Parameter | Default | Units / Options | Clinical & Algorithmic Role |
|---|---|---|---|
| `gap_threshold_hours` | `0.5` (`4.0 h` episode split) | `hours` | Inserts `NaN` discontinuities across telemetry pauses rather than drawing straight lines across missing bins. |
| `outlier_threshold` | `None` (`1.5` when enabled) | `× IQR` | Optional Tukey `1.5× IQR` fence suppressing isolated motion artifacts while preserving sustained wearing-off elevations. |
| `awake_hours` | `(8, 22)` | `24h clock hours` | Local clock window separating Daytime Awake (`08:00–22:00`) residency and `mA` metrics from complementary Nocturnal Sleep (`22:00–08:00`). |
| `lower_pct` / `upper_pct` | `25.0` / `75.0` | `percentile (%)` | Descriptive baseline LFP quantiles (`P_low` / `P_high` in `Percept LFP a.u.`) in `propose_adbs_thresholds` (non-causal). |
| `explicit_window` | `False` | `bool` | `False` (`Match Timeline`) isolates the latest active `aDBS` epoch; `True` (`Episode` / `Custom`) enables stratified mixed `cDBS + aDBS` analysis. |
| `bin_minutes` | `10` | `10, 15, 30, 60 min` | Temporal grid resolution for `prepare_circadian_actigraphy_heatmap`. |
| `window_hours` | `06–12, 12–18, 18–22, 22–06, 06–22` | `dict[str, (int, int)]` | Customizable 24h clock boundaries (`morning`, `afternoon`, `evening`, `night` overnight wrap, and composite `awake`) for `compute_circadian_distribution_shifts` and the `:material/schedule: Time Windows` filter. |
| `window_min` / `pre_window_min` / `post_window_min` | `(-30, 90)` / `(-10, 0)` / `(30, 70)` | `minutes` | Alignment horizon, pre-event baseline, and post-event evaluation window in `compute_event_triggered_lfp_response`. |
| `regime_filter` | `"all"` | `"all"`, `"cdbs"`, `"adbs"` | Stratifies peri-event LFP responses by active open-loop vs. closed-loop therapy state. |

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
9. **Velisar A, Syrkin-Nikolau J, Blumenfeld Z, et al.** (2019). *Dual threshold neural closed loop deep brain stimulation in Parkinson disease patients.* **Brain Stimulation**, 12(4), 868–876. DOI: [10.1016/j.brs.2019.02.020](https://doi.org/10.1016/j.brs.2019.02.020).
