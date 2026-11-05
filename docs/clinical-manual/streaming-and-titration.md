# 250 Hz Streaming, Artifact Denoising, `FOOOF` & Dose-Response

The **Streaming (`250 Hz`)** and spectral analysis modules let clinicians inspect raw microvolt (`µV`) LFP waveforms, remove cardiac (`PATS`) and stimulation (`PARRM`) artifacts, parameterize `1/f` spectra and beta bursts via **Aperiodic (`1/f`) & Peak Fit** (`FOOOF` / `specparam`), evaluate cross-frequency coupling (`PAC`), and titrate `aDBS` amplitude limits (I<sub>min</sub> / I<sub>max</sub>).

---

## 1. `250 Hz` Streaming Workbench & Virtual Ring Reconstruction

### 4-Column Streaming Workbench Toolbar
Select any `250 Hz` modality under **Select Data Access** (**`BrainSense Streaming`**, **`Indefinite Streaming`**, **`BrainSense Survey`**, or **`Calibration Tests`**) and pick one or more passes from the **AgGrid Recording Table**. Directly above the **Signal & Spectrum Inspector**, a 4-column toolbar controls preprocessing in sequential order:

1. **`Channels to Display`:** Filter active Left/Right bipolar sensing channels (`Full Recording` vs. `Zoomed window [First 8s]` toggle inside the inspector).
2. **`Denoising Pipeline (Sequential)`:** Zero-phase 4th-order Butterworth **`Bandpass Filter`** (`1.0–100.0 Hz` enabled by default via `scipy.signal.sosfiltfilt` in `dsp/primitives.py`), alongside clinician-selected **`ECG Removal`** (`PATS`) and **`Stimulation Artifact Removal`** (`PARRM`).
3. **`Time Window`:** Crop start/end movement transients in seconds before spectral estimation.
4. **`Data Filters`:**
    - **`1.5× IQR` Outlier Fence** & **Multi-Pass `Session Stitching`** (concatenates sequential passes with explicit `NaN` packet-drop boundaries verified from **Expected Packet Count** [`GlobalPacketSizes` / `GlobalSequences`] and **Hardware Packet Timestamps** [`TicksInMses` / `TicksInSec`], alongside `15-bit` `54.6-min` `TicksInMsec` rollover correction; Thenaisie et al., *J. Neural Eng.* 2021).
    - **`Virtual Ring (0-1, 1-2, 2-3)` Reconstruction (`Indefinite Streaming`):** Derives adjacent local ring channels from the 6 simultaneous wide pairs (`0–3`, `1–3`, `0–2`) via the algebraic Kirchhoff subtraction chain from the **Perceive Toolbox** (`perceive.m`; Neumann / Thenaisie et al., *J. Neural Eng.* 2021).

!!! note "Why `Monopolar Review (MCR)` Is Hidden in `BrainSense Streaming`"
    In **`BrainSense Streaming`**, stimulation is actively delivered on a target contact while sensing is restricted to a single flanking pair (`0–2`, `1–3`, or `0–3`), suppressing local oscillatory power around the active cathode. CommonSense therefore exposes **`Monopolar Review (MCR) & Lead Map`** strictly on **OFF-stimulation multi-contact modalities** (`BrainSense Survey`, `Indefinite Streaming`, and `Calibration Tests`).

---

## 2. Cardiac ECG Artifact Removal (`PATS`)

### Subclavicular IPG Cardiac R-Wave Physics & References
In subclavicular implants—particularly **Left-Chest (`CHEST_LEFT`)** pockets aligned with the cardiac electrical dipole—volume-conducted QRS complexes couple into wide bipolar DBS montages (`0–3`, `0–2`, `1–3`) via tiny common-mode impedance asymmetries or connector fluid ingress (Medtronic plc, `UC202012929dEN`; Neumann et al., *Brain Stimul.* 2021; Thenaisie et al., *J. Neural Eng.* 2021; Stam et al., *Clin. Neurophysiol.* 2023). Because sharp `~1–1.5 Hz` R-waves generate spectral harmonics across **`5–25 Hz`**, untreated ECG contamination creates **pseudo-beta peaks** that bias contact ranking and `aDBS` thresholds (Stam et al., *Clin. Neurophysiol.* 2023).

### Interactive Workflow & Calculation (`dsp/pats.py`)
1. Under **`Denoising Pipeline (Sequential)`**, enable **`ECG Removal`** and expand **`ECG Artifact Suppression (PATS)`**.
2. Inspect the **Automated 3-Tier ECG Screening Gate** (`preflight_ecg_gate`; Stam et al., *Clin. Neurophysiol.* 2023), which scores `5–12 Hz` cardiac autocorrelation (`r >= 0.15–0.20` across `400–1,500 ms` beat lags), R–R interval regularity (`CV <= 35%`), and first-derivative spike kurtosis (`>= 4.0` vs. `~3.0` Gaussian neural background) to flag contaminated channels while keeping clean channels untouched (`Clean — Raw Recommended`).
3. **How `PATS` Is Calculated:** Implements **Probabilistic Adaptive Template Subtraction** (`NumPy` / `SciPy` state-space engine; Petersen et al., *IEEE Access* 2020; Petersen, 2021):
    - Isolates cardiac R-peaks via a dedicated `5–12 Hz` detector pre-filter (`>= 400 ms` refractory + matched template alignment) without filtering the LFP itself.
    - Pre-whitens background neural `1/f` + beta autocorrelation via Burg autoregressive (`AR`) modeling (`fit_ar_burg`), tracks respiration-driven beat-to-beat QRS amplitude variations with a forward **Kalman filter** and backward **Rauch–Tung–Striebel (`RTS`) smoother**, and subtracts a Hann-cross-faded cardiac template (`Continuous Cycle`, `Bounded QRS`, or `Adaptive Per-Beat` mode) in `µV` without attenuating true neural beta power.
4. Inspect the **Signal & Spectrum Inspector**, which automatically expands from 2 tabs to **3 per-channel tabs** when `PATS` runs (**`Time-Domain Trace & Template`**, **`Frequency Spectrum`**, and **`Before vs. After Spectrogram Comparison`**), and propagates your per-channel decision downstream into `FOOOF`, `Spectrograms`, `PAC`, and `MCR`.

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/streaming_denoising_and_titration.svg" alt="PATS Cardiac Subtraction PSD and Stepped mA Stimulation Titration">
  </div>
  <figcaption>
    <strong>Figure 1 · Physics-Based Signal Verification &amp; Amplitude Titration (Visit 2 Demo Data).</strong>
    <strong>Panel A:</strong> State-space <code>PATS</code> subtraction eliminates <code>84.9%</code> of left-chest cardiac QRS harmonic variance on wide bipolar <code>0–3 Left</code>, uncovering the true neural oscillation above the <code>FOOOF</code> <code>1/f^χ</code> background.
    <strong>Panel B:</strong> Stepped <code>0 → 5 mA</code> titration suppresses subthalamic beta power across the <code>[1.0, 3.0 mA]</code> therapeutic <code>aDBS</code> corridor.
  </figcaption>
</figure>

---

## 3. Stimulation Artifact & Folded Alias Removal (`PARRM`)

### Percept Timer Quantization & Nyquist Folding Physics
High-frequency stimulation (`130–180 Hz`) sampled at \(f_s = 250\text{ Hz}\) folds across the `125 Hz` Nyquist boundary (\(f_{\text{alias}} = |k \cdot f_{\text{stim}} - m \cdot f_s|\)), while the Percept™ front-end applies a steep anti-aliasing roll-off above **`96.68 Hz`** (Medtronic plc, `UC202012929dEN`, Table 1; Thenaisie et al., *J. Neural Eng.* 2021). Because the hardware pulse generator quantizes inter-pulse periods in discrete clock ticks, nominal **`145 Hz`** fires at a `7.0 ms` period (**`~142.86 Hz`**) and folds to **`~107.14 Hz`** (with subharmonics near `71.4 Hz` / `35.7 Hz`) rather than textbook `105 Hz`.

### Interactive Workflow & Calculation (`dsp/stim_artifact_remover.py`)
1. Select **Stimulation Artifact Removal (`PARRM`)** under **Denoising Pipeline (Sequential)**.
2. CommonSense runs an **Empirical Narrowband Peak Scanner** (`scan_narrowband_artifact_peaks`; `FWHM <= 1.6 Hz`, prominence `>= 6x`) to auto-detect exact hardware-quantized alias lines and fractional subharmonics.
3. **How `PARRM` Is Calculated:** Implements **Period-based Artifact Reconstruction and Removal Method** (Dastin-van Rijn et al., *Cell Rep. Methods* 2021; `NumPy` vectorized kernel verified to `< 10^-11` parity with reference MATLAB `R2025a`):
    - Refines the true stimulation period \(T = f_s / f_{\text{stim}}\) in samples to `< 10^-6` precision via 3-stage coarse-to-fine grid search and **Nelder–Mead simplex** variance minimization (`find_period_lfp_parrm`; Lagarias et al., *SIAM J. Optim.* 1998).
    - Reconstructs and subtracts a moving periodic pulse template from phase-matched neighbors (`win_time_sec = 2.0 s`, `per_dist = 0.02`, skipping central `0.02 s`), reporting narrowband **`Peak Attenuation (dB)`** without notch-filter phase ringing or spectral holes.

---

## 4. Dual-Tab Stepped `mA` Dose-Response & I<sub>min</sub> / I<sub>max</sub> Strategy

### Interactive Workflow & Calculation (`dsp/streaming.py`)
When inspecting a **`BrainSense Streaming`** recording paired with `2 Hz` / `20 Hz` `BrainSenseLfp` current steps (`0 -> 5 mA` titration ramp), scroll to **`Stimulation Dose-Response Beta Suppression`**:

1. **Dual-Tab Parallel Telemetry Comparison:**
    - **Tab 1 (`2 Hz / 20 Hz On-Chip LFP [a.u.]`):** Evaluates the hardware narrowband accumulator (`1 LSB ≈ 0.01 µV²`, auto-detecting `256-pt` [`0.98 Hz`] Dual-Threshold/Sensing-Only vs. `64-pt` [`3.91 Hz`] Single-Threshold FFT mode; Medtronic plc, `UC202012929dEN`) across steady-state `mA` plateaus (`1.5 s` post-switch transients excluded; Feldmann et al., *Eur. J. Neurol.* 2021; Feldmann et al., *npj Parkinson's Dis.* 2022; Binder et al., *Brain Stimul.* 2023; Swinnen et al., *Deep Brain Stimul.* 2023).
    - **Tab 2 (`250 Hz Sensing Time-Domain LFP [µV_rms]`):** Evaluates the preprocessed `250 Hz` waveform (`PATS` / `PARRM` cleaned) via `1.0 s` sliding root-mean-square (`µV_rms`) windows across a **3-Mode Spectral Band Selector** (*Active Hardware FOI `±2.5 Hz`*, *Canonical Preset Band*, or *Custom Hz*) and maps `µV_rms` thresholds back into equivalent Percept `a.u.` bounds.
2. **How Curve Landmarks Are Calculated (`compute_streaming_dose_response`):**
    - Extracts the **settled lower-tertile window floor (`<= P35`)** per `mA` plateau so brief voluntary movement bursts during a step do not mask steady-state stimulation suppression, followed by sample-weighted **Pool-Adjacent-Violators (`Weighted PAVA`; Barlow et al., 1972)** isotonic guidance and `[0.25, 0.50, 0.25]` 3-point plateau smoothing (Stanslaski et al., *npj Parkinson's Dis.* 2024).
3. **3-Mode I<sub>min</sub> / I<sub>max</sub> Strategy Selector:**
    - **`LFP Curve Landmarks` (`Default`):** Sets **I<sub>min</sub>** at **`ED20`** (`>= 20%` LFP drop onset) and **I<sub>max</sub>** at **`ED75`** (`>= 75%` of peak suppression knee).
    - **Peak Suppression Step as I<sub>max</sub>:** Anchors I<sub>max</sub> at the empirical peak suppression step and I<sub>min</sub> near ~50% I<sub>max</sub>.
    - **`Manual Clinician Step Selection`:** Lets the clinician pick exact tested `mA` steps matching bedside rigidity relief (I<sub>min</sub>) and sub-side-effect ceiling (I<sub>max</sub>).

---

## 5. Aperiodic (`1/f`) & Peak Fit (`FOOOF` / `specparam`) & Beta Bursts

### Interactive Workflow in CommonSense
1. Under **View Additional Information** inside any `250 Hz` modality, enable **Aperiodic (`1/f`) & Peak Fit** & **Beta Bursts** (*`Oscillatory Burst & FOOOF Peak Trends`*).
2. **Configure Aperiodic (`1/f`) & Peak Fit and BIC Peak Model Selection:** Set the fit frequency range (default `2–45 Hz`), aperiodic background mode (`Fixed` or `Knee`), maximum peak count, and minimum peak height (`dB` / `log10` power above `1/f`). Enabling **BIC Peak Model Selection** automatically selects the parsimonious number of oscillatory peaks within that background mode (`ms-specparam`, Wilson et al., *Imaging Neurosci.* 2024).
3. **Interactive Peak & Burst Controls:** Select any detected Gaussian peak (or override center frequency manually), choose **Burst Duration Units** (`Milliseconds` vs. `Oscillation Cycles`), and adjust the **Burst Percentile Threshold** (default `75th` percentile) and **Prolonged Burst Cutoff** (`400 ms` or `8 cycles`).
4. Inspect the **Aperiodic-Adjusted PSD** (with peak prominence reported in clinical **`dB` above the `1/f` background**), **`BF_01` / `R²` Goodness-of-Fit Badges**, **Hilbert Envelope Raster**, and **Burst Duration Histogram & Time-Trend**.

### Packages & Calculation Methods (`dsp/fooof_analyzer.py`)
- **Aperiodic (`1/f`) & Peak Fit and BIC Peak Model Selection (`fooof` / `specparam` Python package `>= 1.1.1`):** Computes outlier-resistant **Median-Welch PSD** (`scipy.signal.welch`, in `µV²/Hz`) and fits \(\log_{10} P(f) = b - \log_{10}(k + f^\chi) + \sum G_n(f)\) via spectral parameterization (**`FOOOF` / `specparam`**, Donoghue et al., *Nat. Neurosci.* 2020) and Bayesian Information Criterion multi-peak model selection (**`ms-specparam`**, Wilson et al., *Imaging Neurosci.* 2024), separating broadband `1/f` exponent (`χ`) and offset (`b`) shifts from narrowband oscillatory peaks (`CF` in `Hz`, internal `PW` in `log10` above `1/f`, `BW` in `Hz`). On the clinician UI, **peak prominence is reported in clinical decibels (`dB` above the aperiodic `1/f` background, where `1.0 dB = 0.10` `log10` units)**. With **BIC Peak Model Selection** (`opt_model="bic"`), CommonSense selects the number of oscillatory peaks (including the `0`-peak aperiodic-only model) within the chosen aperiodic mode (`Fixed` without knee vs. `Knee`). `BF_01` is the `BIC`-approximated Bayes factor favoring the aperiodic-only null model over the selected peak model (`BF_01 < 0.33` supports a distinct oscillatory peak).
- **Tinkhauser Burst Dynamics (`SciPy` SOS + Hilbert):** Zero-phase bandpass filters the `250 Hz` stream (`±2.5 Hz` around peak `CF`), extracts the analytic **Hilbert amplitude envelope** (`scipy.signal.hilbert`), and segments bursts exceeding the **`75th` percentile** (`>= 100 ms` minimum; **`>= 400 ms`** prolonged bursts; Tinkhauser et al., *Brain* 2017a, 2017b).

---

## 6. Time-Frequency (`STFT` / `CWT`) & Cross-Frequency Coupling (`2D PAC`)

- **Time-Frequency (`dsp/time_frequency.py`):** Renders gap-aware **Short-Time Fourier Transform (`STFT`)** spectrograms (`scipy.signal.spectrogram`) and **Continuous Wavelet Transform (`CWT`)** complex Morlet scalograms (`PyWavelets` `pywt.cwt`, `cmorB-C`), supporting `dB`, `Z-score`, and `% Baseline` normalization.
- **`2D PAC` Comodulograms & Time-Resolved `CFC` (`dsp/pac_cfc.py`):**
    - **Interactive Controls:** Choose Phase range (`e.g., 13–35 Hz` Beta) and Amplitude range (`e.g., 60–120 Hz` FTG/HFO), enable **Surrogate `Z`-Score Normalization** (`n = 100` block time-shifts, where `Z >= 1.96` indicates `p < 0.05` above chance), or inspect sliding-window `PAC` / `PPC` / `AAC` trajectories.
    - **Calculation & References:** Computes the `18-bin` (`20°/bin`) **Kullback–Leibler Modulation Index (`MI`)** (Tort et al., *J. Neurophysiol.* 2010) using sideband-preserving amplitude filter bandwidths (\(\text{BW}_A \ge 2 f_{\text{phase}}\); Berman et al., *Brain Connect.* 2012) so genuine phase-amplitude coupling is never attenuated by narrow filtering.

---

## References

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
4. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
5. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
6. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
7. **Lagarias JC, Reeds JA, Wright MH, Wright PE.** (1998). *Convergence properties of the Nelder–Mead simplex method in low dimensions.* **SIAM Journal on Optimization**, 9(1), 112–147. DOI: [10.1137/S1052623496303470](https://doi.org/10.1137/S1052623496303470).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
9. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
10. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
11. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
12. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
13. **Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD.** (1972). *Statistical Inference under Order Restrictions: The Theory and Application of Isotonic Regression.* John Wiley & Sons.
14. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
15. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
16. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
17. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
18. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
19. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
