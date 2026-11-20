# Signal Physics, Validated Algorithms & Benchmarks

This specification documents the hardware telemetry physics, mathematical formulations, and multi-center validation benchmarks underlying CommonSense's Layer 1 signal-processing engines (`dsp/`).

---

## 1. Medtronic Percept™ Dual-Path Sensing Physics

Medtronic Percept™ PC (`B35200`) and Percept™ RC (`B35300`) neurostimulators acquire local field potentials across three distinct telemetry schemas whose physical units and FFT windowing must never be conflated (Medtronic plc, `UC202012929dEN`, Table 1; Thenaisie et al., 2021):

| Hardware Path | JSON Telemetry Keys | Sampling / Binning | Physical Units | Passband & Hardware Behavior |
|---|---|---|---|---|
| **Wideband Time-Domain Path** | `BrainSenseTimeDomain`, `IndefiniteStreaming`, `LFPMontage`, `CalibrationTests` | `250.0 Hz` (`4 ms/sample`) | **Microvolts (`µV`)** (`µV²/Hz` Welch PSD) | Configurable front-end HPF (`0.5 Hz` or `1.0 Hz`); steep anti-aliasing roll-off at **`96.68 Hz`** (`125 Hz` Nyquist); `15-bit` packet tick counter (`TicksInMsec`) rolls over every `3,276,800 ms` (`54.613 min`). |
| **On-Chip Narrowband Power Path** | `BrainSenseLfp` (`2 Hz` / `20 Hz`), `LFPTrendLogs` (`10-min` bins), `UpperLfpThreshold` / `LowerLfpThreshold` | `2.0 Hz` (`256-pt` FFT) / `20.0 Hz` (`64-pt` Single-Threshold) / `10 min` chronic | **Percept LFP `LSB` / `a.u.`** (`1 LSB ≈ 0.01 µV²`) | Sum of squared FFT magnitudes inside `FOI ± 2.5 Hz` (`5 Hz` wide); **Upper / Lower LFP Thresholds** read `UpperLfpThreshold` / `LowerLfpThreshold` from `Groups` / `SensingConfig` (when unconfigured in open-loop `cDBS`, CommonSense reports descriptive baseline quantiles `P25 / P50 / P75` without fabricating a closed-loop residency bar); firmware writes censored / over-range values as `< 0` (`LFPTrendLogs`), `4,294,967,295` (`2^32 − 1`, `BrainSenseLfp`), or `71,582,788` (`4,294,967,295 / 60` scaled chronic bins) during blanking, saturation, recharge, or unilateral sensing. |
| **On-Chip Event FFT Path** | `LfpFrequencySnapshotEvents` (`FFTBinData`) | Patient-triggered snapshots | **Post-FFT Peak Magnitude (`µVp`)** | **`256-point` (`0.98 Hz/bin`, `99` bins)** in Sensing Only, Dual-Threshold `aDBS`, and Single-Threshold Inverse modes, or **`64-point` (`3.91 Hz/bin`, `25` bins)** in fast Single-Threshold `aDBS` mode across `0–96.68 Hz` on both Percept™ PC and Percept™ RC. |

### Session Pre-Flight, Packet Timestamp Unwrapping & Gap Reconstruction
- **Interrupted Session Flag (`AbnormalEnd`):** At session ingest, the UI's **Interrupted Session Flag** reflects `AbnormalEnd = True` (alongside `FullyReadForSession = False` and incomplete `ReadAllStatus`) in Percept™ JSON root metadata when a Clinician Programmer tablet telemetry session terminated prematurely or lost wireless connection before full readout completed. Clinically valid packets already committed prior to interruption remain usable, whereas incomplete trailing blocks (`TimeDomainData` shorter than `GlobalPacketSizes`) or interrupted historical chronic readouts (`ReadAllStatus != COMPLETED`) are flagged for cautious interpretation.
- **Expected Packet Count & Hardware Packet Timestamps:** Packet-drop and stimulation-switch (`~6–7 s` ON/OFF re-initialization) gap detection cross-checks **Expected Packet Count** (`GlobalPacketSizes` sample counts and `GlobalSequences` packet counters) against **Hardware Packet Timestamps** (`TicksInMses` and `TicksInSec`, alongside `TicksInMsec`). Because `TicksInMsec` wraps modulo \(2^{15} \times 100\text{ ms} = 3{,}276{,}800\text{ ms}\), CommonSense unwraps sequential packet deltas cleanly across rollover boundaries and inserts explicit `NaN` gap boundaries prior to `STFT`, `CWT`, `FOOOF` (`specparam`), or `PAC` estimation so missing packets are never linearly bridged (Thenaisie et al., 2021).

---

## 2. Probabilistic Adaptive Template Subtraction (`PATS`) for Cardiac ECG

Volume-conducted cardiac QRS–T complexes coupled into subclavicular (`CHEST_LEFT`) DBS leads exhibit respiration-driven beat-to-beat amplitude modulation that static ensemble-average templates leave behind as residual `8–20 Hz` low-beta artifacts (Neumann et al., 2021; Stam et al., 2023).

### Pipeline Formulation (`dsp/pats.py`)
1. **3-Tier Pre-Flight Quality Gate (`preflight_ecg_gate`):** Evaluates `5–12 Hz` stabilized bandpass autocorrelation prominence (`r_max >= 0.15–0.20` across `400–1,500 ms` cardiac lags), unrefined Pan–Tompkins R–R interval regularity (`CV <= 35%`), and first-derivative spike kurtosis (`>= 4.0`) to recommend *Raw Retention* vs. *ECG Subtraction* (Stam et al., 2023).
2. **R-Peak Localization:** Sub-beta Pan–Tompkins energy envelope detection (`>= 400 ms` refractory period) followed by matched cross-correlation template alignment (`refine_r_peaks_with_template`).
3. **Kalman–RTS State-Space Smoothing (`kf_rts` / `run_pats`):** Models beat-to-beat QRS–T morphology evolution via a forward Kalman filter and backward Rauch–Tung–Striebel smoother with Burg autoregressive (`AR(6)`) background neural pre-whitening (`fit_ar_burg`) and full-cycle Hann cross-fading (`template_mode="continuous"`), subtracting cardiac contamination in `µV` without attenuating true neural beta oscillations (Petersen et al., 2020; Petersen, 2021).

---

## 3. Period-Refined Stimulation Artifact Removal (`PARRM`)

High-frequency stimulation pulses (`f_stim`, e.g., `130–180 Hz`) sampled at \(f_s = 250\text{ Hz}\) fold across Nyquist (`125 Hz`) onto narrowband alias lines:

\[
f_{\text{alias}}(k) = \left| k \cdot f_{\text{stim}} - \operatorname{round}\!\left(\frac{k \cdot f_{\text{stim}}}{f_s}\right) f_s \right|
\]

Because Percept™ hardware quantizes pulse intervals on discrete internal timer ticks (e.g., nominal `145 Hz` fires at a `7.0 ms` period [`142.86 Hz`] and folds to `107.14 Hz`), CommonSense implements **PARRM** (Dastin-van Rijn et al., *Cell Rep. Methods* 2021) in `dsp/stim_artifact_remover.py`:

1. **Coarse-to-Fine Period Optimization (`find_period_lfp_parrm`):** Minimizes folded waveform variance across nested sample horizons (`5,000 -> 10,000 -> 25,000` samples) via multi-stage grid search and Nelder–Mead simplex refinement (Lagarias et al., 1998) to lock onto the exact hardware period \(T = f_s / f_{\text{stim}}\) in samples (**verified `< 10^-11` numerical parity against reference MATLAB `R2025a` `FindPeriodLFP.m`**).
2. **Local Periodic Kernel Subtraction (`periodic_filter_parrm`):** Estimates and subtracts the stimulation waveform from neighboring samples matching phase modulo \(T\) (`per_dist = 0.02`, `win_time_sec = 2.0 s`, excluding central `skip_time_sec = 0.02 s`), preserving broad neural physiology across the same frequency band.

---

## 4. Aperiodic (`1/f`) & Peak Fit (`FOOOF` / `specparam`) & Tinkhauser Beta Bursts

### `1/f` Aperiodic Separation & BIC Peak Model Selection (`dsp/fooof_analyzer.py`)
The UI's **Aperiodic (`1/f`) & Peak Fit** and **BIC Peak Model Selection** implement spectral parameterization (**`FOOOF` / `specparam`**, Donoghue et al., *Nat. Neurosci.* 2020) and Bayesian Information Criterion multi-peak model selection (**`ms-specparam`**, Wilson et al., *Imaging Neurosci.* 2024). Log-power spectra \(L(f) = \log_{10} P(f)\) over `2–45 Hz` (or multi-band target range) are modeled as the sum of an aperiodic background \(L_{\text{ap}}(f)\) and \(K\) Gaussian oscillatory peaks:

\[
L(f) = b - \log_{10}\!\left(k + f^{\chi}\right) + \sum_{n=1}^{K} a_n \exp\!\left(-\frac{(f - c_n)^2}{2 w_n^2}\right)
\]

On the clinician UI, peak prominence (\(10 \cdot a_n\)) is reported in **clinical decibels (`dB` above the aperiodic `1/f` background, where `1.0 dB = 0.10` `log10` units)**. With **BIC Peak Model Selection** (`opt_model="bic"`), CommonSense selects the number of oscillatory peaks (including the no-peak model) within the chosen aperiodic mode (`Fixed` without knee vs. `Knee`). `BF_01` reports the `BIC`-approximated Bayes factor for the aperiodic-only null model relative to the selected peak model (`BF_01 < 0.33` favors genuine periodic oscillation).

### Prolonged Burst Quantification
Following Tinkhauser et al. (*Brain* 2017a, 2017b), narrowband signals centered on the canonical/FOOOF peak (`±2.5 Hz`) are zero-phase Butterworth filtered, rectified via the analytic Hilbert envelope \(|z(t)|\), and thresholded at the **75th percentile**:

- **Minimum Valid Burst:** `>= 100 ms` (or `>= 2 cycles` in cycle-normalized mode for Theta/Alpha/Gamma comparability)
- **Prolonged Burst:** `>= 400 ms` (or `>= 8 cycles`), tracking burst rate (`bursts/min`), mean duration (`ms`), and prolonged-burst amplitude fraction (`%`).

---

## 5. Cross-Frequency Coupling (`2D PAC` & Time-Resolved `CFC`)

In `dsp/pac_cfc.py`, Phase–Amplitude Coupling between low-frequency phase \(\phi_p(t)\) (e.g., `13–35 Hz` Beta) and high-frequency amplitude \(A_a(t)\) (e.g., `60–120 Hz` FTG / HFO, filtered with sideband-preserving bandwidth \(\text{BW}_A \ge 2 f_p\) per Berman et al., *Brain Connect.* 2012) is quantified via the **Tort Kullback–Leibler Modulation Index (`MI`)** across \(N = 18\) phase bins (`20°/bin`) (Tort et al., *J. Neurophysiol.* 2010):

\[
\text{MI} = \frac{D_{\text{KL}}(P \,\|\, U)}{\ln N} = 1 + \frac{\sum_{j=1}^{N} P(j)\ln P(j)}{\ln N}, \qquad P(j) = \frac{\langle A_a \rangle_{\phi_p \in \text{bin } j}}{\sum_{k=1}^{N} \langle A_a \rangle_{\phi_p \in \text{bin } k}}
\]

Statistical significance is normalized via **block time-shift surrogates** (`n_surrogates = 100` by default), yielding \(Z\)-scored comodulograms resilient to non-sinusoidal waveform harmonics.

---

## 6. Dual-Path Stepped `mA` Dose-Response & Non-Monotonic Rebound Landmarks

During clinical amplitude ramps (`compute_streaming_dose_response` in `dsp/streaming.py`), Medtronic Percept™ `BrainSenseLfp` computes non-overlapping band-power averages over `AveragingDurationInMilliSeconds` (`3,000 ms` = `3.0 s` = `6` packets at `2 Hz` in Sensing Only mode; `1,200 ms` in Dual-Threshold `aDBS`; Medtronic plc, `UC202012929dEN`, Table 1) and outputs each finished average across the *following* `AveragingDuration` interval. CommonSense causally attributes each hardware block starting at packet \(b_k\) to its preceding acquisition window \([b_k - N_{\text{avg}},\, b_k)\): blocks with stationary `mA` become discrete plateau ticks—so holding each tested step for **at least `6 seconds` (`>= 2 × AveragingDuration`, e.g., `2 × 3.0 s`)** guarantees enclosing at least one `100%` uncontaminated hardware block regardless of switch phase—whereas continuous or rapid `< 3 s/step` increments are causally attributed to their window-mean `mA` and grouped into **`0.25 mA` quarter-mA Ramp-Sweep Bins (`◇`, or `0.05 mA` for `< 0.40 mA` micro-sweeps)** requiring the same unified **`>= 2` blocks (`>= 6.0 s`)** whenever `>= 3` plateaus exist (`>= 1` block fallback in pure continuous sweeps), with exact `mA`-span hover provenance and a **Focus + Context** background underlay of all included and excluded transition blocks (Feldmann et al., 2021, 2022; Binder et al., 2023; Swinnen et al., 2023). Across both **`2 Hz / 20 Hz` on-chip `BrainSenseLfp` (`LSB / a.u.`)** and **`250 Hz` `BrainSenseTimeDomain` (`1.0 s` sliding RMS `µV_rms`)**, every step is summarized via all-sample **`Mean ± SEM`** (`●` settled `>= 4` blocks, `○` brief `1–3` blocks, `◇` ramp sweep; **`Step Median`** in hover) without lower-tail censoring or regression smoothing, preserving `< 0%` enhancement and supra-peak rebounds (`has_rebound`). Automatic landmarks enforce **`I_min < I_max`** and **`Suggested Upper > Suggested Lower`** (`ED20` onset with `>= 6`-block sustained support on brief holds; `ED75` at `mA >= I_min`, advancing to the `>= 50%` remaining-drop **`Post-Onset Knee`** or bracketing the **`Pre-Cliff Step`** when suppression occurs only at the final step; Stanslaski et al., 2024).

---

## 7. Directional & Ring Contact Ranking (`MCR`) & Published Projection Formulations

### SenSight `1-3-3-1` & Cylindrical `4-Ring` Geometry, Published Projections & Method Agreement (`dsp/monopolar_review.py`)
On Medtronic SenSight™ directional leads (`r = 0.65 mm` outer radius, `1.5 mm` contact length, `0.5 mm` edge gap / `2.0 mm` center-to-center pitch on `B33005`, `1.5 mm` edge gap / `3.0 mm` pitch on `B33015`; segment azimuths `A = 0°`, `B = 120°`, `C = 240°`) and cylindrical 4-ring leads (`3389` `2.0 mm` pitch, `3387` `3.0 mm` pitch, `3391` `7.0 mm` pitch), CommonSense decouples **channel spectral extraction** (`250 Hz` median-Welch PSD + `FOOOF` [`specparam`] periodic prominence in `dB` above `1/f` or linear band power; explicit `Inconclusive` status without silent `LZC` substitution when periodic beta prominence is zero across all channels) from **spatial contact projection**:

- **Behnke Inverse-Square Projection (`1/d²`, 2025):** Computes the unnormalized inverse-square midpoint sum \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\) strictly across the `9` directional bipolar midpoints (`1A–1B`, `1B–1C`, `1A–1C`, `2A–2B`, `2B–2C`, `2A–2C`, `1A–2A`, `1B–2B`, `1C–2C`) onto the `6` directional segments `1A–2C` in primary directional mode (`method="behnke"`, leaving outer rings `0` and `3` unscored `N/A`), and across all `12` bipolar midpoints (`9` directional pairs plus `0–1`, `1–2`, `2–3`) onto all `8` contacts (`0, 1A–2C, 3`) in supplementary 8-contact mode (`method="behnke_8contact"`, `extended_8contact=True`) (Behnke et al., *Mov. Disord.* 2025 Supplement; Behnke et al., *npj Parkinson's Dis.* 2026 Eq. 3).
- **Strelow-Weighted Beta Estimate (`1/d`, 2022):** Computes the endpoint-only inverse-distance weighted average \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\) across directional channels directly involving segment \(c \in \{1A,\dots,2C\}\) using exact cylindrical chord `0.65·√3 ≈ 1.126 mm` (with optional `1.33 mm` OSF chord override; Strelow et al., *Brain Sci.* 2022 Eq. 1 & OSF MATLAB `osf.io/94yfw/`). CommonSense implements this spatial projection step rather than the full hierarchical peak-selection `DETEC` workflow.
- **Busch Frequency-Ratio Projection (`Vertical × Ring`, 2023):** Evaluates frequency-by-frequency vertical-pair directional share multiplied by the flanking ring spectrum over `1A–2C` prior to band averaging: \(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\) with \(\text{ring}(1) = 0\text{–}2\) and \(\text{ring}(2) = 1\text{–}3\), leaving outer rings `0` and `3` unscored (`N/A`) and requiring all `5` constituent pairs (Busch et al., *Mov. Disord.* 2023).
- **Ring-Contact Ranking (`Strelow-derived endpoint 1/d`):** Evaluates the endpoint-only `1/d` weighted average \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\) across omnidirectional ring pairs (`0:{01,02,03}`, `1:{01,12,13}`, `2:{02,12,23}`, `3:{03,13,23}`) using lead-specific center-to-center spacing (`2.0 mm` on `B33005`/`3389`, `3.0 mm` on `B33015`/`3387`, `7.0 mm` on `3391`).

### Cross-Method Agreement & Exploratory Geometry (`dsp/monopolar_review.py`)
- **Method Agreement (`method="comparison"`):** Compares the top-ranked directional contacts across all eligible published directional estimators (`Strelow 2022`, `Busch 2023`, `Behnke 2025`) without fabricating a synthetic average score or applying ring-chain rescaling. Reports canonical `agreement["status"]` schema codes (`unanimous`, `majority`, `available_unanimous`, `single_method`, `single_method_tied`, `no_consensus` on `1/1/1` splits or multi-method `#1` ties with `abstaining_method_ids`, or `unavailable`) alongside localized `presentation_label` strings (`3/3 methods agree`, `2/3 methods agree`, `2/2 available methods agree`, `No contact consensus`, `Single-method estimate`, `Estimate unavailable`), and derives single-contact recommendations (`#1`, `#2`, `z_CoG`, current steering, and sensing-pair compatibility) only when an explicit single `#1` contact is resolved.
- **Exploratory Azimuthal Current Steering (`compute_fractional_current_split`):** CommonSense geometric heuristic decomposing the Step 3 3D dipole azimuth \(\theta_{\text{CoG}}\) onto the two flanking `120°` segments via \(w_1 = \sin(120^\circ - \Delta\theta)\) and \(w_2 = \sin(\Delta\theta)\), quantized to `5%` programmer steps and gated by `DSI`.

---

## 8. Chronic Dual-Threshold Residency & Point-by-Point Closed-Loop `mA` Output Coupling

In Medtronic Percept™ Dual-Threshold `aDBS` (Velisar et al., *Brain Stimul.* 2019; Stanslaski et al., *npj Parkinson's Dis.* 2024), the real-time IPG controller operates a 3-state hysteresis law (`LFP > P_high` ramps current up toward \(I_{\max}\); `P_low ≤ LFP ≤ P_high` holds current constant with \(\Delta I = 0\); `LFP < P_low` ramps current down toward \(I_{\min}\)). On 10-minute chronic `LFPTrendLogs`, CommonSense (`compute_threshold_zone_residency` & `_compute_amp_output_coupling` in `dsp/timeline.py`) stratifies **Daytime Awake (`08:00–22:00`)** from **Nocturnal Sleep (`22:00–08:00`)** (van Rheede et al., 2022) and evaluates every valid closed-loop bin \(t_i\) strictly against its own contemporaneous active hardware limits \(0 \le I_{\min}(t_i) < I_{\max}(t_i) \le 25.5\text{ mA}\):

\[
\tau(t_i) = \max\!\Big(0.05\text{ mA},\; 0.05 \cdot \big(I_{\max}(t_i) - I_{\min}(t_i)\big)\Big)
\]

\[
\mathbb{I}_{\max}(t_i) = \mathbf{1}\!\big[I(t_i) \ge I_{\max}(t_i) - \tau(t_i)\big], \qquad
\mathbb{I}_{\min}(t_i) = \mathbf{1}\!\big[\neg \mathbb{I}_{\max}(t_i) \;\wedge\; I(t_i) \le I_{\min}(t_i) + \tau(t_i)\big]
\]

\[
\%\text{At } I_{\max} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\max}(t_i), \qquad
\%\text{At } I_{\min} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\min}(t_i), \qquad
\%\text{Modulating} = \max\!\big(0,\; 100 - \%\text{At } I_{\max} - \%\text{At } I_{\min}\big)
\]

\[
\Delta_{\text{sleep}}\% = 100 \times \frac{\bar{I}_{\text{sleep}} - \bar{I}_{\text{awake}}}{\bar{I}_{\text{awake}}} \qquad \big(N_{\text{aw}} > 0,\; N_{\text{sleep}} > 0,\; \bar{I}_{\text{awake}} > 0.05\text{ mA}\big)
\]

- **Global Display Time Zone & Canonical UTC Invariant (`core/config.py`, `dsp/timeline.py`):** Percept™ JSON timestamps (`DateTime`, `FirstPacketDateTime`) remain strictly UTC inside raw storage, multi-file merges, `GroupHistory` matching, and Session Snapshot `pruned_dataset` exports. Display shifting by `utc_offset_minutes` (`Auto` from `ProgrammerUtcOffset` with safe UTC fallback when redacted/missing, or clinician city-named manual override across `UTC-12:00..UTC+14:00`) occurs once at emission (`prepare_lfp_plot_data`, `shift_event_logs_for_display`, and `DataView._format_iso_timestamp_display` across all modalities), guaranteeing zero double-shifting.
- **Guarded Circular 2-State Circadian Sleep Trough Fit (`estimate_circadian_sleep_window`):** Clinicians may edit `(h_wake, h_bed)` manually (midnight-wrapping safe) or run 1-click LFP trough estimation over bilateral robust z-scored hourly medians \(z_h = (\tilde{L}_h - \operatorname{median}(\tilde{L})) / \sigma_{\text{rob}}\) minimizing within-state SSE across physiological core sleep spans \(D \in [6, 8]\text{ h}\) (plus the non-parametric `L5` circadian nadir midpoint) with \(\bar{z}_{\text{sleep}} < \bar{z}_{\text{awake}}\), accepted strictly when \(N_{\text{days}} \ge 3\), \(\ge 18/24\) populated clock hours, \(R^2 = 1 - \text{SSE}/\text{SST} \ge 0.25\), and raw diurnal drop \((\tilde{L}_{\text{awake}} - \tilde{L}_{\text{sleep}})/\tilde{L}_{\text{awake}} \ge 15\%\).
- **Multi-Epoch Reprogramming & Incomplete-History Provenance:** When a window spans a clinician limit change (e.g., tightening \(I_{\max}: 3.30 \to 2.80\text{ mA}\)), each bin is judged against its contemporaneous ceiling and summarized per limit epoch (`limit_epochs`); if an incomplete hospital JSON contains bins exceeding logged limits (\(I(t_i) > I_{\max}(t_i) + 0.05\text{ mA}\)), CommonSense never overwrites \(I_{\max}\) and surfaces a `limit_provenance_note`.
- **Exception-Only Neutral Physics Observations, Descriptive Open-Loop Quantiles & Zero-PHI Clinical Context Note:** Residency banners (`Signal Pattern:` and `Output Coupling Pattern:`) never emit prescriptive tuning verbs and never parrot visible bar percentages: `Output Coupling Pattern:` flags ceiling/floor hysteresis retention (\(\%\text{At } I_{\max} \ge 70\%\) or \(\%\text{At } I_{\min} \ge 70\%\) with daytime Hold \(\ge 45\%\)), while `Signal Pattern:` appears strictly for non-obvious caveats (nocturnal-only windows, `< 4`-bin low-sample windows, or active `closed_loop_adbs` with daytime Hold \(\ge 85\%\) discriminating **Active Sub-Minute Modulation** vs. **Wide Deadband / Minimal Modulation**). Unconfigured open-loop `cDBS` sessions report pure descriptive `P25 / P50 / P75` baseline quantiles (no tautological percentile residency simulation), and optional static reference overlays (`Custom Reference` / `Patient aDBS Group`) are explicitly scoped as historical bin counts without a closed-loop feedback model—paired with a clinician-authored Patient & Clinical Context Note persisted in Session Snapshots and excluded from Zero-PHI bug reports.

---

## References

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Medtronic plc.** *BrainSense™ Technology Clinical & Scientific Compendium.* Medtronic Clinical Compendium `UC202218323b EN`.
3. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
4. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
5. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
6. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
7. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
8. **Lagarias JC, Reeds JA, Wright MH, Wright PE.** (1998). *Convergence properties of the Nelder–Mead simplex method in low dimensions.* **SIAM Journal on Optimization**, 9(1), 112–147. DOI: [10.1137/S1052623496303470](https://doi.org/10.1137/S1052623496303470).
9. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
10. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
11. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
12. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
13. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
14. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
15. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
16. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
17. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
18. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
19. **Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD.** (1972). *Statistical Inference under Order Restrictions: The Theory and Application of Isotonic Regression.* John Wiley & Sons.
20. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
21. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
22. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
23. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
24. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
25. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
26. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169).
27. **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
28. **Velisar A, Syrkin-Nikolau J, Blumenfeld Z, et al.** (2019). *Dual threshold neural closed loop deep brain stimulation in Parkinson disease patients.* **Brain Stimulation**, 12(4), 868–876. DOI: [10.1016/j.brs.2019.02.020](https://doi.org/10.1016/j.brs.2019.02.020).
