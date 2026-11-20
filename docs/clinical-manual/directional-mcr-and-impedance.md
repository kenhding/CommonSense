# Directional Contact Ranking (`MCR`) & Lead Impedance

Post-operative directional contact mapping on **SenSight™ `1-3-3-1` leads (`B33005` / `B33015`)** involves **8 physical contacts (`0, 1A, 1B, 1C, 2A, 2B, 2C, 3`)** and **15 bipolar survey channels per hemisphere**. CommonSense turns an OFF-stimulation **BrainSense™ Survey (`LFPMontage`)**, **Indefinite Streaming**, or **Calibration Test** recording into a ranked contact map, a `5%`-quantized directional current-steering split, and a Medtronic Percept™ sensing compatibility action.

---

## 1. Directional Contact Ranking (`MCR`) — 4-Tab Workbench & Projection Methods

### How to Interact with `MCR` in CommonSense
1. Select **`BrainSense Survey`** (or **`Indefinite Streaming`** / **`Calibration Tests`**) under **Select Data Access**—or click **`Monopolar Review`** in the `Clinical Visit Workflow Preset` bar—and enable **`Monopolar Review (MCR) & Lead Map`** under **View Additional Information**. *(On `BrainSense Survey`, **`Auto-Select Companion Survey Passes (3-Pass Session)`** automatically merges sequential passes into the complete `15-channel` montage per hemisphere.)*
2. **2-Column Scope-First MCR Toolbar (`Contact Scope` + `:material/tune: Biomarker & Tune`):**
    - **`Contact Scope` Segmented Control:** Switch cleanly between **`6 Segments (1A–2C)`** (`3` published directional estimators -> `/3` agreement, mounting `lead_1_3_3_1_directional.svg`) and **`4 Rings (0–3)`** (mounting the `360°` omnidirectional `lead_4_ring_omni.svg` schematic even on `1-3-3-1` leads; `2` published ring estimators `Strelow Ring` + `Muller 2025` -> **`/2`** when extensions are OFF, dynamically expanding to **`/3`** with `(incl. Experimental)` provenance when **`Experimental method extensions`** is ON).
    - **`:material/tune: Biomarker & Tune` Popover:** Configure **Target Frequency Band** (`Beta 13–30 Hz` UI default, `Extended Beta 13–35 Hz` matching Strelow 2022 / Busch 2023 / Behnke 2025, `Theta–Alpha 4–12 Hz`, `Theta 4–8 Hz`, `Finely-Tuned Gamma 60–90 Hz`, or `Custom Band Hz`), **Primary Ranking Biomarker** (`FOOOF` / `specparam` periodic prominence in `dB` above `1/f` [`1.0 dB = 0.10` `log10` units] with optional `ms-specparam` **BIC Peak Model Selection**, `Raw Band Power`, or `Prolonged Burst %`), **Experimental method extensions** toggle (`default OFF`), and optional single-method **Projection method override**. *(When only a single directional survey pass `Pass 2` is selected, Strelow automatically falls back to `horizontal_only_2026`.)*
3. **Clinical Monopolar Review Summary Card:** Inspect at a glance **`Rank #1 Candidate Contact`**, **`Rank #2 Runner-Up Contact`**, **`Window Stability & Method Agreement`** (reporting `3/3 methods agree on #1` or `2/3 methods agree on #1` when published directional methods converge, or explicit `No Contact Consensus` / `Tied #1` / `Inconclusive` status when methods split `1/1/1`, tie at `#1`, or detect no periodic beta peak—never silently substituting `LZC` into beta contact rankings or fabricating a synthetic average winner), **`3D Center-of-Gravity & Fractional Current Steering (5% Programmer Steps)`** (`z_CoG` depth in `mm` along the lead shaft and `θ_CoG` azimuth across `0° / 120° / 240°`), **`Simultaneous-Pass Dipole & Network Check`** (`180° Phase Reversal` polarity inversion & volume-conduction-insensitive `Within-Pass wPLI` [Vinck et al., 2011], plus separate `Lempel–Ziv Complexity [LZC]` exploratory telemetry [Darcy et al., 2022; Lempel & Ziv, 1976]), and the **`Medtronic Percept™ Tablet Programming & Sensing Action`** badge.
4. **4-Tab Interactive Workbench:**
    - **Tab 1 (`3D Lead Schematic & Ranking`):** Inspect the interactive **3D SenSight™ `1-3-3-1` or Quadripolar `4-Ring` Lead Schematic** + **Axial `120°` Cross-Section** (with **`Method agreement` / `Strelow` / `Busch` / `Behnke` / `Ring-contact ranking`** switcher), review the clinical ranking table (`N/A` on unscored outer contacts `0` and `3`), or expand **`Bedside Clinical Therapeutic Window (mA) & Side-Effect Fusion`** to combine LFP scores with observed bedside onset/side-effect `mA` thresholds.
    - **Tab 2 (`Step 1 · Intermediate Bipolar Aperiodic (1/f) & Peak Fit vs. Raw`):** Tune global **Aperiodic (`1/f`) & Peak Fit** (`FOOOF` / `specparam`) and **BIC Peak Model Selection** (`ms-specparam`) settings (`1A` / `1B`) or apply a **per-channel peak-fit override** (`1C`).
    - **Tab 3 (`Step 2 · Spatial Projection Weight Matrix W_cb`):** Inspect exact effective projection weights (\(W_{c,b}\)) and channel contribution matrices (\(C_{c,b}\), whose row sums reconstruct the active contact scores; for Busch frequency-ratio projection, displays the effective pair-to-segment mapping with a dedicated method note), or **exclude noisy/artifactual bipolar pairs**.
    - **Tab 4 (`Step 3 · 3D CoG, Phase-Reversal & wPLI`):** Inspect 3D dipole localization, zero-lag `180°` phase reversal across within-pass adjacent pairs, and volume-conduction-insensitive `wPLI`.

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/mcr_directional_lead.svg" alt="SenSight 1-3-3-1 Directional Contact Ranking and Axial Cross-Section" style="max-width: 620px;">
  </div>
  <figcaption>
    <strong>Figure 1 · 3D Directional Contact Ranking &amp; Axial Orientation Map (SenSight™ <code>1-3-3-1</code>).</strong>
    Rank <code>#1</code> sweet-spot segment (rose-coral <code>#E11D48</code>) and Rank <code>#2</code> runner-up (warm amber <code>#FDE68A</code>) stand out immediately against brushed platinum context contacts, paired with the physical <code>0.0–6.0 mm</code> depth ruler, 3D center-of-gravity (<code>z_CoG</code>), active cathode badge (<code>Stim −</code>), and axial orientation wheels (<code>ANT 0° · 120° · 240°</code>).
  </figcaption>
</figure>

### Published Spatial Projection Methods & Method Agreement
Because Percept™ measures **bipolar potential differences** (\(V_i - V_j\)) rather than monopolar voltages, CommonSense projects bipolar channel features onto individual SenSight™ contacts (`r = 0.65 mm` outer radius, `1.5 mm` contact length, `0.5 mm` edge gap / `2.0 mm` center-to-center pitch on `B33005`, `1.5 mm` edge gap / `3.0 mm` center-to-center pitch on `B33015`; `dsp/monopolar_review.py`) and cylindrical 4-ring leads (`3389` `0.5 mm` / `2.0 mm` pitch, `3387` `1.5 mm` / `3.0 mm` pitch, `3391` `3.0 mm` contact length / `4.0 mm` edge gap / `7.0 mm` pitch). Channel spectra are estimated with CommonSense's `250 Hz` median-Welch + `FOOOF` (`specparam`) periodic front-end (distinct from each original study's FieldTrip `powspctrm` / `ft_specest_irasa` preprocessing):

| Method in UI | Spatial Projection Formula & Scope | Provenance |
|---|---|---|
| **Behnke Inverse-Square (`1/d²`, 2025)** | Unnormalized inverse-square midpoint sum \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\) strictly over the `9` directional bipolar midpoints (`1A–1B`, `1B–1C`, `1A–1C`, `2A–2B`, `2B–2C`, `2A–2C`, `1A–2A`, `1B–2B`, `1C–2C`) onto the `6` directional segments `1A–2C` (outer rings `0, 3` unscored `N/A`; ring pairs excluded). | Behnke et al., *Mov. Disord.* (2025) Supplement; Behnke et al., *npj Parkinson's Dis.* (2026) Eq. 3 |
| **Strelow-Weighted Beta Estimate (`1/d`, 2022)** | Endpoint-only `1/d` weighted average \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\) across directional bipolar channels directly involving segment \(c \in \{1A,\dots,2C\}\) using exact cylindrical chord `0.65·√3 ≈ 1.126 mm` (implements the spatial contact-weighting step rather than full hierarchical `DETEC` peak selection; outer rings `0, 3` unscored `N/A`). | Strelow et al., *Brain Sci.* (2022) Eq. 1 & OSF MATLAB (`osf.io/94yfw/`) |
| **Busch Frequency-Ratio Projection (`Vertical × Ring`, 2023)** | Frequency-by-frequency vertical-pair directional share multiplied by flanking ring spectrum over the `6` directional segments (`1A–2C` only; outer rings `0, 3` unscored `N/A`): \(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\) with \(\text{ring}(1) = 0\text{–}2\) and \(\text{ring}(2) = 1\text{–}3\) (requires all `5` constituent channels). | Busch et al., *Mov. Disord.* (2023) |
| **Ring-contact ranking (`Strelow-derived endpoint 1/d`)** | Endpoint-only `1/d` weighted average \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\) over omnidirectional ring pairs (`0:{01,02,03}`, `1:{01,12,13}`, `2:{02,12,23}`, `3:{03,13,23}`) using lead-specific center-to-center spacing (`2.0 mm` on `B33005`/`3389`, `3.0 mm` on `B33015`/`3387`, `7.0 mm` on `3391`). | Strelow et al., *Brain Sci.* (2022) Eq. 1 ring-level endpoint formulation |
| **Muller Pattern-Based Ring Estimate (`4 Rings, 2025`)** | Combines Method 1 (`Arr3`, mean of the 3 ring pairs sharing ring \(r\)) and Method 2 (`Arr4`, flanking pair `0–2` for Ring `1` and `1–3` for Ring `2`) via element-wise maximum \(\text{Arr\_tot} = \max(\text{Arr3}, \text{Arr4})\) across the complete 6-ring-pair matrix (`01, 02, 03, 12, 13, 23`), paired with the online Selection & Elimination Decision Trees. | Muller et al., *npj Parkinson's Dis.* (2025) Fig. 4–5 & OSF MATLAB (`osf.io/j9v24/`) |
| **Method agreement** | Evaluates scope-pure `1:1` consensus across eligible estimators in the active universe (`Behnke 2025`, `Strelow 2022`, `Busch 2023` -> `/3` on `6 Segments`; `Strelow Ring`, `Muller 2025` -> `/2` on `4 Rings`) without cross-universe rank broadcasting: reports canonical `agreement.status` codes (`unanimous`, `majority`, `available_unanimous`, `single_method`, `single_method_tied`, `no_consensus`, or `unavailable`) alongside localized `presentation_label` values (`3/3 methods agree`, `2/3 methods agree`, `2/2 methods agree`, `No contact consensus`, `Single-method estimate`, `Estimate unavailable`). | CommonSense scope-pure agreement review |
| **Behnke-derived normalized ring estimate — Experimental** *(opt-in via `Experimental method extensions` toggle; default OFF)* | Row-normalized inverse-square midpoint projection \(S_c = \sum_{i \in \{01,12,23\}} \alpha_{c,i} P_i\) with \(\alpha_{c,i} = d_{c,i}^{-2} / \sum_{j \in \{01,12,23\}} d_{c,j}^{-2}\) over the 3 adjacent ring pairs (`01, 12, 23`) onto the 4 ring levels (`0, 1, 2, 3`) for linear raw or periodic spectral density (`μV²/Hz`). Eliminates central-ring pair-count bias (`[1, 1, 1] -> [1, 1, 1, 1]`). Excluded when OFF; dynamically joins **`4 Rings (0–3)`** (`/2 -> /3 methods agree (incl. Experimental)`) when ON, and never enters `6 Segments (1A–2C)`. | CommonSense research extension (`commonsense_behnke_derived_ring3_normalized_v1`); **Clinical validation not established** |

---

## 2. Exploratory `120°` Fractional Current Steering (`5%` Programmer Steps)

When the estimated Step 3 3D dipole azimuth (\(\theta_{\text{CoG}}\)) sits between two directional segments (`A = 0°`, `B = 120°`, `C = 240°`), CommonSense provides an exploratory geometric current-steering preview formatted in Medtronic Clinician Programmer steps:

- **Heuristic Calculation (`compute_fractional_current_split`):** CommonSense software heuristic applying the **120° Tripod Law of Sines** (\(w_1 = \sin(120^\circ - \Delta\theta)\), \(w_2 = \sin(\Delta\theta)\)) gated by the **Directional Selectivity Index (`DSI`)**, rounded to **`5%` hardware increments** (always verify against bedside clinical monopolar review thresholds):
    - **Directional Steering (`DSI >= 0.20`):** Splits current across the 1–2 nearest segments (e.g., `1A 70% / 1B 30%`).
    - **Omnidirectional Ring Mode (`DSI < 0.12`):** Recommends full ring co-activation (`1A 33% / 1B 33% / 34%`) when radial asymmetry is negligible, preserving battery efficiency.

---

## 3. BrainSense™ & `aDBS` Symmetric Sensing Action & Therapeutic Window Fusion

### Hardware Constraint & White-Paper Rule
During simultaneous stimulation and **BrainSense™** streaming or closed-loop **Adaptive DBS (`aDBS`)**, the Percept™ differential sensing amplifier requires a **symmetric flanking ring dipole** around the active cathode so common-mode stimulation pulses cancel out (*Medtronic BrainSense™ Compendium*, p. 3; Thenaisie et al., *J. Neural Eng.* 2021; Binder et al., *Brain Stimul.* 2023, p. 41):

| Active Stimulation Cathode(s) | Required Percept Sensing Pair | Compatibility Status |
|---|---|---|
| **Level `1`** (`1A`, `1B`, `1C`, or Ring `1`) | **`0–2`** (`Contact 0` to `Ring 2`) | **Compatible** with single/dual-threshold `aDBS` |
| **Level `2`** (`2A`, `2B`, `2C`, or Ring `2`) | **`1–3`** (`Ring 1` to `Contact 3`) | **Compatible** with single/dual-threshold `aDBS` |
| **Dual-Level `1 + 2`** co-stimulation | **`0–3`** (`Contact 0` to `Contact 3`) | **Compatible** via wide outer-ring sandwich (`higher ECG pickup risk`) |
| **Contact `0` or Contact `3`** cathode | *None on same hemisphere* | **Open-loop `cDBS` only** (requires shifting stimulation to Level `1` or `2` for closed-loop `aDBS`) |

- **Summary-Card Tablet Action & Impedance Guard:** The **`Medtronic Percept™ Tablet Programming & Sensing Action`** badge on the MCR Summary Card automatically maps your `#1` ranked contact to its legal sensing dipole (`Sense 0–2`, `Sense 1–3`, or `Sense 0–3`), warns if an outer ring (`0` or `3`) requires shifting to Level `1`/`2` for `aDBS`, and cross-checks `Impedance` so you are alerted immediately if a required flanking ring is elevated (`> 3,000 Ω`) or open/short.
- **Bedside Clinical Therapeutic Window (`TW`) Fusion:** Expand **`Bedside Clinical Therapeutic Window (mA) & Side-Effect Fusion`** inside Tab 1 to enter bedside **`Effect Onset mA`**, **`Side-Effect Thr mA`**, and **`Limiting Side-Effect Type`** per contact; CommonSense computes **`TW = Side-Effect − Onset (mA)`** and renders a **Combined LFP + Clinical Therapeutic Window Decision Matrix** (`50%` normalized LFP score + `50%` normalized clinical `TW`). *(Blank rows remain purely optional and never penalize untested contacts.)*

---

## 4. Multi-Visit Lead Impedance & Therapy History (`dsp/device_lead.py`)

Select **`Impedance`** under **Select Data Access** to inspect three dedicated hardware views—**`Lead Contact Inspector`** (interactive 3D Lead SVG + monopolar table), **`Bipolar Pair Matrix`** (`Contact × Contact` heatmap), and **`Multi-Visit Trajectory`** (longitudinal `Ω` trends across merged JSON sessions)—alongside **`Group History`** (`Groups A–D` parameter logs):

- **App impedance flags:** The default classification flags values `< 250 Ω` as low, `> 3,000 Ω` through `4,000 Ω` as elevated, and `> 4,000 Ω` as high; supplied short-circuit threshold metadata can override the default. Active stimulation/sensing contacts and unused contacts are listed separately. These are app review categories, not universal device diagnostic limits or confirmation of a short/open circuit.
- **Longitudinal delta (`ΔΩ`):** The interactive trajectory table highlights `|ΔZ| >= 400 Ω`; its watch flag starts at `3,000 Ω`. The separate legacy longitudinal report helper uses `500 Ω` for drift. Review these flags alongside the `Groups A–D` parameter history.

---

## 5. `MCR` & Impedance Parameter Reference (`dsp/monopolar_review.py` & `dsp/device_lead.py`)

| Parameter | Default | Units / Options | Clinical & Algorithmic Role |
|---|---|---|---|
| `contact_scope` | `"auto"` | `"auto"`, `"directional_6"`, `"ring_4"` | Selects `6 Segments (1A–2C)` (`/3`) vs. `4 Rings (0–3)` (`/2` or `/3` with extension). |
| `method` | `"comparison"` | `"comparison"`, `"behnke"`, `"strelow"`, `"busch"`, `"strelow_ring"`, `"muller_ring"`, `"behnke_ring_normalized"` | Multi-method agreement (`"comparison"`) or explicit single-estimator override. |
| `feature_mode` | `"fooof_periodic_13_30"` | `"fooof_periodic_13_30"`, `"fooof_periodic_13_35"`, `"raw_beta"`, `"burst_long_pct"`, `"complexity_fallback"` | Bipolar spectral/temporal biomarker projected onto contacts. |
| `freq_band` | `(13.0, 30.0)` | `(f_low, f_high) Hz` | Target oscillation band (`(13.0, 35.0)` when `fooof_periodic_13_35` is selected). |
| `experimental_extensions_enabled` | `False` | `bool` | Enables mode-compatible experimental protocols (`behnke_ring_normalized` in `ring_4`, expanding agreement `/2 -> /3`). |
| `strelow_variant` | `"endpoint_all"` | `"endpoint_all"`, `"horizontal_only_2026"` | Uses all endpoint directional pairs or restricts to intra-level horizontal pairs (`Pass 2` fallback). |
| `window_sec` / `step_sec` | `4.0` / `1.0` | `seconds` | Sliding-window duration and step for `top1_stability_pct` temporal stability audit. |
| `min_peak_height` / `max_n_peaks` | `0.08` / `3` | `log10 power` (`0.8 dB`) / `int` | `FOOOF` periodic peak detection floor and maximum Gaussian peak count per channel. |
| `peak_width_limits` | `(1.5, 12.0)` | `Hz` | Allowed `FOOOF` peak bandwidth (`2σ`) bounds. |
| `Impedance Triage Thresholds` | `< 250`, `3,000–4,000`, `> 4,000`, `|ΔZ| >= 400` | `Ω` | Low, elevated, high, and multi-visit drift review flags in `process_impedance_data` / `compute_longitudinal_session_delta`. |

---

## References

1. **Medtronic plc.** *BrainSense™ Technology Clinical & Scientific Compendium.* Medtronic Clinical Compendium `UC202218323b EN`.
2. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
3. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2023). *Low beta-band suppression as a tool for DBS contact selection for akinetic-rigid symptoms in Parkinson's disease.* **Parkinsonism & Related Disorders**, 112, 105478. DOI: [10.1016/j.parkreldis.2023.105478](https://doi.org/10.1016/j.parkreldis.2023.105478).
4. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
5. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169).
6. **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
7. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
8. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
9. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
10. **Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CMA.** (2011). *An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias.* **NeuroImage**, 55(4), 1548–1565. DOI: [10.1016/j.neuroimage.2011.01.055](https://doi.org/10.1016/j.neuroimage.2011.01.055).
11. **Darcy N, Lofredi R, Al-Fatly B, et al.** (2022). *Spectral and spatial distribution of subthalamic beta peak activity in Parkinson's disease patients.* **Experimental Neurology**, 356, 114150. DOI: [10.1016/j.expneurol.2022.114150](https://doi.org/10.1016/j.expneurol.2022.114150).
12. **Lempel A, Ziv J.** (1976). *On the complexity of finite sequences.* **IEEE Transactions on Information Theory**, 22(1), 75–81. DOI: [10.1109/TIT.1976.1055501](https://doi.org/10.1109/TIT.1976.1055501).
