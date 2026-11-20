# `dsp.pats`

Probabilistic Adaptive Template Subtraction (`PATS`) Kalman-RTS-Zustandsraum-Engine zur kardialen EKG-Artefaktbereinigung.

```python
from commonsense_dbs import pats
```

## EKG-Screening, R-Zacken-Erkennung & Zustandsraum-Subtraktion

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`preflight_ecg_gate`](../generated/dsp.pats.preflight_ecg_gate.md) | Run automated 3-Tier Pre-Flight Gate for cardiac ECG contamination. |
| [`detect_r_peaks_pan_tompkins`](../generated/dsp.pats.detect_r_peaks_pan_tompkins.md) | Three-stage QRS detector for LFP recordings governed consistently by user parameters (fp1, fp2, thr, refractory_sec): Stage 1: Sub-beta ([fp1, fp2] Hz) Pan-Tompkins energy envelope & adaptive moving threshold (thr) with minimum inter-beat interval (refractory_sec). Stage 2: Cross-correlation re-alignment with the empirical average QRS template + local extremum snap. Stage 3 (refine=True): Amplitude-regularized matched-filter refinement sharing the exact same [fp1, fp2] passband, thr energy threshold, and refractory_sec interval. When `polarity` is None, both polarities are evaluated and the one giving the most coherent, regular beat train is kept. |
| [`refine_r_peaks_with_template`](../generated/dsp.pats.refine_r_peaks_with_template.md) | Stage 3 amplitude-regularized matched-filter refinement governed by user inputs (fp1, fp2, thr, refractory_sec). Returns (refined_peaks, score). |
| [`fit_ar_burg`](../generated/dsp.pats.fit_ar_burg.md) | Fit Autoregressive (AR) model coefficients using Burg's lattice method (exact match to MATLAB arburg). |
| [`kf_rts`](../generated/dsp.pats.kf_rts.md) | Sequential Joseph-stabilized linear Kalman Filter & Rauch-Tung-Striebel Smoother. |
| [`run_pats`](../generated/dsp.pats.run_pats.md) | Run PATS state-space Kalman-RTS cardiac template subtraction on LFP. |

</div>
