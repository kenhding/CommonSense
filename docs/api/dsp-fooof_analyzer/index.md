# `dsp.fooof_analyzer`

Outlier-resistant Median-Welch PSD, `1/f` + Gaussian peak fitting (`FOOOF` / `ms-specparam`), and Tinkhauser Hilbert burst engine.

```python
from commonsense_dbs import fooof_analyzer
```

## Spectral Parameterization & Burst Quantification Functions

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`compute_robust_welch_psd`](../generated/dsp.fooof_analyzer.compute_robust_welch_psd.md) | Compute variance-reduced, artifact-resistant segment-averaged Welch PSD. |
| [`fit_fooof`](../generated/dsp.fooof_analyzer.fit_fooof.md) | Parameterize neural PSD into $1/f^\chi$ aperiodic and Gaussian peaks. |
| [`extract_canonical_beta_peak`](../generated/dsp.fooof_analyzer.extract_canonical_beta_peak.md) | Identify the dominant target-band peak from a FOOOF / SpecParam fit. |
| [`quantify_beta_bursts_and_trends`](../generated/dsp.fooof_analyzer.quantify_beta_bursts_and_trends.md) | Quantify FOOOF-guided oscillatory bursts and sliding-window trends. |

</div>
