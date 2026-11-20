# `dsp.fooof_analyzer`

抗异常值中位数 Welch 功率谱、`1/f` 与高斯谱峰参数化（`FOOOF` / `ms-specparam`）及 Tinkhauser 簇发动力学引擎。

```python
from commonsense_dbs import fooof_analyzer
```

## 频谱参数化与振荡簇发量化函数

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`compute_robust_welch_psd`](../generated/dsp.fooof_analyzer.compute_robust_welch_psd.md) | Compute variance-reduced, artifact-resistant segment-averaged Welch PSD. |
| [`fit_fooof`](../generated/dsp.fooof_analyzer.fit_fooof.md) | Parameterize neural PSD into $1/f^\chi$ aperiodic and Gaussian peaks. |
| [`extract_canonical_beta_peak`](../generated/dsp.fooof_analyzer.extract_canonical_beta_peak.md) | Identify the dominant target-band peak from a FOOOF / SpecParam fit. |
| [`quantify_beta_bursts_and_trends`](../generated/dsp.fooof_analyzer.quantify_beta_bursts_and_trends.md) | Quantify FOOOF-guided oscillatory bursts and sliding-window trends. |

</div>
