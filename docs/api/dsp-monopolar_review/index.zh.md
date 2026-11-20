# `dsp.monopolar_review`

方向性（`1A–2C`）与环状（`0–3`）单极触点审查排序（`MCR v2.1`）、多算法共识、`5%` 电流分流与感知 `FOI` 推荐引擎。

```python
from dsp.monopolar_review import MonopolarReviewProcessor
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`MonopolarReviewProcessor`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.md) | Clinical Monopolar Review (MCR) spatial ranking & localization mixin. |

</div>

## 空间投影算子、多算法共识、电流分流与治疗窗融合方法

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`MonopolarReviewProcessor.prepare_monopolar_review_ranking`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.prepare_monopolar_review_ranking.md) | Compute MCR v2 hardware-eligible spatial estimates and agreement. |
| [`MonopolarReviewProcessor.compute_behnke_directional_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_behnke_directional_estimates.md) | Compute pure Behnke 3D midpoint inverse-square directional scores. |
| [`MonopolarReviewProcessor.compute_strelow_directional_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_strelow_directional_estimates.md) | Compute pure Strelow directional estimates (exponent fixed to 1). |
| [`MonopolarReviewProcessor.compute_busch_directional_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_busch_directional_estimates.md) | Compute frequency-first Busch directional estimates. |
| [`MonopolarReviewProcessor.compute_strelow_ring_level_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_strelow_ring_level_estimates.md) | Compute pure Strelow-derived ring-level endpoint estimates. |
| [`MonopolarReviewProcessor.compute_muller_ring_level_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_muller_ring_level_estimates.md) | Compute vectorized Muller et al. (2025) pattern-based ring estimates. |
| [`MonopolarReviewProcessor.compute_behnke_derived_normalized_ring_estimates`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_behnke_derived_normalized_ring_estimates.md) | Compute Behnke-derived normalized 3-pair ring estimates (§4.2). |
| [`MonopolarReviewProcessor.compute_method_agreement`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_method_agreement.md) | Compute explicit method agreement without score promotion. |
| [`MonopolarReviewProcessor.compute_fractional_current_split`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.compute_fractional_current_split.md) | Compute exploratory 5%-quantized geometric current-split heuristics. |
| [`MonopolarReviewProcessor.recommend_brainsense_foi_and_check_aliases`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.recommend_brainsense_foi_and_check_aliases.md) | Recommend a 5 Hz BrainSense FOI window and check stimulation aliases. |
| [`MonopolarReviewProcessor.fuse_mcr_with_therapeutic_window`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.fuse_mcr_with_therapeutic_window.md) | Join MCR contact rows with bedside therapeutic-window measurements. |

</div>
