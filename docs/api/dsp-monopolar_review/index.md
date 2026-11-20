# `dsp.monopolar_review`

Directional (`1A–2C`) and ring (`0–3`) Monopolar Contact Review (`MCR v2.1`), consensus agreement, `5%` steering, and `FOI` check.

```python
from dsp.monopolar_review import MonopolarReviewProcessor
```

## Classes

<div class="cs-autosummary" markdown>

| Class | Description |
|---|---|
| [`MonopolarReviewProcessor`](../generated/dsp.monopolar_review.MonopolarReviewProcessor.md) | Clinical Monopolar Review (MCR) spatial ranking & localization mixin. |

</div>

## Spatial Estimators, Agreement, Steering & FOI Methods

<div class="cs-autosummary" markdown>

| Function / Method | Description |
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
