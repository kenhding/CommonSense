# `dsp.monopolar_review.MonopolarReviewProcessor`

```python
from dsp.monopolar_review import MonopolarReviewProcessor
```

::: dsp.monopolar_review.MonopolarReviewProcessor
    options:
      heading_level: 2
      show_root_heading: true
      show_root_full_path: true
      show_root_toc_entry: false
      members: false

---

## Methods & Properties

<div class="cs-autosummary" markdown>

| Member | Summary |
|---|---|
| [`MonopolarReviewProcessor.prepare_monopolar_review_ranking`](dsp.monopolar_review.MonopolarReviewProcessor.prepare_monopolar_review_ranking.md) | Compute MCR v2 hardware-eligible spatial estimates and agreement. |
| [`MonopolarReviewProcessor.compute_behnke_directional_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_behnke_directional_estimates.md) | Compute pure Behnke 3D midpoint inverse-square directional scores. |
| [`MonopolarReviewProcessor.compute_strelow_directional_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_strelow_directional_estimates.md) | Compute pure Strelow directional estimates (exponent fixed to 1). |
| [`MonopolarReviewProcessor.compute_busch_directional_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_busch_directional_estimates.md) | Compute frequency-first Busch directional estimates. |
| [`MonopolarReviewProcessor.compute_strelow_ring_level_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_strelow_ring_level_estimates.md) | Compute pure Strelow-derived ring-level endpoint estimates. |
| [`MonopolarReviewProcessor.compute_muller_ring_level_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_muller_ring_level_estimates.md) | Compute vectorized Muller et al. (2025) pattern-based ring estimates. |
| [`MonopolarReviewProcessor.compute_behnke_derived_normalized_ring_estimates`](dsp.monopolar_review.MonopolarReviewProcessor.compute_behnke_derived_normalized_ring_estimates.md) | Compute Behnke-derived normalized 3-pair ring estimates (§4.2). |
| [`MonopolarReviewProcessor.compute_method_agreement`](dsp.monopolar_review.MonopolarReviewProcessor.compute_method_agreement.md) | Compute explicit method agreement without score promotion. |
| [`MonopolarReviewProcessor.compute_fractional_current_split`](dsp.monopolar_review.MonopolarReviewProcessor.compute_fractional_current_split.md) | Compute exploratory 5%-quantized geometric current-split heuristics. |
| [`MonopolarReviewProcessor.recommend_brainsense_foi_and_check_aliases`](dsp.monopolar_review.MonopolarReviewProcessor.recommend_brainsense_foi_and_check_aliases.md) | Recommend a 5 Hz BrainSense FOI window and check stimulation aliases. |
| [`MonopolarReviewProcessor.fuse_mcr_with_therapeutic_window`](dsp.monopolar_review.MonopolarReviewProcessor.fuse_mcr_with_therapeutic_window.md) | Join MCR contact rows with bedside therapeutic-window measurements. |

</div>
