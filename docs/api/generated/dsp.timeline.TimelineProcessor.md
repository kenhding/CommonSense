# `dsp.timeline.TimelineProcessor`

```python
from dsp.timeline import TimelineProcessor
```

::: dsp.timeline.TimelineProcessor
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
| [`TimelineProcessor.prepare_lfp_plot_data`](dsp.timeline.TimelineProcessor.prepare_lfp_plot_data.md) | Prepare unified 10-minute chronic `LFPTrendLogs` series for plotting. |
| [`TimelineProcessor.summarize_sensing_epochs`](dsp.timeline.TimelineProcessor.summarize_sensing_epochs.md) | Summarize contiguous channel and FOI (`Hz`) sensing epochs. |
| [`TimelineProcessor.estimate_circadian_sleep_window`](dsp.timeline.TimelineProcessor.estimate_circadian_sleep_window.md) | Estimate patient low-LFP sleep trough via circular 2-state fit. |
| [`TimelineProcessor.compute_threshold_zone_residency`](dsp.timeline.TimelineProcessor.compute_threshold_zone_residency.md) | Compute Dual-Threshold aDBS zone residency for 24 h and awake bins. |
| [`TimelineProcessor.extract_adaptive_therapy_bouts`](dsp.timeline.TimelineProcessor.extract_adaptive_therapy_bouts.md) | Extract merged chronological `Adaptive ON` therapy bouts. |
| [`TimelineProcessor.prepare_circadian_actigraphy_heatmap`](dsp.timeline.TimelineProcessor.prepare_circadian_actigraphy_heatmap.md) | Compute 24-hour circadian LFP profile and day/night modulation stats. |
| [`TimelineProcessor.compute_circadian_distribution_shifts`](dsp.timeline.TimelineProcessor.compute_circadian_distribution_shifts.md) | Quantify circadian & cross-episode LFP (`a.u.`) and `mA` shifts. |
| [`TimelineProcessor.compute_event_triggered_lfp_response`](dsp.timeline.TimelineProcessor.compute_event_triggered_lfp_response.md) | Compute peri-event LFP trajectory aligned to logged patient events. |
| [`TimelineProcessor.compute_adbs_threshold_proposal`](dsp.timeline.TimelineProcessor.compute_adbs_threshold_proposal.md) | Compute empirical LFP quantiles (`P_low`, `P50`, `P_high`) from logs. |

</div>
