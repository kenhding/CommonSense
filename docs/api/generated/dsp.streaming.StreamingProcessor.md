# `dsp.streaming.StreamingProcessor`

```python
from dsp.streaming import StreamingProcessor
```

::: dsp.streaming.StreamingProcessor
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
| [`StreamingProcessor.audit_json_session_integrity`](dsp.streaming.StreamingProcessor.audit_json_session_integrity.md) | Audit packet, readout, and hardware-censoring integrity on JSON. |
| [`StreamingProcessor.extract_paired_brainsense_lfp_for_channel`](dsp.streaming.StreamingProcessor.extract_paired_brainsense_lfp_for_channel.md) | Extract and clock-align the paired 2 Hz `BrainSenseLfp` trace. |
| [`StreamingProcessor.reconstruct_indefinite_streaming_virtual_rings`](dsp.streaming.StreamingProcessor.reconstruct_indefinite_streaming_virtual_rings.md) | Reconstruct virtual adjacent ring channels for IndefiniteStreaming. |
| [`StreamingProcessor.apply_pats_ecg_removal`](dsp.streaming.StreamingProcessor.apply_pats_ecg_removal.md) | Apply PATS cardiac ECG artifact removal with 3-tier Pre-Flight Gate. |
| [`StreamingProcessor.apply_stim_artifact_removal`](dsp.streaming.StreamingProcessor.apply_stim_artifact_removal.md) | Apply PARRM or Notch stimulation artifact removal to 250 Hz streams. |
| [`StreamingProcessor.apply_bandpass_filter`](dsp.streaming.StreamingProcessor.apply_bandpass_filter.md) | Apply a bandpass filter to all TimeDomainData sequences in brainsense_td_data. |
| [`StreamingProcessor.crop_timedomain_interval`](dsp.streaming.StreamingProcessor.crop_timedomain_interval.md) | Crop each time-domain channel in brainsense_td_data to the selected [start_s, end_s] wall-clock time interval (in seconds), and update per-channel Integrity gap indices so only gaps with surviving samples on both sides (`s0 < gap_idx < s1`) remain. When `concatenate_gaps=True`, stitches surviving samples across any packet/stim-switch gaps into a contiguous gap-free time series for all downstream analyses and plots. |
| [`StreamingProcessor.compute_streaming_dose_response`](dsp.streaming.StreamingProcessor.compute_streaming_dose_response.md) | Compute automated mA dose-response LFP suppression curve and knees. |

</div>
