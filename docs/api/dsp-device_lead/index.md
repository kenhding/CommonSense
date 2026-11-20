# `dsp.device_lead`

Monopolar/bipolar electrode impedance matrices (`Ω`), multi-visit drift deltas (`ΔΩ`), and headless plain-text EMR note synthesis.

```python
from dsp.device_lead import DeviceLeadProcessor
```

## Classes

<div class="cs-autosummary" markdown>

| Class | Description |
|---|---|
| [`DeviceLeadProcessor`](../generated/dsp.device_lead.DeviceLeadProcessor.md) | Impedance matrix, group history, longitudinal delta, and EMR note DSP. |

</div>

## Impedance, Longitudinal Delta & EMR Summary Methods

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`DeviceLeadProcessor.process_impedance_data`](../generated/dsp.device_lead.DeviceLeadProcessor.process_impedance_data.md) | Organize monopolar and bipolar electrode impedances into matrices. |
| [`DeviceLeadProcessor.compute_longitudinal_session_delta`](../generated/dsp.device_lead.DeviceLeadProcessor.compute_longitudinal_session_delta.md) | Compute longitudinal impedance and Initial-to-Final therapy deltas. |
| [`DeviceLeadProcessor.generate_clinical_emr_note_summary`](../generated/dsp.device_lead.DeviceLeadProcessor.generate_clinical_emr_note_summary.md) | Generate structured hospital EMR / clinical progress note summary. |

</div>
