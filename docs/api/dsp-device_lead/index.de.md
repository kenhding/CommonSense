# `dsp.device_lead`

Monopolare/bipolare Elektrodenimpedanzen (`Ω`), longitudinale Drifts (`ΔΩ`) und UI-freie Klartext-EMR-Zusammenfassungen.

```python
from dsp.device_lead import DeviceLeadProcessor
```

## Klassen

<div class="cs-autosummary" markdown>

| Klasse | Kurzbeschreibung |
|---|---|
| [`DeviceLeadProcessor`](../generated/dsp.device_lead.DeviceLeadProcessor.md) | Impedance matrix, group history, longitudinal delta, and EMR note DSP. |

</div>

## Impedanz-, Longitudinal-Delta- & EMR-Methoden

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`DeviceLeadProcessor.process_impedance_data`](../generated/dsp.device_lead.DeviceLeadProcessor.process_impedance_data.md) | Organize monopolar and bipolar electrode impedances into matrices. |
| [`DeviceLeadProcessor.compute_longitudinal_session_delta`](../generated/dsp.device_lead.DeviceLeadProcessor.compute_longitudinal_session_delta.md) | Compute longitudinal impedance and Initial-to-Final therapy deltas. |
| [`DeviceLeadProcessor.generate_clinical_emr_note_summary`](../generated/dsp.device_lead.DeviceLeadProcessor.generate_clinical_emr_note_summary.md) | Generate structured hospital EMR / clinical progress note summary. |

</div>
