# `dsp.device_lead`

单极/双极电极阻抗矩阵（`Ω`）、跨随访阻抗漂移（`ΔΩ`）与无界面纯文本病历摘要生成引擎。

```python
from dsp.device_lead import DeviceLeadProcessor
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`DeviceLeadProcessor`](../generated/dsp.device_lead.DeviceLeadProcessor.md) | Impedance matrix, group history, longitudinal delta, and EMR note DSP. |

</div>

## 电极阻抗、跨随访增量与病历摘要方法

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`DeviceLeadProcessor.process_impedance_data`](../generated/dsp.device_lead.DeviceLeadProcessor.process_impedance_data.md) | Organize monopolar and bipolar electrode impedances into matrices. |
| [`DeviceLeadProcessor.compute_longitudinal_session_delta`](../generated/dsp.device_lead.DeviceLeadProcessor.compute_longitudinal_session_delta.md) | Compute longitudinal impedance and Initial-to-Final therapy deltas. |
| [`DeviceLeadProcessor.generate_clinical_emr_note_summary`](../generated/dsp.device_lead.DeviceLeadProcessor.generate_clinical_emr_note_summary.md) | Generate structured hospital EMR / clinical progress note summary. |

</div>
