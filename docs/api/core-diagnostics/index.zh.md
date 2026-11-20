# `core.diagnostics`

确定性零患者隐私（Zero-PHI）文本脱敏器与飞行记录仪匿名诊断包构建器。

```python
from core.diagnostics import (
    build_zero_phi_crash_report,
    scrub_zero_phi_text,
)
```

## 零隐私文本脱敏与异常诊断负载构建函数

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`scrub_zero_phi_text`](../generated/core.diagnostics.scrub_zero_phi_text.md) | Redact PHI, dates, filenames, emails, and OS user paths from text. |
| [`build_zero_phi_crash_report`](../generated/core.diagnostics.build_zero_phi_crash_report.md) | Construct a deterministic, 100% Zero-PHI diagnostic crash payload. |

</div>
