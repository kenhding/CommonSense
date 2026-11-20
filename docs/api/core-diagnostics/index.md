# `core.diagnostics`

Deterministic Zero-PHI text scrubber and flight-recorder diagnostic crash envelope builder.

```python
from core.diagnostics import (
    build_zero_phi_crash_report,
    scrub_zero_phi_text,
)
```

## Zero-PHI Scrubbing & Crash Envelope Functions

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`scrub_zero_phi_text`](../generated/core.diagnostics.scrub_zero_phi_text.md) | Redact PHI, dates, filenames, emails, and OS user paths from text. |
| [`build_zero_phi_crash_report`](../generated/core.diagnostics.build_zero_phi_crash_report.md) | Construct a deterministic, 100% Zero-PHI diagnostic crash payload. |

</div>
