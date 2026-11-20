# `core.diagnostics`

Deterministischer Zero-PHI-Text-Scrubber und Flight-Recorder-Diagnosepaket-Generator.

```python
from core.diagnostics import (
    build_zero_phi_crash_report,
    scrub_zero_phi_text,
)
```

## Zero-PHI-Scrubbing- & Diagnosepaket-Funktionen

<div class="cs-autosummary" markdown>

| Funktion / Methode | Kurzbeschreibung |
|---|---|
| [`scrub_zero_phi_text`](../generated/core.diagnostics.scrub_zero_phi_text.md) | Redact PHI, dates, filenames, emails, and OS user paths from text. |
| [`build_zero_phi_crash_report`](../generated/core.diagnostics.build_zero_phi_crash_report.md) | Construct a deterministic, 100% Zero-PHI diagnostic crash payload. |

</div>
