# `core.report_exporter`

Pruned dataset builder, reloadable `.json` session snapshots, offline interactive `.html` summary reports, and EMR summaries.

```python
from core.report_exporter import ClinicalReportExporter
```

## Classes

<div class="cs-autosummary" markdown>

| Class | Description |
|---|---|
| [`ClinicalReportExporter`](../generated/core.report_exporter.ClinicalReportExporter.md) | Domain service for JSON snapshots, EMR notes, and HTML reports. |

</div>

## Session Snapshot, Summary Report & EMR Export Methods

<div class="cs-autosummary" markdown>

| Function / Method | Description |
|---|---|
| [`ClinicalReportExporter.build_pruned_dataset`](../generated/core.report_exporter.ClinicalReportExporter.build_pruned_dataset.md) | Build a pruned Medtronic-compatible JSON dataset for export. |
| [`ClinicalReportExporter.build_snapshot_export_bytes`](../generated/core.report_exporter.ClinicalReportExporter.build_snapshot_export_bytes.md) | Serialize active UI state and pruned dataset to Snapshot JSON bytes. |
| [`ClinicalReportExporter.generate_readonly_html_report`](../generated/core.report_exporter.ClinicalReportExporter.generate_readonly_html_report.md) | Generate a standalone, interactive, read-only HTML summary report. |
| [`ClinicalReportExporter.generate_emr_clinical_note`](../generated/core.report_exporter.ClinicalReportExporter.generate_emr_clinical_note.md) | Generate a trilingual plain-text Hospital EMR progress note. |

</div>
