# `core.report_exporter`

精简数据集裁剪、可重载 `.json` 会话快照、离线交互式 `.html` 摘要报告及多语言病历参数摘要导出服务。

```python
from core.report_exporter import ClinicalReportExporter
```

## 核心类

<div class="cs-autosummary" markdown>

| 类名 | 功能简述 |
|---|---|
| [`ClinicalReportExporter`](../generated/core.report_exporter.ClinicalReportExporter.md) | Domain service for JSON snapshots, EMR notes, and HTML reports. |

</div>

## 会话快照、离线 HTML 摘要报告与病历摘要导出方法

<div class="cs-autosummary" markdown>

| 函数 / 方法 | 功能简述 |
|---|---|
| [`ClinicalReportExporter.build_pruned_dataset`](../generated/core.report_exporter.ClinicalReportExporter.build_pruned_dataset.md) | Build a pruned Medtronic-compatible JSON dataset for export. |
| [`ClinicalReportExporter.build_snapshot_export_bytes`](../generated/core.report_exporter.ClinicalReportExporter.build_snapshot_export_bytes.md) | Serialize active UI state and pruned dataset to Snapshot JSON bytes. |
| [`ClinicalReportExporter.generate_readonly_html_report`](../generated/core.report_exporter.ClinicalReportExporter.generate_readonly_html_report.md) | Generate a standalone, interactive, read-only HTML summary report. |
| [`ClinicalReportExporter.generate_emr_clinical_note`](../generated/core.report_exporter.ClinicalReportExporter.generate_emr_clinical_note.md) | Generate a trilingual plain-text Hospital EMR progress note. |

</div>
