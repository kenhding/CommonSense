#!/usr/bin/env python3
"""Deterministic Autosummary API Reference Builder for CommonSense MkDocs.

Generates a 3-tier Sphinx `autosummary`-style API Reference under `docs/api/`:
  1. `docs/api/index.{md,de.md,zh.md}` — Master API Reference content list.
  2. `docs/api/<module>.{md,de.md,zh.md}` — Module summary index pages with
     clean 2-column `Symbol | Description` autosummary tables.
  3. `docs/api/generated/<qualname>.md` — Standalone per-class, per-method, and
     per-function stub pages rendered live via `mkdocstrings`.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_API_DIR = ROOT_DIR / "docs" / "api"
GENERATED_DIR = DOCS_API_DIR / "generated"


@dataclass(frozen=True)
class GroupSpec:
    """Logical group of symbols inside a module summary table."""

    title_en: str
    title_de: str
    title_zh: str
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class ModuleSpec:
    """Metadata and public symbol manifest for a documented Python module."""

    module: str
    rel_file: str
    category_key: str
    class_name: str | None
    import_stmt: str
    summary_en: str
    summary_de: str
    summary_zh: str
    groups: tuple[GroupSpec, ...]


MODULE_SPECS: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        module="commonsense_dbs.engine",
        rel_file="commonsense_dbs/engine.py",
        category_key="sdk",
        class_name="PerceptSession",
        import_stmt="from commonsense_dbs import PerceptSession",
        summary_en=(
            "Object-oriented headless session facade across all 10 Medtronic "
            "Percept JSON modalities (`PerceptSession`)."
        ),
        summary_de=(
            "Objektorientierte UI-freie Sitzungs-Fassade über alle 10 "
            "Medtronic Percept JSON-Modalitäten (`PerceptSession`)."
        ),
        summary_zh=(
            "覆盖全部 10 类 Medtronic Percept JSON 数据模态的无界面会话门面类"
            "（`PerceptSession`）。"
        ),
        groups=(
            GroupSpec(
                "Session Constructors, Properties & Longitudinal Export",
                "Konstruktoren, Eigenschaften & Longitudinaler Export",
                "会话构建、属性与跨随访导出",
                (
                    "from_files",
                    "from_bytes",
                    "from_dicts",
                    "model",
                    "json_data",
                    "available_modalities",
                    "session_summary",
                    "export_merged_json",
                    "compute_longitudinal_delta",
                    "extract_group_history",
                ),
            ),
            GroupSpec(
                "Chronic 10-Min LFP Timeline, aDBS Residency & Event Snapshots",
                "Chronische 10-Min-Timeline, aDBS-Verweildauer & Snapshots",
                "慢性 10 分钟 LFP 时间轴、aDBS 驻留率与事件快照频谱",
                (
                    "prepare_timeline",
                    "estimate_circadian_sleep_window",
                    "compute_timeline_residency",
                    "propose_adbs_thresholds",
                    "compute_event_lfp_response",
                    "compute_circadian_heatmap",
                    "extract_frequency_snapshots",
                ),
            ),
            GroupSpec(
                "250 Hz Waveforms, PATS/PARRM Denoising & Acute 2 Hz Titration",
                "250-Hz-Zeitreihen, PATS/PARRM-Bereinigung & 2-Hz-Titration",
                "250 Hz 时域波形、PATS/PARRM 伪迹去噪与急性 2 Hz 滴定",
                (
                    "list_streaming_recordings",
                    "preprocess_timedomain",
                    "extract_streaming_timedomain",
                    "clean_streaming_artifacts",
                    "extract_brainsense_lfp",
                    "compute_streaming_dose_response",
                ),
            ),
            GroupSpec(
                "Spectral (FOOOF), Bursts, TF, PAC/CFC, MCR v2.1 & Impedance",
                "Spektralanalyse (FOOOF), Bursts, TF, PAC/CFC, MCR & Impedanz",
                "频谱参数化 (FOOOF)、簇发、时频、跨频耦合、MCR v2.1 与阻抗",
                (
                    "analyze_streaming_fooof_bursts",
                    "recommend_sensing_foi",
                    "compute_spectrogram",
                    "compute_scalogram",
                    "compute_cfc",
                    "compute_pac_comodulogram",
                    "rank_monopolar_contacts",
                    "analyze_impedance",
                    "generate_emr_summary",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="commonsense_dbs.tools_api",
        rel_file="commonsense_dbs/tools_api.py",
        category_key="sdk",
        class_name=None,
        import_stmt=(
            "from commonsense_dbs import (\n"
            "    ENGINE_TOOL_SCHEMAS,\n"
            "    invoke_engine_tool,\n"
            "    list_engine_tools,\n"
            "    to_json_safe,\n"
            ")"
        ),
        summary_en=(
            "OpenAI / Gemini / MCP JSON-Schema tool registry (`22` tools), "
            "dispatcher, and strict `allow_nan=False` serializer."
        ),
        summary_de=(
            "OpenAI- / Gemini- / MCP-kompatible JSON-Schema-Tool-Registry "
            "(`22` Tools), Dispatcher und `allow_nan=False`-Serialisierer."
        ),
        summary_zh=(
            "兼容 OpenAI / Gemini / MCP 的 `22` 个 JSON-Schema 工具注册表、"
            "调度器与严格 `allow_nan=False` 序列化器。"
        ),
        groups=(
            GroupSpec(
                "Agent Tool Discovery, Execution & JSON Serialization",
                "Tool-Abfrage, Ausführung & JSON-Serialisierung",
                "智能体工具枚举、调用分发与安全 JSON 序列化",
                ("list_engine_tools", "invoke_engine_tool", "to_json_safe"),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.timeline",
        rel_file="dsp/timeline.py",
        category_key="dsp",
        class_name="TimelineProcessor",
        import_stmt="from dsp.timeline import TimelineProcessor",
        summary_en=(
            "Chronic 10-minute `LFPTrendLogs` residency, mixed `cDBS + aDBS` "
            "stratification, circadian heatmaps, and peri-event trajectories."
        ),
        summary_de=(
            "Chronische 10-Minuten-`LFPTrendLogs`-Verweildauer, `cDBS + aDBS`-"
            "Stratifizierung, zirkadiane Heatmaps und Peri-Ereignis-Verläufe."
        ),
        summary_zh=(
            "慢性 10 分钟 `LFPTrendLogs` 区间驻留率、混合 `cDBS + aDBS` 分层、"
            "昼夜节律热图与事件前后响应轨迹引擎。"
        ),
        groups=(
            GroupSpec(
                "Timeline, Residency, Thresholds & Peri-Event Methods",
                "Timeline-, Verweildauer-, Schwellen- & Peri-Ereignis-Methoden",
                "慢性时间轴、区间驻留率、基线分位数与事件响应方法",
                (
                    "prepare_lfp_plot_data",
                    "summarize_sensing_epochs",
                    "estimate_circadian_sleep_window",
                    "compute_threshold_zone_residency",
                    "extract_adaptive_therapy_bouts",
                    "prepare_circadian_actigraphy_heatmap",
                    "compute_circadian_distribution_shifts",
                    "compute_event_triggered_lfp_response",
                    "compute_adbs_threshold_proposal",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.streaming",
        rel_file="dsp/streaming.py",
        category_key="dsp",
        class_name="StreamingProcessor",
        import_stmt="from dsp.streaming import StreamingProcessor",
        summary_en=(
            "`250 Hz` packet-integrity auditing, Kirchhoff virtual rings, "
            "`PATS`/`PARRM` orchestration, and stepped `mA` dose-response."
        ),
        summary_de=(
            "`250 Hz`-Paketintegritätsprüfung, virtuelle Kirchhoff-Ringe, "
            "`PATS`/`PARRM`-Steuerung und gestufte `mA`-Dosis-Wirkungs-Analyse."
        ),
        summary_zh=(
            "`250 Hz` 丢包完整性审查、基尔霍夫虚拟环重建、`PATS`/`PARRM` 编排与"
            "阶梯 `mA` 滴定量效引擎。"
        ),
        groups=(
            GroupSpec(
                "Integrity, Virtual Rings, Denoising & Dose-Response Methods",
                "Integritäts-, Virtuellring-, Bereinigungs- & Dosis-Methoden",
                "完整性审查、虚拟环重建、去噪与量效曲线方法",
                (
                    "audit_json_session_integrity",
                    "extract_paired_brainsense_lfp_for_channel",
                    "reconstruct_indefinite_streaming_virtual_rings",
                    "apply_pats_ecg_removal",
                    "apply_stim_artifact_removal",
                    "apply_bandpass_filter",
                    "crop_timedomain_interval",
                    "compute_streaming_dose_response",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.pats",
        rel_file="dsp/pats.py",
        category_key="dsp",
        class_name=None,
        import_stmt="from commonsense_dbs import pats",
        summary_en=(
            "Probabilistic Adaptive Template Subtraction (`PATS`) Kalman-RTS "
            "state-space cardiac ECG artifact removal engine."
        ),
        summary_de=(
            "Probabilistic Adaptive Template Subtraction (`PATS`) Kalman-RTS-"
            "Zustandsraum-Engine zur kardialen EKG-Artefaktbereinigung."
        ),
        summary_zh=(
            "基于概率自适应模板减除（`PATS`）与 Kalman-RTS 状态空间平滑的心电"
            "伪迹去除引擎。"
        ),
        groups=(
            GroupSpec(
                "ECG Screening, R-Peak Detection & State-Space Subtraction",
                "EKG-Screening, R-Zacken-Erkennung & Zustandsraum-Subtraktion",
                "心电门控筛查、R 波检测与状态空间模板减除函数",
                (
                    "preflight_ecg_gate",
                    "detect_r_peaks_pan_tompkins",
                    "refine_r_peaks_with_template",
                    "fit_ar_burg",
                    "kf_rts",
                    "run_pats",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.stim_artifact_remover",
        rel_file="dsp/stim_artifact_remover.py",
        category_key="dsp",
        class_name=None,
        import_stmt="from commonsense_dbs import stim_artifact_remover",
        summary_en=(
            "Period-based Artifact Reconstruction and Removal Method (`PARRM`) "
            "and narrowband folded stimulation alias scanner."
        ),
        summary_de=(
            "Period-based Artifact Reconstruction and Removal Method (`PARRM`) "
            "und Schmalband-Scanner für gefaltete Stimulationsaliase."
        ),
        summary_zh=(
            "基于周期重建的刺激伪迹去除算法（`PARRM`）与窄带折叠混叠峰扫描器。"
        ),
        groups=(
            GroupSpec(
                "Alias Detection, Period Optimization & PARRM Filtering",
                "Alias-Erkennung, Periodenoptimierung & PARRM-Filterung",
                "混叠峰检测、亚采样周期寻优与 PARRM 滤波函数",
                (
                    "compute_aliased_stim_frequencies",
                    "auto_detect_stim_frequency",
                    "scan_narrowband_artifact_peaks",
                    "find_period_lfp_parrm",
                    "periodic_filter_parrm",
                    "apply_parrm_filter",
                    "run_parrm",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.fooof_analyzer",
        rel_file="dsp/fooof_analyzer.py",
        category_key="dsp",
        class_name=None,
        import_stmt="from commonsense_dbs import fooof_analyzer",
        summary_en=(
            "Outlier-resistant Median-Welch PSD, `1/f` + Gaussian peak fitting "
            "(`FOOOF` / `ms-specparam`), and Tinkhauser Hilbert burst engine."
        ),
        summary_de=(
            "Ausreißerrobustes Median-Welch-PSD, `1/f`- & Gauß-Peak-Anpassung "
            "(`FOOOF` / `ms-specparam`) und Tinkhauser-Hilbert-Burst-Engine."
        ),
        summary_zh=(
            "抗异常值中位数 Welch 功率谱、`1/f` 与高斯谱峰参数化（`FOOOF` / "
            "`ms-specparam`）及 Tinkhauser 簇发动力学引擎。"
        ),
        groups=(
            GroupSpec(
                "Spectral Parameterization & Burst Quantification Functions",
                "Spektrale Parametrisierung & Burst-Quantifizierung",
                "频谱参数化与振荡簇发量化函数",
                (
                    "compute_robust_welch_psd",
                    "fit_fooof",
                    "extract_canonical_beta_peak",
                    "quantify_beta_bursts_and_trends",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.monopolar_review",
        rel_file="dsp/monopolar_review.py",
        category_key="dsp",
        class_name="MonopolarReviewProcessor",
        import_stmt="from dsp.monopolar_review import MonopolarReviewProcessor",
        summary_en=(
            "Directional (`1A–2C`) and ring (`0–3`) Monopolar Contact Review "
            "(`MCR v2.1`), consensus agreement, `5%` steering, and `FOI` check."
        ),
        summary_de=(
            "Direktionales (`1A–2C`) und ringbasiertes (`0–3`) Monopolares "
            "Kontaktranking (`MCR v2.1`), Methodenabgleich und `FOI`-Prüfung."
        ),
        summary_zh=(
            "方向性（`1A–2C`）与环状（`0–3`）单极触点审查排序（`MCR v2.1`）、"
            "多算法共识、`5%` 电流分流与感知 `FOI` 推荐引擎。"
        ),
        groups=(
            GroupSpec(
                "Spatial Estimators, Agreement, Steering & FOI Methods",
                "Räumliche Schätzer, Konsens, Stromaufteilung & FOI-Methoden",
                "空间投影算子、多算法共识、电流分流与治疗窗融合方法",
                (
                    "prepare_monopolar_review_ranking",
                    "compute_behnke_directional_estimates",
                    "compute_strelow_directional_estimates",
                    "compute_busch_directional_estimates",
                    "compute_strelow_ring_level_estimates",
                    "compute_muller_ring_level_estimates",
                    "compute_behnke_derived_normalized_ring_estimates",
                    "compute_method_agreement",
                    "compute_fractional_current_split",
                    "recommend_brainsense_foi_and_check_aliases",
                    "fuse_mcr_with_therapeutic_window",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.time_frequency",
        rel_file="dsp/time_frequency.py",
        category_key="dsp",
        class_name="TimeFrequencyProcessor",
        import_stmt="from dsp.time_frequency import TimeFrequencyProcessor",
        summary_en=(
            "Gap-safe Short-Time Fourier Transform (`STFT`) spectrograms and "
            "segment-isolated Complex Morlet Wavelet (`CWT`) scalograms."
        ),
        summary_de=(
            "Lückensichere Kurzzeit-Fourier-Spektrogramme (`STFT`) und "
            "segmentisolierte komplexe Morlet-Wavelet-Skalogramme (`CWT`)."
        ),
        summary_zh=(
            "丢包安全的短时傅里叶变换（`STFT`）时频谱与分段隔离复 Morlet 连续"
            "小波（`CWT`）尺度谱引擎。"
        ),
        groups=(
            GroupSpec(
                "Time-Frequency Spectrogram & Scalogram Methods",
                "Zeit-Frequenz-Spektrogramm- & Skalogramm-Methoden",
                "时频谱图与小波尺度谱方法",
                (
                    "prepare_brainsense_timedomain_spectrogram",
                    "prepare_brainsense_timedomain_scalogram",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.pac_cfc",
        rel_file="dsp/pac_cfc.py",
        category_key="dsp",
        class_name="PacCfcProcessor",
        import_stmt="from dsp.pac_cfc import PacCfcProcessor",
        summary_en=(
            "Tort Kullback-Leibler Modulation Index (`PAC` / `PPC` / `AAC`) "
            "sliding trajectories and `2D` surrogate-normalized comodulograms."
        ),
        summary_de=(
            "Tort-Kullback-Leibler-Modulationsindex (`PAC` / `PPC` / `AAC`) "
            "im Gleitfenster und `2D`-Surrogat-normierte Komodulogramme."
        ),
        summary_zh=(
            "基于 Tort KL 调制指数的一维滑动窗跨频耦合（`PAC`/`PPC`/`AAC`）与"
            "二维替代数据归一化共调制谱引擎。"
        ),
        groups=(
            GroupSpec(
                "1D Sliding CFC & 2D Comodulogram Methods",
                "1D-Gleitfenster-CFC- & 2D-Komodulogramm-Methoden",
                "一维动态跨频耦合与二维共调制谱方法",
                (
                    "prepare_brainsense_timedomain_cfc",
                    "prepare_2d_pac_comodulogram",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="dsp.device_lead",
        rel_file="dsp/device_lead.py",
        category_key="dsp",
        class_name="DeviceLeadProcessor",
        import_stmt="from dsp.device_lead import DeviceLeadProcessor",
        summary_en=(
            "Monopolar/bipolar electrode impedance matrices (`Ω`), multi-visit "
            "drift deltas (`ΔΩ`), and headless plain-text EMR note synthesis."
        ),
        summary_de=(
            "Monopolare/bipolare Elektrodenimpedanzen (`Ω`), longitudinale "
            "Drifts (`ΔΩ`) und UI-freie Klartext-EMR-Zusammenfassungen."
        ),
        summary_zh=(
            "单极/双极电极阻抗矩阵（`Ω`）、跨随访阻抗漂移（`ΔΩ`）与无界面纯文本"
            "病历摘要生成引擎。"
        ),
        groups=(
            GroupSpec(
                "Impedance, Longitudinal Delta & EMR Summary Methods",
                "Impedanz-, Longitudinal-Delta- & EMR-Methoden",
                "电极阻抗、跨随访增量与病历摘要方法",
                (
                    "process_impedance_data",
                    "compute_longitudinal_session_delta",
                    "generate_clinical_emr_note_summary",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="core.report_exporter",
        rel_file="core/report_exporter.py",
        category_key="core",
        class_name="ClinicalReportExporter",
        import_stmt="from core.report_exporter import ClinicalReportExporter",
        summary_en=(
            "Pruned dataset builder, reloadable `.json` session snapshots, "
            "offline interactive `.html` summary reports, and EMR summaries."
        ),
        summary_de=(
            "Pruned-Dataset-Export, wiederladbare `.json`-Sitzungs-Snapshots, "
            "interaktive Offline-`.html`-Zusammenfassungsberichte & EMR-Texte."
        ),
        summary_zh=(
            "精简数据集裁剪、可重载 `.json` 会话快照、离线交互式 `.html` "
            "摘要报告及多语言病历参数摘要导出服务。"
        ),
        groups=(
            GroupSpec(
                "Session Snapshot, Summary Report & EMR Export Methods",
                "Sitzungs-Snapshot-, Zusammenfassungsberichts- & EMR-Methoden",
                "会话快照、离线 HTML 摘要报告与病历摘要导出方法",
                (
                    "build_pruned_dataset",
                    "build_snapshot_export_bytes",
                    "generate_readonly_html_report",
                    "generate_emr_clinical_note",
                ),
            ),
        ),
    ),
    ModuleSpec(
        module="core.diagnostics",
        rel_file="core/diagnostics.py",
        category_key="core",
        class_name=None,
        import_stmt=(
            "from core.diagnostics import (\n"
            "    build_zero_phi_crash_report,\n"
            "    scrub_zero_phi_text,\n"
            ")"
        ),
        summary_en=(
            "Deterministic Zero-PHI text scrubber and flight-recorder "
            "diagnostic crash envelope builder."
        ),
        summary_de=(
            "Deterministischer Zero-PHI-Text-Scrubber und Flight-Recorder-"
            "Diagnosepaket-Generator."
        ),
        summary_zh=(
            "确定性零患者隐私（Zero-PHI）文本脱敏器与飞行记录仪匿名诊断包构建器。"
        ),
        groups=(
            GroupSpec(
                "Zero-PHI Scrubbing & Crash Envelope Functions",
                "Zero-PHI-Scrubbing- & Diagnosepaket-Funktionen",
                "零隐私文本脱敏与异常诊断负载构建函数",
                ("scrub_zero_phi_text", "build_zero_phi_crash_report"),
            ),
        ),
    ),
)


def _extract_first_line(doc: str | None) -> str:
    """Extract clean 1-line summary sentence from a Python docstring."""
    if not doc:
        return "—"
    lines: list[str] = []
    for raw in doc.strip().splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        lines.append(stripped)
    joined = " ".join(lines).replace("|", r"\|")
    return joined


def _load_ast_summaries(spec: ModuleSpec) -> tuple[str, dict[str, str]]:
    """Return `(class_summary, {symbol_name: one_line_summary})` via AST."""
    tree = ast.parse(
        (ROOT_DIR / spec.rel_file).read_text(encoding="utf-8"),
        filename=spec.rel_file,
    )
    summaries: dict[str, str] = {}
    cls_summary = ""
    if spec.class_name:
        cls_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == spec.class_name
        ]
        if not cls_nodes:
            raise ValueError(
                f"Missing class {spec.class_name} in {spec.rel_file}"
            )
        cls_node = cls_nodes[0]
        cls_summary = _extract_first_line(ast.get_docstring(cls_node))
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                summaries[item.name] = _extract_first_line(
                    ast.get_docstring(item)
                )
    else:
        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                summaries[item.name] = _extract_first_line(
                    ast.get_docstring(item)
                )
    return cls_summary, summaries


def _mod_slug(module_name: str) -> str:
    """Convert dotted module name to dot-free Markdown stem for i18n safety."""
    return module_name.replace(".", "-")


def _write_generated_class_stub(
    spec: ModuleSpec, cls_summary: str, summaries: dict[str, str]
) -> Path:
    """Write standalone class stub page with summary table of its members."""
    assert spec.class_name is not None
    qual = f"{spec.module}.{spec.class_name}"
    out_path = GENERATED_DIR / f"{qual}.md"
    del cls_summary

    rows: list[str] = []
    for grp in spec.groups:
        for sym in grp.symbols:
            member_qual = f"{qual}.{sym}"
            label = f"`{spec.class_name}.{sym}`"
            rows.append(
                f"| [{label}]({member_qual}.md) | {summaries.get(sym, '—')} |"
            )

    content = (
        f"# `{qual}`\n\n"
        f"```python\n{spec.import_stmt}\n```\n\n"
        f"::: {qual}\n"
        f"    options:\n"
        f"      heading_level: 2\n"
        f"      show_root_heading: true\n"
        f"      show_root_full_path: true\n"
        f"      show_root_toc_entry: false\n"
        f"      members: false\n\n"
        f"---\n\n"
        f"## Methods & Properties\n\n"
        f'<div class="cs-autosummary" markdown>\n\n'
        f"| Member | Summary |\n"
        f"|---|---|\n" + "\n".join(rows) + "\n\n</div>\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def _write_generated_symbol_stub(spec: ModuleSpec, sym: str) -> Path:
    """Write standalone function, method, or property stub page."""
    if spec.class_name:
        qual = f"{spec.module}.{spec.class_name}.{sym}"
        short_title = f"{spec.class_name}.{sym}"
    else:
        qual = f"{spec.module}.{sym}"
        short_title = sym

    out_path = GENERATED_DIR / f"{qual}.md"
    content = (
        f"---\nhide:\n  - toc\n---\n\n"
        f"# `{short_title}`\n\n"
        f"```python\n{spec.import_stmt}\n```\n\n"
        f"::: {qual}\n"
        f"    options:\n"
        f"      heading_level: 2\n"
        f"      show_root_heading: true\n"
        f"      show_root_full_path: true\n"
        f"      show_root_toc_entry: false\n"
        f"      separate_signature: true\n"
        f"      show_signature_annotations: true\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path


def _build_module_page(
    spec: ModuleSpec,
    cls_summary: str,
    summaries: dict[str, str],
    lang: str,
) -> str:
    """Render localized module summary table page (`EN`, `DE`, `ZH`)."""
    ui = {
        "en": (
            spec.summary_en,
            "Classes",
            "Class",
            "Function / Method",
            "Description",
        ),
        "de": (
            spec.summary_de,
            "Klassen",
            "Klasse",
            "Funktion / Methode",
            "Kurzbeschreibung",
        ),
        "zh": (
            spec.summary_zh,
            "核心类",
            "类名",
            "函数 / 方法",
            "功能简述",
        ),
    }[lang]
    mod_desc, cls_hdr, cls_col, fn_col, desc_col = ui

    parts: list[str] = [
        f"# `{spec.module}`\n",
        f"{mod_desc}\n",
        f"```python\n{spec.import_stmt}\n```\n",
    ]

    if spec.class_name:
        cls_qual = f"{spec.module}.{spec.class_name}"
        parts.append(
            f"## {cls_hdr}\n\n"
            f'<div class="cs-autosummary" markdown>\n\n'
            f"| {cls_col} | {desc_col} |\n"
            f"|---|---|\n"
            f"| [`{spec.class_name}`](../generated/{cls_qual}.md) "
            f"| {cls_summary} |\n\n"
            f"</div>\n"
        )

    for grp in spec.groups:
        g_title = {
            "en": grp.title_en,
            "de": grp.title_de,
            "zh": grp.title_zh,
        }[lang]
        rows: list[str] = []
        for sym in grp.symbols:
            if spec.class_name:
                qual = f"{spec.module}.{spec.class_name}.{sym}"
                disp = f"{spec.class_name}.{sym}"
            else:
                qual = f"{spec.module}.{sym}"
                disp = sym
            rows.append(
                f"| [`{disp}`](../generated/{qual}.md) "
                f"| {summaries.get(sym, '—')} |"
            )
        parts.append(
            f"## {g_title}\n\n"
            f'<div class="cs-autosummary" markdown>\n\n'
            f"| {fn_col} | {desc_col} |\n"
            f"|---|---|\n" + "\n".join(rows) + "\n\n</div>\n"
        )
    return "\n".join(parts)


def _build_index_page(lang: str) -> str:
    """Render master `docs/api/index.{md,de.md,zh.md}` content list page."""
    meta = {
        "en": (
            "# API Reference",
            (
                "Browse CommonSense's public Python modules below. Click any "
                "module to view its **Autosummary Function & Class Table**, "
                "then click any function or method to open its standalone "
                "parameter, return-value, and usage reference page. For "
                "end-to-end cohort & AI-agent workflows, see the "
                "[**Python Toolbox & Agent SDK Guide**]"
                "(../technical/python-toolbox-and-api.md)."
            ),
            "Module",
            "Description",
            "Entries",
            (
                (
                    "sdk",
                    (
                        "1. Headless Python Toolbox & Agent SDK "
                        "(`commonsense_dbs`)"
                    ),
                ),
                ("dsp", "2. Core Signal-Processing Modules (`dsp`)"),
                (
                    "core",
                    "3. Summary Report Export & Zero-PHI Diagnostics (`core`)",
                ),
            ),
        ),
        "de": (
            "# API-Referenz",
            (
                "Übersicht aller öffentlichen Python-Module von CommonSense. "
                "Wählen Sie ein Modul für die kompakte **Autosummary-"
                "Funktionstabelle** und klicken Sie auf eine Klasse oder "
                "Funktion für deren eigene Parameter- und Beispielseite. "
                "Praxisnahe Komplettbeispiele finden Sie im "
                "[**Python-Toolbox- & Agenten-SDK-Leitfaden**]"
                "(../technical/python-toolbox-and-api.md)."
            ),
            "Modul",
            "Kurzbeschreibung",
            "Einträge",
            (
                (
                    "sdk",
                    (
                        "1. Headless-Python-Toolbox & Agenten-SDK "
                        "(`commonsense_dbs`)"
                    ),
                ),
                ("dsp", "2. Signalverarbeitungs-Kernmodule (`dsp`)"),
                (
                    "core",
                    (
                        "3. Berichts-/Snapshot-Export & Zero-PHI-Diagnostik "
                        "(`core`)"
                    ),
                ),
            ),
        ),
        "zh": (
            "# API 接口参考",
            (
                "以下为 CommonSense 公共 Python 模块总目录。点击任一模块查看"
                "**函数与类汇总目录表（Autosummary）**，再点击具体函数或方法即可"
                "打开独立的参数、返回值与代码示例页面。端到端科研队列与智能体示"
                "例请参阅 [**Python 工具箱与智能体 SDK 指南**]"
                "(../technical/python-toolbox-and-api.md)。"
            ),
            "模块路径",
            "功能概述",
            "条目数",
            (
                (
                    "sdk",
                    "1. 无界面 Python 工具箱与智能体 SDK (`commonsense_dbs`)",
                ),
                ("dsp", "2. 核心数字信号处理引擎模块 (`dsp`)"),
                ("core", "3. 摘要报告导出与零隐私诊断 (`core`)"),
            ),
        ),
    }[lang]
    h1, intro, mod_col, desc_col, cnt_col, sections = meta

    blocks = [f"{h1}\n\n{intro}\n"]
    for cat_key, sec_title in sections:
        rows: list[str] = []
        for spec in MODULE_SPECS:
            if spec.category_key != cat_key:
                continue
            n_syms = sum(len(g.symbols) for g in spec.groups) + (
                1 if spec.class_name else 0
            )
            desc = {
                "en": spec.summary_en,
                "de": spec.summary_de,
                "zh": spec.summary_zh,
            }[lang]
            slug = _mod_slug(spec.module)
            rows.append(
                f"| [`{spec.module}`]({slug}/index.md) | {desc} | `{n_syms}` |"
            )
        blocks.append(
            f"---\n\n## {sec_title}\n\n"
            f'<div class="cs-autosummary" markdown>\n\n'
            f"| {mod_col} | {desc_col} | {cnt_col} |\n"
            f"|---|---|---|\n" + "\n".join(rows) + "\n\n</div>\n"
        )
    return "\n".join(blocks)


def _short_nav_module_label(spec: ModuleSpec) -> str:
    """Return compact sidebar label without redundant package prefix."""
    short_mod = spec.module.split(".", 1)[-1]
    if spec.module == "commonsense_dbs.engine":
        return "engine (PerceptSession)"
    if spec.module == "commonsense_dbs.tools_api":
        return "tools_api (Agent Tools)"
    return short_mod


def build_api_reference_yaml_nav() -> str:
    """Build the `API Reference:` YAML block for `mkdocs.yml`."""
    cat_titles = (
        ("sdk", "commonsense_dbs (Toolbox & SDK)"),
        ("dsp", "dsp (Signal Engines)"),
        ("core", "core (Export & Zero-PHI)"),
    )
    lines = ["  - API Reference:", "      - Overview: api/index.md"]
    for cat_key, cat_title in cat_titles:
        lines.append(f"      - {cat_title}:")
        for spec in MODULE_SPECS:
            if spec.category_key != cat_key:
                continue
            slug = _mod_slug(spec.module)
            mod_lbl = _short_nav_module_label(spec)
            lines.append(f"          - {mod_lbl}:")
            lines.append(f"              - api/{slug}/index.md")
            if spec.class_name:
                cls_q = f"{spec.module}.{spec.class_name}"
                lines.append(
                    f"              - {spec.class_name} (class): "
                    f"api/generated/{cls_q}.md"
                )
            for grp in spec.groups:
                for sym in grp.symbols:
                    if spec.class_name:
                        qual = f"{spec.module}.{spec.class_name}.{sym}"
                    else:
                        qual = f"{spec.module}.{sym}"
                    lines.append(
                        f"              - {sym}: api/generated/{qual}.md"
                    )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate all Autosummary API Reference pages under `docs/api/`."""
    DOCS_API_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    for old_md in DOCS_API_DIR.glob("*.md"):
        old_md.unlink()
    for old_stub in GENERATED_DIR.glob("*.md"):
        old_stub.unlink()

    generated_count = 0
    for spec in MODULE_SPECS:
        slug = _mod_slug(spec.module)
        mod_dir = DOCS_API_DIR / slug
        mod_dir.mkdir(parents=True, exist_ok=True)
        cls_summary, summaries = _load_ast_summaries(spec)
        if spec.class_name:
            _write_generated_class_stub(spec, cls_summary, summaries)
            generated_count += 1
        for grp in spec.groups:
            for sym in grp.symbols:
                _write_generated_symbol_stub(spec, sym)
                generated_count += 1

        for lang, suffix in (("en", ".md"), ("de", ".de.md"), ("zh", ".zh.md")):
            mod_path = mod_dir / f"index{suffix}"
            mod_path.write_text(
                _build_module_page(spec, cls_summary, summaries, lang),
                encoding="utf-8",
            )

    for lang, suffix in (("en", ".md"), ("de", ".de.md"), ("zh", ".zh.md")):
        idx_path = DOCS_API_DIR / f"index{suffix}"
        idx_path.write_text(_build_index_page(lang), encoding="utf-8")

    print(
        f"Built {len(MODULE_SPECS)} module index pages (EN/DE/ZH) and "
        f"{generated_count} dedicated generated/ symbol pages."
    )


if __name__ == "__main__":
    main()
