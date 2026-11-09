"""Rendered UI & Clinical Report Language-Purity Gate across EN, DE, and ZH.

Executes the full CommonSense Streamlit application via `AppTest` across all 3
longitudinal demo visits, all stacked Percept data modalities, all 12
Dual-Threshold Adaptive Stimulation `Analysis Time Window` modes (`synced`,
adaptive bouts, sensing epochs, and `custom`), read-only DataFrames, Plotly
charts, HTML clinical reports, and plain-text EMR progress notes.

Fails with exit code `1` if:
1. Any non-allowlisted multi-word English UI phrase leaks into `ZH`.
2. Any non-allowlisted `EN` multi-word UI string or English grammar/chrome
   phrase leaks untranslated into `DE` (`Deutsch`).
3. Switching `ZH -> DE -> EN` leaves any residual CJK or German-only UI labels
   in `EN` (`English`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")

import pandas as pd  # noqa: E402  # pylint: disable=wrong-import-position
import plotly.graph_objects as go  # noqa: E402  # pylint: disable=wrong-import-position
from streamlit.testing.v1 import AppTest  # noqa: E402  # pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.i18n import (  # noqa: E402  # pylint: disable=wrong-import-position
    KEY_LAST_SYNCED_EMR_LANG,
    KEY_SB_UI_LANG_WIDGET,
    KEY_TOP_UI_LANG_WIDGET,
    KEY_UI_LANG,
)
from core.report_exporter import (  # noqa: E402  # pylint: disable=wrong-import-position
    ClinicalReportExporter,
)

_MATERIAL_ICON_RE = re.compile(r":material/[a-z0-9_]+:")
_BADGE_SYNTAX_RE = re.compile(r":[a-z]+-badge\[([^\]]*)\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_STYLE_SCRIPT_RE = re.compile(
    r"<(style|script)\b[^>]*>.*?</\1>"
    r"|<span\b[^>]*\bdata-no-i18n=(?:\"1\"|'1')[^>]*>[^<]*</span>",
    re.IGNORECASE | re.DOTALL,
)
_PERCEPT_CONTACT_ENUM_RE = re.compile(
    r"\b(?:(?:ZERO|ONE|TWO|THREE|EIGHT|NINE|TEN|ELEVEN)_[A-Z0-9_]+"
    r"|\d+[A-Za-z]?-\d+[A-Za-z]?-(?:Left|Right))\b"
)
_DEMO_FILENAME_RE = re.compile(r"\bdemo_visit\d_[a-z0-9_]+\.json\b")
_LATEX_INLINE_RE = re.compile(r"\$[^$]+\$")
_MULTI_WORD_ASCII_RE = re.compile(r"\b[A-Za-z]{3,}(?:\s+[A-Za-z]{2,})+\b")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# 12 canonical Medtronic Percept modality labels intentionally preserved in
# English in ZH (and 4 BrainSense/Calibration labels preserved in DE) so
# clinicians match programmer tablet modality names directly.
CANONICAL_ZH_PERCEPT_MODALITIES: frozenset[str] = frozenset(
    {
        "LFP Timeline",
        "LFP Frequency Snapshot Events",
        "Snapshot Events",
        "BrainSense LFP",
        "BrainSense Streaming",
        "BrainSense Stream",
        "Indefinite Streaming",
        "Indefinite Stream",
        "BrainSense Survey",
        "LFP Montage",
        "LFP Montage Time Domain",
        "Brainsense Surveys",
        "Chronic LFP Timeline",
        "LFP Trend Logs",
        "Impedance",
        "Calibration Tests",
        "Group History",
    }
)

UNIVERSAL_PROPER_PHRASES: frozenset[str] = frozenset(
    {
        "CommonSense",
        "CommonSense Demo",
        "Medtronic Percept",
        "Percept PC",
        "Percept RC",
        "Percept IPG",
        "SenSight",
        "Demo Therapy Program",
        "English",
        "Deutsch",
        "EN — English Summary",
        "DE — Deutsche Zusammenfassung",
        "English Summary",
        "Deutsche Zusammenfassung",
        "Neural Engineering with Signal Analytics and Artificial Intelligence",
        "Universitätsklinikum Würzburg",
        "Department of Neurology",
        "Josef-Schneider-Str",
        "Hao.ding@acm.org",
        "Würzburg, Germany",
        "Europe/Berlin",
        "Good Motor State",
        "Medication Intake",
        "Bradykinesia Return",
        "Morning Rigidity",
        "Evening Tremor",
        "Mild Dyskinesia",
        "FOOOF R²",
        "FOOOF MAE",
        "FOOOF BIC",
        "Tort MI",
        "Welch PSD",
        "Cross-Frequency Coupling",
    }
)

ALLOWED_DE_IDENTICAL_PHRASES: frozenset[str] = (
    UNIVERSAL_PROPER_PHRASES
    | frozenset(
        {
            "BrainSense Streaming",
            "BrainSense Survey",
            "BrainSense LFP",
            "Calibration Tests",
            "Indefinite Streaming",
            "Percept RC (B35300)",
            "Percept PC (B35200)",
            "v3.1.0 (CommonSense Demo)",
            "Neural Engineering with Signal Analytics and Artificial "
            "Intelligence (NESA-AI)",
        }
    )
)

UNIVERSAL_SCIENTIFIC_TOKENS: frozenset[str] = frozenset(
    {
        "CommonSense",
        "Medtronic",
        "Percept",
        "BrainSense",
        "SenSight",
        "Activa",
        "LFP",
        "DBS",
        "aDBS",
        "cDBS",
        "STN",
        "GPi",
        "VIM",
        "IPG",
        "ECG",
        "EKG",
        "PSD",
        "STFT",
        "CWT",
        "PAC",
        "PPC",
        "AAC",
        "CFC",
        "FOOOF",
        "SpecParam",
        "PATS",
        "PARRM",
        "Kalman",
        "RTS",
        "QRS",
        "FOI",
        "HPF",
        "Pass",
        "MCR",
        "IQR",
        "SEM",
        "RMS",
        "SNR",
        "BIC",
        "MAE",
        "MI",
        "wPLI",
        "UPDRS",
        "ADAPT",
        "PD",
        "NESA",
        "AI",
        "Hz",
        "kHz",
        "ms",
        "mA",
        "uV",
        "us",
        "mm",
        "dB",
        "LSB",
        "UTC",
        "ISO",
        "JSON",
        "HTML",
        "CSV",
        "SVG",
        "PNG",
        "PDF",
        "WebGL",
        "DOM",
        "ID",
        "SN",
        "OK",
        "EN",
        "DE",
        "ZH",
        "P25",
        "P50",
        "P75",
        "ED20",
        "ED75",
        "Imin",
        "Imax",
        "I0",
        "Q1",
        "Q3",
        "R2",
        "B33005",
        "B33015",
        "B35200",
        "B35300",
        "Beta",
        "Alpha",
        "Theta",
        "Gamma",
        "Delta",
        "HFO",
        "Strelow",
        "Busch",
        "Behnke",
        "Muller",
        "Tinkhauser",
        "Tort",
        "Morlet",
        "Welch",
        "Butterworth",
        "Bronte",
        "Stewart",
        "Stanslaski",
        "Feldmann",
    }
)

# High-signal English UI phrases that must never survive into DE or ZH.
FORBIDDEN_ENGLISH_LEAK_RE = re.compile(
    r"(?:"
    r"Adaptive ON Bouts?"
    r"|Custom Window"
    r"|Synced with Timeline Scope"
    r"|Time Zone:"
    r"|Clinician Programmer:"
    r"|200MB per file"
    r"|Drag and drop (?:a )?files? here"
    r"|Browse files"
    r"|date block\(s\)"
    r"|event\(s\) \(\d+ with FFT\)"
    r"|pkt drop"
    r"|Packet Header Truncation"
    r"|Sense Channel Tests"
    r"|Bilateral STN"
    r"|Chest Left"
    r"|(?:Left|Right)\s+SenSight"
    r"|Choose an? options?"
    r"|Select all"
    r"|Clear all"
    r")"
)

ALLOWED_EN_CJK_SNIPPETS: tuple[str, ...] = (
    "ZH — 中文病历参数摘要",
    "简体中文",
    "中文",
)

GERMAN_ONLY_MARKERS_RE = re.compile(
    r"\b(?:"
    r"Zeitzone|Zweischwellen-Verweildauer|Aktive Phasen|"
    r"Benutzerdefiniertes Zeitfenster|Datumsblöcke|Pakete verloren|"
    r"Paketkopf-Trunkierung|Messkanal-Prüfungen|Arztprogrammiergerät|"
    r"Klinisches Programmiergerät|Pektoral links|Bilateraler STN"
    r")\b"
)


def clean_visible_text(raw: str) -> str:
    """Strip HTML/CSS/JS, Markdown badges, LaTeX, and Material icon tokens."""
    txt = _STYLE_SCRIPT_RE.sub(" ", raw or "")
    txt = _BADGE_SYNTAX_RE.sub(r" \1 ", txt)
    txt = _MATERIAL_ICON_RE.sub(" ", txt)
    txt = _LATEX_INLINE_RE.sub(" ", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    txt = txt.replace("**", " ").replace("`", " ")
    return re.sub(r"\s+", " ", txt).strip()


def _extract_fig_dict_strings(
    fig_dict: Mapping[str, Any], prefix: str = "plotly"
) -> list[tuple[str, str]]:
    """Extract user-visible titles, axes, legends, annotations, and traces."""
    out: list[tuple[str, str]] = []
    layout = fig_dict.get("layout") or {}
    if not isinstance(layout, Mapping):
        layout = {}
    title_obj = layout.get("title")
    title_txt = (
        title_obj.get("text") if isinstance(title_obj, Mapping) else title_obj
    )
    if isinstance(title_txt, str) and title_txt.strip():
        out.append((f"{prefix}.title", title_txt))

    leg_obj = layout.get("legend")
    if isinstance(leg_obj, Mapping):
        leg_t = leg_obj.get("title")
        leg_txt = leg_t.get("text") if isinstance(leg_t, Mapping) else leg_t
        if isinstance(leg_txt, str) and leg_txt.strip():
            out.append((f"{prefix}.legend", leg_txt))

    for k_ax, v_ax in layout.items():
        if k_ax.startswith(("xaxis", "yaxis")) and isinstance(v_ax, Mapping):
            ax_t = v_ax.get("title")
            ax_txt = ax_t.get("text") if isinstance(ax_t, Mapping) else ax_t
            if isinstance(ax_txt, str) and ax_txt.strip():
                out.append((f"{prefix}.{k_ax}", ax_txt))

    for ann in layout.get("annotations") or ():
        if isinstance(ann, Mapping) and isinstance(ann.get("text"), str):
            out.append((f"{prefix}.annotation", ann["text"]))

    for trace in fig_dict.get("data") or ():
        if not isinstance(trace, Mapping):
            continue
        t_name = trace.get("name")
        if isinstance(t_name, str) and t_name and not t_name.startswith("_"):
            out.append((f"{prefix}.trace.name", t_name))
        for cbar_parent in (trace, trace.get("marker")):
            if isinstance(cbar_parent, Mapping):
                cbar = cbar_parent.get("colorbar")
                if isinstance(cbar, Mapping):
                    cb_t = cbar.get("title")
                    cb_txt = (
                        cb_t.get("text") if isinstance(cb_t, Mapping) else cb_t
                    )
                    if isinstance(cb_txt, str) and cb_txt.strip():
                        out.append((f"{prefix}.colorbar", cb_txt))
    return out


def _extract_apptest_plotly_specs(at: AppTest) -> list[dict[str, Any]]:
    """Parse serialized JSON figure specs from live `AppTest` `plotly_chart`."""
    specs: list[dict[str, Any]] = []
    for chart_el in at.get("plotly_chart"):
        raw_spec = getattr(getattr(chart_el, "proto", None), "spec", "")
        if isinstance(raw_spec, str) and raw_spec.strip():
            parsed = json.loads(raw_spec)
            if isinstance(parsed, dict):
                specs.append(parsed)
    return specs


def _build_report_figures_from_specs(
    specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct fresh `go.Figure` entries for HTML clinical report export."""
    return [
        {
            "section": "LFP Timeline",
            "subsection": f"Chart {idx + 1}",
            "key": f"audit_chart_{idx}",
            "fig": go.Figure(spec),
        }
        for idx, spec in enumerate(specs)
    ]


def _extract_plotly_strings(at: AppTest) -> list[tuple[str, str]]:
    """Extract titles, axis labels, annotations, and trace names from plots."""
    out: list[tuple[str, str]] = []
    for spec in _extract_apptest_plotly_specs(at):
        out.extend(_extract_fig_dict_strings(spec, prefix="plotly"))
    if out or "_captured_report_figures" not in at.session_state:
        return out
    figs = at.session_state["_captured_report_figures"] or []
    for cap in figs:
        if not isinstance(cap, dict):
            continue
        fig = cap.get("fig")
        if fig is None or not hasattr(fig, "to_dict"):
            continue
        out.extend(_extract_fig_dict_strings(fig.to_dict(), prefix="plotly"))
    return out


def extract_rendered_strings(at: AppTest) -> list[tuple[str, str]]:
    """Collect all user-visible widget, DataFrame, code, and chart strings."""
    items: list[tuple[str, str]] = []

    def _walk(node: Any) -> None:
        ntype = type(node).__name__
        proto = getattr(node, "proto", None)
        if proto is not None:
            for field in (
                "label",
                "body",
                "caption",
                "title",
                "help",
                "heading",
                "placeholder",
            ):
                if hasattr(proto, field):
                    val = getattr(proto, field)
                    if isinstance(val, str) and val.strip():
                        items.append((f"{ntype}.{field}", val))
            if hasattr(proto, "options"):
                for opt in getattr(proto, "options", ()):
                    if isinstance(opt, str) and opt.strip():
                        items.append((f"{ntype}.option", opt))
                    elif hasattr(opt, "content") and isinstance(
                        opt.content, str
                    ):
                        if opt.content.strip():
                            items.append((f"{ntype}.opt_content", opt.content))
            if hasattr(proto, "expandable") and hasattr(
                proto.expandable, "label"
            ):
                exp_lbl = proto.expandable.label
                if isinstance(exp_lbl, str) and exp_lbl.strip():
                    items.append((f"{ntype}.expander", exp_lbl))

        children = getattr(node, "children", None)
        if children:
            seq = children.values() if isinstance(children, dict) else children
            for child in seq:
                _walk(child)

    _walk(at._tree)  # pylint: disable=protected-access

    for df_el in at.dataframe:
        df_val = getattr(df_el, "value", None)
        if isinstance(df_val, pd.DataFrame):
            for col in df_val.columns:
                col_ser = df_val[col]
                if pd.api.types.is_string_dtype(col_ser.dtype) or (
                    col_ser.dtype == object
                ):
                    for cell in col_ser.dropna().tolist():
                        if isinstance(cell, str) and cell.strip():
                            items.append((f"DataFrame[{col}]", cell))

    for code_el in at.code:
        c_val = getattr(code_el, "value", None)
        if isinstance(c_val, str) and c_val.strip():
            # Skip raw JSON live-trace transparency previews
            if not c_val.lstrip().startswith("{"):
                items.append(("CodeBlock", c_val))

    items.extend(_extract_plotly_strings(at))
    return items


def _find_zh_english_leaks(
    rendered_items: list[tuple[str, str]],
) -> list[str]:
    """Return human-readable descriptions of English UI leaks inside ZH."""
    violations: list[str] = []
    seen: set[tuple[str, str]] = set()
    allowed_phrases = sorted(
        CANONICAL_ZH_PERCEPT_MODALITIES | UNIVERSAL_PROPER_PHRASES,
        key=len,
        reverse=True,
    )
    for src, raw in rendered_items:
        vis = clean_visible_text(raw)
        if not vis or (src, vis) in seen:
            continue
        seen.add((src, vis))

        hit_forbid = FORBIDDEN_ENGLISH_LEAK_RE.search(vis)
        if hit_forbid is not None:
            violations.append(
                f"[ZH forbidden phrase {hit_forbid.group(0)!r} in {src}] "
                f"{vis[:180]}"
            )
            continue

        scrubbed = vis
        for phrase in allowed_phrases:
            scrubbed = scrubbed.replace(phrase, " ")
        scrubbed = _PERCEPT_CONTACT_ENUM_RE.sub(" ", scrubbed)
        scrubbed = _DEMO_FILENAME_RE.sub(" ", scrubbed)

        bad_phrases: list[str] = []
        for match in _MULTI_WORD_ASCII_RE.findall(scrubbed):
            tokens = [t.strip("-") for t in match.split() if t.strip("-")]
            if tokens and all(
                tok in UNIVERSAL_SCIENTIFIC_TOKENS for tok in tokens
            ):
                continue
            bad_phrases.append(match)
        if bad_phrases:
            violations.append(
                f"[ZH multi-word EN {bad_phrases} in {src}] {vis[:180]}"
            )
    return violations


def _find_de_english_leaks(
    rendered_de: list[tuple[str, str]],
    en_multiword_baseline: set[str],
) -> list[str]:
    """Return human-readable descriptions of English UI leaks inside DE."""
    violations: list[str] = []
    seen: set[tuple[str, str]] = set()
    for src, raw in rendered_de:
        vis = clean_visible_text(raw)
        if not vis or (src, vis) in seen:
            continue
        seen.add((src, vis))

        hit_forbid = FORBIDDEN_ENGLISH_LEAK_RE.search(vis)
        if hit_forbid is not None:
            violations.append(
                f"[DE forbidden phrase {hit_forbid.group(0)!r} in {src}] "
                f"{vis[:180]}"
            )
            continue

        if (
            vis in en_multiword_baseline
            and vis not in ALLOWED_DE_IDENTICAL_PHRASES
            and not _DEMO_FILENAME_RE.search(vis)
        ):
            tokens = [
                t.strip("()[]·—,-:")
                for t in vis.split()
                if any(ch.isalpha() for ch in t)
            ]
            if tokens and not all(
                tok in UNIVERSAL_SCIENTIFIC_TOKENS for tok in tokens
            ):
                violations.append(
                    f"[DE identical to EN baseline in {src}] {vis[:180]}"
                )
    return violations


def _find_en_reverse_leaks(
    rendered_en: list[tuple[str, str]],
) -> list[str]:
    """Verify EN contains zero residual CJK or German UI strings."""
    violations: list[str] = []
    seen: set[tuple[str, str]] = set()
    for src, raw in rendered_en:
        vis = clean_visible_text(raw)
        if not vis or (src, vis) in seen:
            continue
        seen.add((src, vis))

        scrubbed = vis
        for allowed_cjk in ALLOWED_EN_CJK_SNIPPETS:
            scrubbed = scrubbed.replace(allowed_cjk, " ")
        if _CJK_CHAR_RE.search(scrubbed):
            violations.append(f"[EN residual CJK in {src}] {vis[:180]}")
        hit_de = GERMAN_ONLY_MARKERS_RE.search(vis)
        if hit_de is not None:
            violations.append(
                f"[EN residual DE {hit_de.group(0)!r} in {src}] {vis[:180]}"
            )
    return violations


def _set_apptest_lang(at: AppTest, lang_code: str) -> None:
    """Switch active UI language and reset EMR language sync cursor."""
    at.session_state[KEY_UI_LANG] = lang_code
    at.session_state[KEY_TOP_UI_LANG_WIDGET] = lang_code
    at.session_state[KEY_SB_UI_LANG_WIDGET] = lang_code
    if KEY_LAST_SYNCED_EMR_LANG in at.session_state:
        at.session_state[KEY_LAST_SYNCED_EMR_LANG] = ""


def _boot_full_3_visit_apptest(initial_lang: str = "en") -> AppTest:
    """Boot CommonSense with all 3 longitudinal visits & stacked modalities."""
    at = AppTest.from_file(str(ROOT / "main.py"), default_timeout=600)
    _set_apptest_lang(at, initial_lang)
    at.session_state["_use_demo_file"] = True
    at.session_state["workspace_multi_stack_mode"] = True
    at.session_state["_sidebar_multi_stack_toggle"] = True
    at.session_state["_snapshot_aggrid_preselect"] = {
        "BrainSense Streaming_record_selection": [{"Recording": "Recording 1"}],
        "Indefinite Streaming_record_selection": [{}],
        "BrainSense Survey_record_selection": [{}],
        "LFP Montage Time Domain (Brainsense Surveys)_record_selection": [{}],
        "Calibration Tests_record_selection": [{"Recording": "Recording 1"}],
        "BrainSense LFP_record_selection": [{}],
        "LFP Frequency Snapshot Events_event_selection": [{}],
        "Group History_group_history_selection": [{}],
    }
    at.session_state["BrainSense Streamingdisplay_denoising"] = [
        "ECG Removal",
        "Stimulation Artifact Removal",
        "Bandpass Filter",
    ]
    at.session_state["BrainSense Streamingbrainsense_additional_info"] = [
        "Spectrogram",
        "Scalogram",
        "Beta Burst & FOOOF Peak Trends",
        "Cross-Frequency Coupling",
    ]
    at.session_state["BrainSense Surveybrainsense_additional_info"] = [
        "Monopolar Review (MCR) & Lead Map",
    ]
    at.session_state[
        "LFP Montage Time Domain (Brainsense Surveys)brainsense_additional_info"
    ] = [
        "Monopolar Review (MCR) & Lead Map",
    ]
    at.session_state["LFP_additional_info"] = [
        "Circadian Actigraphy Heatmap",
        "Patient Event Frequency Snapshot Spectrum (PSD)",
    ]
    at.run(timeout=600)

    for ms in at.multiselect:
        if getattr(ms, "key", "") == "data_summary":
            all_mods = [str(opt) for opt in ms.options]
            if all_mods:
                ms.set_value(all_mods)
                at.run(timeout=600)
            break
    return at


def _select_win_mode_by_index(at: AppTest, idx: int) -> bool:
    """Select an Analysis Time Window option by index if present."""
    for sb in at.selectbox:
        sb_k = str(getattr(sb, "key", "") or "")
        if sb_k.endswith("_analysis_win_mode"):
            if 0 <= idx < len(sb.options):
                sb.set_value(sb.options[idx])
                return True
            return False
    return False


def _count_win_modes(at: AppTest) -> int:
    """Return number of Analysis Time Window options on the active page."""
    for sb in at.selectbox:
        sb_k = str(getattr(sb, "key", "") or "")
        if sb_k.endswith("_analysis_win_mode"):
            return len(sb.options)
    return 1


def _set_only_lfp_timeline_stack(at: AppTest) -> None:
    """Focus the stack on LFP Timeline for rapid window-mode iteration."""
    for ms in at.multiselect:
        if getattr(ms, "key", "") == "data_summary":
            tl_opts = [
                str(opt)
                for opt in ms.options
                if "Timeline" in str(opt) or "Trend" in str(opt)
            ]
            if tl_opts:
                ms.set_value([tl_opts[0]])
            break


def audit_all_rendered_languages() -> tuple[dict[str, int], list[str]]:
    """Run full rendered language-purity audit across EN, ZH, DE, and EN.

    Returns:
        Tuple `(stats, violations)` where `violations` is empty on pass.
    """
    violations: list[str] = []
    stats: dict[str, int] = {
        "en_nodes": 0,
        "zh_nodes": 0,
        "de_nodes": 0,
        "en_roundtrip_nodes": 0,
        "win_modes_checked": 0,
        "plotly_charts_checked": 0,
        "html_figures_exported": 0,
    }

    # Phase A: Full 3-visit deep stack (all modalities + sub-panels + exports).
    at = _boot_full_3_visit_apptest("en")
    en_specs = _extract_apptest_plotly_specs(at)
    stats["plotly_charts_checked"] += len(en_specs)
    if not en_specs:
        violations.append(
            "[Audit coverage failure] Zero live AppTest plotly_chart specs (EN)"
        )
    en_items = extract_rendered_strings(at)
    stats["en_nodes"] = len(en_items)
    en_multiword_baseline = {
        clean_visible_text(raw)
        for src, raw in en_items
        if not src.startswith("CodeBlock")
        and _MULTI_WORD_ASCII_RE.search(clean_visible_text(raw))
    }

    # Switch full deep stack to ZH + audit standalone HTML report.
    _set_apptest_lang(at, "zh")
    at.run(timeout=600)
    zh_specs = _extract_apptest_plotly_specs(at)
    stats["plotly_charts_checked"] += len(zh_specs)
    if not zh_specs:
        violations.append(
            "[Audit coverage failure] Zero live AppTest plotly_chart specs (ZH)"
        )
    zh_items = extract_rendered_strings(at)
    stats["zh_nodes"] = len(zh_items)
    violations.extend(_find_zh_english_leaks(zh_items))

    zh_report_figs = _build_report_figures_from_specs(en_specs)
    html_zh = ClinicalReportExporter.generate_readonly_html_report(
        patient_info={"First Name": "Anonymized"},
        dev_info={
            "Device Name": "Percept RC",
            "Programmer Time Zone": "Europe/Berlin",
        },
        captured_figures=zh_report_figs,
        ui_state={KEY_UI_LANG: "zh"},
    ).decode("utf-8")
    zh_plot_cnt = html_zh.count("Plotly.newPlot(")
    stats["html_figures_exported"] += zh_plot_cnt
    if zh_plot_cnt == 0:
        violations.append(
            "[Audit coverage failure] HTMLReport[zh] exported zero Plotly plots"
        )
    zh_report_items: list[tuple[str, str]] = [("HTMLReport[zh]", html_zh)]
    for rep_fig in zh_report_figs:
        zh_report_items.extend(
            _extract_fig_dict_strings(
                rep_fig["fig"].to_dict(), prefix="HTMLReportPlot[zh]"
            )
        )
    violations.extend(_find_zh_english_leaks(zh_report_items))

    # Switch full deep stack to DE + audit standalone HTML report.
    _set_apptest_lang(at, "de")
    at.run(timeout=600)
    de_specs = _extract_apptest_plotly_specs(at)
    stats["plotly_charts_checked"] += len(de_specs)
    if not de_specs:
        violations.append(
            "[Audit coverage failure] Zero live AppTest plotly_chart specs (DE)"
        )
    de_items = extract_rendered_strings(at)
    stats["de_nodes"] = len(de_items)
    violations.extend(_find_de_english_leaks(de_items, en_multiword_baseline))

    de_report_figs = _build_report_figures_from_specs(en_specs)
    html_de = ClinicalReportExporter.generate_readonly_html_report(
        patient_info={"First Name": "Anonymized"},
        dev_info={
            "Device Name": "Percept RC",
            "Programmer Time Zone": "Europe/Berlin",
        },
        captured_figures=de_report_figs,
        ui_state={KEY_UI_LANG: "de"},
    ).decode("utf-8")
    de_plot_cnt = html_de.count("Plotly.newPlot(")
    stats["html_figures_exported"] += de_plot_cnt
    if de_plot_cnt == 0:
        violations.append(
            "[Audit coverage failure] HTMLReport[de] exported zero Plotly plots"
        )
    de_report_items: list[tuple[str, str]] = [("HTMLReport[de]", html_de)]
    for rep_fig in de_report_figs:
        de_report_items.extend(
            _extract_fig_dict_strings(
                rep_fig["fig"].to_dict(), prefix="HTMLReportPlot[de]"
            )
        )
    violations.extend(
        _find_de_english_leaks(de_report_items, en_multiword_baseline)
    )

    # Switch full deep stack back to EN (`ZH -> DE -> EN` round-trip).
    _set_apptest_lang(at, "en")
    at.run(timeout=600)
    en_rt_specs = _extract_apptest_plotly_specs(at)
    stats["plotly_charts_checked"] += len(en_rt_specs)
    if not en_rt_specs:
        violations.append(
            "[Audit coverage failure] Zero live AppTest plotly_chart specs "
            "(EN round-trip)"
        )
    en_rt_items = extract_rendered_strings(at)
    stats["en_roundtrip_nodes"] = len(en_rt_items)
    violations.extend(_find_en_reverse_leaks(en_rt_items))

    # Phase B: Sweep all Dual-Threshold Analysis Time Window modes in ZH & DE.
    _set_only_lfp_timeline_stack(at)
    at.run(timeout=600)
    n_win_modes = _count_win_modes(at)

    _set_apptest_lang(at, "zh")
    at.run(timeout=600)
    for mode_idx in range(max(1, n_win_modes)):
        if _select_win_mode_by_index(at, mode_idx):
            at.run(timeout=600)
        stats["win_modes_checked"] += 1
        violations.extend(_find_zh_english_leaks(extract_rendered_strings(at)))

    _set_apptest_lang(at, "de")
    at.run(timeout=600)
    for mode_idx in range(max(1, n_win_modes)):
        if _select_win_mode_by_index(at, mode_idx):
            at.run(timeout=600)
        stats["win_modes_checked"] += 1
        violations.extend(
            _find_de_english_leaks(
                extract_rendered_strings(at), en_multiword_baseline
            )
        )

    deduped = list(dict.fromkeys(violations))
    return stats, deduped


def main() -> int:
    """CLI entry point returning `0` when all rendered languages are pure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    stats, violations = audit_all_rendered_languages()
    print(
        "Rendered language-purity scan: "
        f"EN={stats['en_nodes']} nodes, "
        f"ZH={stats['zh_nodes']} nodes, "
        f"DE={stats['de_nodes']} nodes, "
        f"EN(round-trip)={stats['en_roundtrip_nodes']} nodes, "
        f"plotly_charts_checked={stats['plotly_charts_checked']}, "
        f"html_figures_exported={stats['html_figures_exported']}, "
        f"window_modes_checked={stats['win_modes_checked']}; "
        f"{len(violations)} violation(s)."
    )
    if violations:
        for item in violations:
            print(f"  FAIL: {item}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
