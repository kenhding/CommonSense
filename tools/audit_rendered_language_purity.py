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
from functools import lru_cache
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from unittest.mock import patch

for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")

import numpy as np  # noqa: E402  # pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  # pylint: disable=wrong-import-position
import plotly.graph_objects as go  # noqa: E402  # pylint: disable=wrong-import-position
import streamlit as st  # noqa: E402  # pylint: disable=wrong-import-position
from streamlit.testing.v1 import AppTest  # noqa: E402  # pylint: disable=wrong-import-position

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.i18n import (  # noqa: E402  # pylint: disable=wrong-import-position
    KEY_LAST_SYNCED_EMR_LANG,
    KEY_SB_UI_LANG_WIDGET,
    KEY_TOP_UI_LANG_WIDGET,
    KEY_UI_LANG,
    load_locale_catalog,
    localize_plotly_figure,
    set_ui_lang,
)
from core.report_exporter import (  # noqa: E402  # pylint: disable=wrong-import-position
    ClinicalReportExporter,
)
from view import DataView  # noqa: E402  # pylint: disable=wrong-import-position
from views.monopolar_review_view import (  # noqa: E402  # pylint: disable=wrong-import-position
    MonopolarReviewView,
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
    r"|\d+(?:-[A-Za-z])?-and-\d+(?:-[A-Za-z])?-(?:Left|Right)-(?:Ring|Segment)"
    r"|\d+[A-Za-z]?-\d+[A-Za-z]?-(?:Left|Right))\b"
)
_DEMO_FILENAME_RE = re.compile(r"\bdemo_visit\d_[a-z0-9_]+\.json\b")
_LATEX_INLINE_RE = re.compile(r"\$[^$]+\$")
_MULTI_WORD_ASCII_RE = re.compile(r"\b[A-Za-z]{3,}(?:\s+[A-Za-z]{2,})+\b")
_ZH_SINGLE_LABEL_LEAK_RE = re.compile(
    r"\b(?:Contacts?\s*#?[0-9A-Za-z]+"
    r"|Rings?\s*#?\d+"
    r"|Visits?\s*#?\d+"
    r"|Methods?\s*#?\d+"
    r"|Steps?\s*#?\d+"
    r"|Stages?\s*#?\d+"
    r"|Recordings?\s*#?\d+"
    r"|Levels?\s*#?\d+"
    r"|Elevated|Pinned|Nominal|Unavailable|Dual-Level|Smoothed)\b"
)
_DE_SINGLE_LABEL_LEAK_RE = re.compile(
    r"\b(?:Contacts?\s*#?[0-9A-Za-z]+"
    r"|Visits?\s*#?\d+"
    r"|Methods?\s*#?\d+"
    r"|Steps?\s*#?\d+"
    r"|Stages?\s*#?\d+"
    r"|Recordings?\s*#?\d+"
    r"|Levels?\s*#?\d+"
    r"|Elevated|Pinned|Nominal|Unavailable|Dual-Level|Smoothed)\b"
)
_BR_SPLIT_RE = re.compile(r"<br\s*/?>|\r?\n", re.IGNORECASE)
_PLOTLY_PLACEHOLDER_RE = re.compile(r"%\{[^}]*\}")
_DE_ENGLISH_SEGMENT_LEAK_RE = re.compile(
    r"\b(?:"
    r"(?:Low|High)-Band\s+(?:[A-Za-z-]+\s+)*"
    r"(?:Frequency|Amplitude|Phase|Percentile)"
    r"|[A-Za-z-]+\s+Frequency"
    r"|Stim\s+Rate"
    r"|Folded\s+Stim\s+Alias"
    r"|Stim\s+Alias"
    r"|Coupling\s+(?:Strength|Z-Score|Phase|Method)"
    r"|Phase\s+Locking"
    r"|Envelope\s+Correlation"
    r"|Modulation\s+Index"
    r"|Directional\s+Share"
    r"|Ring\s+Power"
    r"|Smoothed"
    r")\b"
)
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
            "UTC-11:00 — Pago Pago",
            "UTC-08:00 — Los Angeles / Vancouver / San Francisco",
            "UTC-05:00 — New York / Toronto / Boston / Lima",
            "UTC-03:00 — São Paulo / Buenos Aires",
            "UTC+04:00 — Dubai / Abu Dhabi",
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


def _iter_nested_strings(val: Any) -> list[str]:
    """Flatten strings from scalar or nested list/tuple/object-array values."""
    found: list[str] = []
    if isinstance(val, str):
        if val.strip():
            found.append(val)
    elif isinstance(val, (list, tuple)):
        for item in val:
            found.extend(_iter_nested_strings(item))
    elif isinstance(val, np.ndarray) and val.dtype.kind in ("U", "S", "O"):
        for item in val.flat:
            if isinstance(item, str) and item.strip():
                found.append(item)
    return found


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

    axis_covered_vals: dict[str, set[Any]] = {}
    for k_ax, v_ax in layout.items():
        if k_ax.startswith(("xaxis", "yaxis")) and isinstance(v_ax, Mapping):
            ax_t = v_ax.get("title")
            ax_txt = ax_t.get("text") if isinstance(ax_t, Mapping) else ax_t
            if isinstance(ax_txt, str) and ax_txt.strip():
                out.append((f"{prefix}.{k_ax}", ax_txt))
            tt_seq = v_ax.get("ticktext")
            tv_seq = v_ax.get("tickvals")
            if (
                isinstance(tt_seq, (list, tuple, np.ndarray))
                and len(tt_seq) > 0
                and v_ax.get("tickmode") in (None, "array")
                and v_ax.get("visible") is not False
                and v_ax.get("showticklabels") is not False
            ):
                for tt_item in tt_seq:
                    if isinstance(tt_item, str) and tt_item.strip():
                        out.append((f"{prefix}.{k_ax}.ticktext", tt_item))
                if (
                    isinstance(tv_seq, (list, tuple, np.ndarray))
                    and len(tv_seq) > 0
                ):
                    covered_set: set[Any] = set()
                    for idx_tv in range(min(len(tv_seq), len(tt_seq))):
                        tt_v = tt_seq[idx_tv]
                        if isinstance(tt_v, str) and tt_v.strip():
                            try:
                                covered_set.add(tv_seq[idx_tv])
                            except TypeError:
                                pass
                    if covered_set:
                        axis_covered_vals[k_ax] = covered_set

    for ann in layout.get("annotations") or ():
        if isinstance(ann, Mapping) and isinstance(ann.get("text"), str):
            out.append((f"{prefix}.annotation", ann["text"]))

    for trace in fig_dict.get("data") or ():
        if not isinstance(trace, Mapping):
            continue
        t_name = trace.get("name")
        if isinstance(t_name, str) and t_name and not t_name.startswith("_"):
            out.append((f"{prefix}.trace.name", t_name))
        ht_strings = _iter_nested_strings(trace.get("hovertemplate"))
        for ht_s in ht_strings:
            ht_lit = re.sub(r"%\{[^}]*\}", " ", ht_s)
            if ht_lit.strip():
                out.append((f"{prefix}.trace.hovertemplate", ht_lit))
                for seg_raw in _BR_SPLIT_RE.split(ht_s):
                    seg_lit = _PLOTLY_PLACEHOLDER_RE.sub(" ", seg_raw)
                    if seg_lit.strip() and seg_lit.strip() != ht_lit.strip():
                        out.append(
                            (f"{prefix}.trace.hovertemplate.segment", seg_lit)
                        )
        for hv_s in _iter_nested_strings(trace.get("hovertext")):
            out.append((f"{prefix}.trace.hovertext", hv_s))
        ht_joined = " ".join(ht_strings)
        hinfo = str(trace.get("hoverinfo") or "").strip().lower()
        if "%{customdata" in ht_joined:
            for cd_s in _iter_nested_strings(trace.get("customdata")):
                if not re.match(r"^\d{4}-\d{2}-\d{2}", cd_s.strip()):
                    out.append((f"{prefix}.trace.customdata", cd_s))
        for coord_k, ax_prefix in (("x", "xaxis"), ("y", "yaxis")):
            if ht_strings:
                hover_exposes = bool(
                    re.search(rf"%\{{\s*{coord_k}(?:[:|.\[\}}])", ht_joined)
                )
            else:
                hover_exposes = hinfo not in ("skip", "none") and (
                    not hinfo or "all" in hinfo or coord_k in hinfo
                )
            t_ax_ref = str(trace.get(f"{coord_k}axis") or coord_k[0])
            raw_sfx = t_ax_ref[1:] if len(t_ax_ref) > 1 else ""
            ax_suffix = "" if raw_sfx == "1" else raw_sfx
            layout_ax_key = f"{ax_prefix}{ax_suffix}"
            covered_for_ax = axis_covered_vals.get(layout_ax_key, set())
            coord_seq = trace.get(coord_k)
            if isinstance(coord_seq, (list, tuple, np.ndarray)):
                for c_item in coord_seq:
                    if (
                        isinstance(c_item, str)
                        and c_item.strip()
                        and not re.match(r"^\d{4}-\d{2}-\d{2}", c_item.strip())
                    ):
                        if c_item not in covered_for_ax:
                            out.append(
                                (f"{prefix}.trace.{coord_k}_category", c_item)
                            )
                        elif hover_exposes:
                            out.append(
                                (
                                    f"{prefix}.trace.{coord_k}_hover_category",
                                    c_item,
                                )
                            )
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


def _extract_embedded_html_plotly_specs(html_str: str) -> list[dict[str, Any]]:
    """Parse embedded Plotly.newPlot(...) JSON specs from HTML exports."""
    decoder = json.JSONDecoder()
    specs: list[dict[str, Any]] = []
    call_pat = re.compile(r'Plotly\.newPlot\(\s*"[0-9a-fA-F-]{36}"\s*,')
    for match in call_pat.finditer(html_str):
        cur = match.end()
        while cur < len(html_str) and html_str[cur].isspace():
            cur += 1
        data_obj, end_data = decoder.raw_decode(html_str, cur)
        cur = html_str.find(",", end_data) + 1
        while cur < len(html_str) and html_str[cur].isspace():
            cur += 1
        layout_obj, _ = decoder.raw_decode(html_str, cur)
        specs.append({"data": data_obj, "layout": layout_obj})
    return specs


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
            continue

        single_hits = _ZH_SINGLE_LABEL_LEAK_RE.findall(scrubbed)
        if single_hits:
            violations.append(
                f"[ZH single-label EN {single_hits} in {src}] {vis[:180]}"
            )
    return violations


def _has_non_universal_english_words(text: str) -> bool:
    """Return True if *text* has alphabetic words outside scientific tokens."""
    tokens = [
        tok.strip("()[]·—,-:")
        for tok in text.split()
        if any(ch.isalpha() for ch in tok)
    ]
    return bool(tokens) and not all(
        tok in UNIVERSAL_SCIENTIFIC_TOKENS for tok in tokens
    )


@lru_cache(maxsize=1)
def _get_de_catalog_english_multiword_set() -> frozenset[str]:
    """Return multi-word EN catalog phrases whose DE translations differ."""
    en_cat = load_locale_catalog("en")
    de_cat = load_locale_catalog("de")
    de_targets: set[str] = set()
    for sec in ("strings", "phrases"):
        for de_v in de_cat.get(sec, {}).values():
            cleaned_de = clean_visible_text(
                _PLOTLY_PLACEHOLDER_RE.sub(" ", str(de_v))
            )
            if cleaned_de:
                de_targets.add(cleaned_de)
            for seg_de in _BR_SPLIT_RE.split(str(de_v)):
                seg_c = clean_visible_text(
                    _PLOTLY_PLACEHOLDER_RE.sub(" ", seg_de)
                )
                if seg_c:
                    de_targets.add(seg_c)
                    hdr_de = seg_c.split(":", 1)[0].strip()
                    if hdr_de:
                        de_targets.add(hdr_de)

    en_only: set[str] = set()
    en_strings = en_cat.get("strings", {})
    de_strings = de_cat.get("strings", {})
    pairs: list[tuple[str, str]] = [
        (str(en_v), str(de_strings.get(k, en_v)))
        for k, en_v in en_strings.items()
    ]
    de_phrases = de_cat.get("phrases", {})
    pairs.extend(
        (str(en_k), str(de_phrases.get(en_k, en_k)))
        for en_k in en_cat.get("phrases", {})
    )
    for en_raw, de_raw in pairs:
        if en_raw == de_raw:
            continue
        for chunk in [en_raw, *_BR_SPLIT_RE.split(en_raw)]:
            c_en = clean_visible_text(_PLOTLY_PLACEHOLDER_RE.sub(" ", chunk))
            for cand in (c_en, c_en.split(":", 1)[0].strip()):
                if (
                    cand
                    and cand not in ALLOWED_DE_IDENTICAL_PHRASES
                    and cand not in de_targets
                    and _MULTI_WORD_ASCII_RE.search(cand)
                    and _has_non_universal_english_words(cand)
                ):
                    en_only.add(cand)
    return frozenset(en_only)


def _expand_en_baseline_segments(en_multiword_baseline: set[str]) -> set[str]:
    """Expand multi-line EN baseline strings into segment & header phrases."""
    expanded = set(en_multiword_baseline)
    for item in en_multiword_baseline:
        for seg in _BR_SPLIT_RE.split(item):
            c_seg = clean_visible_text(_PLOTLY_PLACEHOLDER_RE.sub(" ", seg))
            if c_seg and _MULTI_WORD_ASCII_RE.search(c_seg):
                expanded.add(c_seg)
            hdr = c_seg.split(":", 1)[0].strip()
            if hdr and _MULTI_WORD_ASCII_RE.search(hdr):
                expanded.add(hdr)
    return expanded


def _find_de_english_leaks(
    rendered_de: list[tuple[str, str]],
    en_multiword_baseline: set[str],
) -> list[str]:
    """Return human-readable descriptions of English UI leaks inside DE."""
    violations: list[str] = []
    seen: set[tuple[str, str]] = set()
    allowed_de_phrases = sorted(
        ALLOWED_DE_IDENTICAL_PHRASES, key=len, reverse=True
    )
    en_known_set = (
        _expand_en_baseline_segments(en_multiword_baseline)
        | _get_de_catalog_english_multiword_set()
    )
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
            and _has_non_universal_english_words(vis)
        ):
            violations.append(
                f"[DE identical to EN baseline in {src}] {vis[:180]}"
            )
            continue

        seg_leaks: list[str] = []
        for seg_raw in _BR_SPLIT_RE.split(raw):
            seg_vis = clean_visible_text(
                _PLOTLY_PLACEHOLDER_RE.sub(" ", seg_raw)
            )
            if not seg_vis or seg_vis in ALLOWED_DE_IDENTICAL_PHRASES:
                continue
            seg_scrub = seg_vis
            for phrase in allowed_de_phrases:
                seg_scrub = seg_scrub.replace(phrase, " ")
            seg_scrub = _PERCEPT_CONTACT_ENUM_RE.sub(" ", seg_scrub)
            seg_scrub = _DEMO_FILENAME_RE.sub(" ", seg_scrub)
            seg_hdr = seg_scrub.split(":", 1)[0].strip()
            for cand in (seg_scrub.strip(), seg_hdr):
                if (
                    cand
                    and cand in en_known_set
                    and cand not in ALLOWED_DE_IDENTICAL_PHRASES
                    and _has_non_universal_english_words(cand)
                ):
                    seg_leaks.append(cand)
                    break
            else:
                m_seg = _DE_ENGLISH_SEGMENT_LEAK_RE.findall(seg_scrub)
                if m_seg:
                    seg_leaks.extend(m_seg)
        if seg_leaks:
            violations.append(
                f"[DE partial/segment EN {seg_leaks} in {src}] {vis[:180]}"
            )
            continue

        scrubbed_de = vis
        for phrase in allowed_de_phrases:
            scrubbed_de = scrubbed_de.replace(phrase, " ")
        scrubbed_de = _PERCEPT_CONTACT_ENUM_RE.sub(" ", scrubbed_de)
        scrubbed_de = _DEMO_FILENAME_RE.sub(" ", scrubbed_de)
        single_de_hits = _DE_SINGLE_LABEL_LEAK_RE.findall(scrubbed_de)
        if single_de_hits:
            violations.append(
                f"[DE single-label EN {single_de_hits} in {src}] {vis[:180]}"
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
        "Adaptive Stimulation Threshold Zone Residency",
        "Peri-Event LFP Response",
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
    """Select an Analysis Time Window category by index if present."""
    for bg in getattr(at, "button_group", ()):
        bg_k = str(getattr(bg, "key", "") or "")
        if bg_k.endswith("_win_scope_cat"):
            if 0 <= idx < len(bg.options):
                bg.select(bg.options[idx])
                return True
            return False
    return False


def _count_win_modes(at: AppTest) -> int:
    """Return number of Analysis Time Window categories on the active page."""
    for bg in getattr(at, "button_group", ()):
        bg_k = str(getattr(bg, "key", "") or "")
        if bg_k.endswith("_win_scope_cat"):
            return len(bg.options)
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


def _audit_specialist_mcr_figures(
    en_multiword_baseline: set[str],
    stats: dict[str, int],
) -> list[str]:
    """Audit MCR Step-2 (`ring4`/`seg6`/`oct8`) & Muller 4x4 figures + HTML."""
    errs: list[str] = []
    set_ui_lang("en")
    step2_scopes = (
        (
            "ring4",
            {
                "weight_contacts": ["0", "1", "2", "3"],
                "weight_pairs": ["0–1", "1–2", "2–3"],
                "weight_matrix": [[0.3, 0.3, 0.4]] * 4,
                "contrib_matrix": [[1.0, 2.0, 3.0]] * 4,
            },
        ),
        (
            "seg6",
            {
                "weight_contacts": ["1A", "1B", "1C", "2A", "2B", "2C"],
                "weight_pairs": ["1A–1B", "1B–1C", "2A–2B"],
                "weight_matrix": [[0.3, 0.3, 0.4]] * 6,
                "contrib_matrix": [[1.0, 2.0, 3.0]] * 6,
            },
        ),
        (
            "oct8",
            {
                "weight_contacts": [
                    "0",
                    "1A",
                    "1B",
                    "1C",
                    "2A",
                    "2B",
                    "2C",
                    "3",
                ],
                "weight_pairs": ["0–1", "1–2", "2–3"],
                "weight_matrix": [[0.3, 0.3, 0.4]] * 8,
                "contrib_matrix": [[1.0, 2.0, 3.0]] * 8,
            },
        ),
    )
    figs: list[tuple[str, Any]] = []
    for tag, hemi in step2_scopes:
        figs.append(
            (
                f"mcr_step2_{tag}",
                MonopolarReviewView._build_mcr_step2_weight_matrix_figure(hemi),  # pylint: disable=protected-access
            )
        )
    muller_mat = [[0.0, 0.4, 0.6, 0.8]] * 4
    muller_fig = MonopolarReviewView._build_mcr_muller_procedure_figure(  # pylint: disable=protected-access
        {
            "methods": {
                "muller_ring": {
                    "pattern_matrices": {
                        "arr_4x4": muller_mat,
                        "arr3_row_col_4x4": muller_mat,
                        "arr4_diag_4x4": muller_mat,
                        "arr_tot_4x4": muller_mat,
                    }
                }
            }
        }
    )
    if len(muller_fig.data) != 4:
        raise RuntimeError(
            "Expected 4 Muller 4x4 heatmap traces in specialist purity audit"
        )
    figs.append(("mcr_muller_4x4", muller_fig))
    busch_fig = MonopolarReviewView._build_mcr_step2_weight_matrix_figure(  # pylint: disable=protected-access
        {
            "method": "busch",
            "methods": {
                "busch": {
                    "spectral_components": {
                        "freqs_band": [15.0, 20.0, 25.0],
                        "ring_spectra": {
                            "02": [1.0, 2.0, 1.5],
                            "13": [0.8, 1.6, 1.2],
                        },
                        "vertical_ratios": {
                            "A": [0.5, 0.6, 0.4],
                            "B": [0.3, 0.2, 0.4],
                            "C": [0.2, 0.2, 0.2],
                        },
                        "product_spectra": {
                            ck: [0.4, 0.8, 0.6]
                            for ck in ("1A", "1B", "1C", "2A", "2B", "2C")
                        },
                    }
                }
            },
        }
    )
    figs.append(("mcr_step2_busch", busch_fig))

    en_fig_items: list[tuple[str, str]] = []
    for name, fig in figs:
        en_fig_items.extend(_extract_fig_dict_strings(fig.to_dict(), name))
    local_en_base = set(en_multiword_baseline) | {
        clean_visible_text(raw)
        for _, raw in en_fig_items
        if _MULTI_WORD_ASCII_RE.search(clean_visible_text(raw))
    }

    for lang_code in ("zh", "de"):
        set_ui_lang(lang_code)
        lang_items: list[tuple[str, str]] = []
        cap_entries: list[dict[str, Any]] = []
        for name, fig in figs:
            localize_plotly_figure(fig, lang=lang_code)
            stats["plotly_charts_checked"] += 1
            lang_items.extend(
                _extract_fig_dict_strings(fig.to_dict(), f"{name}[{lang_code}]")
            )
            cap_entries.append(
                {"section": "BrainSense Survey", "subsection": name, "fig": fig}
            )
        rep_html = ClinicalReportExporter.generate_readonly_html_report(
            export_context={"selected_data": ["BrainSense Survey"]},
            captured_figures=cap_entries,
            lang=lang_code,
        ).decode("utf-8")
        emb_specs = _extract_embedded_html_plotly_specs(rep_html)
        stats["html_figures_exported"] += len(emb_specs)
        for emb in emb_specs:
            lang_items.extend(
                _extract_fig_dict_strings(emb, f"MCRHtml[{lang_code}]")
            )
        if lang_code == "zh":
            errs.extend(_find_zh_english_leaks(lang_items))
        else:
            errs.extend(_find_de_english_leaks(lang_items, local_en_base))

    set_ui_lang("en")
    rt_items: list[tuple[str, str]] = []
    for name, fig in figs:
        localize_plotly_figure(fig, lang="en")
        stats["plotly_charts_checked"] += 1
        rt_items.extend(_extract_fig_dict_strings(fig.to_dict(), f"{name}[en]"))
    errs.extend(_find_en_reverse_leaks(rt_items))
    return errs


def _audit_specialist_pac_cfc_figures(
    en_multiword_baseline: set[str],
    stats: dict[str, int],
) -> list[str]:
    """Audit PAC/PPC/AAC individual, averaged, & dynamic CFC figures + HTML."""
    errs: list[str] = []
    set_ui_lang("en")
    figs: list[tuple[str, Any]] = []

    def _capture(view_self: Any, fig: Any, *_args: Any, **kwargs: Any) -> None:
        del view_self
        figs.append((str(kwargs.get("key") or f"cfc_{len(figs)}"), fig))

    def _enable_avg(df_in: pd.DataFrame, **_kwargs: Any) -> pd.DataFrame:
        out_df = df_in.copy()
        if "Include in Average?" in out_df.columns:
            out_df["Include in Average?"] = True
        return out_df

    dv = DataView()
    p_grid = np.array([10.0, 20.0])
    a_grid = np.array([50.0, 95.0])
    mat_val = np.array([[0.01, 0.02], [0.03, 0.05]])
    with (
        patch.object(DataView, "_render_and_capture_plotly", _capture),
        patch.object(DataView, "_use_legacy_mocked_tabs", return_value=True),
        patch.object(st, "data_editor", side_effect=_enable_avg),
    ):
        for method in ("pac", "ppc", "aac"):
            recs_2d = [
                {
                    "key": f"2025-02-10|S{idx}",
                    "channel": ch_nm,
                    "method": method,
                    "phase_grid": p_grid,
                    "amp_grid": a_grid,
                    "pac_matrix": mat_val,
                    "max_pac_val": 2.4 if is_z else 0.05,
                    "raw_max_mi": 0.05,
                    "max_phase_freq": 20.0,
                    "max_amp_freq": 80.0,
                    "preferred_phase_deg": 20.0,
                    "peak_nm_ratio": 3,
                    "z_score_norm": is_z,
                    "stim_hz": s_hz,
                    "stim_ma": 2.0,
                    "clean_duration_s": 12.0,
                    "n_segments_used": 2,
                    "peak_phase_dist": [0.35, 0.65],
                    "phase_centers_deg": [-90.0, 90.0],
                }
                for idx, (ch_nm, s_hz, is_z) in enumerate(
                    (
                        ("0-2-Left", 61.0, False),
                        ("0-2-Left", 180.0, False),
                        ("1-3-Right", 61.0, True),
                        ("1-3-Right", 180.0, True),
                    )
                )
            ]
            dv.display_2d_pac_comodulogram(
                {"individual": recs_2d}, key_prefix=f"sp_{method}"
            )
            dv.display_cfc_heatmap(
                [
                    {
                        "key": "2025-02-10|T2D",
                        "channel": "0-2-Left",
                        "method": method,
                        "low_freq": (13, 30),
                        "high_freq": (60, 120),
                        "t": np.array([1.0, 2.0, 3.0]),
                        "cfc": np.array([[0.2, 0.3], [0.4, 0.1], [0.3, 0.2]]),
                        "coupling_trace": np.array([0.02, 0.04, 0.03]),
                        "preferred_phase_deg": np.array([-30.0, 15.0, 45.0]),
                        "phase_centers_deg": np.array([-90.0, 90.0]),
                        "stim_hz": 130.0,
                        "stim_ma": 1.8,
                        "nm_ratio": 2,
                        "smooth_str": " (Smoothed)",
                    },
                    {
                        "key": "2025-02-10|T1D",
                        "channel": "1-3-Right",
                        "method": method,
                        "low_freq": (13, 30),
                        "high_freq": (60, 120),
                        "t": np.array([1.0, 2.0, 3.0]),
                        "cfc": np.array([0.02, 0.04, 0.03]),
                        "stim_hz": 130.0,
                        "stim_ma": 1.8,
                        "nm_ratio": 2,
                        "smooth_str": " (Smoothed)",
                    },
                ],
                key_prefix=f"sp_tr_{method}",
            )

    if len(figs) < 24:
        raise RuntimeError(
            f"Expected >=24 specialist PAC/PPC/AAC figures, got {len(figs)}"
        )

    en_fig_items: list[tuple[str, str]] = []
    for name, fig in figs:
        en_fig_items.extend(_extract_fig_dict_strings(fig.to_dict(), name))
    local_en_base = set(en_multiword_baseline) | {
        clean_visible_text(raw)
        for _, raw in en_fig_items
        if _MULTI_WORD_ASCII_RE.search(clean_visible_text(raw))
    }

    for lang_code in ("zh", "de"):
        set_ui_lang(lang_code)
        lang_items: list[tuple[str, str]] = []
        cap_entries: list[dict[str, Any]] = []
        for name, fig in figs:
            localize_plotly_figure(fig, lang=lang_code)
            stats["plotly_charts_checked"] += 1
            lang_items.extend(
                _extract_fig_dict_strings(fig.to_dict(), f"{name}[{lang_code}]")
            )
            cap_entries.append(
                {
                    "section": "BrainSense Streaming",
                    "subsection": name,
                    "fig": fig,
                }
            )
        rep_html = ClinicalReportExporter.generate_readonly_html_report(
            export_context={"selected_data": ["BrainSense Streaming"]},
            captured_figures=cap_entries,
            lang=lang_code,
        ).decode("utf-8")
        emb_specs = _extract_embedded_html_plotly_specs(rep_html)
        stats["html_figures_exported"] += len(emb_specs)
        for emb in emb_specs:
            lang_items.extend(
                _extract_fig_dict_strings(emb, f"CFCHtml[{lang_code}]")
            )
        if lang_code == "zh":
            errs.extend(_find_zh_english_leaks(lang_items))
        else:
            errs.extend(_find_de_english_leaks(lang_items, local_en_base))

    set_ui_lang("en")
    rt_items: list[tuple[str, str]] = []
    for name, fig in figs:
        localize_plotly_figure(fig, lang="en")
        stats["plotly_charts_checked"] += 1
        rt_items.extend(_extract_fig_dict_strings(fig.to_dict(), f"{name}[en]"))
    errs.extend(_find_en_reverse_leaks(rt_items))
    return errs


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
    zh_embedded_specs = _extract_embedded_html_plotly_specs(html_zh)
    zh_plot_cnt = len(zh_embedded_specs)
    stats["html_figures_exported"] += zh_plot_cnt
    if zh_plot_cnt == 0:
        violations.append(
            "[Audit coverage failure] HTMLReport[zh] exported zero Plotly plots"
        )
    zh_report_items: list[tuple[str, str]] = [("HTMLReport[zh]", html_zh)]
    for emb_spec in zh_embedded_specs:
        zh_report_items.extend(
            _extract_fig_dict_strings(emb_spec, prefix="HTMLReportPlot[zh]")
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
    de_embedded_specs = _extract_embedded_html_plotly_specs(html_de)
    de_plot_cnt = len(de_embedded_specs)
    stats["html_figures_exported"] += de_plot_cnt
    if de_plot_cnt == 0:
        violations.append(
            "[Audit coverage failure] HTMLReport[de] exported zero Plotly plots"
        )
    de_report_items: list[tuple[str, str]] = [("HTMLReport[de]", html_de)]
    for emb_spec in de_embedded_specs:
        de_report_items.extend(
            _extract_fig_dict_strings(emb_spec, prefix="HTMLReportPlot[de]")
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

    # Phase C: Specialist MCR, Muller 4x4, & PAC/PPC/AAC figures + HTML.
    if en_specs:
        violations.extend(
            _audit_specialist_mcr_figures(en_multiword_baseline, stats)
        )
        violations.extend(
            _audit_specialist_pac_cfc_figures(en_multiword_baseline, stats)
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
