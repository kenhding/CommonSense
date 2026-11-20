"""Offline clinical UI internationalization (`i18n`) engine for CommonSense.

Implements a 100% local, zero-network, GDPR-compliant translation layer backed
by static JSON catalogs in `assets/locales/` (`en.json`, `de.json`, `zh.json` in
Tier 1; drop-in ready for `es`, `fr`, `ja` in Tier 2).

Key Architectural Invariants:
1. Canonical State Preservation: Internal Streamlit widget values, Percept JSON
   modality keys (`"LFP Timeline"`, `"BrainSense Streaming"`, etc.), denoising
   pipeline IDs, DataFrame column keys, and clinical Snapshot `.json` payloads
   remain canonical English strings so cross-language Snapshot reload and DSP
   caches never break.
2. Zero-Recompute Plotly Localization: `localize_plotly_figure` snapshots each
   figure's canonical English layout/axis/trace strings once and translates in
   place (`< 1 ms`), enabling instant `EN <-> DE <-> ZH` switching without
   invalidating `PATS`, `PARRM`, `FOOOF`, `MCR`, `CWT`, or `PAC` caches.
3. Transparent `DeltaGenerator` Adapter: `install_streamlit_i18n_adapter`
   non-destructively localizes Streamlit display containers, widget labels/help,
   `format_func` option renderers, and DataFrame `column_config` titles while
   behaving as an `O(1)` passthrough when `get_ui_lang() == "en"`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableMapping
from datetime import date
from functools import lru_cache, wraps
import html as _html
import json
import re
import sys
import threading
from typing import Any
import weakref

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from core.asset_loader import load_asset_text

KEY_UI_LANG: str = "commonsense_ui_lang"
KEY_TOP_UI_LANG_WIDGET: str = "_top_ui_lang_selector"
KEY_SB_UI_LANG_WIDGET: str = "_sb_ui_lang_selector"
KEY_LAST_SYNCED_EMR_LANG: str = "_last_synced_emr_ui_lang"
DEFAULT_UI_LANG: str = "en"

_CALENDAR_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_CALENDAR_DATE_RE = re.compile(
    r"\b(" + "|".join(_CALENDAR_MONTHS) + r") (\d{1,2}), (\d{4})\b"
)

ALL_PLANNED_UI_LANGS: dict[str, dict[str, str]] = {
    "en": {
        "code": "en",
        "short": "EN",
        "pill": "EN",
        "native": "English",
        "english": "English",
    },
    "de": {
        "code": "de",
        "short": "DE",
        "pill": "DE",
        "native": "Deutsch",
        "english": "German",
    },
    "zh": {
        "code": "zh",
        "short": "ZH",
        "pill": "中文",
        "native": "简体中文",
        "english": "Simplified Chinese",
    },
    "es": {
        "code": "es",
        "short": "ES",
        "pill": "ES",
        "native": "Español",
        "english": "Spanish",
    },
    "fr": {
        "code": "fr",
        "short": "FR",
        "pill": "FR",
        "native": "Français",
        "english": "French",
    },
    "ja": {
        "code": "ja",
        "short": "JA",
        "pill": "日本語",
        "native": "日本語",
        "english": "Japanese",
    },
}

TIER1_UI_LANGS: tuple[str, ...] = ("en", "de", "zh")

_LANG_SWITCHER_KEYS: frozenset[str] = frozenset(
    {KEY_TOP_UI_LANG_WIDGET, KEY_SB_UI_LANG_WIDGET}
)

_I18N_FIG_STORE: dict[str, Any] = sys.__dict__.setdefault(
    "_commonsense_i18n_fig_store",
    {"registry": OrderedDict(), "lock": threading.RLock()},
)
_I18N_FIG_BASE_REGISTRY: OrderedDict[int, dict[str, Any]] = _I18N_FIG_STORE[
    "registry"
]
_I18N_FIG_REGISTRY_LOCK: threading.RLock = _I18N_FIG_STORE["lock"]

_WRAPPER_RE = re.compile(
    r"^((?:#+\s*|\*\*|<b>|:material/[a-z0-9_]+:\s*|[✓✔]\s*)*)"
    r"(.+?)"
    r"(:?)((?:</b>|\*\*)*)(:?)$"
)
_ICON_PREFIX_RE = re.compile(r"^((?::material/[a-z0-9_]+:\s*)+)(.+)$")
_SINGLE_BADGE_RE = re.compile(
    r"^(:(?:blue|green|orange|red|violet|gray|grey)-badge\[)([^\]]+)(\])$"
)
_INLINE_BADGE_RE = re.compile(
    r"(:(?:blue|green|orange|red|violet|gray|grey)-badge\[)([^\]]+)(\])"
)
_PAREN_SUFFIX_RE = re.compile(r"^(.+?)(\s*\()([^()]+)(\))$")
_PLACEHOLDER_SPLIT_RE = re.compile(r"(\{\d+\})")
_SCRIPT_STYLE_SPLIT_RE = re.compile(
    r"(<script\b[^>]*>[\s\S]*?</script>"
    r"|<style\b[^>]*>[\s\S]*?</style>"
    r"|<span\b[^>]*\bdata-no-i18n=(?:\"1\"|'1')[^>]*>[^<]*</span>)",
    re.IGNORECASE,
)
_HTML_ATTR_TIP_RE = re.compile(
    r'\b(title|data-tip)=(["\'])(.*?)\2',
    re.DOTALL,
)
_HTML_TEXT_NODE_RE = re.compile(r">([^<>]+)<")

_COMPOUND_SEPARATORS: tuple[str, ...] = (
    " &nbsp;·&nbsp; ",
    " &nbsp;|&nbsp; ",
    " &nbsp; ",
    " — ",
    " | ",
    ", ",
    " · ",
    "· ",
    " • ",
    " → ",
    "; ",
    ": ",
)

_ORIG_DG_METHODS_ATTR: str = "_commonsense_orig_dg_methods"


def normalize_ui_lang(lang_code: str | None) -> str:
    """Normalize a raw language code to an active Tier-1 catalog code."""
    if not lang_code:
        return DEFAULT_UI_LANG
    clean = str(lang_code).strip().lower().split("-", maxsplit=1)[0]
    if clean in TIER1_UI_LANGS:
        return clean
    return DEFAULT_UI_LANG


def format_ui_lang_pill(lang_code: str) -> str:
    """Return compact pill label (`'EN'`, `'DE'`, `'中文'`) for `lang_code`."""
    meta = ALL_PLANNED_UI_LANGS.get(str(lang_code or "").strip().lower())
    if meta is not None:
        return meta["pill"]
    return str(lang_code or "EN").upper()


def get_ui_lang(state: Mapping[str, Any] | None = None) -> str:
    """Return the active UI language code (`'en'`, `'de'`, or `'zh'`)."""
    mapping: Mapping[str, Any]
    if state is not None:
        mapping = state
    else:
        try:
            mapping = st.session_state
        except (AttributeError, RuntimeError):
            return DEFAULT_UI_LANG
    try:
        raw = mapping.get(KEY_UI_LANG, DEFAULT_UI_LANG)
    except (AttributeError, KeyError, RuntimeError, TypeError):
        return DEFAULT_UI_LANG
    return normalize_ui_lang(str(raw) if raw is not None else DEFAULT_UI_LANG)


def set_ui_lang(
    lang_code: str,
    state: MutableMapping[str, Any] | None = None,
) -> str:
    """Set the active UI language and synchronize both switcher widget keys."""
    norm = normalize_ui_lang(lang_code)
    target: MutableMapping[str, Any] | None = state
    if target is None:
        try:
            target = st.session_state
        except (AttributeError, RuntimeError):
            target = None
    if target is not None:
        try:
            target[KEY_UI_LANG] = norm
            target[KEY_TOP_UI_LANG_WIDGET] = norm
            target[KEY_SB_UI_LANG_WIDGET] = norm
        except (AttributeError, KeyError, RuntimeError, TypeError):
            pass
    return norm


ALLOWED_CATALOG_SECTIONS: frozenset[str] = frozenset(
    {"meta", "strings", "phrases", "patterns"}
)
TRANSLATION_CATALOG_SECTIONS: tuple[str, ...] = (
    "strings",
    "phrases",
    "patterns",
)


def _empty_catalog() -> dict[str, dict[str, str]]:
    """Return an empty locale catalog dictionary."""
    return {"strings": {}, "phrases": {}, "patterns": {}}


def validate_locale_catalog_schema(
    raw_json_text: str,
    source_name: str = "<catalog>",
) -> dict[str, Any]:
    """Validate top-level locale JSON structure and reject unknown sections."""
    parsed = json.loads(raw_json_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Locale catalog {source_name} must be a JSON object.")
    unknown = sorted(set(parsed) - ALLOWED_CATALOG_SECTIONS)
    if unknown:
        raise ValueError(
            f"Unsupported locale catalog section(s) in {source_name}: "
            f"{', '.join(unknown)}"
        )
    for sec in TRANSLATION_CATALOG_SECTIONS:
        if sec in parsed and not isinstance(parsed[sec], dict):
            raise ValueError(
                f"Section '{sec}' in {source_name} must be a JSON object."
            )
    return parsed


@lru_cache(maxsize=8)
def _parse_locale_json(raw_json_text: str) -> dict[str, dict[str, str]]:
    """Parse a JSON locale catalog into `strings`, `phrases`, and `patterns`."""
    try:
        parsed = json.loads(raw_json_text)
    except (TypeError, ValueError):
        return _empty_catalog()
    if not isinstance(parsed, dict):
        return _empty_catalog()
    unknown = sorted(set(parsed) - ALLOWED_CATALOG_SECTIONS)
    if unknown:
        raise ValueError(
            f"Unsupported locale catalog section(s): {', '.join(unknown)}"
        )
    out: dict[str, dict[str, str]] = {}
    for section in TRANSLATION_CATALOG_SECTIONS:
        raw_sec = parsed.get(section)
        out[section] = (
            {str(k): str(v) for k, v in raw_sec.items() if v is not None}
            if isinstance(raw_sec, dict)
            else {}
        )
    return out


def load_locale_catalog(lang_code: str) -> dict[str, dict[str, str]]:
    """Load the static JSON translation catalog for `lang_code`."""
    clean = str(lang_code or DEFAULT_UI_LANG).strip().lower()
    if clean not in ALL_PLANNED_UI_LANGS:
        clean = DEFAULT_UI_LANG
    try:
        raw_text = load_asset_text(f"locales/{clean}.json")
    except (FileNotFoundError, OSError, ValueError):
        if clean != DEFAULT_UI_LANG:
            try:
                raw_text = load_asset_text(f"locales/{DEFAULT_UI_LANG}.json")
            except (FileNotFoundError, OSError, ValueError):
                return _empty_catalog()
        else:
            return _empty_catalog()
    return _parse_locale_json(raw_text)


@lru_cache(maxsize=8)
def _compile_patterns_for_json(
    raw_json_text: str,
) -> tuple[tuple[str, re.Pattern[str], str], ...]:
    """Compile parameterized `{0}`..`{n}` templates sorted by specificity."""
    patterns_map = _parse_locale_json(raw_json_text)["patterns"]
    if not patterns_map:
        return ()
    compiled_entries: list[tuple[int, int, str, re.Pattern[str], str]] = []
    for pat_en, pat_target in patterns_map.items():
        if not pat_en or "{" not in pat_en:
            continue
        tokens = [t for t in _PLACEHOLDER_SPLIT_RE.split(pat_en) if t != ""]
        literals = [t for t in tokens if not _PLACEHOLDER_SPLIT_RE.fullmatch(t)]
        if not literals:
            continue
        anchor = max(literals, key=len)
        lit_len = sum(len(lit) for lit in literals)
        seen_groups: set[str] = set()
        re_parts: list[str] = []
        n_toks = len(tokens)
        for idx_tok, tok in enumerate(tokens):
            if _PLACEHOLDER_SPLIT_RE.fullmatch(tok):
                p_idx = tok[1:-1]
                g_name = f"g{p_idx}"
                if g_name in seen_groups:
                    re_parts.append(f"(?P={g_name})")
                else:
                    seen_groups.add(g_name)
                    if idx_tok == n_toks - 1:
                        quant = ".*"
                    elif (
                        "\n" not in pat_en
                        and idx_tok > 0
                        and "(" in tokens[idx_tok - 1]
                        and ")" in tokens[idx_tok + 1]
                    ):
                        quant = r"(?:[^()\n]|\([^()\n]*\))*?"
                    else:
                        quant = ".*?"
                    re_parts.append(f"(?P<{g_name}>{quant})")
            else:
                re_parts.append(re.escape(tok))
        try:
            re_flags = re.DOTALL if "\n" in pat_en else 0
            cre = re.compile(f"^{''.join(re_parts)}$", re_flags)
        except re.error:
            continue
        compiled_entries.append((lit_len, len(pat_en), anchor, cre, pat_target))
    compiled_entries.sort(key=lambda item: (-item[0], -item[1]))
    return tuple((item[2], item[3], item[4]) for item in compiled_entries)


def _get_compiled_patterns(
    lang_code: str,
) -> tuple[tuple[str, re.Pattern[str], str], ...]:
    """Return compiled pattern matchers for `lang_code`."""
    clean = str(lang_code or DEFAULT_UI_LANG).strip().lower()
    if clean not in ALL_PLANNED_UI_LANGS or clean == DEFAULT_UI_LANG:
        return ()
    try:
        raw_text = load_asset_text(f"locales/{clean}.json")
    except (FileNotFoundError, OSError, ValueError):
        return ()
    return _compile_patterns_for_json(raw_text)


def tr(
    key: str,
    default: str | None = None,
    lang: str | None = None,
    **kwargs: Any,
) -> str:
    """Translate a semantic catalog `key` with safe English/default fallback.

    Args:
        key: Dot-separated semantic key in `assets/locales/<lang>.json`
            `strings` dictionary (e.g., `'app.subtitle'`).
        default: Optional fallback string if `key` is absent in all catalogs.
        lang: Optional explicit language override (`'en'`, `'de'`, `'zh'`).
        **kwargs: Named format arguments interpolated via `str.format`.

    Returns:
        Localized and formatted UI string.
    """
    active = normalize_ui_lang(lang) if lang is not None else get_ui_lang()
    template: str | None = None
    if active != DEFAULT_UI_LANG:
        template = load_locale_catalog(active)["strings"].get(key)
    if template is None:
        template = load_locale_catalog(DEFAULT_UI_LANG)["strings"].get(key)
    if template is None:
        template = default if default is not None else key
    if kwargs:
        try:
            return template.format(**kwargs)
        except (IndexError, KeyError, ValueError):
            return template
    return template


def _match_patterns(
    candidate: str,
    active: str,
    phrases: Mapping[str, str],
    patterns: tuple[tuple[str, re.Pattern[str], str], ...],
    depth: int,
) -> str | None:
    """Match `candidate` against compiled parameterized templates."""
    for anchor, cre, target_tpl in patterns:
        if anchor not in candidate:
            continue
        m_obj = cre.match(candidate)
        if m_obj is None:
            continue
        groups_dict = m_obj.groupdict()
        args_map: dict[int, str] = {}
        for g_key, g_val in groups_dict.items():
            idx = int(g_key[1:])
            raw_v = g_val or ""
            args_map[idx] = (
                _tr_text_recursive(raw_v, active, phrases, patterns, depth + 1)
                if raw_v and depth < 4
                else raw_v
            )
        # Replace numbered UI placeholders only. str.format also interprets
        # LaTeX braces (e.g. 1/f^{\\chi}) and Plotly %{y:.2f} expressions.
        return _PLACEHOLDER_SPLIT_RE.sub(
            lambda match, _m=args_map: _m.get(int(match[0][1:-1]), match[0]),
            target_tpl,
        )
    return None


def _format_colon_suffix(
    loc_core: str,
    colon_before: str,
    suffix: str,
    colon_after: str,
    active: str,
) -> str:
    """Re-attach Markdown/HTML closing tags and localized trailing colon."""
    has_colon = bool(colon_before or colon_after)
    if not has_colon:
        return f"{loc_core}{suffix}"
    already_coloned = loc_core.endswith((":", "："))
    c_char = "：" if active == "zh" else ":"
    if colon_before and not already_coloned:
        return f"{loc_core}{c_char}{suffix}"
    if colon_after and not already_coloned:
        return f"{loc_core}{suffix}{c_char}"
    return f"{loc_core}{suffix}"


def _tr_single_line(
    text: str,
    active: str,
    phrases: Mapping[str, str],
    patterns: tuple[tuple[str, re.Pattern[str], str], ...],
    depth: int,
) -> str:
    """Translate a single-line UI phrase, Markdown badge, or template."""
    direct = phrases.get(text)
    if direct is not None:
        return direct
    stripped = text.strip()
    if not stripped:
        return text
    lead_ws = text[: len(text) - len(text.lstrip())]
    trail_ws = text[len(text.rstrip()) :]

    if stripped in phrases:
        return f"{lead_ws}{phrases[stripped]}{trail_ws}"

    m_wrap = _WRAPPER_RE.match(stripped)
    if m_wrap is not None:
        prefix, core, col1, suffix, col2 = m_wrap.groups()
        has_wrap = bool(prefix or suffix or col1 or col2)
        if has_wrap and core in phrases:
            tail = _format_colon_suffix(
                phrases[core], col1, suffix, col2, active
            )
            return f"{lead_ws}{prefix}{tail}{trail_ws}"
        if has_wrap and core + col1 in phrases:
            return (
                f"{lead_ws}{prefix}{phrases[core + col1]}"
                f"{suffix}{col2}{trail_ws}"
            )

    if patterns:
        pat_hit = _match_patterns(stripped, active, phrases, patterns, depth)
        if pat_hit is not None:
            return f"{lead_ws}{pat_hit}{trail_ws}"
        if m_wrap is not None:
            prefix, core, col1, suffix, col2 = m_wrap.groups()
            if prefix or suffix or col1 or col2:
                core_hit = _match_patterns(
                    core, active, phrases, patterns, depth
                )
                if core_hit is not None:
                    tail = _format_colon_suffix(
                        core_hit, col1, suffix, col2, active
                    )
                    return f"{lead_ws}{prefix}{tail}{trail_ws}"

    m_single_bdg = _SINGLE_BADGE_RE.match(stripped)
    if m_single_bdg is not None:
        b_open, b_inner, b_close = m_single_bdg.groups()
        loc_in = _tr_text_recursive(b_inner, active, phrases, patterns, depth)
        if loc_in != b_inner:
            return f"{lead_ws}{b_open}{loc_in}{b_close}{trail_ws}"

    # Strip only icons before lookup: the catalog may include internal bold
    # spans, so removing the first '**' would break an exact phrase match.
    m_icon = _ICON_PREFIX_RE.match(stripped)
    if m_icon is not None:
        icon, body = m_icon.groups()
        localized = _tr_text_recursive(body, active, phrases, patterns, depth)
        if localized != body:
            return f"{lead_ws}{icon}{localized}{trail_ws}"

    if "-badge[" in stripped:
        # Translate plain text beside badges too, before compound separators
        # split dynamic sentences containing an em dash or middle dot.
        pieces: list[str] = []
        cursor = 0
        for m_b in _INLINE_BADGE_RE.finditer(stripped):
            pieces.append(
                _tr_text_recursive(
                    stripped[cursor : m_b.start()],
                    active,
                    phrases,
                    patterns,
                    depth + 1,
                )
            )
            b_full = m_b.group(0)
            b_direct = phrases.get(b_full)
            if b_direct is not None:
                pieces.append(b_direct)
            else:
                b_pat = (
                    _match_patterns(
                        b_full, active, phrases, patterns, depth + 1
                    )
                    if patterns
                    else None
                )
                if b_pat is not None:
                    pieces.append(b_pat)
                else:
                    b_op, b_in, b_cl = m_b.groups()
                    loc_b = _tr_text_recursive(
                        b_in, active, phrases, patterns, depth + 1
                    )
                    pieces.append(f"{b_op}{loc_b}{b_cl}")
            cursor = m_b.end()
        pieces.append(
            _tr_text_recursive(
                stripped[cursor:], active, phrases, patterns, depth + 1
            )
            if cursor
            else stripped
        )
        rewritten = "".join(pieces)
        if rewritten != stripped:
            return f"{lead_ws}{rewritten}{trail_ws}"

    for sep in _COMPOUND_SEPARATORS:
        if sep in stripped:
            parts = stripped.split(sep)
            mapped = [
                _tr_text_recursive(p, active, phrases, patterns, depth + 1)
                for p in parts
            ]
            if mapped != parts:
                return f"{lead_ws}{sep.join(mapped)}{trail_ws}"

    if depth < 2:
        m_paren = _PAREN_SUFFIX_RE.match(stripped)
        if m_paren is not None:
            outer_s, p_open, inner_s, p_close = m_paren.groups()
            loc_out = _tr_text_recursive(
                outer_s, active, phrases, patterns, depth + 1
            )
            loc_in = _tr_text_recursive(
                inner_s, active, phrases, patterns, depth + 1
            )
            if loc_out != outer_s or loc_in != inner_s:
                return f"{lead_ws}{loc_out}{p_open}{loc_in}{p_close}{trail_ws}"

    return text


def _tr_text_recursive(
    text: str,
    active: str,
    phrases: Mapping[str, str],
    patterns: tuple[tuple[str, re.Pattern[str], str], ...],
    depth: int = 0,
) -> str:
    """Recursive multi-line and compound phrase translator."""
    if not text or depth > 5:
        return text
    direct = phrases.get(text)
    if direct is not None:
        return direct
    if "\n" in text:
        stripped = text.strip()
        if stripped in phrases:
            lead_ws = text[: len(text) - len(text.lstrip())]
            trail_ws = text[len(text.rstrip()) :]
            return f"{lead_ws}{phrases[stripped]}{trail_ws}"
        if patterns:
            ml_hit = _match_patterns(stripped, active, phrases, patterns, depth)
            if ml_hit is not None:
                lead_ws = text[: len(text) - len(text.lstrip())]
                trail_ws = text[len(text.rstrip()) :]
                return f"{lead_ws}{ml_hit}{trail_ws}"
        out_lines: list[str] = []
        changed = False
        for line in text.split("\n"):
            md_br = "  " if line.endswith("  ") else ""
            core_ln = line[:-2] if md_br else line
            loc_ln = _tr_single_line(
                core_ln, active, phrases, patterns, depth + 1
            )
            if loc_ln != core_ln:
                changed = True
            out_lines.append(f"{loc_ln}{md_br}")
        return "\n".join(out_lines) if changed else text
    return _tr_single_line(text, active, phrases, patterns, depth)


@lru_cache(maxsize=8)
def _get_phrase_lookup(active: str) -> dict[str, str]:
    """Protect localized labels from translation on a second adapter pass."""
    catalog = load_locale_catalog(active)
    lookup = {
        value: value
        for section in ("strings", "phrases")
        for value in catalog[section].values()
    }
    # Canonical English entries retain priority over identity aliases.
    english = load_locale_catalog("en")["strings"]
    lookup.update(
        {
            english[key]: value
            for key, value in catalog["strings"].items()
            if key in english
        }
    )
    lookup.update(catalog["phrases"])
    return lookup


@lru_cache(maxsize=4096)
def _tr_text_cached(text: str, active: str) -> str:
    """Memoized translation lookup for `(text, active)`."""
    phrases = _get_phrase_lookup(active)
    patterns = _get_compiled_patterns(active)
    if not phrases and not patterns:
        return text
    localized = _tr_text_recursive(text, active, phrases, patterns, 0)
    return _localize_calendar_dates(localized, active)


def _localize_calendar_dates(text: str, active: str) -> str:
    """Format embedded English display dates without changing date values.

    Match complete calendar dates, not isolated words such as "May". Avoid
    process-global locale settings so concurrent UI languages stay isolated.
    """

    def replace_date(match: re.Match[str]) -> str:
        month, day, year = match.groups()
        try:
            value = date(int(year), _CALENDAR_MONTHS.index(month) + 1, int(day))
        except ValueError:
            return match[0]
        return tr(
            "date.display",
            lang=active,
            year=f"{value.year:04d}",
            month=tr(f"date.month.{month.lower()}", lang=active),
            day=value.day,
        )

    return _CALENDAR_DATE_RE.sub(replace_date, text)


def tr_text(text: str, lang: str | None = None) -> str:
    """Translate a canonical English UI phrase, heading, or chart label.

    Returns `text` untouched in `O(1)` when the active language is `'en'` or
    when `text` contains dynamic identifiers without a catalog entry.
    """
    if not isinstance(text, str) or not text:
        return text
    active = normalize_ui_lang(lang) if lang is not None else get_ui_lang()
    if active == DEFAULT_UI_LANG:
        return text
    return _tr_text_cached(text, active)


@lru_cache(maxsize=1024)
def _tr_html_cached(html_str: str, active: str) -> str:
    """Translate HTML text nodes and tooltip attributes outside scripts/CSS."""
    segments = _SCRIPT_STYLE_SPLIT_RE.split(html_str)
    out_segs: list[str] = []

    def _repl_attr(m_attr: re.Match[str]) -> str:
        attr_nm, quote_ch, raw_val = m_attr.groups()
        if not raw_val or not any(ch.isalpha() for ch in raw_val):
            return m_attr.group(0)
        unesc = _html.unescape(raw_val)
        loc_val = _tr_text_cached(unesc, active)
        if loc_val == unesc:
            return m_attr.group(0)
        esc_val = _html.escape(loc_val, quote=True)
        return f"{attr_nm}={quote_ch}{esc_val}{quote_ch}"

    def _repl_node(m_node: re.Match[str]) -> str:
        raw_txt = m_node.group(1)
        if not raw_txt or not any(ch.isalpha() for ch in raw_txt):
            return m_node.group(0)
        if "&nbsp;" in raw_txt:
            parts = raw_txt.split("&nbsp;")
            loc_parts: list[str] = []
            any_chg = False
            for part in parts:
                unesc_p = _html.unescape(part)
                loc_p = _tr_text_cached(unesc_p, active)
                if loc_p != unesc_p:
                    any_chg = True
                    loc_parts.append(_html.escape(loc_p, quote=False))
                else:
                    loc_parts.append(part)
            if any_chg:
                return f">{'&nbsp;'.join(loc_parts)}<"
            return m_node.group(0)
        unesc_txt = _html.unescape(raw_txt)
        loc_txt = _tr_text_cached(unesc_txt, active)
        if loc_txt == unesc_txt:
            return m_node.group(0)
        return f">{_html.escape(loc_txt, quote=False)}<"

    for idx_s, seg in enumerate(segments):
        if idx_s % 2 == 1:
            out_segs.append(seg)
        else:
            step1 = _HTML_ATTR_TIP_RE.sub(_repl_attr, seg)
            step2 = _HTML_TEXT_NODE_RE.sub(_repl_node, step1)
            out_segs.append(step2)
    return "".join(out_segs)


def escape_verbatim_html(val: Any) -> str:
    """Wrap HTML-escaped *val* in a non-translatable `data-no-i18n` span."""
    txt = str(val or "")
    if not txt:
        return ""
    return f"<span translate='no' data-no-i18n='1'>{_html.escape(txt)}</span>"


def tr_html_fragment(html_str: str, lang: str | None = None) -> str:
    """Localize visible HTML text and tooltips while preserving `<script>`."""
    if not isinstance(html_str, str) or not html_str:
        return html_str
    active = normalize_ui_lang(lang) if lang is not None else get_ui_lang()
    if active == DEFAULT_UI_LANG:
        return html_str
    return _tr_html_cached(html_str, active)


def _snapshot_plotly_english_strings(fig: Any) -> dict[str, Any]:
    """Capture canonical English text attributes of a Plotly figure once."""
    snap: dict[str, Any] = {
        "title": None,
        "legend_title": None,
        "axes": {},
        "axis_ticktext": {},
        "annotations": [],
        "traces": [],
    }
    layout = getattr(fig, "layout", None)
    if layout is not None:
        t_obj = getattr(layout, "title", None)
        t_txt = getattr(t_obj, "text", None) if t_obj is not None else None
        if isinstance(t_txt, str):
            snap["title"] = t_txt
        leg_obj = getattr(layout, "legend", None)
        leg_t = getattr(leg_obj, "title", None) if leg_obj is not None else None
        leg_txt = getattr(leg_t, "text", None) if leg_t is not None else None
        if isinstance(leg_txt, str) and leg_txt:
            snap["legend_title"] = leg_txt
        try:
            layout_json = layout.to_plotly_json()
        except (AttributeError, TypeError, ValueError):
            layout_json = {}
        if isinstance(layout_json, dict):
            for k_ax, v_ax in layout_json.items():
                if k_ax.startswith(("xaxis", "yaxis")) and isinstance(
                    v_ax, dict
                ):
                    ax_t = v_ax.get("title")
                    if isinstance(ax_t, dict) and isinstance(
                        ax_t.get("text"), str
                    ):
                        snap["axes"][k_ax] = ax_t["text"]
                    elif isinstance(ax_t, str):
                        snap["axes"][k_ax] = ax_t
                    ax_tt = v_ax.get("ticktext")
                    if isinstance(ax_tt, (list, tuple)) and [
                        item for item in ax_tt if isinstance(item, str)
                    ]:
                        snap["axis_ticktext"][k_ax] = list(ax_tt)
        anns = getattr(layout, "annotations", None) or ()
        for idx_a, ann in enumerate(anns):
            a_txt = getattr(ann, "text", None)
            if isinstance(a_txt, str) and a_txt:
                snap["annotations"].append((idx_a, a_txt))

    traces = getattr(fig, "data", None) or ()
    for idx_t, trace in enumerate(traces):
        tr_entry: dict[str, Any] = {"idx": idx_t}
        t_name = getattr(trace, "name", None)
        if isinstance(t_name, str) and t_name and not t_name.startswith("_"):
            tr_entry["name"] = t_name
        for attr in ("hovertemplate", "hovertext", "text", "customdata"):
            value = getattr(trace, attr, None)
            if _has_nested_str(value):
                tr_entry[attr] = _clone_nested_seq(value)
        marker = getattr(trace, "marker", None)
        cbar = (
            getattr(marker, "colorbar", None)
            if marker is not None
            else getattr(trace, "colorbar", None)
        )
        if cbar is not None:
            cb_title = getattr(cbar, "title", None)
            cb_txt = (
                getattr(cb_title, "text", None)
                if cb_title is not None
                else None
            )
            if isinstance(cb_txt, str) and cb_txt:
                tr_entry["cbar_on_marker"] = marker is not None and (
                    getattr(marker, "colorbar", None) is not None
                )
                tr_entry["cbar_title"] = cb_txt
        if len(tr_entry) > 1:
            snap["traces"].append(tr_entry)
    return snap


def _has_nested_str(val: Any) -> bool:
    """Return True if `val` is a string or nested sequence containing one."""
    if isinstance(val, str):
        return True
    if isinstance(val, (list, tuple)):
        return any(_has_nested_str(item) for item in val)
    return False


def _clone_nested_seq(val: Any) -> Any:
    """Clone nested list/tuple sequences into plain baseline lists."""
    if isinstance(val, (list, tuple)):
        return [_clone_nested_seq(item) for item in val]
    return val


def _map_nested_seq(val: Any, map_fn: Callable[[str], str]) -> Any:
    """Apply `map_fn` to strings inside a string or nested list structure."""
    if isinstance(val, str):
        return map_fn(val)
    if isinstance(val, list):
        return [_map_nested_seq(item, map_fn) for item in val]
    return val


def _prune_dead_i18n_fig_entries() -> None:
    """Remove garbage-collected entries from `_I18N_FIG_BASE_REGISTRY`."""
    with _I18N_FIG_REGISTRY_LOCK:
        dead_ids = [
            fid
            for fid, entry in _I18N_FIG_BASE_REGISTRY.items()
            if entry.get("_fig_ref") is None or entry["_fig_ref"]() is None
        ]
        for fid in dead_ids:
            _I18N_FIG_BASE_REGISTRY.pop(fid, None)


def localize_plotly_figure(fig: Any, lang: str | None = None) -> Any:
    """Localize Plotly titles, axes, subplot headers, and legends in place.

    Preserves canonical English base strings in `_I18N_FIG_BASE_REGISTRY`
    verified via `weakref.ref(fig)` so recycled Python object IDs never leak
    stale captions onto newly allocated `go.Figure` instances.
    """
    if fig is None or not hasattr(fig, "layout"):
        return fig
    active = normalize_ui_lang(lang) if lang is not None else get_ui_lang()
    fig_id = id(fig)
    with _I18N_FIG_REGISTRY_LOCK:
        base = _I18N_FIG_BASE_REGISTRY.get(fig_id)
        if base is not None:
            fig_ref = base.get("_fig_ref")
            if fig_ref is None or fig_ref() is not fig:
                _I18N_FIG_BASE_REGISTRY.pop(fig_id, None)
                base = None
            else:
                _I18N_FIG_BASE_REGISTRY.move_to_end(fig_id)

    if base is None:
        if active == DEFAULT_UI_LANG:
            return fig
        base_obj = _snapshot_plotly_english_strings(fig)
        base = base_obj

        def _on_fig_gc(unused_ref: Any, fid: int = fig_id) -> None:
            del unused_ref
            with _I18N_FIG_REGISTRY_LOCK:
                if _I18N_FIG_BASE_REGISTRY.get(fid) is base_obj:
                    _I18N_FIG_BASE_REGISTRY.pop(fid, None)

        try:
            fig_wref: Any = weakref.ref(fig, _on_fig_gc)
        except TypeError:
            fig_wref = None
        if fig_wref is not None:
            base["_fig_ref"] = fig_wref
            with _I18N_FIG_REGISTRY_LOCK:
                _prune_dead_i18n_fig_entries()
                _I18N_FIG_BASE_REGISTRY[fig_id] = base

    if base.get("last_lang") == active:
        return fig

    def _map_str(raw_s: str) -> str:
        if active == DEFAULT_UI_LANG:
            return raw_s
        loc_s = tr_text(raw_s, active)
        if "<" in loc_s and ">" in loc_s:
            return tr_html_fragment(f"<span>{loc_s}</span>", active)[6:-7]
        return loc_s

    try:
        if isinstance(base.get("title"), str):
            fig.layout.title.text = _map_str(base["title"])
        if isinstance(base.get("legend_title"), str):
            fig.layout.legend.title.text = _map_str(base["legend_title"])
        for ax_key, orig_ax_txt in base.get("axes", {}).items():
            ax_obj = getattr(fig.layout, ax_key, None)
            if ax_obj is not None and hasattr(ax_obj, "title"):
                ax_obj.title.text = _map_str(orig_ax_txt)
        for ax_key, orig_tt in base.get("axis_ticktext", {}).items():
            getattr(fig.layout, ax_key).ticktext = [
                _map_str(it) if isinstance(it, str) else it for it in orig_tt
            ]
        anns = getattr(fig.layout, "annotations", None) or ()
        for idx_a, orig_ann in base.get("annotations", ()):
            if idx_a < len(anns):
                anns[idx_a].text = _map_str(orig_ann)
        traces = getattr(fig, "data", None) or ()
        for tr_info in base.get("traces", ()):
            idx_t = tr_info["idx"]
            if idx_t >= len(traces):
                continue
            trace_obj = traces[idx_t]
            for attr in ("hovertemplate", "hovertext", "text", "customdata"):
                if attr in tr_info:
                    setattr(
                        trace_obj,
                        attr,
                        _map_nested_seq(tr_info[attr], _map_str),
                    )
            if "name" in tr_info:
                trace_obj.name = _map_str(tr_info["name"])
            if "cbar_title" in tr_info:
                cbar_txt = _map_str(tr_info["cbar_title"])
                if tr_info.get("cbar_on_marker"):
                    trace_obj.marker.colorbar.title.text = cbar_txt
                elif getattr(trace_obj, "colorbar", None) is not None:
                    trace_obj.colorbar.title.text = cbar_txt
        base["last_lang"] = active
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    return fig


def restore_plotly_english_base(fig: Any) -> Any:
    """Restore a cached Plotly `go.Figure` to its canonical English baseline.

    Invoked before mutating cached `go.Figure` axes, traces, or annotations in
    place so subsequent `localize_plotly_figure(fig)` calls snapshot the newly
    updated English strings cleanly across any `EN`/`DE`/`ZH` transition.
    """
    if fig is None or not hasattr(fig, "layout"):
        return fig
    localize_plotly_figure(fig, lang=DEFAULT_UI_LANG)
    with _I18N_FIG_REGISTRY_LOCK:
        _I18N_FIG_BASE_REGISTRY.pop(id(fig), None)
    return fig


def clone_plotly_figure_with_i18n_base(fig: Any) -> Any:
    """Clone a Plotly `Figure` and preserve its canonical English i18n base."""
    if not (
        fig is not None
        and type(fig).__module__.startswith("plotly.")
        and type(fig).__name__ == "Figure"
    ):
        return fig
    fig_copy = type(fig)(fig)
    with _I18N_FIG_REGISTRY_LOCK:
        src_base = _I18N_FIG_BASE_REGISTRY.get(id(fig))
        src_ref = src_base.get("_fig_ref") if src_base is not None else None
        valid_base = (
            dict(src_base)
            if src_base is not None and src_ref is not None and src_ref() is fig
            else None
        )
    if valid_base is not None:
        copy_id = id(fig_copy)

        def _on_copy_gc(unused_ref: Any, fid: int = copy_id) -> None:
            del unused_ref
            with _I18N_FIG_REGISTRY_LOCK:
                if _I18N_FIG_BASE_REGISTRY.get(fid) is valid_base:
                    _I18N_FIG_BASE_REGISTRY.pop(fid, None)

        valid_base["_fig_ref"] = weakref.ref(fig_copy, _on_copy_gc)
        with _I18N_FIG_REGISTRY_LOCK:
            _prune_dead_i18n_fig_entries()
            _I18N_FIG_BASE_REGISTRY[copy_id] = valid_base
    return fig_copy


def _compose_format_func(
    base_fmt: Callable[[Any], Any],
    active: str,
) -> Callable[[Any], str]:
    """Compose an option `format_func` with `tr_text` while keeping values."""

    def _formatted(opt: Any) -> str:
        raw_disp = base_fmt(opt)
        return tr_text(str(raw_disp), active)

    return _formatted


def _localize_str_kwarg(
    kwargs: dict[str, Any],
    key_name: str,
    active: str,
) -> None:
    """Translate `kwargs[key_name]` in place if it is a non-empty string."""
    val = kwargs.get(key_name)
    if isinstance(val, str) and val:
        kwargs[key_name] = tr_text(val, active)


def _localize_first_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    kw_name: str,
    active: str,
    use_html: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Translate the primary text/label argument in `args[0]` or `kwargs`."""
    fn = tr_html_fragment if use_html else tr_text
    if args:
        first = args[0]
        if isinstance(first, str) and first:
            args = (fn(first, active), *args[1:])
    elif isinstance(kwargs.get(kw_name), str) and kwargs[kw_name]:
        kwargs = {**kwargs, kw_name: fn(kwargs[kw_name], active)}
    return args, kwargs


def _localize_column_config(
    data: Any,
    raw_cfg: Mapping[str, Any] | None,
    active: str,
) -> dict[str, Any] | None:
    """Non-destructively localize `st.dataframe` / `st.data_editor` headers."""
    col_cfg: dict[str, Any] = dict(raw_cfg) if raw_cfg else {}
    for col_k, cfg_v in list(col_cfg.items()):
        if isinstance(cfg_v, str) and cfg_v:
            col_cfg[col_k] = tr_text(cfg_v, active)
        elif isinstance(cfg_v, dict):
            upd = dict(cfg_v)
            if isinstance(upd.get("label"), str) and upd["label"]:
                upd["label"] = tr_text(upd["label"], active)
            if isinstance(upd.get("help"), str) and upd["help"]:
                upd["help"] = tr_text(upd["help"], active)
            type_cfg = upd.get("type_config")
            if (
                isinstance(type_cfg, dict)
                and type_cfg.get("type") == "selectbox"
            ):
                # Streamlit separates option labels from stored values.
                # Keep clinical editor selections language-independent.
                options = type_cfg.get("options")
                if isinstance(options, list):
                    displayed = []
                    for option in options:
                        item = (
                            dict(option)
                            if isinstance(option, dict)
                            else {"value": option, "label": str(option)}
                        )
                        item["label"] = tr_text(str(item["label"]), active)
                        displayed.append(item)
                    upd["type_config"] = {**type_cfg, "options": displayed}
            col_cfg[col_k] = upd
    cols = getattr(data, "columns", None)
    if cols is not None:
        try:
            for col in cols:
                col_s = str(col)
                if col_s not in col_cfg:
                    loc_s = tr_text(col_s, active)
                    if loc_s != col_s:
                        col_cfg[col_s] = loc_s
        except TypeError:
            pass
    return col_cfg if col_cfg else None


def _refresh_option_widget_language(
    args: tuple[Any, ...], kwargs: dict[str, Any], active: str
) -> None:
    """Resend the canonical selection when its displayed language changes."""
    key = args[4] if len(args) > 4 else kwargs.get("key")
    if key is None or key in _LANG_SWITCHER_KEYS:
        return
    state = st.session_state
    registry = state.setdefault("_i18n_option_languages", {})
    previous = registry.get(key)
    if previous is not None and previous != active and key in state:
        # Streamlit keeps keyed widget identity across format_func changes.
        # Mark the existing value as set so the frontend receives its new
        # formatted label, including on a switch back to English.
        state[key] = state[key]
    registry[key] = active


def _make_dg_wrapper(
    method_name: str,
    orig_fn: Callable[..., Any],
) -> Callable[..., Any]:
    """Create a `DeltaGenerator` method wrapper with `O(1)` EN passthrough."""

    @wraps(orig_fn)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        active = get_ui_lang()
        if method_name in ("selectbox", "multiselect"):
            _refresh_option_widget_language(args, kwargs, active)
        if active == DEFAULT_UI_LANG:
            return orig_fn(self, *args, **kwargs)

        loc_kwargs = dict(kwargs)
        loc_args = args

        if method_name in ("markdown", "caption"):
            unsafe_html = bool(
                loc_kwargs.get(
                    "unsafe_allow_html",
                    loc_args[1] if len(loc_args) > 1 else False,
                )
            )
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "body", active, use_html=unsafe_html
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
        elif method_name == "html":
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "body", active, use_html=True
            )
        elif method_name in ("info", "warning", "error", "success"):
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "body", active
            )
            _localize_str_kwarg(loc_kwargs, "title", active)
        elif method_name in ("header", "subheader", "title"):
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "body", active
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
        elif method_name in ("expander", "popover"):
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "label", active
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
        elif method_name == "spinner":
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "text", active
            )
        elif method_name == "tabs":
            if loc_args and hasattr(loc_args[0], "__iter__"):
                seq = [
                    tr_text(t, active) if isinstance(t, str) else t
                    for t in loc_args[0]
                ]
                loc_args = (seq, *loc_args[1:])
            elif "tabs" in loc_kwargs and hasattr(
                loc_kwargs["tabs"], "__iter__"
            ):
                loc_kwargs["tabs"] = [
                    tr_text(t, active) if isinstance(t, str) else t
                    for t in loc_kwargs["tabs"]
                ]
            _localize_str_kwarg(loc_kwargs, "default", active)
        elif method_name == "metric":
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "label", active
            )
            if len(loc_args) > 1 and isinstance(loc_args[1], str):
                loc_args = (
                    loc_args[0],
                    tr_text(loc_args[1], active),
                    *loc_args[2:],
                )
            else:
                _localize_str_kwarg(loc_kwargs, "value", active)
            if len(loc_args) > 2 and isinstance(loc_args[2], str):
                loc_args = (
                    loc_args[0],
                    loc_args[1],
                    tr_text(loc_args[2], active),
                    *loc_args[3:],
                )
            else:
                _localize_str_kwarg(loc_kwargs, "delta", active)
            _localize_str_kwarg(loc_kwargs, "help", active)
            _localize_str_kwarg(loc_kwargs, "delta_description", active)
        elif method_name in (
            "selectbox",
            "multiselect",
            "radio",
            "select_slider",
        ):
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "label", active
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
            _localize_str_kwarg(loc_kwargs, "placeholder", active)
            if (
                method_name in ("selectbox", "multiselect")
                and loc_kwargs.get("placeholder") is None
            ):
                loc_kwargs["placeholder"] = tr_text(
                    "Choose options"
                    if method_name == "multiselect"
                    else "Choose an option",
                    active,
                )
            if method_name == "radio" and isinstance(
                loc_kwargs.get("captions"), (list, tuple)
            ):
                loc_kwargs["captions"] = [
                    tr_text(c, active) if isinstance(c, str) else c
                    for c in loc_kwargs["captions"]
                ]
            w_key = loc_args[4] if len(loc_args) > 4 else loc_kwargs.get("key")
            if w_key not in _LANG_SWITCHER_KEYS:
                if len(loc_args) > 3:
                    orig_f = loc_args[3] if callable(loc_args[3]) else str
                    loc_args = (
                        *loc_args[:3],
                        _compose_format_func(orig_f, active),
                        *loc_args[4:],
                    )
                else:
                    kw_f = loc_kwargs.get("format_func")
                    orig_f = kw_f if callable(kw_f) else str
                    loc_kwargs["format_func"] = _compose_format_func(
                        orig_f, active
                    )
        elif method_name in ("segmented_control", "pills"):
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "label", active
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
            if loc_kwargs.get("key") not in _LANG_SWITCHER_KEYS:
                kw_f = loc_kwargs.get("format_func")
                orig_f = kw_f if callable(kw_f) else str
                loc_kwargs["format_func"] = _compose_format_func(orig_f, active)
        elif method_name in ("dataframe", "data_editor"):
            data_obj = loc_args[0] if loc_args else loc_kwargs.get("data")
            new_cfg = _localize_column_config(
                data_obj, loc_kwargs.get("column_config"), active
            )
            if new_cfg is not None:
                loc_kwargs["column_config"] = new_cfg
            _localize_str_kwarg(loc_kwargs, "placeholder", active)
        else:
            loc_args, loc_kwargs = _localize_first_arg(
                loc_args, loc_kwargs, "label", active
            )
            _localize_str_kwarg(loc_kwargs, "help", active)
            _localize_str_kwarg(loc_kwargs, "placeholder", active)

        return orig_fn(self, *loc_args, **loc_kwargs)

    return _wrapped


def install_streamlit_i18n_adapter() -> None:
    """Install idempotent `DeltaGenerator` wrappers for full-app UI i18n."""
    target_methods = (
        "markdown",
        "caption",
        "info",
        "warning",
        "error",
        "success",
        "header",
        "subheader",
        "title",
        "expander",
        "popover",
        "tabs",
        "spinner",
        "metric",
        "html",
        "slider",
        "number_input",
        "checkbox",
        "toggle",
        "button",
        "download_button",
        "link_button",
        "text_input",
        "text_area",
        "file_uploader",
        "selectbox",
        "multiselect",
        "radio",
        "segmented_control",
        "pills",
        "select_slider",
        "dataframe",
        "data_editor",
    )
    orig_registry: dict[str, Callable[..., Any]] | None = getattr(
        DeltaGenerator, _ORIG_DG_METHODS_ATTR, None
    )
    if orig_registry is None:
        orig_registry = {}
        for m_name in target_methods:
            fn = getattr(DeltaGenerator, m_name, None)
            if callable(fn):
                orig_registry[m_name] = fn
        setattr(DeltaGenerator, _ORIG_DG_METHODS_ATTR, orig_registry)

    main_dg = getattr(st, "_main", None)
    for m_name, orig_fn in orig_registry.items():
        wrapped = _make_dg_wrapper(m_name, orig_fn)
        setattr(DeltaGenerator, m_name, wrapped)
        if main_dg is not None and hasattr(st, m_name):
            cur_st_fn = getattr(st, m_name)
            if getattr(cur_st_fn, "__self__", None) is main_dg:
                setattr(st, m_name, getattr(main_dg, m_name))


def render_ui_lang_switcher(location: str = "top") -> str:
    """Render a synced 1-click `EN · DE · 中文` UI language switcher.

    Args:
        location: Either `'top'` (compact Upload / Hero header bar) or
            `'sidebar'` (Left Sidebar accessibility & language footer).

    Returns:
        Active normalized language code (`'en'`, `'de'`, or `'zh'`).
    """
    cur_lang = get_ui_lang()
    is_sidebar = location == "sidebar"
    widget_key = KEY_SB_UI_LANG_WIDGET if is_sidebar else KEY_TOP_UI_LANG_WIDGET
    peer_key = KEY_TOP_UI_LANG_WIDGET if is_sidebar else KEY_SB_UI_LANG_WIDGET

    try:
        if (
            widget_key not in st.session_state
            or st.session_state.get(widget_key) not in TIER1_UI_LANGS
        ):
            st.session_state[widget_key] = cur_lang
    except (AttributeError, KeyError, RuntimeError, TypeError):
        pass

    def _on_lang_widget_change() -> None:
        raw_pick = st.session_state.get(widget_key)
        if isinstance(raw_pick, str) and raw_pick in TIER1_UI_LANGS:
            chosen = raw_pick
        else:
            chosen = get_ui_lang()
        st.session_state[KEY_UI_LANG] = chosen
        st.session_state[widget_key] = chosen
        st.session_state[peer_key] = chosen

    label_txt = tr(
        "i18n.switcher_label",
        default=":material/translate: Language",
        lang=cur_lang,
    )
    help_txt = tr(
        "i18n.switcher_help",
        default=(
            "100% offline UI & summary report language switch (English, "
            "Deutsch, 简体中文). Preserves all cached DSP results and "
            "cross-language Session Snapshot compatibility."
        ),
        lang=cur_lang,
    )

    if hasattr(st, "segmented_control"):
        picked_val = st.segmented_control(
            label_txt,
            options=list(TIER1_UI_LANGS),
            key=widget_key,
            format_func=format_ui_lang_pill,
            label_visibility="visible" if is_sidebar else "collapsed",
            on_change=_on_lang_widget_change,
            help=help_txt,
        )
    else:
        idx_cur = (
            list(TIER1_UI_LANGS).index(cur_lang)
            if cur_lang in TIER1_UI_LANGS
            else 0
        )
        picked_val = st.radio(
            label_txt,
            options=list(TIER1_UI_LANGS),
            index=idx_cur,
            horizontal=True,
            key=widget_key,
            format_func=format_ui_lang_pill,
            label_visibility="visible" if is_sidebar else "collapsed",
            on_change=_on_lang_widget_change,
            help=help_txt,
        )

    if isinstance(picked_val, str) and picked_val in TIER1_UI_LANGS:
        if picked_val != cur_lang:
            return set_ui_lang(picked_val)
        return picked_val
    return cur_lang


install_streamlit_i18n_adapter()
