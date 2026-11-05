"""Inventory offline UI strings and reject new untranslated literal UI text.

Scans every application Python module and HTML/SVG/JS asset. The strict gate
covers statically recoverable UI calls; the full inventory also exposes text
produced indirectly by DSP/model code for review. Runtime composition, free
text and third-party widgets require separate integration/browser checks.
"""

from __future__ import annotations

import argparse
import ast
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.i18n import (  # noqa: E402  # pylint: disable=wrong-import-position
    ALLOWED_CATALOG_SECTIONS,
    TRANSLATION_CATALOG_SECTIONS,
    load_locale_catalog,
    tr_text,
    validate_locale_catalog_schema,
)

UI_CALLS = frozenset(
    {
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
        "button",
        "download_button",
        "link_button",
        "checkbox",
        "toggle",
        "slider",
        "number_input",
        "text_input",
        "text_area",
        "selectbox",
        "multiselect",
        "radio",
        "pills",
        "segmented_control",
        "select_slider",
        "file_uploader",
        "display_loading_banner",
        "display_data_selection",
        "tr_text",
    }
)
TEXT_KWARGS = frozenset(
    {
        "label",
        "body",
        "help",
        "placeholder",
        "options",
        "captions",
        "delta_description",
    }
)
_PLACEHOLDER_INDEX_RE = re.compile(r"\{(\d+)\}")


def _concat_template_lists(left_items, right_items):
    """Concatenate AST string templates while re-indexing `{n}` placeholders."""
    if not left_items or not right_items:
        return [*left_items, *right_items]
    combined = []
    for left_s in left_items:
        max_idx = max(
            (int(m.group(1)) for m in _PLACEHOLDER_INDEX_RE.finditer(left_s)),
            default=-1,
        )
        for right_s in right_items:
            shifted = _PLACEHOLDER_INDEX_RE.sub(
                lambda m, off=max_idx + 1: (
                    "{" + str(int(m.group(1)) + off) + "}"
                ),
                right_s,
            )
            combined.append(left_s + shifted)
    return combined


def templates(node):
    """Recover string templates without evaluating application code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.JoinedStr):
        parts, index = [], 0
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            else:
                parts.append("{" + str(index) + "}")
                index += 1
        yield "".join(parts)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for child in node.elts:
            yield from templates(child)
    elif isinstance(node, ast.IfExp):
        yield from templates(node.body)
        yield from templates(node.orelse)
    elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        yield from templates(node.elt)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        yield from _concat_template_lists(
            list(templates(node.left)),
            list(templates(node.right)),
        )


class VisibleHTML(HTMLParser):
    """Collect text and tooltips, excluding scripts and styles."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.texts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1
        if not self.hidden:
            self.texts.extend(
                v
                for k, v in attrs
                if k in ("title", "data-tip", "aria-label") and v
            )

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.texts.append(data.strip())


def source_files():
    """List modular runtime sources, excluding generated deployment copies."""
    return sorted(
        list(ROOT.glob("*.py"))
        + [
            p
            for name in ("core", "dsp", "views")
            for p in (ROOT / name).glob("*.py")
        ]
        + [
            p
            for p in (ROOT / "assets").rglob("*")
            if p.suffix in (".html", ".svg", ".js")
        ]
    )


def inventory():
    """Return every recovered source string with its UI-sink classification."""
    records = []
    for path in source_files():
        relative = str(path.relative_to(ROOT))
        source = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            tree = ast.parse(source)
            parents = {
                child: node
                for node in ast.walk(tree)
                for child in ast.iter_child_nodes(node)
            }
            direct = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else getattr(node.func, "id", "")
                )
                if name not in UI_CALLS:
                    continue
                selected = list(node.args[:1]) + [
                    kw.value for kw in node.keywords if kw.arg in TEXT_KWARGS
                ]
                if name in ("selectbox", "multiselect", "radio", "tabs"):
                    selected += list(node.args[1:2])
                for arg in selected:
                    for text in templates(arg):
                        direct.add(text)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Constant, ast.JoinedStr)):
                    continue
                if isinstance(
                    parents.get(node),
                    (ast.JoinedStr, ast.FormattedValue, ast.Expr),
                ):
                    continue
                for text in templates(node):
                    if text.strip():
                        records.append(
                            {
                                "file": relative,
                                "line": node.lineno,
                                "text": text,
                                "direct_ui": text in direct,
                            }
                        )
                if isinstance(node, ast.JoinedStr):
                    continue
            # UI string expression statements are not docstrings.
            existing = {
                record["text"]
                for record in records
                if record["file"] == relative
            }
            for text in direct - existing:
                records.append(
                    {
                        "file": relative,
                        "line": 0,
                        "text": text,
                        "direct_ui": True,
                    }
                )
        elif path.suffix in (".html", ".svg"):
            parser = VisibleHTML()
            parser.feed(source)
            records.extend(
                {"file": relative, "line": 0, "text": text, "direct_ui": True}
                for text in parser.texts
            )
        else:
            # Workbench strings are supplied through scene.i18n. Inventory
            # literal fallbacks as a check against that Python-side catalog.
            for match in re.finditer(
                r'i18n\.[a-z_]+\s*\|\|\s*"([^"\n]+)"', source
            ):
                records.append(
                    {
                        "file": relative,
                        "line": source[: match.start()].count("\n") + 1,
                        "text": match[1],
                        "direct_ui": True,
                    }
                )
    return records


def audit():
    """Classify catalog coverage; exemptions are explicit and reviewable."""
    catalog = load_locale_catalog("en")
    known = (
        set(catalog["phrases"])
        | set(catalog["patterns"])
        | set(catalog["strings"].values())
    )
    exemptions_path = ROOT / "tools/localization_exemptions.json"
    exemptions = (
        json.loads(exemptions_path.read_text())
        if exemptions_path.exists()
        else {}
    )
    result = []
    for record in inventory():
        texts = [record["text"]]
        if re.search(r"</?(?:div|span|style|script|h[1-6])\b", record["text"]):
            html = VisibleHTML()
            html.feed(record["text"])
            texts = html.texts or [""]
        for text in texts:
            result.append(classify({**record, "text": text}, known, exemptions))
    return result


def _normalize_template_vars(text: str) -> str:
    """Normalize `$var` and `${var}` placeholders to `{0}`, `{1}` indices."""
    idx = 0

    def _repl(match: re.Match[str]) -> str:
        del match
        nonlocal idx
        out = f"{{{idx}}}"
        idx += 1
        return out

    return re.sub(r"\$\{[a-zA-Z0-9_]+\}|\$[a-zA-Z0-9_]+", _repl, text)


def classify(record, known, exemptions):
    """Classify individual visible fragments; do not count markup as prose."""
    text = record["text"].strip()
    norm_text = _normalize_template_vars(text)
    linguistic = re.sub(r"\{[^{}]*\}|:material/[a-z_]+:", "", norm_text)
    if not re.search(r"[A-Za-z]", linguistic):
        status = "nonlinguistic"
    elif re.fullmatch(
        r"(?:[12][ABC]){1,2}|[\d.]+ mm|z_CoG [\d.]+ mm|\{\d+\} mA"
        r"|\d+h:|LZC \{\d+\} · χ=\{\d+\}",
        norm_text,
    ):
        status = "contact_or_unit"
    elif (
        text in known
        or norm_text in known
        or all(tr_text(text, lang) != text for lang in ("zh", "de"))
        or all(tr_text(norm_text, lang) != norm_text for lang in ("zh", "de"))
    ):
        status = "catalog"
    elif text in exemptions or norm_text in exemptions:
        status = "reviewed_exemption"
    elif record["direct_ui"]:
        status = "missing"
    else:
        status = "indirect_source"
    return {**record, "status": status}


def validate_locale_catalogs(locales_dir: Path | None = None) -> list[str]:
    """Validate schema sections and key parity across locale JSON files."""
    target_dir = locales_dir or (ROOT / "assets" / "locales")
    errors: list[str] = []
    parsed_by_lang: dict[str, dict] = {}
    json_files = sorted(target_dir.glob("*.json"))
    if not json_files:
        errors.append(f"No locale JSON catalogs found in {target_dir}")
        return errors
    for path in json_files:
        try:
            raw_txt = path.read_text(encoding="utf-8")
            parsed = validate_locale_catalog_schema(raw_txt, str(path.name))
            unknown = sorted(set(parsed) - ALLOWED_CATALOG_SECTIONS)
            if unknown:
                errors.append(f"{path.name}: unsupported section(s) {unknown}")
            parsed_by_lang[path.stem] = parsed
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    if "en" in parsed_by_lang:
        en_obj = parsed_by_lang["en"]
        for lang_code, cat_obj in sorted(parsed_by_lang.items()):
            if lang_code == "en":
                continue
            for sec in TRANSLATION_CATALOG_SECTIONS:
                en_keys = set((en_obj.get(sec) or {}).keys())
                lang_keys = set((cat_obj.get(sec) or {}).keys())
                if en_keys != lang_keys:
                    diff = sorted(en_keys ^ lang_keys)[:5]
                    errors.append(
                        f"{lang_code}.json '{sec}' key mismatch vs en.json: "
                        f"{diff}"
                    )
    return errors


def main(argv: list[str] | None = None) -> int:
    """Run the offline source coverage gate and optionally write its ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--locales-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    schema_errors = validate_locale_catalogs(args.locales_dir)
    for err in schema_errors:
        print(f"SCHEMA ERROR: {err}")
    if schema_errors:
        return 1
    records = audit()
    missing = [record for record in records if record["status"] == "missing"]
    if args.report:
        args.report.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    for record in missing:
        print(f"{record['file']}:{record['line']}: {record['text']!r}")
    print(
        f"Scanned {len(source_files())} runtime source/assets; "
        f"{len(records)} strings; {len(missing)} untranslated "
        "direct UI candidates."
    )
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
