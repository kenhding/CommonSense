"""Static asset and HTML template loader for CommonSense.

Provides mtime-invalidated in-memory caching for externalized `.css`, `.js`,
`.svg`, and `.html` templates stored under `assets/`.
"""

import html
import os
import re
import sys
from string import Template

_ASSET_STORE: dict[str, dict] = sys.__dict__.setdefault(
    "_dbs_persistent_asset_store",
    {"assets": {}, "fragments": {}},
)
_ASSET_CACHE: dict[str, str] = _ASSET_STORE["assets"]
_FRAGMENT_CACHE: dict[str, dict[str, str]] = _ASSET_STORE["fragments"]
_FRAGMENT_RE = re.compile(
    r"<!--\s*@fragment\s+([a-zA-Z0-9_]+)\s*-->\s*(.*?)\s*"
    r"<!--\s*@endfragment\s*-->",
    re.DOTALL,
)


def resolve_asset_path(rel_path: str) -> str:
    """Resolve a relative path inside `assets/` across modular/bundled modes."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        candidates.append(os.path.join(meipass, "assets", rel_path))
    candidates.extend(
        [
            os.path.join(here, "assets", rel_path),
            os.path.join(here, "..", "assets", rel_path),
            os.path.join(here, "..", "..", "assets", rel_path),
        ]
    )
    for path in candidates:
        norm_p = os.path.normpath(path)
        if os.path.isfile(norm_p):
            return norm_p
    return os.path.normpath(candidates[0])


def load_asset_text(rel_path: str) -> str:
    """Load a UTF-8 text asset from `assets/<rel_path>` with mtime caching."""
    full_path = resolve_asset_path(rel_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(
            f"Static asset not found: assets/{rel_path} (searched {full_path})"
        )
    mtime = os.path.getmtime(full_path)
    cache_key = f"{full_path}:{mtime}"
    if cache_key in _ASSET_CACHE:
        return _ASSET_CACHE[cache_key]
    with open(full_path, "r", encoding="utf-8") as fh:
        content = fh.read()
    _ASSET_CACHE[cache_key] = content
    return content


def load_css_style_block(rel_path: str) -> str:
    """Load a `.css` asset from `assets/<rel_path>` inside `<style>` tags."""
    css_body = load_asset_text(rel_path).strip()
    return f"\n<style>\n{css_body}\n</style>\n"


def load_js_script_block(
    rel_path: str, verify_dompurify_safe: bool = True
) -> str:
    """Load a `.js` asset wrapped in `<script>...</script>`.

    When `verify_dompurify_safe=True`, enforces that the JS body contains zero
    literal `<` characters so Streamlit's DOMPurify `SAFE_FOR_XML` sanitizer
    never strips `<script>`.
    """
    js_body = load_asset_text(rel_path).strip()
    if verify_dompurify_safe and "<" in js_body:
        raise ValueError(
            f"JS asset assets/{rel_path} must not contain '<' so DOMPurify "
            "SAFE_FOR_XML never strips <script>"
        )
    return f"\n<script>\n{js_body}\n</script>\n"


def load_html_fragments(rel_path: str) -> dict[str, str]:
    """Parse named `@fragment ... @endfragment` HTML component blocks."""
    full_path = resolve_asset_path(rel_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(
            f"HTML fragment asset not found: assets/{rel_path} "
            f"(searched {full_path})"
        )
    mtime = os.path.getmtime(full_path)
    cache_key = f"{full_path}:{mtime}"
    if cache_key in _FRAGMENT_CACHE:
        return _FRAGMENT_CACHE[cache_key]
    raw_text = load_asset_text(rel_path)
    parsed = {
        match.group(1): match.group(2).strip()
        for match in _FRAGMENT_RE.finditer(raw_text)
    }
    _FRAGMENT_CACHE[cache_key] = parsed
    return parsed


def render_html_template(template_str: str, **context: str) -> str:
    """Substitute `$var` placeholders in an externalized HTML template."""
    return Template(template_str).safe_substitute(context)


def render_loading_banner_html(message: str) -> str:
    """Render `assets/templates/loading_banner.html` with escaped text."""
    template = load_asset_text("templates/loading_banner.html").strip()
    return template.format(message=html.escape(str(message)))


def render_error_boundary_card_html(
    title: str,
    body_message: str,
    report_id: str,
    scope_badge: str = "Isolated Panel",
    privacy_note: str = (
        "Diagnostic reports transmit anonymized application script "
        "diagnostics only — zero patient names, IDs, dates, filenames, or "
        "neural waveforms are included."
    ),
) -> str:
    """Render `assets/templates/clinical_error_card.html` safely escaped."""
    template = load_asset_text("templates/clinical_error_card.html").strip()
    return render_html_template(
        template,
        title=html.escape(str(title)),
        body_message=html.escape(str(body_message)),
        report_id=html.escape(str(report_id)),
        scope_badge=html.escape(str(scope_badge)),
        privacy_note=html.escape(str(privacy_note)),
    )
