"""Keep all localized manuals aligned with the app release version."""

import ast
from pathlib import Path
import re
from typing import Any

_ELLIPSIS_SPAN_RE = re.compile(
    r'(<span class="md-ellipsis">)(.*?)(</span>)', re.DOTALL
)
_TAG_OR_UNDERSCORE_RE = re.compile(r"(<[^>]+>)|_")


def on_config(config: Any) -> Any:
    """Read the literal release version without importing the Streamlit app."""
    source = Path(__file__).resolve().parents[1] / "core" / "config.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "APP_RELEASE_VERSION"
        ):
            version = ast.literal_eval(node.value)
            if not isinstance(version, str) or not version:
                raise ValueError(
                    "APP_RELEASE_VERSION must be a nonempty string"
                )
            config["extra"]["app_version"] = version
            config["copyright"] = f"CommonSense v{version}"
            return config
    raise ValueError("APP_RELEASE_VERSION is missing from core/config.py")


def on_page_markdown(markdown: str, *, config: Any, **_kwargs: Any) -> str:
    """Expand the release marker in each language's manual."""
    return markdown.replace("{{ app_version }}", config["extra"]["app_version"])


def _inject_wbr(match: re.Match[str]) -> str:
    """Insert `<wbr>` after text underscores inside `.md-ellipsis` spans."""
    inner = _TAG_OR_UNDERSCORE_RE.sub(
        lambda tok: tok.group(1) or "_<wbr>", match.group(2)
    )
    return f"{match.group(1)}{inner}{match.group(3)}"


def on_post_page(output: str, **_kwargs: Any) -> str:
    """Allow underscore line breaks inside sidebar `.md-ellipsis` spans."""
    return _ELLIPSIS_SPAN_RE.sub(_inject_wbr, output)
