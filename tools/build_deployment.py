#!/usr/bin/env python3
"""
Deterministic Deployment Bundler for CommonSense (Medtronic Percept DBS).

Assembles `deployment/dbs-json/main.py` from the 4-layer modular architecture:
  - `core/*` (`config.py`, `diagnostics.py`, `i18n.py`, `plot_style.py`,
    `asset_loader.py`, `session_store.py`, `report_exporter.py`)
  - `dsp/*` (Layer 1 — Pure Mathematical & DSP Layer)
  - `processor.py`, `model.py`, `views/*`, `view.py`, `controller.py`, `main.py`

Also syncs companion packages (`core/`, `dsp/`, `views/`), static `assets/`,
`demo_data/`, and `.streamlit/config.toml` into `deployment/dbs-json/`,
validates AST syntax, and enforces that `if __name__ == "__main__":` appears
exactly once.
"""

import argparse
import ast
import os
import re
import shutil
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY_DIR = os.path.join(ROOT_DIR, "deployment", "dbs-json")

BUNDLE_MODULES = [
    "core/config.py",
    "core/asset_loader.py",
    "core/i18n.py",
    "core/plot_style.py",
    "core/session_store.py",
    "core/diagnostics.py",
    "core/report_exporter.py",
    "dsp/primitives.py",
    "dsp/timeline.py",
    "dsp/streaming.py",
    "dsp/fooof_bursts.py",
    "dsp/time_frequency.py",
    "dsp/pac_cfc.py",
    "dsp/monopolar_review.py",
    "dsp/device_lead.py",
    "dsp/__init__.py",
    "views/timeline_view.py",
    "views/streaming_view.py",
    "views/time_frequency_view.py",
    "views/fooof_bursts_view.py",
    "views/pac_cfc_view.py",
    "views/monopolar_review_view.py",
    "views/device_lead_view.py",
    "views/__init__.py",
    "processor.py",
    "model.py",
    "view.py",
    "controller.py",
    "main.py",
]

LEGACY_ROOT_FILES = [
    "asset_loader.py",
    "session_store.py",
    "report_exporter.py",
    "config.py",
]

ROOT_COMPANION_FILES = [
    "entrypoint.py",
    "pyproject.toml",
    "processor.py",
    "model.py",
]

COMPANION_PACKAGES = [
    "commonsense_dbs",
    "core",
    "dsp",
    "views",
]

STANDALONE_DSP_SUBMODULES = {
    "fooof_analyzer",
    "pats",
    "stim_artifact_remover",
}

INTERNAL_IMPORT_RE = re.compile(
    r"^from\s+("
    r"processor|model|view|controller|core\.[a-zA-Z0-9_]+"
    r"|report_exporter|asset_loader|session_store"
    r"|dsp\.(?!pats\b|fooof_analyzer\b|stim_artifact_remover\b)[a-zA-Z0-9_]+"
    r"|views(?:\.[a-zA-Z0-9_]+)?"
    r")\s+import\s+"
)


def strip_internal_imports(
    source: str, keep_module_docstring: bool = False
) -> str:
    """Strip internal module imports and embedded module docstrings."""
    # Convert multi-line or single-line internal `from ... import (...)`
    # statements and middle-of-file module docstrings into comments/blank lines
    # using AST line ranges.
    try:
        tree = ast.parse(source)
        src_lines = source.splitlines()
        for idx, stmt in enumerate(tree.body):
            # Convert middle-of-file module docstring to comments so Streamlit
            # magic never renders it at the top of the page.
            if (
                idx == 0
                and not keep_module_docstring
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                for ln_i in range(stmt.lineno - 1, stmt.end_lineno):
                    src_lines[ln_i] = (
                        f"# {src_lines[ln_i]}"
                        if src_lines[ln_i].strip()
                        else "#"
                    )
            # Strip __future__ imports from concatenated modules so Python
            # bytecode compilation succeeds.
            elif (
                isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"
            ):
                for ln_i in range(stmt.lineno - 1, stmt.end_lineno):
                    src_lines[ln_i] = ""
            # Strip internal ImportFrom statements (including parenthesized).
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                root_mod = stmt.module.split(".", maxsplit=1)[0]
                is_standalone_dsp = stmt.module in (
                    "dsp.pats",
                    "dsp.fooof_analyzer",
                    "dsp.stim_artifact_remover",
                ) or (
                    stmt.module == "dsp"
                    and all(
                        alias.name in STANDALONE_DSP_SUBMODULES
                        for alias in stmt.names
                    )
                )
                is_runtime_config = stmt.module == "core" and all(
                    alias.name == "config" for alias in stmt.names
                )
                if (
                    not is_standalone_dsp
                    and not is_runtime_config
                    and root_mod
                    in {
                        "processor",
                        "model",
                        "view",
                        "controller",
                        "core",
                        "report_exporter",
                        "asset_loader",
                        "session_store",
                        "dsp",
                        "views",
                    }
                ):
                    for ln_i in range(stmt.lineno - 1, stmt.end_lineno):
                        src_lines[ln_i] = ""
        source = "\n".join(src_lines)
    except SyntaxError:
        pass

    lines = []
    for line in source.splitlines():
        if INTERNAL_IMPORT_RE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def _sync_directory(
    src_dir: str,
    dst_dir: str,
    ignore_pycache: bool = True,
    exclude_files: set[str] | None = None,
) -> None:
    if not os.path.isdir(src_dir):
        return
    os.makedirs(dst_dir, exist_ok=True)
    excluded = exclude_files or set()
    src_entries = set(os.listdir(src_dir))
    for stale in os.listdir(dst_dir):
        if stale in excluded or stale not in src_entries:
            stale_path = os.path.join(dst_dir, stale)
            if os.path.isdir(stale_path):
                shutil.rmtree(stale_path)
            else:
                os.remove(stale_path)
    for entry in src_entries:
        if ignore_pycache and entry in ("__pycache__", ".DS_Store"):
            continue
        if entry in excluded:
            continue
        s_path = os.path.join(src_dir, entry)
        d_path = os.path.join(dst_dir, entry)
        if os.path.isdir(s_path):
            _sync_directory(
                s_path,
                d_path,
                ignore_pycache=ignore_pycache,
                exclude_files=excluded,
            )
        elif os.path.isfile(s_path):
            shutil.copy2(s_path, d_path)


def _assemble_and_validate_bundle() -> str:
    main_path = os.path.join(ROOT_DIR, "main.py")
    if not os.path.exists(main_path):
        raise FileNotFoundError(f"Missing required source module: {main_path}")
    with open(main_path, "r", encoding="utf-8") as fh:
        main_raw = fh.read()
    if "\ndef main():" not in main_raw:
        raise RuntimeError("Expected `def main():` inside main.py")
    main_preamble_raw, main_tail_raw = main_raw.split("\ndef main():", 1)
    main_preamble = strip_internal_imports(
        main_preamble_raw, keep_module_docstring=True
    ).strip()
    main_tail = "def main():" + strip_internal_imports(
        main_tail_raw, keep_module_docstring=False
    )

    sections = [f"# === main.py (hot-reload bootstrap) ===\n{main_preamble}\n"]
    for mod_name in BUNDLE_MODULES:
        if mod_name == "main.py":
            sections.append(
                f"# === main.py (entrypoint) ===\n{main_tail.strip()}\n"
            )
            continue
        mod_path = os.path.join(ROOT_DIR, mod_name)
        if not os.path.exists(mod_path):
            raise FileNotFoundError(
                f"Missing required source module: {mod_path}"
            )
        with open(mod_path, "r", encoding="utf-8") as fh:
            raw_src = fh.read()
        cleaned = strip_internal_imports(
            raw_src, keep_module_docstring=False
        ).strip()
        sections.append(f"# === {mod_name} ===\n{cleaned}\n")

    bundle_text = "\n\n".join(sections) + "\n"

    # Guardrail 1: Valid Python AST & Bytecode Compilation
    parsed_bundle = ast.parse(
        bundle_text, filename="deployment/dbs-json/main.py"
    )
    compile(parsed_bundle, filename="deployment/dbs-json/main.py", mode="exec")

    # Guardrail 2: No stray top-level string literals after statement 0
    for stmt in parsed_bundle.body[1:]:
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            raise RuntimeError(
                f"Found bare top-level string literal at line {stmt.lineno} "
                "in bundle; Streamlit magic would render this at page top."
            )

    # Guardrail 3: Single entrypoint check
    entrypoint_count = len(
        re.findall(r'if\s+__name__\s*==\s*["\']__main__["\']\s*:', bundle_text)
    )
    if entrypoint_count != 1:
        raise RuntimeError(
            "Expected exactly 1 `if __name__ == '__main__':` block in bundle, "
            f"found {entrypoint_count}."
        )
    return bundle_text


IGNORED_FS_NAMES = {
    "__pycache__",
    ".DS_Store",
    ".ruff_cache",
    ".mypy_cache",
    ".pytest_cache",
}


def _collect_dir_manifest(
    src_dir: str,
    rel_prefix: str,
    exclude_files: set[str] | None = None,
) -> dict[str, bytes]:
    """Collect expected relative file paths and raw bytes under `src_dir`."""
    manifest: dict[str, bytes] = {}
    if not os.path.isdir(src_dir):
        return manifest
    excluded = exclude_files or set()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_FS_NAMES and d not in excluded
        )
        rel_root = os.path.relpath(root, src_dir)
        for fname in sorted(files):
            if fname in IGNORED_FS_NAMES or fname in excluded:
                continue
            full_src = os.path.join(root, fname)
            if not os.path.isfile(full_src):
                continue
            sub_rel = (
                fname if rel_root == "." else os.path.join(rel_root, fname)
            )
            rel_key = os.path.join(rel_prefix, sub_rel).replace("\\", "/")
            with open(full_src, "rb") as fh:
                manifest[rel_key] = fh.read()
    return manifest


def _build_expected_deployment_manifest(bundle_text: str) -> dict[str, bytes]:
    """Construct the complete expected `rel_path -> bytes` deployment map."""
    expected: dict[str, bytes] = {"main.py": bundle_text.encode("utf-8")}
    for root_file in ROOT_COMPANION_FILES:
        src_file = os.path.join(ROOT_DIR, root_file)
        if os.path.isfile(src_file):
            with open(src_file, "rb") as fh:
                expected[root_file] = fh.read()
    st_cfg_src = os.path.join(ROOT_DIR, ".streamlit", "config.toml")
    if os.path.isfile(st_cfg_src):
        with open(st_cfg_src, "rb") as fh:
            expected[".streamlit/config.toml"] = fh.read()
    for pkg in COMPANION_PACKAGES:
        expected.update(_collect_dir_manifest(os.path.join(ROOT_DIR, pkg), pkg))
    expected.update(
        _collect_dir_manifest(os.path.join(ROOT_DIR, "assets"), "assets")
    )
    expected.update(
        _collect_dir_manifest(
            os.path.join(ROOT_DIR, "demo_data"),
            "demo_data",
            exclude_files={"demo.json"},
        )
    )
    return expected


def _verify_deployment_manifest(
    deploy_dir: str, expected: dict[str, bytes]
) -> None:
    """Verify `deploy_dir` matches `expected` with zero missing/extra files."""
    if not os.path.isdir(deploy_dir):
        raise RuntimeError(f"Deployment directory missing: {deploy_dir}")
    actual_paths: set[str] = set()
    for root, dirs, files in os.walk(deploy_dir):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_FS_NAMES)
        rel_root = os.path.relpath(root, deploy_dir)
        for fname in sorted(files):
            if fname in IGNORED_FS_NAMES:
                continue
            sub_rel = (
                fname if rel_root == "." else os.path.join(rel_root, fname)
            )
            actual_paths.add(sub_rel.replace("\\", "/"))

    expected_paths = set(expected.keys())
    missing = sorted(expected_paths - actual_paths)
    extra = sorted(actual_paths - expected_paths)
    drifted: list[str] = []
    for rel_key in sorted(expected_paths & actual_paths):
        dst_path = os.path.join(deploy_dir, *rel_key.split("/"))
        with open(dst_path, "rb") as fh:
            if fh.read() != expected[rel_key]:
                drifted.append(rel_key)

    if missing or extra or drifted:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        if drifted:
            details.append(f"drifted={drifted}")
        joined = "; ".join(details)
        raise RuntimeError(
            f"Deployment bundle out of sync in {deploy_dir} ({joined}). "
            "Run `python tools/build_deployment.py` to refresh."
        )


def build_deployment_bundle(
    check_only: bool = False, sync_root: bool = True
) -> str:
    """Assemble, validate, and sync the single-file deployment bundle."""
    bundle_text = _assemble_and_validate_bundle()
    expected = _build_expected_deployment_manifest(bundle_text)
    out_main = os.path.join(DEPLOY_DIR, "main.py")

    if check_only:
        _verify_deployment_manifest(DEPLOY_DIR, expected)
        return out_main

    os.makedirs(DEPLOY_DIR, exist_ok=True)
    with open(out_main, "w", encoding="utf-8") as fh:
        fh.write(bundle_text)

    # Remove any legacy root utility copies from deployment directory
    for legacy_file in LEGACY_ROOT_FILES:
        legacy_dst = os.path.join(DEPLOY_DIR, legacy_file)
        if os.path.exists(legacy_dst):
            os.remove(legacy_dst)

    # Sync companion sub-packages (core/, dsp/, views/)
    for pkg in COMPANION_PACKAGES:
        _sync_directory(
            os.path.join(ROOT_DIR, pkg), os.path.join(DEPLOY_DIR, pkg)
        )

    # Sync .streamlit/config.toml if present
    st_cfg_src = os.path.join(ROOT_DIR, ".streamlit", "config.toml")
    if os.path.exists(st_cfg_src):
        st_cfg_dst_dir = os.path.join(DEPLOY_DIR, ".streamlit")
        os.makedirs(st_cfg_dst_dir, exist_ok=True)
        shutil.copy2(st_cfg_src, os.path.join(st_cfg_dst_dir, "config.toml"))

    # Sync static assets and bundled demo sessions
    _sync_directory(
        os.path.join(ROOT_DIR, "assets"), os.path.join(DEPLOY_DIR, "assets")
    )
    _sync_directory(
        os.path.join(ROOT_DIR, "demo_data"),
        os.path.join(DEPLOY_DIR, "demo_data"),
        exclude_files={"demo.json"},
    )

    if sync_root:
        for root_file in ROOT_COMPANION_FILES:
            src_file = os.path.join(ROOT_DIR, root_file)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, os.path.join(DEPLOY_DIR, root_file))

    return out_main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the deployment bundler CLI."""
    parser = argparse.ArgumentParser(
        description="Build or verify the CommonSense deployment bundle."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify bundle syntax and sync status without writing to disk.",
    )
    parser.add_argument(
        "--sync-root",
        action="store_true",
        default=True,
        help="Copy root launcher/manifest files into deployment/dbs-json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the deployment bundler CLI and return an exit status."""
    args = parse_args(argv)
    try:
        target = build_deployment_bundle(
            check_only=args.check, sync_root=args.sync_root
        )
    except (FileNotFoundError, RuntimeError, SyntaxError) as exc:
        print(f"[build_deployment] ERROR: {exc}", file=sys.stderr)
        return 1
    action = "Verified" if args.check else "Built and verified"
    print(f"{action} deployment bundle: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
