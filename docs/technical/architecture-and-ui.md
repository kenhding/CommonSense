# Software Architecture & Zero-PHI Diagnostics

CommonSense is structured as a **4-layer modular Python application** that compiles deterministically into both a single-file cloud bundle (`deployment/dbs-json/main.py`) and cross-platform standalone offline installers (`PyInstaller`).

---

## 1. 4-Layer Modular Architecture

```mermaid
flowchart TD
    UI["Layer 3: Clinical Views (view.py + views/*.py)<br/>Streamlit & Plotly figures, AgGrid tables, SVG lead maps"]
    CTRL["Layer 4: Workflow Controller (controller.py)<br/>Preset routing, session-state sync & cache orchestration"]
    MODEL["Layer 2: Domain Data Model (model.py + core/*)<br/>Multi-JSON merge, state hydration, snapshots & report export"]
    DSP["Layer 1: Pure Signal Processing (processor.py + dsp/*.py)<br/>Zero Streamlit/UI imports — NumPy, SciPy, PyWavelets, FOOOF"]

    CTRL --> UI
    CTRL --> MODEL
    MODEL --> DSP
    UI -.->|Read-only plot payloads| MODEL
```

| Architectural Layer | Source Modules | Boundary Contract |
|---|---|---|
| **Layer 1 — Pure DSP Engines** | `dsp/*.py`, `processor.py` | **Zero `streamlit` or UI imports.** Accepts typed NumPy arrays / Python dicts and returns pure mathematical structures for headless testing and cohort benchmarking. |
| **Layer 2 — Domain Model & Core** | `model.py`, `core/config.py`, `core/session_store.py`, `core/report_exporter.py` | Owns multi-JSON chronological merging, lead geometry catalogs, zero-copy `float64` buffer compaction, `.json` snapshot serialization, and standalone `.html` / parameter export. |
| **Layer 3 — Clinical Views** | `view.py`, `views/*.py`, `assets/*` | Renders interactive Plotly charts, AgGrid tables, and externalized CSS/JS/SVG templates (`core/asset_loader.py`). |
| **Layer 4 — Controller & Entry** | `controller.py`, `main.py`, `entrypoint.py` | Coordinates modality focus/stack navigation, dataset fingerprint invalidation, and panel-level Zero-PHI error boundaries. |
| **Headless Python Toolbox & Agent SDK** | `commonsense_dbs/__init__.py`, `engine.py`, `tools_api.py` | **Zero UI imports (`streamlit`, `plotly`, `st_aggrid` absent).** Wraps all 10 Percept modalities and DSP engines via `PerceptSession` (`32` public members: `27` instance methods, `3` loaders, `2` properties) and `ENGINE_TOOL_SCHEMAS` (`22` JSON-Schema tools). See [Python Toolbox & Agent SDK](python-toolbox-and-api.md). |

### Single-File Deployment Compiler (`tools/build_deployment.py`)
For Streamlit Community Cloud hosting (`deployment/dbs-json/main.py`), `tools/build_deployment.py` topologically stitches the modular source tree via AST verification and syncs static `assets/` and `demo_data/`:

```bash
pixi run python tools/build_deployment.py
```

---

## 2. Zero-PHI Flight-Recorder & Institutional Webhook Setup

`core/diagnostics.py` provides an opt-in, privacy-preserving crash recovery system (`FlightRecorder` + `scrub_zero_phi_text`):

- **Deterministically Scrubbed Fields:** Patient names, IDs, dates of birth, device serial numbers, clinician notes, ISO/European/US calendar dates, file names, email addresses, and OS user home paths (`<USER_HOME>/<name>/...`, `C:\Users\<name>\...`).
- **Retained Diagnostic Metadata:** Exception class, line-mapped module stack trace, anonymous array shape/dtype skeleton (`tools/reproduce_from_issue.py`), and CommonSense version.

### Optional Internal Bug-Report Relay (For Hospital IT / Lab Deployments)
Research groups or hospital IT teams hosting an internal instance can optionally route clinician-approved Zero-PHI bug reports to an internal GitHub repository via a lightweight HTTPS relay:

1. Deploy a minimal HTTPS POST relay that accepts `{ "title": "...", "body": "...", "labels": ["zero-phi-report"] }` and forwards it to the GitHub Issues REST API using a fine-grained repository token (`Issues: Read & Write` only).
2. Configure the endpoint URL via environment variable or `.streamlit/secrets.toml`:
   ```toml
   BUG_REPORT_WEBHOOK_URL = "https://bugs.example.org/zero-phi-webhook"
   ```
3. If no webhook URL is configured, CommonSense provides **Report via Email App** (`mailto:`), **Download Diagnostic (`.json`)**, and **Inspect anonymous diagnostic payload** locally with zero outbound network calls.

---

## 3. Offline Localization Maintenance

The canonical English, German and Simplified Chinese catalogs are in `assets/locales/`. Keep keys, numbered placeholders, LaTeX expressions and Plotly format tokens unchanged when editing translated values. `core/i18n.py` handles text, dynamic templates and chart labels; the view layer formats table cells and clinical editor options without changing their stored values. `assets/js/widget_i18n.js` supplies localized built-in dropdown labels.

From the repository root, run:

```bash
pixi run python tools/audit_localization.py
pixi run python -m unittest unit_tests/test_i18n_offline_localization.py
pixi run python tools/build_deployment.py
pixi run python tools/build_deployment.py --check
```

The audit scans runtime Python and HTML/SVG/JS assets and flags missing translations in statically recoverable UI text. Use `--report /tmp/localization-audit.json` to export the complete inventory. Explicit exceptions are documented in `tools/localization_exemptions.json`. A passing source audit does not replace browser checks of composed labels, third-party widgets or language switching. Restart the app after catalog edits to clear cached translations.
