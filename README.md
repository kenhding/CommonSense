# CommonSense

An intuitive clinical visualization, signal processing, and longitudinal analytics platform for Deep Brain Stimulation (DBS) records exported from Medtronic Percept™ PC/RC devices. Designed for movement disorders clinicians, DBS programmers, and translational neuroscientists to inspect chronic LFP timelines, Adaptive DBS (aDBS) dual-threshold residency, 250 Hz streaming signals, artifact subtraction (`PATS` cardiac + `PARRM` stimulation), and 3D directional contact selection (`MCR`).

---

## Live Online Demo & Documentation

- **Interactive Web Demo:** [**https://percept-dbs-json.streamlit.app/**](https://percept-dbs-json.streamlit.app/)
- **User Manual & Technical Docs (`docs/`):**
    - [Overview & Quick Start](docs/index.md)
    - [Installation & First-Time Launch](docs/getting-started/installation.md)
    - [3-Visit Demo Dataset Tour](docs/getting-started/demo-tour.md)
    - [User Manual](docs/clinical-manual/workspace-and-upload.md) ([Chronic LFP & aDBS](docs/clinical-manual/chronic-lfp-and-adbs.md) · [250 Hz Streaming & Denoising](docs/clinical-manual/streaming-and-titration.md) · [Directional MCR & Impedance](docs/clinical-manual/directional-mcr-and-impedance.md) · [Reports & Accessibility](docs/clinical-manual/reports-and-accessibility.md))
    - [FAQ & Design Rationale](docs/faq.md)
    - [Signal Physics, Algorithms & Benchmarks](docs/technical/methods-and-validation.md) · [Architecture & Diagnostics](docs/technical/architecture-and-ui.md) · [Python Toolbox & Agent SDK](docs/technical/python-toolbox-and-api.md) · [API Reference](docs/api/index.md)

To build or preview the Read the Docs site locally (`MkDocs Material`):
```bash
pip install -r docs/requirements.txt
mkdocs serve -a 127.0.0.1:8008
```

---

## Offline Standalone Downloads

Pre-compiled offline executables for Windows, macOS, and Linux can be downloaded directly from the [**GitHub Releases Page**](https://github.com/kenhding/CommonSense/releases):

- **Windows:** `Setup_CommonSense_v1.0.0.exe` (Installer Wizard) or `dbs-json-windows-amd64.zip` (Standalone EXE)
- **macOS:** `Setup_CommonSense_macos_arm64.dmg` (Disk Image)
- **Linux:** `Setup_CommonSense_ubuntu_amd64.deb` (Debian/Ubuntu Package) or `dbs-json-linux-x86_64.tar.gz`

---

## First-Time Launch & Security Guidance

### Windows Users
On first launch, Windows SmartScreen may display an *"Unknown Publisher"* security prompt:
1. Click **More Info**.
2. Click **Run Anyway**.

### macOS Users
On first launch, Apple Gatekeeper may block opening unsigned web downloads:
1. **Right-Click** (or `Control` + Click) on `CommonSense` -> Select **Open**.
2. Click **Open** in the confirmation dialog.

*Alternatively, remove the web quarantine attribute via Mac Terminal:*
```bash
xattr -d com.apple.quarantine ./CommonSense
```

---

## Offline Application & GDPR Compliance

The CommonSense offline standalone application is 100% GDPR compliant. All data processing occurs locally on your machine—no patient information or recording data ever leaves your device or transfers to remote cloud servers.

---

## 4-Layer Modular Software Architecture

```text
CommonSense/
├── main.py               # Streamlit application entry point
├── entrypoint.py         # Standalone offline launcher & automatic local server port binder
├── controller.py         # Layer 4: Clinical workflow routing, presets & cache orchestration
├── model.py              # Layer 2: Multi-JSON merge, state hydration & metadata extraction
├── processor.py          # Unified DataProcessor facade composing Layer 1 DSP engines
├── view.py               # Unified DataView facade composing Layer 3 UI views
├── core/                 # Shared Application Infrastructure & Domain Catalogs
│   ├── config.py         # Medtronic Percept lead catalog (B33005/B33015/3389/3387/3391) & DSP defaults
│   ├── asset_loader.py   # Mtime-cached loader & renderer for CSS, JS, SVG & HTML templates
│   ├── session_store.py  # Typed session-state dataclasses & zero-copy signal buffers
│   └── report_exporter.py # Snapshot JSON, structured EMR note & template-driven HTML report exporter
├── dsp/                  # Layer 1: Pure Mathematical & Signal Processing Engines (0 UI imports)
│   ├── primitives.py     # Zero-phase SOS filters, bounded caches & snapshot codecs
│   ├── timeline.py       # Chronic LFP timeline, circadian grids & aDBS residency math
│   ├── streaming.py      # 250 Hz integrity audit, virtual rings, stitching & dose-response
│   ├── pats.py           # PATS probabilistic Kalman-RTS cardiac QRS-T subtraction
│   ├── stim_artifact_remover.py # PARRM period-refined stimulation harmonic subtraction
│   ├── fooof_analyzer.py # SpecParam / FOOOF 1/f parameterization & beta burst engine
│   ├── monopolar_review.py # 3D Euclidean/Strelow/Busch ensemble directional contact ranking
│   ├── time_frequency.py # STFT spectrogram & Morlet CWT scalogram engines
│   ├── pac_cfc.py        # 2D PAC comodulogram & time-resolved cross-frequency coupling
│   └── device_lead.py    # Multi-visit impedance matrices & hardware extraction
├── views/                # Layer 3: Modular Streamlit & Plotly Clinical Views
└── assets/               # Externalized stylesheets, JS comparators, vector icons & 3D lead SVGs
```

---

## Development Setup

### 1. Install Dependencies
```bash
pixi install
```

### 2. Launch Local App
```bash
pixi run app
# or via streamlit:
streamlit run main.py
```

---

## License & Attribution

Developed by **Neural Engineering with Signal Analytics and Artificial Intelligence (NESA-AI)**, Department of Neurology, University Hospital Würzburg.
