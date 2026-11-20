# Installation & First-Time Launch

CommonSense can be used in three ways depending on clinical privacy requirements:

1. **Offline Standalone Desktop App (Recommended for Hospital & Patient Data):** Pre-packaged executable for Windows, macOS, and Linux—no Python installation or internet connection required.
2. **Live Online Browser Demo (Training & Evaluation Only):** Zero-install web preview pre-loaded with the anonymised 3-visit demo suite.
3. **Local Pixi / Python Environment:** Source installation for clinical researchers and biomedical engineers.

---

## 1. Offline Standalone Desktop Application

Download the latest platform package from the [**CommonSense GitHub Releases Page**](https://github.com/kenhding/CommonSense/releases):

| Operating System | Recommended Package | Alternative Portable Archive |
|---|---|---|
| **Windows (64-bit)** | `Setup_CommonSense_v1.0.0.exe` (Installer Wizard) | `dbs-json-windows-amd64.zip` |
| **macOS (Apple Silicon)** | `Setup_CommonSense_macos_arm64.dmg` (Disk Image) | — |
| **Linux (Ubuntu / Debian)** | `Setup_CommonSense_ubuntu_amd64.deb` | `dbs-json-linux-x86_64.tar.gz` |

When launched, CommonSense automatically binds to a free local loopback port (such as `http://127.0.0.1:8501`) and opens your default desktop browser. All patient `.json` files stay strictly on your local machine.

### First-Time OS Security & Certificate Prompts

Hospital workstations verify digital publisher signatures on newly downloaded desktop binaries. Until an institutional code-signing certificate is attached to a release build, Windows and macOS display a one-time security confirmation on first launch (Linux packages do not block execution):

=== "Windows (SmartScreen)"

    When launching `Setup_CommonSense_v1.0.0.exe` or `CommonSense.exe` for the first time, Microsoft Defender SmartScreen may show **"Windows protected your PC — Unknown Publisher"**:

    1. Click **More info** inside the SmartScreen dialog.
    2. Click **Run anyway** (Windows remembers this approval for subsequent launches).

=== "macOS (Gatekeeper)"

    macOS Gatekeeper places a browser quarantine flag (`com.apple.quarantine`) on unsigned `.dmg` / `.app` downloads from GitHub:

    1. Drag **CommonSense** into your `Applications` folder.
    2. In Finder, **Right-click** (or hold `Control` + click) **CommonSense.app** and choose **Open**.
    3. Click **Open** in the confirmation prompt (or approve under **System Settings -> Privacy & Security -> Open Anyway** on macOS Sequoia+).

    If Gatekeeper still blocks execution, clear the download quarantine attribute once in **Terminal**:

    ```bash
    xattr -cr /Applications/CommonSense.app
    ```

=== "Linux (Ubuntu / Debian)"

    Linux does not enforce commercial Gatekeeper/SmartScreen publisher certificates. Install the Debian package via `apt`:

    ```bash
    sudo apt install ./Setup_CommonSense_ubuntu_amd64.deb
    ```

    Or extract the portable archive, ensure execute permission is set, and launch:

    ```bash
    tar -xzf dbs-json-linux-x86_64.tar.gz
    chmod +x ./CommonSense
    ./CommonSense
    ```

---

## 2. Live Online Browser Demo

To explore the user interface and the bundled 3-visit bilateral STN patient dataset immediately from any browser:

- **URL:** [**https://percept-dbs-json.streamlit.app/**](https://percept-dbs-json.streamlit.app/)

!!! warning "Do Not Upload Identifiable Patient Files to Public Cloud Demos"
    Use the public Streamlit Cloud demo exclusively with the built-in **Load Demo Dataset** button or fully anonymised research files. For routine hospital care involving identifiable Percept™ programmer exports, always use the **Offline Standalone Desktop App** or an internal hospital deployment.

---

## 3. Local Source Setup (Pixi / Python 3.11)

For translational researchers extending DSP pipelines or building documentation locally, CommonSense uses [**Pixi**](https://pixi.sh/) for deterministic cross-platform dependency management (`win-64`, `osx-arm64`, `linux-64`).

### Install & Run

```bash
git clone https://github.com/kenhding/CommonSense.git
cd CommonSense
pixi install
pixi run app
```

Or install as a standard editable Python package (`Python 3.11`) with two-tier packaging:

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# Option A: Headless Research Toolbox & Agent SDK only (zero Streamlit/Plotly dependencies)
pip install -e .

# Option B: Full Interactive Clinical Workstation (adds Streamlit, Plotly & AgGrid)
pip install -e ".[ui]"
streamlit run main.py
```

See [**Python Toolbox & Agent SDK (`commonsense_dbs`)**](../technical/python-toolbox-and-api.md) for batch cohort scripts and LLM/MCP tool usage.

### Build Documentation Locally

Documentation dependencies (`mkdocs-material` and `mkdocstrings[python]`) are isolated in `docs/requirements.txt` so the clinical runtime remains lightweight:

```bash
pip install -r docs/requirements.txt
mkdocs serve -a 127.0.0.1:8008
```

---

## Next Step

Take the guided [**3-Visit Demo Dataset Tour**](demo-tour.md) to walk through every clinical workflow in CommonSense in under five minutes.
