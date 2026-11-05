# CommonSense Static Assets (`assets/`)

Static UI resources bundled into modular local execution, single-file `deployment/dbs-json/` cloud builds, and standalone `PyInstaller` desktop installers via `core/asset_loader.py`:

- `app_icon.png`, `sidebar_logo.svg`, `ico/favicon.svg` — Application window icon, sidebar wordmark, and browser/report vector favicon.
- `js/` — Client-side JavaScript helpers (`aggrid_natural_sort.js`, `impedance_workbench.js`, `mcr_workbench.js`, `overflow_tooltip_and_tabs.js`, `widget_i18n.js`).
- `leads/` — Declarative vector lead templates (`lead_1_3_3_1_directional.svg`, `lead_4_ring_omni.svg`) bound at runtime to contact rankings and impedance readings.
- `locales/` — Offline clinical localization catalogs (`en.json`, `de.json`, `zh.json`).
- `styles/` — Streamlit clinical UI theme (`clinical_theme.css`) and interactive lead workbench styles (`mcr_workbench.css`).
- `templates/` — Standalone HTML clinical report (`clinical_report.html`, `clinical_report.css`, `clinical_report_fragments.html`), loading banner, and Zero-PHI error boundary card.
