# Software-Architektur & Zero-PHI-Diagnostik

CommonSense ist als **modulare 4-Schichten-Python-Anwendung** aufgebaut, die sich deterministisch sowohl in ein Einzeldatei-Cloud-Bundle (`deployment/dbs-json/main.py`) als auch in plattformübergreifende lokale Offline-Installer (`PyInstaller`) kompilieren lässt.

---

## 1. Modulare 4-Schichten-Architektur

```mermaid
flowchart TD
    UI["Schicht 3: Klinische Ansichten (view.py + views/*.py)<br/>Streamlit- & Plotly-Grafiken, AgGrid-Tabellen, SVG-Elektrodenkarten"]
    CTRL["Schicht 4: Workflow-Controller (controller.py)<br/>Preset-Routing, Session-State-Synchronisation & Cache-Steuerung"]
    MODEL["Schicht 2: Domänen-Datenmodell (model.py + core/*)<br/>Multi-JSON-Merge, Zustandswiederherstellung, Snapshots & Export"]
    DSP["Schicht 1: Reine Signalverarbeitung (processor.py + dsp/*.py)<br/>Keine Streamlit-/UI-Importe — NumPy, SciPy, PyWavelets, FOOOF"]

    CTRL --> UI
    CTRL --> MODEL
    MODEL --> DSP
    UI -.->|Schreibgeschützte Plot-Daten| MODEL
```

| Architekturschicht | Quellmodule | Schnittstellenvertrag |
|---|---|---|
| **Schicht 1 — Reine DSP-Engines** | `dsp/*.py`, `processor.py` | **Keinerlei `streamlit`- oder UI-Importe.** Verarbeitet typisierte NumPy-Arrays / Python-Dicts und liefert reine mathematische Datenstrukturen für Headless-Tests und Kohorten-Benchmarks. |
| **Schicht 2 — Domänenmodell & Kern** | `model.py`, `core/config.py`, `core/session_store.py`, `core/report_exporter.py` | Verantwortlich für chronologischen Multi-JSON-Merge, Elektrodengeometrie-Kataloge, kompakte `float64`-Signalpuffer, `.json`-Snapshot-Serialisierung sowie eigenständigen `.html`- und Parameter-Export. |
| **Schicht 3 — Klinische Ansichten** | `view.py`, `views/*.py`, `assets/*` | Rendert interaktive Plotly-Grafiken, AgGrid-Tabellen sowie ausgelagerte CSS-/JS-/SVG-Vorlagen (`core/asset_loader.py`). |
| **Schicht 4 — Controller & Einstieg** | `controller.py`, `main.py`, `entrypoint.py` | Koordiniert Fokus-/Stapel-Navigation, Cache-Invalidierung per Datensatz-Fingerprint und modulscharfe Zero-PHI-Fehlergrenzen. |
| **Headless-Python-Toolbox & Agenten-SDK** | `commonsense_dbs/__init__.py`, `engine.py`, `tools_api.py` | **Keinerlei UI-Importe (`streamlit`, `plotly`, `st_aggrid` nicht geladen).** Kapselt alle 10 Percept-Modalitäten und DSP-Engines über `PerceptSession` (`32` öffentliche API-Elemente: `27` Instanzmethoden, `3` Loader, `2` Properties) und `ENGINE_TOOL_SCHEMAS` (`22` JSON-Schema-Tools). Siehe [Python-Toolbox & Agenten-SDK](python-toolbox-and-api.md). |

### Einzeldatei-Deployment-Compiler (`tools/build_deployment.py`)
Für das Hosting auf Streamlit Community Cloud (`deployment/dbs-json/main.py`) fügt `tools/build_deployment.py` den modularen Quellbaum topologisch mit AST-Verifikation zusammen und synchronisiert statische `assets/`- sowie `demo_data/`-Verzeichnisse:

```bash
pixi run python tools/build_deployment.py
```

---

## 2. Zero-PHI-Flight-Recorder & Institutioneller Webhook-Betrieb

`core/diagnostics.py` stellt ein strikt optionales, datenschutzkonformes Absturzdiagnosesystem (`FlightRecorder` + `scrub_zero_phi_text`) bereit:

- **Deterministisch entfernte Datenfelder:** Patientennamen, IDs, Geburtsdaten, IPG-Seriennummern, klinische Freitextnotizen, ISO-/europäische/US-Kalenderdaten, Dateinamen, E-Mail-Adressen sowie Benutzerpfade des Betriebssystems (`<USER_HOME>/<name>/...`, `C:\Users\<name>\...`).
- **Beibehaltene technische Metadaten:** Ausnahmeklasse, zeilengenauer Modul-Stacktrace, anonymes Array-Shape-/Dtype-Gerüst (`tools/reproduce_from_issue.py`) und CommonSense-Programmversion.

### Optionales internes Bug-Report-Relay (für Klinik-IT / Forschungslabore)
Forschungsgruppen oder Klinik-IT-Abteilungen mit eigener interner Instanz können ärztlich freigegebene Zero-PHI-Fehlerberichte optional über ein schlankes HTTPS-Relay an ein internes GitHub-Repository weiterleiten:

1. Stellen Sie einen minimalen HTTPS-POST-Endpunkt bereit, der `{ "title": "...", "body": "...", "labels": ["zero-phi-report"] }` entgegennimmt und mit einem fein abgestuften Repository-Token (nur `Issues: Read & Write`) an die GitHub-Issues-REST-API weiterleitet.
2. Hinterlegen Sie die Endpunkt-URL per Umgebungsvariable oder in `.streamlit/secrets.toml`:
   ```toml
   BUG_REPORT_WEBHOOK_URL = "https://bugs.example.org/zero-phi-webhook"
   ```
3. Ist keine Webhook-URL konfiguriert, bietet CommonSense lokal **Per E-Mail-Programm melden** (`mailto:`), **Diagnosedatei herunterladen (`.json`)** sowie **Anonymisierte Diagnosedaten einsehen** ganz ohne ausgehende Netzwerkverbindungen.

---

## 3. Pflege der Offline-Lokalisierung

Die englischen Referenztexte sowie die deutschen und chinesischen Kataloge liegen unter `assets/locales/`. Beim Bearbeiten der Übersetzungen bleiben Schlüssel, nummerierte Platzhalter, LaTeX-Ausdrücke und Plotly-Formatangaben unverändert. `core/i18n.py` verarbeitet Texte, dynamische Vorlagen und Diagrammbeschriftungen. Die Ansichtsschicht formatiert Tabellenzellen und Auswahlbezeichnungen im klinischen Editor, ohne gespeicherte Werte zu verändern. `assets/js/widget_i18n.js` übersetzt integrierte Dropdown-Beschriftungen.

Im Hauptverzeichnis des Repositorys ausführen:

```bash
pixi run python tools/audit_localization.py
pixi run python -m unittest unit_tests/test_i18n_offline_localization.py
pixi run python tools/build_deployment.py
pixi run python tools/build_deployment.py --check
```

Die Prüfung durchsucht Python-Quellen und HTML-/SVG-/JS-Ressourcen nach fehlenden Übersetzungen statisch erfassbarer Oberflächentexte. Mit `--report /tmp/localization-audit.json` lässt sich das vollständige Inventar exportieren. Bewusste Ausnahmen sind in `tools/localization_exemptions.json` dokumentiert. Die Quelltextprüfung ersetzt keine Browserprüfung zusammengesetzter Beschriftungen, externer Widgets und des Sprachwechsels. Nach Katalogänderungen die Anwendung neu starten, um den Übersetzungscache zu leeren.
