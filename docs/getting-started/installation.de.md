# Installation & Erster Start

CommonSense kann je nach klinischen Datenschutzanforderungen auf drei Arten genutzt werden:

1. **Lokale Standalone-Desktop-App (Empfohlen für Klinikbetrieb & Patientendaten):** Vorkonfiguriertes Programmpaket für Windows, macOS und Linux – ohne Python-Installation und vollständig ohne Internetverbindung.
2. **Interaktive Online-Browser-Demo (Nur für Schulung & Evaluation):** Direkt im Browser ausführbare Vorschau mit vorinstalliertem anonymisiertem 3-Visiten-Referenzdatensatz.
3. **Lokale Pixi- / Python-Umgebung:** Quellcode-Installation für klinische Forschungsgruppen und biomedizinische Ingenieurinnen und Ingenieure.

---

## 1. Lokale Standalone-Desktop-Anwendung

Laden Sie das passende Installationspaket von der [**CommonSense-GitHub-Releases-Seite**](https://github.com/kenhding/CommonSense/releases) herunter:

| Betriebssystem | Empfohlenes Paket | Alternatives portables Archiv |
|---|---|---|
| **Windows (64-Bit)** | `Setup_CommonSense_v1.0.0.exe` (Installationsassistent) | `dbs-json-windows-amd64.zip` |
| **macOS (Apple Silicon)** | `Setup_CommonSense_macos_arm64.dmg` (Disk-Image) | — |
| **Linux (Ubuntu / Debian)** | `Setup_CommonSense_ubuntu_amd64.deb` | `dbs-json-linux-x86_64.tar.gz` |

Nach dem Start bindet sich CommonSense automatisch an einen freien lokalen Loopback-Port (z. B. `http://127.0.0.1:8501`) und öffnet Ihren Standardbrowser. Sämtliche `.json`-Patientendateien verbleiben ausschließlich auf Ihrem lokalen Arbeitsplatzrechner.

### Hinweise des Betriebssystems beim ersten Programmstart

Klinik-Arbeitsplatzrechner prüfen digitale Herausgeberzertifikate bei neu heruntergeladenen ausführbaren Programmen. Solange noch kein kommerzielles Code-Signing-Zertifikat hinterlegt ist, zeigen Windows und macOS beim allerersten Start einen einmaligen Sicherheitshinweis an (unter Linux erfolgt keine Ausführungssperre):

=== "Windows (SmartScreen)"

    Beim erstmaligen Ausführen von `Setup_CommonSense_v1.0.0.exe` oder `CommonSense.exe` zeigt Microsoft Defender SmartScreen unter Umständen die Meldung **„Der PC wurde durch Windows geschützt – Unbekannter Herausgeber“** (*Windows protected your PC — Unknown Publisher*):

    1. Klicken Sie im SmartScreen-Dialog auf **Weitere Informationen** (*More info*).
    2. Klicken Sie auf **Trotzdem ausführen** (*Run anyway*) – Windows speichert diese Freigabe für alle künftigen Starts.

=== "macOS (Gatekeeper)"

    macOS Gatekeeper versieht unsignierte `.dmg`- / `.app`-Downloads aus dem Browser automatisch mit einem Quarantäne-Attribut (`com.apple.quarantine`):

    1. Ziehen Sie **CommonSense** in Ihren Ordner `Programme` (`Applications`).
    2. Klicken Sie im Finder mit **Rechtsklick** (oder `Control` + Klick) auf **CommonSense.app** und wählen Sie **Öffnen**.
    3. Bestätigen Sie den Dialog mit **Öffnen** (bzw. unter macOS Sequoia+ über **Systemeinstellungen -> Datenschutz & Sicherheit -> Dennoch öffnen**).

    Falls Gatekeeper den Start weiterhin blockiert, entfernen Sie das Quarantäne-Attribut einmalig im **Terminal**:

    ```bash
    xattr -cr /Applications/CommonSense.app
    ```

=== "Linux (Ubuntu / Debian)"

    Linux erzwingt keine kommerziellen Gatekeeper-/SmartScreen-Zertifikate. Installieren Sie das Debian-Paket über `apt`:

    ```bash
    sudo apt install ./Setup_CommonSense_ubuntu_amd64.deb
    ```

    Alternativ entpacken Sie das portable Archiv, setzen das Ausführungsrecht und starten die Anwendung direkt:

    ```bash
    tar -xzf dbs-json-linux-x86_64.tar.gz
    chmod +x ./CommonSense
    ./CommonSense
    ```

---

## 2. Interaktive Online-Browser-Demo

Um die Benutzeroberfläche und den integrierten bilateralen 3-Visiten-STN-Referenzdatensatz sofort ohne Installation im Browser zu testen:

- **URL:** [**https://percept-dbs-json.streamlit.app/**](https://percept-dbs-json.streamlit.app/)

!!! warning "Keine identifizierbaren Patientendateien in öffentliche Cloud-Demos hochladen"
    Nutzen Sie die öffentliche Streamlit-Cloud-Demo ausschließlich mit der Schaltfläche **Demo-Datensatz laden** (*Load Demo Dataset*) oder vollständig anonymisierten Forschungsdaten. Verwenden Sie für die klinische Routineversorgung mit personenbezogenen Percept™-Exporten vom Arztprogrammiergerät mit A610-Anwendung stets die **lokale Standalone-Desktop-App** oder eine klinikinterne Server-Bereitstellung.

---

## 3. Lokale Quellcode-Installation (Pixi / Python 3.11)

Für Forschungsgruppen, die eigene DSP-Module weiterentwickeln oder die Dokumentation lokal übersetzen möchten, nutzt CommonSense [**Pixi**](https://pixi.sh/) zur deterministischen plattformübergreifenden Paketverwaltung (`win-64`, `osx-arm64`, `linux-64`).

### Installation & Start

```bash
git clone https://github.com/kenhding/CommonSense.git
cd CommonSense
pixi install
pixi run app
```

Alternativ als zweistufiges Python-Paket (`Python 3.11`) in einer virtuellen Umgebung installieren:

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# Option A: Nur UI-freie Python-Toolbox & Agenten-SDK (ohne Streamlit/Plotly)
pip install -e .

# Option B: Vollständiger klinischer Web-Arbeitsplatz (inkl. Streamlit, Plotly & AgGrid)
pip install -e ".[ui]"
streamlit run main.py
```

Beispiele für Kohorten-Pipelines und LLM-/MCP-Agenten finden Sie unter [**Python-Toolbox & Agenten-SDK (`commonsense_dbs`)**](../technical/python-toolbox-and-api.md).

### Dokumentation lokal erstellen

Die Abhängigkeiten für das Handbuch (`mkdocs-material` und `mkdocstrings[python]`) sind getrennt in `docs/requirements.txt` hinterlegt, damit die klinische Laufzeitumgebung schlank bleibt:

```bash
pip install -r docs/requirements.txt
mkdocs serve -a 127.0.0.1:8008
```

---

## Nächster Schritt

Starten Sie den geführten [**3-Visiten-Demo-Rundgang**](demo-tour.md), um sämtliche klinischen Workflows von CommonSense in weniger als fünf Minuten kennenzulernen.
