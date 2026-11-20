# Zusammenfassende Berichte, Sitzungs-Snapshots & Barrierefreiheit

Am Ende einer ambulanten Programmiersitzung oder einer interdisziplinären THS-Fallkonferenz können Sie unten im Arbeitsbereich unter **`Zusammenfassenden Bericht & Sitzungs-Snapshot exportieren`** Ihre Analyse als wiederladbaren `.json`-Sitzungs-Snapshot, als eigenständigen interaktiven `.html`-Zusammenfassungsbericht oder als optionale Text-Zusammenfassung der Parameter archivieren.

---

## 1. Wiederladbare `.json`-Sitzungs-Snapshots (Primäres Zustandsarchiv)

Tragen Sie optional mehrzeilige Sitzungs- und Verlaufsnotizen unter **`Optionale Sitzungs- & Verlaufsnotizen (im Sitzungs-Snapshot & Zusammenfassungsbericht eingebettet)`** ein und klicken Sie anschließend auf **`Sitzungs-Snapshot exportieren (.json — in App wiederladbar)`**, um eine kompakte, exakt reproduzierbare Sitzungsdatei zu speichern:

- **Komprimierter Signal-Footprint:** Speichert gezielt nur die aktiven/ausgewählten Aufnahmen als kompakte `float64`-Signalpuffer (`core/report_exporter.py`) zusammen mit dem exakten UI-Zustand (`snapshot_ui_state`, markierte AgGrid-Zeilen, `PATS`-/ `PARRM`-Artefaktbereinigungsparameter, angepasste `aDBS`-Schwellen sowie optionale Verlaufsnotiz).
- **Sekundenschnelle Wiederherstellung:** Ziehen Sie einen gespeicherten `.json`-Sitzungs-Snapshot zu einem späteren Zeitpunkt wieder auf das Upload-Feld von CommonSense, um exakt dieselbe visuelle Arbeitsumgebung wiederherzustellen – ideal für longitudinale Verlaufskontrollen, interdisziplinäre THS-Boards oder Lehrsammlungen.

---

## 2. Eigenständiger interaktiver `.html`-Zusammenfassungsbericht

Ein Klick auf **`Schreibgeschützten Zusammenfassungsbericht exportieren (.html)`** erzeugt eine **einzige, vollständig in sich geschlossene `.html`-Datei** mit folgendem Inhalt:

- Maskierte Patienten-/Sitzungs-Metadatenkarten, Elektrodengeometrie und aktive Therapieübersicht
- Sämtliche während der Sitzung gerenderten interaktiven **Plotly**-Grafiken (inklusive Zoom, Hover-Tooltips, Legendenfilterung und aktivem **`Farbsicherer Modus`**)
- Schreibgeschützte Konfigurations-Badges, welche die verwendeten Filtergrenzen, `FOOOF`-Einstellungen, `PATS`-/ `PARRM`-Schalter sowie Hardware-`aDBS`- / Referenzschwellen für jede Abbildung nachvollziehbar dokumentieren

Kolleginnen und Kollegen können die `.html`-Datei in jedem gängigen Desktop-Browser vollständig offline öffnen – ohne CommonSense- oder Python-Installation.

---

## 3. Modalitätsübergreifende Datenzusammenfassung (`EN` / `DE` / `中文`)

Wenn Sie CommonSense auf einem Klinikarbeitsplatz nutzen und exakte Hardware-, Stimulations-, Langzeit- und ON-State-Titrationswerte ohne manuelles Abtippen vom Medtronic Arztprogrammiergerät in Ihre Dokumentation übernehmen möchten:

1. Klappen Sie unterhalb der beiden Haupt-Exportbuttons den Bereich **`Datenzusammenfassung (EN / DE / 中文)`** auf.
2. Wählen Sie **Englisch (`EN`)**, **Deutsch (`DE` *Deutsche Zusammenfassung*)** oder **Vereinfachtes Chinesisch (`ZH` *中文病历参数摘要*)** (automatisch passend zur aktiven Oberflächensprache vorausgewählt).
3. Standardmäßig bleibt die **Datenzusammenfassung** mit automatischem Zeilenumbruch über alle Modalitäten live synchronisiert (auch beim Stapeln, Umordnen oder Schließen einzelner Panels). Klicken Sie oben rechts auf das **Kopiersymbol**, um Stimulationsparameter (`Kontakte`, `mA`, `µs`, `Hz`, `Δ mA`), Impedanzen (`Ω`), chronische `LFP`-Zonen (Tag/Nacht + Schlafplan + Ereignisse), `ON-State BrainSense Streaming`-Therapiefenster/Nebenwirkungen, `MCR`-Rankings sowie klinische Notizen zu übernehmen.
4. Über **`An Datenzusammenfassung anhängen`** (LFP-Timeline) übernehmen Sie klinische Kontextnotizen in den unteren Notizbereich, über **`Datenzusammenfassung aktualisieren`** (ON-State BrainSense Streaming) synchronisieren Sie Therapiefenster und Nebenwirkungen in den eigenen ON-State-Streaming-Abschnitt, oder Sie schalten **`Entwurf bearbeiten`** ein, um den umbrochenen Text vor dem Kopieren oder `.html`-Export anzupassen (inkl. **`Auf Live-Abgleich zurücksetzen`**).

*(Für detaillierte kontaktweise Impedanzverläufe von Visite zu Visite und `ΔΩ`-Tabellen nutzen Sie direkt **`Impedanzen -> Mehrvisiten-Impedanzverlauf`** im Hauptarbeitsbereich.)*

---

## 4. Lokale Mehrsprachigkeit (`EN` · `DE` · `中文`) & Visuelle Barrierefreiheit

### 100 % lokale Offline-Sprachauswahl (`EN` · `DE` · `中文`)
Über den Umschalter **`Sprache` (`EN` · `DE` · `中文`)** oben rechts in der Kopfzeile (vor dem Upload) bzw. unten in der linken Seitenleiste (während der Analyse) wechseln Sie die gesamte Benutzeroberfläche, sämtliche Plotly-Achsenbeschriftungen, `.html`-Berichtsköpfe und klinische Parameter-Zusammenfassungen verzögerungsfrei zwischen **Englisch (*English*)**, **Deutsch** und **Vereinfachtem Chinesisch (*简体中文*)**:

- **Keine Netzwerkaufrufe & sofortiger Cache-Erhalt:** Gestützt auf lokale statische JSON-Sprachkataloge (`assets/locales/`) aktualisiert ein Sprachwechsel Oberfläche und Diagramme in `< 1 ms`, ohne `PATS`-, `PARRM`-, `FOOOF`-, `MCR`-, `CWT`- oder `PAC`-Pipelines neu berechnen zu müssen.
- **Sprachübergreifende `.json`-Snapshot-Kompatibilität:** Interne Percept-Modalitätsschlüssel und exportierte `.json`-Snapshots sind vollständig sprachunabhängig – ein auf Deutsch oder Chinesisch gespeicherter Snapshot öffnet sich nahtlos auf einem englischsprachigen Arbeitsplatz (und umgekehrt) in der jeweils aktiven Oberflächensprache.

### Farbsicherer Modus (`Okabe-Ito` + `Cividis`)
Rund `8 %` aller männlichen Ärzte und Wissenschaftler weisen eine Rot-Grün-Farbfehlsichtigkeit (Deuteranomalie/Protanomalie) auf. CommonSense setzt ein **zweistufiges Barrierefreiheitskonzept** (`core/plot_style.py`) um:

1. **Standardmäßig farbsichere Mehrkanal-Kurven (immer aktiv):** Mehrkanal-PSDs (`MCR`, `Ereignis-Snapshots (Events)`), `FOOOF`-Overlays und `PATS`-Inspektorkurven nutzen die farbsichere (Deuteranopie-/Protanopie-geeignete) qualitative **Okabe-Ito-Palette** aus *Nature Methods* (`#0072B2`, `#D55E00`, `#009E73`, `#CC79A7`, `#E69F00`, `#56B4E9`; Wong, 2011), ab mehr als 8 Spuren ergänzt durch gestrichelte Linienstile.
2. **Ein-Klick-`Farbsicherer Modus` (Fußbereich der linken Seitenleiste):** Aktivieren Sie **`Farbsicherer Modus`** unten im Panel **`Patient & Implantat`**, um:
    - Sämtliche **kontinuierlichen 2D-Heatmaps** (`STFT`-Spektrogramme, `CWT`-Skalogramme, `2D PAC`, `Zirkadiane LFP-Heatmap` und `MCR`-Matrizen) auf **`Cividis`** (Nuñez et al., 2018) umzustellen – mit streng monotonem Helligkeitskontrast selbst im Graustufendruck.
    - Semantische Rot-/Grün-Zonen in der **Chronischen LFP-Timeline**, in den **Dual-Threshold-Aufenthaltskarten** sowie in den **3D-Elektroden- & Axial-SVGs** auf Okabe-Ito-**Zinnoberrot (`#D55E00`)**, **Blaugrün (`#009E73`)** und **Kühlblau (`#0072B2`)** umzuschalten (Wong, 2011).
    - Farbcodierungen stets mit klaren zentrierten anatomischen Kontaktbezeichnungen (`1B`, `2A`) und expliziten `Rang #1`-Legenden-/Inspektor-Badges statt überladenen Symbolen auf der Elektrode zu kombinieren.

Die Einstellung des **`Farbsicherer Modus`** bleibt in exportierten `.json`-Snapshots und eigenständigen `.html`-Berichten erhalten.

---

## 5. Zero-PHI-Fehlerdiagnose (Clinical Error Recovery) { #5-zero-phi-clinical-error-recovery }

Falls eine beschädigte `.json`-Exportdatei oder ein unerwarteter Grenzfall einen Fehler innerhalb eines einzelnen Visualisierungsmoduls auslöst (`core/diagnostics.py`):

1. **Modulscharfe Fehlerisolierung:** CommonSense fängt die Ausnahme lokal innerhalb des betroffenen Panels ab, sodass der Rest Ihrer klinischen Sitzung (`LFP-Timeline`, `Impedanzen`, Snapshot-/HTML-Export) ohne Verlust ungespeicherter Arbeit weiterläuft.
2. **Deterministischer Zero-PHI-Scrubber (`scrub_zero_phi_text`):** Vor der Anzeige eines Diagnose-Tracebacks oder eines optionalen Fehlerberichts entfernt CommonSense deterministisch sämtliche Patientennamen, IDs, Geburtsdaten, Klinik-/Arztangaben, IPG-Seriennummern, Kalenderdaten, Dateinamen und lokalen Betriebssystem-Benutzerpfade – erhalten bleiben ausschließlich strukturelle Array-Dimensionen (`shape=(15000,)`, `dtype=float64`) und anonymisierte Zeilennummern des Programm-Stacks.
3. **Volle ärztliche Transparenz:** Es werden niemals automatisch Daten versendet. Sie können die vollständig anonymisierte `JSON`-Diagnosedatei vorab am Bildschirm prüfen, bevor Sie entscheiden, ob Sie sie herunterladen oder optional als Entwickler-Issue übermitteln möchten.

---

## Literatur

1. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618).
2. **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
