---
hide:
  - navigation
  - toc
---

<div class="cs-hero" markdown>

<div class="cs-hero__eyebrow">Medtronic Percept™ PC / RC · Klinisches Benutzerhandbuch · v{{ app_version }}</div>

# CommonSense

<p class="cs-hero__lead">
Klinische Visualisierung, physikbasierte Artefaktsubtraktion und longitudinale Analytik der adaptiven Tiefen Hirnstimulation (aDBS) für Programmiergerät-Exporte – entwickelt für die Bewegungsstörungs-Neurologie, funktionelle Neurochirurgie, THS-Spezialpflege und translationale Neurophysiologie.
</p>

<div class="cs-hero__actions" markdown>
[Installation & Start](getting-started/installation.md){ .cs-btn .cs-btn--primary }
[3-Visiten-Demo in 5 Minuten](getting-started/demo-tour.md){ .cs-btn .cs-btn--tonal }
[Live-Web-Demo öffnen ↗](https://percept-dbs-json.streamlit.app/){ .cs-btn .cs-btn--ghost target="_blank" }
</div>

<div class="cs-spec-strip">
  <div>
    <span class="cs-spec-item__k">Datenschutz</span>
    <span class="cs-spec-item__v">100 % Lokal & Offline (DSGVO-konform)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Unterstützte Aggregate</span>
    <span class="cs-spec-item__v">Percept™ PC (B35200) & RC (B35300)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Elektrodengeometrie</span>
    <span class="cs-spec-item__v">SenSight™ B33005 / B33015 & Quadripolar</span>
  </div>
  <div>
    <span class="cs-spec-item__k">Signalverarbeitung</span>
    <span class="cs-spec-item__v">PATS · PARRM · FOOOF · MCR v2.1 · Python/KI-SDK</span>
  </div>
</div>

</div>

## Einstieg nach klinischem Workflow

<div class="grid cards" markdown>

-   **:material-download-circle-outline: Installation & Erster Start**

    ---

    CommonSense vollständig offline auf Windows-, macOS- oder Linux-Klinikrechnern starten oder als UI-freie `commonsense_dbs`-Python-Toolbox installieren.

    [:octicons-arrow-right-24: Installation & Start](getting-started/installation.md)

-   **:material-compass-outline: Klinischer 3-Visiten-Demo-Rundgang**

    ---

    Begleiten Sie einen realistischen bilateralen STN-Verlauf über `cDBS`-Baseline, gestufte `mA`-Titration, `aDBS`-Aktivierung und ambulanten Rückwechsel.

    [:octicons-arrow-right-24: 3-Visiten-Demo-Rundgang](getting-started/demo-tour.md)

-   **:material-stethoscope: Benutzerhandbuch**

    ---

    Klinische Workflows Schritt für Schritt – mit interaktiven Bedienelementen, Parametertabellen, Berechnungsprinzipien und Primärliteratur.

    [:octicons-arrow-right-24: Benutzerhandbuch öffnen](clinical-manual/workspace-and-upload.md)

-   **:material-code-braces: Python-Toolbox & Agenten-SDK (`commonsense_dbs`)**

    ---

    100 % aller DSP- und Klinik-Pipelines UI-frei in Jupyter, Kohorten-Skripten oder über `22` LLM-/MCP-Function-Calling-Tools ausführen.

    [:octicons-arrow-right-24: Python-Toolbox & Agenten-SDK](technical/python-toolbox-and-api.md)

-   **:material-function-variant: Signalphysik & Validierung**

    ---

    Zweipfad-Hardwarephysik des Percept (`250 Hz µV` vs. `LSB/a.u.`), mathematische Formulierungen für `PATS` / `PARRM` / `FOOOF` / `MCR` sowie Kohorten-Benchmarks (`n = 420` Hemisphären).

    [:octicons-arrow-right-24: Technik & Methoden](technical/methods-and-validation.md)

</div>

---

## Klinische Funktionsmatrix

| Klinische Phase | CommonSense-Modul | Beantwortete klinische Kernfragen |
|---|---|---|
| **Sitzungs-Triage & Mehrvisiten-Merge** | [Arbeitsbereich & Integritätsprüfung](clinical-manual/workspace-and-upload.md) | Wurde die Telemetrie unterbrochen (**Flag für unterbrochene Sitzung** / `AbnormalEnd`) oder wurden alle Funkpakete fehlerfrei übertragen (`GlobalPacketSizes`, `TicksInMses`)? Wie entwickeln sich LFP-Biomarker und Impedanzen über Ambulanzvisiten? |
| **Postoperative Kontaktkartierung** | [Direktionales Kontaktranking (`MCR`)](clinical-manual/directional-mcr-and-impedance.md) | Welches Richtungssegment (`1A–1C`, `2A–2C`) liegt dem oszillatorischen Sweet-Spot am nächsten? Welche `5 %`-Stromaufteilung und welches `0–2`- / `1–3`-Sensing-Paar sind einzustellen? |
| **Signalprüfung & Artefaktbereinigung** | [`250 Hz` BrainSense™ Streaming & Artefaktbereinigung](clinical-manual/streaming-and-titration.md) | Entspricht ein Low-Beta-Peak echter neuronaler Aktivität oder einer linkspektoralen kardialen R-Zacken-Oberwelle (`PATS`) bzw. einem Timer-quantisierten Stimulationsalias (`PARRM`)? |
| **Amplitudentitration & Biomarker** | [Dosis-Wirkung, Aperiodische (`1/f`-) & Peak-Anpassung & `PAC`](clinical-manual/streaming-and-titration.md) | Ab welcher `mA`-Stufe (I<sub>min</sub> bis I<sub>max</sub>) unterdrückt die Stimulation prolongierte Beta-Bursts (`>= 400 ms`) oder moduliert `1/f`-bereinigte Spitzen (`dB` über `1/f`, `FOOOF` / `specparam`) und die `2D PAC`? |
| **Chronisches Heim-Monitoring & `aDBS`** | [Chronische LFP-Timeline & `aDBS`](clinical-manual/chronic-lfp-and-adbs.md) | Welcher Anteil der Wachzeit (`08:00–22:00`) entfällt auf den Bereich oberhalb, innerhalb oder unterhalb der **Oberen / Unteren LFP-Schwellen** (`UpperLfpThreshold` / `LowerLfpThreshold`)? Erfolgte zu Hause ein Wechsel auf `cDBS`? Wie reagiert das LFP nach Medikamenteneinnahme? |
| **Elektrodensicherheit & Archivierung** | [Impedanzen, Snapshots & Zusammenfassende Berichte](clinical-manual/reports-and-accessibility.md) | Nähern sich Kontakte den Grenzen für Kabelbruch (`> 4.000 Ω`) oder Kurzschluss (`< 250 Ω`)? Export wiederladbarer `.json`-Sitzungs-Snapshots, eigenständiger `.html`-Zusammenfassungsberichte oder `EN`/`DE`/`中文`-Parameterzusammenfassungen. |

---

## 100 % Lokale Verarbeitung & Klinischer Datenschutz (DSGVO)

!!! info "Keinerlei Cloud-Telemetrie im lokalen Desktop-Modus"
    Beim Einsatz des eigenständigen Desktop-Installers (Windows, macOS, Linux) oder einer lokalen Python-Installation erfolgen **100 % des JSON-Parsings, der Signalverarbeitung und der Berichtserstellung ausschließlich lokal im Arbeitsspeicher Ihres Klinikrechners**. Es werden zu keinem Zeitpunkt Patientenidentifikatoren, Zeitsignale oder Sitzungsdateien an externe Server übertragen.

    Selbst bei einem unerwarteten Softwarefehler entfernt die optionale [Zero-PHI-Fehlerdiagnose (Clinical Error Recovery)](clinical-manual/reports-and-accessibility.md#5-zero-phi-clinical-error-recovery) deterministisch sämtliche Patientennamen, IDs, Geburtsdaten, Seriennummern, Zeitstempel und Dateipfade, bevor eine transparente Textvorschau zur ärztlichen Prüfung angezeigt wird.

---

## Unterstützte Hardware & Biomarker-Profile

- **Impulsgeneratoren (IPG):** Medtronic Percept™ PC (`B35200`) und Percept™ RC (`B35300`) (`ReportJson`-`.json`-Exporte vom Arztprogrammiergerät mit A610-Anwendung)
- **Direktionale & zylindrische Elektroden:** SenSight™ `B33005` (`0,5 mm`) & `B33015` (`1,5 mm`, `1-3-3-1`) sowie klassische quadripolare Modelle `3389`, `3387` und `3391`
- **Oszillations-Presets:** **Beta (`13–30 Hz`)**, **Low-Beta (`13–20 Hz`, Parkinson-Bradykinese/-Rigor)**, **High-Beta (`20–30 Hz`)**, **Erweitertes Beta (`13–35 Hz`)**, **Theta–Alpha (`4–12 Hz`, Dystonie / Tremor)**, **Theta (`4–8 Hz`, Dystonie / Tremor)**, **Schmalband-Gamma (`60–90 Hz`, Levodopa-ON / Dyskinesie)** sowie **Benutzerdefiniertes Band (`Hz`)**

---

*Entwickelt von **Neural Engineering with Signal Analytics and Artificial Intelligence (NESA-AI)**, Neurologische Klinik und Poliklinik, Universitätsklinikum Würzburg.*
