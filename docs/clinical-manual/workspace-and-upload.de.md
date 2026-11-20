# Arbeitsbereich, Multi-JSON-Upload & Layout

CommonSense ist als übersichtliches Ein-Bildschirm-Klinik-Cockpit konzipiert, das unnötiges Scrollen, Warnmeldungs-Ermüdung (*Alert Fatigue*) und wiederholte Tabellenkonfigurationen während ambulanter THS-Programmiersitzungen minimiert.

---

## 1. Hochladen von Percept™-`.json`-Sitzungsdateien

Exportieren Sie eine oder mehrere `ReportJson`-`.json`-Dateien vom **Medtronic Arztprogrammiergerät mit der Anwendung A610** und ziehen Sie diese in das Upload-Feld von CommonSense.

**Bezeichnung des Programmiergeräts:** A610 bezeichnet die Software-Anwendung zur ärztlichen Programmierung, nicht das Tablet-Modell. Medtronic führt CT900 als Tablet-Plattform auf. Gleichen Sie Bezeichnungen und Einstellungen stets mit der installierten Anwendungsversion und der regionalen Gebrauchsanweisung ab. [Medtronic-Systemkomponenten](https://europe.medtronic.com/uk-en/healthcare-professionals/products/neurological/deep-brain-stimulation-systems/percept-pc.html).

### Longitudinaler Multi-JSON-Merge
Wenn Sie **mehrere `.json`-Dateien aus aufeinanderfolgenden Visiten** derselben Patientin bzw. desselben Patienten gleichzeitig hochladen:

- **Chronologische Sortierung & Deduplizierung:** CommonSense sortiert alle Sitzungen automatisch nach `SessionDate`, bereinigt überlappende 10-Minuten-Intervalle in `LFPTrendLogs` (häufig bei zwei Auslesungen innerhalb des rollierenden 35–60-Tage-Ringspeichers des Percept™) und führt `LfpFrequencySnapshotEvents`, `GroupHistory`, Streaming-Messungen sowie `Impedance`-Werte zu einem durchgängigen Längsschnittdatensatz zusammen.
- **Patienten- & Seriennummern-Abgleich:** Weisen hochgeladene `.json`-Dateien abweichende `PatientId`-Einträge, IPG-Seriennummern oder Elektrodenmodelle auf, blendet CommonSense vor der Analyse eine deutliche **Warnung bei Patienten-Inkongruenz** ein, damit niemals versehentlich Daten zweier verschiedener Personen vermischt werden.
- **Wiederherstellen von Sitzungs-Snapshots:** Das Hochladen eines zuvor aus CommonSense exportierten `.json`-**Sitzungs-Snapshots** stellt den kompakten Teildatensatz samt exakten Filtereinstellungen, ausgewählten Aufnahmezeilen, `PATS`-/ `PARRM`-Artefaktbereinigungsschaltern und Verlaufsnotizen sofort wieder her.

---

## 2. Automatische Vorab-Prüfung der Sitzungs- & Paketintegrität

Unmittelbar beim Laden prüft CommonSense jeden Datenstrom vor der Berechnung spektraler oder klinischer Kennwerte:

| Integritätsprüfung | Was CommonSense erkennt | Automatische Schutzmaßnahme |
|---|---|---|
| **Flag für unterbrochene Sitzung** | **`AbnormalEnd = True`** (gemeinsam ausgewertet mit **`FullyReadForSession = False`** und unvollständigem **`ReadAllStatus`** vor Erreichen von `COMPLETED`) in den Wurzelmetadaten der Percept™-`.json`-Datei bei vorzeitig beendeter Telemetriesitzung oder Funkabbruch am Arztprogrammiergerät (`A610`) | Zeigt ein sitzungsbezogenes Warn-Badge in der Vorab-Integritätsübersicht an, während vor der Unterbrechung vollständig geschriebene Aufnahmen erhalten bleiben. |
| **Zensierte / Bereichsüberschreitende LFP-Werte** | Negative Einträge in `LFPTrendLogs` / `LfpFrequencySnapshotEvents` (`< 0`), bereichsüberschreitende `2 Hz`-`BrainSenseLfp`-Pakete mit `4,294,967,295` (`2^32 − 1`) oder skalierte `10-Min`-Intervalle mit `71,582,788` (`4,294,967,295 / 60`), die während Stimulations-Blanking, Verstärkersättigung, Ladevorgängen oder unilateralem Sensing geschrieben wurden (Medtronic plc, `UC202012929dEN`, S. 22) | Schließt zensierte und bereichsüberschreitende Intervalle automatisch aus Trend-Medianen, zirkadianen Heatmaps, Ereignisspektren und `aDBS`-Perzentilberechnungen aus. |
| **Erwartete Paketanzahl & Hardware-Paket-Zeitstempel (`250 Hz`)** | Diskontinuitäten in der **Erwarteten Paketanzahl** (`GlobalPacketSizes` ggü. `TimeDomainData`-Sampleanzahl sowie `GlobalSequences`-Kontinuität) und den **Hardware-Paket-Zeitstempeln** (`TicksInMses` / `TicksInSec`, inklusive exakter Behandlung des `15-Bit`-`TicksInMsec`-Zählerüberlaufs bei `3.276.800 ms` [`54,6 Min.`]; Thenaisie et al., 2021) bei Funk-Paketverlusten und `~6–7 s`-Stimulations-Umschaltpausen | Fügt explizite `NaN`-Lückengrenzen ein, anstatt fehlende Pakete linear zu interpolieren, und verhindert so künstliche Spektralartefakte. |
| **Elektroden-Impedanzhinweise** | Monopolare oder bipolare Kontakte `< 250 Ω` (niedrige Impedanz / Kurzschlussprüfung), `> 4.000 Ω` (hohe Impedanz / Unterbrechungsprüfung), erhöhte Werte `3.000 < Z ≤ 4.000 Ω` oder longitudinale Sprünge `abs(ΔZ) >= 400 Ω` | Zeigt ein präzises klinisches Triage-Banner, das klar zwischen **aktiven Stimulations-/Sensing-Kontakten** und **ungenutzten Kontakten** unterscheidet. |

!!! info "Bedeutung des Flags für unterbrochene Sitzung (`AbnormalEnd = True`)"
    Das **Flag für unterbrochene Sitzung** (*Interrupted Session Flag*) in der Vorab-Prüfung der Datenintegrität spiegelt direkt `"AbnormalEnd": true` (neben `"FullyReadForSession": false` und einem unvollständigen `"ReadAllStatus"`) in den Wurzelmetadaten der Medtronic-Percept™-`.json`-Datei wider, wenn eine Telemetriesitzung am Arztprogrammiergerät vorzeitig beendet wurde – etwa durch Schließen der App ohne Klick auf *Sitzung beenden* oder durch Verlust der Funkverbindung vor Abschluss des Auslesevorgangs. Da abgeschlossene Telemetriedatensätze fortlaufend geschrieben werden, **bleiben alle vor der Unterbrechung gespeicherten, klinisch gültigen Pakete und als `100 %` vollständig verifizierten `250 Hz`-Aufzeichnungen intakt und nutzbar**, während unvollständige historische Pufferübertragungen (`ReadAllStatus != COMPLETED`) oder am Ende abgeschnittene Datenblöcke (`TimeDomainData` kürzer als `GlobalPacketSizes`) mit Vorsicht interpretiert werden sollten.

---

## 3. Seitenleiste „Patient & Implantat“

Die linke Seitenleiste bleibt während der gesamten Sitzung als klinischer Orientierungsanker sichtbar:

- **Patient & Zielgebiet:** Anonymisierte bzw. geladene Fallkennung, neurologische Indikation (`PD`, `ET`, `Dystonia`, `OCD`, `Epilepsy`), anatomisches Zielgebiet (`STN`, `GPi`, `VIM`) sowie Lage der `IPG-Tasche` (`Chest Left` / `Chest Right` / `Abdomen`).
- **Neurostimulator & Batteriestatus:** **`Aktueller IPG`** (`Percept™ PC` vs. `Percept™ RC`), Lade-/Batteriestatus und aktive Therapiegruppe (`Gruppe A–D`).
- **Aktive Therapie- & Sensing-Karte:** Aktuelle Stimulationsparameter links und rechts (aktive Kontakte, Amplitude in `mA`, Impulsbreite in `µs`, Frequenz in `Hz`), aktiver Sensing-Dipol (`0–3`, `0–2`, `1–3`), Mittenfrequenz (`FOI Hz`) sowie Betriebsart (`cDBS` vs. `aDBS`).
- **Modulreihenfolge, Sprache & Barrierefreiheit (Fußbereich):** Zeigt bei gestapelten Ansichten die anklickbare Gliederung **`Reihenfolge`**, die synchronisierte **100 % lokale Offline-Sprachauswahl (`EN · DE · 中文`)** (vor dem Upload auch rechts oben in der Kopfzeile erreichbar) sowie den einzeiligen Schalter **`Farbsicherer Modus`** am unteren Rand der Seitenleiste.

---

## 4. Workflow-Profile, Datenmodalitäten & Navigationsmodi

### 1-Klick-Leiste `Klinisches Ambulanz-Workflow-Profil`
Direkt oberhalb der Modalitätsauswahl können Sie ein klinisches Visitenprofil wählen, das passende Hauptmodalitäten und Untermodule mit einem Klick vorkonfiguriert:

| Workflow-Profil | Automatisch geöffnete Arbeitsbereich-Module |
|---|---|
| **`Freie Auswahl` (`Custom Selection`, Standard)** | Manuelle Auswahl einer einzelnen Modalität oder individuelle Zusammenstellung mehrerer gestapelter Module. |
| **`Monopolare Kontaktprüfung`** | Öffnet **`Impedanzen`** + **`BrainSense Survey`** (bzw. **`Indefinite Streaming`**) mit voraktiviertem **`Monopolares Kontaktranking (MCR) & Elektrodenkarte`**. |
| **`Ambulanz-Verlaufskontrolle`** | Öffnet **`LFP-Timeline`** (inkl. **`Zirkadiane LFP-Heatmap`**), **`LFP-Ereignis-Snapshots (Events)`**, **`Gruppenverlauf`** und **`Impedanzen`**. |
| **`aDBS-Kalibrierung & Audit`** | Öffnet **`LFP-Timeline`**, **`BrainSense Streaming`**, **`Kalibrierungstests`** und **`BrainSense LFP (2 Hz)`**. |

### Fokusmodus vs. `Mehrere Module stapeln`

=== "Fokusmodus (`1-Klick-Wechsel`, Standard)"

    Zeigt über **`Aktive Modalität wählen (1-Klick-Wechsel)`** jeweils **genau eine übergeordnete Datenmodalität** an (es werden nur Modalitäten eingeblendet, die in Ihrer hochgeladenen `.json`-Datei tatsächlich enthalten sind):

    1. **`LFP-Timeline`** (`Chronische LFP-Timeline (Trend-Logs)`) — Chronische `10-Min`-`LFP-Trend-Logs` (`Percept LFP LSB / a.u.`, wobei `1 LSB ≈ 0,01 µV²`), `cDBS`-/`aDBS`-Aufenthaltsdauer und Peri-Ereignis-Verläufe *(Untermodule über `Zusätzliche Analysen einblenden`: **`Zirkadiane LFP-Heatmap`**, **`Ereignis-Frequenz-Snapshot-Spektrum (PSD)`**)*
    2. **`LFP-Ereignis-Snapshots (Events)`** (`LfpFrequencySnapshotEvents`) — Patientenmarkierte On-Chip-Ereignisspektren (`0–96,68 Hz` in `µVp`; `256-pt` [`0,98 Hz/Bin`] in den Modi Sensing Only / Dual-Threshold / Inverse bzw. `64-pt` [`3,91 Hz/Bin`] bei Single-Threshold `aDBS`)
    3. **`BrainSense LFP (2 Hz)`** — Ambulante `2 Hz`- / `20 Hz`-On-Chip-LFP-Bandleistung (`LSB / a.u.`) mit synchronisierter `mA`-Spur
    4. **`BrainSense Streaming`** (`BrainSenseTimeDomain`) — `250 Hz`-Streaming unter laufender Stimulation (`µV`), `PATS`-/ `PARRM`-Artefaktbereinigung und Zwei-Reiter-`mA`-Dosis-Wirkungs-Kurve
    5. **`Indefinite Streaming`** (`IndefiniteStreaming`) — Simultanes 6-Kanal-`250 Hz`-Ring-Streaming (`µV`) mit `Virtual Ring (0-1, 1-2, 2-3)`-Kirchhoff-Rekonstruktion
    6. **`BrainSense Survey`** (`BrainSense Survey (Zeitbereich)` · `LfpMontageTimeDomain` & `BrainSenseSurveys`) — Stimulationsfreier `15-Kanal`-Richtungs-/Ring-Survey (`µV`) mit automatischer Gruppierung zusammengehöriger 3-Pass-Sitzungen
    7. **`Kalibrierungstests`** (`CalibrationTests`) — `250 Hz`-Aufzeichnungen aus Kalibrierungsmessungen (`µV`)
    8. **`Impedanzen`** (`Impedance`) — Reiter **`Elektroden-Kontaktinspektor`**, **`Bipolare Paarmatrix`** und **`Mehrvisiten-Impedanzverlauf`** (`Ω`)
    9. **`Gruppenverlauf`** (`GroupHistory`) — Longitudinaler Verlauf der Therapiegruppen `A–D` und Stimulationsparameter

    Innerhalb jeder `250 Hz`-Zeitbereichsmodalität (`4–7`) lassen sich über **Zusätzliche Analysen einblenden** weiterführende Spektralmodule zuschalten: **`Monopolares Kontaktranking (MCR) & Elektrodenkarte`** *(bewusst beschränkt auf stimulationsfreie Mehrkontakt-Modalitäten: `BrainSense Survey`, `Indefinite Streaming`, `Kalibrierungstests`)*, **`Spektrogramm (STFT)`**, **`Skalogramm (Morlet-CWT)`**, **`Aperiodische (1/f-) & Peak-Anpassung`** / **`Oszillatorische Bursts`** (`FOOOF` / `specparam` & `ms-specparam`-**BIC-Peak-Modellselektion**) sowie **`Frequenzübergreifende Kopplung (CFC)`** (`2D PAC` & zeitaufgelöste `CFC`).

=== "Stapelmodus (`Mehrere Module stapeln`)"

    Aktivieren Sie **`Mehrere Module stapeln`** neben `Datenmodalitäten auswählen`, um **mehrere Modalitäten in exakt der gewählten Reihenfolge untereinander auf einer Arbeitsfläche** anzuordnen:

    - Zeigt in der linken Seitenleiste eine Live-Gliederung **`Reihenfolge`** mit nummerierten Sprungmarken (`1 · Impedanzen`, `2 · LFP-Timeline`, ...), mit denen Sie direkt zu jedem gestapelten Abschnitt springen können.
    - Beim Ausschalten von **`Module stapeln`** werden alle geöffneten Modalitätsbereiche sowie ausgeklappte Untermodule geschlossen, sodass die Arbeitsfläche sauber in den 1-Klick-Fokusmodus zurückkehrt.
    - Funktioniert nahtlos auch dann, wenn der Schalter vor Auswahl der ersten Modalität aktiviert wird – die erste gewählte Ansicht wird sofort als `1 ·` angelegt und gerendert.
    - Beim Export über **`Schreibgeschützten Zusammenfassungsbericht exportieren (.html)`** werden sämtliche gestapelten Module gemeinsam in ihrer gewählten Reihenfolge übernommen.

---

## 5. Interaktive Aufnahmetabellen & Visuelle Barrierefreiheit

- **Aufnahmeauswahl-Tabellen (`AgGrid`):** Mehrteilige Streaming-Sitzungen (`BrainSenseTimeDomain`, `IndefiniteStreaming`, `LFPMontage`, `CalibrationTests`) werden in kompakten, sortierbaren Tabellen dargestellt – inklusive Aufnahmezeitpunkt, Dauer, Kanal, aktivem `mA`-/ `Hz`-/ `µs`-Therapiestatus und Paketintegritäts-Prüfung.
- **Zweistufige Barrierefreiheit bei Farbfehlsichtigkeit:** Mehrkanal-Spektralvergleiche verwenden standardmäßig die farbsichere (Deuteranopie-/Protanopie-geeignete) qualitative **Okabe-Ito-Palette** (Wong, 2011); zusätzlich schaltet der dezente einzeilige **`Farbsicherer Modus`** unten in der linken Seitenleiste alle 2D-Heatmaps auf **`Cividis`** (Nuñez et al., 2018) um und ersetzt semantische Rot-/Grün-Zonen durch Zinnoberrot und Blaugrün.

---

## Literatur

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618).
4. **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
