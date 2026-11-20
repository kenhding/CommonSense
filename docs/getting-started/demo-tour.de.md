# 3-Visiten-Demo-Rundgang

CommonSense enthält einen fest integrierten, **zu 100 % anonymisierten (Zero-PHI) longitudinalen 3-Visiten-Datensatz einer bilateralen STN-Stimulation** (`DEMO_SUBJECT, STN_01`), mit dem Sie sämtliche Diagnostik- und Programmier-Workflows per Mausklick erproben können – ganz ohne eigene `.json`-Datei.

---

## Klinisches Fallprofil

- **Fallkennung (Platzhalter):** `DEMO_SUBJECT, STN_01` (`PatientId: DEMO-STN-001`)
- **Elektroden- & IPG-Hardware:** Bilateraler **STN** · Medtronic **SenSight™ `B33005`** (`1-3-3-1`, `0,5 mm` Kontaktabstand) · **Percept™ RC (`B35300`)** als linkspektoral implantierter IPG (**`CHEST_LEFT`**)
- **Longitudinale Sensing-Montage:** Durchgehend bilateral **`1–3` (`19,53 Hz` Low-Beta)** über alle drei Ambulanzvisiten hinweg (`38` Messtage über Monat 1, Monat 4 und Monat 7), sodass ein direkter visitenübergreifender Amplitudenvergleich ohne `FOI`-Umprogrammiersprünge möglich ist.

```mermaid
flowchart LR
    V1["Visite 1 (Jan 2025)<br/>30-Kanal BrainSense™ Survey<br/>60 s Indefinite Streaming<br/>8 Tage Baseline-cDBS"] --> V2["Visite 2 (Apr 2025)<br/>Gestufte mA-Titration<br/>PATS- & PARRM-Artefaktbereinigung<br/>Umstellung cDBS auf aDBS"]
    V2 --> V3["Visite 3 (Jul 2025)<br/>Rekalibrierte chronische aDBS<br/>48 h ambulanter cDBS-Fallback<br/>Zirkadianik & Befundübergabe"]
```

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/chronic_adbs_timeline.svg" alt="Longitudinaler 3-Visiten-Verlauf von cDBS zu Dual-Threshold-aDBS">
  </div>
  <figcaption>
    <strong>Abbildung 1 · Zusammengeführter longitudinaler 3-Visiten-Verlauf (<code>DEMO_SUBJECT, STN_01</code>, STN links <code>1–3</code>).</strong>
    Visite 1 dokumentiert eine kontinuierliche Open-Loop-<code>cDBS</code>-Baseline (ohne Hintergrundschattierung); Visite 2 aktiviert die geschlossene <code>Dual-Threshold-aDBS</code> (<code>[382, 969] a.u.</code>, blau hinterlegt mit smaragdgrünen Schwellengrenzen); Visite 3 zeigt die rekalibrierte chronische <code>aDBS</code> (<code>[409, 1.100] a.u.</code>), unterbrochen durch einen 48-stündigen ambulanten Rückwechsel in die konstante <code>cDBS</code>.
  </figcaption>
</figure>

---

## Starten des Demo-Datensatzes

1. Öffnen Sie CommonSense und wählen Sie auf dem Startbildschirm den Bereich zum Laden der integrierten longitudinalen STN-Demo.
2. Belassen Sie **Demo-Visitenauswahl** auf **`Alle 3 Visiten — Vollständiger STN-Längsschnitt (Standard)`** (oder wählen Sie gezielt **`Visite 1 — Post-OP 30-Kanal-Survey & Indefinite Streaming`**, **`Visite 2 — mA-Dosis-Wirkung, PATS-EKG & PARRM-Artefaktbereinigung`** bzw. **`Visite 3 — Chronische Closed-Loop-aDBS, Zirkadianik & Medikation`**, um einen einzelnen Ambulanztermin isoliert zu betrachten).
3. Klicken Sie auf **`Demo-Datensatz laden`**.

CommonSense führt `demo_visit1_mapping.json`, `demo_visit2_titration_calibration.json` und `demo_visit3_chronic_adbs.json` chronologisch zusammen, führt die Vorab-Prüfung der Datenintegrität aus (**Flag für unterbrochene Sitzung** [`AbnormalEnd` / `FullyReadForSession` / `ReadAllStatus`], **Erwartete Paketanzahl** [`GlobalPacketSizes` / `GlobalSequences`] und **Hardware-Paket-Zeitstempel** [`TicksInMses` / `TicksInSec`]), befüllt die Seitenleiste **Patient & Implantat** (`Aktueller IPG`) und schaltet die 1-Klick-Leiste **`Klinisches Ambulanz-Workflow-Profil`** (**`Monopolare Kontaktprüfung`**, **`Ambulanz-Verlaufskontrolle`**, **`aDBS-Kalibrierung & Audit`**) frei.

---

## Schritt 1 — Visite 1: Direktionale Kontaktkartierung (`MCR`) & `cDBS`-Baseline

*(Tipp: Klicken Sie in der Leiste `Klinisches Ambulanz-Workflow-Profil` auf **`Monopolare Kontaktprüfung`**, um die Schritte 1A–1B automatisch zu öffnen.)*

### 1A. Hardware & erhöhte Kontaktimpedanz prüfen
1. Wählen Sie unter **Datenmodalitäten auswählen** das Modul **`Impedanzen`** und betrachten Sie die Reiter **`Elektroden-Kontaktinspektor`** sowie **`Mehrvisiten-Impedanzverlauf`**.
2. Beachten Sie den Sicherheitshinweis für **Kontakt Rechts `3` (`3.480 Ω`)** – eine erhöhte monopolare Impedanz auf einem ungenutzten dorsalen Ringkontakt – sowie den longitudinalen Anstieg um **`+620 Ω`** auf **Links `1B`** (`1.120 Ω` auf `1.740 Ω`) bis Visite 3, während sämtliche aktiven Stimulations- und Sensing-Kontakte sicher im klinischen Normbereich liegen.

### 1B. Direktionale Kontakte aus dem 30-Kanal-`BrainSense™ Survey` ranken
1. Wählen Sie **`BrainSense Survey`** (`BrainSense Survey (Zeitbereich)`; `Zugehörige Survey-Durchgänge automatisch mitwählen (3-Pass-Sitzung)` führt alle 3 Teilmessungen automatisch zu `15 Links + 15 Rechts` Kanälen zusammen) und aktivieren Sie unter **Zusätzliche Analysen einblenden** die Option **`Monopolares Kontaktranking (MCR) & Elektrodenkarte`**.
2. Prüfen Sie die **Klinische MCR-Übersichtskarte**, das **3D-SenSight-Elektrodenschema** sowie die standardmäßige **Methodenübereinstimmung** (`Behnke 1/d²`, `Strelow 1/d`, `Busch Vertikal×Ring` über `1A–2C`):
    - **STN links:** Das direktionale Segment **`1B` (`#1`)** führt unter `Strelow 1/d` und `Busch`, während `Behnke 1/d²` **`1A`** nominiert, was **`2/3 Methoden stimmen überein`** für **`1B`** (`3/3 Ebene 1`) ergibt; Ärztinnen und Ärzte können direkt zwischen der Mehr-Methoden-Matrix und jedem einzelnen publizierten Schätzer (`Behnke`, `Strelow`, `Busch`) umschalten, und das Aktions-Badge für das **Medtronic Arztprogrammiergerät mit A610-Anwendung** ordnet die Stimulation auf Ebene `1` automatisch dem kompatiblen Sensing-Dipol **`Sense 0–2`** zu (bzw. Ebene `2` dem Paar **`Sense 1–3`**).
    - **STN rechts:** Das Segment **`1A` (`#1`)** führt über alle drei direktionalen Schätzer (`Behnke`, `Strelow` und `Busch`) mit **`3/3 Methoden stimmen überein`** für **`1A`**.
3. Überprüfen Sie den **3D-Schwerpunkt & die fraktionierte Stromaufteilung (`5 %`-Programmierschritte)** sowie die Prüfungen auf `180°-Phasenumkehr` und `Within-Pass wPLI` – oder klappen Sie in Reiter 1 den Bereich **Klinisches Therapiefenster (`mA`) & Nebenwirkungs-Fusion** auf, um LFP-Scores mit klinischen `mA`-Schwellen zu kombinieren.

### 1C. `60 s` `Indefinite Streaming` analysieren (`FOOOF`, Bursts & `PAC`)
1. Wechseln Sie zu **`Indefinite Streaming`** und wählen Sie die `60 s`-Aufnahme aus Visite 1 (`6` weite Ringkanäle).
2. Aktivieren Sie in der 4-spaltigen Werkzeugleiste unter **`Datenfilter`** die Option **`Virtual Ring (0-1, 1-2, 2-3)`**, um benachbarte lokale Ringpaare mittels Kirchhoff-Subtraktion zu rekonstruieren.
3. Schalten Sie unter **Zusätzliche Analysen einblenden** die Ansicht **Aperiodische (`1/f`-) & Peak-Anpassung** & **Beta-Bursts** (`Oszillatorische Bursts & FOOOF-Spitzenverlauf`) ein – optional mit **BIC-Peak-Modellselektion** (`FOOOF` / `specparam`, Donoghue et al., 2020; `ms-specparam`) –, um `1/f`-bereinigte periodische Beta-Spitzen (`19–25 Hz`, Prominenz bis `+15,9 dB` über `1/f`) sowie prolongierte Tinkhauser-Bursts (`>= 400 ms`) zu beurteilen.
4. Aktivieren Sie **`Frequenzübergreifende Kopplung (CFC)`**, um das **2D-Komodulogramm (Tort Modulation Index)** (`13–30 Hz`-Phase moduliert hochfrequente Amplitude) zu inspizieren.

---

## Schritt 2 — Visite 2: Unilaterale `L`- & `R`-Titration, `PATS`-EKG-Bereinigung & `aDBS`-Aktivierung

### 2A. `PATS`-EKG-Artefaktbereinigung ohne Tieffrequenz-Überhöhungen (`Rec 12 · 0-2-Left`)
1. Öffnen Sie **`BrainSense Streaming`** und wählen Sie **`Rec 12 · 0-2-Left`** (`167,5 s`, `110 Hz DBS`).
2. Beachten Sie den regelmäßigen kardialen QRS-Rhythmus bei `75,7 bpm` (`Autokorr. = 0,600`, `RR-CV = 0,063`), der im Rohspektrum scharfe `4–15 Hz`-Oberwellenkämme ohne langsame Bewegungs- oder Driftbuckel erzeugt.
3. In der 4-spaltigen Werkzeugleiste unter **`Artefaktbereinigung (sequenziell)`** (mit standardmäßig aktiviertem phasenfreiem **`Bandpassfilter`** `1,0–100,0 Hz`):
    - Aktivieren Sie **`EKG-Artefaktbereinigung (PATS)`** und klappen Sie den `PATS`-Inspektor auf, um alle 3 bestandenen Screening-Stufen, Rohsignal vs. bereinigtes Signal (`−66,2 %` Varianzreduktion), das QRS-Template, das Welch-PSD (vollständige Eliminierung der EKG-Oberwellen auf eine glatte `1/f`-Basislinie bei Erhalt des `+6,1 dB`-Beta-Peaks bei `22,7 Hz`) sowie den **`Spektrogramm-Vergleich (Vorher vs. Nachher)`** zu prüfen.

### 2B. `PARRM`-Bereinigung schmalbandiger Stimulationsartefakte
1. Bleiben Sie auf **`Rec 12 · 0-2-Left`** (`110 Hz DBS` In-Band-Stimulationslinie).
2. Aktivieren Sie **`Stim.-Artefaktbereinigung (PARRM)`** in der **`Artefaktbereinigung (sequenziell)`** und klappen Sie die `PARRM`-Ansicht auf, um die sub-sample-genaue periodische Oberwellensubtraktion ohne Notch-Filter-Phasenringing zu inspizieren.

### 2C. `mA`-Stufentitration unter aktiver THS & Dosis-Wirkungs-Kurve (`Rec 1 · 0-2-Left` & `Rec 2 · 1-3-Right`)
1. Wählen Sie **`Rec 1 · 0-2-Left`** (`354,2 s`, `125 Hz DBS`) oder **`Rec 2 · 1-3-Right`** (`270,5 s`, `125 Hz DBS`) aus den 12 gebündelten unilateralen `BrainSense Streaming`-Titrationsaufnahmen.
2. Scrollen Sie zu **`Stimulationstitration & Dosis-Wirkungs-Kurve`** und vergleichen Sie die beiden synchronisierten Reiter für **`Rec 1 · Left` (`10` Stufen `0,00 → 3,50 mA`, `91,1 %` Spitzensuppression, I<sub>min</sub> = 1,00 mA, I<sub>max</sub> = 2,00 mA)** und **`Rec 2 · Right` (`7` Stufen `0,00 → 2,50 mA`, `93,5 %` Spitzensuppression, I<sub>min</sub> = 1,00 mA, I<sub>max</sub> = 1,50 mA)**:
    - **Reiter 1 (`2 Hz On-Chip LFP [a.u. · 256-pt FFT]`):** Berechnet unverzerrte **Mittelwerte ± SEM** je Stufe nach Verwerfen der Schalttransienten (Stufenmedian im Hover-Tooltip).
    - **Reiter 2 (`250 Hz Sensing Time-Domain LFP [µV_rms]`):** Wertet eingeschwungene Plateaus über gleitende `1,0 s`-RMS-Fenster aus (`1,5 s` Einschwingtransienten nach Amplitudenwechsel werden verworfen) und rechnet `µV_rms`-Landmarken in äquivalente Percept-`a.u.`-Schwellen um.
3. Testen Sie unter **I<sub>min</sub> / I<sub>max</sub>-Strategie** den Wechsel zwischen **`LFP Curve Landmarks`** (`ED20`-Beginn / `ED75`-Knie), **Peak Suppression Step as I<sub>max</sub>** und **`Manual Clinician Step Selection`**.

---

## Schritt 3 — Visiten 1–3 zusammengeführt: Chronische LFP-Timeline & Adaptive THS (`aDBS`)

Wechseln Sie zu **`LFP-Timeline`** (`Chronische LFP-Timeline (Trend-Logs)` – oder klicken Sie auf das Workflow-Profil **`Ambulanz-Verlaufskontrolle`**), um alle **6 zusammenhängenden Therapieabschnitte (`cDBS <-> Dual-Threshold Direct aDBS`)** über den 7-monatigen Beobachtungszeitraum zu analysieren:

| Zeitabschnitt | Therapiemodus | Klinische Beobachtung im Verlauf |
|---|---|---|
| **08. Jan. – 15. Jan. (Visite 1)** | Reine `Gruppe A` **`cDBS`** (`3,30 -> 3,80 mA` L / `2,30 mA` R) | Konstante Stromkurve (`mA`) bei gleichzeitigen nachmittäglichen **`Wearing-Off`**-LFP-Anstiegen und `Medication`-Ereignismarkern – klinische Motivation für Closed-Loop-Therapie. |
| **01. Apr. – 04. Apr. `16:24 UTC`** | Prä-Visite-2 **`cDBS`**-Vorlauf | `~3,4` Tage konstante Open-Loop-Stimulation unmittelbar vor dem Ambulanztermin. |
| **04. Apr. `16:24 UTC` – 15. Apr.** | Ambulante Aktivierung **`Dual-Threshold aDBS`** (`Gruppe D`) | Übergang in die geschlossene Regelung (`Links 2,50–4,00 mA` `[382, 969] a.u.`; `Rechts 1,30–3,30 mA` konservativ weit `[709, 2.003] a.u.`) mit blauer Hintergrundschattierung und dynamischer `mA`-Nachführung. |
| **01. Jul. – 08. Jul. `09:00 UTC`** | Rekalibrierte **`Dual-Threshold aDBS`** | Enger gefasste Schwellen ab Visite 3 (`Links [409, 1.100] a.u.`, `Rechts [305, 951] a.u.`) mit aktiver Anpassung an Tagesschwankungen (`> 40 %` Tagesauslenkungen rechts). |
| **08. Jul. `09:00` – 10. Jul. `09:00 UTC`** | **`48 h` ambulanter `cDBS`-Rückwechsel** | Nach einem dokumentierten **`Dyskinesia`**-Ereignis wechselt der Patient per Patienten-Therapiegerät für 48 Stunden in `Gruppe A` (`cDBS`: unbeschattetes Intervall, konstante `mA`, ausgeblendete Schwellen) und kehrt anschließend in `Gruppe D` (`aDBS`) zurück. |
| **10. Jul. `09:00` – 15. Jul.** | Fortgesetzte **`Dual-Threshold aDBS`** | Regelgerechte geschlossene Dual-Threshold-Nachführung bis zum Auslesetermin bei Visite 3. |

Scrollen Sie innerhalb von **Chronische LFP-Timeline** weiter nach unten, um folgende Zusatzmodule zu prüfen:

- **aDBS-Schwellenwert-Aufenthaltsdauer & Open-Loop-Basisquantile:** Vergleichen Sie die beobachtete Hardware-Zonenverweildauer in `Wachzeit tagsüber (08:00–22:00)` vs. `Nachtschlaf (22:00–08:00)` über konfigurierte **Obere / Untere LFP-Schwellen** (`UpperLfpThreshold` und `LowerLfpThreshold` in `Groups` / `SensingConfig`, in `Percept LFP a.u.`, wobei `1 LSB ≈ 0,01 µV²`; Medtronic plc, `UC202012929dEN`; Stanslaski et al., 2024). In nicht konfigurierten Open-Loop-`cDBS`-Abschnitten zeigt CommonSense rein deskriptive Basisquantile (`Wach-P25 / P50 / P75` sowie nächtliche Absenkung) statt einer tautologischen Perzentil-Simulation; optionale statische **`Eigene Referenz`**-Grenzen sind ausdrücklich als historische Bin-Auszählung ohne Closed-Loop-Rückkopplungsmodell ausgewiesen.
- **24-Stunden-Zirkadiane LFP-Heatmap:** Bestätigen Sie die physiologische nächtliche Beta-Suppression (`00:00–06:00` ggü. `08:00–20:00`; van Rheede et al., 2022).
- **Peri-Ereignis-LFP-Antwort (`-30` bis `+90 Min.`):** Quantifizieren Sie den postmedikamentösen LFP-Abfall ausgerichtet auf patientendokumentierte `Medication`-Ereignisse (Feldmann et al., 2021).
- **Patientenereignis-Frequenzspektren (`256-pt FFT`):** Überlagern Sie vollständige `0–96,68 Hz`-Spektren (`µVp`-Spitzenbetrag, `LFP-Ereignis-Snapshots (Events)`) für `Wearing-Off`, `Good Motor State` und `Dyskinesia` (18 enthaltene FFT-Snapshots; `Medication`-Einträge sind reine Zeitstempel-Marker für die Peri-Ereignis-LFP-Antwort oben).

---

## Schritt 4 — Sitzungs-Snapshot, Zusammenfassungsbericht oder Parameter-Zusammenfassung exportieren

1. Schalten Sie unten in der linken Seitenleiste testweise den **`Farbsicherer Modus`** ein, um die farbsichere (Deuteranopie-/Protanopie-geeignete) semantische Okabe-Ito-Farbcodierung (Wong, 2011) sowie `Cividis`-2D-Heatmaps (Nuñez et al., 2018) zu prüfen.
2. Scrollen Sie am Ende des Arbeitsbereichs zum Abschnitt **`Zusammenfassenden Bericht & Sitzungs-Snapshot exportieren`**:
    - Laden Sie über **`Sitzungs-Snapshot exportieren (.json — in App wiederladbar)`** ein kompaktes Zustandspaket inklusive aller Filter-, Artefaktbereinigungs- und Schwelleneinstellungen herunter.
    - Erstellen Sie über **`Schreibgeschützten Zusammenfassungsbericht exportieren (.html)`** einen eigenständigen interaktiven Zusammenfassungsbericht für das interdisziplinäre THS-Board.
    - Öffnen Sie optional **`Datenzusammenfassung (EN / DE / 中文)`**, um umbrochene modalitätsübergreifende Stimulations-, Sensing-, Titrations- und Impedanzwerte auf Englisch, Deutsch oder Vereinfachtem Chinesisch zu prüfen oder zu kopieren.

---

## Literatur

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
3. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
4. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169); **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
5. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
6. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
7. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
8. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
9. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
10. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
11. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
12. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
13. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618); **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
