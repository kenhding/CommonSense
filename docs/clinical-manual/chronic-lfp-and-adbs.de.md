# Chronische LFP-Timeline & Adaptive THS (`aDBS`)

Das Modul **Chronische LFP-Timeline** (**`LFP-Timeline`** / `Chronische LFP-Timeline (Trend-Logs)`) analysiert ambulante **10-Minuten-`LFPTrendLogs`** (`LFP-Trend-Logs`), **Stimulationsamplituden-Verläufe (`mA`)**, **patientendokumentierte Ereignisse** sowie **`LfpFrequencySnapshotEvents`** (`LFP-Ereignis-Snapshots (Events)`), die der Percept™-IPG im häuslichen Alltag über Wochen bis Monate kontinuierlich aufzeichnet.

---

## 1. Bilateraler 10-Minuten-LFP- & Stimulationsamplituden-Verlauf

Für jede Hemisphäre (Links und Rechts) synchronisiert CommonSense die chronische LFP-Bandleistung (**`Percept LFP LSB / a.u.`**, aufsummiert über alle FFT-Bins innerhalb des ärztlich gewählten `5 Hz`-Bands `FOI ± 2,5 Hz`, wobei **`1 LSB ≈ 0,01 µV²`** gilt; Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021) mit der zeitgleich abgegebenen Stimulationsstromstärke (`mA`) und den programmierten Therapiegruppen (`Gruppen A–D`) über eine kompakte **5-spaltige Timeline-Werkzeugleiste** (`Umfang / Episodenvergleich`, `Zeitfenster`, `Datenfilter`, `Ereignismarker` und `Diagrammebenen`):

- **Lückentreue Längsschnittdarstellung & Mehrtagelücken-Kompression:** Auslesepausen zwischen Ambulanzvisiten (standardmäßig ab `> 4,0 h` Sitzungslücke) werden sauber über `NaN`-/ `None`-Lückenmarker getrennt statt durch irreführende Verbindungsgeraden überbrückt; über **`Diagrammebenen` -> `Collapse multi-day gaps (>48h)`** lassen sich mehrmonatige Pausen zwischen Visiten kompakt auf einer Achse zusammenziehen.
- **Zensierte Messwerte & Ausreißerschutz:** Durch die Firmware zensierte oder bereichsüberschreitende Intervalle (`< 0`, `4,294,967,295` oder `71,582,788`, geschrieben während Stimulations-Blanking, Verstärkersättigung, Ladevorgängen oder unilateralem Sensing; Medtronic plc, `UC202012929dEN`, S. 22) werden automatisch ausgeschlossen; **`Datenfilter`** bietet zusätzlich einen Datumszuschnitt sowie eine optionale **`Ausreißerbereinigung` (`1,5× IQR`-Grenze)**, um kurze Bewegungsspitzen zu unterdrücken, ohne echte *Wearing-Off*-Anstiege zu verfälschen.
- **Gleitender Trend & Ebenensteuerung:** Über **`Diagrammebenen`** schalten Sie den gleitenden **`24 h`-Trend**, **`Obere / Untere LFP-Schwellen`** (*Upper / Lower LFP Thresholds*), Stimulationsamplituden-Teilgrafiken sowie den interaktiven unteren **Zeitachsen-Schieberegler (`Timeline scrubber`)** direkt ein oder aus.

### Automatische Epochenerkennung: `cDBS` vs. `Dual-Threshold aDBS`

Patientinnen und Patienten wechseln häufig zwischen **kontinuierlicher THS (`cDBS`)** und **adaptiver THS (`aDBS`)** – entweder im Rahmen einer Ambulanzvisite (`GroupHistory`) oder zu Hause über das Patienten-Therapiegerät. CommonSense ermittelt für jeden einzelnen 10-Minuten-Zeitstempel den exakt aktiven Therapiemodus:

| Aktiver Therapiestatus | Visuelle Kodierung in der `LFP-Timeline` | Klinische Bedeutung |
|---|---|---|
| **Aktive `aDBS` (`Single-` oder `Dual-Threshold`)** | Dezente klinisch-blaue Hintergrundfläche (`#E8F0FE`) + gestrichelte smaragdgrüne **obere (`P_high`, `#047857`)** & gepunktete blaugrüne **untere (`P_low`, `#0D9488`)** Schwellenlinie + dynamische `mA`-Spur | Der Closed-Loop-Regler passt den Stimulationsstrom aktiv zwischen I<sub>min</sub> und I<sub>max</sub> in Reaktion auf die LFP-Bandleistung an (gleitender Trend `#0B57D0` Links / `#BE123C` Rechts). |
| **Reine `cDBS` (oder ambulanter `cDBS`-Fallback)** | Unbeschatteter weißer Hintergrund + ausgeblendete `aDBS`-Schwellenlinien + flache konstante `mA`-Spur | Der IPG gibt konstanten Open-Loop-Strom ab (z. B. `cDBS`-Baseline-Phase oder patientenseitiger Rückwechsel nach Dyskinesie). |
| **Komprimierte Besuchslücke zwischen Visiten (`> 48 h`)** | Neutrales Schiefergrau (`#F1F5F9`) mit gestrichelten Randlinien (`#94A3B8`) | Trennt unaufgezeichnete Pausen zwischen Ambulanzterminen optisch eindeutig von aktiven blauen `aDBS`-Epochen. |
| **Visitenübergreifende `FOI`- oder Kontakt-Umprogrammierung** | Vertikale gestrichelte Epochengrenze + **Sensing-Umprogrammier-Hinweisbanner** | Weist darauf hin, dass Sensing-Kontaktpaar (z. B. `0–3 -> 1–3`) oder Mittenfrequenz (`FOI Hz`) zwischen zwei Visiten geändert wurden, sodass rohe `a.u.`-Amplituden vor und nach der Grenze nicht direkt gleichgesetzt werden dürfen. |

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/chronic_adbs_timeline.svg" alt="Chronische LFP-Timeline und Dual-Threshold Adaptive THS">
  </div>
  <figcaption>
    <strong>Abbildung 1 · Mehrvisiten-10-Minuten-LFP-Trend &amp; Closed-Loop-Stimulationsverlauf.</strong>
    Klinisch-blau hinterlegte Abschnitte (<code>#E8F0FE</code>) kennzeichnen aktive <code>Dual-Threshold-aDBS</code>-Epochen, begrenzt durch die gestrichelte smaragdgrüne obere (<code>P_high</code>) und gepunktete blaugrüne untere (<code>P_low</code>) Percept-<code>a.u.</code>-Schwelle bei dynamischer <code>mA</code>-Anpassung; unbeschattete Bereiche entsprechen einer konstanten Open-Loop-<code>cDBS</code>-Baseline oder einem patientenseitigen Rückwechsel.
  </figcaption>
</figure>

---

## 2. `aDBS`-Zonen-Aufenthaltsdauer & Schwellenwert-Simulator

Direkt unterhalb der chronischen Timeline quantifiziert dieses Modul das Regelverhalten der geschlossenen Schleife und unterstützt die Kalibrierung von **Dual-Threshold**- oder **Single-Threshold**-Grenzen am Percept™:

- **Zuordnung zu den Percept™-JSON-Feldern (`Obere / Untere LFP-Schwellen`):** Die in der Oberfläche ausgewiesenen **Oberen / Unteren LFP-Schwellen** (*Upper / Lower LFP Thresholds*; `P_high` und `P_low` in `Percept LFP a.u.`) entsprechen direkt den Feldern **`UpperLfpThreshold`** und **`LowerLfpThreshold`** in der Dual-Threshold-`aDBS`-Konfiguration (`Groups` / `SensingConfig`) der Percept™-`.json`-Datei. Sind `UpperLfpThreshold` und `LowerLfpThreshold` in der `.json`-Sitzung nicht konfiguriert (etwa während einer reinen Open-Loop-`cDBS`-Baseline-Phase), greift CommonSense automatisch auf empirische Referenzgrenzen der **Wachzeit tagsüber (`08:00–22:00`) bei `P75` (Oben) und `P25` (Unten)** zurück, damit die physiologische nächtliche Beta-Suppression im Schlaf die Tageskalibrierung nicht verzerrt.

### Schwellenwert-Aufenthaltsdauer (`Alle 24 h` vs. `Wachzeit tagsüber 08:00–22:00`)

CommonSense berechnet den prozentualen Anteil gültiger 10-Minuten-Intervalle in jeder Schwellenzone getrennt für **Alle 24 Stunden** sowie für die **Wachzeit tagsüber (`08:00–22:00`, Standard)**:

1. **Oberhalb der oberen Schwelle (`> P_high`):** Höhere gemessene LFP-Leistung relativ zur konfigurierten Schwelle.
2. **Zwischen den Schwellen (`P_low` bis `P_high`):** Gemessene LFP-Leistung innerhalb des konfigurierten Intervalls.
3. **Unterhalb der unteren Schwelle (`< P_low`):** Niedrigere gemessene LFP-Leistung relativ zur konfigurierten Schwelle.

Diese Prozentwerte beschreiben die erfasste LFP-Leistung, nicht einen klinisch beobachteten Medikamenten-ON/OFF-Zustand oder Schlaf. Bei einem direkten Dual-Threshold-Regler steuert Leistung oberhalb bzw. unterhalb der Schwelle den Strom in Richtung I<sub>max</sub> bzw. I<sub>min</sub>; bewerten Sie die Ergebnisse stets im Zusammenhang mit dem tatsächlich programmierten Modus.

!!! tip "Uhrzeitbasierter Tagesfilter (`08:00–22:00`)"
    Der Standardfilter `08:00–22:00` wählt Messwerte ausschließlich anhand der lokalen Uhrzeit aus. Er erkennt weder Wachheit noch Schlaf. Tages- und 24-Stunden-Verteilungen können voneinander abweichen; vergleichen Sie beide Ansichten und interpretieren Sie diese gemeinsam mit dem dokumentierten Schlaf- und Medikationsplan. Der Rechner schlägt empirische Perzentile vor, keine validierten patientenspezifischen Therapieschwellen.

### Interaktiver Perzentil-Simulator (`P25` / `P75`)
Passen Sie die Schieberegler für das **untere Perzentil** (Standard `P25`) und **obere Perzentil** (Standard `P75`) an, um vorgeschlagene Percept-`a.u.`-Schwellen direkt auf der empirischen Tages-LFP-Verteilung zu prüfen, bevor Sie diese am Arztprogrammiergerät programmieren.

---

## 3. 24-Stunden-Zirkadiane LFP-Heatmap

Aktivieren Sie **`Zirkadiane LFP-Heatmap`** unter **Zusätzliche Analysen einblenden** innerhalb von **`LFP-Timeline`**, um mehrtägige `LFPTrendLogs` auf eine `Datum × Uhrzeit (00:00–23:50)`-Matrix abzubilden:

- **Layout-, Raster- & Medikationsplan-Steuerung:** Wechseln Sie zwischen **`Kompakt — Ausgeblendete Lücken`** (`Compact — Collapsed Gaps`) und **`Durchgehendes Kalenderraster`** (`Continuous Calendar Grid`), wählen Sie die zeitliche Auflösung (`10`, `15`, `30` oder `60 Min.`-Intervalle), blenden Sie die Summenkurve **`24-Stunden-Tagesprofil (LFP & Stimulation)`** ein und überlagern Sie geplante Einnahmezeiten über **`Tägliches Medikationsschema (HH:MM)`**.
- **Tag-Nacht-Modulationsindex (`prepare_circadian_actigraphy_heatmap`):** Berechnet automatisch **`day_median` (`08:00–20:00`)**, **`night_median` (`00:00–06:00`)** sowie die **`% Tag-Nacht-Differenz`** (`100 × [Day − Night] / |Night|`) über alle gültigen Intervalle (van Rheede et al., *npj Parkinson's Dis.* 2022).
- **Klinische Interpretation:**
    - Eine positive Tag-Nacht-Differenz spiegelt die physiologische Beta-Anhebung am Tag relativ zur nächtlichen Schlafsuppression wider (van Rheede et al., 2022), wenngleich eine zeitliche Schwankung allein noch keine Eignung für `aDBS` begründet.
    - Ein flaches oder invertiertes Muster gibt Anlass zur Überprüfung der Ableitqualität (etwa auf unmaskierte kardiale EKG-Einstreuungen), der Stimulationseinstellungen, der Einnahmezeiten und der Schlafprotokolle; die Heatmap allein identifiziert die Ursache nicht.

---

## 4. Peri-Ereignis-LFP-Verlauf (`-30` bis `+90 Min.` Standard)

Sobald Patientinnen und Patienten klinische Ereignisse am Patienten-Therapiegerät dokumentieren (wie **`Medication` / *Medikament***, **`Wearing-Off`**, **`Dyskinesia`** oder **`Tremor`**):

- Richtet CommonSense alle passenden chronischen LFP-Verläufe auf den Ereigniszeitpunkt (`t = 0 Min.`) über einen anpassbaren Peri-Ereignis-Horizont aus (Standard **`-30 bis +90 Min.`**, alternativ wählbar **`-30 bis +60`**, **`-40 bis +120`**, **`-60 bis +180`** sowie **`-60 bis +240 Min.`** zur Erfassung eines vollständigen 4-Stunden-Levodopa-Zyklus).
- Vergleicht das LFP im **Prä-Ereignis-Basisfenster (`-10..0 Min.`)** mit dem **Post-Ereignis-Fenster (`+30..+70 Min.`)** (Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021). Die robuste Darstellung zeigt die ereignisweise Mediankurve mit einem **schattierten `P25–P75`-Interquartilband**, während `Mittelwert ± 1 SEM` die parametrische Unsicherheit (`SD / √N`) um die Mittelwertkurve abbildet. Ereignisassoziierte Änderungen allein belegen keinen kausalen Medikamenteneffekt.

---

## 5. Patientenereignis-Frequenzspektren (`LfpFrequencySnapshotEvents`)

Bei jedem über die Percept™-Patienten-App ausgelösten Ereignis speichert der IPG ein On-Chip-Leistungsspektrum (`0–96,68 Hz` in **Spitzen-Mikrovolt `µVp`**, `FFTBinData`) über die aktiven Sensing-Kanäle (Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021):

- **Modusspezifische Hardware-FFT-Auflösung:** Erkennt und visualisiert automatisch sowohl **`256-Punkt`-Snapshots (`0,98 Hz/Bin`, `99` Bins)** aus den Betriebsarten **Sensing Only**, **Dual-Threshold `aDBS`** und **Single-Threshold Inverse** als auch **`64-Punkt`-Snapshots (`3,91 Hz/Bin`, `25` Bins)** aus dem schnellen **Single-Threshold `aDBS`**-Modus – jeweils sowohl auf Percept™ PC (`B35200`) als auch auf Percept™ RC (`B35300`) (Medtronic plc, `UC202012929dEN`, Tabelle 1; Busch et al., *Brain Stimul.* 2024).
- **Zustandsübergreifender Spektralvergleich:** Überlagern Sie mehrere Ereignistypen (z. B. **`Wearing-Off`** vs. **`Good Motor State`** vs. **`Dyskinesia`**), um zu prüfen, ob das programmierte `±2,5 Hz`-`aDBS`-Überwachungsband (`FOI`) zentriert über dem zustandsreaktiven Spektralpeak liegt und den steilen Anti-Aliasing-Abfall des Eingangsfilters oberhalb von `96,68 Hz` meidet.

---

## Literatur

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
4. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
5. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
6. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
7. **Kühn AA, Kupsch A, Schneider GH, Brown P.** (2006). *Reduction in subthalamic 8–35 Hz oscillatory activity correlates with clinical improvement in Parkinson's disease.* **European Journal of Neuroscience**, 23(7), 1956–1960. DOI: [10.1111/j.1460-9568.2006.04717.x](https://doi.org/10.1111/j.1460-9568.2006.04717.x).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
