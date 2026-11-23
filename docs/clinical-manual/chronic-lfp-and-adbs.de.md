# Chronische LFP-Timeline & Adaptive THS (`aDBS`)

Das Modul **Chronische LFP-Timeline** (**`LFP-Timeline`** / `Chronische LFP-Timeline (Trend-Logs)`) analysiert ambulante **10-Minuten-`LFPTrendLogs`** (`LFP-Trend-Logs`), **Stimulationsamplituden-Verläufe (`mA`)**, **patientendokumentierte Ereignisse** sowie **`LfpFrequencySnapshotEvents`** (`LFP-Ereignis-Snapshots (Events)`), die der Percept™-IPG im häuslichen Alltag über Wochen bis Monate kontinuierlich aufzeichnet.

---

## 1. Bilateraler 10-Minuten-LFP- & Stimulationsamplituden-Verlauf

Für jede Hemisphäre (Links und Rechts) synchronisiert CommonSense die chronische LFP-Bandleistung (**`Percept LFP LSB / a.u.`**, aufsummiert über alle FFT-Bins innerhalb des ärztlich gewählten `5 Hz`-Bands `FOI ± 2,5 Hz`, wobei **`1 LSB ≈ 0,01 µV²`** gilt; Medtronic plc, `UC202012929dEN`; Thenaisie et al., 2021) mit der zeitgleich abgegebenen Stimulationsstromstärke (`mA`) und den programmierten Therapiegruppen (`Gruppen A–D`) über eine kompakte **5-spaltige Timeline-Werkzeugleiste** (`Umfang / Episodenvergleich`, `Zeitfenster`, `Datenfilter`, `Ereignismarker` und `Diagrammebenen`):

- **Lückentreue Längsschnittdarstellung & Mehrtagelücken-Kompression:** Auslesepausen zwischen Ambulanzvisiten (standardmäßig ab `> 4,0 h` Sitzungslücke) werden sauber über `NaN`-/ `None`-Lückenmarker getrennt statt durch irreführende Verbindungsgeraden überbrückt; über **`Diagrammebenen` -> `Collapse multi-day gaps (>48h)`** lassen sich mehrmonatige Pausen zwischen Visiten kompakt auf einer Achse zusammenziehen.
- **Zensierte Messwerte & Ausreißerschutz:** Durch die Firmware zensierte oder bereichsüberschreitende Intervalle (`< 0`, `4,294,967,295` oder `71,582,788`, geschrieben während Stimulations-Blanking, Verstärkersättigung, Ladevorgängen oder unilateralem Sensing; Medtronic plc, `UC202012929dEN`, S. 22) werden automatisch ausgeschlossen; **`Datenfilter`** bietet zusätzlich einen Datumszuschnitt sowie eine optionale **`Ausreißerbereinigung` (`1,5× IQR`-Grenze)**, um kurze Bewegungsspitzen zu unterdrücken, ohne echte *Wearing-Off*-Anstiege zu verfälschen.
- **Gleitender Trend & Ebenensteuerung:** Über **`Diagrammebenen`** schalten Sie den gleitenden **`24 h`-Trend**, **`Obere / Untere LFP-Schwellen`** (*Upper / Lower LFP Thresholds*), **`Adaptive Amplitudengrenzen anzeigen (Imin / Imax)`** (optionale, zeitgenau gestufte `I_max(t)`-Obergrenzen- und `I_min(t)`-Untergrenzenlinien während aktiver `aDBS`-Intervalle im Amplituden-Subplot und Episodenvergleich), Stimulationsamplituden-Teilgrafiken sowie den interaktiven unteren **Zeitachsen-Schieberegler (`Timeline scrubber`)** direkt ein oder aus.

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
    <img src="../../../assets/figures/chronic_adbs_timeline.svg" alt="Chronische LFP-Timeline und Dual-Threshold Adaptive THS">
  </div>
  <figcaption>
    <strong>Abbildung 1 · Mehrvisiten-10-Minuten-LFP-Trend &amp; Closed-Loop-Stimulationsverlauf.</strong>
    Klinisch-blau hinterlegte Abschnitte (<code>#E8F0FE</code>) kennzeichnen aktive <code>Dual-Threshold-aDBS</code>-Epochen, begrenzt durch die gestrichelte smaragdgrüne obere (<code>P_high</code>) und gepunktete blaugrüne untere (<code>P_low</code>) Percept-<code>a.u.</code>-Schwelle bei dynamischer <code>mA</code>-Anpassung; unbeschattete Bereiche entsprechen einer konstanten Open-Loop-<code>cDBS</code>-Baseline oder einem patientenseitigen Rückwechsel.
  </figcaption>
</figure>

---

## 2. Angedockte Analyse-Leiste & Dual-Threshold-Zonenverweildauer

Direkt unterhalb der chronischen Timeline befindet sich die **angedockte Analyse-Leiste** (`Schwellen-Aufenthaltsdauer & Ausgang` | `Peri-Ereignis-Antwort` | `Zirkadiane Heatmap` | `Ereignis-Spektrum` + `Ausblenden`), die die Hauptansicht standardmäßig schlank hält und Detailanalysen per 1-Klick einblendet:

- **2-stufiges `Analyse-Zeitfenster` (Progressive Disclosure):** Wählen Sie **`Wie Zeitachse`** (*Match Timeline*; synchronisiert mit dem aktiven Zoom-/Datumsbereich und isoliert die letzte aktive `aDBS`-Epoche), **`Episode`** (einzelne zusammenhängende Aufzeichnungsepisode), **`aDBS-Episoden`** (`Adaptive ON Bout 1..N`) oder **`Benutzerdefiniert`** (`Start → Ende`-Zeitstempel).
- **Live-reaktiver `Schwellenquelle`-Umschalter & Open-Loop-`cDBS`-Basiskarte:** Wechseln Sie nahtlos zwischen **`IPG-Hardware`** (`UpperLfpThreshold` / `LowerLfpThreshold` aus `Groups` / `SensingConfig`), **`Patienten-aDBS-Gruppe`** (Referenz-Hardwaregrenzen einer anderen Episode) und **`Eigene Referenz`** (manuelle statische Referenzgrenzen). Bei reinen Open-Loop-Sitzungen ohne konfigurierte `aDBS`-Grenzen zeigt CommonSense standardmäßig **`Nicht konfiguriert`** als deskriptive **`Open-Loop-Stimulation — Adaptive Schwellen nicht konfiguriert`**-Karte mit **`Wach-P25` / `Wach-Median (P50)` (`IQR`) / `Wach-P75`** und **nächtlichem Median (`% ggü. Tag`)** — ohne tautologische Perzentil-Simulation. Jede Nicht-Hardware-Überlagerung (`Eigene Referenz` oder `Patienten-aDBS-Gruppe`) ist explizit als **Historische LFP-Bandverteilung (Nur Referenzüberlagerung — kein Closed-Loop-Modell)** gekennzeichnet, da eine Schwellenänderung Stimulation und LFP-Rückkopplung verändert.

### Zonenverweildauer, Tag-vs.-Nacht-Balken, Schlafzeitfenster & Punktgenaue `mA`-Ausgangskopplung

CommonSense richtet alle UTC-Zeitstempel (`...Z`) der Percept™-JSON-Dateien automatisch über `ProgrammerUtcOffset` an der lokalen Ortszeit aus (mit sicherem `UTC`-Fallback bei geschwärztem/fehlendem Offset sowie einer stadtbasierten **Anzeige-Zeitzone**-Auswahl in der Seitenleiste, die alle Modalitäten konsistent aktualisiert, ohne kanonische UTC-Rohdaten oder Snapshots zu verändern). Anhand der lokalen Uhrzeit berechnet CommonSense den prozentualen Anteil gültiger 10-Minuten-Intervalle getrennt für **Alle 24 Stunden**, die **Wachzeit tagsüber** (Standard `08:00–22:00`) sowie den **Nachtschlaf (`22:00–08:00`)** und stellt einen **kompakten 2-zeiligen Tag-vs.-Nacht-Stapelbalken gleicher Höhe (`11 px`)** samt **`Nacht XX.X%` direkt in den drei Zonen-KPI-Kacheln** dar:

1. **Oberhalb der oberen Schwelle (`> P_high`):** Höhere gemessene LFP-Leistung relativ zur Schwelle (treibt den Strom im direkten Dual-Threshold-Modus Richtung I<sub>max</sub>).
2. **Zwischen den Schwellen (`P_low` bis `P_high`):** Gemessene LFP-Leistung im Haltekorridor (der Echtzeit-Dual-Threshold-Regler hält den Strom konstant bei `ΔmA = 0`; Velisar et al., 2019; Stanslaski et al., 2024).
3. **Unterhalb der unteren Schwelle (`< P_low`):** Niedrigere gemessene LFP-Leistung relativ zur Schwelle (treibt den Strom Richtung I<sub>min</sub>).

- **Bearbeitbare Schlafzeiten & Geprüfter zirkadianer LFP-Trog-Fit (`Schlafzeiten`):** Über das Popover **`Schlafzeiten`** in der Werkzeugleiste lassen sich **`Aufwachzeit`** und **`Schlafenszeit`** (inkl. mitternachtsübergreifender Schichtpläne) direkt anpassen oder per **`Aus LFP schätzen`** mittels zirkulärem 2-Zustands-Trog-Fit über **`6–8 h` Kernschlafdauer** inkl. nicht-parametrischem `L5`-Nadir (`estimate_circadian_sleep_window`, nur akzeptiert bei `>= 3` Tagen, `>= 18/24` Uhrstunden, `R² >= 0,25` und `>= 15 %` Tages-Nacht-Abfall) automatisch ableiten.
- **Punktgenaue `mA`-Ausgangskopplung, Inline-Mikro-KDE & Mehr-Epochen-`I_max(t)`/`I_min(t)`-Auswertung (`amp_coupling`):** Bewertet jedes einzelne 10-Minuten-Intervall exakt gegen die zum jeweiligen Zeitpunkt aktiven Hardware-Grenzen `[I_min(t), I_max(t)]`, zeigt eine kompakte Inline-**Wach-mA-Verteilung** (Mikro-KDE von `I_min` links bis `I_max` rechts) mit geordneter **`I_min · Mitte · I_max`**-Aufteilung sowie **`?`**-Hover-/Fokus-Tooltips (inkl. Toleranzformel `τ = max(0,05 mA, 5 % der Spanne)` und 10-Minuten-Mittelwert-Hinweis), vergleicht den **mittleren Tageswach-Strom** mit dem **Nachtschlaf-Strom** (`Schlaf-mA Δ %`) und beschreibt faktische **Ausgangskopplungsmuster** (`ceiling_latch`, `floor_latch` oder `mixed_modulation`). Wurden Grenzen innerhalb des Fensters umprogrammiert (z. B. Absenkung von `I_max: 3,30 → 2,80 mA`), zeigt das Badge den gerichteten Übergang (`I_min · I_max 3,30 → 2,80 mA`) samt **Vorher-/Nachher-Aufschlüsselung (`Limit umprogrammiert:`)**; bei unvollständiger `GroupHistory` klinischer Exporte wird `I_max` niemals stillschweigend überschrieben, sondern über einen expliziten **`Limit-Herkunft:`**-Hinweis dokumentiert.
- **Ausnahmebasierte, strikt neutrale Signalbeobachtungen (`Halten ≥ 85 %`) & Klinische Patientennotiz:** Die Hinweise (**`Signalmuster:`** und **`Ausgangskopplungsmuster:`**) schildern rein physikalische Messbefunde **ohne präskriptive Umprogrammier-Anweisungen** und ohne die Balkenprozente zu wiederholen. **`Signalmuster:`** erscheint ausschließlich bei nicht offensichtlichen Ausnahmen — rein nächtlichen Fenstern (`n_awake = 0`), aktivem `closed_loop_adbs` mit `Halten ≥ 85 %` (Trennung zwischen **Breitem Totband / minimaler Modulation** und **Hoher 10-Min.-Halteband-Belegung bei aktiver subminütiger Modulation**) sowie kurzen Fenstern (`< 40 Min.`). Direkt unterhalb der Karten bietet **`Patienten- & klinische Kontextnotiz`** Symptom-Tags und ein Freitextfeld (im Session-Snapshot gespeichert, in HTML-Bericht & Arztbrief exportiert, beim Patientenwechsel gelöscht und streng von Zero-PHI-Fehlerberichten ausgeschlossen).
- **Gemischte `cDBS + aDBS`-Fenster-Stratifizierung:** Umfasst eine gewählte Episode oder ein benutzerdefiniertes Fenster sowohl Open-Loop-`cDBS`- als auch Closed-Loop-`aDBS`-Abschnitte (`operating_regime = "mixed_cdbs_adbs"`), weist CommonSense den exakten **Duty-Cycle-Split** (`adbs_duty_cycle_pct`), die reine Closed-Loop-Wachverweildauer (`contemporaneous_awake`) sowie getrennte Mittelwerte für **`adbs_awake_mean_ma`** vs. **`cdbs_awake_mean_ma`** aus.

!!! tip "Uhrzeitbasiertes Schlafzeitfenster & Anzeige-Zeitzone"
    Das Standardfenster `08:00–22:00` (bzw. ein manuell angepasster oder LFP-geschätzter Schlafplan) filtert Messwerte anhand der aufgelösten lokalen Uhrzeit (`Automatisch` aus `ProgrammerUtcOffset` oder manuelle Stadtauswahl in der Seitenleiste). Es ersetzt keine Schlafdiagnostik und keine klinische Symptomerfassung; interpretieren Sie alle Kennzahlen gemeinsam mit Schlafplan, Medikation und Patientennotiz. Basisquantile und statische Referenzüberlagerungen sind rein deskriptiv — keine validierten Schwellenwerte oder Closed-Loop-Vorhersagen.

---

## 3. 24-Stunden-Zirkadiane LFP-Heatmap

Wählen Sie **`Zirkadiane Heatmap`** in der angedockten Analyse-Leiste unterhalb von **`LFP-Timeline`**, um mehrtägige `LFPTrendLogs` auf eine `Datum × Uhrzeit (00:00–23:50)`-Matrix abzubilden:

- **Layout-, Raster- & Medikationsplan-Steuerung:** Wechseln Sie zwischen **`Kompakt — Ausgeblendete Lücken`** (`Compact — Collapsed Gaps`) und **`Durchgehendes Kalenderraster`** (`Continuous Calendar Grid`), wählen Sie die zeitliche Auflösung (`10`, `15`, `30` oder `60 Min.`-Intervalle), blenden Sie die Summenkurve **`24-Stunden-Tagesprofil (LFP & Stimulation)`** ein und überlagern Sie geplante Einnahmezeiten über **`Tägliches Medikationsschema (HH:MM)`**.
- **Tag-Nacht-Modulationsindex (`prepare_circadian_actigraphy_heatmap`):** Berechnet automatisch **`day_median` (`08:00–20:00`)**, **`night_median` (`00:00–06:00`)** sowie die **`% Tag-Nacht-Differenz`** (`100 × [Day − Night] / |Night|`) über alle gültigen Intervalle (van Rheede et al., *npj Parkinson's Dis.* 2022).
- **Zirkadiane & abschnittsübergreifende LFP- / Stimulations-Verteilungsverschiebungen (`compute_circadian_distribution_shifts`):** Stellt `P10–P90`-LFP-Quantile (`a.u.`) gepaarten Stimulationsquantilen (`mA`) über zusammenhängende **Verlaufsabschnitte (`> 24 h` Pause, Wachphase `08:00–22:00`)** sowie **5 anpassbare 24-Stunden-Zeitfenster (`Morgen 06–12`, `Nachmittag 12–18`, `Abend 18–22`, `Nacht 22–06`, `Wach 06–22`)** gegenüber und prüft automatisch auf Skalenkompatibilität (`scale_compatible`: Kontaktpaar, `FOI Hz`, `64-` vs. `256-Punkt`-FFT), um geschlossene `mA`-Suppression von echter Schwellendrift oder nachmittäglichen Wearing-off-Spitzen abzugrenzen.
- **Klinische Interpretation:**
    - Eine positive Tag-Nacht-Differenz spiegelt die physiologische Beta-Anhebung am Tag relativ zur nächtlichen Schlafsuppression wider (van Rheede et al., 2022), wenngleich eine zeitliche Schwankung allein noch keine Eignung für `aDBS` begründet.
    - Ein flaches oder invertiertes Muster gibt Anlass zur Überprüfung der Ableitqualität (etwa auf unmaskierte kardiale EKG-Einstreuungen), der Stimulationseinstellungen, der Einnahmezeiten und der Schlafprotokolle; die Heatmap allein identifiziert die Ursache nicht.

---

## 4. Peri-Ereignis-LFP-Verlauf (`-30` bis `+90 Min.` Standard)

Sobald Patientinnen und Patienten klinische Ereignisse am Patienten-Therapiegerät dokumentieren (wie **`Medication` / *Medikament***, **`Wearing-Off`**, **`Dyskinesia`** oder **`Tremor`**):

- Richtet CommonSense alle passenden chronischen LFP-Verläufe auf den Ereigniszeitpunkt (`t = 0 Min.`) über einen anpassbaren Peri-Ereignis-Horizont aus (Standard **`-30 bis +90 Min.`**, alternativ wählbar **`-30 bis +60`**, **`-40 bis +120`**, **`-60 bis +180`** sowie **`-60 bis +240 Min.`** zur Erfassung eines vollständigen 4-Stunden-Levodopa-Zyklus).
- Vergleicht das LFP im **Prä-Ereignis-Basisfenster (`-10..0 Min.`)** mit dem **Post-Ereignis-Fenster (`+30..+70 Min.`)** (Kühn et al., *Eur. J. Neurosci.* 2006; Feldmann et al., *Eur. J. Neurol.* 2021) – inklusive eigenständigem **Therapieregime-Filter** (`Alle Regime`, `Nur Open-Loop cDBS` oder `Nur Closed-Loop aDBS` über `regime_filter`). Die robuste Darstellung zeigt die ereignisweise Mediankurve mit einem **schattierten `P25–P75`-Interquartilband**, während `Mittelwert ± 1 SEM` die parametrische Unsicherheit (`SD / √N`) um die Mittelwertkurve abbildet. Ereignisassoziierte Änderungen allein belegen keinen kausalen Medikamenteneffekt.

---

## 5. Patientenereignis-Frequenzspektren (`LfpFrequencySnapshotEvents`)

Bei jedem über die Percept™-Patienten-App ausgelösten Ereignis speichert der IPG ein On-Chip-Leistungsspektrum (`0–96,68 Hz` in **Spitzen-Mikrovolt `µVp`**, `FFTBinData`) über die aktiven Sensing-Kanäle (Medtronic plc, `UC202012929dEN`; Thenaisie et al., *J. Neural Eng.* 2021):

- **Modusspezifische Hardware-FFT-Auflösung:** Erkennt und visualisiert automatisch sowohl **`256-Punkt`-Snapshots (`0,98 Hz/Bin`, `99` Bins)** aus den Betriebsarten **Sensing Only**, **Dual-Threshold `aDBS`** und **Single-Threshold Inverse** als auch **`64-Punkt`-Snapshots (`3,91 Hz/Bin`, `25` Bins)** aus dem schnellen **Single-Threshold `aDBS`**-Modus – jeweils sowohl auf Percept™ PC (`B35200`) als auch auf Percept™ RC (`B35300`) (Medtronic plc, `UC202012929dEN`, Tabelle 1; Busch et al., *Brain Stimul.* 2024).
- **Zustandsübergreifender Spektralvergleich:** Überlagern Sie mehrere Ereignistypen (z. B. **`Wearing-Off`** vs. **`Good Motor State`** vs. **`Dyskinesia`**), um zu prüfen, ob das programmierte `±2,5 Hz`-`aDBS`-Überwachungsband (`FOI`) zentriert über dem zustandsreaktiven Spektralpeak liegt und den steilen Anti-Aliasing-Abfall des Eingangsfilters oberhalb von `96,68 Hz` meidet.

---

## 6. Parameterreferenz der Chronischen Timeline (`dsp/timeline.py` & `PerceptSession`)

| Parameter | Standard | Einheit / Optionen | Klinische & Algorithmische Bedeutung |
|---|---|---|---|
| `gap_threshold_hours` | `0.5` (`4.0 h` Episodentrennung) | `Stunden` | Fügt `NaN`-Unterbrechungen bei Aufzeichnungslücken ein statt fehlende Werte linear zu verbinden. |
| `outlier_threshold` | `None` (`1.5` wenn aktiv) | `× IQR` | Optionaler Tukey-`1.5× IQR`-Filter gegen isolierte Bewegungsartefakte. |
| `awake_hours` | `(8, 22)` | `Uhrzeit (0–24)` | Zeitfenster für Tageswach-Verweildauer (`08:00–22:00`) vs. komplementären Nachtschlaf (`22:00–08:00`). |
| `lower_pct` / `upper_pct` | `25.0` / `75.0` | `Perzentil (%)` | Deskriptive Basis-LFP-Quantile (`P_low` / `P_high` in `Percept LFP a.u.`) in `propose_adbs_thresholds` (nicht-kausal). |
| `explicit_window` | `False` | `bool` | `False` (`Wie Zeitachse`) isoliert die letzte aktive `aDBS`-Epoche; `True` aktiviert die gemischte `cDBS + aDBS`-Stratifizierung. |
| `bin_minutes` | `10` | `10, 15, 30, 60 Min.` | Zeitrasterauflösung für `prepare_circadian_actigraphy_heatmap`. |
| `window_hours` | `06–12, 12–18, 18–22, 22–06, 06–22` | `dict[str, (int, int)]` | Anpassbare 24h-Zeitfenster (`morning`, `afternoon`, `evening`, `night` mit Mitternachtsübergang sowie `awake`) für `compute_circadian_distribution_shifts` und den Filter `Zeitfenster`. |
| `window_min` / `pre_window_min` / `post_window_min` | `(-30, 90)` / `(-10, 0)` / `(30, 70)` | `Minuten` | Ausrichtungshorizont, Basisfenster und Post-Ereignis-Fenster in `compute_event_triggered_lfp_response`. |
| `regime_filter` | `"all"` | `"all"`, `"cdbs"`, `"adbs"` | Stratifiziert Peri-Ereignis-Antworten nach Open-Loop- vs. Closed-Loop-Betrieb. |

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
9. **Velisar A, Syrkin-Nikolau J, Blumenfeld Z, et al.** (2019). *Dual threshold neural closed loop deep brain stimulation in Parkinson disease patients.* **Brain Stimulation**, 12(4), 868–876. DOI: [10.1016/j.brs.2019.02.020](https://doi.org/10.1016/j.brs.2019.02.020).
