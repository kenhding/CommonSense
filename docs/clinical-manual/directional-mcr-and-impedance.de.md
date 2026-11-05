# Direktionales Kontaktranking (`MCR`) & Elektrodenimpedanz

Die postoperative direktionale Kontaktkartierung an **SenSight™-`1-3-3-1`-Elektroden (`B33005` / `B33015`)** umfasst **8 physische Kontakte (`0, 1A, 1B, 1C, 2A, 2B, 2C, 3`)** sowie **15 bipolare Survey-Kanäle pro Hemisphäre**. CommonSense überführt eine stimulationsfreie **`BrainSense™ Survey`**-Messung (**`BrainSense Survey (Zeitbereich)`**, `LFPMontage`), ein **`Indefinite Streaming`** oder einen **Kalibrierungstest** (`Kalibrierungstests`) direkt in ein räumliches Kontaktranking, eine `5 %`-quantisierte direktionale Stromaufteilung (*Current Steering*) sowie eine Hardware-kompatible Medtronic-Percept™-Sensing-Empfehlung.

---

## 1. Direktionales Kontaktranking (`MCR`) — 4-Reiter-Arbeitsbereich & Projektionsmethoden

### Interaktive Nutzung von `MCR` in CommonSense
1. Wählen Sie unter **Datenmodalitäten auswählen** **`BrainSense Survey`** (bzw. **`Indefinite Streaming`** oder **`Kalibrierungstests`**) – oder klicken Sie in der Leiste `Klinisches Ambulanz-Workflow-Profil` auf **`Initiale Monopolare Kontaktprüfung`** – und aktivieren Sie unter **Zusätzliche Analysen einblenden** die Option **`Monopolares Kontaktranking (MCR) & Elektrodenkarte`**. *(Bei `BrainSense Survey` führt **`Zugehörige Survey-Durchgänge automatisch mitwählen (3-Pass-Sitzung)`** die aufeinanderfolgenden Teilmessungen automatisch zur vollständigen `15-Kanal`-Montage je Hemisphäre zusammen.)*
2. **Oberes Popover `Ziel-Biomarker & Umfang`:** Wählen Sie das **Ziel-Frequenzband** (`Beta 13–30 Hz` als UI-Standard, `Erweitertes Beta 13–35 Hz` entsprechend dem `13–35 Hz`-Beta-Band in Strelow 2022 / Busch 2023 / Behnke 2025, `Theta–Alpha 4–12 Hz`, `Theta 4–8 Hz`, `Schmalband-Gamma 60–90 Hz` oder `Benutzerdefiniertes Band Hz`), die **Projektionsmethode** (**`Methodenübereinstimmung`** über alle zulässigen publizierten direktionalen Schätzer, **`Behnke-Inversquadrat (1/d², 2025)`**, **`Strelow-gewichtete Beta-Schätzung (1/d, 2022)`**, **`Busch-Frequenzquotienten-Projektion (2023)`** oder **`Ringkontakt-Rangfolge (Strelow-abgeleitete Endpunkt-1/d)`** für zylindrische 4-Ring-Elektroden und reine Ring-Surveys) sowie den **primären Ranking-Biomarker** (periodische Peak-Prominenz über **Aperiodische (`1/f`-) & Peak-Anpassung** [`FOOOF` / `specparam`, Donoghue et al., *Nat. Neurosci.* 2020; optionale **BIC-Peak-Modellselektion** über `ms-specparam`, Wilson et al., *Imaging Neurosci.* 2024] als Standard – in `dB` über dem `1/f`-Hintergrund [`1,0 dB = 0,10` `log10`-Einheiten] – ggü. `Raw Band Power`).
3. **Klinische MCR-Übersichtskarte:** Erfassen Sie auf einen Blick **Kandidat Rang `#1`**, **Alternativkontakt Rang `#2`**, **Fensterstabilität & Methodenübereinstimmung** (zeigt `3/3 Methoden stimmen bei #1 überein` bzw. `2/3 Methoden stimmen bei #1 überein` bei Konvergenz publizierter direktionaler Methoden oder explizit `Kein Kontaktkonsens` / `Gleichstand auf #1` / `Nicht eindeutig`, falls Methoden auseinanderweichen (`1/1/1`), auf `#1` gleichauf liegen oder kein periodischer Beta-Peak vorliegt – ohne stillschweigenden Wechsel auf `LZC` oder synthetische Mittelwertbildung), **3D-Schwerpunkt & fraktionierte Stromaufteilung (`5 %`-Programmierschritte)** (`z_CoG`-Tiefe in `mm` entlang des Elektrodenschafts und `θ_CoG`-Azimut über `0° / 120° / 240°`), **Simultan-Pass-Dipol- & Netzwerk-Prüfung** (`180°-Phasenumkehr`-Polaritätsinversion & volumenleitungsunempfindlicher `Within-Pass wPLI` [Vinck et al., 2011] sowie separat ausgewiesene explorative `Lempel-Ziv-Komplexität [LZC]` [Darcy et al., 2022; Lempel & Ziv, 1976]) und das **Programmier- & Sensing-Aktionsbadge für das Medtronic Arztprogrammiergerät mit A610-Anwendung**.
4. **Interaktiver 4-Reiter-Arbeitsbereich:**
    - **Reiter 1 (`3D Lead Schematic & Ranking`):** Interaktives **3D-SenSight-`1-3-3-1`- bzw. quadripolares `4-Ring`-Elektrodenschema** + **axialer `120°`-Querschnitt** (inkl. Umschalter zwischen **`Methodenübereinstimmung` / `Strelow` / `Busch` / `Behnke` / `Ringkontakt-Rangfolge`**), klinische Ranking-Tabelle (`N/A` für die nicht bewerteten Außenringe `0` und `3`) sowie aufklappbare **Fusion mit dem klinischen Therapiefenster (`mA`) & Nebenwirkungen**.
    - **Reiter 2 (`Step 1 · Bipolare Aperiodische (1/f-) & Peak-Anpassung vs. Rohspektrum`):** Globale Einstellungen für **Aperiodische (`1/f`-) & Peak-Anpassung** (`FOOOF` / `specparam`) und **BIC-Peak-Modellselektion** (`ms-specparam`) anpassen (`1A` / `1B`) oder gezielt eine **kanalindividuelle Peak-Anpassungs-Überschreibung** (`1C`) vornehmen.
    - **Reiter 3 (`Step 2 · Spatial Projection Weight Matrix W_cb`):** Exakte effektive Projektionsgewichte (\(W_{c,b}\)) und Kanalbeitragsmatrizen (\(C_{c,b}\), deren Zeilensummen die aktiven Kontaktscores exakt rekonstruieren; bei der Busch-Frequenzquotienten-Projektion mit Darstellung der effektiven Paar-zu-Segment-Zuordnung und Methodenhinweis) prüfen oder **verrauschte/artefaktbehaftete Bipolpaare ausschließen**.
    - **Reiter 4 (`Step 3 · 3D CoG, Phase-Reversal & wPLI`):** 3D-Dipollokalisation, verzögerungsfreie `180°`-Phasenumkehr über Nachbarpaare desselben Durchgangs sowie volumenleitungsunempfindlichen `wPLI` beurteilen.

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../assets/figures/mcr_directional_lead.svg" alt="Direktionales Kontaktranking und axialer Querschnitt einer SenSight-1-3-3-1-Elektrode" style="max-width: 620px;">
  </div>
  <figcaption>
    <strong>Abbildung 1 · Direktionales 3D-Kontaktranking &amp; axiale Orientierungskarte (SenSight™ <code>1-3-3-1</code>).</strong>
    Das Sweet-Spot-Segment auf Rang <code>#1</code> (Korallenrot <code>#E11D48</code>) und Rang <code>#2</code> (Bernsteingelb <code>#FDE68A</code>) heben sich klar von den platinfarbenen Kontextkontakten ab – ergänzt durch die physische <code>0,0–6,0 mm</code>-Tiefenskala, den 3D-Schwerpunkt (<code>z_CoG</code>), das aktive Kathoden-Badge (<code>Stim −</code>) und die axialen Orientierungsräder (<code>ANT 0° · 120° · 240°</code>).
  </figcaption>
</figure>

### Publizierte räumliche Projektionsverfahren & Methodenübereinstimmung
Da das Percept™-System **bipolare Potenzialdifferenzen** (\(V_i - V_j\)) und keine monopolaren Spannungen misst, projiziert CommonSense bipolare Kanalmerkmale auf die einzelnen SenSight™-Kontakte (`r = 0,65 mm` Außenradius, `1,5 mm` Kontaktlänge, `0,5 mm` Randabstand / `2,0 mm` Mittenabstand bei `B33005`, `1,5 mm` Randabstand / `3,0 mm` Mittenabstand bei `B33015`; `dsp/monopolar_review.py`) sowie zylindrische 4-Ring-Elektroden (`3389` `0,5 mm` / `2,0 mm` Mittenabstand, `3387` `1,5 mm` / `3,0 mm` Mittenabstand, `3391` `3,0 mm` Kontaktlänge / `4,0 mm` Randabstand / `7,0 mm` Mittenabstand). Die Kanalspektren entstammen der `250 Hz`-Median-Welch- + `FOOOF`- (`specparam`) Vorverarbeitung von CommonSense (abweichend von den studienspezifischen FieldTrip-Pipelines `powspctrm` / `ft_specest_irasa` der Originalarbeiten):

| Methode in der Oberfläche | Räumliche Projektionsformel & Geltungsbereich | Herkunft / Referenz |
|---|---|---|
| **Behnke-Inversquadrat (`1/d²`, 2025)** | Unnormierte Inversquadrat-Mittelpunktsumme \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\) strikt über die `9` direktionalen Bipol-Mittelpunkte (`1A–1B`, `1B–1C`, `1A–1C`, `2A–2B`, `2B–2C`, `2A–2C`, `1A–2A`, `1B–2B`, `1C–2C`) auf die `6` Richtungssegmente `1A–2C` (Außenringe `0, 3` unbewertet `N/A`; Ringpaare ausgeschlossen). | Behnke et al., *Mov. Disord.* (2025) Supplement; Behnke et al., *npj Parkinson's Dis.* (2026) Gl. 3 |
| **Strelow-gewichtete Beta-Schätzung (`1/d`, 2022)** | Endpunktbasierter `1/d`-gewichteter Mittelwert \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\) über alle direkt an Segment \(c \in \{1A,\dots,2C\}\) beteiligten direktionalen Bipolkanäle mit Zylindersehne `0,65·√3 ≈ 1,126 mm` (bildet den räumlichen Projektionsschritt ab, nicht die vollständige hierarchische `DETEC`-Peak-Auswahl; Außenringe `0, 3` unbewertet `N/A`). | Strelow et al., *Brain Sci.* (2022) Gl. 1 & OSF-MATLAB (`osf.io/94yfw/`) |
| **Busch-Frequenzquotienten-Projektion (`Vertikal × Ring`, 2023)** | Frequenzweise Multiplikation des vertikalen Segmentpaares relativ zum Ebenenmittelwert mit dem flankierenden Ringspektrum über die `6` Richtungssegmente (`1A–2C`; Außenringe `0, 3` unbewertet `N/A`): \(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\) mit \(\text{ring}(1) = 0\text{–}2\) und \(\text{ring}(2) = 1\text{–}3\) (erfordert alle `5` beteiligten Kanäle). | Busch et al., *Mov. Disord.* (2023) |
| **Ringkontakt-Rangfolge (`Strelow-abgeleitete Endpunkt-1/d`)** | Endpunktbasierter `1/d`-gewichteter Mittelwert \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\) über omnidirektionale Ringpaare (`0:{01,02,03}`, `1:{01,12,13}`, `2:{02,12,23}`, `3:{03,13,23}`) mit elektrodenspezifischem Mittenabstand (`2,0 mm` bei `B33005`/`3389`, `3,0 mm` bei `B33015`/`3387`, `7,0 mm` bei `3391`). | Strelow et al., *Brain Sci.* (2022) Gl. 1 Ringebenen-Endpunktformulierung |
| **Methodenübereinstimmung** | Vergleicht die bestplatzierten direktionalen Kontakte über alle zulässigen publizierten direktionalen Methoden (`Strelow 2022`, `Busch 2023`, `Behnke 2025`) ohne künstliche Mittelwertbildung: weist kanonische `agreement.status`-Schemacodes (`unanimous`, `majority`, `available_unanimous`, `single_method`, `single_method_tied`, `no_consensus` oder `unavailable`) getrennt von den lokalisierten `presentation_label`-Anzeigetexten (`3/3 methods agree`, `2/3 methods agree`, `2/2 available methods agree`, `No contact consensus`, `Single-method estimate`, `Estimate unavailable`) aus. | CommonSense-Methodenabgleich |

---

## 2. Explorative fraktionierte `120°`-Stromaufteilung (`5 %`-Programmierschritte)

Liegt der in Schritt 3 geschätzte azimutale 3D-Dipolwinkel (\(\theta_{\text{CoG}}\)) zwischen zwei Richtungssegmenten (`A = 0°`, `B = 120°`, `C = 240°`), berechnet CommonSense eine explorative geometrische Vorschau der Stromanteile in Schritten des **Medtronic Arztprogrammiergeräts mit A610-Anwendung**:

- **Heuristische Berechnung (`compute_fractional_current_split`):** CommonSense-Software-Heuristik auf Basis des **`120°`-Sinussatzes** (\(w_1 = \sin(120^\circ - \Delta\theta)\), \(w_2 = \sin(\Delta\theta)\)), gekoppelt an den **Directional Selectivity Index (`DSI`)** und gerundet auf **`5 %`-Hardware-Inkremente** (stets klinisch gegen Wirkschwellen und Nebenwirkungen am Patientenbett abzugleichen):
    - **Direktionales Current Steering (`DSI >= 0,20`):** Teilt den Strom gezielt auf die 1–2 nächstgelegenen Segmente auf (z. B. `1A 70 % / 1B 30 %`).
    - **Omnidirektionaler Ringmodus (`DSI < 0,12`):** Empfiehlt bei vernachlässigbarer radialer Asymmetrie die koaktive Ringverschaltung (`1A 33 % / 1B 33 % / 34 %`) zur Schonung der Batterie des IPG.

---

## 3. Symmetrische `BrainSense™`- / `aDBS`-Sensing-Kompatibilität & Therapiefenster-Fusion

### Hardware-Randbedingung & White-Paper-Regel
Für gleichzeitige Stimulation und **BrainSense™**-Streaming bzw. geschlossene **adaptive THS (`aDBS`)** benötigt der Differenzverstärker des Percept™-IPG zwingend einen **symmetrisch flankierenden Ring-Dipol** um die aktive Kathode, damit Gleichtakt-Stimulationspulse ausgelöscht werden (*Medtronic BrainSense™ Compendium*, S. 3; Thenaisie et al., *J. Neural Eng.* 2021; Binder et al., *Brain Stimul.* 2023, S. 41):

| Aktive Stimulationskathode(n) | Erforderliches Percept-Sensing-Paar | Kompatibilitätsstatus |
|---|---|---|
| **Ebene `1`** (`1A`, `1B`, `1C` oder Ring `1`) | **`0–2`** (`Kontakt 0` gegen `Ring 2`) | **Kompatibel** mit Single-/Dual-Threshold-`aDBS` |
| **Ebene `2`** (`2A`, `2B`, `2C` oder Ring `2`) | **`1–3`** (`Ring 1` gegen `Kontakt 3`) | **Kompatibel** mit Single-/Dual-Threshold-`aDBS` |
| **Doppel-Ebene `1 + 2`** (Ko-Stimulation) | **`0–3`** (`Kontakt 0` gegen `Kontakt 3`) | **Kompatibel** über weite Außenring-Flankierung *(höheres EKG-Einstreurisiko)* |
| **Kontakt `0` oder Kontakt `3`** als Kathode | *Kein Paar derselben Hemisphäre* | **Nur Open-Loop-`cDBS`** *(für Closed-Loop-`aDBS` Verlagerung auf Ebene `1` oder `2` erforderlich)* |

- **Arztprogrammiergerät-Aktionsbadge & Impedanz-Gegenprüfung:** Das Aktionsbadge auf der MCR-Übersichtskarte ordnet Ihren `#1`-Kontakt automatisch dem zulässigen Sensing-Paar (`Sense 0–2`, `Sense 1–3` oder `Sense 0–3`) zu, weist bei Außenring-Kathoden (`0` oder `3`) auf den notwendigen Ebenenwechsel für `aDBS` hin und gleicht live die `Impedanzen` ab, damit Sie sofort informiert werden, falls ein benötigter Flankenring erhöht (`> 3.000 Ω`) oder hochohmig/kurzgeschlossen ist.
- **Klinische Therapiefenster-Fusion (`TW`):** Klappen Sie in Reiter 1 den Bereich **`Bedside Clinical Therapeutic Window (mA) & Side-Effect Fusion`** auf, um kontaktweise **Wirkschwelle (`mA`)**, **Nebenwirkungsschwelle (`mA`)** und **limitierende Nebenwirkung** einzutragen; CommonSense berechnet **`TW = Nebenwirkungsschwelle − Wirkschwelle (mA)`** und erstellt eine kombinierte Entscheidungsmatrix (`50 %` normierter LFP-Score + `50 %` normiertes klinisches `TW`). *(Leere Zeilen bleiben rein optional und benachteiligen nicht getestete Kontakte nicht.)*

---

## 4. Mehrvisiten-Elektrodenimpedanz & Gruppenverlauf (`dsp/device_lead.py`)

Wählen Sie **`Impedanzen`** (`Impedance`) unter **Datenmodalitäten auswählen**, um drei spezialisierte Hardware-Ansichten – **`Elektroden-Kontaktinspektor`** (interaktives 3D-Elektroden-SVG + monopolare Tabelle), **`Bipolare Paarmatrix`** (`Kontakt × Kontakt`-Heatmap) und **`Mehrvisiten-Impedanzverlauf`** (longitudinale `Ω`-Trends über zusammengeführte JSON-Sitzungen) – gemeinsam mit **`Gruppenverlauf`** (`GroupHistory`, `Gruppen A–D`-Parameterprotokolle) zu prüfen:

- **Impedanzmarkierungen der App:** Standardmäßig stuft die Klassifikation Werte `< 250 Ω` als niedrig, `> 3.000 Ω` bis einschließlich `4.000 Ω` als erhöht und `> 4.000 Ω` als hoch ein; mitgelieferte Metadaten zur Kurzschlussschwelle können den Standardwert überschreiben. Aktive Stimulations-/Sensing-Kontakte und ungenutzte Kontakte werden getrennt ausgewiesen. Dies sind Prüfkategorien der App, keine universellen Geräte-Diagnosegrenzen und keine Bestätigung eines Kurzschlusses oder einer Leitungsunterbrechung.
- **Longitudinale Änderung (`ΔΩ`):** Die interaktive Verlaufstabelle hebt `|ΔZ| >= 400 Ω` hervor; ihre Beobachtungsmarkierung beginnt ab `3.000 Ω`. Die separate ältere Hilfsfunktion für longitudinale Berichte verwendet `500 Ω` als Driftschwelle. Bewerten Sie diese Markierungen stets gemeinsam mit der Parameterhistorie der `Gruppen A–D`.

---

## Literatur

1. **Medtronic plc.** *BrainSense™ Technology Clinical & Scientific Compendium.* Medtronic Clinical Compendium `UC202218323b EN`.
2. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
3. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2023). *Low beta-band suppression as a tool for DBS contact selection for akinetic-rigid symptoms in Parkinson's disease.* **Parkinsonism & Related Disorders**, 112, 105478. DOI: [10.1016/j.parkreldis.2023.105478](https://doi.org/10.1016/j.parkreldis.2023.105478).
4. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
5. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169).
6. **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
7. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
8. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
9. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
10. **Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CMA.** (2011). *An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias.* **NeuroImage**, 55(4), 1548–1565. DOI: [10.1016/j.neuroimage.2011.01.055](https://doi.org/10.1016/j.neuroimage.2011.01.055).
11. **Darcy N, Lofredi R, Al-Fatly B, et al.** (2022). *Spectral and spatial distribution of subthalamic beta peak activity in Parkinson's disease patients.* **Experimental Neurology**, 356, 114150. DOI: [10.1016/j.expneurol.2022.114150](https://doi.org/10.1016/j.expneurol.2022.114150).
12. **Lempel A, Ziv J.** (1976). *On the complexity of finite sequences.* **IEEE Transactions on Information Theory**, 22(1), 75–81. DOI: [10.1109/TIT.1976.1055501](https://doi.org/10.1109/TIT.1976.1055501).
