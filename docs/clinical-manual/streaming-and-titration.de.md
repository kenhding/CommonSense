# 250 Hz BrainSense™ Streaming, Artefaktbereinigung, `FOOOF` & Dosis-Wirkung

Die Module für **`250 Hz`-Streaming** (`BrainSense Streaming`, `Indefinite Streaming`, `BrainSense Survey`, `Kalibrierungstests`) und Spektralanalytik ermöglichen die Inspektion roher LFP-Zeitsignale in Mikrovolt (`µV`), die physikbasierte Bereinigung kardialer (`PATS`) und stimulationsbedingter (`PARRM`) Artefakte, die Parametrisierung aperiodischer `1/f`-Spektren und Beta-Bursts über **Aperiodische (`1/f`-) & Peak-Anpassung** (`FOOOF` / `specparam`), die Analyse frequenzübergreifender Kopplung (`PAC`) sowie die Titration von `aDBS`-Amplitudengrenzen (I<sub>min</sub> / I<sub>max</sub>).

---

## 1. `250 Hz`-Streaming-Arbeitsbereich & Virtuelle Ring-Rekonstruktion

### 4-spaltige Streaming-Werkzeugleiste
Wählen Sie unter **Datenmodalitäten auswählen** eine `250 Hz`-Modalität (**`BrainSense Streaming`**, **`Indefinite Streaming`**, **`BrainSense Survey`** oder **`Kalibrierungstests`**) und markieren Sie einen oder mehrere Durchgänge in der **AgGrid-Aufnahmetabelle**. Direkt oberhalb des **`Signal- & Spektrum-Inspektor`** steuert eine 4-spaltige Werkzeugleiste die Vorverarbeitung in sequenzieller Reihenfolge:

1. **`Angezeigte Kanäle`:** Auswahl aktiver links-/rechtshemisphärischer bipolarer Sensing-Kanäle (im Inspektor umschaltbar zwischen Gesamtaufnahme und Detailfenster der ersten `8 s`).
2. **`Artefaktbereinigung (sequenziell)`:** Phasenfreies Butterworth-**`Bandpassfilter`** 4. Ordnung (`1,0–100,0 Hz` standardmäßig aktiviert über `scipy.signal.sosfiltfilt` in `dsp/primitives.py`) sowie bei Bedarf zuschaltbare **`EKG-Artefaktbereinigung (PATS)`** und **`Stim.-Artefaktbereinigung (PARRM)`**.
3. **`Zeitfenster`:** Sekundengenauer Zuschnitt von Ein- und Ausschalttransienten zu Beginn oder Ende der Messung vor der Spektralschätzung.
4. **`Datenfilter`:**
    - **`Ausreißerbereinigung` (`1,5× IQR`)** & **Mehrpass-`Session Stitching`** (fügt aufeinanderfolgende Durchgänge mit expliziten `NaN`-Paketverlustgrenzen zusammen, die über **Erwartete Paketanzahl** [`GlobalPacketSizes` / `GlobalSequences`] und **Hardware-Paket-Zeitstempel** [`TicksInMses` / `TicksInSec`] sowie die Korrektur des `15-Bit`-`TicksInMsec`-Zählerüberlaufs nach `54,6 Min.` verifiziert werden; Thenaisie et al., *J. Neural Eng.* 2021).
    - **`Virtual Ring (0-1, 1-2, 2-3)`-Rekonstruktion (`Indefinite Streaming`):** Berechnet benachbarte lokale Ringpaare aus den 6 simultan abgeleiteten weiten Ringkanälen (`0–3`, `1–3`, `0–2`) über die algebraische Kirchhoff-Subtraktionskette der **Perceive Toolbox** (`perceive.m`; Neumann / Thenaisie et al., *J. Neural Eng.* 2021).

!!! note "Warum `Monopolares Kontaktranking (MCR)` in `BrainSense Streaming` ausgeblendet ist"
    Während **`BrainSense Streaming`** wird aktiv auf einem Zielkontakt stimuliert, während die Ableitung auf ein einzelnes symmetrisches Flankenpaar (`0–2`, `1–3` oder `0–3`) beschränkt ist – wodurch lokale Oszillationen rund um die aktive Kathode unterdrückt werden. CommonSense stellt **`Monopolares Kontaktranking (MCR) & Elektrodenkarte`** daher gezielt nur in **stimulationsfreien Mehrkontakt-Modalitäten** (`BrainSense Survey`, `Indefinite Streaming` und `Kalibrierungstests`) bereit.

---

## 2. Kardiale EKG-Artefaktbereinigung (`PATS`)

### Physik kardialer R-Zacken bei subklavikulärem IPG & Literatur
Bei subklavikulärer Aggregatlage – insbesondere in einer **linkspektoralen Tasche (`CHEST_LEFT`)** entlang des elektrischen Herzdipols – koppeln volumenleitende QRS-Komplexe über kleinste Gleichtakt-Impedanzasymmetrien oder Konnektor-Feuchtigkeit in weite bipolare THS-Montagen (`0–3`, `0–2`, `1–3`) ein (Medtronic plc, `UC202012929dEN`; Neumann et al., *Brain Stimul.* 2021; Thenaisie et al., *J. Neural Eng.* 2021; Stam et al., *Clin. Neurophysiol.* 2023). Da steile R-Zacken (`~1–1,5 Hz`) ausgeprägte spektrale Oberwellen über **`5–25 Hz`** erzeugen, täuscht eine unbehandelte EKG-Kontamination **Pseudo-Beta-Peaks** vor und verzerrt sowohl Kontaktranking als auch `aDBS`-Schwellen (Stam et al., *Clin. Neurophysiol.* 2023).

### Interaktiver Ablauf & Berechnung (`dsp/pats.py`)
1. Aktivieren Sie unter **`Artefaktbereinigung (sequenziell)`** die Option **`EKG-Artefaktbereinigung (PATS)`** und klappen Sie das Panel **`ECG Artifact Suppression (PATS)`** auf.
2. Prüfen Sie das **automatische 3-stufige EKG-Screening-Gate** (`preflight_ecg_gate`; Stam et al., *Clin. Neurophysiol.* 2023), das die kardiale Autokorrelation bei `5–12 Hz` (`r >= 0,15–0,20` über `400–1.500 ms` Herzschlag-Lags), die R–R-Intervall-Regelmäßigkeit (`CV <= 35 %`) sowie die Steilheits-Kurtosis der ersten Ableitung (`>= 4,0` ggü. `~3,0` Gaußschem neuronalem Hintergrund) bewertet und saubere Kanäle unangetastet belässt (`Clean — Raw Recommended`).
3. **Mathematisches Prinzip von `PATS`:** Implementiert **Probabilistic Adaptive Template Subtraction** (`NumPy`-/ `SciPy`-Zustandsraum-Engine; Petersen et al., *IEEE Access* 2020; Petersen, 2021):
    - Isoliert kardiale R-Zacken über einen dedizierten `5–12 Hz`-Detektor-Vorfilter (`>= 400 ms` Refraktärzeit + Template-Feinausrichtung), ohne das eigentliche LFP-Signal zu filtern.
    - Dekorreliert die neuronale `1/f`- und Beta-Autokorrelation im Hintergrund mittels autoregressiver Burg-Modellierung (`AR`, `fit_ar_burg`), verfolgt atmungsbedingte Schlag-zu-Schlag-Amplitudenschwankungen des QRS-Komplexes über ein Vorwärts-**Kalman-Filter** und einen Rückwärts-**Rauch-Tung-Striebel-Glätter (`RTS`)** und subtrahiert ein Hann-überblendetes Herz-Template (`Continuous Cycle`, `Bounded QRS` oder `Adaptive Per-Beat`) in `µV`, ohne echte neuronale Beta-Leistung abzuschwächen.
4. Im **`Signal- & Spektrum-Inspektor`** erweitert sich die Kanalansicht bei aktivem `PATS` automatisch von 2 auf **3 Reiter** (**`LFP-Zeitsignal (Vorher vs. Nachher & Template)`**, **`Leistungsdichtespektrum (PSD)`** sowie **`Spektrogramm-Vergleich (Vorher vs. Nachher)`**) und übergibt Ihre kanalweise Entscheidung direkt an `FOOOF`, `Spektrogramme`, `PAC` und `MCR`.

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/streaming_denoising_and_titration.svg" alt="PATS-EKG-Artefaktbereinigungs-PSD und gestufte mA-Stimulationstitration">
  </div>
  <figcaption>
    <strong>Abbildung 1 · Physikbasierte Signalprüfung &amp; Amplitudentitration (Demo-Datensatz Visite 2).</strong>
    <strong>Teil A:</strong> Die zustandsraumbasierte <code>PATS</code>-Subtraktion eliminiert <code>66,2 %</code> der linkspektoralen <code>75,7 bpm</code>-QRS-Oberwellenvarianz auf dem Bipol <code>0–2 Links</code> (<code>Rec 12</code>) und legt den echten <code>22,7 Hz</code>-Beta-Peak über dem aperiodischen <code>FOOOF</code>-<code>1/f^χ</code>-Hintergrund frei.
    <strong>Teil B:</strong> Die gestufte <code>0 → 2,5 mA</code>-Titration auf <code>1–3 Rechts</code> (<code>Rec 2</code>) supprimiert die subthalamische Beta-Leistung um <code>93,5 %</code> über den <code>[1,0; 1,5 mA]</code>-<code>I_min / I_max</code>-<code>aDBS</code>-Korridor.
  </figcaption>
</figure>

---

## 3. Stimulationsartefakt- & Nyquist-Alias-Bereinigung (`PARRM`)

### Percept-Timer-Quantisierung & Nyquist-Faltungsphysik
Hochfrequente Stimulationspulse (`130–180 Hz`), abgetastet mit \(f_s = 250\text{ Hz}\), falten sich an der Nyquist-Grenze (`125 Hz`) in das Basisband zurück (\(f_{\text{alias}} = |k \cdot f_{\text{stim}} - m \cdot f_s|\)), während das analoge Percept™-Frontend oberhalb von **`96,68 Hz`** eine steile Anti-Aliasing-Flanke aufweist (Medtronic plc, `UC202012929dEN`, Tabelle 1; Thenaisie et al., *J. Neural Eng.* 2021). Da der Hardware-Pulsgenerator im IPG Pulsabstände in diskreten Taktzyklen quantisiert, feuert eine nominelle Einstellung von **`145 Hz`** real mit einer Periode von `7,0 ms` (**`~142,86 Hz`**) und faltet sich auf **`~107,14 Hz`** (mit Subharmonischen nahe `71,4 Hz` / `35,7 Hz`) statt auf theoretische `105 Hz`.

### Interaktiver Ablauf & Berechnung (`dsp/stim_artifact_remover.py`)
1. Aktivieren Sie **`Stim.-Artefaktbereinigung (PARRM)`** unter **`Artefaktbereinigung (sequenziell)`** (`Artefaktbereinigungs-Pipeline auswählen`).
2. CommonSense führt einen **empirischen Schmalband-Peak-Scanner** (`scan_narrowband_artifact_peaks`; `FWHM <= 1,6 Hz`, Prominenz `>= 6×`) aus, um exakt quantisierte Hardware-Aliaslinien und gebrochene Subharmonische automatisch zu erkennen.
3. **Mathematisches Prinzip von `PARRM`:** Implementiert die **Period-based Artifact Reconstruction and Removal Method** (Dastin-van Rijn et al., *Cell Rep. Methods* 2021; vektorisierter `NumPy`-Kernel mit verifizierter numerischer Abweichung `< 10^-11` gegenüber der MATLAB-Referenz `R2025a`):
    - Verfeinert die wahre Stimulationsperiode \(T = f_s / f_{\text{stim}}\) in Samples auf `< 10^-6` Genauigkeit mittels 3-stufiger Grob-zu-Fein-Gittersuche und **Nelder-Mead-Simplex**-Varianzminimierung (`find_period_lfp_parrm`; Lagarias et al., *SIAM J. Optim.* 1998).
    - Rekonstruiert und subtrahiert ein gleitendes periodisches Puls-Template aus phasengleichen Nachbarpunkten (`win_time_sec = 2.0 s`, `per_dist = 0.02`, zentraler Ausschluss `0.02 s`) und weist die schmalbandige **`Peak Attenuation (dB)`** aus – ganz ohne Phasenringing oder spektrale Notch-Filter-Kerben.

---

## 4. Zwei-Reiter-Dosis-Wirkungs-Kurve (`mA`) & I<sub>min</sub> / I<sub>max</sub>-Strategie

### Interaktiver Ablauf & Berechnung (`dsp/streaming.py`)
Beim Öffnen einer **`BrainSense Streaming`**-Aufnahme mit gekoppelten `2 Hz`-/ `20 Hz`-`BrainSenseLfp`-Stromstufen (`0 -> 5 mA`-Titrationsrampe) finden Sie unten den Bereich **`Stimulationstitration & Dosis-Wirkungs-Kurve`**:

1. **Paralleler Telemetrievergleich in zwei Reitern:**
    - **Reiter 1 (`2 Hz / 20 Hz On-Chip LFP [a.u.]`):** Wertet den schmalbandigen Hardware-Akkumulator (`1 LSB ≈ 0,01 µV²`, automatische Erkennung von `256-pt` [`0,98 Hz`] Dual-Threshold/Sensing-Only ggü. `64-pt` [`3,91 Hz`] Single-Threshold FFT-Modus; Medtronic plc, `UC202012929dEN`) über kausale Zuordnung jedes überlappungsfreien `AveragingDurationInMilliSeconds`-Blocks (`3,0 s` = `6` Pakete bei `2 Hz` im Sensing-Only-Modus; `1,2 s` im Dual-Threshold-`aDBS`-Modus) zu seinem tatsächlichen Integrationsfenster aus (Feldmann et al., *Eur. J. Neurol.* 2021; Feldmann et al., *npj Parkinson's Dis.* 2022; Binder et al., *Brain Stimul.* 2023; Swinnen et al., *Deep Brain Stimul.* 2023).
    - **Reiter 2 (`250 Hz Sensing Time-Domain LFP [µV_rms]`):** Analysiert das bereinigte `250 Hz`-Zeitsignal (`PATS` / `PARRM`) über gleitende `1,0 s`-RMS-Fenster (`µV_rms`) mittels **3-Modus-Zielfrequenzwähler (`FOI`)** (*`Programmed FOI` `±2,5 Hz`*, *`FOOOF Peak (Auto)`* aus dem vorgeschalteten FOOOF-Fit oder *`Custom (Hz)`*) und rechnet `µV_rms`-Schwellen zurück in äquivalente Percept-`a.u.`-Grenzen um.
2. **Mindesthaltedauer von `6 Sekunden` (`2 × 3 s`), Rampen-Durchlauf-Wiederherstellung & Nichtdegenerierte `I_min < I_max`-Landmarken (`compute_streaming_dose_response`):**
    - **Einheitliche `6-Sekunden`-Regel (`>= 2 × AveragingDuration`) – plus `0,25 mA`-Rampen-Bins (`◇`) & Focus+Context-Rohblock-Unterlage:** Da Percept im regulären `2 Hz`-Sensing-Only-Modus alle `3,0 s` einen überlappungsfreien LFP-Blockmittelwert berechnet, garantiert eine Haltedauer von **`>= 6 Sekunden` (`2 × 3,0 s` bzw. `>= 2,4 s` bei `1,2 s` im Adaptive-Modus)** unabhängig vom Schaltzeitpunkt mindestens einen `100 %` unvermischten Plateaublock. Erhöht die klinische Person die Amplitude hingegen kontinuierlich (`< 3 s/Stufe`), ordnet CommonSense jeden quasistatischen `3,0 s`-Block kausal seinem Fenstermittelwert `mA` zu und erzeugt ein **`0,25 mA`-Rampen-Bin (`◇`)**, sobald ein Bin **`>= 2` Blöcke (`>= 6,0 s`)** sammelt (`>= 1` Block bei reinen Durchläufen mit `< 3` Plateaus; `0,05 mA` unter `0,40 mA`) inkl. exakter `mA`-Spannweite im Hover. Im Hintergrund zeigt eine dezente Focus+Context-Ebene alle einzelnen kausalen `3,0 s`-Blöcke (`Rohblöcke (Eingeschlossen)` blassblau vs. `Übergangs- / Ausgeschlossene Blöcke` grau umrandet), sodass kein Block stillschweigend verschwindet.
    - **Vollständiger `Mittelwert ± SEM`, 3-stufige Konfidenzmarker & Stufensprung-Auflösung (ohne Kurvenglättung):** Berechnet über alle gültigen Blöcke/Fenster den unverzerrten **`Mittelwert ± SEM`** (sowie **`Stufenmedian`** und Haltedauer im Hover) ohne Regressionsglättung oder Spitzenzensierung, sodass `< 0 %`-Anstiege und Hochamplituden-Rebounds (`has_rebound`; Stanslaski et al., *npj Parkinson's Dis.* 2024) erhalten bleiben. Eingeschwungene Plateaus (`>= 4` Blöcke / `>= 12 s`) erscheinen als **gefüllte Punkte**, kurze Haltedauern (`1–3` Blöcke / `< 12 s`) als **offene Ringe** (`>= 6` kumulative Blöcke für **`ED20`**) und schnelle Durchläufe (`< 3 s/Stufe`) als **offene Rauten**. Um ein gültiges Dual-Threshold-`aDBS`-Totband (**`I_min < I_max`** und **`Suggested Upper > Suggested Lower`**) zu sichern, rückt **I<sub>max</sub>** bei einem steilen Einzelstufen-Sprung auf den **`Post-Onset-Kniepunkt`** (`>= 50 %` der verbleibenden Reduktion) vor bzw. klammert – falls die Suppression erst auf der letzten getesteten Stufe eintritt – das vorangehende Plateau als **`Vor-Stufen-Plateau`** (`Suggested Upper = min(LFP(I_min), 0,80 × Baseline)`). Nicht konfigurierte `TherapySnapshot`-Platzhalter (`NOT_CONFIGURED`, `0/0 mA` oder Werkswert `30/20`) werden ausgeblendet.
3. **3-stufige Auswahl unter I<sub>min</sub> / I<sub>max</sub>-Strategie:**
    - **`LFP Curve Landmarks` (`Standard`):** Setzt **I<sub>min</sub>** auf **`ED20`** (`>= 20 %` Beginn des LFP-Abfalls) und **I<sub>max</sub>** auf **`ED75`** (`>= 75 %` des maximalen Suppressionsknies).
    - **Peak Suppression Step as I<sub>max</sub>:** Verankert I<sub>max</sub> auf der Stufe maximaler empirischer Suppression und I<sub>min</sub> nahe ~50 % I<sub>max</sub>.
    - **`Manual Clinician Step Selection`:** Erlaubt die direkte Auswahl getesteter `mA`-Stufen anhand klinischer Rigorlösung (I<sub>min</sub>) und subkapsulärer Nebenwirkungsgrenze (I<sub>max</sub>).

---

## 5. Aperiodische (`1/f`-) & Peak-Anpassung (`FOOOF` / `specparam`) & Beta-Bursts

### Interaktiver Ablauf in CommonSense
1. Aktivieren Sie in einer `250 Hz`-Modalität unter **Zusätzliche Analysen einblenden** das Modul **Aperiodische (`1/f`-) & Peak-Anpassung** & **Beta-Bursts** (*Aperiodic (`1/f`) & Peak Fit* / `Oszillatorische Bursts & FOOOF-Spitzenverlauf`).
2. **Aperiodische (`1/f`-) & Peak-Anpassung sowie `BIC-Peak-Modellselektion` konfigurieren:** Stellen Sie den Fit-Frequenzbereich (Standard `2–45 Hz`), den aperiodischen Hintergrundmodus (`Fixed` oder `Knee`), die maximale Peak-Anzahl und die minimale Peakhöhe (`dB`- / `log10`-Leistung über `1/f`) ein. Die aktivierte **BIC-Peak-Modellselektion** (*BIC Peak Model Selection*) wählt sparsam die optimale Peak-Anzahl innerhalb dieses Hintergrundmodells (`ms-specparam`, Wilson et al., *Imaging Neurosci.* 2024).
3. **Peak- & Burst-Steuerung:** Wählen Sie einen erkannten Gauß-Peak (oder definieren Sie die Mittenfrequenz manuell), schalten Sie die **Burst-Dauereinheit** (`Millisekunden` vs. `Oszillationszyklen`) um und justieren Sie **Burst-Perzentilschwelle** (Standard `75.` Perzentil) sowie **Grenzwert prolongierter Bursts** (`400 ms` bzw. `8 Zyklen`).
4. Beurteilen Sie das **aperiodisch bereinigte PSD** (mit Angabe der Peak-Prominenz in klinischen **`dB` über dem `1/f`-Hintergrund**), die **`BF_01`- / `R²`-Anpassungsgüte-Badges**, das **Hilbert-Hüllkurven-Raster** sowie **Burst-Dauer-Histogramm & Zeitverlauf**.

### Eingesetzte Pakete & Berechnungsverfahren (`dsp/fooof_analyzer.py`)
- **Aperiodische (`1/f`-) & Peak-Anpassung und BIC-Peak-Modellselektion (`fooof` / `specparam` Python-Paket `>= 1.1.1`):** Berechnet ein ausreißerrobustes **Median-Welch-PSD** (`scipy.signal.welch`, in `µV²/Hz`) und passt \(\log_{10} P(f) = b - \log_{10}(k + f^\chi) + \sum G_n(f)\) mittels spektraler Parametrisierung (**`FOOOF` / `specparam`**, Donoghue et al., *Nat. Neurosci.* 2020) und Bayes-Informationskriterium-basierter Mehr-Peak-Modellselektion (**`ms-specparam`**, Wilson et al., *Imaging Neurosci.* 2024) an, um breitbandige `1/f`-Exponenten- (`χ`) und Offset-Verschiebungen (`b`) sauber von schmalbandigen oszillatorischen Spitzen (`CF` in `Hz`, interne Peakhöhe `PW` in `log10` über `1/f`, `BW` in `Hz`) zu trennen. Auf der klinischen Oberfläche wird die **Peak-Prominenz in klinischen Dezibel ausgewiesen (`dB` über dem aperiodischen `1/f`-Hintergrund, wobei `1,0 dB = 0,10` `log10`-Einheiten entspricht)**. Bei aktivierter **BIC-Peak-Modellselektion** (`opt_model="bic"`) wählt CommonSense die Anzahl oszillatorischer Peaks (einschließlich des `0`-Peak-Modells) innerhalb des gewählten aperiodischen Modus (`Fixed` ohne Knick ggü. `Knee`). `BF_01` ist der `BIC`-approximierte Bayes-Faktor zugunsten des rein aperiodischen Nullmodells gegenüber dem ausgewählten Peak-Modell (`BF_01 < 0,33` stützt einen eigenständigen oszillatorischen Peak).
- **Tinkhauser-Burst-Dynamik (`SciPy` SOS + Hilbert):** Filtert den `250 Hz`-Datenstrom phasenfrei (`±2,5 Hz` um die Peak-Frequenz `CF`), berechnet die analytische **Hilbert-Amplitudenhüllkurve** (`scipy.signal.hilbert`) und segmentiert Bursts oberhalb des **`75.` Perzentils** (`>= 100 ms` Mindestdauer; **`>= 400 ms`** prolongierte Bursts; Tinkhauser et al., *Brain* 2017a, 2017b).

---

## 6. Zeit-Frequenz-Analyse (`STFT` / `CWT`) & Frequenzkopplung (`2D PAC`)

- **Zeit-Frequenz-Darstellungen (`dsp/time_frequency.py`):** Berechnet lückentreue **Kurzzeit-Fourier-Spektrogramme (`STFT`)** (`scipy.signal.spectrogram`) sowie komplexe **Morlet-Wavelet-Skalogramme (`CWT`)** (`PyWavelets` `pywt.cwt`, `cmorB-C`) mit wählbarer Normierung (`dB`, `Z-Score` oder `% Baseline`).
- **`2D PAC`-Komodulogramme & zeitaufgelöste `CFC` (`dsp/pac_cfc.py`):**
    - **Interaktive Parameter:** Wählen Sie Phasenfrequenzbereich (z. B. `13–35 Hz` Beta) und Amplitudenfrequenzbereich (z. B. `60–120 Hz` FTG/HFO), aktivieren Sie die **Surrogat-`Z`-Score-Normierung** (`n = 100` Block-Zeitverschiebungen, wobei `Z >= 1,96` `p < 0,05` über Zufallsniveau anzeigt) oder prüfen Sie gleitende `PAC`- / `PPC`- / `AAC`-Verläufe.
    - **Berechnung & Literatur:** Bestimmt den `18-Bin` (`20°/Bin`) **Kullback-Leibler Modulation Index (`MI`)** (Tort et al., *J. Neurophysiol.* 2010) unter Einhaltung seitenbanderhaltender Amplitudenfilter-Bandbreiten (\(\text{BW}_A \ge 2 f_{\text{phase}}\); Berman et al., *Brain Connect.* 2012), damit reale Phasen-Amplituden-Kopplung niemals durch zu schmale Filter gedämpft wird.

---

## 7. BrainSense™-Sensing-`FOI` (`±2,5 Hz`) & Vollständige `250 Hz`-Parameterreferenz

### Automatische `FOI`-Empfehlung & Alias-Prüfung (`recommend_brainsense_foi_and_check_aliases`)
CommonSense prüft die `FOOOF`-separierte Peak-Prominenz (`SNR >= 1,2 dB` Mindestabstand) je `250 Hz`-Kanal, rastet die Mittenfrequenz auf zulässige Percept™-Hardware-`FOI`-Schritte (`±2,5 Hz` `5 Hz`-Überwachungsfenster) ein und warnt automatisch, falls eine gefaltete Stimulationsalias-Linie `|k · f_stim − m · 250 Hz|` in das Fenster `[FOI − 2,5, FOI + 2,5] Hz` fällt.

### Vollständige `250 Hz`-Parameterreferenz

| Modul | Parameter | Standard | Einheit / Optionen | Funktion |
|---|---|---|---|---|
| **Bandpass (`dsp/primitives.py`)** | `low_freq`, `high_freq`, `filter_order` | `1.0`, `100.0`, `3` (`4` in UI) | `Hz`, `int` | Phasenfreier `sosfiltfilt`-Butterworth-Filter je lückenfreiem Segment. |
| **PATS-EKG (`dsp/pats.py`)** | QRS-Band, Refraktärzeit, AR-Ordnung | `5–12 Hz`, `>= 400 ms`, `AR(6)` | `Hz`, `ms`, `int` | Sub-Beta-R-Peak-Erkennung + vorwärts/rückwärts Kalman-RTS-Templat-Subtraktion. |
| **PARRM (`dsp/stim_artifact_remover.py`)** | `win_time_sec`, `skip_time_sec`, `per_dist` | `2.0`, `0.02`, `0.02` | `s`, `s`, `Zyklen` | Periodisches Rekonstruktionsfenster, zentraler Schutzabstand und Phasendistanz. |
| **Dosis-Wirkung (`dsp/streaming.py`)** | Mindesthaltedauer, Rampen-Bins, Landmarken | `>= 6 s` (`2 × 3 s`), `0,25 mA` `◇`, `ED20 < ED75` | `s`, `a.u. / µV_rms`, `%` | Kausale `3,0 s`-Blockzuordnung (`>= 6 s` garantiert Plateau; `< 3 s/Stufe` kausal in `0,25 mA`-Bins über Fenstermittel-`mA` gruppiert), `Mean ± SEM` (`●`/`○`/`◇`) und `I_min < I_max` (`Upper > Lower`). |
| **FOOOF (`dsp/fooof_analyzer.py`)** | `f_range`, `aperiodic_mode`, `opt_model`, `min_peak_height`, `max_n_peaks` | `(1.0, 40.0)` / `(2.0, 45.0)`, `"fixed"`, `"default"` / `"bic"`, `0.08`, `3` | `Hz`, Modus, `log10` | Median-Welch + `1/f`-Hintergrund- & Gauß-Peak-Parametrisierung (`1,0 dB = 0,10 log10`). |
| **Beta-Bursts (`dsp/fooof_analyzer.py`)** | `percentile_threshold`, `min_burst_ms`, `prolonged_burst_ms` | `75.0`, `100.0` (`2 Zyk.`), `400.0` (`8 Zyk.`) | `%`, `ms` (`Zyklen`) | Tinkhauser-`±2,5 Hz`-Hilbert-Hüllkurven-Segmentierung. |
| **STFT / CWT (`dsp/time_frequency.py`)** | `nperseg` / `noverlap`; Morlet `B` / `C` | `256` (`1,024 s`) / `192` (`75 %`); `1.5` / `1.0` | `Samples`; `cmorB-C` | Lückensicheres `STFT`-Spektrogramm und segmentisoliertes Morlet-`CWT`-Skalogramm. |
| **1D / 2D CFC (`dsp/pac_cfc.py`)** | `n_bins`, `window_sec` / `step_sec`, `n_surrogates` | `18` (`20°`), `4,0 s` / `0,5 s`, `100` (UI) / `0` (SDK) | `Bins`, `s`, `int` | Tort-KL-Modulationsindex (`PAC`/`PPC`/`AAC`) und Block-Shift-Surrogat-`Z`-Normierung. |
| **Sensing-FOI (`dsp/monopolar_review.py`)** | `snr_floor_db`, `fs` | `1.2`, `250.0` | `dB`, `Hz` | Mindest-Prominenz für die `±2,5 Hz`-`FOI`-Empfehlung und Alias-Kollisionsprüfung. |

---

## Literatur

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
4. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
5. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
6. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
7. **Lagarias JC, Reeds JA, Wright MH, Wright PE.** (1998). *Convergence properties of the Nelder–Mead simplex method in low dimensions.* **SIAM Journal on Optimization**, 9(1), 112–147. DOI: [10.1137/S1052623496303470](https://doi.org/10.1137/S1052623496303470).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
9. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
10. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
11. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
12. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
13. **Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD.** (1972). *Statistical Inference under Order Restrictions: The Theory and Application of Isotonic Regression.* John Wiley & Sons.
14. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
15. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
16. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
17. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
18. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
19. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
