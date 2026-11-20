# Signalphysik, Validierte Algorithmen & Benchmarks

Diese technische Spezifikation dokumentiert die Hardware-Telemetriephysik, die mathematischen Formulierungen sowie die multizentrischen Validierungs-Benchmarks der Layer-1-Signalverarbeitungsmodule (`dsp/`) von CommonSense.

---

## 1. Mehrpfad-Sensing-Physik des Medtronic Percept™

Die Impulsgeneratoren (IPG) Medtronic Percept™ PC (`B35200`) und Percept™ RC (`B35300`) erfassen lokale Feldpotenziale über drei eigenständige Telemetrieschemata, deren physikalische Einheiten und FFT-Fensterungen strikt auseinandergehalten werden müssen (Medtronic plc, `UC202012929dEN`, Tabelle 1; Thenaisie et al., 2021):

| Hardware-Pfad | JSON-Telemetrieschlüssel | Abtastung / Binning | Physikalische Einheit | Durchlassbereich & Hardware-Verhalten |
|---|---|---|---|---|
| **Breitband-Zeitbereichspfad** | `BrainSenseTimeDomain`, `IndefiniteStreaming`, `LFPMontage`, `CalibrationTests` | `250,0 Hz` (`4 ms/Sample`) | **Mikrovolt (`µV`)** (`µV²/Hz` Welch-PSD) | Konfigurierbarer Eingangs-Hochpass (`0,5 Hz` oder `1,0 Hz`); steiler Anti-Aliasing-Abfall bei **`96,68 Hz`** (`125 Hz` Nyquist); `15-Bit`-Paketzähler (`TicksInMsec`) läuft alle `3.276.800 ms` (`54,613 Min.`) über. |
| **Schmalband-On-Chip-Leistungspfad** | `BrainSenseLfp` (`2 Hz` / `20 Hz`), `LFPTrendLogs` (`10-Min`-Intervalle), `UpperLfpThreshold` / `LowerLfpThreshold` | `2,0 Hz` (`256-pt` FFT) / `20,0 Hz` (`64-pt` Single-Threshold) / `10 Min.` chronisch | **Percept LFP `LSB` / `a.u.`** (`1 LSB ≈ 0,01 µV²`) | Summe quadrierter FFT-Beträge innerhalb von `FOI ± 2,5 Hz` (`5 Hz` Breite); **Obere / Untere LFP-Schwellen** (*Upper / Lower LFP Thresholds*) lesen `UpperLfpThreshold` / `LowerLfpThreshold` aus `Groups` / `SensingConfig` (bei unkonfigurierter Open-Loop-`cDBS` berichtet CommonSense rein deskriptive Basisquantile `P25 / P50 / P75` ohne simulierte Residenzbalken); die Firmware schreibt zensierte / bereichsüberschreitende Werte als `< 0` (`LFPTrendLogs`), `4,294,967,295` (`2^32 − 1`, `BrainSenseLfp`) oder `71,582,788` (`4,294,967,295 / 60` skalierte chronische Intervalle) während Blanking, Verstärkersättigung, Ladevorgang oder unilateralem Sensing. |
| **On-Chip-Ereignis-FFT-Pfad** | `LfpFrequencySnapshotEvents` (`FFTBinData`) | Patientenausgelöste Snapshots | **Post-FFT-Spitzenbetrag (`µVp`)** | **`256-Punkt` (`0,98 Hz/Bin`, `99` Bins)** in den Modi Sensing Only, Dual-Threshold `aDBS` und Single-Threshold Inverse bzw. **`64-Punkt` (`3,91 Hz/Bin`, `25` Bins)** im schnellen Single-Threshold-`aDBS`-Modus über `0–96,68 Hz` sowohl auf Percept™ PC als auch auf Percept™ RC. |

### Sitzungs-Vorabprüfung, Entfaltung der Paket-Zeitstempel & Lückenrekonstruktion
- **Flag für unterbrochene Sitzung (`AbnormalEnd`):** Beim Einlesen spiegelt das **Flag für unterbrochene Sitzung** (*Interrupted Session Flag*) direkt `AbnormalEnd = True` (neben `FullyReadForSession = False` und unvollständigem `ReadAllStatus`) in den Percept™-JSON-Wurzelmetadaten wider, falls eine Telemetriesitzung am Arztprogrammiergerät vorzeitig beendet wurde oder die Funkverbindung vor vollständigem Auslesen abbrach. Bereits vor der Unterbrechung vollständig geschriebene Pakete bleiben klinisch verwertbar, während unvollständige Endblöcke (`TimeDomainData` kürzer als `GlobalPacketSizes`) oder unterbrochene historische Langzeitauslesungen (`ReadAllStatus != COMPLETED`) mit Vorsicht zu interpretieren sind.
- **Erwartete Paketanzahl & Hardware-Paket-Zeitstempel:** Die Erkennung von Funk-Paketverlusten und Stimulationsumschaltpausen (`~6–7 s` Hardware-Neuinitialisierung bei ON/OFF-Wechsel) gleicht die **Erwartete Paketanzahl** (`GlobalPacketSizes`-Samplelängen und `GlobalSequences`-Sequenzzähler) mit den **Hardware-Paket-Zeitstempeln** (`TicksInMses` und `TicksInSec` neben `TicksInMsec`) ab. Da `TicksInMsec` modulo \(2^{15} \times 100\text{ ms} = 3{,}276{,}800\text{ ms}\) umläuft, entfaltet CommonSense aufeinanderfolgende Paketdifferenzen exakt über Zählerüberläufe hinweg und fügt vor `STFT`-, `CWT`-, `FOOOF`- (`specparam`) oder `PAC`-Berechnungen explizite `NaN`-Lückengrenzen ein, sodass fehlende Pakete niemals linear überbrückt werden (Thenaisie et al., 2021).

---

## 2. Probabilistic Adaptive Template Subtraction (`PATS`) für kardiale EKG-Artefakte

Volumenleitende kardiale QRS-T-Komplexe, die insbesondere bei einem subklavikulär linkspektoral implantierten IPG (`CHEST_LEFT`) in THS-Ableitungen einkoppeln, unterliegen einer atmungsabhängigen Schlag-zu-Schlag-Amplitudenmodulation, die bei statischer Ensemble-Mittelwertsubtraktion als residuelles `8–20 Hz`-Low-Beta-Artefakt zurückbleibt (Neumann et al., 2021; Stam et al., 2023).

### Algorithmische Formulierung (`dsp/pats.py`)
1. **3-stufiges Vorab-Qualitätsgate (`preflight_ecg_gate`):** Bewertet die stabilisierte Bandpass-Autokorrelationsprominenz bei `5–12 Hz` (`r_max >= 0,15–0,20` über `400–1.500 ms` Herzschlag-Lags), die unbereinigte Pan-Tompkins-R–R-Intervall-Regelmäßigkeit (`CV <= 35 %`) sowie die Steilheits-Kurtosis der ersten Ableitung (`>= 4,0`), um zwischen *Beibehaltung des Rohsignals* und *EKG-Subtraktion* zu unterscheiden (Stam et al., 2023).
2. **R-Zacken-Lokalisation:** Sub-Beta-Pan-Tompkins-Energiehüllkurven-Detektion (`>= 400 ms` Refraktärzeit) mit anschließender Kreuzkorrelations-Feinausrichtung am QRS-Template (`refine_r_peaks_with_template`).
3. **Kalman-RTS-Zustandsraumglättung (`kf_rts` / `run_pats`):** Modelliert die Schlag-zu-Schlag-Entwicklung der QRS-T-Morphologie über ein Vorwärts-Kalman-Filter und einen Rückwärts-Rauch-Tung-Striebel-Glätter mit autoregressivem Burg-Prä-Whitening (`AR(6)`, `fit_ar_burg`) des neuronalen Hintergrunds sowie lückenloser Hann-Überblendung über den gesamten Herzzyklus (`template_mode="continuous"`), wodurch kardiale Kontamination in `µV` subtrahiert wird, ohne echte neuronale Beta-Oszillationen zu dämpfen (Petersen et al., 2020; Petersen, 2021).

---

## 3. Periodenverfeinerte Stimulationsartefakt-Bereinigung (`PARRM`)

Hochfrequente Stimulationspulse (`f_stim`, z. B. `130–180 Hz`) falten sich bei einer Abtastrate von \(f_s = 250\text{ Hz}\) über die Nyquist-Frequenz (`125 Hz`) auf schmalbandige Alias-Linien:

\[
f_{\text{alias}}(k) = \left| k \cdot f_{\text{stim}} - \operatorname{round}\!\left(\frac{k \cdot f_{\text{stim}}}{f_s}\right) f_s \right|
\]

Da der Percept™-IPG Pulsintervalle auf diskreten internen Timer-Stufen quantisiert (z. B. feuert nominell `145 Hz` mit einer `7,0 ms`-Periode [`142,86 Hz`] und faltet sich auf `107,14 Hz`), implementiert CommonSense **PARRM** (Dastin-van Rijn et al., *Cell Rep. Methods* 2021) in `dsp/stim_artifact_remover.py`:

1. **Mehrstufige Grob-zu-Fein-Periodenoptimierung (`find_period_lfp_parrm`):** Minimiert die gefaltete Signalvarianz über geschachtelte Sample-Horizonte (`5.000 -> 10.000 -> 25.000` Samples) mittels mehrstufiger Gittersuche und Nelder-Mead-Simplex-Verfeinerung (Lagarias et al., 1998) zur Bestimmung der exakten Hardware-Periode \(T = f_s / f_{\text{stim}}\) in Samples (**verifizierte numerische Abweichung `< 10^-11` gegenüber der MATLAB-Referenzimplementierung `R2025a` `FindPeriodLFP.m`**).
2. **Lokale periodische Kernelsubtraktion (`periodic_filter_parrm`):** Schätzt und subtrahiert die Stimulationswellenform aus Nachbarpunkten gleicher Phase modulo \(T\) (`per_dist = 0.02`, `win_time_sec = 2.0 s`, zentraler Ausschluss `skip_time_sec = 0.02 s`) unter Erhalt breitbandiger neuronaler Physiologie im selben Frequenzband.

---

## 4. Aperiodische (`1/f`-) & Peak-Anpassung (`FOOOF` / `specparam`) & Tinkhauser-Beta-Bursts

### Aperiodische `1/f`-Trennung & BIC-Peak-Modellselektion (`dsp/fooof_analyzer.py`)
Die Optionen **Aperiodische (`1/f`-) & Peak-Anpassung** (*Aperiodic (`1/f`) & Peak Fit*) und **BIC-Peak-Modellselektion** (*BIC Peak Model Selection*) implementieren die spektrale Parametrisierung (**`FOOOF` / `specparam`**, Donoghue et al., *Nat. Neurosci.* 2020) sowie die Bayes-Informationskriterium-basierte Mehr-Peak-Modellselektion (**`ms-specparam`**, Wilson et al., *Imaging Neurosci.* 2024). Logarithmische Leistungsspektren \(L(f) = \log_{10} P(f)\) über `2–45 Hz` (bzw. einen gewählten Mehrfachband-Bereich) werden als Summe eines aperiodischen Hintergrunds \(L_{\text{ap}}(f)\) und \(K\) Gauß-förmiger oszillatorischer Peaks modelliert:

\[
L(f) = b - \log_{10}\!\left(k + f^{\chi}\right) + \sum_{n=1}^{K} a_n \exp\!\left(-\frac{(f - c_n)^2}{2 w_n^2}\right)
\]

Auf der klinischen Oberfläche wird die Peak-Prominenz (\(10 \cdot a_n\)) in **klinischen Dezibel ausgewiesen (`dB` über dem aperiodischen `1/f`-Hintergrund, wobei `1,0 dB = 0,10` `log10`-Einheiten entspricht)**. Bei aktivierter **BIC-Peak-Modellselektion** (`opt_model="bic"`) wählt CommonSense die Anzahl oszillatorischer Peaks (einschließlich des Modells ohne Peak) innerhalb des gewählten aperiodischen Modus (`Fixed` ohne Knick ggü. `Knee`). `BF_01` weist den `BIC`-approximierten Bayes-Faktor für das rein aperiodische Nullmodell relativ zum gewählten Peak-Modell aus (`BF_01 < 0,33` stützt eine echte periodische Oszillation).

### Quantifizierung prolongierter Bursts
Nach Tinkhauser et al. (*Brain* 2017a, 2017b) werden schmalbandige Signale um den kanonischen bzw. `FOOOF`-Peak (`±2,5 Hz`) phasenfrei Butterworth-gefiltert, über die analytische Hilbert-Hüllkurve \(|z(t)|\) gleichgerichtet und am **75. Perzentil** schwellenwertsegmentiert:

- **Minimal gültiger Burst:** `>= 100 ms` (bzw. `>= 2 Zyklen` im zyklusnormierten Modus für Theta-/Alpha-/Gamma-Vergleichbarkeit)
- **Prolongierter Burst:** `>= 400 ms` (bzw. `>= 8 Zyklen`), inklusive Auswertung von Burstrate (`Bursts/Min.`), mittlerer Dauer (`ms`) und Amplitudenanteil prolongierter Bursts (`%`).

---

## 5. Frequenzübergreifende Kopplung (`2D PAC` & zeitaufgelöste `CFC`)

In `dsp/pac_cfc.py` wird die Phasen-Amplituden-Kopplung zwischen niederfrequenter Phase \(\phi_p(t)\) (z. B. `13–35 Hz` Beta) und hochfrequenter Amplitude \(A_a(t)\) (z. B. `60–120 Hz` FTG / HFO, gefiltert mit seitenbanderhaltender Bandbreite \(\text{BW}_A \ge 2 f_p\) nach Berman et al., *Brain Connect.* 2012) über den **Kullback-Leibler Modulation Index (`MI`) nach Tort** auf \(N = 18\) Phasenklassen (`20°/Bin`) bestimmt (Tort et al., *J. Neurophysiol.* 2010):

\[
\text{MI} = \frac{D_{\text{KL}}(P \,\|\, U)}{\ln N} = 1 + \frac{\sum_{j=1}^{N} P(j)\ln P(j)}{\ln N}, \qquad P(j) = \frac{\langle A_a \rangle_{\phi_p \in \text{bin } j}}{\sum_{k=1}^{N} \langle A_a \rangle_{\phi_p \in \text{bin } k}}
\]

Die statistische Signifikanz wird über **zeitverschobene Block-Surrogate** (`n_surrogates = 100` als Standard) normiert, was \(Z\)-transformierte Komodulogramme liefert, die robust gegenüber nicht-sinusförmigen Wellenformoberwellen sind.

---

## 6. Gestufte Zweipfad-`mA`-Dosis-Wirkungs-Kurve & Nichtmonotone Rebound-Landmarken

Während klinischer Amplitudenrampen (`compute_streaming_dose_response` in `dsp/streaming.py`) berechnet Medtronic Percept™ `BrainSenseLfp` überlappungsfreie Blockmittelwerte über `AveragingDurationInMilliSeconds` (`3.000 ms` = `3,0 s` = `6` Pakete bei `2 Hz` im Sensing-Only-Modus; `1.200 ms` im Dual-Threshold-`aDBS`-Modus; Medtronic plc, `UC202012929dEN`, Tabelle 1) und gibt jeden abgeschlossenen Mittelwert über das nachfolgende `AveragingDuration`-Intervall aus. CommonSense ordnet jeden ab Paket \(b_k\) ausgegebenen Hardwareblock kausal seinem vorangegangenen Integrationsfenster \([b_k - N_{\text{avg}},\, b_k)\) zu: stationäre `mA`-Blöcke bilden exakte Plateaustufen – sodass **mindestens `6 Sekunden` (`>= 2 × AveragingDuration`, z. B. `2 × 3,0 s`)** unabhängig vom Schaltzeitpunkt mindestens einen `100 %` unvermischten Hardwareblock garantieren –, während schnelle kontinuierliche Erhöhungen (`< 3 s/Stufe`) kausal über ihren Fenstermittelwert `mA` in **`0,25 mA`-Viertel-mA-Rampen-Bins (`◇`, bzw. `0,05 mA` unter `0,40 mA`)** gruppiert werden – mit derselben einheitlichen **`>= 2`-Block-Regel (`>= 6,0 s`)** bei `>= 3` Plateaus (`>= 1` Block bei reinen Rampen-Durchläufen), exakter `mA`-Spannweite im Hover sowie einer **Focus+Context**-Hintergrundebene aller eingeschlossenen und ausgeschlossenen Übergangsblöcke (Feldmann et al., 2021, 2022; Binder et al., 2023; Swinnen et al., 2023). Parallel für **`2 Hz / 20 Hz` On-Chip-`BrainSenseLfp` (`LSB / a.u.`)** und **`250 Hz` `BrainSenseTimeDomain` (`1,0 s` gleitender RMS in `µV_rms`)** wird jede Stufe über **`Mean ± SEM`** (`●` eingeschwungen `>= 4` Blöcke, `○` kurz `1–3` Blöcke, `◇` Rampen-Durchlauf; **`Median`** im Hover) ohne Unter-Terzil-Zensierung oder Regressionsglättung ausgewiesen (`< 0 %`-Anstiege und `has_rebound` bleiben erhalten). Die Landmarken erzwingen **`I_min < I_max`** und **`Suggested Upper > Suggested Lower`** (`ED20` mit `>= 6`-Block-Stützung; `ED75` bei `mA >= I_min` mit Vorrücken auf den **`Post-Onset-Kniepunkt`** bzw. Klammerung über das **`Vor-Stufen-Plateau`** bei finalen Einzelstufen-Sprüngen; Stanslaski et al., 2024).

---

## 7. Direktionales & Ring-Kontaktranking (`MCR`) & Publizierte Projektionsformeln

### SenSight™-`1-3-3-1`- & Zylindrische `4-Ring`-Geometrie, Publizierte Projektionen & Methodenübereinstimmung (`dsp/monopolar_review.py`)
Auf direktionalen Medtronic-SenSight™-Elektroden (`r = 0,65 mm` Außenradius, `1,5 mm` Kontaktlänge, `0,5 mm` Randabstand / `2,0 mm` Mittenabstand bei `B33005`, `1,5 mm` Randabstand / `3,0 mm` Mittenabstand bei `B33015`; Segmentwinkel `A = 0°`, `B = 120°`, `C = 240°`) sowie zylindrischen 4-Ring-Elektroden (`3389` `2,0 mm`, `3387` `3,0 mm`, `3391` `7,0 mm` Mittenabstand) trennt CommonSense strikt zwischen der **spektralen Kanalextraktion** (`250 Hz`-Median-Welch-PSD + periodische `FOOOF`- [`specparam`-] Prominenz in `dB` über `1/f` bzw. lineare Bandleistung; expliziter Status `Nicht eindeutig` ohne stillschweigenden `LZC`-Ersatz bei fehlendem periodischem Beta-Peak) und der **räumlichen Kontaktprojektion**:

- **Behnke-Inversquadrat-Projektion (`1/d²`, 2025):** Berechnet die unnormierte Inversquadrat-Mittelpunktsumme \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\) im primären direktionalen Modus (`method="behnke"`) strikt über die `9` direktionalen Bipol-Mittelpunkte (`1A–1B`, `1B–1C`, `1A–1C`, `2A–2B`, `2B–2C`, `2A–2C`, `1A–2A`, `1B–2B`, `1C–2C`) auf die `6` Richtungssegmente `1A–2C` (Außenringe `0` und `3` unbewertet `N/A`) sowie im ergänzenden 8-Kontakt-Modus (`method="behnke_8contact"`, `extended_8contact=True`) über alle `12` Bipol-Mittelpunkte (`9` Segmentpaare plus `0–1`, `1–2`, `2–3`) auf alle `8` Kontakte (`0, 1A–2C, 3`) (Behnke et al., *Mov. Disord.* 2025 Supplement; Behnke et al., *npj Parkinson's Dis.* 2026 Gl. 3).
- **Strelow-gewichtete Beta-Schätzung (`1/d`, 2022):** Berechnet den endpunktbasierten `1/d`-gewichteten Mittelwert \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\) über alle direkt an Segment \(c \in \{1A,\dots,2C\}\) beteiligten direktionalen Kanäle mit exakter Zylindersehne `0,65·√3 ≈ 1,126 mm` (und optionaler `1,33 mm`-OSF-Sehnenkonvention; Strelow et al., *Brain Sci.* 2022 Gl. 1 & OSF-MATLAB `osf.io/94yfw/`). CommonSense bildet diesen räumlichen Projektionsschritt ab, nicht die vollständige hierarchische `DETEC`-Peak-Selektion.
- **Busch-Frequenzquotienten-Projektion (`Vertikal × Ring`, 2023):** Multipliziert frequenzweise den relativen Anteil des vertikalen Segmentpaares mit dem flankierenden Ringspektrum über `1A–2C` vor der Bandmittelung: \(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\) mit \(\text{ring}(1) = 0\text{–}2\) und \(\text{ring}(2) = 1\text{–}3\); die Außenringe `0` und `3` bleiben unbewertet (`N/A`) und alle `5` beteiligten Paare müssen vorliegen (Busch et al., *Mov. Disord.* 2023).
- **Ringkontakt-Rangfolge (`Strelow-abgeleitete Endpunkt-1/d`):** Berechnet den endpunktbasierten `1/d`-gewichteten Mittelwert \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\) über omnidirektionale Ringpaare (`0:{01,02,03}`, `1:{01,12,13}`, `2:{02,12,23}`, `3:{03,13,23}`) mit elektrodenspezifischem Mittenabstand (`2,0 mm` bei `B33005`/`3389`, `3,0 mm` bei `B33015`/`3387`, `7,0 mm` bei `3391`).

### Methodenübereinstimmung & Explorative Geometrie (`dsp/monopolar_review.py`)
- **Methodenübereinstimmung (`method="comparison"`):** Vergleicht die bestplatzierten direktionalen Kontakte über alle zulässigen publizierten direktionalen Schätzer (`Strelow 2022`, `Busch 2023`, `Behnke 2025`) ohne synthetische Mittelwertbildung oder Ringketten-Reskalierung. Weist kanonische `agreement["status"]`-Schemacodes (`unanimous`, `majority`, `available_unanimous`, `single_method`, `single_method_tied`, `no_consensus` bei `1/1/1`-Stimmteilung oder mehrfachem `#1`-Gleichstand mit `abstaining_method_ids` bzw. `unavailable`) getrennt von lokalisierten `presentation_label`-Texten (`3/3 methods agree`, `2/3 methods agree`, `2/2 available methods agree`, `No contact consensus`, `Single-method estimate`, `Estimate unavailable`) aus und leitet Einzelkontakt-Empfehlungen (`#1`, `#2`, `z_CoG`, Current Steering und Sensing-Paar) nur bei einem eindeutig bestimmten `#1`-Kontakt ab.
- **Exploratives azimutales Current Steering (`compute_fractional_current_split`):** Geometrische CommonSense-Heuristik, die den 3D-Dipolwinkel \(\theta_{\text{CoG}}\) aus Schritt 3 über \(w_1 = \sin(120^\circ - \Delta\theta)\) und \(w_2 = \sin(\Delta\theta)\) auf die beiden benachbarten `120°`-Segmente aufteilt, quantisiert auf `5 %`-Programmierschritte und gesteuert über `DSI`.

---

## 8. Chronische Dual-Threshold-Verweildauer & Punktgenaue `mA`-Ausgangskopplung

In der Medtronic-Percept™-Dual-Threshold-`aDBS` (Velisar et al., *Brain Stimul.* 2019; Stanslaski et al., *npj Parkinson's Dis.* 2024) folgt der Echtzeit-IPG-Regler einem 3-Zustands-Hysteresegesetz (`LFP > P_high` regelt den Strom Richtung \(I_{\max}\) hoch; `P_low ≤ LFP ≤ P_high` hält den Strom konstant bei \(\Delta I = 0\); `LFP < P_low` regelt Richtung \(I_{\min}\) herunter). Auf chronischen 10-Minuten-`LFPTrendLogs` trennt CommonSense (`compute_threshold_zone_residency` & `_compute_amp_output_coupling` in `dsp/timeline.py`) **Wachzeit (`08:00–22:00`)** von **Nachtschlaf (`22:00–08:00`)** (van Rheede et al., 2022) und bewertet jedes gültige Closed-Loop-Intervall \(t_i\) strikt gegen seine eigenen zeitgleichen Hardware-Grenzen \(0 \le I_{\min}(t_i) < I_{\max}(t_i) \le 25.5\text{ mA}\):

\[
\tau(t_i) = \max\!\Big(0.05\text{ mA},\; 0.05 \cdot \big(I_{\max}(t_i) - I_{\min}(t_i)\big)\Big)
\]

\[
\mathbb{I}_{\max}(t_i) = \mathbf{1}\!\big[I(t_i) \ge I_{\max}(t_i) - \tau(t_i)\big], \qquad
\mathbb{I}_{\min}(t_i) = \mathbf{1}\!\big[\neg \mathbb{I}_{\max}(t_i) \;\wedge\; I(t_i) \le I_{\min}(t_i) + \tau(t_i)\big]
\]

\[
\%\text{An } I_{\max} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\max}(t_i), \qquad
\%\text{An } I_{\min} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\min}(t_i), \qquad
\%\text{Modulierend} = \max\!\big(0,\; 100 - \%\text{An } I_{\max} - \%\text{An } I_{\min}\big)
\]

\[
\Delta_{\text{Schlaf}}\% = 100 \times \frac{\bar{I}_{\text{Schlaf}} - \bar{I}_{\text{Wach}}}{\bar{I}_{\text{Wach}}} \qquad \big(N_{\text{aw}} > 0,\; N_{\text{Schlaf}} > 0,\; \bar{I}_{\text{Wach}} > 0.05\text{ mA}\big)
\]

- **Globale Anzeige-Zeitzone & Kanonische UTC-Invariante (`core/config.py`, `dsp/timeline.py`):** Percept™-JSON-Zeitstempel (`DateTime`, `FirstPacketDateTime`) verbleiben in Rohdaten, Multi-Datei-Merges, `GroupHistory`-Zuordnung und Session-Snapshot-Exporten (`pruned_dataset`) strikt in UTC. Die Verschiebung um `utc_offset_minutes` (`Automatisch` aus `ProgrammerUtcOffset` mit sicherem UTC-Fallback bei geschwärztem Offset oder manueller Stadtauswahl `UTC-12:00..UTC+14:00`) erfolgt einmalig an der Ausgabegrenze (`prepare_lfp_plot_data`, `shift_event_logs_for_display` und `DataView._format_iso_timestamp_display` über alle Modalitäten), wodurch doppeltes Verschieben ausgeschlossen ist.
- **Geprüfter zirkulärer 2-Zustands-LFP-Trog-Fit (`estimate_circadian_sleep_window`):** Kliniker können `(h_wake, h_bed)` manuell anpassen (inkl. Mitternachtsübergang) oder per 1-Klick einen zirkulären 2-Zustands-Trog-Fit über bilateral robust z-normierte stündliche Mediane \(z_h = (\tilde{L}_h - \operatorname{median}(\tilde{L})) / \sigma_{\text{rob}}\) über physiologische Kernschlafdauern \(D \in [6, 8]\text{ h}\) (inkl. nichtparametrischem `L5`-Nadir-Mittelpunkt) mit \(\bar{z}_{\text{Schlaf}} < \bar{z}_{\text{Wach}}\) ausführen — streng gegated durch \(N_{\text{Tage}} \ge 3\), \(\ge 18/24\) belegte Uhrstunden, \(R^2 = 1 - \text{SSE}/\text{SST} \ge 0.25\) und Roh-Abfall \((\tilde{L}_{\text{Wach}} - \tilde{L}_{\text{Schlaf}})/\tilde{L}_{\text{Wach}} \ge 15\%\).
- **Mehr-Epochen-Umprogrammierung & Herkunfts-Sicherheitshinweis:** Umfasst ein Fenster eine ärztliche Limit-Änderung (z. B. Absenkung von \(I_{\max}: 3.30 \to 2.80\text{ mA}\)), wird jedes Intervall an seiner damaligen Obergrenze geprüft und je Limit-Epoche (`limit_epochs`) zusammengefasst; überschreiten Messwerte bei unvollständiger `GroupHistory` die protokollierte Grenze (\(I(t_i) > I_{\max}(t_i) + 0.05\text{ mA}\)), wird \(I_{\max}\) niemals still überschrieben, sondern ein `limit_provenance_note`-Hinweis ausgegeben.
- **Ausnahmebasierte neutrale Signalbeobachtungen, deskriptive Open-Loop-Quantile & Zero-PHI-Kontextnotiz:** Residenz-Banner (`Signalmuster:` und `Ausgangskopplungsmuster:`) enthalten niemals präskriptive Umprogrammier-Verben und wiederholen keine sichtbaren Balkenprozente: `Ausgangskopplungsmuster:` kennzeichnet Obergrenzen-/Untergrenzen-Hysterese (\(\%\text{An } I_{\max} \ge 70\%\) bzw. \(\%\text{An } I_{\min} \ge 70\%\) bei Tages-Halteband \(\ge 45\%\)), während `Signalmuster:` ausschließlich bei nicht offensichtlichen Hinweisen erscheint (rein nächtliche Fenster, `< 4`-Bin-Kleinstichproben oder aktives `closed_loop_adbs` mit Tages-Halteband \(\ge 85\%\) zur Abgrenzung von **Aktiver subminütiger Modulation** vs. **Breitem Totband / minimaler Modulation**). Nicht konfigurierte Open-Loop-`cDBS`-Sitzungen berichten rein deskriptive `P25 / P50 / P75`-Basisquantile (ohne tautologische Perzentil-Simulation), und optionale statische Referenzüberlagerungen (`Eigene Referenz` / `Patienten-aDBS-Gruppe`) sind explizit als historische Bin-Auszählung ohne Closed-Loop-Rückkopplungsmodell ausgewiesen — ergänzt um eine im Session-Snapshot gespeicherte, strikt von Zero-PHI-Fehlerberichten ausgeschlossene klinische Patientennotiz.

---

## Literatur

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Medtronic plc.** *BrainSense™ Technology Clinical & Scientific Compendium.* Medtronic Clinical Compendium `UC202218323b EN`.
3. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
4. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
5. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
6. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
7. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
8. **Lagarias JC, Reeds JA, Wright MH, Wright PE.** (1998). *Convergence properties of the Nelder–Mead simplex method in low dimensions.* **SIAM Journal on Optimization**, 9(1), 112–147. DOI: [10.1137/S1052623496303470](https://doi.org/10.1137/S1052623496303470).
9. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
10. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
11. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
12. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
13. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
14. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
15. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
16. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
17. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
18. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
19. **Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD.** (1972). *Statistical Inference under Order Restrictions: The Theory and Application of Isotonic Regression.* John Wiley & Sons.
20. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
21. **Neumann WJ, Gilron R, Little S, Tinkhauser G.** (2023). *Adaptive deep brain stimulation: From experimental evidence toward clinical implementation.* **Movement Disorders**, 38(6), 937–948. DOI: [10.1002/mds.29354](https://doi.org/10.1002/mds.29354).
22. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
23. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
24. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
25. **Busch JL, Kaplan J, Habets JGV, et al.** (2024). *Single threshold adaptive deep brain stimulation in Parkinson's disease depends on parameter selection, movement state and controllability of subthalamic beta activity.* **Brain Stimulation**, 17(1), 125–133. DOI: [10.1016/j.brs.2024.01.007](https://doi.org/10.1016/j.brs.2024.01.007).
26. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169).
27. **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
28. **Velisar A, Syrkin-Nikolau J, Blumenfeld Z, et al.** (2019). *Dual threshold neural closed loop deep brain stimulation in Parkinson disease patients.* **Brain Stimulation**, 12(4), 868–876. DOI: [10.1016/j.brs.2019.02.020](https://doi.org/10.1016/j.brs.2019.02.020).
