# CommonSense Demo Dataset Suite (`demo_data/`)

This folder contains the bundled **de-identified clinical physiological recordings** (`100%` of direct and quasi-identifiers stripped and replaced with synthetic demonstration placeholders) in Medtronic Percept™ JSON format, **authorized by the data custodian for public open-source and desktop installer distribution**, clinical training, manuscript validation, and automated regression testing in **CommonSense**.

---

## 1. Flagship 3-Visit Bilateral STN Showcase (`DEMO_SUBJECT, STN_01`)

When a user clicks **▶ Load Demo Dataset** on the landing page, CommonSense loads and chronologically merges all **3 sequential clinical visits** (`6.51 MB` total, spaced at regular 3-month intervals) containing authentic de-identified intracranial LFP waveforms, chronic trend logs, event spectra, and contact impedances under a synthetic test subject identity:

- **Synthetic Placeholder Identity:** `DEMO_SUBJECT, STN_01` (`PatientId = DEMO-STN-001`, `DOB = 1965-01-01`, `ProgrammerTimezoneId = UTC`, `ProgrammerName = DEMO_CLINIC_TABLET`, zero free-text clinician notes)
- **Hardware & Target:** Bilateral **STN** · Directional **SenSight™ B33005** (`1-3-3-1`, `0.5 mm` spacing, lead/extension serials stripped) · **Percept™ RC (`B35300`)** implanted in **`CHEST_LEFT`** (`NeurostimulatorSerialNumber = DEMO-IPG-0001`)
- **De-Identification & Provenance:** All 3 chronic home `LFPTrendLogs`, `Groups`, and `GroupHistory` sessions originate from **de-identified clinical physiological recordings** (`STN + LEAD_B33005`, constant bilateral sensing `1-3 @ 19.53 Hz` Low-Beta across all 3 visits with zero `FOI` reprogramming jumps), paired with authentic de-identified event snapshot spectra and in-clinic streaming waveforms authorized by the data custodian for public redistribution. All direct and quasi-identifiers (names, patient IDs, dates of birth, hardware serial numbers, hospital timezones, implant/session calendar dates, therapy counters, and free-text group/clinician strings) have been replaced with synthetic demonstration placeholders and shifted onto a synthetic 2025 3-visit × 3-month `UTC` calendar (`38` unique days) while preserving 100% of physiological sample values and inter-sample timing.

| File | Synthetic Date | Size | Clinical Stage & Showcased CommonSense Pipelines |
|---|---|---|---|
| `demo_visit1_mapping.json` | `2025-01-15` (Month 1) | `2.76 MB` | **Post-Op Directional Mapping & Baseline `cDBS`:** Full 30-channel (`15 Left + 15 Right`) `BrainSense Survey` (`#1` directional hotspots `1A`/`1B` Left, `1A`/`1C` Right; 3-method MCR ensemble + 120° fractional `%` split + Dual-Mode compatibility), `60 s` 6-channel bilateral `Indefinite Streaming` (Virtual Ring `0-1`, `1-2`, `2-3` reconstruction, `16–18 Hz` Beta + `83.5 Hz` Finely-Tuned Gamma, `FOOOF` & Tinkhauser bursts, 2D `PAC` & `CFC`), 8-day real single-patient `LFPTrendLogs` (`Group A` pure `cDBS` step-titrated `3.30 → 3.50 → 3.80 mA` Left / `2.30 mA` Right) with afternoon `Wearing-Off` 256-bin FFT surges & `Medication` logs motivating closed-loop therapy, and baseline `Impedance` with unused `Right Contact 3 = 3,480 Ω` elevated safety-triage warning. |
| `demo_visit2_titration_calibration.json` | `2025-04-15` (Month 4) | `2.91 MB` | **Stepped `mA` Dose-Response, Denoising & In-Clinic `cDBS → aDBS` Activation:** Bilateral stepped `mA` titration ramps (`1-3-Left`: `7` steps `0 → 5 mA`, `I_min = 1.0 mA`, `I_max = 3.0 mA`; `0-2-Right`: `7` steps `0 → 6 mA`, `I_min = 2.0 mA`, `I_max = 6.0 mA`), real left-chest cardiac QRS contamination (`PATS` ECG gate & subtraction) paired with 1 intentional 3-packet (`0.60 s`) micro-drop for Layer-1 Integrity Audit, real folded stimulation alias streams (`111.0 Hz` & `107.0 Hz` `PARRM` removal), `CalibrationTests`, and 15-day real `LFPTrendLogs` capturing **`~3.4` days of pre-visit `Group A` `cDBS` run-in (`Apr 01–04`) → real in-clinic `Group D` `Dual-Threshold Direct` `aDBS` activation (`Apr 04 16:24 UTC`) → `~11.2` days of initial home `aDBS`** (`Left 2.50–4.00 mA` `[382, 969] a.u.`; `Right 1.30–3.30 mA` conservative wide initial `[709, 2,003] a.u.`) + `Medication`, `Good Motor State`, and `Wearing-Off` 256-bin FFT snapshots. |
| `demo_visit3_chronic_adbs.json` | `2025-07-15` (Month 7) | `0.83 MB` | **Recalibrated Chronic `aDBS` Follow-Up & `48h` Outpatient `cDBS` Fallback:** 17-day real `LFPTrendLogs` (`2` overlap days with Visit 2 + `15` July follow-up days) under recalibrated `Group D` `Dual-Threshold Direct` `aDBS` (`Left [409, 1,100] a.u.` balanced residency; `Right [305, 951] a.u.` tightened upper bound with realistic `>40%` daytime excursions) interrupted by a **48-hour outpatient patient-programmer fallback (`Jul 08 09:00 → Jul 10 09:00 UTC`, `aDBS → Group A cDBS → aDBS`)** following a `Dyskinesia` event, `24-Hour` Circadian Actigraphy Heatmap, multi-symptom 256-bin FFT snapshots (`Wearing-Off`, `Dyskinesia`, `Good Motor State`, `Medication`), and longitudinal `+620 Ω` `Impedance` shift on `Left 1B` (`1,120 → 1,740 Ω`). |
| `demo_manifest.json` | — | `2.3 KB` | Machine-readable manifest recording suite metadata, file sizes, `data_governance` provenance, and `zero_phi_verified: true`. |

Users can also switch the **Demo Visit Scope** selector below the **Load Demo Dataset** button to inspect all 3 visits merged together (default) or any single visit in isolation.

---

## 2. Legacy Single-File Golden Fixture (`demo.json`)

- `demo.json` (`9.74 MB`) — De-identified clinical physiological golden fixture authorized by the data custodian for public open-source and installer distribution, retained on disk for 10-decimal-place MATLAB `R2025a` `PARRM` (`FindPeriodLFP`) and `PATS` regression parity unit tests in `unit_tests/test_stim_artifact_removal.py` and `unit_tests/test_ecg_pipeline_execution.py` (omitted from the interactive UI scope selector). All physiological waveforms, chronic trend logs, stimulation parameters, packet sizes, and impedances are preserved 100% bit-identically, while 100% of direct and quasi-identifiers (`VALIDATION_00` / `DEMO_SUBJECT`, `PatientId = DEMO-VAL-000`, `DOB = 1965-01-01`, `NeurostimulatorSerialNumber = DEMO-IPG-0000`, `ProgrammerTimezoneId = UTC`, synthetic therapy counters, generic English `Demo * Program` labels, zero clinician notes, and a uniform integer-second synthetic calendar shift to `2025-02-10T09:00:00Z`) are replaced with synthetic placeholders.

---

## 3. Deployment Synchronization & Runtime Path Resolution

To sync `demo_data/` and static `assets/` into the single-file deployment bundle (`deployment/dbs-json/`) from the CommonSense repository root:

```bash
pixi run python tools/build_deployment.py
```

At runtime, `DataController` resolves `demo_data/` across Streamlit local dev, `deployment/dbs-json/` Streamlit Cloud bundles, and PyInstaller `_MEIPASS` desktop executables (`--add-data "demo_data:demo_data"`).
