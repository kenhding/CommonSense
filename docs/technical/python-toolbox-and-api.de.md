# Headless-Python-Toolbox & Agenten-Function-Calling-SDK (`commonsense_dbs`)

CommonSense wird **sowohl** als interaktiver klinischer Web-Arbeitsplatz **als auch** als eigenständiges, UI-freies Python-Paket (**`commonsense_dbs`**) ausgeliefert. Sämtliche Datenextraktions-, Artefaktbereinigungs- und klinischen DSP-Pipelines über **alle 10 Medtronic Percept™ JSON-Modalitäten** stehen ohne Benutzeroberfläche für Jupyter-Notebooks, multizentrische Kohortenanalysen und LLM-/MCP-Agenten bereit — mit **bit-identischen Ergebnissen** zur klinischen App und ohne Import von `streamlit`, `plotly` oder `st_aggrid`.

---

## 1. Paketarchitektur & Zweistufige Installation

```mermaid
flowchart TB
    subgraph Consumers["Forschung, Batch-Pipelines & KI-Agenten"]
        NB["Jupyter / Kohorten-Skripte<br/>import commonsense_dbs as csd"]
        MCP["LLM / MCP Function-Calling<br/>ENGINE_TOOL_SCHEMAS + invoke_engine_tool"]
        APP["Klinischer Streamlit-Arbeitsplatz<br/>main.py + controller.py + views/*"]
    end

    subgraph SDK["Öffentliche Headless-API (commonsense_dbs/)"]
        INIT["__init__.py (Paket-Exporte)"]
        ENG["engine.py (PerceptSession — 32 öffentliche API-Elemente)"]
        TOOLS["tools_api.py (22 JSON-Schema-Tools + to_json_safe)"]
    end

    subgraph Core["Zero-UI Domänen- & DSP-Kern (pip install -e .)"]
        MOD["model.py (DataModel: Multi-JSON-Merge, Gap-Audit, LRU-Caches)"]
        PROC["processor.py + dsp/* (Timeline, Streaming, PATS, PARRM, FOOOF/Bursts, TF, PAC/CFC, MCR v2.1, Impedanz)"]
    end

    NB --> INIT --> ENG
    MCP --> TOOLS --> ENG
    ENG --> MOD --> PROC
    APP --> MOD
```

### Zweistufige Installation (`pyproject.toml`)

| Installationsmodus | Befehl | Installierte Abhängigkeiten | Einsatzgebiet |
|---|---|---|---|
| **Headless-Python-Toolbox (Core)** | `pip install -e .` | `numpy`, `scipy`, `pandas`, `PyWavelets`, `fooof`, `matplotlib` (**`0` Web-/UI-Pakete**) | HPC-Cluster, Jupyter-Notebooks, Kohorten-Pipelines, MCP-Server |
| **Klinischer Web-Arbeitsplatz** | `pip install -e ".[ui]"` | Core + `streamlit`, `plotly`, `streamlit-aggrid` | Interaktive Ambulanz-Software (`streamlit run main.py`) |

!!! tip "Strikte Zero-UI-Isolierung"
    Das Importieren und Ausführen von `commonsense_dbs` lädt niemals `streamlit`, `plotly` oder `st_aggrid` (in der CI sowohl statisch per AST-Prüfung als auch dynamisch im Subprozess mit `sys.modules["streamlit" | "plotly" | "st_aggrid"] = None` verifiziert). Anstelle von `@st.cache_data` nutzt `model.py` deterministische, threadsichere LRU-Caches (`OrderedDict` + `RLock` + `SHA-256`-Array-Hashing).

---

## 2. Praxisnahe End-to-End-Anwendungsbeispiele

### Anwendungsfall 1 · Multizentrische Chronische `aDBS`-Kohortenpipeline
Mehrere Percept™-`.json`-Visiten pro Patient zusammenführen und Tageswach- (`08:00–22:00`) vs. 24-Stunden-Zonenverweildauer, geschlossene `mA`-Ausgangskopplung (`I_min`/`I_max`-Pinning, nächtliche `mA`-Absenkung, Hysterese-Latch-Status) sowie zirkadiane Modulation als `pandas.DataFrame` exportieren:

```python
from pathlib import Path
import pandas as pd
import commonsense_dbs as csd

cohort_rows = []
for subj_dir in sorted(Path("cohort_exports").glob("sub-*")):
    json_files = sorted(subj_dir.glob("*.json"))
    session = csd.PerceptSession.from_files(json_files)

    res = session.compute_timeline_residency(awake_hours=(8, 22))
    circ = session.compute_circadian_heatmap(bin_minutes=10)

    for hemi, h_res in res["hemispheres"].items():
        awake = h_res.get("daytime_awake") or {}
        amp = h_res.get("amp_coupling") or {}
        c_hemi = (circ["heatmap"].get("hemispheres") or {}).get(hemi, {})
        cohort_rows.append(
            {
                "subject": subj_dir.name,
                "hemisphere": hemi,
                "operating_regime": h_res.get("operating_regime"),
                "adbs_duty_cycle_pct": h_res.get("adbs_duty_cycle_pct"),
                "awake_above_upper_pct": awake.get("pct_above"),
                "awake_in_zone_pct": awake.get("pct_between"),
                "awake_below_lower_pct": awake.get("pct_below"),
                "awake_mean_ma": amp.get("awake_mean_ma"),
                "sleep_reduction_pct": amp.get("sleep_reduction_pct"),
                "latch_state": amp.get("latch_state"),
                "circadian_day_night_delta_pct": c_hemi.get("pct_delta"),
            }
        )

df_cohort = pd.DataFrame(cohort_rows)
df_cohort.to_csv("chronic_adbs_cohort_summary.csv", index=False)
```

### Anwendungsfall 2 · `250 Hz` Artefaktbereinigung (`PATS` + `PARRM`) → `FOOOF`, Beta-Bursts, `FOI` & `2D PAC`
Kardiale EKG-Oberwellen (`PATS`) und gefaltete Hochfrequenz-Stimulationsalias-Linien (`PARRM`) bereinigen, QA-Diagnostik prüfen und anschließend `FOOOF` (`specparam`), Tinkhauser-Beta-Bursts, `FOI`-Alias-Prüfung und `2D PAC` berechnen:

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    "demo_data/demo_visit2_titration_calibration.json"
)

recs = session.list_streaming_recordings("BrainSense Streaming")
rec_id = [recs[0]["Recording"]]

cleaned = session.clean_streaming_artifacts(
    modality="BrainSense Streaming",
    recording_indices=rec_id,
    clean_ecg=True,
    clean_stim=True,
)
print("EKG-Gate:", cleaned["ecg_cleaning"]["gate_summaries"])
print("PARRM-Diagnostik:", cleaned["stim_cleaning"]["diagnostics"])

bursts = session.analyze_streaming_fooof_bursts(
    recording_indices=rec_id,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
    clean_ecg=True,
    clean_stim=True,
)
foi = session.recommend_sensing_foi(
    recording_indices=rec_id,
    nominal_stim_rate_hz=130.0,
    clean_ecg=True,
    clean_stim=True,
)
pac_2d = session.compute_pac_comodulogram(
    recording_indices=rec_id,
    phase_range=(13.0, 35.0),
    amp_range=(60.0, 120.0),
    n_surrogates=100,
    clean_ecg=True,
    clean_stim=True,
)
```

### Anwendungsfall 3 · Postoperatives Kontakt-Ranking (`MCR v2.1`: `6 Segmente` & `4 Ringe`) + `TW`-Fusion
Direktionalen Methoden-Konsens (`3/3` über Behnke 2025, Strelow 2022, Busch 2023) sowie `4 Ringe (0–3)` inklusive experimenteller normierter Behnke-Ringerweiterung (`3/3 (inkl. Experimentell)`) und klinischer Therapiefenster-Fusion (`mA`) auswerten:

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files("demo_data/demo_visit1_mapping.json")

mcr_seg = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
)
left_seg = mcr_seg["hemispheres"]["Left"]
print(
    "6-Segment #1:",
    left_seg["top1_contact"],
    left_seg["agreement"]["presentation_label"],
)

mcr_tw = session.rank_monopolar_contacts(
    method="behnke",
    contact_scope="directional_6",
    feature_mode="fooof_periodic_13_30",
    therapeutic_windows={
        "Left": [
            {"Contact": "1A", "Effect_mA": 1.2, "SE_mA": 4.2},
            {"Contact": "1B", "Effect_mA": 1.8, "SE_mA": 3.6},
        ]
    },
)
print("TW-Fusion:", mcr_tw["hemispheres"]["Left"]["therapeutic_window_fusion"])

mcr_ring = session.rank_monopolar_contacts(
    method="comparison",
    contact_scope="ring_4",
    experimental_extensions_enabled=True,
)
print(
    "4-Ring-Konsens:",
    mcr_ring["hemispheres"]["Left"]["agreement"]["presentation_label"],
)
```

### Anwendungsfall 4 · Akute `mA`-Dosis-Wirkungs-Kurve & Deskriptive LFP-Basisquantile

```python
import commonsense_dbs as csd

session = csd.PerceptSession.from_files(
    [
        "demo_data/demo_visit2_titration_calibration.json",
        "demo_data/demo_visit3_chronic_adbs.json",
    ]
)

dose_curves = session.compute_streaming_dose_response(target_band=(13.0, 30.0))
for item in dose_curves:
    dr = item["dose_response"]
    if dr.get("has_titration"):
        print(
            item["hemisphere"],
            "I_min:",
            dr.get("i_min_ma"),
            "I_max:",
            dr.get("i_max_ma"),
        )

# Deskriptive chronische Wach-Basisquantile (P25 / P50 / P75 — nur historische Referenz)
proposal = session.propose_adbs_thresholds(
    lower_pct=25.0, upper_pct=75.0, waking_only=True
)
print(proposal["hemispheres"])
```

### Anwendungsfall 5 · LLM- / MCP-Agentenintegration (`ENGINE_TOOL_SCHEMAS`)
Alle `22` deterministischen DSP- und Klinik-Tools für OpenAI, Gemini, Anthropic oder MCP-Server bereitstellen — mit garantierter `allow_nan=False`-JSON-Sicherheit:

```python
import json
import commonsense_dbs as csd

tools = csd.list_engine_tools()  # 22 strikte JSON-Schema-Tool-Definitionen

session = csd.PerceptSession.from_files(
    ["demo_data/demo_visit3_chronic_adbs.json"]
)
resp = csd.invoke_engine_tool(
    "compute_event_lfp_response",
    arguments={"event_filter": "Medication", "regime_filter": "adbs"},
    session=session,
    max_array_len=256,
)
payload_json = json.dumps(resp, allow_nan=False)

stateless_resp = csd.invoke_engine_tool(
    "inspect_session",
    arguments={"file_paths": ["demo_data/demo_visit1_mapping.json"]},
)
```

---

## 3. Vollständige `PerceptSession`-Funktionsreferenz

Alle Methoden gehören zu `commonsense_dbs.PerceptSession` (`commonsense_dbs/engine.py`).

### 3.1 Sitzungs-Laden, Metadaten, Longitudinales Delta & Export

| Funktion / Eigenschaft | Parameter & Standardwerte | Rückgabe | Zweck & Typische Verwendung |
|---|---|---|---|
| `PerceptSession.from_files(paths)` | `paths: str \| Path \| Sequence[str \| Path]` | `PerceptSession` | Lädt 1 oder mehrere Percept-`.json`-Dateien, sortiert chronologisch nach `SessionDate` und dedupliziert überlappende `LFPTrendLogs`. |
| `PerceptSession.from_bytes(payloads, file_names=None)` | `payloads: bytes \| Sequence[bytes]`, `file_names=None` | `PerceptSession` | Erzeugt eine Sitzung direkt aus UTF-8-JSON-Byte-Puffern im Arbeitsspeicher. |
| `PerceptSession.from_dicts(payloads, file_names=None)` | `payloads: Mapping \| Sequence[Mapping]`, `file_names=None` | `PerceptSession` | Erzeugt eine Sitzung aus bereits geparsten Python-Dictionaries. |
| `session.model` *(Property)* | — | `DataModel` | Direkter Zugriff auf die zugrunde liegende `DataModel`-Instanz. |
| `session.json_data` *(Property)* | — | `dict[str, Any]` | Zusammengeführtes, dedupliziertes Percept-JSON-Dictionary. |
| `session.available_modalities()` | — | `list[str]` | Listet alle in der Sitzung vorhandenen klinischen Modalitäten auf. |
| `session.session_summary()` | — | `dict[str, Any]` | Liefert `loaded_files`, `available_modalities`, `patient_info`, `device_info`, `battery_info`, `lead_config`, `session_integrity` und `triage_alerts`. |
| `session.export_merged_json(indent=None)` | `indent: int \| None = None` | `bytes` | Exportiert das zusammengeführte Multi-Visiten-JSON als UTF-8-Bytes. |
| `session.compute_longitudinal_delta()` | — | `dict[str, Any]` | Berechnet Impedanz-Drifts (`ΔΩ`, Flag ab `>= 400 Ω`) und Stimulationsparameter-Änderungen über mehrere Visiten. |
| `session.extract_group_history()` | — | `dict[str, Any]` | Liefert `{"records": [...], "spectra": [...]}` für `Group History` (`Groups A–D`). |
| `session.analyze_impedance()` | — | `dict[str, Any]` | Extrahiert monopolare Werte (`Ω`), bipolare `Contact × Contact`-Matrizen, Verläufe und Prüfhinweise (`< 250 Ω`, `3.000–4.000 Ω`, `> 4.000 Ω`). |
| `session.generate_emr_summary(clinician_notes="")` | `clinician_notes: str = ""` | `dict[str, Any]` | Generiert `"emr_plain_text"` sowie strukturierte Hardware-, Impedanz-, Timeline- und MCR-Abschnitte. |

### 3.2 Chronische `10-Min`-`LFP Timeline`, `aDBS`-Verweildauer, Zirkadianik & Ereignis-Spektren

| Funktion | Parameter & Standardwerte | Rückgabe | Zweck & Typische Verwendung |
|---|---|---|---|
| `session.prepare_timeline(...)` | `selected_dates=None`, `outlier_threshold=None`, `gap_threshold_hours=0.5`, `utc_offset_minutes=None` | `list[dict[str, Any]]` | Extrahiert 10-Minuten-`LFPTrendLogs` (`Percept LFP LSB / a.u.`) und `mA`-Spuren pro Hemisphäre unter Ausschluss zensierter Firmware-Werte (`< 0`, `71.582.788`). |
| `session.estimate_circadian_sleep_window(...)` | `selected_dates=None`, `utc_offset_minutes=None`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `dict[str, Any]` | Schätzt das nächtliche Niedrig-LFP-Schlaffenster per gütegeprüftem zirkulärem 2-Zustands-Fit (`reliable`, `awake_hours`, `sleep_start_hour`, `wake_hour`, `r2`, `drop_pct`, `n_days`). |
| `session.compute_timeline_residency(...)` | `selected_dates=None`, `custom_thresholds=None`, `awake_hours=(8, 22)`, `x_range=None`, `allowed_intervals=None`, `explicit_window=False` | `dict[str, Any]` | Berechnet 24h-, Tageswach- (`08:00–22:00`) und Schlaf-Zonenanteile (`pct_below`, `pct_between`, `pct_above`), `adaptive_bouts`, gemischte `cDBS + aDBS`-Stratifizierung, `amp_coupling` (`I_min`/`I_max`-Pinning, `sleep_reduction_pct`, `latch_state`) sowie deskriptive Basisquantile (`is_unconfigured_baseline`, `baseline_scope`, `baseline_p25`/`p50`/`p75`/`iqr`). `custom_thresholds` führt ausschließlich eine statische historische Bin-Auszählung durch (kein Closed-Loop-Modell). |
| `session.propose_adbs_thresholds(...)` | `selected_dates=None`, `lower_pct=25.0`, `upper_pct=75.0`, `awake_hours=(8, 22)`, `waking_only=True`, `explicit_window=False` | `dict[str, Any]` | Berechnet deskriptive Tageswach-Basisquantile (`P_low`, `P50`, `P_high` in `Percept LFP a.u.`) ohne Verzerrung durch nächtlichen Beta-Abfall. Nur historische Verteilungsstatistik — kein Closed-Loop-Rückkopplungsmodell. |
| `session.compute_event_lfp_response(...)` | `selected_dates=None`, `event_filter=None`, `window_min=(-30, 90)`, `pre_window_min=(-10, 0)`, `post_window_min=(30, 70)`, `regime_filter="all"` | `dict[str, Any]` | Richtet chronische LFP-Spuren an Patienten-Events aus (`"all"`, `"cdbs"` oder `"adbs"`). |
| `session.compute_circadian_heatmap(...)` | `selected_dates=None`, `bin_minutes=10`, `window_hours=None` | `dict[str, Any]` | Berechnet die `Datum × Uhrzeit`-Aktigraphie-Matrix (`day_median`, `night_median`, `% Day–Night Delta`), `distribution_shifts` (`P10–P90`-LFP- & `mA`-Verteilungsverschiebungen) und `sensing_epochs`. |
| `session.extract_frequency_snapshots(...)` | `event_name_filter=None` | `dict[str, Any]` | Extrahiert On-Chip-Ereignisspektren (`0–96,68 Hz` in `µVp`, `256-pt` vs. `64-pt`). |

### 3.3 `250 Hz`-Zeitreihen, Artefaktbereinigung & Akute `2 Hz`-Titration

| Funktion | Parameter & Standardwerte | Rückgabe | Zweck & Typische Verwendung |
|---|---|---|---|
| `session.list_streaming_recordings(modality="BrainSense Streaming")` | `modality` (`"BrainSense Streaming"`, `"Indefinite Streaming"`, `"BrainSense Survey"`, `"Calibration Tests"`) | `list[dict[str, Any]]` | Listet 1-basierte `"Recording"`-Indizes, Zeitstempel, Kanäle, Dauer (`s`), DBS-Einstellungen und Paketintegrität auf. |
| `session.preprocess_timedomain(td_data, ...)` | `td_data`, `*, reconstruct_virtual_rings=False`, `clean_ecg=False`, `clean_stim=False`, `stim_freq_hz=None`, `bandpass_hz=None`, `bandpass_order=3`, `crop_sec=None`, `concatenate_gaps=False` | `dict[str, Any]` | Sequenzielle Pipeline: virtuelle Kirchhoff-Ringe → `PATS`-EKG-Subtraktion → `PARRM`-Stimulationsbereinigung → Butterworth-Bandpass → Zeitfenster-Zuschnitt. |
| `session.extract_streaming_timedomain(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `stitch=False`, `outlier_threshold=None`, + Preprocessing-Flags | `list[dict[str, Any]]` | Extrahiert `250 Hz`-Signale (`µV`) inklusive optionalem Multi-Pass-Stitching und `PATS`/`PARRM`-Bereinigung. |
| `session.clean_streaming_artifacts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz=None`, `bandpass_hz=None`, `crop_sec=None`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `dict[str, Any]` | Liefert `"timedomain_data"` samt `"ecg_cleaning"`- und `"stim_cleaning"`-Qualitätsmetriken. |
| `session.extract_brainsense_lfp(...)` | `recording_indices=None`, `outlier_threshold=None` | `dict[str, Any]` | Extrahiert akute `2 Hz` / `20 Hz` On-Chip-`BrainSense LFP`- (`LSB / a.u.`) und `mA`-Verläufe. |
| `session.compute_streaming_dose_response(...)` | `recording_indices=None`, `target_band=(13.0, 30.0)`, `td_foi_mode="programmed"`, `td_custom_foi_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Berechnet gestufte oder kontinuierliche `mA`-Dosis-Wirkungs-Kurven über kausale `3,0 s`-Blöcke (`>= 6 s` garantiert Plateau; `< 3 s/Stufe` als `◇` gebinnt), `Mean ± SEM` (ohne Glättung) und `I_min < I_max` (`Upper > Lower`). |

### 3.4 Spektralanalyse (`FOOOF`), Bursts, `STFT`/`CWT`, `PAC`/`CFC` & `MCR v2.1`

| Funktion | Parameter & Standardwerte | Rückgabe | Zweck & Typische Verwendung |
|---|---|---|---|
| `session.analyze_streaming_fooof_bursts(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_range=(1.0, 40.0)`, `target_band=(13.0, 30.0)`, `percentile_threshold=75.0`, `aperiodic_mode="fixed"`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Median-Welch + `FOOOF` (`1/f` + Gauß-Peaks) sowie Tinkhauser-Hilbert-Burst-Quantifizierung (`bursts/min`, Dauer in `ms`, prolongierte Bursts `>= 400 ms`). |
| `session.recommend_sensing_foi(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `freq_band=(13.0, 30.0)`, `nominal_stim_rate_hz=None`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Empfiehlt die optimale `±2,5 Hz`-Percept-Mittenfrequenz (`FOI Hz`), prüft `SNR >= 1,2 dB` und warnt vor gefalteten Stimulationsaliasen. |
| `session.compute_spectrogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `nperseg=256`, `noverlap=192`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Lückensicheres `STFT`-Spektrogramm (`1,024 s` Fenster, `75 %` Überlappung bei `250 Hz`). |
| `session.compute_scalogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `bandwidth=1.5`, `center_freq=1.0`, `interval=0`, `target_band=(13.0, 30.0)`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | Segmentisoliertes komplexes Morlet-`CWT`-Skalogramm (`cmor1.5-1.0`). |
| `session.compute_cfc(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `low_freq=(13.0, 30.0)`, `high_freq=(60.0, 120.0)`, `n_bins=18`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `*, clean_ecg=False`, `clean_stim=False` | `list[dict[str, Any]]` | 1D-Gleitfenster-Frequenzkopplung (`"pac"`, `"ppc"`, `"aac"`). |
| `session.compute_pac_comodulogram(...)` | `modality="BrainSense Streaming"`, `recording_indices=None`, `phase_range=(4.0, 35.0)`, `amp_range=(45.0, 120.0)`, `phase_step=2.0`, `amp_step=5.0`, `n_bins=18`, `n_surrogates=0`, `method="pac"`, `*, clean_ecg=False`, `clean_stim=False` | `dict[str, Any]` | 2D-Tort-Modulationsindex-Komodulogramm inklusive optionaler Block-Shift-Surrogat-`Z`-Werte. |
| `session.rank_monopolar_contacts(...)` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `custom_band=(13.0, 30.0)`, `*, contact_scope="auto"`, `experimental_extensions_enabled=False`, `selected_extension_protocol_id=""`, `strelow_variant=None`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows=None` | `dict[str, Any]` | Vollständiges MCR-v2.1-Kontaktranking über `directional_6` (`/3`) und `ring_4` (`/2` bzw. `/3` inkl. experimenteller Erweiterung) samt `5 %`-Stromaufteilung, `0–2`/`1–3`-Sensing-Kompatibilität und optionaler `TW`-Fusion. |

---

## 4. Vollständige `ENGINE_TOOL_SCHEMAS`-Referenz (`22` Agenten-Tools)

Alle `22` Tools in `commonsense_dbs.ENGINE_TOOL_SCHEMAS` (`commonsense_dbs/tools_api.py`) akzeptieren optional `"file_paths": list[str]` (zustandslos) oder eine geladene `session=PerceptSession(...)` über `invoke_engine_tool(tool_name, arguments, session=..., max_array_len=512)`:

| # | Tool-Name | Schema-Parameter (zusätzlich zu optionalem `file_paths`) | Zugeordnete Methode |
|---|---|---|---|
| 1 | `inspect_session` | *(keine)* | `session.session_summary()` |
| 2 | `compute_longitudinal_delta` | *(keine)* | `session.compute_longitudinal_delta()` |
| 3 | `extract_group_history` | *(keine)* | `session.extract_group_history()` |
| 4 | `compute_timeline_residency` | `awake_start_hour=8`, `awake_end_hour=22`, `explicit_window=False`, `custom_thresholds` | `session.compute_timeline_residency(...)` |
| 5 | `estimate_circadian_sleep_window` | `utc_offset_minutes`, `min_sleep_hours=6`, `max_sleep_hours=8`, `min_days=3` | `session.estimate_circadian_sleep_window(...)` |
| 6 | `propose_adbs_thresholds` | `lower_pct=25.0`, `upper_pct=75.0`, `awake_start_hour=8`, `awake_end_hour=22`, `waking_only=True` | `session.propose_adbs_thresholds(...)` |
| 7 | `compute_event_lfp_response` | `event_filter`, `regime_filter="all"` (`"all" \| "cdbs" \| "adbs"`) | `session.compute_event_lfp_response(...)` |
| 8 | `compute_circadian_heatmap` | `bin_minutes=10`, `window_hours` | `session.compute_circadian_heatmap(...)` |
| 9 | `extract_frequency_snapshots` | `event_name_filter` | `session.extract_frequency_snapshots(...)` |
| 10 | `list_streaming_recordings` | `modality="BrainSense Streaming"` (`4` `250 Hz`-Modalitäten) | `session.list_streaming_recordings(...)` |
| 11 | `clean_streaming_artifacts` | `modality`, `recording_indices`, `clean_ecg=True`, `clean_stim=True`, `stim_freq_hz`, `bandpass_low_hz`, `bandpass_high_hz`, `crop_start_sec`, `crop_end_sec`, `concatenate_gaps=False`, `reconstruct_virtual_rings=False` | `session.clean_streaming_artifacts(...)` |
| 12 | `extract_brainsense_lfp` | `recording_indices` | `session.extract_brainsense_lfp(...)` |
| 13 | `compute_streaming_dose_response` | `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `td_foi_mode="programmed"`, `td_custom_foi_hz`, `clean_ecg=False`, `clean_stim=False` | `session.compute_streaming_dose_response(...)` |
| 14 | `recommend_sensing_foi` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `nominal_stim_rate_hz`, `clean_ecg=False`, `clean_stim=False` | `session.recommend_sensing_foi(...)` |
| 15 | `analyze_streaming_fooof_bursts` | `modality`, `recording_indices`, `band_low_hz=13.0`, `band_high_hz=30.0`, `percentile_threshold=75.0`, `clean_ecg=False`, `clean_stim=False` | `session.analyze_streaming_fooof_bursts(...)` |
| 16 | `compute_spectrogram` | `modality`, `recording_indices`, `nperseg=256`, `noverlap=192`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_spectrogram(...)` |
| 17 | `compute_scalogram` | `modality`, `recording_indices`, `bandwidth=1.5`, `center_freq=1.0`, `band_low_hz=13.0`, `band_high_hz=30.0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_scalogram(...)` |
| 18 | `compute_cfc` | `modality`, `recording_indices`, `method="pac"`, `window_sec=4.0`, `step_sec=0.5`, `clean_ecg=False`, `clean_stim=False` | `session.compute_cfc(...)` |
| 19 | `compute_pac_comodulogram` | `modality`, `recording_indices`, `method="pac"`, `n_surrogates=0`, `clean_ecg=False`, `clean_stim=False` | `session.compute_pac_comodulogram(...)` |
| 20 | `rank_monopolar_contacts` | `preferred_modality=""`, `method="comparison"`, `feature_mode="fooof_periodic_13_30"`, `contact_scope="auto"`, `experimental_extensions_enabled=False`, `strelow_variant`, `clean_ecg=False`, `clean_stim=False`, `therapeutic_windows` | `session.rank_monopolar_contacts(...)` |
| 21 | `analyze_impedance` | *(keine)* | `session.analyze_impedance()` |
| 22 | `generate_emr_summary` | `clinician_notes=""` | `session.generate_emr_summary(...)` |

---

## 5. Zustandslose Array-DSP-Nutzung (Ohne Percept-JSON-Dateien)

Externe LFP-Zeitreihen (z. B. BrainVision, EDF, NWB oder eigene NumPy-Arrays) lassen sich direkt über die zustandslosen DSP-Module in `commonsense_dbs` auswerten:

```python
import numpy as np
from commonsense_dbs import (
    DataProcessor,
    fooof_analyzer,
    pats,
    stim_artifact_remover,
)

fs = 250.0
raw_lfp_uv = np.random.default_rng(42).normal(0.0, 5.0, size=15000)

gate = pats.preflight_ecg_gate(raw_lfp_uv, fs=fs)
pats_out = pats.run_pats(raw_lfp_uv, gate["r_peaks"], fs=fs)
parrm_out = stim_artifact_remover.run_parrm(
    pats_out["clean_signal"], fs=fs, stim_freq_hz=130.0
)

freqs, psd = fooof_analyzer.compute_robust_welch_psd(
    parrm_out["clean_signal"], fs=fs
)
fit = fooof_analyzer.fit_fooof(freqs, psd, f_range=(2.0, 45.0), opt_model="bic")
bursts = fooof_analyzer.quantify_beta_bursts_and_trends(
    parrm_out["clean_signal"],
    fs=fs,
    target_band=(13.0, 30.0),
    percentile_threshold=75.0,
)

muller_res = DataProcessor.compute_muller_ring_level_estimates(
    {"01": 12.4, "02": 18.1, "03": 9.5, "12": 24.0, "13": 15.2, "23": 8.7},
    lead_model_or_pitch="B33005",
)
```

Die eigenständigen Autosummary-Einzelseiten aller `commonsense_dbs`-, `dsp`- und `core`-Funktionen finden Sie unter [**API-Referenz**](../api/index.md).
