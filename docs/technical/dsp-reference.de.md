# DSP- & Export-API-Referenz

Diese kuratierte API-Referenz dokumentiert die aktuellen Python-Docstrings im Google-Stil, Parametertypen, physikalischen Einheiten (`µV`, `Percept LFP a.u.`, `mA`, `Ω`, `Hz`, `dB`) sowie Rückgabeverträge direkt aus den **Layer-1-Signalverarbeitungsmodulen (`dsp/`)** und den **klinischen Kern-Exportfunktionen (`core/`)** von CommonSense.

!!! note "Automatisch generierte Schnittstellenverträge (Single Source of Truth)"
    Sämtliche Funktionssignaturen und Docstrings werden beim Dokumentations-Build über `mkdocstrings` unmittelbar aus `dsp/*.py` und `core/*.py` extrahiert. Interne Streamlit-Darstellungshilfen (`views/*.py`) sind bewusst ausgespart, um die Referenz auf mathematische und klinische Kernschnittstellen zu fokussieren.

---

## 1. Chronische LFP-Timeline & Adaptive THS (`dsp.timeline`)

::: dsp.timeline.TimelineProcessor
    options:
      heading_level: 3
      members:
        - prepare_lfp_plot_data
        - summarize_sensing_epochs
        - compute_threshold_zone_residency
        - prepare_circadian_actigraphy_heatmap
        - compute_event_triggered_lfp_response
        - compute_adbs_threshold_proposal

---

## 2. `250 Hz` BrainSense™ Streaming, Integritätsprüfung & Dosis-Wirkung (`dsp.streaming`)

::: dsp.streaming.StreamingProcessor
    options:
      heading_level: 3
      members:
        - audit_json_session_integrity
        - extract_paired_brainsense_lfp_for_channel
        - reconstruct_indefinite_streaming_virtual_rings
        - apply_pats_ecg_removal
        - apply_stim_artifact_removal
        - compute_streaming_dose_response

---

## 3. Kardiale EKG-Artefaktbereinigung — PATS (`dsp.pats`)

::: dsp.pats.preflight_ecg_gate
    options:
      heading_level: 3

::: dsp.pats.run_pats
    options:
      heading_level: 3

---

## 4. Stimulationsartefakt-Bereinigung — PARRM (`dsp.stim_artifact_remover`)

::: dsp.stim_artifact_remover.find_period_lfp_parrm
    options:
      heading_level: 3

::: dsp.stim_artifact_remover.scan_narrowband_artifact_peaks
    options:
      heading_level: 3

::: dsp.stim_artifact_remover.run_parrm
    options:
      heading_level: 3

---

## 5. Aperiodische (`1/f`-) & Peak-Anpassung (`FOOOF` / `specparam`) & Beta-Bursts (`dsp.fooof_analyzer`)

::: dsp.fooof_analyzer.fit_fooof
    options:
      heading_level: 3

::: dsp.fooof_analyzer.quantify_beta_bursts_and_trends
    options:
      heading_level: 3

---

## 6. Direktionales Kontaktranking — MCR (`dsp.monopolar_review`)

::: dsp.monopolar_review.MonopolarReviewProcessor
    options:
      heading_level: 3
      members:
        - compute_fractional_current_split
        - recommend_brainsense_foi_and_check_aliases
        - prepare_monopolar_review_ranking

---

## 7. Zeit-Frequenz-Analyse & Frequenzkopplung (`dsp.time_frequency`, `dsp.pac_cfc`)

::: dsp.time_frequency.TimeFrequencyProcessor
    options:
      heading_level: 3
      members:
        - prepare_brainsense_timedomain_spectrogram
        - prepare_brainsense_timedomain_scalogram

::: dsp.pac_cfc.PacCfcProcessor
    options:
      heading_level: 3
      members:
        - prepare_brainsense_timedomain_cfc
        - prepare_2d_pac_comodulogram

---

## 8. Elektrodenimpedanz & Longitudinales Hardware-Delta (`dsp.device_lead`)

::: dsp.device_lead.DeviceLeadProcessor
    options:
      heading_level: 3
      members:
        - process_impedance_data
        - compute_longitudinal_session_delta

---

## 9. Klinische Berichte, Snapshots & Zero-PHI-Scrubbing (`core`)

::: core.report_exporter.ClinicalReportExporter
    options:
      heading_level: 3
      members:
        - build_snapshot_export_bytes
        - generate_readonly_html_report
        - generate_emr_clinical_note

::: core.diagnostics.scrub_zero_phi_text
    options:
      heading_level: 3

::: core.diagnostics.build_zero_phi_crash_report
    options:
      heading_level: 3
