# Core DSP & Export Reference

This curated reference renders the live Google-style Python docstrings, parameter types, physical units (`µV`, `Percept LFP a.u.`, `mA`, `Ω`, `Hz`, `dB`), and return contracts directly from CommonSense's **Layer 1 Signal-Processing (`dsp/`)** and **Core Clinical Export (`core/`)** entry points.

!!! note "Single-Source Parameter Contracts"
    All signatures and docstrings below are extracted automatically at build time from `dsp/*.py` and `core/*.py` via `mkdocstrings`. Internal Streamlit UI rendering helpers (`views/*.py`) are intentionally omitted to keep this reference focused on mathematical and clinical entry points.

---

## 1. Chronic LFP Timeline & Adaptive DBS (`dsp.timeline`)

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

## 2. `250 Hz` Streaming, Integrity Audit & Dose-Response (`dsp.streaming`)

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

## 3. Cardiac ECG Subtraction — PATS (`dsp.pats`)

::: dsp.pats.preflight_ecg_gate
    options:
      heading_level: 3

::: dsp.pats.run_pats
    options:
      heading_level: 3

---

## 4. Stimulation Artifact Removal — PARRM (`dsp.stim_artifact_remover`)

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

## 5. Aperiodic (`1/f`) & Peak Fit (`FOOOF` / `specparam`) & Beta Bursts (`dsp.fooof_analyzer`)

::: dsp.fooof_analyzer.fit_fooof
    options:
      heading_level: 3

::: dsp.fooof_analyzer.quantify_beta_bursts_and_trends
    options:
      heading_level: 3

---

## 6. Directional Contact Ranking — MCR (`dsp.monopolar_review`)

::: dsp.monopolar_review.MonopolarReviewProcessor
    options:
      heading_level: 3
      members:
        - compute_fractional_current_split
        - recommend_brainsense_foi_and_check_aliases
        - prepare_monopolar_review_ranking

---

## 7. Time-Frequency & Cross-Frequency Coupling (`dsp.time_frequency`, `dsp.pac_cfc`)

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

## 8. Lead Impedance & Longitudinal Hardware Delta (`dsp.device_lead`)

::: dsp.device_lead.DeviceLeadProcessor
    options:
      heading_level: 3
      members:
        - process_impedance_data
        - compute_longitudinal_session_delta

---

## 9. Clinical Reports, Snapshots & Zero-PHI Scrubbing (`core`)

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
