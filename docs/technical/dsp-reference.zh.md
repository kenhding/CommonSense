# 核心数字信号处理（DSP）与临床导出 API 参考

本精选 API 参考直接提取并渲染 CommonSense **第 1 层数字信号处理引擎（`dsp/`）** 与 **核心临床报告导出服务（`core/`）** 源码中的 Google 风格 Python 文档字符串、参数类型、物理量纲（`µV`、`Percept LFP a.u.`、`mA`、`Ω`、`Hz`、`dB`）及返回值契约。

!!! note "单一事实来源参数契约"
    下方所有函数签名与文档字符串均在构建文档时通过 `mkdocstrings` 从 `dsp/*.py` 与 `core/*.py` 自动提取生成。内部 Streamlit 界面渲染辅助函数（`views/*.py`）已刻意省略，以聚焦于纯粹的数学建模与临床计算入口。

---

## 1. `LFP Timeline` 与自适应 DBS (`dsp.timeline`)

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

## 2. `250 Hz` `BrainSense Streaming`、数据完整性审查与量效关系 (`dsp.streaming`)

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

## 3. 心电伪迹模板减除 — PATS (`dsp.pats`)

::: dsp.pats.preflight_ecg_gate
    options:
      heading_level: 3

::: dsp.pats.run_pats
    options:
      heading_level: 3

---

## 4. 周期性刺激伪迹重建去除 — PARRM (`dsp.stim_artifact_remover`)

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

## 5. 非周期（`1/f`）与谱峰拟合 (`FOOOF` / `specparam`) 与 Beta 振荡簇发 (`dsp.fooof_analyzer`)

::: dsp.fooof_analyzer.fit_fooof
    options:
      heading_level: 3

::: dsp.fooof_analyzer.quantify_beta_bursts_and_trends
    options:
      heading_level: 3

---

## 6. 方向性单极触点审查 — MCR (`dsp.monopolar_review`)

::: dsp.monopolar_review.MonopolarReviewProcessor
    options:
      heading_level: 3
      members:
        - compute_fractional_current_split
        - recommend_brainsense_foi_and_check_aliases
        - prepare_monopolar_review_ranking

---

## 7. 时频分析与跨频段相位-幅值耦合 (`dsp.time_frequency`, `dsp.pac_cfc`)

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

## 8. `Impedance` 电极阻抗与跨随访硬件增量追踪 (`dsp.device_lead`)

::: dsp.device_lead.DeviceLeadProcessor
    options:
      heading_level: 3
      members:
        - process_impedance_data
        - compute_longitudinal_session_delta

---

## 9. 临床报告、会话快照与零患者隐私脱敏 (`core`)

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
