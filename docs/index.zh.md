---
hide:
  - navigation
  - toc
---

<div class="cs-hero" markdown>

<div class="cs-hero__eyebrow">Medtronic Percept™ PC / RC · 临床用户手册 · v{{ app_version }}</div>

# CommonSense

<p class="cs-hero__lead">
面向 Medtronic（美敦力）Percept™ 脑深部电刺激（DBS）程控仪导出数据的临床可视化、基于物理模型的伪迹减除与纵向自适应脑深部电刺激（aDBS）分析平台——专为运动障碍病学神经内科医师、功能神经外科医师、DBS 程控专科护士及转化神经电生理学者设计。
</p>

<div class="cs-hero__actions" markdown>
[安装与首次启动](getting-started/installation.md){ .cs-btn .cs-btn--primary }
[5 分钟示例数据集导览](getting-started/demo-tour.md){ .cs-btn .cs-btn--tonal }
[打开在线网页演示 ↗](https://percept-dbs-json.streamlit.app/){ .cs-btn .cs-btn--ghost target="_blank" }
</div>

<div class="cs-spec-strip">
  <div>
    <span class="cs-spec-item__k">数据隐私</span>
    <span class="cs-spec-item__v">100% 本地离线运行 (GDPR)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">支持设备</span>
    <span class="cs-spec-item__v">Percept™ PC (B35200) 与 RC (B35300)</span>
  </div>
  <div>
    <span class="cs-spec-item__k">电极几何构型</span>
    <span class="cs-spec-item__v">SenSight™ B33005 / B33015 与四触点环形电极</span>
  </div>
  <div>
    <span class="cs-spec-item__k">核心信号引擎</span>
    <span class="cs-spec-item__v">PATS · PARRM · FOOOF · MCR v2.1 · Python/AI SDK</span>
  </div>
</div>

</div>

## 按临床工作流浏览

<div class="grid cards" markdown>

-   **:material-download-circle-outline: 安装与首次启动**

    ---

    在 Windows、macOS 或 Linux 医院工作站上本地离线运行 CommonSense，或安装零 UI 依赖的 `commonsense_dbs` Python 工具箱。

    [:octicons-arrow-right-24: 安装与首次启动](getting-started/installation.md)

-   **:material-compass-outline: 3 次随访临床示例导览**

    ---

    通过真实感双侧丘脑底核（STN）纵向病例，完整体验 `cDBS` 基线评估、阶梯电流（`mA`）刺激测试、`aDBS` 闭环激活与居家回退审查全流程。

    [:octicons-arrow-right-24: 3 次随访示例数据集导览](getting-started/demo-tour.md)

-   **:material-stethoscope: 临床用户手册**

    ---

    逐模块详解临床程控工作流、交互式控件操作、完整算法参数表及权威文献依据。

    [:octicons-arrow-right-24: 打开临床用户手册](clinical-manual/workspace-and-upload.md)

-   **:material-code-braces: Python 工具箱与智能体 SDK (`commonsense_dbs`)**

    ---

    在 Jupyter、队列批处理脚本或 `22` 个 LLM/MCP 函数调用工具中无界面运行 100% 临床与信号处理流水线。

    [:octicons-arrow-right-24: Python 工具箱与智能体 SDK](technical/python-toolbox-and-api.md)

-   **:material-function-variant: 信号物理机制与算法验证**

    ---

    深入解析 Percept™ 双通路硬件物理机制（`250 Hz µV` 与芯片端 `LSB/a.u.`）、`PATS` / `PARRM` / `FOOOF` / `MCR` 数学建模及 `n = 420` 半球队列验证基准。

    [:octicons-arrow-right-24: 技术规范与方法学](technical/methods-and-validation.md)

</div>

---

## 临床核心功能矩阵

| 临床阶段 | CommonSense 功能模块 | 解答的核心临床问题 |
|---|---|---|
| **会话质控与跨随访合并** | [工作区与数据完整性审查](clinical-manual/workspace-and-upload.md) | 遥测会话是否异常中断（**会话中断标志** / `AbnormalEnd`）？无线数据包是否完整传输（`GlobalPacketSizes`、`TicksInMses`）？局部场电位（LFP）生物标志物与电极阻抗在多次随访间如何演变？ |
| **术后方向性触点标测** | [单极触点审查与排序 (`MCR`)](clinical-manual/directional-mcr-and-impedance.md) | 哪一枚方向性分段触点（`1A–1C`、`2A–2C`）最贴近靶向振荡源（Sweet Spot）？应如何按 `5%` 步长分配刺激电流并匹配 `0–2` / `1–3` 对称双极感知配对？ |
| **信号真伪鉴别与去伪迹** | [`250 Hz` `BrainSense Streaming` 与伪迹去除](clinical-manual/streaming-and-titration.md) | 低 Beta 谱峰究竟是真实神经振荡，还是左胸脉冲发生器（IPG）耦合的心电 R 波谐波（`PATS`）或定时器量化折叠的刺激混叠伪迹（`PARRM`）？ |
| **幅值递增程控与生物标志物** | [量效关系曲线、非周期（`1/f`）与谱峰拟合及 `PAC`](clinical-manual/streaming-and-titration.md) | 刺激电流在何处平台（I<sub>min</sub> 至 I<sub>max</sub>）有效抑制长时程病理性 Beta 簇发（`>= 400 ms`），并调控去除 `1/f` 背景后的周期峰（高于 `1/f` 的 `dB`，`FOOOF` / `specparam`）与二维 `PAC`？ |
| **居家慢性监测与 `aDBS`** | [`LFP Timeline` 与 `aDBS`](clinical-manual/chronic-lfp-and-adbs.md) | 日间清醒期（`08:00–22:00`）处于 **上 / 下 LFP 阈值**（`UpperLfpThreshold` / `LowerLfpThreshold`）各区间的驻留率是多少？患者居家期间是否切回开环 `cDBS`？服药后 LFP 抑制动力学如何？ |
| **电极安全监测与会话归档** | [`Impedance`、会话快照与摘要报告](clinical-manual/reports-and-accessibility.md) | 是否存在触点逼近断路（`> 4,000 Ω`）或短路（`< 250 Ω`）安全边界？支持一键归档可重载 `.json` 会话快照、独立交互式 `.html` 摘要报告或 `EN`/`DE`/`中文` 病历参数摘要。 |

---

## 100% 本地离线计算与临床数据隐私保护（GDPR）

!!! info "独立桌面模式下零云端遥测传输"
    在运行独立离线桌面安装包（Windows、macOS、Linux）或本地 Python 部署时，**100% 的 JSON 解析、数字信号处理与摘要报告生成均在医院工作站本地内存中完成**。任何患者身份标识、电生理波形或会话文件均不会上传至外部服务器。

    即使发生意外软件异常，CommonSense 可选的[零患者隐私（Zero-PHI）临床异常恢复机制](clinical-manual/reports-and-accessibility.md#5-zero-phi-clinical-error-recovery)也会在展示透明文本预览前，确定性地剥离所有患者姓名、ID、出生日期、设备序列号、日历时间戳及本地文件路径，供临床医师审阅确认。

---

## 支持的植入硬件与生物标志物频段预设

- **神经刺激器（脉冲发生器，IPG）：** Medtronic Percept™ PC（`B35200`）与 Percept™ RC（`B35300`）（`ReportJson` `.json` 导出文件）
- **方向性与环形电极：** SenSight™ `B33005`（`0.5 mm` 间距）与 `B33015`（`1.5 mm` 间距，`1-3-3-1` 构型），以及经典四触点环形电极 `3389`、`3387` 与 `3391`
- **神经振荡频段预设：** **Beta 频段（`13–30 Hz`）**、**低频 Beta（`13–20 Hz`，帕金森病运动迟缓/肌强直）**、**高频 Beta（`20–30 Hz`）**、**扩展 Beta 频段（`13–35 Hz`）**、**Theta–Alpha 频段（`4–12 Hz`，肌张力障碍 / 震颤）**、**Theta 频段（`4–8 Hz`，肌张力障碍 / 震颤）**、**窄带精细 Gamma（`60–90 Hz`，左旋多巴开期 / 异动症）** 以及 **自定义频段（`Hz`）**

---

*由德国维尔茨堡大学医院（University Hospital Würzburg）神经内科 **神经工程、信号分析与人工智能实验室（NESA-AI）** 研发。*
