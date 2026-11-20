# 3 次随访示例数据集导览

CommonSense 内置了一套 **100% 匿名去标识化（Zero-PHI）的 3 次随访纵向双侧丘脑底核（STN）示例数据集**（`DEMO_SUBJECT, STN_01`），无需准备外部 `.json` 文件，临床医师只需一键点击即可完整体验所有诊断与程控工作流。

---

## 示例病例临床档案

- **匿名受试者标识：** `DEMO_SUBJECT, STN_01`（`PatientId: DEMO-STN-001`）
- **植入电极与脉冲发生器（IPG）：** 双侧 **STN** · Medtronic（美敦力）**SenSight™ `B33005`**（`1-3-3-1` 方向性构型，`0.5 mm` 触点间距）· **Percept™ RC (`B35300`)** 植入于 **左前胸囊袋（`CHEST_LEFT`）**
- **纵向双极感知配对配置：** 三次随访全程保持恒定双侧 **`1–3` 双极感知配对（中心频率 `19.53 Hz` 低频 Beta）**（横跨术后第 1、第 4 与第 7 个月共 `38` 个有效记录日），无需担心中心频率（`FOI`）重编程导致的跨随访幅值断层，可直接进行纵向功率对比。

```mermaid
flowchart LR
    V1["随访 1 (2025年1月)<br/>30 通道 BrainSense Survey MCR<br/>60s Indefinite Streaming<br/>8 天开环 cDBS 基线"] --> V2["随访 2 (2025年4月)<br/>阶梯电流 mA 测试<br/>PATS 与 PARRM 去伪迹<br/>门诊 cDBS 切换至 aDBS"]
    V2 --> V3["随访 3 (2025年7月)<br/>重校准慢性闭环 aDBS<br/>48h 居家 cDBS 回退<br/>昼夜节律与病历交接"]
```

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/chronic_adbs_timeline.svg" alt="3 次随访纵向开环 cDBS 至双阈值闭环 aDBS 临床演变时间轴">
  </div>
  <figcaption>
    <strong>图 1 · 合并后的 3 次随访纵向临床轨迹（<code>DEMO_SUBJECT, STN_01</code>，左侧 STN <code>1–3</code>）。</strong>
    随访 1 建立开环 <code>cDBS</code> 基线（无底色区域）；随访 2 开启闭环双阈值自适应刺激 <code>Dual-Threshold aDBS</code>（<code>[382, 969] a.u.</code>，临床浅蓝底色配翠绿/青绿色上下阈值边界）；随访 3 记录重新校准后的慢性 <code>aDBS</code>（<code>[409, 1,100] a.u.</code>），以及期间一次持续 48 小时的院外居家恒流 <code>cDBS</code> 主动回退事件。
  </figcaption>
</figure>

---

## 启动示例数据集

1. 打开 CommonSense（可在右上角 **界面语言** 切换至 **简体中文**），在上传区下方找到内置纵向 STN 示例病例卡片。
2. 将 **示例随访范围** 保持为默认的 **`全部 3 次随访 — 双侧 STN 完整纵向病程（默认）`**（也可单独选择 `随访 1`、`随访 2` 或 `随访 3` 独立检视单次门诊记录）。
3. 点击 **`加载示例数据集`**。

CommonSense 会自动按时间顺序合并 `demo_visit1_mapping.json`、`demo_visit2_titration_calibration.json` 与 `demo_visit3_chronic_adbs.json`，运行预检数据完整性核查（检查 **会话中断标志**［`AbnormalEnd` / `FullyReadForSession` / `ReadAllStatus`］、**预期数据包计数**［`GlobalPacketSizes` / `GlobalSequences`］与 **硬件数据包时间戳**［`TicksInMses` / `TicksInSec`］），填充左侧 **患者与植入硬件** 边栏，并解锁顶部的 **`临床门诊工作流预设`** 一键切换栏（`单极程控筛查`、`常规门诊随访`、`闭环 aDBS 校准与审查`）。

---

## 第一步 — 随访 1：方向性单极触点审查（`MCR`）与基线 `cDBS`

*（提示：点击 `临床门诊工作流预设` 栏中的 **`单极程控筛查`**，即可自动展开步骤 1A–1B 所需面板。）*

### 1A. 检视硬件状态与高阻抗触点预警
1. 在 **选择数据模态** 下打开 **`Impedance`**（电极阻抗），依次查看 **`电极触点阻抗视图`** 与 **`跨随访阻抗演变轨迹`**。
2. 注意顶部的分级安全提示：系统精准标出 **右侧触点 `3`（`3,480 Ω`）**——这是一枚未投入使用的背侧环形触点阻抗偏高——同时在随访 3 中检测到 **左侧 `1B`** 出现 **`+620 Ω`** 的纵向阻抗漂移（由 `1,120 Ω` 升至 `1,740 Ω`），而所有当前激活的刺激与感知触点均安全处于正常临床阻抗范围内。

### 1B. 基于 30 通道 `BrainSense Survey` 的方向性触点排序
1. 切换至 **`BrainSense Survey`**（电极感知扫描；开启 **`自动关联勾选同侧完整 3 轮 BrainSense Survey 记录`** 会自动将同侧连续 3 个 `Survey 轮次` 整合为 `左侧 15 通道 + 右侧 15 通道`），并在 **展开进阶电生理分析面板** 中勾选 **`单极触点排序 (MCR) 与三维电极图`**。
2. 审阅 **临床单极触点审查摘要卡片**、**三维 SenSight™ 电极示意图** 以及默认的 **方法一致性** 视图（在 `1A–2C` 上对比 `Behnke 1/d²`、`Strelow 1/d`、`Busch 纵向×侧翼环`）：
    - **左侧 STN：** 方向性分段 **`1B`（`#1`）** 在 `Strelow 1/d` 与 `Busch` 下居首，`Behnke 1/d²` 提名 **`1A`**，达成 **`2/3 种方法一致`** 指向 **`1B`**（`3/3 层级 1`）；临床医师可在多方法对比矩阵与任一独立已发表方法（`Behnke`、`Strelow`、`Busch`）间自由切换，**`Medtronic Percept™ 程控平板刺激与感知配对建议`** 徽章自动将第 `1` 层刺激映射至对称侧翼双极感知配对 **`Sense 0–2`**（若刺激第 `2` 层则映射至 **`Sense 1–3`**）。
    - **右侧 STN：** 方向性分段 **`1A`（`#1`）** 在全部三种方向性估计器（`Behnke`、`Strelow`、`Busch`）中均居首位，达成 **`3/3 种方法一致`** 指向 **`1A`**。
3. 查看 **三维电生理质心与方向性分流比例（`5%` 程控仪步长量化）** 以及同轮次 `180° 相位反转` / `轮内加权相位滞后指数（wPLI）` 检验；也可在标签页 1 中展开 **`床旁临床治疗窗（mA）与副作用融合评估`**，将电生理 LFP 评分与床旁实测起效/副作用电流阈值（治疗窗）融合排序。

### 1C. 探索 `60 s` `Indefinite Streaming`（`FOOOF`、Beta 簇发与 `PAC`）
1. 切换至 **`Indefinite Streaming`**（关刺激 6 通道连续流式传输），勾选随访 1 的 `60 s` 关刺激记录（双侧共 `6` 个宽间距环形通道）。
2. 在四栏式工具栏的 **`数据过滤`** 下启用 **`Virtual Ring (0-1, 1-2, 2-3)`**，通过基尔霍夫（Kirchhoff）代数差分链重建相邻窄间距环形通道。
3. 在 **展开进阶电生理分析面板** 下启用 **非周期（`1/f`）与谱峰拟合** 及 **Beta 振荡簇发**（`Beta 簇发与 FOOOF 峰值趋势`，可按需开启 **BIC 谱峰模型优选**；`FOOOF` / `specparam`，Donoghue et al., 2020；`ms-specparam`），检视剥离 `1/f` 非周期背景后的 Beta 周期峰（`19–25 Hz`，高于 `1/f` 背景显著度最高达 `+15.9 dB`）以及 Tinkhauser 长时程簇发（`>= 400 ms`）。
4. 勾选 **`跨频段耦合 (CFC)`**，查看 **二维 Tort 调制指数（MI）共调制图**（展示 `13–30 Hz` 相位对高频幅值的耦合调制）。

---

## 第二步 — 随访 2：左右侧 `mA` 阶梯滴定、洁净心电 `PATS` 去噪与 `aDBS` 激活

### 2A. 无低频伪迹隆起的 `PATS` 心电减除（`Rec 12 · 0-2-Left`）
1. 切换至 **`BrainSense Streaming`**，选择 **`Rec 12 · 0-2-Left`**（`167.5 s`，`110 Hz DBS`）。
2. 观察原始谱中规整的 `75.7 bpm` 心电 QRS 节律（`自相关 = 0.600`、`RR 变异系数 = 0.063`）在 `4–15 Hz` 产生的清晰谐波梳状峰，且无慢波运动或基线漂移隆起。
3. 在四栏式工具栏的 **`伪迹去除流水线（按序执行）`** 中（默认已启用 `1.0–100.0 Hz` 零相位 **`带通滤波`**）：
    - 勾选 **`心电伪迹去除 (PATS)`** 并展开 **`心电伪迹抑制面板 (PATS)`**，依次检视全部通过的三级门控指标、去伪迹前后波形对比（总方差降低 `66.2%`）、QRS 模板、Welch 功率谱密度（将全部心电梳状谐波压回平滑无隆起的 `1/f` 背景，同时完整保留 `22.7 Hz` 处 `+6.1 dB` 的 Beta 峰），以及 **`去伪迹前后时频谱对比`**。

### 2B. `PARRM` 窄带刺激伪迹筛查与去除
1. 保持选中 **`Rec 12 · 0-2-Left`**（`110 Hz DBS` 带内刺激谱线）。
2. 在 **`伪迹去除流水线（按序执行）`** 中勾选 **`刺激伪迹去除 (PARRM)`** 并展开 **`刺激伪迹抑制面板 (PARRM)`**，检视亚采样级周期精化谐波减除过程，避免传统陷波滤波器带来的相位振铃与频谱凹坑。

### 2C. 刺激开启下动态 `mA` 阶梯滴定与量效关系分析（`Rec 1 · 0-2-Left` 与 `Rec 2 · 1-3-Right`）
1. 从内置的 12 段单侧 `BrainSense Streaming` 滴定记录中选择 **`Rec 1 · 0-2-Left`**（`354.2 s`，`125 Hz DBS`）或 **`Rec 2 · 1-3-Right`**（`270.5 s`，`125 Hz DBS`）。
2. 向下滚动至 **`阶梯刺激测试与量效关系分析`** 面板，对比 **`Rec 1 · 左侧`（`10` 阶梯 `0.00 → 3.50 mA`，峰值抑制率 `91.1%`，I<sub>min</sub> = 1.00 mA，I<sub>max</sub> = 2.00 mA）** 与 **`Rec 2 · 右侧`（`7` 阶梯 `0.00 → 2.50 mA`，峰值抑制率 `93.5%`，I<sub>min</sub> = 1.00 mA，I<sub>max</sub> = 1.50 mA）** 的两个同步标签页：
    - **标签页 1（`2 Hz 芯片端 LFP [a.u. · 256 点 FFT]`）：** 在剔除切换瞬态后计算无偏阶梯 **均值 ± 标准误（Mean ± SEM）**（悬停提示同时显示阶梯中位数）。
    - **标签页 2（`250 Hz 时域感知 LFP [µV_rms]`）：** 基于 `1.0 s` 滑动均方根（RMS）窗口评估稳态平台（自动剔除电流切换后 `1.5 s` 瞬态过渡段），并将 `µV_rms` 特征点映射回等效的 Percept™ `a.u.` 闭环阈值。
3. 在 **I<sub>min</sub> / I<sub>max</sub> 判定策略** 中自由切换 **`LFP 曲线特征点（ED20 响应起始点 / ED75 平台拐点）`**、**以最大抑制阶梯作为 I<sub>max</sub>** 与 **`临床手动指定测试电流阶梯 (mA)`**。

---

## 第三步 — 随访 1–3 纵向合并：`LFP Timeline` 与自适应 DBS

切换至 **`LFP Timeline`**（居家慢性 LFP 时间轴；或直接点击 **`常规门诊随访`** 工作流预设），检视横跨 7 个月随访期的全部 **6 段连续 `cDBS <-> 双阈值直接 aDBS` 治疗演进区间**：

| 时间轴阶段 | 激活治疗模式 | 图表核心观察要点 |
|---|---|---|
| **1月08日 – 1月15日（随访 1）** | 纯 `Group A` **`cDBS`**（左 `3.30 -> 3.80 mA` / 右 `2.30 mA`） | 恒定平坦的 `mA` 电流轨迹，伴随午后 **`剂末现象（Wearing-Off）`** LFP 飙升及 `服药（Medication）` 事件标记——直观揭示引入闭环治疗的临床指征。 |
| **4月01日 – 4月04日 `16:24 UTC`** | 随访 2 诊前 **`cDBS`** 导入期 | 门诊程控前连续约 `3.4` 天的恒流开环基线记录。 |
| **4月04日 `16:24 UTC` – 4月15日** | 门诊激活 **`双阈值 aDBS`**（`Group D`） | 阶跃进入闭环自适应刺激（`左侧 2.50–4.00 mA` `[382, 969] a.u.`；`右侧 1.30–3.30 mA` 宽裕保守阈值 `[709, 2,003] a.u.`），呈现浅蓝背景着色与动态 `mA` 电流跟随。 |
| **7月01日 – 7月08日 `09:00 UTC`** | 重新校准的 **`双阈值 aDBS`** | 随访 3 收紧后的双阈值（`左侧 [409, 1,100] a.u.`，`右侧 [305, 951] a.u.`）积极响应日间 Beta 波动（右侧日间高阈值越界占比 `> 40%`）。 |
| **7月08日 `09:00` – 7月10日 `09:00 UTC`** | **`48h` 居家开环 `cDBS` 主动回退** | 在患者记录一次 **`异动症（Dyskinesia）`** 事件后，患者通过手持程控器切换至 `Group A` 开环 `cDBS` 达 48 小时（背景恢复无底色、电流呈水平直线、自动隐藏阈值虚线），随后重新切回 `Group D` `aDBS`。 |
| **7月10日 `09:00` – 7月15日** | 恢复 **`双阈值 aDBS`** | 闭环双阈值自适应调节平稳恢复，直至随访 3 门诊程控读取。 |

在 **Chronic LFP Timeline**（`LFP Timeline`）内继续向下滚动，可依次检视：

- **自适应 aDBS 双阈值驻留率与开环基线分位数：** 对比 `日间清醒时段（08:00–22:00）` 与 `夜间睡眠时段（22:00–08:00）` 在硬件配置的 **上 / 下 LFP 阈值**（`Groups` / `SensingConfig` 中的 `UpperLfpThreshold` 与 `LowerLfpThreshold`，单位 `Percept LFP a.u.`，`1 LSB ≈ 0.01 µV²`；Medtronic plc, `UC202012929dEN`; Stanslaski et al., 2024）下的实测硬件驻留率。对于未配置自适应阈值的开环 `cDBS` 阶段，CommonSense 仅展示描述性基线分位数（`清醒期 P25 / P50 / P75` 与夜间变化），不进行同义反复的模拟；可选的 **`自定义参考线`** 亦明确限定为不含闭环反馈模型的历史分箱计数。
- **昼夜 LFP 热图：** 验证生理性夜间睡眠 Beta 功率抑制（对比 `00:00–06:00` 与 `08:00–20:00`；van Rheede et al., 2022）。
- **事件前后 LFP 响应（`-30` 至 `+90 min`）：** 对齐患者记录的 `Medication`（服药）事件，定量评估服药后的 LFP 抑制幅度（Feldmann et al., 2021）。
- **患者事件频谱快照 PSD（`256 点 FFT`）：** 叠加对比 `Wearing-Off`（剂末期）、`Good Motor State`（良好运动状态）与 `Dyskinesia`（异动症）状态下采集的完整 `0–96.68 Hz` 频谱（共 `18` 份内置 FFT 快照，`µVp` 峰值微伏幅值；`Medication` 为纯时间戳标记事件，供上方事件前后 LFP 响应评估）。

---

## 第四步 — 导出会话快照、独立交互式摘要报告或病历参数摘要

1. 在左侧边栏底部开启 **色觉无障碍模式**，预览无障碍 Okabe–Ito 语义配色重映射（Wong, 2011）与 `Cividis` 二维热图效果（Nuñez et al., 2018）。
2. 滚动至工作区底部的 **导出摘要报告与可重载会话快照** 区域：
    - 点击 **`导出会话快照（.json — 可在软件内重载）`**，完整保存当前滤波器、去伪迹开关及阈值设置状态，便于日后秒级恢复分析现场。
    - 点击 **`导出只读交互式摘要报告（.html）`**，生成单文件离线交互式摘要报告，用于多学科 DBS 病例讨论（MDT）审阅。
    - 按需展开 **`数据摘要（EN / DE / 中文）`**，查看或一键复制自动换行的跨模态刺激参数、感知配置、滴定治疗窗与电极阻抗摘要（支持英文、德文或简体中文）。

---

## 参考文献

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Strelow JN, Dembek TA, Baldermann JC, et al.** (2022). *Local Field Potential-Guided Contact Selection Using Chronically Implanted Sensing Devices for Deep Brain Stimulation in Parkinson's Disease.* **Brain Sciences**, 12(12), 1726. DOI: [10.3390/brainsci12121726](https://doi.org/10.3390/brainsci12121726).
3. **Busch JL, Kaplan J, Bahners BH, et al.** (2023). *Local Field Potentials Predict Motor Performance in Deep Brain Stimulation for Parkinson's Disease.* **Movement Disorders**, 38(12), 2185–2196. DOI: [10.1002/mds.29626](https://doi.org/10.1002/mds.29626).
4. **Behnke JK, Peach RL, Habets JGV, Busch JL, et al.** (2025). *Long-Term Stability of Spatial Distribution and Peak Dynamics of Subthalamic Beta Power in Parkinson's Disease Patients.* **Movement Disorders**, 40(6), 1070–1081. DOI: [10.1002/mds.30169](https://doi.org/10.1002/mds.30169); **Behnke JK, Peach R, et al.** (2026). *Predicting Optimal Deep Brain Stimulation Contacts for Parkinson's Disease Using Directionally Resolved Beta Power.* **npj Parkinson's Disease**, DOI: [10.1038/s41531-026-01380-1](https://doi.org/10.1038/s41531-026-01380-1).
5. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
6. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
7. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
8. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
9. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
10. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
11. **van Rheede JJ, Feldmann LK, Busch JL, et al.** (2022). *Diurnal modulation of subthalamic beta oscillatory power in Parkinson's disease patients during deep brain stimulation.* **npj Parkinson's Disease**, 8(1), 88. DOI: [10.1038/s41531-022-00350-7](https://doi.org/10.1038/s41531-022-00350-7).
12. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
13. **Wong B.** (2011). *Points of view: Color blindness.* **Nature Methods**, 8(6), 441. DOI: [10.1038/nmeth.1618](https://doi.org/10.1038/nmeth.1618); **Nuñez JR, Anderton CR, Renslow RS.** (2018). *Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data.* **PLOS ONE**, 13(7), e0199239. DOI: [10.1371/journal.pone.0199239](https://doi.org/10.1371/journal.pone.0199239).
