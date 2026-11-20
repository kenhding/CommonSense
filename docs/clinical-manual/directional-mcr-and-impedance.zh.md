# 方向性单极触点审查（`MCR`）与 `Impedance` 阻抗分析

针对 Medtronic（美敦力）**SenSight™ `1-3-3-1` 方向性电极（`B33005` / `B33015`）** 的术后方向性触点映射，单侧大脑半球即包含 **8 枚物理触点（`0, 1A, 1B, 1C, 2A, 2B, 2C, 3`）** 与 **15 条双极感知扫描通道**。CommonSense 可将关刺激状态下的 **`BrainSense Survey`**（`LFPMontage`）、**`Indefinite Streaming`** 或 **`Calibration Tests`** 记录转化为直观的单极触点排序图、按 `5%` 步长量化的方向性电流分流方案，以及符合 Medtronic Percept™ 硬件约束的感知配对行动指引。

---

## 1. 方向性单极触点审查（`MCR`）— 四标签页工作台与空间投影方法

### 在 CommonSense 中交互使用 `MCR`
1. 在 **选择数据模态** 下打开 **`BrainSense Survey`**（或 **`Indefinite Streaming`** / **`Calibration Tests`**）——或直接点击 `临床门诊工作流预设` 栏中的 **`单极程控筛查`**——随后在 **展开进阶电生理分析面板** 下勾选 **`单极触点排序 (MCR) 与三维电极图`**。*（在 `BrainSense Survey` 模式下，开启 **`自动关联勾选同侧完整 3 轮 BrainSense Survey 记录`** 会自动将同侧连续 3 个 `Survey 轮次` 整合为完整的单侧半球 `15 通道` 双极导联组合。）*
2. **双栏范围优先 MCR 工具栏（`触点评估范围 Contact Scope` + `:material/tune: 生物标志物与精调 Biomarker & Tune`）：**
    - **`触点评估范围` 分段切换器：** 在 **`6 分段 (1A–2C)`**（`3` 种已发表方向性方法 -> `/3` 一致性，挂载 `lead_1_3_3_1_directional.svg`）与 **`4 环 (0–3)`**（在 `1-3-3-1` 电极上同样挂载 `360°` 全向 `lead_4_ring_omni.svg` 示意图；关闭扩展时为 `Strelow Ring` + `Muller 2025` **`/2`** 一致性，开启 **`实验性方法扩展`** 时动态升为 **`/3 (含实验性扩展)`**）之间清晰切换。
    - **`:material/tune: 生物标志物与精调` 弹出面板：** 配置 **目标振荡频段**（`Beta 13–30 Hz`、`扩展 Beta 13–35 Hz`、`Theta–Alpha 4–12 Hz`、`Theta 4–8 Hz`、`窄带精细 Gamma 60–90 Hz` 或 `自定义频段 Hz`）、**核心排序指标**（高于 `1/f` 背景的 `FOOOF` 周期峰显著度 `dB`［支持 `ms-specparam` **BIC 谱峰模型优选**］、`Raw Band Power` 或 `长簇发占比 %`）、**实验性方法扩展** 开关（默认关闭）及可选单一方法覆盖。*（仅勾选单轮方向性记录 `Pass 2` 时，Strelow 自动切换为 `horizontal_only_2026`。）*

- **跨随访变化量（`ΔΩ`）：** *(见第 4 节)*
3. **临床单极触点审查摘要卡片：** 一屏速览 **`排名 #1 候选触点`**、**`排名 #2 备选触点`**、**`滑窗稳定性与方法一致性`**（当已发表方向性方法达成共识时展示 `3/3 方法在 #1 上一致` 或 `2/3 方法在 #1 上一致`；当各方法出现 `1/1/1` 分歧、在 `#1` 上并列最高或未检出显著周期性 Beta 峰时明确标示 `无触点共识`、`并列第 #1` 或 `无法判定`，绝不静默切换为 `LZC` 或虚构合成平均胜出触点）、**`三维电生理质心与方向性电流分流比例（5% 程控步长）`**（沿电极杆的轴向深度 `z_CoG`［`mm`］及跨越 `0° / 120° / 240°` 的方位角 `θ_CoG`）、**`同轮次偶极子与网络同步检验`**（`180° 相位反转` 极性倒置与抗容积传导的 `同轮次 wPLI`［Vinck et al., 2011］，并独立提供探索性 `Lempel–Ziv 复杂度 [LZC]` 时域参考［Darcy et al., 2022; Lempel & Ziv, 1976］），以及 **`Medtronic Percept™ 程控平板刺激与感知配对建议`** 徽章。
4. **四标签页交互式工作台：**
    - **标签页 1（`三维电极示意图与综合排序`）：** 交互检视 **三维 SenSight™ `1-3-3-1` 或四环 `4-Ring` 电极图** + **轴位 `120°` 横截面方位盘**（内置 **`方法一致性` / `Strelow` / `Busch` / `Behnke` / `环形触点排序`** 切换器），查阅临床触点排序表（未参与方向性评估的外端环 `0`、`3` 显式标为 `N/A`），或展开 **`床旁临床治疗窗（mA）与副作用融合评估`** 将 LFP 得分与床旁观察到的起效/副作用 `mA` 阈值融合排序。
    - **标签页 2（`步骤 1 · 双极通道非周期（1/f）与谱峰拟合 vs. 原始频谱对比`）：** 微调全局 **非周期（`1/f`）与谱峰拟合**（`FOOOF` / `specparam`）及 **BIC 谱峰模型优选**（`ms-specparam`）基准参数（`1A` / `1B`），或对指定双极配对单独应用 **单通道谱峰拟合参数覆盖**（`1C`）。
    - **标签页 3（`步骤 2 · 空间几何投影权重矩阵 W_cb`）：** 检视精确有效投影权重（\(W_{c,b}\)）与通道贡献矩阵（\(C_{c,b}\)，其各行之和严格还原当前激活方法的触点得分；针对 Busch 逐频点比值投影，展示有效双极对到分段触点映射并附带方法说明），或 **从空间投影中剔除高噪/伪迹双极对**。
    - **标签页 4（`步骤 3 · 三维重心 CoG、偶极相位反转与 wPLI`）：** 深入检视三维偶极子源定位、同轮次相邻双极对的零延迟 `180°` 相位反转以及抗容积传导的 `wPLI`。

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/mcr_directional_lead.svg" alt="SenSight 1-3-3-1 方向性单极触点排序与轴位横截面方位图" style="max-width: 620px;">
  </div>
  <figcaption>
    <strong>图 1 · 三维方向性单极触点排序与轴位方位映射图（SenSight™ <code>1-3-3-1</code>）。</strong>
    排名 <code>#1</code> 候选刺激位点分段（玫瑰珊瑚红 <code>#E11D48</code>）与排名 <code>#2</code> 次选分段（暖琥珀金 <code>#FDE68A</code>）在拉丝铂金背景触点衬托下一目了然，同步呈现 <code>0.0–6.0 mm</code> 物理深度标尺、三维电生理质心高度（<code>z_CoG</code>）、当前刺激阴极徽章（<code>Stim −</code>）以及轴位方向罗盘（<code>ANT 0° · 120° · 240°</code>）。
  </figcaption>
</figure>

### 已发表的空间投影公式与方法一致性核验
由于 Percept™ 测量的是 **双极电位差**（\(V_i - V_j\)）而非单极电位，CommonSense 将双极通道特征投影至各枚 SenSight™ 触点（外径半径 `r = 0.65 mm`、触点长度 `1.5 mm`、`B33005` 边缘间距 `0.5 mm` / 中心间距 `2.0 mm`、`B33015` 边缘间距 `1.5 mm` / 中心间距 `3.0 mm`；`dsp/monopolar_review.py`）及经典四触点环形电极（`3389` `0.5 mm` / `2.0 mm` 中心间距、`3387` `1.5 mm` / `3.0 mm` 中心间距、`3391` `3.0 mm` 触点长度 / `4.0 mm` 边缘间距 / `7.0 mm` 中心间距）。通道频谱由 CommonSense 统一的 `250 Hz` 中位数 Welch PSD + `FOOOF`（`specparam`）周期谱前端提取（有别于各原始文献中的 FieldTrip `powspctrm` / `ft_specest_irasa` 预处理流水线）：

| 界面方法名称 | 空间投影数学公式与适用范围 | 文献与实现来源 |
|---|---|---|
| **Behnke 逆平方投影（`1/d²`，2025）** | 严格在 `9` 个方向性双极中点（`1A–1B`、`1B–1C`、`1A–1C`、`2A–2B`、`2B–2C`、`2A–2C`、`1A–2A`、`1B–2B`、`1C–2C`）上向 `6` 枚方向性分段 `1A–2C` 执行未归一化逆平方求和 \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\)（外端环 `0, 3` 不赋分标为 `N/A`，不纳入环形配对）。 | Behnke et al., *Mov. Disord.* (2025) 补充材料; Behnke et al., *npj Parkinson's Dis.* (2026) 式 3 |
| **Strelow 距离加权 Beta 估计（`1/d`，2022）** | 仅对直接包含方向性分段 \(c \in \{1A,\dots,2C\}\) 的方向性双极通道执行端点 `1/d` 加权平均 \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\)（水平弦长采用精确圆柱几何 `0.65·√3 ≈ 1.126 mm`；对应其空间触点加权投影步骤，而非完整的分层 `DETEC` 谱峰筛选流程；外端环 `0, 3` 标为 `N/A`）。 | Strelow et al., *Brain Sci.* (2022) 式 1 及 OSF MATLAB（`osf.io/94yfw/`） |
| **Busch 逐频点比值投影（`纵向 × 侧翼环`，2023）** | 仅对 `6` 枚方向性分段（`1A–2C`，外端环 `0, 3` 不赋分标为 `N/A`）逐频点计算纵向分段对相对占比与侧翼环功率谱的乘积并在频段内取均值：\(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\)，其中 \(\text{ring}(1) = 0\text{–}2\)、\(\text{ring}(2) = 1\text{–}3\)（严格要求具备全部 `5` 条构成通道）。 | Busch et al., *Mov. Disord.* (2023) |
| **环形触点排序（`Strelow 派生端点 1/d`）** | 在全向环形双极对（`0:{01,02,03}`、`1:{01,12,13}`、`2:{02,12,23}`、`3:{03,13,23}`）上按具体电极中心间距（`B33005`/`3389` 为 `2.0 mm`，`B33015`/`3387` 为 `3.0 mm`，`3391` 为 `7.0 mm`）执行端点 `1/d` 加权平均 \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\)。 | Strelow et al., *Brain Sci.* (2022) 式 1 环层端点公式 |
| **Muller 模式匹配环形触点估计（`4 环，2025`）** | 基于完整 6 组环形双极对（`01, 02, 03, 12, 13, 23`），结合方法 1（`Arr3`，共享环 \(r\) 的 3 个双极通道均值）与方法 2（`Arr4`，环 `1` 的包围对 `0–2` 与环 `2` 的包围对 `1–3`）按逐元素最大值合成 \(\text{Arr\_tot} = \max(\text{Arr3}, \text{Arr4})\)，并同步提供在线优选与排除决策树。 | Muller et al., *npj Parkinson's Dis.* (2025) 图 4–5 及 OSF MATLAB（`osf.io/j9v24/`） |
| **方法一致性** | 在当前激活触点全集内严格按 `1:1` 评估适用方法共识（`6 分段` 为 `Behnke 2025`、`Strelow 2022`、`Busch 2023` -> `/3`；`4 环` 为 `Strelow Ring`、`Muller 2025` -> `/2`），绝不跨触点集广播名次：报告规范化 `agreement.status` 状态码（`unanimous`、`majority`、`available_unanimous`、`single_method`、`single_method_tied`、`no_consensus` 或 `unavailable`）与本地化 `presentation_label` 标签。 | CommonSense 跨方法一致性审查 |
| **Behnke 衍生归一化环形层级估计（实验性）** *（通过默认关闭的 `实验性方法扩展` 开关启用）* | 在 3 组相邻环双极对（`01, 12, 23`）上向 4 个环形层级（`0, 1, 2, 3`）执行逐行归一化双极中点距离平方反比投影 \(S_c = \sum_{i \in \{01,12,23\}} \alpha_{c,i} P_i\)（`μV²/Hz`）。关闭时不参与投票；开启时仅动态加入 **`4 环 (0–3)`** 模式（分母由 `/2` 升为 `/3 (含实验性扩展)`），绝不混入 `6 分段 (1A–2C)`。 | CommonSense 研究扩展（`commonsense_behnke_derived_ring3_normalized_v1`）；**尚未建立临床有效性证据** |

---

## 2. 探索性 `120°` 方向性比例电流分流（`5%` 程控步长量化）

当步骤 3 估计的三维偶极子方位角（\(\theta_{\text{CoG}}\)）位于两枚方向性分段触点（`A = 0°`、`B = 120°`、`C = 240°`）之间时，CommonSense 会提供按 Medtronic 医生程控仪步长格式化的探索性几何分流预览：

- **启发式计算（`compute_fractional_current_split`）：** CommonSense 软件几何启发式算法应用 **120° 三脚架正弦定理**（\(w_1 = \sin(120^\circ - \Delta\theta)\)，\(w_2 = \sin(\Delta\theta)\)），结合 **方向选择性指数（`DSI`）** 门控判据并四舍五入至 **`5%` 硬件调节步长**（临床程控时请始终结合床旁单极筛查阈值验证）：
    - **定向电流引导（`DSI >= 0.20`）：** 将电流按比例分配至最邻近的 1–2 枚分段触点（例如 `1A 70% / 1B 30%`）。
    - **全向整环模式（`DSI < 0.12`）：** 当径向非对称性可忽略时，推荐开启整环共激活（`1A 33% / 1B 33% / 34%`），在保障覆盖的同时提升电池续航效率。

---

## 3. BrainSense™ 与 `aDBS` 对称感知配对规则及床旁治疗窗融合

### 硬件共模抑制约束与白皮书准则
在同步发放电刺激与开启 **BrainSense™** 流式传输或闭环 **自适应脑深部电刺激（`aDBS`）** 期间，Percept™ 差分感知放大器要求在激活刺激阴极两侧配置 **对称夹持的环形双极感知配对**，以利用共模抑制抵消大振幅刺激脉冲（*Medtronic BrainSense™ Compendium*, 第 3 页; Thenaisie et al., *J. Neural Eng.* 2021; Binder et al., *Brain Stimul.* 2023, 第 41 页）：

| 激活刺激阴极（Cathode） | 必需的 Percept™ 双极感知配对 | 闭环兼容性状态 |
|---|---|---|
| **第 `1` 层**（`1A`、`1B`、`1C` 或整环 `1`） | **`0–2`**（`触点 0` 至 `环层 2`） | **兼容** 单阈值/双阈值闭环 `aDBS` |
| **第 `2` 层**（`2A`、`2B`、`2C` 或整环 `2`） | **`1–3`**（`环层 1` 至 `触点 3`） | **兼容** 单阈值/双阈值闭环 `aDBS` |
| **双层 `1 + 2`** 联合刺激 | **`0–3`**（`触点 0` 至 `触点 3`） | 通过宽外环三明治感知 **兼容**（`心电 ECG 伪迹拾取风险较高`） |
| **触点 `0` 或触点 `3`** 单极阴极 | *同侧半球无对称侧翼环* | **仅限开环 `cDBS`**（若需开启闭环 `aDBS`，需将刺激迁移至第 `1` 或第 `2` 层） |

- **摘要卡片平板程控行动指引与阻抗联动防卫：** MCR 摘要卡片上的 **`Medtronic Percept™ 程控平板刺激与感知配对建议`** 徽章会自动将排名 `#1` 的触点映射至合法感知双极对（`Sense 0–2`、`Sense 1–3` 或 `Sense 0–3`），若外端环（`0` 或 `3`）需迁移至第 `1`/`2` 层以支持 `aDBS` 会主动发出提示，并同步交叉核对 **`Impedance`**——一旦所需侧翼感知环阻抗偏高（`> 3,000 Ω`）或存在断路/短路，将立即发出预警。
- **床旁临床治疗窗（`TW`）融合评估：** 在标签页 1 中展开 **`床旁临床治疗窗（mA）与副作用融合评估`**，可按触点录入床旁 **`起效阈值 (mA)`**、**`副作用阈值 (mA)`** 与 **`限制性副作用类型`**；CommonSense 自动计算 **`TW = 副作用阈值 − 起效阈值 (mA)`**，并渲染 **LFP 电生理与床旁治疗窗 (TW) 联合决策矩阵**（`50%` 归一化 LFP 得分 + `50%` 归一化临床 `TW`）。*（留空行保持完全可选状态，绝不会对未测试触点扣分。）*

---

## 4. 跨随访 `Impedance` 电极阻抗与程序组历史（`dsp/device_lead.py`）

在 **选择数据模态** 下打开 **`Impedance`**，可通过三个专用硬件视图——**`电极触点阻抗视图`**（交互式三维电极 SVG + 单极阻抗表）、**`双极配对阻抗矩阵`**（`触点 × 触点` 热图）与 **`跨随访阻抗演变轨迹`**（跨多份合并 JSON 会话的纵向 `Ω` 演变趋势）——结合 **`Group History`**（`Groups A–D` 参数记录）全面核查硬件状态：

- **软件阻抗复核标记：** 默认分类将 `< 250 Ω` 标为低阻抗，将 `> 3,000 Ω` 至 `4,000 Ω` 标为阻抗偏高，将 `> 4,000 Ω` 标为高阻抗；若导出文件中提供短路阈值元数据，可自动覆盖默认值。当前激活的刺激/感知触点与未启用触点分开列示。这些属于软件辅助复核分类，并非通用设备诊断限值，也不能单凭此确认短路或断路。
- **跨随访变化量（`ΔΩ`）：** 交互式轨迹表高亮标出 `|ΔZ| >= 400 Ω` 的纵向漂移，其偏高关注标记自 `3,000 Ω` 起启用；独立的旧版纵向报告辅助函数则采用 `500 Ω` 漂移阈值。请结合 `Groups A–D` 参数历史一并复核这些标记。

---

## 5. `MCR` 与阻抗核心参数参考表（`dsp/monopolar_review.py` 与 `dsp/device_lead.py`）

| 参数名称 | 默认值 | 单位 / 可选项 | 临床与算法作用 |
|---|---|---|---|
| `contact_scope` | `"auto"` | `"auto"`, `"directional_6"`, `"ring_4"` | 切换 `6 分段 (1A–2C)`（`/3`）与 `4 环 (0–3)`（`/2` 或启用扩展后 `/3`）。 |
| `method` | `"comparison"` | `"comparison"`, `"behnke"`, `"strelow"`, `"busch"`, `"strelow_ring"`, `"muller_ring"`, `"behnke_ring_normalized"` | 多方法一致性共识（`"comparison"`）或指定单一算法覆盖。 |
| `feature_mode` | `"fooof_periodic_13_30"` | `"fooof_periodic_13_30"`, `"fooof_periodic_13_35"`, `"raw_beta"`, `"burst_long_pct"`, `"complexity_fallback"` | 投影至单极触点的双极频谱或时域特征。 |
| `freq_band` | `(13.0, 30.0)` | `(f_low, f_high) Hz` | 目标振荡频段（选择 `fooof_periodic_13_35` 时为 `(13.0, 35.0)`）。 |
| `experimental_extensions_enabled` | `False` | `bool` | 启用与当前模式兼容的实验性扩展（`ring_4` 下启用 `behnke_ring_normalized`，分母 `/2 -> /3`）。 |
| `strelow_variant` | `"endpoint_all"` | `"endpoint_all"`, `"horizontal_only_2026"` | 使用全部端点分段对或仅限同层水平分段对（单轮 `Pass 2` 自动回退）。 |
| `window_sec` / `step_sec` | `4.0` / `1.0` | `秒` | `top1_stability_pct` 时间稳定性评估的滑动窗口长度与步长。 |
| `min_peak_height` / `max_n_peaks` | `0.08` / `3` | `log10`（`0.8 dB`） / `int` | `FOOOF` 周期峰检出下限与每通道最大高斯峰数。 |
| `阻抗复核阈值` | `< 250`, `3,000–4,000`, `> 4,000`, `|ΔZ| >= 400` | `Ω` | 低阻抗、偏高、高阻抗及跨随访漂移标记阈值。 |

---

## 参考文献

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
