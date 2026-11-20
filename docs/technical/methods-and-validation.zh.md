# 信号物理机制、验证算法与多中心队列基准

本技术规范系统阐述支撑 CommonSense 第 1 层数字信号处理引擎（`dsp/`）的硬件遥测物理机制、数学公式建模及多中心临床验证基准。

---

## 1. Medtronic Percept™ 双通路感知硬件物理机制

Medtronic（美敦力）Percept™ PC（`B35200`）与 Percept™ RC（`B35300`）神经刺激器通过三类不同的遥测数据架构采集局部场电位（LFP），其物理单位与 FFT 加窗特性绝不可混为一谈（Medtronic plc, `UC202012929dEN`, Table 1; Thenaisie et al., 2021）：

| 硬件信号链路 | JSON 遥测数据键名 | 采样率 / 积分分箱 | 物理单位 | 通带滤波与硬件底层行为 |
|---|---|---|---|---|
| **宽带时域采样链路** | `BrainSenseTimeDomain`, `IndefiniteStreaming`, `LFPMontage`, `CalibrationTests` | `250.0 Hz`（`4 ms/采样点`） | **微伏（`µV`）**（`µV²/Hz` Welch PSD） | 可配置前端模拟高通滤波（`0.5 Hz` 或 `1.0 Hz`）；在 **`96.68 Hz`** 处施加陡峭的抗混叠低通滚降（奈奎斯特上限 `125 Hz`）；`15-bit` 数据包毫秒计数器（`TicksInMsec`）每 `3,276,800 ms`（`54.613 min`）回绕一次。 |
| **芯片端窄带功率链路** | `BrainSenseLfp`（`2 Hz` / `20 Hz`）, `LFPTrendLogs`（`10-min` 均值箱）, `UpperLfpThreshold` / `LowerLfpThreshold` | `2.0 Hz`（`256 点` FFT）/ `20.0 Hz`（`64 点` 单阈值模式）/ `10 min` 慢性趋势 | **Percept LFP `LSB` / `a.u.`**（`1 LSB ≈ 0.01 µV²`） | 在 `FOI ± 2.5 Hz`（总宽 `5 Hz`）内对 FFT 幅值平方求和；**上 / 下 LFP 阈值**（*Upper / Lower LFP Thresholds*）直接读取 `Groups` / `SensingConfig` 中的 `UpperLfpThreshold` / `LowerLfpThreshold`（未配置阈值的开环 `cDBS` 会话仅展示描述性基线分位数 `P25 / P50 / P75`，不伪造模拟驻留条）；在刺激消隐、放大器饱和、充电或单侧感知期间，固件将屏蔽/超量程数值写为 `< 0`（`LFPTrendLogs`）、`4,294,967,295`（`2^32 − 1`，`BrainSenseLfp`）或经缩放的慢性均值点 `71,582,788`（`4,294,967,295 / 60`）。 |
| **芯片端事件触发 FFT 链路** | `LfpFrequencySnapshotEvents`（`FFTBinData`） | 患者触发即时频谱快照 | **FFT 后峰值幅值（`µVp`）** | 在 Percept™ PC 与 Percept™ RC 上跨越 `0–96.68 Hz` 频段：纯感知、双阈值 `aDBS` 与单阈值反向模式下为 **`256 点`（`0.98 Hz/bin`，`99` 个频点）**；高速单阈值 `aDBS` 模式下为 **`64 点`（`3.91 Hz/bin`，`25` 个频点）**。 |

### 会话预检、无线数据包时间戳解缠绕与丢包间断重建
- **会话中断标志（`AbnormalEnd`）：** 在会话载入预检时，界面的 **会话中断标志**（*Interrupted Session Flag*）直接反映 Percept™ JSON 根级元数据中的 `AbnormalEnd = True`（并协同检查 `FullyReadForSession = False` 与未完成的 `ReadAllStatus`），提示医生程控平板遥测会话在完整读取结束前提前终止或无线连接中断。中断前已完整落盘的数据包仍具有完好的临床可用性，而末尾截断的数据块（`TimeDomainData` 短于 `GlobalPacketSizes`）或未传完的历史慢性数据（`ReadAllStatus != COMPLETED`）则需谨慎判读。
- **预期数据包计数与硬件数据包时间戳：** 无线丢包与刺激开关切换空白（`~6–7 s` 硬件重新初始化）检测通过交叉核验 **预期数据包计数**（`GlobalPacketSizes` 采样点数与 `GlobalSequences` 递增包序号）及 **硬件数据包时间戳**（`TicksInMses` 与 `TicksInSec`，协同 `TicksInMsec`）实现。由于硬件时钟 `TicksInMsec` 按模 \(2^{15} \times 100\text{ ms} = 3{,}276{,}800\text{ ms}\) 循环计数，CommonSense 精确解算跨越回绕边界的连续帧间时间增量；在送入 `STFT`、`CWT`、`FOOOF`（`specparam`）或 `PAC` 估计器前显式插入 `NaN` 间断边界，确保绝不对缺失数据包进行线性桥接插值（Thenaisie et al., 2021）。

---

## 2. 面向心电伪迹的概率自适应模板减除（`PATS`）

耦合进入锁骨下（`CHEST_LEFT`）DBS 电极的容积传导心电 QRS–T 复合波普遍存在随呼吸调制的逐搏幅值起伏，传统的固定系综平均模板减除往往会在 `8–20 Hz` 低频 Beta 频段遗留显著的残余伪迹（Neumann et al., 2021; Stam et al., 2023）。

### 流水线数学建模（`dsp/pats.py`）
1. **三级预检质量门控（`preflight_ecg_gate`）：** 联合评估 `5–12 Hz` 稳健带通自相关峰值显著度（在 `400–1,500 ms` 心搏延迟范围内 `r_max >= 0.15–0.20`）、未经修饰的 Pan–Tompkins R–R 间期规整度（`CV <= 35%`）以及一阶导数尖峰峰度（`>= 4.0`），客观推荐 *保留原始信号* 或 *启用心电减除*（Stam et al., 2023）。
2. **R 峰定位与精对齐：** 采用亚 Beta 频段 Pan–Tompkins 能量包络检测（强制 `>= 400 ms` 生理不应期），随后通过互相关匹配模板对齐（`refine_r_peaks_with_template`）锁定精确 R 波峰位。
3. **卡尔曼–RTS 状态空间平滑（`kf_rts` / `run_pats`）：** 借助 6 阶 Burg 自回归（`AR(6)`）背景神经预白化（`fit_ar_burg`），利用前向卡尔曼滤波（Kalman Filter）与后向 Rauch–Tung–Striebel（`RTS`）平滑器逐搏建模 QRS–T 形态演变，并配合全心动周期 Hann 窗平滑过渡（`template_mode="continuous"`）在 `µV` 量纲下减去心电污染，丝毫不衰减真实神经 Beta 振荡（Petersen et al., 2020; Petersen, 2021）。

---

## 3. 周期精化刺激伪迹重建去除（`PARRM`）

在 \(f_s = 250\text{ Hz}\) 采样率下，高频脑深部电刺激脉冲（`f_stim`，如 `130–180 Hz`）会跨越奈奎斯特边界（`125 Hz`）折叠至窄带混叠频率线：

\[
f_{\text{alias}}(k) = \left| k \cdot f_{\text{stim}} - \operatorname{round}\!\left(\frac{k \cdot f_{\text{stim}}}{f_s}\right) f_s \right|
\]

由于 Percept™ 硬件按离散内部定时器节拍量化脉冲间期（例如标称 `145 Hz` 按 `7.0 ms` 周期［`142.86 Hz`］发放并折叠至 `107.14 Hz`），CommonSense 在 `dsp/stim_artifact_remover.py` 中完整实现了 **PARRM** 算法（Dastin-van Rijn et al., *Cell Rep. Methods* 2021）：

1. **由粗到精周期寻优（`find_period_lfp_parrm`）：** 在嵌套递进的样本跨度（`5,000 -> 10,000 -> 25,000` 个采样点）上通过多级网格搜索与 Nelder–Mead 单纯形精化（Lagarias et al., 1998）最小化折叠波形方差，精准锁定以采样点为单位的真实硬件周期 \(T = f_s / f_{\text{stim}}\)（**经验证与官方参考 MATLAB `R2025a` `FindPeriodLFP.m` 数值一致性误差 `< 10^-11`**）。
2. **局部同相位周期核减除（`periodic_filter_parrm`）：** 利用模 \(T\) 相位匹配的邻近采样点估计并减去刺激脉冲波形（`per_dist = 0.02`，`win_time_sec = 2.0 s`，挖除中心 `skip_time_sec = 0.02 s`），完好保留同频段宽带神经生理信号。

---

## 4. 非周期（`1/f`）与谱峰拟合（`FOOOF` / `specparam`）及 Tinkhauser Beta 振荡簇发量化

### `1/f` 非周期背景分离与 BIC 谱峰模型优选（`dsp/fooof_analyzer.py`）
界面的 **非周期（`1/f`）与谱峰拟合**（*Aperiodic (`1/f`) & Peak Fit*）与 **BIC 谱峰模型优选**（*BIC Peak Model Selection*）完整实现了频谱参数化（**`FOOOF` / `specparam`**，Donoghue et al., *Nat. Neurosci.* 2020）与贝叶斯信息准则多峰模型优选（**`ms-specparam`**，Wilson et al., *Imaging Neurosci.* 2024）。在 `2–45 Hz`（或自定义多频段目标区间）上，对数功率谱 \(L(f) = \log_{10} P(f)\) 被建模为非周期背景 \(L_{\text{ap}}(f)\) 与 \(K\) 个高斯振荡峰之和：

\[
L(f) = b - \log_{10}\!\left(k + f^{\chi}\right) + \sum_{n=1}^{K} a_n \exp\!\left(-\frac{(f - c_n)^2}{2 w_n^2}\right)
\]

在临床界面上，谱峰显著度（\(10 \cdot a_n\)）统一以 **临床分贝报告（高于非周期 `1/f` 背景的 `dB`，满足 `1.0 dB = 0.10` `log10` 单位）**。当启用 **BIC 谱峰模型优选**（`opt_model="bic"`）时，CommonSense 会在所选非周期背景模式（不带拐点的 `Fixed` vs. 带拐点的 `Knee`）内自动优选振荡峰数量（包含无峰零模型）。`BF_01` 报告基于 `BIC` 近似的纯非周期零模型相对于所选含峰模型的贝叶斯因子（`BF_01 < 0.33` 支持存在真实的周期性神经振荡）。

### 长时程簇发量化
遵循 Tinkhauser 等人（*Brain* 2017a, 2017b）的方法，围绕经典频段或 FOOOF 周期峰中心频率（`±2.5 Hz`）执行零相位巴特沃斯窄带滤波，经解析信号希尔伯特包络 \(|z(t)|\) 检波后以 **第 75 百分位数** 作为分割阈值：

- **最短有效簇发：** `>= 100 ms`（或在周期归一化模式下 `>= 2 个周期`，便于跨 Theta/Alpha/Gamma 频段横向可比）
- **长时程簇发：** `>= 400 ms`（或 `>= 8 个周期`），同步追踪簇发率（`bursts/min`）、平均持续时长（`ms`）及长时程簇发幅值占比（`%`）。

---

## 5. 跨频段耦合（`2D PAC` 与时间分辨 `CFC`）

在 `dsp/pac_cfc.py` 中，低频相位 \(\phi_p(t)\)（如 `13–35 Hz` Beta）与高频幅值 \(A_a(t)\)（如 `60–120 Hz` FTG / HFO，按 Berman et al., *Brain Connect.* 2012 采用边带保留滤波带宽 \(\text{BW}_A \ge 2 f_p\)）之间的相位-幅值耦合，通过 \(N = 18\) 个相位分箱（`20°/bin`）上的 **Tort Kullback–Leibler 调制指数（`MI`）** 进行定量（Tort et al., *J. Neurophysiol.* 2010）：

\[
\text{MI} = \frac{D_{\text{KL}}(P \,\|\, U)}{\ln N} = 1 + \frac{\sum_{j=1}^{N} P(j)\ln P(j)}{\ln N}, \qquad P(j) = \frac{\langle A_a \rangle_{\phi_p \in \text{bin } j}}{\sum_{k=1}^{N} \langle A_a \rangle_{\phi_p \in \text{bin } k}}
\]

统计显著性通过 **分块时间循环移位替代数据**（默认 `n_surrogates = 100`）进行标准化，生成可有效抵御非正弦波形谐波干扰的 \(Z\) 分数共调制图。

---

## 6. 双通路阶梯 `mA` 量效关系与非单调反弹特征定位

在临床阶梯幅值递增测试中（`dsp/streaming.py` 中的 `compute_streaming_dose_response`），Medtronic Percept™ `BrainSenseLfp` 在每个无重叠 `AveragingDurationInMilliSeconds` 窗口内（标准 `2 Hz` 纯感知模式下为 `3,000 ms` = `3.0 s` = `6` 个数据包；双阈值 `aDBS` 模式下为 `1,200 ms`；Medtronic plc, `UC202012929dEN`, Table 1）累加频段功率，并在随后一个周期内输出该均值。CommonSense 将起始于数据包 \(b_k\) 的每个硬件块因果归属至其前序采集窗口 \([b_k - N_{\text{avg}},\, b_k)\)：全程恒定 `mA` 的硬件块构成精确平台点——因此每档电流**至少维持 `6 秒`（`>= 2 × AveragingDuration`，如 `2 × 3.0 s`）**即可保底获得至少 1 个 `100%` 纯净的平台块；而 `< 3 秒/档` 的快速连续调流则因果归属至窗口平均电流 `mA`，在存在 `>= 3` 个平台时沿用同一 **`>= 2` 块（`>= 6.0 s`）** 门槛聚合为 **`0.25 mA` 四分之一毫安连续爬升分箱（`◇`；纯连续扫频回退至 `>= 1` 块，`< 0.40 mA` 微调扫频采用 `0.05 mA`）**，并在悬停标注精确 `mA` 范围的同时以 **Focus + Context** 背景散点呈现全部已计入与排除过渡块（Feldmann et al., 2021, 2022; Binder et al., 2023; Swinnen et al., 2023）。在 **`2 Hz / 20 Hz` 芯片端 `BrainSenseLfp`（`LSB / a.u.`）** 与 **`250 Hz` `BrainSenseTimeDomain`（`1.0 s` 滑动 RMS `µV_rms`）** 双通路上，各档位均以全样本无偏 **`均值 ± SEM`**（`●` 稳态 `>= 4` 块、`○` 短时 `1–3` 块、`◇` 连续爬升分箱；悬停显示 **`阶梯中位数`**）表征，零回归平滑、零下分位截尾，真实保留 `< 0%` 阈下增强与高幅值反弹（`has_rebound`）。特征定位严格保证 **`I_min < I_max`** 与 **`建议上阈值 > 建议下阈值`**（`ED20` 短时阶梯需连续累计 `>= 6` 块支持；`ED75` 限定于 `mA >= I_min`，并在单步陡降时推进至 **`起效后拐点档位`** 或以前一档位构成 **`跃变前平台档位`**；Stanslaski et al., 2024）。

---

## 7. 方向性与环形单极触点审查（`MCR`）及已发表的空间投影建模

### SenSight™ `1-3-3-1` 与四环几何参数、已发表投影公式与方法一致性（`dsp/monopolar_review.py`）
在 Medtronic SenSight™ 方向性电极（外径半径 `r = 0.65 mm`、触点长度 `1.5 mm`、`B33005` 边缘间距 `0.5 mm` / 中心间距 `2.0 mm`、`B33015` 边缘间距 `1.5 mm` / 中心间距 `3.0 mm`；分段方位角 `A = 0°`、`B = 120°`、`C = 240°`）与四触点环形电极（`3389` `2.0 mm`、`3387` `3.0 mm`、`3391` `7.0 mm` 中心间距）上，CommonSense 将 **双极通道频谱特征提取**（`250 Hz` 中位数 Welch PSD + `FOOOF`［`specparam`］高于 `1/f` 背景的周期峰显著度 `dB` 或线性频段功率；当所有通道均无周期性 Beta 峰时明确标记为 `无法判定`，绝不静默切换为 `LZC`）与 **空间触点投影** 显式解耦：

- **Behnke 逆平方投影（`1/d²`，2025）：** 在主方向性模式（`method="behnke"`）下严格在 `9` 个方向性双极中点（`1A–1B`、`1B–1C`、`1A–1C`、`2A–2B`、`2B–2C`、`2A–2C`、`1A–2A`、`1B–2B`、`1C–2C`）上向 `6` 枚方向性分段 `1A–2C` 计算未归一化逆平方求和 \(S_c = \sum_{b \in \mathcal{D}} P_b / \|\mathbf{x}_c - \mathbf{m}_b\|^2\)（外端环 `0`、`3` 不赋分标为 `N/A`），并在补充八触点模式（`method="behnke_8contact"`、`extended_8contact=True`）下跨全部 `12` 个双极中点（`9` 个分段对加 `0–1`、`1–2`、`2–3`）对全部 `8` 枚触点（`0, 1A–2C, 3`）赋分（Behnke et al., *Mov. Disord.* 2025 补充材料; Behnke et al., *npj Parkinson's Dis.* 2026 式 3）。
- **Strelow 距离加权 Beta 估计（`1/d`，2022）：** 仅对直接包含方向性分段 \(c \in \{1A,\dots,2C\}\) 的方向性双极通道计算端点 `1/d` 加权平均 \(S_c = \sum_{b \ni c} (P_b / d_b) / \sum_{b \ni c} (1 / d_b)\)（水平弦长采用精确圆柱几何 `0.65·√3 ≈ 1.126 mm`，并支持可选 `1.33 mm` OSF 弦长参数；Strelow et al., *Brain Sci.* 2022 式 1 及 OSF MATLAB `osf.io/94yfw/`）。CommonSense 实现的是该空间触点加权投影步骤，而非完整的分层 `DETEC` 谱峰筛选流程。
- **Busch 逐频点比值投影（`纵向 × 侧翼环`，2023）：** 在频段求均值前，先逐频点将纵向分段对相对占比乘以对应侧翼环功率谱（仅对 `1A–2C` 赋分，外端环 `0`、`3` 标为 `N/A`，且严格要求具备全部 `5` 条构成通道）：\(S_{L,d} = \operatorname{mean}_{f \in \text{band}}\!\left[\frac{P_{1d\text{–}2d}(f)}{\frac{1}{3}\sum_{q \in \{A,B,C\}} P_{1q\text{–}2q}(f)} \cdot P_{\text{ring}(L)}(f)\right]\)，其中 \(\text{ring}(1) = 0\text{–}2\)、\(\text{ring}(2) = 1\text{–}3\)（Busch et al., *Mov. Disord.* 2023）。
- **环形触点排序（`Strelow 派生端点 1/d`）：** 在全向环形双极对（`0:{01,02,03}`、`1:{01,12,13}`、`2:{02,12,23}`、`3:{03,13,23}`）上按具体电极中心间距（`B33005`/`3389` 为 `2.0 mm`，`B33015`/`3387` 为 `3.0 mm`，`3391` 为 `7.0 mm`）计算端点 `1/d` 加权平均 \(S_r = \sum_{b \ni r} (P_b / d_b) / \sum_{b \ni r} (1 / d_b)\)。

### 跨方法一致性与探索性几何引导（`dsp/monopolar_review.py`）
- **方法一致性（`method="comparison"`）：** 跨所有适用的已发表方向性估计器（`Strelow 2022`、`Busch 2023`、`Behnke 2025`）对比排名首位的方向性触点，绝不合成算术平均得分或施加环链缩放。透明报告规范化 `agreement["status"]` 契约状态码（`unanimous`、`majority`、`available_unanimous`、`single_method`、`single_method_tied`、`1/1/1` 分歧或全方法 `#1` 并列弃权 `abstaining_method_ids` 下的 `no_consensus`、或 `unavailable`）以及本地化 `presentation_label` 展示文案（`3/3 methods agree`、`2/3 methods agree`、`2/2 available methods agree`、`No contact consensus`、`Single-method estimate`、`Estimate unavailable`），且仅在解析出唯一 `#1` 触点时生成单触点程控与感知配对建议。
- **探索性方位角比例电流引导（`compute_fractional_current_split`）：** CommonSense 几何启发式算法通过 \(w_1 = \sin(120^\circ - \Delta\theta)\) 与 \(w_2 = \sin(\Delta\theta)\) 将步骤 3 三维偶极子方位角 \(\theta_{\text{CoG}}\) 分解至相邻两枚 `120°` 分段，结合 `DSI` 门控并按 `5%` 程控仪步长量化。

---

## 8. 慢性双阈值驻留率与逐点闭环 `mA` 输出耦合方程

在 Medtronic Percept™ 双阈值 `aDBS` 中（Velisar et al., *Brain Stimul.* 2019; Stanslaski et al., *npj Parkinson's Dis.* 2024），实时 IPG 控制器执行三态迟滞控制律（`LFP > P_high` 驱动电流向 \(I_{\max}\) 爬升；`P_low ≤ LFP ≤ P_high` 保持电流恒定 \(\Delta I = 0\)；`LFP < P_low` 驱动电流向 \(I_{\min}\) 回落）。在慢性 10 分钟 `LFPTrendLogs` 上，CommonSense（`dsp/timeline.py` 中的 `compute_threshold_zone_residency` 与 `_compute_amp_output_coupling`）将 **日间清醒时段（`08:00–22:00`）** 与 **夜间睡眠时段（`22:00–08:00`）** 分层统计（van Rheede et al., 2022），并针对每个有效闭环时间箱 \(t_i\) 严格依据其当时生效的硬件上下限 \(0 \le I_{\min}(t_i) < I_{\max}(t_i) \le 25.5\text{ mA}\) 进行逐点耦合计算：

\[
\tau(t_i) = \max\!\Big(0.05\text{ mA},\; 0.05 \cdot \big(I_{\max}(t_i) - I_{\min}(t_i)\big)\Big)
\]

\[
\mathbb{I}_{\max}(t_i) = \mathbf{1}\!\big[I(t_i) \ge I_{\max}(t_i) - \tau(t_i)\big], \qquad
\mathbb{I}_{\min}(t_i) = \mathbf{1}\!\big[\neg \mathbb{I}_{\max}(t_i) \;\wedge\; I(t_i) \le I_{\min}(t_i) + \tau(t_i)\big]
\]

\[
\%\text{达 } I_{\max} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\max}(t_i), \qquad
\%\text{达 } I_{\min} = \frac{100}{N_{\text{aw}}} \sum_{t_i \in \mathcal{T}_{\text{aw}}} \mathbb{I}_{\min}(t_i), \qquad
\%\text{动态调节} = \max\!\big(0,\; 100 - \%\text{达 } I_{\max} - \%\text{达 } I_{\min}\big)
\]

\[
\Delta_{\text{sleep}}\% = 100 \times \frac{\bar{I}_{\text{sleep}} - \bar{I}_{\text{awake}}}{\bar{I}_{\text{awake}}} \qquad \big(N_{\text{aw}} > 0,\; N_{\text{sleep}} > 0,\; \bar{I}_{\text{awake}} > 0.05\text{ mA}\big)
\]

- **全局显示时区与原始 UTC 不变量（`core/config.py`, `dsp/timeline.py`）：** Percept™ JSON 原始时间戳（`DateTime`、`FirstPacketDateTime`）在底层存储、多文件合并、`GroupHistory` 区间匹配及会话快照导出（`pruned_dataset`）中始终严格保持规范 UTC。按 `utc_offset_minutes` 的本地时钟平移（自动解析 `ProgrammerUtcOffset` 并在脱敏/缺失时安全回退至 UTC，或由医师在 `UTC-12:00..UTC+14:00` 城市列表中手动覆盖）仅在输出边界执行一次（`prepare_lfp_plot_data`、`shift_event_logs_for_display` 及全模态通用的 `DataView._format_iso_timestamp_display`），彻底避免二次平移。
- **受控循环两态昼夜 LFP 低谷拟合（`estimate_circadian_sleep_window`）：** 临床医师可手动编辑 `(h_wake, h_bed)`（支持跨午夜作息）或一键在双侧稳健 z 标准化每小时中位数 \(z_h = (\tilde{L}_h - \operatorname{median}(\tilde{L})) / \sigma_{\text{rob}}\) 上拟合循环两态分段常数低谷模型（生理核心睡眠时长 \(D \in [6, 8]\text{ h}\)，并同步输出非参数 `L5` 最低谷中心时刻，且 \(\bar{z}_{\text{sleep}} < \bar{z}_{\text{awake}}\)），仅在同时满足 \(N_{\text{days}} \ge 3\)、时钟覆盖 \(\ge 18/24\) 小时、\(R^2 = 1 - \text{SSE}/\text{SST} \ge 0.25\) 与原始日夜降幅 \((\tilde{L}_{\text{awake}} - \tilde{L}_{\text{sleep}})/\tilde{L}_{\text{awake}} \ge 15\%\) 时接受。
- **多阶段上下限重编程与历史缺失溯源守卫：** 当时间窗跨越临床医师中途调整上下限（如 \(I_{\max}: 3.30 \to 2.80\text{ mA}\)）时，每个时间箱均按其同期生效上限逐点判定并按阶段汇总（`limit_epochs`）；若不完整的临床导出 JSON 中存在高于记录上限的采样点（\(I(t_i) > I_{\max}(t_i) + 0.05\text{ mA}\)），系统绝不静默改写硬件 \(I_{\max}\)，而是自动输出 `limit_provenance_note` 安全溯源提示。
- **仅异常触发的中性物理特征、描述性开环基线分位数与零隐私临床背景备注：** 驻留横幅（`信号模式：` 与 `输出耦合模式：`）不含指令性调参动词且不重复图中已有百分比：`输出耦合模式：` 标记上/下限迟滞滞留（\(\%\text{达 } I_{\max} \ge 70\%\) 或 \(\%\text{达 } I_{\min} \ge 70\%\) 且日间维持区间 \(\ge 45\%\)），而 `信号模式：` 仅在非直观异常时触发（纯夜间窗、`< 4` 分箱小样本，或实测 `closed_loop_adbs` 日间维持区间 \(\ge 85\%\) 时区分 **活跃亚分钟级动态调节** 与 **宽死区 / 调节幅度极小**）。未配置阈值的开环 `cDBS` 会话仅报告描述性 `P25 / P50 / P75` 基线分位数（不进行同义反复的分位数驻留模拟），可选静态参考线（`自定义参考线` / `患者 aDBS 程控组`）明确限定为不含闭环反馈模型的历史分箱计数；同时配套可随会话快照持久化、并严格屏蔽于零隐私错误报告之外的患者与临床背景备注。

---

## 参考文献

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
