# `250 Hz` Streaming、伪迹去除、`FOOOF` 谱参数化与量效关系分析

**`250 Hz` Streaming**（涵盖 `BrainSense Streaming`、`Indefinite Streaming`、`BrainSense Survey` 与 `Calibration Tests`）及频谱分析模块支持临床医师检视原始微伏级（`µV`）局部场电位（LFP）波形，执行心电伪迹模板减除（`PATS`）与周期性刺激伪迹重建去除（`PARRM`），通过 **非周期（`1/f`）与谱峰拟合**（`FOOOF` / `specparam`）开展 `1/f` 非周期背景分离与 Beta 簇发量化，评估跨频段相位-幅值耦合（`PAC`），并通过阶梯刺激测试校准闭环 `aDBS` 的刺激幅值上下限（I<sub>min</sub> / I<sub>max</sub>）。

---

## 1. `250 Hz` 流式传输工作台与虚拟窄环重建

### 四栏式流式传输预处理工具栏
在 **选择数据模态** 下打开任意 `250 Hz` 时域模态（**`BrainSense Streaming`**、**`Indefinite Streaming`**、**`BrainSense Survey`** 或 **`Calibration Tests`**），并在 **AgGrid 记录筛选表** 中勾选一轮或多轮采集记录。位于 **时域波形与功率谱检视器** 正上方的四栏式工具栏按先后顺序控制信号预处理流水线：

1. **`显示感知通道`：** 筛选左右半球待展示的双极感知通道（检视器内支持 `完整记录 Full Recording` 与 `局部放大窗口（前 8 秒）[First 8s]` 一键切换）。
2. **`伪迹去除流水线（按序执行）`：** 默认启用零相位四阶巴特沃斯 **`带通滤波`**（`1.0–100.0 Hz`，基于 `dsp/primitives.py` 中的 `scipy.signal.sosfiltfilt`），并支持临床医师按需自主勾选 **`心电伪迹去除 (PATS)`** 与 **`刺激伪迹去除 (PARRM)`**。
3. **`时间窗口`：** 在频谱估计前按秒裁剪记录首尾的体动过渡伪迹。
4. **`数据过滤`：**
    - **`1.5× IQR` 异常值围栏** 与 **多段记录按时序拼接（`Session Stitching`）**（依据 **预期数据包计数**［`GlobalPacketSizes` / `GlobalSequences`］与 **硬件数据包时间戳**［`TicksInMses` / `TicksInSec`］在无线丢包边界显式插入 `NaN` 间断，并精准校正 `15-bit` `54.6-min` `TicksInMsec` 硬件时钟回绕；Thenaisie et al., *J. Neural Eng.* 2021）。
    - **`Virtual Ring (0-1, 1-2, 2-3)` 虚拟相邻窄环重建（`Indefinite Streaming`）：** 遵循 **Perceive Toolbox**（`perceive.m`；Neumann / Thenaisie et al., *J. Neural Eng.* 2021）中的基尔霍夫（Kirchhoff）代数差分链，由同步采集的 6 路宽间距双极感知配对（`0–3`、`1–3`、`0–2`）精确推导相邻局部窄环通道（`0–1`、`1–2`、`2–3`）。

!!! note "为何在 `BrainSense Streaming` 中隐藏单极触点审查（`MCR`）？"
    在 **`BrainSense Streaming`** 模式下，刺激器正对靶点触点持续发放电刺激，而感知仅限于单一对称侧翼双极感知配对（`0–2`、`1–3` 或 `0–3`），电刺激本身会显著抑制阴极周围的局部振荡功率。因此，CommonSense 严格仅在 **关刺激多触点模态**（`BrainSense Survey`、`Indefinite Streaming` 与 `Calibration Tests`）中开放 **`单极触点排序 (MCR) 与三维电极图`**。

---

## 2. 心电伪迹模板减除（`PATS`）

### 锁骨下脉冲发生器（IPG）心电 R 波耦合物理机制与文献依据
在锁骨下囊袋植入——尤其是与心脏电偶极子高度同轴的 **左前胸（`CHEST_LEFT`）** 囊袋位置中，容积传导的心电 QRS 复合波极易通过微小的共模阻抗不对称或延伸导线接头体液渗入，耦合进入宽间距双极 DBS 导联组合（`0–3`、`0–2`、`1–3`）（Medtronic plc, `UC202012929dEN`; Neumann et al., *Brain Stimul.* 2021; Thenaisie et al., *J. Neural Eng.* 2021; Stam et al., *Clin. Neurophysiol.* 2023）。由于陡峭的 `~1–1.5 Hz` R 波会在 **`5–25 Hz`** 频段内投射丰富的高次谐波能量，未经处理的心电污染会制造出虚假的 **“伪低频 Beta 峰”（Pseudo-Beta Peaks）**，进而干扰触点排序与闭环 `aDBS` 阈值校准（Stam et al., *Clin. Neurophysiol.* 2023）。

### 交互操作流程与核心算法（`dsp/pats.py`）
1. 在 **`伪迹去除流水线（按序执行）`** 下勾选 **`心电伪迹去除 (PATS)`**，展开 **`心电伪迹抑制面板 (PATS)`**。
2. 审阅 **自动化三级心电预检门控**（`preflight_ecg_gate`；Stam et al., *Clin. Neurophysiol.* 2023）：综合评估 `5–12 Hz` 心搏自相关峰值（在 `400–1,500 ms` 心率延迟范围内 `r >= 0.15–0.20`）、R–R 间期规整度（`CV <= 35%`）以及一阶导数尖峰峰度（`>= 4.0`，对比高斯神经背景 `~3.0`），精准标记受污染通道，同时保护纯净通道原貌不被改动（`纯净 — 推荐保留原始信号 Clean — Raw Recommended`）。
3. **`PATS` 计算原理：** 实现 **概率自适应模板减除（Probabilistic Adaptive Template Subtraction, PATS）**（基于 `NumPy` / `SciPy` 状态空间引擎；Petersen et al., *IEEE Access* 2020; Petersen, 2021）：
    - 通过独立的 `5–12 Hz` 检测器预滤波支路定位心电 R 波峰值（`>= 400 ms` 生理不应期 + 匹配模板对齐），绝不直接滤波原始 LFP 信号本身。
    - 采用 Burg 自回归（`AR`）模型（`fit_ar_burg`）对背景神经 `1/f` 与 Beta 自相关结构进行预白化，利用前向 **卡尔曼滤波（Kalman Filter）** 与后向 **Rauch–Tung–Striebel（`RTS`）平滑器** 逐搏追踪随呼吸起伏的 QRS 幅值微变，并在 `µV` 量纲下减去经 Hann 窗平滑过渡的心电模板（支持 `连续心动周期 Continuous Cycle`、`限定 QRS 窗 Bounded QRS` 或 `逐搏自适应 Adaptive Per-Beat` 模式），丝毫不衰减真实的神经 Beta 振荡功率。
4. 检视 **时域波形与功率谱检视器**：启用 `PATS` 后，每个通道自动由 2 个标签页扩展为 **3 个对照标签页**（**`LFP 时域波形（去伪迹前后对比与模板）`**、**`功率谱密度 (PSD)`** 与 **`去伪迹前后时频谱对比`**），并将您对各通道的采纳决策自动向下游传递至 `FOOOF`、`短时傅里叶时频图`、`PAC` 与 `MCR` 模块。

<figure class="cs-figure">
  <div class="cs-figure__canvas">
    <img src="../../../assets/figures/streaming_denoising_and_titration.svg" alt="PATS 心电伪迹减除功率谱与阶梯电流刺激测试量效曲线">
  </div>
  <figcaption>
    <strong>图 1 · 基于物理模型的信号真伪验证与阶梯幅值测试（随访 2 示例数据）。</strong>
    <strong>图 A：</strong> 状态空间 <code>PATS</code> 模板减除在左侧双极通道 <code>0–2 Left</code>（<code>Rec 12</code>）上消除了 <code>66.2%</code> 的左胸 <code>75.7 bpm</code> 心电 QRS 谐波方差，清晰还原出高于 <code>FOOOF</code> <code>1/f^χ</code> 非周期背景的 <code>22.7 Hz</code> 真实神经 Beta 振荡峰。
    <strong>图 B：</strong> <code>1–3 Right</code>（<code>Rec 2</code>）上的 <code>0 → 2.5 mA</code> 阶梯电流测试在 <code>[1.0, 1.5 mA]</code> <code>I_min / I_max</code> 闭环 <code>aDBS</code> 特征走廊内实现 <code>93.5%</code> 的丘脑底核（STN）Beta 功率峰值抑制。
  </figcaption>
</figure>

---

## 3. 刺激伪迹与折叠混叠谱线去除（`PARRM`）

### Percept™ 硬件定时器量化与奈奎斯特折叠物理机制
在 \(f_s = 250\text{ Hz}\) 采样率下，高频电刺激（`130–180 Hz`）会跨越 `125 Hz` 奈奎斯特（Nyquist）边界发生频谱折叠（\(f_{\text{alias}} = |k \cdot f_{\text{stim}} - m \cdot f_s|\)），同时 Percept™ 模拟前端在 **`96.68 Hz`** 以上施加陡峭的抗混叠滚降滤波（Medtronic plc, `UC202012929dEN`, Table 1; Thenaisie et al., *J. Neural Eng.* 2021）。由于硬件脉冲发生器按离散时钟节拍量化脉冲间期，标称 **`145 Hz`** 的设置实际按 `7.0 ms` 周期发放（**`~142.86 Hz`**），经奈奎斯特折叠后落在 **`~107.14 Hz`**（并在 `71.4 Hz` / `35.7 Hz` 附近产生分数次谐波），而非教科书口算的 `105 Hz`。

### 交互操作流程与核心算法（`dsp/stim_artifact_remover.py`）
1. 在 **伪迹去除流水线（按序执行）** 下勾选 **`刺激伪迹去除 (PARRM)`**。
2. CommonSense 首先运行 **经验窄带尖峰扫描器**（`scan_narrowband_artifact_peaks`；半高全宽 `FWHM <= 1.6 Hz`、局部显著度 `>= 6x`），自动检测经硬件时钟量化后的真实混叠谱线与分数次谐波。
3. **`PARRM` 计算原理：** 实现 **周期性刺激伪迹重建去除算法（Period-based Artifact Reconstruction and Removal Method, PARRM）**（Dastin-van Rijn et al., *Cell Rep. Methods* 2021；纯 `NumPy` 矢量化内核，与官方参考 MATLAB `R2025a` 数值一致性误差 `< 10^-11`）：
    - 通过三级由粗到精网格搜索结合 **Nelder–Mead 单纯形法** 方差最小化（`find_period_lfp_parrm`；Lagarias et al., *SIAM J. Optim.* 1998），将以采样点计的真实刺激周期 \(T = f_s / f_{\text{stim}}\) 精化锁定至 `< 10^-6` 亚采样精度。
    - 利用相位匹配的邻近采样点重建并减去滑动周期脉冲模板（`win_time_sec = 2.0 s`、`per_dist = 0.02`，跳过中心 `0.02 s` 防止自抵消），报告窄带 **`峰值伪迹衰减率（Peak Attenuation, dB）`**，彻底避免陷波滤波器带来的相位振铃与宽频谱凹坑。

---

## 4. 双标签页阶梯 `mA` 量效关系分析与 I<sub>min</sub> / I<sub>max</sub> 策略

### 交互操作流程与核心算法（`dsp/streaming.py`）
当检视配有同步 `2 Hz` / `20 Hz` `BrainSenseLfp` 电流阶梯（`0 -> 5 mA` 阶梯递增测试）的 **`BrainSense Streaming`** 记录时，向下滚动至 **`阶梯刺激测试与量效关系分析`** 面板：

1. **双标签页双通路并行遥测对比：**
    - **标签页 1（`2 Hz / 20 Hz 芯片端 LFP [a.u.]`）：** 将每个无重叠 `AveragingDurationInMilliSeconds` 硬件平均块（标准 `2 Hz` 纯感知模式下为 `3.0 s` = `6` 个数据包；双阈值 `aDBS` 模式下为 `1.2 s`；Medtronic plc, `UC202012929dEN`）因果对齐至其真实采集时间窗，评估芯片窄带累加器（`1 LSB ≈ 0.01 µV²`，自动识别 `256 点`［`0.98 Hz`］与 `64 点`［`3.91 Hz`］FFT 模式；Feldmann et al., *Eur. J. Neurol.* 2021; Feldmann et al., *npj Parkinson's Dis.* 2022; Binder et al., *Brain Stimul.* 2023; Swinnen et al., *Deep Brain Stimul.* 2023）。
    - **标签页 2（`250 Hz 时域感知 LFP [µV_rms]`）：** 基于预处理后的 `250 Hz` 波形（经 `PATS` / `PARRM` 净化），使用 `1.0 s` 滑动均方根（`µV_rms`）窗口配合 **三模式目标中心频率（`FOI`）选择器**（*`程控设定 FOI` `±2.5 Hz`*、复用上游拟合结果的 *`FOOOF 峰值（自动）`* 或 *`自定义 (Hz)`*）评估阶梯响应，并将 `µV_rms` 阈值映射回等效的 Percept™ `a.u.` 闭环边界。
2. **至少 `6 秒`（`2 × 3 s`）阶梯维持准则、连续爬升恢复与非退化 `I_min < I_max` 定位（`compute_streaming_dose_response`）：**
    - **统一 `6 秒`（`>= 2 × AveragingDuration`）法则——兼顾 `0.25 mA` 连续爬升分箱（`◇`）与 Focus+Context 原始硬件块背景层：** 在标准 `2 Hz` 纯感知模式下，Percept 芯片每 `3.0 s` 输出一个无重叠 LFP 平均块；临床测试时 **每档电流维持至少 `6 秒`（`2 × 3.0 s`；`1.2 s` 闭环模式下为 `>= 2.4 s`）**，即可无论按键时刻如何都确保包含至少 1 个 `100%` 纯净的平台块。若临床医师以 `< 3 s/档` 连续递增调流，CommonSense 将每个准稳态 `3.0 s` 硬件块因果归属至窗口平均电流 `mA`，遵循同一 **`>= 2` 块（`>= 6.0 s`）** 门槛生成 **`0.25 mA` 四分之一毫安分箱（`◇`）**（纯连续扫频且稳态平台 `< 3` 个时回退至 `>= 1` 块；`< 0.40 mA` 微调扫频采用 `0.05 mA`）并在悬停中标注精确 `mA` 跨度。同时曲线背景层以低饱和散点完整呈现每一个原始 `3.0 s` 硬件块（淡蓝色为已计入块、灰圈为过渡/排除块），避免任何数据静默消失。
    - **全样本 `均值 ± SEM`、三级置信度标记与单步陡降消歧（零回归平滑）：** 对全部有效块/窗口计算无偏 **`均值 ± SEM`**（悬停提示同步展示 **`阶梯中位数`** 与驻留时长），不施加回归平滑或峰值截尾，完整保留 `< 0%` 阈下增强与高幅值反弹（`has_rebound`；Stanslaski et al., *npj Parkinson's Dis.* 2024）。稳态平台（`>= 4` 块 / `>= 12 s`）显示为 **实心圆点**，短时驻留（`1–3` 块 / `< 12 s`）显示为 **空心圆环**（触发 **`ED20`** 需连续累计 `>= 6` 块支持），`< 3 秒/档` 连续爬升分箱显示为 **空心菱形**。为确保双阈值 `aDBS` 具备有效死区走廊（**`I_min < I_max`** 且 **`建议上阈值 > 建议下阈值`**），当单步粗调同时跨越 `ED20` 与 `ED75` 时：**I<sub>max</sub>** 自动推进至捕获剩余降幅 `>= 50%` 的 **`起效后拐点档位`**；若仅在最末测试档位才发生陡降，则将前一档位定为 **`跃变前平台档位`**（`建议上阈值 = min(LFP(I_min), 0.80 × 基线)`）。未配置的 `TherapySnapshot` 占位阈值（`NOT_CONFIGURED`、`0/0 mA` 或出厂 `30/20`）自动隐藏。
3. **三模式 I<sub>min</sub> / I<sub>max</sub> 判定策略 选择器：**
    - **`LFP 曲线特征点（LFP Curve Landmarks，默认）`：** 将 **I<sub>min</sub>** 设于 **`ED20`**（LFP 功率下降 `>= 20%` 的响应起始点），将 **I<sub>max</sub>** 设于 **`ED75`**（达到峰值抑制幅度 `>= 75%` 的平台拐点）。
    - **以最大抑制阶梯作为 I<sub>max</sub>（Peak Suppression Step as I<sub>max</sub>）：** 将 I<sub>max</sub> 锚定于实测峰值抑制电流阶梯，并将 I<sub>min</sub> 设于约 ~50% I<sub>max</sub> 处。
    - **`临床手动指定测试电流阶梯（Manual Clinician Step Selection）`：** 由临床医师直接选取与床旁肌强直缓解阈值（I<sub>min</sub>）及副作用前安全上限（I<sub>max</sub>）相匹配的实测 `mA` 阶梯。

---

## 5. 非周期（`1/f`）与谱峰拟合（`FOOOF` / `specparam`）及 Beta 振荡簇发分析

### CommonSense 交互操作流程
1. 在任意 `250 Hz` 时域模态下打开 **展开进阶电生理分析面板**，启用 **非周期（`1/f`）与谱峰拟合** 及 **Beta 振荡簇发**（*Aperiodic (`1/f`) & Peak Fit* / `Beta 簇发与 FOOOF 峰值趋势`）。
2. **配置非周期（`1/f`）与谱峰拟合及 `BIC 谱峰模型优选`：** 设置拟合频率范围（默认 `2–45 Hz`）、非周期背景模式（`Fixed` 无拐点或 `Knee` 带拐点）、最大周期峰数及最小峰高（高于 `1/f` 背景的 `dB` / `log10` 功率）。启用 **BIC 谱峰模型优选**（*BIC Peak Model Selection*）可自动在所选背景模式内简约优选振荡峰数量（`ms-specparam`，Wilson et al., *Imaging Neurosci.* 2024）。
3. **交互式谱峰与簇发控件：** 选择任一检测到的高斯周期峰（或手动覆盖中心频率），选择 **簇发时长判定尺度**（毫秒 `Milliseconds` 或 振荡周期数 `Oscillation Cycles`），并调节 **簇发包络幅值百分位数阈值**（默认第 `75` 百分位）与 **长时程簇发分界阈值**（`400 ms` 或 `8 个周期`）。
4. 检视 **扣除 `1/f` 背景后的功率谱**（界面直接以 **高于 `1/f` 背景的临床分贝 `dB`** 报告谱峰显著度）、**`BF_01` / `R²` 拟合优度徽章**、**希尔伯特（Hilbert）包络光栅图** 以及 **簇发持续时间直方图与动态趋势**。

### 底层计算库与数学原理（`dsp/fooof_analyzer.py`）
- **非周期（`1/f`）与谱峰拟合及 BIC 谱峰模型优选（`fooof` / `specparam` Python 库 `>= 1.1.1`）：** 计算抗脉冲异常值的 **中位数 Welch 功率谱密度（Median-Welch PSD）**（`scipy.signal.welch`，单位 `µV²/Hz`），并通过频谱参数化（**`FOOOF` / `specparam`**，Donoghue et al., *Nat. Neurosci.* 2020）与贝叶斯信息准则多峰模型优选（**`ms-specparam`**，Wilson et al., *Imaging Neurosci.* 2024）拟合 \(\log_{10} P(f) = b - \log_{10}(k + f^\chi) + \sum G_n(f)\)，将宽带 `1/f` 指数（`χ`）与偏移量（`b`）变化同窄带周期振荡峰（中心频率 `CF`［`Hz`］、内部峰值功率 `PW`［`log10`］、带宽 `BW`［`Hz`］）清晰分离。在临床界面上，**谱峰显著度统一换算并以临床分贝报告（高于非周期 `1/f` 背景的 `dB`，满足 `1.0 dB = 0.10` `log10` 单位）**。当启用 **BIC 谱峰模型优选**（`opt_model="bic"`）时，CommonSense 会在所选非周期背景模式（不带拐点的 `Fixed` vs. 带拐点的 `Knee`）内自动优选振荡峰个数（含无峰零模型）。`BF_01` 为基于 `BIC` 近似的纯非周期零模型相对于所选含峰模型的贝叶斯因子（`BF_01 < 0.33` 支持存在显著的独立周期振荡峰）。
- **Tinkhauser 振荡簇发动力学（`SciPy` SOS + Hilbert）：** 围绕峰值中心频率 `CF`（`±2.5 Hz`）对 `250 Hz` 数据流执行零相位带通滤波，提取解析信号 **Hilbert 瞬时幅值包络**（`scipy.signal.hilbert`），并以超过 **第 `75` 百分位数** 分割簇发事件（最短有效时长 `>= 100 ms`；长时程簇发定义为 **`>= 400 ms`**；Tinkhauser et al., *Brain* 2017a, 2017b）。

---

## 6. 时频分析（`STFT` / `CWT`）与跨频段相位-幅值耦合（`2D PAC`）

- **时频表征（`dsp/time_frequency.py`）：** 渲染断层感知的 **短时傅里叶变换（`STFT`）** 时频谱图（`scipy.signal.spectrogram`）与 **连续小波变换（`CWT`）** 复 Morlet 小波尺度图（`PyWavelets` `pywt.cwt`，`cmorB-C`），支持 `dB`、`Z-score` 与 `% 基线相对变化` 归一化。
- **二维 `PAC` 共调制图与时间分辨动态 `CFC`（`dsp/pac_cfc.py`）：**
    - **交互控件：** 选择低频相位驱动范围（如 `13–35 Hz` Beta）与高频幅值载波范围（如 `60–120 Hz` FTG/HFO），开启 **替代数据 `Z` 分数显著性归一化**（`n = 100` 次分块时间循环移位，其中 `Z >= 1.96` 表示高于随机水平 `p < 0.05`），或检视滑动时间窗下的 `PAC` / `PPC` / `AAC` 动态演变轨迹。
    - **计算方法与文献依据：** 基于 `18` 个相位分箱（`20°/bin`）计算 **Kullback–Leibler 调制指数（`MI`）**（Tort et al., *J. Neurophysiol.* 2010），并采用保留调制边带的载波滤波器带宽准则（\(\text{BW}_A \ge 2 f_{\text{phase}}\)；Berman et al., *Brain Connect.* 2012），确保真实的跨频段相位-幅值耦合绝不因过窄滤波而被人为衰减。

---

## 7. BrainSense™ 感知中心频率 `FOI`（`±2.5 Hz`）推荐与 `250 Hz` 完整参数表

### 自动 `FOI` 推荐与折叠混叠防卫（`recommend_brainsense_foi_and_check_aliases`）
CommonSense 自动评估各 `250 Hz` 通道经 `FOOOF` 分离后的周期峰显著度（下限 `SNR >= 1.2 dB`），将中心频率量化对齐至合法的 Medtronic Percept™ 硬件 `FOI` 频点（`±2.5 Hz` 共 `5 Hz` 监测窗口），并交叉校验 `|k · f_stim − m · 250 Hz|`——一旦折叠刺激混叠峰或次谐波落入 `[FOI − 2.5, FOI + 2.5] Hz` 附近即发出预警。

### `250 Hz` 时域与频谱核心参数总表

| 算法引擎 / 模块 | 参数名称 | 默认值 | 单位 / 可选项 | 功能作用 |
|---|---|---|---|---|
| **带通滤波（`dsp/primitives.py`）** | `low_freq`, `high_freq`, `filter_order` | `1.0`, `100.0`, `3`（界面 `4`） | `Hz`, `int` | 在每个无丢包连续片段上独立执行的零相位 `sosfiltfilt` Butterworth 带通滤波。 |
| **PATS 心电去噪（`dsp/pats.py`）** | QRS 预滤波、不应期、AR 阶数 | `5–12 Hz`, `>= 400 ms`, `AR(6)` | `Hz`, `ms`, `int` | 亚 Beta 频段 R 波检出 + 预白化前向 Kalman / 后向 RTS 状态空间模板减除。 |
| **PARRM 去刺激伪迹（`dsp/stim_artifact_remover.py`）** | `win_time_sec`, `skip_time_sec`, `per_dist` | `2.0`, `0.02`, `0.02` | `s`, `s`, `周期` | 模 `T` 周期脉冲重建窗口、中心神经信号保护间隔与相位距离阈值。 |
| **阶梯刺激量效（`dsp/streaming.py`）** | 保底驻留、爬升分箱、特征点 | `>= 6 s`（`2 × 3 s`）, `0.25 mA` `◇`, `ED20 < ED75` | `s`, `a.u. / µV_rms`, `%` | 因果 `3.0 s` 块归属（`>= 6 s` 保底生成平台点；`< 3 秒/档` 扫频按窗口平均 `mA` 进行 `0.25 mA` 分箱）、全样本 `均值 ± SEM`（`●`/`○`/`◇`）及非退化 `I_min < I_max`（`上阈值 > 下阈值`）。 |
| **FOOOF 拟合（`dsp/fooof_analyzer.py`）** | `f_range`, `aperiodic_mode`, `opt_model`, `min_peak_height`, `max_n_peaks` | `(1.0, 40.0)` / `(2.0, 45.0)`, `"fixed"`, `"default"` / `"bic"`, `0.08`, `3` | `Hz`, 模式, `log10` | 中位数 Welch + `1/f` 背景及高斯谱峰参数化（`1.0 dB = 0.10 log10`）。 |
| **Beta 簇发（`dsp/fooof_analyzer.py`）** | `percentile_threshold`, `min_burst_ms`, `prolonged_burst_ms` | `75.0`, `100.0`（`2 周期`）, `400.0`（`8 周期`） | `%`, `ms`（`周期`） | Tinkhauser `±2.5 Hz` Hilbert 包络簇发事件分割。 |
| **时频分析（`dsp/time_frequency.py`）** | `nperseg` / `noverlap`; Morlet `B` / `C` | `256`（`1.024 s`）/ `192`（`75%`）; `1.5` / `1.0` | `采样点`; `cmorB-C` | 丢包安全的 `STFT` 短时傅里叶时频谱与分段隔离的复 Morlet 小波尺度图。 |
| **1D / 2D CFC（`dsp/pac_cfc.py`）** | `n_bins`, `window_sec` / `step_sec`, `n_surrogates` | `18`（`20°`）, `4.0 s` / `0.5 s`, `100`（界面）/ `0`（SDK） | `分箱`, `s`, `int` | Tort KL 调制指数（`PAC`/`PPC`/`AAC`）及分块移位替代数据 `Z` 分数显著性归一化。 |
| **感知 FOI（`dsp/monopolar_review.py`）** | `snr_floor_db`, `fs` | `1.2`, `250.0` | `dB`, `Hz` | `±2.5 Hz` Percept `FOI` 推荐的最小谱峰信噪比下限及折叠混叠冲突检查。 |

---

## 参考文献

1. **Medtronic plc.** *Medtronic Percept™ PC and Percept™ RC Neurostimulators with BrainSense™ Technology: Sensing White Paper.* Medtronic Technical Manual `UC202012929dEN`.
2. **Thenaisie Y, Palmisano C, Canessa A, et al.** (2021). *Towards adaptive deep brain stimulation: clinical and technical notes on a novel commercial device for chronic brain sensing.* **Journal of Neural Engineering**, 18(4), 042002. DOI: [10.1088/1741-2552/ac1d5b](https://doi.org/10.1088/1741-2552/ac1d5b).
3. **Neumann WJ, Sorkhabi MM, Benjaber M, Feldmann LK, et al.** (2021). *The sensitivity of ECG contamination to surgical implantation site in brain computer interfaces.* **Brain Stimulation**, 14(5), 1301–1306. DOI: [10.1016/j.brs.2021.08.016](https://doi.org/10.1016/j.brs.2021.08.016).
4. **Stam MJ, van Wijk BCM, Sharma P, Beudel M, et al.** (2023). *A comparison of methods to suppress electrocardiographic artifacts in local field potential recordings.* **Clinical Neurophysiology**, 146, 147–161. DOI: [10.1016/j.clinph.2022.11.011](https://doi.org/10.1016/j.clinph.2022.11.011).
5. **Petersen E, Sauer J, Graßhoff J, Rostalski P.** (2020). *Removing Cardiac Artifacts from Single-Channel Respiratory Electromyograms.* **IEEE Access**, 8, 30905–30917. DOI: [10.1109/ACCESS.2020.2972731](https://doi.org/10.1109/ACCESS.2020.2972731); **Petersen E.** (2021). *Model-Based Probabilistic Inference for Monitoring Respiratory Effort Using the Surface Electromyogram* (`PATS` state-space cardiac subtraction, University of Lübeck).
6. **Dastin-van Rijn EM, Provenza NR, Calvert JS, Gilron R, et al.** (2021). *Uncovering biomarkers during therapeutic neuromodulation with PARRM: Period-based Artifact Reconstruction and Removal Method.* **Cell Reports Methods**, 1(2), 100010. DOI: [10.1016/j.crmeth.2021.100010](https://doi.org/10.1016/j.crmeth.2021.100010).
7. **Lagarias JC, Reeds JA, Wright MH, Wright PE.** (1998). *Convergence properties of the Nelder–Mead simplex method in low dimensions.* **SIAM Journal on Optimization**, 9(1), 112–147. DOI: [10.1137/S1052623496303470](https://doi.org/10.1137/S1052623496303470).
8. **Feldmann LK, Neumann WJ, Krause P, et al.** (2021). *Subthalamic beta band suppression reflects effective neuromodulation in chronic recordings.* **European Journal of Neurology**, 28(7), 2372–2377. DOI: [10.1111/ene.14801](https://doi.org/10.1111/ene.14801).
9. **Feldmann LK, Lofredi R, Neumann WJ, et al.** (2022). *Toward therapeutic electrophysiology: beta-band suppression as a biomarker in chronic local field potential recordings.* **npj Parkinson's Disease**, 8(1), 44. DOI: [10.1038/s41531-022-00301-2](https://doi.org/10.1038/s41531-022-00301-2).
10. **Binder T, Lange F, Pozzi NG, et al.** (2023). *Feasibility of local field potential-guided programming for deep brain stimulation in Parkinson's disease: A comparison with clinical and neuro-imaging guided approaches in a randomized, controlled pilot trial.* **Brain Stimulation**, 16(5), 1243–1251. DOI: [10.1016/j.brs.2023.08.017](https://doi.org/10.1016/j.brs.2023.08.017).
11. **Swinnen BEKS, Stam MJ, Buijink AWG, et al.** (2023). *Employing LFP recording to optimize stimulation location and amplitude in chronic DBS for Parkinson's disease: A proof-of-concept pilot study.* **Deep Brain Stimulation**, 2, 1–5. DOI: [10.1016/j.jdbs.2023.05.003](https://doi.org/10.1016/j.jdbs.2023.05.003).
12. **Stanslaski S, Summers RLS, Tonder L, et al.** (2024). *Sensing data and methodology from the Adaptive DBS Algorithm for Personalized Therapy in Parkinson's Disease (ADAPT-PD) clinical trial.* **npj Parkinson's Disease**, 10, 174. DOI: [10.1038/s41531-024-00772-5](https://doi.org/10.1038/s41531-024-00772-5).
13. **Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD.** (1972). *Statistical Inference under Order Restrictions: The Theory and Application of Isotonic Regression.* John Wiley & Sons.
14. **Donoghue T, Haller M, Peterson EJ, et al.** (2020). *Parameterizing neural power spectra into periodic and aperiodic components.* **Nature Neuroscience**, 23(12), 1655–1665. DOI: [10.1038/s41593-020-00744-x](https://doi.org/10.1038/s41593-020-00744-x).
15. **Wilson LE, da Silva Castanheira J, Kinder BL, Baillet S.** (2024). *Model selection for spectral parameterization (`ms-specparam`).* **bioRxiv**, DOI: [10.1101/2024.08.01.606216](https://doi.org/10.1101/2024.08.01.606216).
16. **Tinkhauser G, Pogosyan A, Little S, et al.** (2017a). *The modulatory effect of adaptive deep brain stimulation on beta bursts in Parkinson's disease.* **Brain**, 140(4), 1053–1067. DOI: [10.1093/brain/awx010](https://doi.org/10.1093/brain/awx010).
17. **Tinkhauser G, Pogosyan A, Tan H, et al.** (2017b). *Beta burst dynamics in Parkinson's disease OFF and ON dopaminergic medication.* **Brain**, 140(11), 2968–2981. DOI: [10.1093/brain/awx252](https://doi.org/10.1093/brain/awx252).
18. **Tort ABL, Komorowski R, Eichenbaum H, Kopell N.** (2010). *Measuring phase-amplitude coupling between neuronal oscillations of different frequencies.* **Journal of Neurophysiology**, 104(2), 1195–1210. DOI: [10.1152/jn.00106.2010](https://doi.org/10.1152/jn.00106.2010).
19. **Berman JI, McDaniel J, Liu S, et al.** (2012). *Variable bandwidth filtering for improved sensitivity of cross-frequency coupling metrics.* **Brain Connectivity**, 2(3), 155–163. DOI: [10.1089/brain.2012.0085](https://doi.org/10.1089/brain.2012.0085).
