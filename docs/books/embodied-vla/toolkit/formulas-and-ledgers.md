# 核心公式、坐标系与延迟估算速查表

<p class="chapter-summary">全书统一的数学符号、坐标系约定与硬件延迟估算参考：汇总全局符号表、SE(3) 刚体变换与 6D 连续旋转正交化、1%–99% 分位数动作归一化、FAST 频域 DCT 压缩估算、Flow Matching 条件速度场目标、Temporal Ensembling 与 RTC 异步延迟约束、端侧芯片算力带宽与延迟估算表，以及真机评测的 Wilson 置信区间与显著性检验。</p>

具身智能与 VLA 工程涉及机器人运动学、实时控制、多模态大模型、生成式建模与物理评测五个领域。相关论文中常出现符号冲突（例如 $T$ 既表示刚体位姿又表示延迟或步长，$H$ 既指动作块长度又指图像高度，$K$ 既指去噪步数又指刚度矩阵）。本书 23 章与 4 篇专题统一采用以下符号体系与估算标准。

---

## 一、全局统一符号表

| 符号 | 含义 | 说明与防冲突约定 |
| --- | --- | --- |
| $\mathbf{o}_t$ | 时刻 $t$ 的外部多模态观测 | 含多视角 RGB/RGB-D 图像或触觉阵列；历史窗口记为 $\mathbf{o}_{t-k:t}$ |
| $\mathbf{q}_t \in \mathbb{R}^{d_q}$ | 时刻 $t$ 的本体感知状态（Proprioception） | 关节角、关节速度、末端位姿与夹爪开度（第 2 章） |
| $\ell$ | 自然语言任务指令 | 高层任务目标或 System 2 下发的子任务描述（第 7 章） |
| $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times d_a}$ | 长度为 $H$、动作维度 $d_a$ 的动作块（Action Chunk） | $H$ 专指动作块时间视野；图像尺寸记作 $H_{\text{img}} \times W_{\text{img}}$ |
| $\tau$ | 一条完整物理轨迹或 Flow Matching 连续时间 | 轨迹记为 $\tau = (\mathbf{o}_0, \mathbf{q}_0, \mathbf{a}_0, \dots, \mathbf{o}_T)$；流时间 $\tau \in [0, 1]$ 按上下文区分 |
| $f_{\text{ctrl}},\; \Delta t_{\text{exec}}$ | 底层闭环控制频率与单步执行周期 | $\Delta t_{\text{exec}} = 1 / f_{\text{ctrl}}$（如 $50\text{ Hz} \Rightarrow 20\text{ ms}$） |
| $T_{\text{sense}},\; T_{\text{infer}},\; T_{\text{comm}},\; T_{\text{ctrl}}$ | 端到端闭环四段耗时 | 依次为传感采集前处理、VLA 推理、中间件通信、底层控制器解算 |
| $d_{\text{inf}},\; s_{\text{exec}}$ | 推理延迟折算控制步数与单块执行视野 | $d_{\text{inf}} = \lceil (T_{\text{sense}} + T_{\text{infer}} + T_{\text{comm}}) / \Delta t_{\text{exec}} \rceil$，$s_{\text{exec}} \le H$（第 17 章） |
| $K_{\text{denoise}}$ | Diffusion / Flow Matching 去噪或 ODE 积分步数 | 不与 PD 位置刚度 $K_p$、阻尼 $K_d$ 混用（第 6、19 章） |
| $\mathrm{SE}(3),\; \mathbf{T}_{AB}$ | 三维特殊欧氏群与齐次刚体变换矩阵 | $\mathbf{T}_{AB} \in \mathrm{SE}(3)$ 表示从坐标系 $B$ 到 $A$ 的刚体映射（第 2 章） |
| $N_{\text{ep}},\; \hat{p}$ | 真机评测每组独立回合数与观测成功率 | $\hat{p} = k / N_{\text{ep}}$，须配 95% Wilson 置信区间报告（第 21 章） |
| $r_{\text{sr}}$ | 仿真与真机评测排名的相关性系数（Sim-Real Correlation） | 常用 Pearson / Spearman 相关系数，建议标准为 $r_{\text{sr}} \ge 0.85$（第 21 章） |

---

## 二、核心数学公式速查

### 1. 具身策略接口与实时闭环延迟约束（第 1、3、17 章）

$$
\mathbf{a}_{t:t+H} \sim \pi_\theta\!\left(\cdot \mid \mathbf{o}_{t-k:t},\; \mathbf{q}_t,\; \ell\right), \qquad
T_{\text{loop}} = T_{\text{sense}} + T_{\text{infer}} + T_{\text{comm}} + T_{\text{ctrl}} \le \Delta t_{\text{exec}} = \frac{1}{f_{\text{ctrl}}}
$$

- 在单步同步模仿学习中，单步分布偏移误差 $\epsilon$ 经 $T$ 步滚动会累积为 $O(T^2 \epsilon)$ 的**复合误差（Compounding Error）**；引入动作分块（每次连续开环执行 $s_{\text{exec}}$ 步）可将有效决策步数降至 $T / s_{\text{exec}}$，同时把推理频率要求从 $f_{\text{ctrl}}$ 放宽至 $f_{\text{ctrl}} / s_{\text{exec}}$。

### 2. $\mathrm{SE}(3)$ 刚体变换与 6D 连续旋转（第 2 章）

- **齐次变换、手眼链式合成与相对末端增量动作**：

$$
\mathbf{T}_{AB} = \begin{bmatrix} \mathbf{R}_{AB} & \mathbf{p}_{AB} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in \mathrm{SE}(3), \qquad
\Delta \mathbf{T}_{t \to t+1} = \mathbf{T}_t^{-1}\mathbf{T}_{t+1} = \begin{bmatrix} \mathbf{R}_t^\top \mathbf{R}_{t+1} & \mathbf{R}_t^\top(\mathbf{p}_{t+1} - \mathbf{p}_t) \\ \mathbf{0}^\top & 1 \end{bmatrix}
$$

手眼标定将相机坐标系下的观测转换到基座坐标系：$\mathbf{T}_{\text{base}\leftarrow\text{obj}} = \mathbf{T}_{\text{base}\leftarrow\text{cam}}\,\mathbf{T}_{\text{cam}\leftarrow\text{obj}}$（采用眼在手上配置时，须串联当前末端位姿 $\mathbf{T}_{\text{base}\leftarrow\text{ee}}(t)\,\mathbf{T}_{\text{ee}\leftarrow\text{cam}}$）。

- **6D 连续旋转表示（Gram-Schmidt 正交化）**：为避免欧拉角万向锁（Gimbal Lock）与四元数 $\mathbf{q} \equiv -\mathbf{q}$ 的双倍覆盖跳变，网络直接预测旋转矩阵的前两列 $\mathbf{r}_{6\text{D}} = [\mathbf{a}_1;\, \mathbf{a}_2] \in \mathbb{R}^6$，经正交化唯一还原 $\mathbf{R} = [\mathbf{b}_1\;\mathbf{b}_2\;\mathbf{b}_3] \in \mathrm{SO}(3)$：

$$
\mathbf{b}_1 = \frac{\mathbf{a}_1}{\|\mathbf{a}_1\|_2}, \qquad
\mathbf{b}_2 = \frac{\mathbf{a}_2 - (\mathbf{b}_1^\top \mathbf{a}_2)\,\mathbf{b}_1}{\big\|\mathbf{a}_2 - (\mathbf{b}_1^\top \mathbf{a}_2)\,\mathbf{b}_1\big\|_2}, \qquad
\mathbf{b}_3 = \mathbf{b}_1 \times \mathbf{b}_2
$$

### 3. 分位数 1%–99% 动作归一化（第 5、14 章）

遥操作数据中常包含通信毛刺或急停引起的尖峰。若使用传统的 Min-Max 归一化，单个离群值会把 99% 的正常动作压缩到很窄的区间内，导致离散分箱的有效分辨率大幅下降。工程中通常按维度统计经验分位数 $q_{0.01}^{(j)}, q_{0.99}^{(j)}$，进行稳健缩放与截断：

$$
\tilde{a}_t^{(j)} = \mathrm{clip}\!\left(2\cdot\frac{a_t^{(j)} - q_{0.01}^{(j)}}{q_{0.99}^{(j)} - q_{0.01}^{(j)} + \varepsilon} - 1,\; -1,\; 1\right), \qquad
a_t^{(j)} = \frac{\tilde{a}_t^{(j)} + 1}{2}\left(q_{0.99}^{(j)} - q_{0.01}^{(j)}\right) + q_{0.01}^{(j)}
$$

> **注意事项**：训练阶段统计得到的 $\big(q_{0.01}^{(j)}, q_{0.99}^{(j)}\big)$ 必须与模型权重哈希一一绑定；推理部署时若误用其他任务或本体的统计量，会直接导致动作尺度错误，甚至引发设备碰撞。

### 4. FAST 频域动作压缩（DCT-II + 量化 + BPE，第 5 章）

对于高频平滑控制轨迹，逐时间步离散分箱会产生大量冗余，相邻步的边际信息很低。FAST 对单个动作维度、长度为 $H$ 的归一化序列 $x[0\dots H-1]$ 执行正交 Type-II 离散余弦变换（DCT-II），经缩放取整量化后再对稀疏序列做 BPE 合并：

$$
C[u] = \alpha_u \sum_{n=0}^{H-1} x[n]\cos\!\left(\frac{\pi(2n+1)u}{2H}\right), \qquad
\alpha_0 = \sqrt{\frac{1}{H}},\quad \alpha_{u>0} = \sqrt{\frac{2}{H}}, \qquad
q[u] = \mathrm{round}\!\left(\gamma \cdot C[u]\right)
$$

- **压缩率估算**：单臂 7-DoF、$H = 50$（$50\text{ Hz}$ 下 $1\text{ s}$ 动作块）采用逐帧分箱需要 **$7 \times 50 = 350$ 个动作 Token**；经 FAST 频域压缩（截断高频零系数并做 BPE 合并）后仅需 **30–60 个 Token**，压缩比可达 **6×–10×**，自回归解码耗时也随之降低约一个数量级。

### 5. Flow Matching 条件速度场目标与 ODE 采样（第 6 章）

以 $\pi_0$ 为代表的连续动作专家采用条件流匹配（Conditional Flow Matching, CFM）：在标准高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标动作块 $\mathbf{x}_1 = \mathbf{a}_{t:t+H}$ 之间构造直线条件路径 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau \mathbf{x}_1$（$\tau \in [0, 1]$），回归恒定条件速度场 $\mathbf{u}_t(\mathbf{x}_\tau \mid \mathbf{x}_1) = \mathbf{x}_1 - \mathbf{x}_0$：

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{\tau,\;\mathbf{x}_0,\;\mathbf{x}_1}\!\left[\Big\|\mathbf{v}_\theta\!\left(\mathbf{x}_\tau, \tau \mid \mathbf{o}_t, \mathbf{q}_t, \ell\right) - (\mathbf{x}_1 - \mathbf{x}_0)\Big\|_2^2\right]
$$

推理阶段从 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，通过 $K_{\text{denoise}}$ 步前向欧拉（Euler）积分还原动作块（$\Delta\tau = 1 / K_{\text{denoise}}$）：

$$
\mathbf{x}_{\tau + \Delta\tau} = \mathbf{x}_\tau + \Delta\tau \cdot \mathbf{v}_\theta\!\left(\mathbf{x}_\tau, \tau \mid \mathbf{o}_t, \mathbf{q}_t, \ell\right), \qquad k = 0, 1, \dots, K_{\text{denoise}} - 1
$$

> 相比轨迹曲率较大的 DDPM/DDIM（通常需要 $K_{\text{denoise}} = 15\text{–}50$ 步），直线流匹配在 **$K_{\text{denoise}} = 5\text{–}10$ 步**即可收敛至毫米级轨迹精度，且单步离散化误差随步长减小而线性下降。

### 6. Temporal Ensembling 与 RTC 异步延迟约束（第 17 章）

- **时间集成（Temporal Ensembling）**：对同一执行时刻 $t$，聚合覆盖该时刻的多个历史重叠动作块 $\hat{\mathbf{a}}_t^{(t-k)}$（块龄 $k \ge 0$），按指数衰减系数 $m_{\text{te}} > 0$ 加权平均，以平滑块间边界跳变：

$$
\bar{\mathbf{a}}_t = \frac{\sum_{k} w_k\,\hat{\mathbf{a}}_t^{(t-k)}}{\sum_{k} w_k}, \qquad w_k = \exp\!\left(-m_{\text{te}}\,k\right)
$$

- **实时异步分块（RTC）延迟约束**：当推理总耗时大于单步控制周期（$d_{\text{inf}} = \lceil (T_{\text{sense}}+T_{\text{infer}}+T_{\text{comm}})/\Delta t_{\text{exec}} \rceil \ge 1$）时，后台线程在当前块执行前 $s_{\text{exec}}$ 步的同时提前推理下一块。为保证新块到达前队列不为空，同时预留足够重叠区与旧块平稳衔接，参数须满足：

$$
d_{\text{inf}} \le s_{\text{exec}} \le H - d_{\text{inf}} \quad \Longleftrightarrow \quad H \ge s_{\text{exec}} + d_{\text{inf}} \ge 2\,d_{\text{inf}}
$$

其中新块的前 $d_{\text{inf}}$ 步因对应时刻已在执行，需固定为旧块前缀；随后的重叠区采用前缀软引导（Prefix Inpainting）平滑过渡，避免同步等待停顿与块边界处的加加速度（Jerk）尖峰。

---

## 三、端侧硬件算力带宽与典型 VLA 延迟估算表（第 3、18 章）

### 1. 主流推理与训练平台基准参数（本书统一参考）

| 平台 | 典型定位 | FP16 稠密算力 | FP8/INT8 峰值算力 | 显存 / 统一内存带宽 | 典型功耗 | Roofline 拐点（FP16） |
| --- | --- | --- | --- | --- | --- | --- |
| **Jetson AGX Orin 64GB** | 端侧主流部署平台 | ~69 TFLOPS | 138 TOPS（INT8 稠密）/ 275 TOPS（稀疏，无原生 FP8） | **204.8 GB/s**（LPDDR5） | 60 W | ~337 FLOPs/Byte |
| **Jetson AGX Thor** | 新一代高性能端侧平台 | ~250–500 TFLOPS | ~1,000–2,070 TFLOPS（FP8/FP4 稀疏） | **~273 GB/s**（LPDDR5X） | 130 W | ~916 FLOPs/Byte |
| **RTX 4090（24GB）** | 工控机 / 实验室近端计算 | ~330 TFLOPS | ~660 TFLOPS（FP8） | **1,008 GB/s**（GDDR6X） | 450 W | ~327 FLOPs/Byte |
| **H100 SXM（80GB）** | 云端训练基准（8×H100） | 989 TFLOPS | 1,979 TFLOPS（FP8） | **3,350 GB/s**（HBM3） | 700 W | ~295 FLOPs/Byte |

> **性能瓶颈说明**：VLA 的 VLM Prefill 阶段（单帧双目约 512–1,024 tokens）在端侧偏向算力受限或接近计算/访存平衡，而**自回归 Action Token 解码与多步 Flow Matching Action Head（Batch=1）则明显受限于显存带宽（Memory-Bound）**。因此，Orin（204.8 GB/s）与 RTX 4090（1,008 GB/s）在解码阶段的延迟差距通常会按带宽比例放大至 **4×–5×**。

### 2. 典型 VLA 闭环延迟估算表（双目 $2\times 224^2$，$f_{\text{ctrl}} = 50\text{ Hz}, \Delta t_{\text{exec}} = 20\text{ ms}, H = 50$）

| 模型与配置 | 硬件与精度 | $T_{\text{sense}}$ | $T_{\text{infer}}$（视觉+主干+动作头） | $T_{\text{comm}}+T_{\text{ctrl}}$ | 端到端 $T_{\text{loop}}$ | 延迟步数 $d_{\text{inf}}$ | 推荐执行模式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SmolVLA-0.5B**（Flow $K=10$） | Orin 64GB TensorRT FP16 | 6 ms | **28 ms**（8 + 12 + 8） | 4 ms | **38 ms** | $2$ 步 | 异步 Chunk（$s_{\text{exec}}=10$，稳定运行 50 Hz） |
| **$\pi_0$-3B**（Flow $K=10$） | RTX 4090 TensorRT FP16 | 5 ms | **42 ms**（7 + 19 + 16） | 4 ms | **51 ms** | $3$ 步 | 异步 RTC（$s_{\text{exec}}=15$，稳定运行 50 Hz） |
| **$\pi_0$-3B**（Flow $K=10$） | Orin 64GB TensorRT INT8/W4A16 | 6 ms | **118 ms**（18 + 56 + 44） | 5 ms | **129 ms** | $7$ 步 | 异步 RTC（$s_{\text{exec}}=20, H=50$） |
| **$\pi_0$-3B**（Flow $K=10$） | Jetson Thor TensorRT FP8 | 5 ms | **46 ms**（9 + 21 + 16） | 4 ms | **55 ms** | $3$ 步 | 异步 RTC（$s_{\text{exec}}=15$，稳定运行 50 Hz） |
| **OpenVLA-7B**（AR 7 tok） | RTX 4090 BF16 无量化 | 5 ms | **145 ms**（12 + 43 + 90） | 4 ms | **154 ms** | $8$ 步 | 仅适合 5–6 Hz 低频同步执行，或结合 FAST 分块加速 |

---

## 四、真机评测统计学速查：Wilson 区间与显著性检验（第 21 章）

真机评测成本较高，每组通常仅测试 $N_{\text{ep}} = 20\text{–}50$ 回合。传统的正态近似区间 $\hat{p} \pm 1.96\sqrt{\hat{p}(1-\hat{p})/N_{\text{ep}}}$ 在小样本及 $\hat{p}$ 接近 $0$ 或 $1$ 时偏差较大，本书统一采用以下三项统计方法：

1. **Wilson Score 95% 置信区间**（取 $z = 1.96$，置信上下界始终落在 $[0, 1]$ 内）：

$$
\mathrm{CI}_{\text{Wilson}} = \frac{\hat{p} + \dfrac{z^2}{2 N_{\text{ep}}} \;\pm\; z\sqrt{\dfrac{\hat{p}(1-\hat{p})}{N_{\text{ep}}} + \dfrac{z^2}{4 N_{\text{ep}}^2}}}{1 + \dfrac{z^2}{N_{\text{ep}}}}
$$

2. **配对网格真机 A/B —— McNemar 检验**：若新旧模型在同一组固定初始物体位姿网格上逐格配对评测，记 $n_{10}$ 为“旧成新败”格数、$n_{01}$ 为“旧败新成”格数，带连续性校正的检验统计量为（当 $n_{10}+n_{01} < 25$ 时，直接计算双侧精确二项检验 $p$ 值）：

$$
\chi^2_{\text{McNemar}} = \frac{\big(|n_{10} - n_{01}| - 1\big)^2}{n_{10} + n_{01}} \;\sim\; \chi^2(1)
$$

3. **独立双样本比例 $Z$ 检验与 80% 功效最小回合数估算**（双侧 $\alpha = 0.05,\; 1-\beta = 0.80$，$\bar{p} = (p_A + p_B)/2$）：

$$
Z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\bar{p}(1-\bar{p})\left(\frac{1}{N_A} + \frac{1}{N_B}\right)}}, \qquad
N_{\text{ep}} \approx \frac{\left(z_{0.975}\sqrt{2\bar{p}(1-\bar{p})} + z_{0.80}\sqrt{p_A(1-p_A) + p_B(1-p_B)}\right)^2}{(p_B - p_A)^2}
$$

- **样本量数量级参考**：当 $N_{\text{ep}} = 20$、测得 $\hat{p} = 80\%$（16/20）时，Wilson 95% 置信区间仍宽达 **$[58.4\%,\; 91.9\%]$**；若希望在独立评测中以 80% 统计功效检出 $60\% \to 75\%$（+15 个百分点）的提升，每组需要 **$N_{\text{ep}} \approx 152$ 回合**。因此，采用**固定初始位姿网格的配对评测（McNemar）**并配合高相关性仿真初筛（$r_{\text{sr}} \ge 0.85$），是控制真机评测成本的有效方法。
