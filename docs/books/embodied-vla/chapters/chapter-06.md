# 第 6 章 连续动作专家：ACT、Diffusion Policy 与 Flow Matching

<p class="chapter-summary">系统推演连续动作生成的三代核心方法：从单步推理的 ACT（CVAE 动作分块）、基于分数匹配与弯曲去噪轨迹的 Diffusion Policy（DDPM/DDIM），演进至 π₀、GR00T N1 与 SmolVLA 共同采纳的直线条件流匹配（Flow Matching）与混合动作专家架构，并附端侧去噪步数、延迟与误差交互实验。</p>

上一章的延迟分析表明：即便用 FAST 将 700 维高频动作块压缩到 50 个 Token，3B VLM 逐词自回归解码在 Jetson AGX Orin 64GB 上仍需约 1.5 秒。解决这一瓶颈的关键在于**计算与语义解耦**：让 3B 级 VLM 主干对当前多视角图像与语言指令**仅执行一次 Prefill**，将生成的 Key-Value 缓存或特征张量保留在显存中；再由一个仅 **80M–300M 参数的轻量连续动作专家（Action Expert）**，在 $K_{\text{denoise}} = 4\text{–}10$ 步内**并行生成整个连续动作块 $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times d_a}$**。本章逐层拆解 ACT、Diffusion Policy 与 Flow Matching 的数学原理与工程权衡。

---

## 6.1 ACT（CVAE 动作分块）：单步并行生成的轻量方案

Zhao 等人（2023）伴随 ALOHA 双臂平台提出的 **ACT（Action Chunking with Transformers）**，采用**条件变分自编码器（CVAE）**实现了双臂 14-DoF 的精细操作。训练时，ACT 用一个 Transformer 编码器将当前本体状态 $\mathbf{q}_t$ 与真实未来动作块 $\mathbf{a}_{t:t+H}$ 压缩为低维高斯风格隐变量 $\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{a}_{t:t+H}, \mathbf{q}_t)$，用于吸收人类演示中的多峰操作意图（例如“本次演示偏左绕过”）；解码器以多视角视觉特征、$\mathbf{q}_t$ 与 $\mathbf{z}$ 为条件，通过 $H$ 个可学习查询向量（DETR 风格）**单步并行输出**整段动作块：

$$
\mathcal{L}_{\text{ACT}} \;=\; \left\|\hat{\mathbf{a}}_{t:t+H} - \mathbf{a}_{t:t+H}\right\|_1 \;+\; \beta\, D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{a}_{t:t+H}, \mathbf{q}_t) \,\|\, \mathcal{N}(\mathbf{0}, I)\right)
$$

部署推理时移除编码器，直接令 $\mathbf{z} = \mathbf{0}$，即可在单次前向（$K=1$，RTX 4090 上不足 5 ms）内完成全块预测。但 ACT 的表达上限也比较明确：单峰高斯先验 $\mathcal{N}(\mathbf{0}, I)$ 配合 L1 重建损失，在单任务 50–100 条演示下效果稳定，一旦面对**开放世界、多种操作策略高度交错的大规模多任务数据**，固定令 $\mathbf{z}=\mathbf{0}$ 仍容易退化为折中的次优平均轨迹。

---

## 6.2 Diffusion Policy：分数匹配与弯曲去噪轨迹

Chi 等人（2023）引入的<a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="将机器人动作块生成建模为条件去噪扩散过程，从高斯噪声迭代去噪采样以精准刻画多峰连续动作分布的策略架构">扩散策略（Diffusion Policy）</a>显著提升了多峰连续分布的表达能力。它不直接回归动作，而是学习动作条件分布的对数密度梯度（分数函数）：训练期向真实动作块 $\mathbf{a}^0 = \mathbf{a}_{t:t+H}$ 注入不同强度的噪声 $\mathbf{a}^\tau = \sqrt{\bar{\alpha}_\tau}\,\mathbf{a}^0 + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\varepsilon}$，训练去噪网络 $\boldsymbol{\varepsilon}_\theta$（1D 时序 U-Net 或 DiT）预测噪声：

$$
\mathcal{L}_{\text{diff}} \;=\; \mathbb{E}_{\tau,\, \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I)}\!\left[\left\|\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_\theta\!\left(\sqrt{\bar{\alpha}_\tau}\,\mathbf{a}_{t:t+H} + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\varepsilon},\; \tau,\; \mathbf{c}_t\right)\right\|_2^2\right]
$$

在高维连续多峰控制、高频抖动抑制与训练稳定性方面，Diffusion Policy 明显优于 CVAE 与能量模型（IBC）。但其工程瓶颈在于闭环延迟：**标准 DDPM 的随机反向微分方程（SDE）传输路径曲率较大**，往往需要 $K_{\text{denoise}} = 100$ 步迭代才能收敛到低误差流形；即便切换为确定性 **DDIM** 跳步采样，当步数压缩到 $K_{\text{denoise}} = 15\text{–}20$ 步以下时，大步长数值截断误差仍会导致末端精细接触精度下滑。

---

## 6.3 Flow Matching（条件流匹配）：直线传输与 $K = 4\text{–}10$ 步低延迟闭环

2024–2026 年的多款主流 VLA——包括 **$\pi_0$ / $\pi_{0.5}$、GR00T N1 与 SmolVLA**——普遍将连续动作头升级为<a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过回归高斯噪声到真实动作块之间的直线最优传输速度场，仅需极少步数常微分方程积分即可高质量生成连续动作块的方法">条件流匹配（Conditional Flow Matching）</a>。其几何思路非常直接：既然去噪步数受限于路径曲率，便直接在标准高斯噪声 $\mathbf{a}^0 \sim \mathcal{N}(\mathbf{0}, I)$ 与真实动作块 $\mathbf{a}^1 = \mathbf{a}_{t:t+H}$ 之间构造**零曲率的直线插值传输路径**，训练动作专家直接回归恒定目标速度场 $\mathbf{u} = \mathbf{a}^1 - \mathbf{a}^0$：

$$
\mathbf{a}^\tau \;=\; (1 - \tau)\,\mathbf{a}^0 + \tau\,\mathbf{a}^1, \qquad
\mathcal{L}_{\text{FM}} \;=\; \mathbb{E}_{\tau \sim p(\tau),\,\mathbf{a}^0 \sim \mathcal{N}(\mathbf{0}, I)}\!\left[\left\|v_\theta\!\left(\mathbf{a}^\tau,\; \tau,\; \mathbf{c}_t\right) - (\mathbf{a}^1 - \mathbf{a}^0)\right\|_2^2\right]
$$

部署推理时，从随机高斯噪声 $\mathbf{a}^0$ 出发，沿学得的速度场执行 $K_{\text{denoise}}$ 步欧拉积分（$\Delta\tau = 1/K_{\text{denoise}}$）：

$$
\mathbf{a}^{\tau + \Delta\tau} \;=\; \mathbf{a}^\tau + \Delta\tau \cdot v_\theta\!\left(\mathbf{a}^\tau,\; \tau,\; \mathbf{c}_t\right), \qquad \tau = 0, \frac{1}{K_{\text{denoise}}}, \dots, \frac{K_{\text{denoise}}-1}{K_{\text{denoise}}}
$$

**两项关键实现细节**：① **非均匀时间采样**：在 $\tau \to 0$ 对应纯噪声、$\tau \to 1$ 对应真实动作的插值约定下，$\pi_0$ 采用偏置 $\mathrm{Beta}(1.0, 1.5)$（等价于反向约定 $s\,(1 - \mathrm{Beta}(1.5, 1.0))$）分布采样训练时间步 $\tau$，其密度函数 $\propto (1-\tau)^{0.5}$ 将更多训练样本倾斜到 $\tau \to 0$ 的高噪声区（决定宏观抓取方向与分支模式的关键窗口），实测有助于提升多峰分支选择的一致性；② **跨模态混合专家注意力（MoE Conditioning）**：在 $\pi_0$ 中，3B VLM 与 300M 动作专家共享层间自注意力，并采用**块状因果掩码**——VLM 视觉语言 Token 仅内部互见并一次性写入 KV Cache，动作块内的 $H$ 个带噪动作 Token 彼此双向可见并单向读取 VLM 的 KV Cache；而 GR00T N1 与 SmolVLA 则采用更轻量的 **DiT Cross-Attention**，让动作专家直接交叉查询 VLM 中间层或顶层特征，进一步降低推理显存带宽压力。

### 访存带宽分析：为何 10 步连续专家比 50 步自回归快 $35\times$

结合 [《LLM 推理工程》](/books/llm-inference/) 的<a class="term-ref" href="/books/embodied-vla/glossary#roofline" title="以算术强度（FLOPs/Byte）区分硬件计算受限区与显存带宽受限区的性能分析模型">Roofline 模型</a>可以直接定量解释这一差异（以 Jetson AGX Orin 64GB，显存带宽 $B_{\text{mem}} = 204.8\text{ GB/s}$、有效利用率 75% 即 $\approx 154\text{ GB/s}$ 为基准）：
- **第 5 章 3B 自回归 FAST 解码（50 步）**：每步需搬运 3B FP16 权重 $6.0\text{ GB}$（Batch=1 算术强度仅 $\approx 1\text{ FLOP/Byte}$，严重受限于访存带宽），50 步总搬运量达 $50 \times 6.0 = \mathbf{300\text{ GB}}$，理论耗时下限为 $300 / 154 \approx 1.95\text{ s}$（INT8 量化后约 1.0–1.4 s）。
- **本章 300M 连续 Flow Matching 动作专家（$K_{\text{denoise}} = 10$ 步，$H=50$ 并行）**：单步仅需搬运 0.6 GB FP16 专家权重与约 0.08 GB 共享 VLM KV Cache，合计 $0.68\text{ GB}$，且 $H = 50$ 个动作 Token 的并行矩阵乘将算术强度提高 $50\times$。10 步总权重搬运量仅 **$6.8\text{ GB}$**——理论耗时低至 **$40\text{ ms}$**，相比自回归方案节省了 **$97.7\%$ 的权重搬运量**。

### 采样器与引导强度（CFG）工程取舍

部署 Flow Matching 或 Diffusion 动作头时，还需留意两项细节：
1. **一阶欧拉（Euler）与二阶中点/Heun 积分**：由于 Flow Matching 速度场接近直线，实测在 $K_{\text{denoise}} = 10$ 步时一阶 Euler 与二阶 Heun 精度几乎无差异；只有在压缩到 $K_{\text{denoise}} = 3\text{–}4$ 步以追求低延迟时，改用二阶中点法或 Consistency 蒸馏才能避免圆弧拐角处的轻微切角失真。
2. **慎用无分类器引导（CFG）**：图像生成中常用的高 CFG（$w = 7.5$）在真机控制中风险较高——过大的引导权重会放大速度场幅值，导致末端加速度剧增和抖动；工程上通常关闭 CFG（$w = 1.0$，还可省去一半前向计算），或仅在多语言指令歧义较强的场景下使用温和的 $w \in [1.2, 1.5]$。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch06-diffusion-vs-flow-matching.svg" alt="Diffusion Policy 弯曲去噪轨迹与 Flow Matching 直线速度场传输及混合动作专家架构图" loading="lazy">
  <figcaption><span class="book-figure__label">图 6-1</span>左半部对比 Diffusion Policy 弯曲 SDE/ODE 采样路径（需 15–100 步）与 Flow Matching 直线最优传输路径（仅需 4–10 步欧拉积分）的截断误差差异；右半部展示 VLM 单次 Prefill 写入 KV Cache 后，300M 连续动作专家循环 <i>K</i><sub>denoise</sub> 步并行生成整块动作的系统拓扑。</figcaption>
</figure>

---

## 6.4 数值算例与交互实验：去噪步数 $K_{\text{denoise}}$ 的精度与延迟权衡

以 **3B VLM（2 路相机）+ 300M 动作专家（$H = 50, d_a = 14$）** 为统一基准（遵循第 18 章 Roofline 显存带宽与算力分析：Prefill 固定耗时 RTX 4090 为 20 ms、Jetson Thor 为 28 ms、Jetson AGX Orin 64GB 为 75 ms；单步 300M 专家耗时 4090 为 1.0 ms、Thor FP8/FP16 为 2.2 ms、Orin 64GB FP16 为 4.0 ms）：

| 连续生成范式 | 去噪步数 $K_{\text{denoise}}$ | 4090 总 $T_{\text{infer}}$ | Thor 总 $T_{\text{infer}}$ | Orin 64GB 总 $T_{\text{infer}}$ | 相对轨迹截断误差 | 多峰表达与工程定位 |
| --- | --- | --- | --- | --- | --- | --- |
| **ACT（CVAE）** | 1（单步并行） | **21 ms**（轻量骨干 $< 6\text{ ms}$） | **30 ms** | **79 ms** | 低（单任务） | 轻量低延迟，但开放多峰语义泛化较弱 |
| **Diffusion DDPM** | 100 | 120 ms | 248 ms | **475 ms** | 极低（基准 $1.0\times$） | 精度参考基线，但百步迭代难以满足端侧高频闭环 |
| **Diffusion DDIM** | 16 | 36 ms | 63 ms | 139 ms | $1.3\times$ | 经典折中方案，低于 10 步时末端易微颤 |
| **Flow Matching（$\pi_0$ 标准）** | **10** | **30 ms** | **50 ms** | **115 ms** | **$1.05\times$** | **当前工业默认**：直线积分高保真与低延迟兼顾 |
| **Flow Matching（少步 / 蒸馏）** | **4** | **24 ms** | **37 ms** | **91 ms** | $1.25\times$ | 配合第 18 章剪枝或蒸馏可进一步降至 18–66 ms |

可以通过下方交互实验直接调节去噪步数 $K_{\text{denoise}}$、动作块长度 $H$、VLM Prefill 耗时与端侧硬件档位（RTX 4090、Jetson AGX Orin 64GB、Jetson Thor），实时对比 Diffusion DDIM 与 Flow Matching 的数值截断误差、总推理延迟与可达闭环控制频率：

<VlaFlowDenoiseWidget />

### Flow Matching 动作专家训练与端侧采样核心骨架

```python
# 训练步：构造直线传输路径并回归常数速度场（VLM KV 仅前向一次）
def flow_matching_loss(vlm_kv, q_t, a_gt):               # a_gt: [B, H, d_a]
    eps = randn_like(a_gt)                               # a^0 ~ N(0, I)
    tau = sample_beta(1.0, 1.5, size=(B, 1, 1))          # 密度向 tau->0 高噪决策区倾斜
    a_tau = (1.0 - tau) * eps + tau * a_gt               # 直线最优传输插值
    v_pred = action_expert(a_tau, tau, q_t, kv_cache=vlm_kv)
    return mse_loss(v_pred, a_gt - eps)

# 端侧推理：冻结 VLM KV Cache，仅循环轻量 300M 专家 K 步
def sample_action_chunk(vlm_kv, q_t, H, d_a, K_denoise=10):
    a = randn(1, H, d_a)
    dt = 1.0 / K_denoise
    for step in range(K_denoise):
        tau = step * dt
        a = a + dt * action_expert(a, tau, q_t, kv_cache=vlm_kv)
    return a
```

::: tip 连续动作专家落地三项实用建议
① **先验噪声固定种子与平滑性**：在离线回放或真机 A/B 评测中，固定每步采样的初始噪声种子有助于区分算法退化与随机采样波动；在线运行时保持标准随机采样，以保留脱离局部死锁的能力。② **推理步数支持按阶段切换**：Flow Matching 训练完成后，无需重训即可在部署时动态调整 $K_{\text{denoise}} \in [4, 10]$（例如粗移阶段用 4 步提速，精密插装阶段切回 10 步保精度）。③ **VLM KV Cache 复用至关重要**：必须确保 $K_{\text{denoise}}$ 次去噪循环内**不重复计算 VLM 视觉与语言前缀**，否则 10 步去噪耗时将大幅增加约 $8\times$。
:::

::: warning 警惕动作专家微调时的“梯度倒灌损害 VLM 语义”
在 $\pi_0$ 等端到端混合架构中，动作专家随机初始化后在训练初期会产生较大的 Flow Matching 速度场梯度。如果直接端到端反向传播进预训练 VLM，几百步内就可能破坏 VLM 原有的开放物体语义能力（即“语言遗忘”）。工程上通常采用 **$\pi_{0.5}$ 的知识绝缘策略（阻断或大幅衰减动作头向 VLM 早期层的梯度）**，或采用第 14 章的两阶段 Warmup：先冻结 VLM 仅训练动作专家，再以小学习率联合微调。
:::

借助 Flow Matching，3B 模型在 RTX 4090 与 Jetson Thor 上已经接近 30–50 Hz 的闭环频率。但如果任务进一步复杂化——例如一台 35-DoF 人形机器人在杂乱厨房里一边理解包含十步的多目标家务指令，一边以 **200 Hz** 维持双臂协调与灵巧手指微调——单一同步频率的 VLA 依然难以胜任。下一章，我们分析打破语义规划与运动控制频率耦合的分层架构：快慢双系统（System 2 + System 1）。
