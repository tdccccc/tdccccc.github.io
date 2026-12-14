# 第 6 章 连续动作专家：ACT、Diffusion Policy 与 Flow Matching

<p class="chapter-summary">系统推演连续动作生成三代核心范式：从单步推理的 ACT（CVAE 动作分块）、基于分数匹配与弯曲去噪轨迹的 Diffusion Policy（DDPM/DDIM），一路演进至 π₀、GR00T N1 与 SmolVLA 共同采纳的直线条件流匹配（Flow Matching）与混合动作专家架构，并附端侧去噪步数—延迟—误差交互实验。</p>

上一章的延迟账算得很残酷：即便用 FAST 把 700 维高频动作块压到 50 个 Token，3B VLM 逐字自回归解码在 Jetson AGX Orin 64GB 上依然要花掉 1.5 秒。破局的关键在于**计算与语义解耦**：让 3B 级 VLM 大脑对当前多视角图像与语言指令**只执行一次 Prefill**，将生成的 Key-Value 缓存或特征张量冻结在显存中；再由一个仅 **80M–300M 参数的轻量级连续动作专家（Action Expert）**，在短短 $K_{\text{denoise}} = 4\text{–}10$ 步内**并行吐出整个连续动作块 $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times d_a}$**。本章逐层拆解 ACT、Diffusion Policy 与 Flow Matching 的数学本质与工程权衡。

---

## 6.1 ACT（CVAE 动作分块）：一步并行生成的轻骑兵

Zhao 等人（2023）伴随 ALOHA 双臂平台提出的 **ACT（Action Chunking with Transformers）**，率先用**条件变分自编码器（CVAE）**把双臂 14-DoF 精细操作拉入实用门槛。训练时，ACT 用一个 Transformer 编码器将当前本体状态 $\mathbf{q}_t$ 与真实未来动作块 $\mathbf{a}_{t:t+H}$ 压缩为低维高斯风格隐变量 $\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{a}_{t:t+H}, \mathbf{q}_t)$，用以吸收人类演示中的多峰意图（例如“本次演示偏左绕过”）；解码器则以多视角视觉特征、$\mathbf{q}_t$ 与 $\mathbf{z}$ 为条件，通过 $H$ 个可学习查询向量（DETR 风格）**单步并行输出**整段动作块：

$$
\mathcal{L}_{\text{ACT}} \;=\; \left\|\hat{\mathbf{a}}_{t:t+H} - \mathbf{a}_{t:t+H}\right\|_1 \;+\; \beta\, D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{a}_{t:t+H}, \mathbf{q}_t) \,\|\, \mathcal{N}(\mathbf{0}, I)\right)
$$

部署推理时丢弃编码器，直接令 $\mathbf{z} = \mathbf{0}$ 即可在单次前向（$K=1$，RTX 4090 上不足 5 ms）完成全块预测。但 ACT 的理论天花板同样明显：单峰高斯先验 $\mathcal{N}(\mathbf{0}, I)$ 叠加 L1 重建损失，在单任务 50–100 条演示下表现惊艳，可一旦面对**开放世界、多操作策略高度交错的大规模多任务数据**，固定令 $\mathbf{z}=\mathbf{0}$ 仍容易退化回温和的“次优平均轨迹”。

---

## 6.2 Diffusion Policy：分数匹配与弯曲去噪轨迹

Chi 等人（2023）引入的<a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="将机器人动作块生成建模为条件去噪扩散过程，从高斯噪声迭代去噪采样以精准刻画多峰连续动作分布的策略架构">扩散策略（Diffusion Policy）</a>彻底解放了多峰连续分布的表达力。它不直接回归动作，而是学习动作条件分布的对数密度梯度（分数函数），在训练期向真实动作块 $\mathbf{a}^0 = \mathbf{a}_{t:t+H}$ 注入不同强度的噪声 $\mathbf{a}^\tau = \sqrt{\bar{\alpha}_\tau}\,\mathbf{a}^0 + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\varepsilon}$，训练去噪网络 $\boldsymbol{\varepsilon}_\theta$（1D 时序 U-Net 或 DiT）预测噪声：

$$
\mathcal{L}_{\text{diff}} \;=\; \mathbb{E}_{\tau,\, \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, I)}\!\left[\left\|\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_\theta\!\left(\sqrt{\bar{\alpha}_\tau}\,\mathbf{a}_{t:t+H} + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\varepsilon},\; \tau,\; \mathbf{c}_t\right)\right\|_2^2\right]
$$

Diffusion Policy 在高维连续多峰控制、高频抖动抑制与训练稳定性上完胜 CVAE 与能量模型（IBC）。然而它的工程痛点直指闭环延迟：**标准 DDPM 的随机反向微分方程（SDE）传输路径高度弯曲**，往往需要 $K_{\text{denoise}} = 100$ 步迭代才能收敛到低误差流形；即便切换为确定性 **DDIM** 跳步采样，压缩到 $K_{\text{denoise}} = 15\text{–}20$ 步以下时，大步长数值截断误差仍会导致末端精细接触精度明显下滑。

---

## 6.3 Flow Matching（条件流匹配）：直线传输与 $K = 4\text{–}10$ 步高速闭环

2024–2026 年的新一代旗舰 VLA——包括 **$\pi_0$ / $\pi_{0.5}$、GR00T N1 与 SmolVLA**——不约而同地将连续动作头统一升级为<a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过回归高斯噪声到真实动作块之间的直线最优传输速度场，仅需极少步数常微分方程积分即可高质量生成连续动作块的方法">条件流匹配（Conditional Flow Matching）</a>。其几何直觉极为优雅：既然去噪步数受限于路径曲率，那就直接在标准高斯噪声 $\mathbf{a}^0 \sim \mathcal{N}(\mathbf{0}, I)$ 与真实动作块 $\mathbf{a}^1 = \mathbf{a}_{t:t+H}$ 之间构造**零曲率的直线插值传输路径**，训练动作专家直接回归恒定目标速度场 $\mathbf{u} = \mathbf{a}^1 - \mathbf{a}^0$：

$$
\mathbf{a}^\tau \;=\; (1 - \tau)\,\mathbf{a}^0 + \tau\,\mathbf{a}^1, \qquad
\mathcal{L}_{\text{FM}} \;=\; \mathbb{E}_{\tau \sim p(\tau),\,\mathbf{a}^0 \sim \mathcal{N}(\mathbf{0}, I)}\!\left[\left\|v_\theta\!\left(\mathbf{a}^\tau,\; \tau,\; \mathbf{c}_t\right) - (\mathbf{a}^1 - \mathbf{a}^0)\right\|_2^2\right]
$$

部署推理时，从随机高斯噪声 $\mathbf{a}^0$ 出发，只需沿学习到的速度场执行 $K_{\text{denoise}}$ 步极简欧拉积分（$\Delta\tau = 1/K_{\text{denoise}}$）：

$$
\mathbf{a}^{\tau + \Delta\tau} \;=\; \mathbf{a}^\tau + \Delta\tau \cdot v_\theta\!\left(\mathbf{a}^\tau,\; \tau,\; \mathbf{c}_t\right), \qquad \tau = 0, \frac{1}{K_{\text{denoise}}}, \dots, \frac{K_{\text{denoise}}-1}{K_{\text{denoise}}}
$$

**两项关键工业细节**：① **非均匀时间采样**：在 $\tau \to 0$ 对应纯噪声、$\tau \to 1$ 对应真实动作的插值约定下，$\pi_0$ 采用偏置 $\mathrm{Beta}(1.0, 1.5)$（等价于反向约定 $s\,(1 - \mathrm{Beta}(1.5, 1.0))$）分布采样训练时间步 $\tau$，其密度函数 $\propto (1-\tau)^{0.5}$ 将更多算力倾斜到 $\tau \to 0$ 的高噪声区（决定宏观抓取方向与分支模式的关键窗口），实测显著提升多峰分支决断力；② **跨模态混合专家注意力（MoE Conditioning）**：在 $\pi_0$ 中，3B VLM 与 300M 动作专家共享层间自注意力，采用**块状因果掩码**——VLM 视觉语言 Token 仅内部互见并一次性写入 KV Cache，动作块内的 $H$ 个带噪动作 Token 彼此双向可见并单向读取 VLM 的 KV Cache；而 GR00T N1 与 SmolVLA 则采用更轻量的 **DiT Cross-Attention**，让动作专家直接交叉查询 VLM 中间层或顶层特征，进一步压缩推理显存带宽。

### 访存带宽硬核拆账：为何 10 步连续专家比 50 步自回归快 $35\times$？

从 [《LLM 推理工程》](/books/llm-inference/) 的<a class="term-ref" href="/books/embodied-vla/glossary#roofline" title="以算术强度（FLOPs/Byte）区分硬件计算受限区与显存带宽受限区的性能分析模型">Roofline 模型</a>一眼就能算清这笔硬件账（以 Jetson AGX Orin 64GB，显存带宽 $B_{\text{mem}} = 204.8\text{ GB/s}$、有效利用率 75% 即 $\approx 154\text{ GB/s}$ 为基准）：
- **第 5 章 3B 自回归 FAST 解码（50 步）**：每步搬运 3B FP16 权重 $6.0\text{ GB}$（Batch=1 算术强度仅 $\approx 1\text{ FLOP/Byte}$，严重访存受限），50 步总搬运量高达 $50 \times 6.0 = \mathbf{300\text{ GB}}$，理论耗时下限 $300 / 154 \approx 1.95\text{ s}$（INT8 量化后约 1.0–1.4 s）。
- **本章 300M 连续 Flow Matching 动作专家（$K_{\text{denoise}} = 10$ 步，$H=50$ 并行）**：单步只需搬运 0.6 GB FP16 专家权重 + 约 0.08 GB 共享 VLM KV Cache = $0.68\text{ GB}$，且 $H = 50$ 个动作 Token 并行矩阵乘将算术强度直接拉高 $50\times$！10 步总权重搬运量仅 **$6.8\text{ GB}$**——理论耗时低至 **$40\text{ ms}$**，比自回归方案整整省下 **$97.7\%$ 的无效权重搬运**！

### 采样器与引导强度（CFG）工程取舍

部署 Flow Matching / Diffusion 动作头时，还需留意两项微调细节：
1. **一阶欧拉（Euler）vs 二阶中点/Heun 积分**：由于 Flow Matching 速度场接近直线，实测在 $K_{\text{denoise}} = 10$ 步时简单 Euler 与二阶 Heun 精度几乎无差；只有压到 $K_{\text{denoise}} = 3\text{–}4$ 步极限提速时，改用二阶中点法或 Consistency 蒸馏才能避免圆弧拐角处的轻微切角失真。
2. **无分类器引导（CFG）慎用**：图像生成里常用的高 CFG（$w = 7.5$）在真机控制里极其危险——过大的引导权重会放大速度场幅值、导致末端加速度剧增抖动；工业界一般关闭 CFG（$w = 1.0$，省去一半前向算力），或仅在强多语言指令歧义场景下使用温和的 $w \in [1.2, 1.5]$。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch06-diffusion-vs-flow-matching.svg" alt="Diffusion Policy 弯曲去噪轨迹与 Flow Matching 直线速度场传输及混合动作专家架构图" loading="lazy">
  <figcaption><span class="book-figure__label">图 6-1</span>左半部直观对比 Diffusion Policy 弯曲 SDE/ODE 采样路径（需 15–100 步）与 Flow Matching 直线最优传输路径（仅需 4–10 步欧拉积分）的截断误差差异；右半部展示 VLM 单次 Prefill 写入 KV Cache 后，300M 连续动作专家循环 <i>K</i><sub>denoise</sub> 步并行吐出整块动作的系统拓扑。</figcaption>
</figure>

---

## 6.4 数值算例与交互实验：去噪步数 $K_{\text{denoise}}$ 的精度—延迟账本

以 **3B VLM（2 路相机）+ 300M 动作专家（$H = 50, d_a = 14$）** 为统一基准（遵循第 18 章 Roofline 显存带宽与算力规律：Prefill 固定耗时 RTX 4090 为 20 ms、Jetson Thor 为 28 ms、Jetson AGX Orin 64GB 为 75 ms；单步 300M 专家耗时 4090 为 1.0 ms、Thor FP8/FP16 为 2.2 ms、Orin 64GB FP16 为 4.0 ms）：

| 连续生成范式 | 去噪步数 $K_{\text{denoise}}$ | 4090 总 $T_{\text{infer}}$ | Thor 总 $T_{\text{infer}}$ | Orin 64GB 总 $T_{\text{infer}}$ | 相对轨迹截断误差 | 多峰表达与工程定位 |
| --- | --- | --- | --- | --- | --- | --- |
| **ACT（CVAE）** | 1（单步并行） | **21 ms**（轻量骨干 $< 6\text{ ms}$） | **30 ms** | **79 ms** | 低（单任务） | 极速轻量，但开放多峰语义泛化较弱 |
| **Diffusion DDPM** | 100 | 120 ms | 248 ms | **475 ms** | 极低（基准 $1.0\times$） | 精度标杆，但百步迭代严重拖垮端侧闭环 |
| **Diffusion DDIM** | 16 | 36 ms | 63 ms | 139 ms | $1.3\times$ | 经典折中方案，低于 10 步时末端易微颤 |
| **Flow Matching（$\pi_0$ 标准）** | **10** | **30 ms** | **50 ms** | **115 ms** | **$1.05\times$** | **当前工业默认**：直线积分高保真 + 低延迟 |
| **Flow Matching（极速 / 蒸馏）** | **4** | **24 ms** | **37 ms** | **91 ms** | $1.25\times$ | 配合第 18 章剪枝/蒸馏可进一步压至 18–66 ms |

你可以通过下方交互实验直接调节去噪步数 $K_{\text{denoise}}$、动作块长度 $H$、VLM Prefill 耗时与端侧硬件档位（RTX 4090 / Jetson AGX Orin 64GB / Jetson Thor），实时对比 Diffusion DDIM 与 Flow Matching 的数值截断误差、总推理延迟与可达闭环控制频率：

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

::: tip 连续动作专家落地三项实战诀窍
① **先验噪声固定种子与平滑性**：在需要复现排查的离线回放或真机 A/B 评测中，固定每步采样的初始噪声分布有助于隔离算法退化与随机采样波动；在线运行时保持标准随机采样以保留逃离局部死锁的探索力。② **推理步数支持热切换**：Flow Matching 训练完成后，无需重训即可在部署时动态调整 $K_{\text{denoise}} \in [4, 10]$（例如粗移阶段用 4 步提速，精密插装阶段切回 10 步保精度）。③ **VLM KV Cache 复用是生死线**：必须确保 $K_{\text{denoise}}$ 次循环内**绝不重复计算 VLM 视觉与语言前缀**，否则 10 步去噪耗时将直接暴涨 $8\times$！
:::

::: warning 警惕动作专家微调时的“梯度倒灌摧毁 VLM 语义”
在 $\pi_0$ 等端到端混合架构中，动作专家随机初始化后在训练初期会产生极大的 Flow Matching 速度场梯度。如果直接端到端反向传播进预训练 VLM，短短几百步就会把 VLM 原本精准的开放物体语义冲毁（即“语言失忆”）。工程标准做法是采用 **$\pi_{0.5}$ 知识绝缘（阻断或大幅衰减动作头向 VLM 早期层的梯度）**，或采用第 14 章的两阶段 Warmup：先冻结 VLM 只训动作专家，再小学习率联合微调。
:::

现在，单台 3B 模型靠着 Flow Matching 已经在 RTX 4090 与 Jetson Thor 上逼近了 30–50 Hz 的闭环能力。但如果我们把视野拉向更复杂的现实任务——比如一台 35-DoF 人形机器人在杂乱厨房里一边听懂长达十步的多目标家务指令、一边以 **200 Hz** 保持双臂平衡与灵巧手指触觉微调——单一同步频率的 VLA 还是会瞬间力不从心。下一章，我们将拆解打破语义与反射频率耦合的终极形态：快慢双系统（System 2 + System 1）。
