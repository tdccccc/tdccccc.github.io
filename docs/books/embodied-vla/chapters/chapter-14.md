# 第 14 章 面向真实场景的高效微调（SFT / LoRA / 动作归一化）

<p class="chapter-summary">系统拆解将通用 VLA 基座高效适配至目标产线与桌面工位的核心微调工程：对比 Full SFT、LoRA 与仅微调动作专家在显存、算力与泛化上的完整账本，用数值算例揭示 1%–99% 分位数归一化相对 Min-Max 与 Z-Score 的防毛刺机理，并锁定 OpenPI / SmolVLA 从训练到端侧推理的归一化与数据增强铁律。</p>

大规模预训练基座（如 OpenPI / $\pi_0$、$\pi_{0.5}$、OpenVLA、SmolVLA）具备强大的跨物体视觉理解与通用操作先验，但几乎无法开箱即用地直接接管一台全新的 Franka、UR5e 或双臂 SO-101 工位——每个现场的相机视角、机械臂连杆几何、夹爪行程、抓取精度公差乃至桌面材质都是独一无二的。如何只用 **50–300 条干净真机示范**，在单张 RTX 4090 或 1–8 张 H100 上用几小时微调出高成功率且不失泛化性的部署权重？大量工程复盘表明，**微调成败的一半取决于参数解冻策略与学习率，另一半竟藏在看似不起眼的“动作归一化（Action Normalization）”细节里**。

---

## 14.1 微调范式谱系与显存/算力/效果对比账本

针对主流 0.45B（SmolVLA）至 3.3B（$\pi_0$ / OpenPI）与 7B（OpenVLA）三档 VLA 基座，工业界常用的四种微调策略各有明确边界：

| 微调策略 | 可训练参数占比（以 3.3B $\pi_0$ 为基准） | 单卡显存需求（`bs=16`, BF16） | 推荐目标真机样本量 | 新物体/新指令泛化保留 | 典型收敛步数与耗时（单卡 H100） |
| --- | --- | --- | --- | --- | --- |
| **仅训 Action Expert + 状态投影** | ~9%（~300M） | **~18 GB**（RTX 4090 可跑） | 30–100 条（同场景快速适配） | 极高（VLM 完全冻结） | 5k–10k steps（~35 分钟） |
| **VLM LoRA（`r=16–32`）+ 全参 Action Expert** | ~10.5%（~350M） | **~24 GB**（单卡 4090 / A100） | **50–500 条（最稳性价比方案）** | 高（兼顾视角适应与语义防遗忘） | 10k–20k steps（~1.2 小时） |
| **全参微调（Full SFT，冻结 Vision）** | ~88%（~2.9B） | ~48 GB（单卡 H100 / 8×H100） | 500–5,000 条（跨构型或复杂双臂） | 中（需混入 10% 图文或早停防遗忘） | 20k–40k steps（单卡 3.5 小时 / 8 卡 30 分钟） |
| **全量解冻（含 Vision Encoder）** | 100%（3.3B） | ~62 GB（需多卡 FSDP） | $> 2{,}000$ 条且含全新传感器域（如红外/特殊工业视角） | 低（极易过拟合当日桌面纹理） | 30k–50k steps（8×H100 约 45 分钟） |

### 工程选型经验法则

- **数据量 $< 150$ 条且本体与预训练相近**（如标准桌面单臂/双臂抓取）：优先用 **SmolVLA（450M 全参，单卡 4090 仅占 14 GB 显存、40 分钟收工）** 或 **OpenPI $\pi_0$ + VLM LoRA (`r=16`, 目标层 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`) + 全参 Action Expert**。
- **跨新本体自由度（如从单臂 7-DoF 迁至双臂 12-DoF SO-101、14-DoF ALOHA 或带升降腰部双臂）**：必须允许状态投影层、动作专家全参更新，并至少给 VLM 中高层加 `LoRA r=32` 以便吸收新的双腕部视角空间关系；全参 SFT 时应将 VLM 学习率压至动作专家的 `1/5–1/10`。

---

## 14.2 动作归一化第一性原理：为何 1%–99% 分位数归一化是必选项

无论是离散分词（<a class="term-ref" href="/books/embodied-vla/glossary#action_tokenization" title="将连续多维机器人动作序列离散化为词表 Token 以便自回归 VLA 模型建模的编码过程">Action Tokenization</a> / <a class="term-ref" href="/books/embodied-vla/glossary#fast_tokenizer" title="结合离散余弦变换与 BPE 压缩高频连续动作块的频域分词方法">FAST</a>）还是连续去噪（<a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="将机器人动作块生成建模为条件去噪扩散过程，擅长拟合人类示范中的多峰连续动作分布的策略架构">Diffusion</a> / <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过学习从噪声分布到目标动作分布的直线条件速度场，用极少积分步数生成高平滑连续动作块的生成建模方法">Flow Matching</a>），神经网络都要求各动作维度落入均衡的 $[-1, 1]$ 或标准正态量程内——因为末端平移增量 $\Delta x \in [-0.02, 0.02]\text{ m}$ 与夹爪开度 $g \in [0, 1]$ 或关节角 $q \in [-\pi, \pi]\text{ rad}$ 在物理单位上相差两个数量级。

但在真实机器人数据上，最常见的两种教科书方法都会在微调时埋下致命暗雷，必须采用 **<a class="term-ref" href="/books/embodied-vla/glossary#quantile_norm" title="使用 1% 与 99% 分位数替代极值对连续动作各维归一化，避免单点传感器毛刺压缩有效动作量程的标准化方法">1%–99% 分位数归一化（Quantile Normalization）</a>**（实现见 [参考代码箱 `QuantileActionNormalizer`](/books/embodied-vla/toolkit/reference-code)）：

$$
\tilde{a}_{t, j} \;=\; \operatorname{clip}\!\left(\,2 \cdot \frac{a_{t, j} - q_{0.01, j}}{q_{0.99, j} - q_{0.01, j} + \epsilon} - 1,\; -1,\; 1\,\right), \qquad
\hat{a}_{t, j} \;=\; q_{0.01, j} + \frac{\tilde{a}_{t, j} + 1}{2}\,(q_{0.99, j} - q_{0.01, j})
$$

### 数值算例：一颗传感器毛刺如何用 Min-Max 毁掉整套微调精度

设某 7-DoF Franka 机械臂在 50 Hz 下采集了 100 条轨迹（共 120,000 帧），末端 $\Delta x$ 的 99% 正常步进分布在 $[-0.008, +0.008]\text{ m}$ 之间，但数据中漏洗了一颗 CAN 总线瞬时跳变毛刺 $+0.160\text{ m}$：

| 归一化方法 | 归一化映射区间参数 | 正常动作区间 $[-0.008, +0.008]\text{ m}$ 映射后的范围 | 8-bit 256 桶离散有效分辨率 / 连续头有效信噪比 | 工程后果 |
| --- | --- | --- | --- | --- |
| **朴素 Min-Max** | $\min=-0.008,\;\max=+0.160$ | $[-1.000,\; -0.810]$（**仅占全量程的 9.5%！**） | 256 桶中只剩 **24 个桶**表达真实动作，步长退化至 $0.66\text{ mm}$；Flow 噪声方差比信号大 10× | 夹爪出现严重阶梯抖动，微调收敛极慢且抓不准薄物体 |
| **Z-Score（均值-方差）** | $\mu \approx 0,\;\sigma$ 受多峰与极值拉宽 | 正常段被压缩，且夹爪二值开关（0/1）呈强双峰非高斯分布 | 极值样本产生超大梯度冲击动作头，易触发 NaN | 适合近似高斯关节角，但对二值夹爪与长尾力控维度不稳 |
| **1%–99% 分位数归一化** | $q_{0.01}=-0.0078,\;q_{0.99}=+0.0079$ | **$[-1.000,\; +1.000]$（占满 100% 有效动态范围！）** | 完整利用 256 桶（分辨率 $0.06\text{ mm}$）或全幅 $[-1, 1]$ 连续速度场 | **抗单点毛刺 + 精度提升 10×**，OpenVLA / OpenPI 默认标准 |

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch14-sft-lora-normalization.svg" alt="VLA 高效微调参数解冻谱系与 1%-99% 分位数归一化防毛刺对比及 train-deploy norm_stats 锁死机制" loading="lazy">
  <figcaption><span class="book-figure__label">图 14-1</span>面向真实场景的 VLA 微调双核心：上半部对比 Action-Expert-Only、VLM LoRA 与 Full SFT 在显存、泛化与样本量上的适用边界；下半部直观展示一颗传感器离群毛刺如何在 Min-Max 下将有效动作量程压缩十倍，而 1%–99% 分位数归一化将动态范围完整展开，并通过不可变 `norm_stats.json` 哈希校验锁死训练与 Jetson 端侧反归一化一致性。</figcaption>
</figure>

---

## 14.3 动作表示选择、视觉数据增强与防过拟合配方

同样是 100 条微调轨迹，能否在光照变化与物体平移 5 cm 后依然稳健抓取，高度依赖以下三项落地配方（以 OpenPI / SmolVLA 微调为例）：

1. **<a class="term-ref" href="/books/embodied-vla/glossary#delta_action" title="以当前状态为参考预测相对位移增量而非全局绝对坐标的动作参数化方式，有助于提升跨位姿空间平移不变性">相对增量动作（Delta Action）</a> vs 绝对关节目标**：
   - 对于**相对动作块** $\Delta \mathbf{q}_{t+k} = \mathbf{a}_{t+k} - \mathbf{q}_t$（注意是对**块起始本体态 $\mathbf{q}_t$** 求差，而非步间逐帧差分 $\mathbf{a}_{t+k} - \mathbf{a}_{t+k-1}$！），既获得了跨工位平移不变性，又避免了步间误差连加漂移；且夹爪维度**严禁做相对差分**，必须保持绝对开闭值（`0 = 闭合, 1 = 张开`），否则微小误差累积会导致夹爪在半空莫名松开物体。
   - 若预测末端位姿旋转，统一采用第 2 章的 <a class="term-ref" href="/books/embodied-vla/glossary#rot6d" title="用旋转矩阵前两列构成的六维向量表示三维姿态，消除欧拉角万向节死锁与四元数双倍覆盖不连续问题">6D 连续旋转（Rot6D）</a>，绝不使用欧拉角（$\pm \pi$ 跳变会直接把归一化分位数撕裂）。
2. **面向真机的视觉增强与本体噪声注入**：
   - **允许的增强**：轻度亮度/对比度/色温抖动（ColorJitter $\pm 20\%$）、小幅随机裁剪缩放（RandomResizedCrop `scale=(0.90, 1.0)`）与随机高斯模糊。
   - **绝对禁止的增强**：**严禁对包含左右语义或固定手眼关系的画面做水平翻转（RandomHorizontalFlip）**！把“拿左侧红杯子”的图片翻转却不翻转动作标签，会直接把机械臂训成反向撞击。
   - **本体状态微噪声注入（Proprio Dropout / Noise）**：在训练输入 $\mathbf{q}_t$ 上叠加 $\mathcal{N}(0, 0.005^2)$ 的微小高斯扰动或以 10% 概率丢弃状态 token，强迫模型真正“看图操作”而不是偷懒背诵“当前关节角 → 下一关节角”的开环轨迹（彻底根治闭眼盲走的惰性复制问题）。

```yaml
# sft_openpi_lora_so101.yaml — 单卡 H100/4090 微调 150 条 SO-101 双臂数据推荐配方
model:
  base_checkpoint: "openpi/pi0_base"
  vlm_finetune: "lora"               # r=16, alpha=32, dropout=0.05
  action_expert_finetune: "full"     # 全参微调 300M Flow Matching 动作专家
  action_chunk_horizon: 50           # 50 Hz 下覆盖 1.0 s 未来动作块
normalization:
  mode: "quantile_01_99"             # 1%-99% 分位数归一化，夹爪维保持绝对值 [0, 1]
  delta_reference: "chunk_start_q_t" # SO-101 双臂 12-DoF：10 维臂部关节相对 q_t 求差，2 维夹爪绝对值
  export_artifact: "norm_stats.json" # 与模型权重绑定 SHA-256 哈希，推理端强制校验
training:
  steps: 15000
  batch_size: 32
  lr: {lora_vlm: 2.0e-5, action_expert: 1.0e-4}
  ema_decay: 0.995
  proprio_noise_std: 0.005           # 防止本体开环背诵，强迫依赖视觉闭环
  image_aug: ["color_jitter_0.2", "random_crop_0.92"]  # 严禁水平翻转！
```

---

## 14.4 小样本微调常见退化诊断卡

当微调后的权重第一次上机表现不佳，先不要急着推翻架构或加倍堆数据——对照下表用 10 分钟定位是归一化、过拟合还是表示层问题（更系统的全栈排障二分法见 [第 22 章](/books/embodied-vla/chapters/chapter-22)）：

| 上机异常现象 | 首选排查根因 | 立即可验证的修复手段 |
| --- | --- | --- |
| **动作幅度整体缩小或暴冲限位** | `norm_stats.json` 错配，或 Min-Max 遭毛刺压缩 | 校验端侧统计文件 SHA-256，全面切换 1%–99% 分位数归一化 |
| **把物体移开 5 cm，机械臂仍抓原空位** | 本体开环背诵（Proprio Shortcut），模型根本没看图 | 提高 `proprio_noise_std` 至 `0.01` 或施加 15% 本体状态 Dropout |
| **换个光照色温或桌面杂物即僵直** | 误解冻 Vision Encoder 且微调步数过多导致过拟合 | 冻结 Vision 骨干、开启 `ColorJitter` 并回退至较早 EMA 检查点 |
| **夹爪半空缓慢滑开或抓紧瞬间反弹** | 夹爪误用了相对增量表示，或动作标签错用实测角 $\mathbf{q}_{t+1}^{\text{meas}}$ | 夹爪切回绝对开度 `[0, 1]`，重新对齐目标指令 $\mathbf{q}_t^{\text{cmd}}$ 标签 |

::: warning 真机部署现场排第一的“低级致命事故”：`norm_stats.json` 版本错配
无数团队经历过同一场噩梦：微调完 V2 模型，把 `.safetensors` 权重拷到 `Jetson AGX Orin 64GB` 上，却忘了同步覆盖上次 V1 任务留下的 `norm_stats.json`（或者误把预训练 OXE 的统计量拿来做新工位的反归一化）。结果策略一启动，反归一化把 $[-1, 1]$ 映射到了错误三倍的物理角速度，机械臂瞬间全速甩向限位！工程上必须把 `norm_stats.json` 直接内嵌进权重元数据头（或在加载器中做强 SHA-256 指纹校验），并在首次上机前强制空载干跑（Dry-Run）核对输出动作范围。
:::

::: tip 工程落地检查点
小样本微调（50–200 条）最容易“过拟合验证 Loss 还在降、真机成功率已经拐头向下”：务必每隔 3,000 steps 保存一个 EMA 检查点，并用至少 3 个不同光照/扰动位姿做真机或仿真闭环实测选优，绝不盲信单条离线 MSE 最低的最后一步权重。
:::

即使把 SFT、LoRA 与分位数归一化调到了极致，纯监督模仿学习（Behavioral Cloning）依然逃不过两道根本天花板：一是策略的动作速度与操作精度永远不可能超越人类遥操作员的示范水平；二是遇到示范中没见过的接触滑移或边缘偏差时，模型缺乏“从试错后果中自我纠正”的奖励梯度。如何借助离线强化学习、真机在线微调（HIL-SERL）与面向 VLA 的 GRPO/DPO 后训练，让机械臂真正突破人类示范上限？下一章将深入具身强化学习实战。
