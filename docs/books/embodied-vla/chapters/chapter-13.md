# 第 13 章 大规模 VLA 预训练与图文协同训练（Co-Training）配方

<p class="chapter-summary">系统介绍大规模跨本体 VLA 预训练的核心工程配方：推导异构数据集的温度平滑重加权、解析图文协同训练（Co-Training）防止 VLM 语义灾难性遗忘的推荐配比区间、设计“动作专家预热 → 全量联合训练”两阶段课程，并给出 8×H100 显存占用与多视角视频解码 I/O 完整估算。</p>

当团队手握几十万条跨本体 LeRobot 轨迹（如 OXE、DROID、自采 ALOHA/Franka 轨迹以及第 11–12 章的仿真与潜动作数据），准备基于 PaliGemma / Qwen2.5-VL 等开源 VLM 骨干启动大规模预训练时，最常遭遇的往往不是 Loss 不降，而是两个突出的工程问题：**第一，机械臂动作 Loss 下降良好，但只要把指令从“拿起红苹果”换成训练集中未见过的“把那个水果递给我”，模型就会在真机上停滞不动——VLM 原本具备的语言泛化与视觉定位能力因动作梯度更新而严重退化。第二，`8×H100` 集群的 GPU 利用率只有 28%，大部分时间都在等待 CPU 解码 MP4 视频帧。**本章系统介绍大规模 VLA 预训练的数据配比、图文协同训练机制以及分布式显存与 I/O 估算。

---

## 13.1 跨本体数据集混配：温度重加权与“大库淹没”治理

开源与自采的跨本体数据集规模高度不均衡：单个大型桌面抓取子集可能有 20 万条轨迹，而稀缺的高难度双臂精细插拔或自采目标本体可能只有 3,000 条。如果按原始帧数均匀采样，小规模灵巧任务的梯度会被简单单臂抓取数据淹没；如果强制均等采样，小数据集又会在 1 个 Epoch 内被重复采样 60 轮，引发严重的过拟合与机械记忆（参见 [《LLM 与 Agent 数据工程》第 1 章 Data-Constrained Scaling](/books/llm-data/chapters/chapter-01)）。

现代大规模 VLA 预训练（如 Octo、OpenVLA、$\pi_0$ / $\pi_{0.5}$）普遍采用**两级配比公式**：先按本体与任务家族人工划定大类权重，子集内部用温度系数 $\alpha \in (0, 1]$ 对有效轨迹帧数 $N_i$ 做幂律平滑（典型值 $\alpha \approx 0.4\text{–}0.5$，并对单子集设定最大重复轮数上限 $E_{\max} \le 6$）：

$$
p_i \;=\; \frac{w_{\text{group}(i)} \cdot N_i^{\alpha}}{\sum_{j} w_{\text{group}(j)} \cdot N_j^{\alpha}}, \qquad
E_i \;=\; \frac{p_i \cdot B_{\text{total}}}{N_i} \;\le\; E_{\max}
$$

此外，面向 <a class="term-ref" href="/books/embodied-vla/glossary#cross_embodiment" title="同一 VLA 模型通过统一视觉表征、动作维度对齐与本体条件提示，跨不同自由度与构型机器人迁移执行的能力">跨本体（Cross-Embodiment）</a> 联合预训练，必须保证每个样本显式携带统一补齐后的动作掩码 $\mathbf{m}_{\text{act}} \in \{0, 1\}^{d_{\max}}$（例如统一将动作向量 padding 到 $d_{\max} = 32$ 维，单臂 7-DoF 仅对前 7 维计算 Loss，双臂 14-DoF 对前 14 维计算 Loss），避免无效补零维度向网络注入虚假的趋零收缩梯度。

---

## 13.2 图文协同训练（Co-Training）：保持 VLM 语义泛化能力

为什么单纯用机器人轨迹继续训练 VLM 会较快削弱通用视觉语言能力？原因在于**机器人数据的语言分布非常单一**——几十万条轨迹往往只围绕几百条短模板指令（`"pick up the cup"`, `"place on plate"`）反复出现，视觉背景也局限于机械臂与桌面。持续反向传播的高幅值动作 Loss 会大幅改写 VLM 浅层与中层交叉注意力权重，导致 <a class="term-ref" href="/books/embodied-vla/glossary#visual_grounding" title="将自然语言指代短语与三维/二维图像中的具体目标物体或操作区域精确对应的感知对齐能力">视觉定位（Visual Grounding）</a> 与开放词汇推理明显退化（Catastrophic Forgetting）。

RT-2、$\pi_{0.5}$ 与 GR00T N1 等代表性工作验证了一种有效方案——**<a class="term-ref" href="/books/embodied-vla/glossary#co_training" title="在 VLA 训练中按一定比例混入通用 VLM 图文问答与定位数据，防止语言与视觉语义泛化退化的联合训练方法">图文协同训练（Co-Training）</a>**：在每一个训练 Batch 中，按固定比例混入三类非机器人多模态数据：
1. **指代检测与空间定位（Referring Expression / Bounding Box / Pointing，如 PixMo-Points、RefCOCO）**：直接强化“哪个物体在哪里、相对左右前后关系”的几何锚定，与机器人抓取目标定位的正迁移效果最强。
2. **通用视觉问答与常识描述（VQA / Captioning，如 Cambrian / LLaVA-OneVision 精选子集）**：维持开放词汇概念（“找出能盛水的容器”、“把更重的放底层”）的零样本迁移能力。
3. **具身子任务规划与思维链（Embodied Subtask VQA）**：给定当前场景图与长程指令，监督模型输出自然语言子步骤（如 `"Step 1: open top drawer; Step 2: pick spoon"`），为第 7 章的 <a class="term-ref" href="/books/embodied-vla/glossary#dual_system" title="将慢速高层视觉-语言规划（System 2）与快速低层高频动作控制（System 1）解耦协同的分层 VLA 架构">快慢双系统</a> 与高层指令分解建立共享表征。

| 协同训练配比（机器人轨迹 : 通用图文/定位） | 训练集内动作任务成功率 | 开放词汇新物体泛化率 | 复杂指令推理遵循率 | 工程结论 |
| --- | --- | --- | --- | --- |
| **100% : 0%（纯机器人训练）** | 84% | 31%（严重遗忘） | 22% | 仅适合封闭单一产线工位，丧失通用 VLA 优势 |
| **85% : 15%（轻度协同）** | **86%** | 64% | 58% | 性价比较高，适合算力有限的 `8×H100` 团队 |
| **70% : 30%（常用推荐区间）** | 85% | **79%** | **76%** | **推荐主干配方**：动作精度基本无损，开放泛化收益最大 |
| **40% : 60%（图文过重）** | 73%（动作欠拟合） | 81% | 80% | 机器人有效吞吐缩水过半，动作精细度明显下降 |

---

## 13.3 两阶段预训练课程、梯度隔离与混合损失

对于采用“VLM 主干 + 连续 <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过学习从噪声分布到目标动作分布的直线条件速度场，用较少积分步数生成平滑连续动作块的生成建模方法">Flow Matching</a> 动作专家”（如 OpenPI / $\pi_0$、SmolVLA）的架构，直接端到端解冻所有参数从第 0 步开始训练容易破坏预训练 VLM 的权重——随机初始化的动作专家在前期会产生较大噪声梯度，沿着 KV Cache 反向传回语言骨干。常见工程做法是**两阶段课程 + 梯度缩放**：

- **阶段 1 · 动作专家预热（Action Expert Warmup，前 5%–10% 步数）**：冻结 Vision Encoder 与 VLM 骨干，仅用较大学习率（`3e-4`）训练本体状态投影层与动作专家网络，将 Flow Matching 速度场误差尽快降到平稳区间。
- **阶段 2 · 全量协同预训练（Joint Co-Training，90%–95% 步数）**：解冻 VLM 与视觉编码器（视觉编码器使用 0.1× 分层学习率 `1e-5`，VLM `3e-5`，动作专家 `1e-4`），对同一总损失联合优化：

$$
\mathcal{L}_{\text{total}} \;=\; \lambda_{\text{act}}\,\mathcal{L}_{\text{flow/act}}(\mathbf{a}_{t:t+H}) \;+\; \lambda_{\text{vlm}}\,\mathcal{L}_{\text{CE}}(\mathbf{y}_{\text{text}})
$$

其中 $\pi_{0.5}$ 等方法还采用了**知识隔离（Knowledge Insulation）技巧**：在联合训练早期或高噪声机器人子集上，对从连续动作专家反传回 VLM KV Cache 的梯度乘以停止梯度或衰减因子（`stop_grad` / `0.1×`），让 VLM 主干主要受离散 <a class="term-ref" href="/books/embodied-vla/glossary#fast_tokenizer" title="结合离散余弦变换与 BPE 压缩高频连续动作块的频域分词方法">FAST 动作 Token</a> 与图文定位交叉熵驱动，有效抑制连续回归梯度对离散语言表征空间的干扰。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch13-cotraining-mix-io.svg" alt="大规模 VLA 跨本体数据温度混合、VLM 图文协同训练梯度流与 8×H100 异步视频解码双缓冲 I/O 管线" loading="lazy">
  <figcaption><span class="book-figure__label">图 13-1</span>大规模 VLA 协同预训练全链路架构：左侧按温度平滑混合多本体真机、仿真与图文定位数据，经独立 NVDEC/CPU 解码进程与共享内存预取队列持续供给；右侧在 8×H100 上以 FSDP2/BF16 执行 VLM 交叉熵与动作专家 Flow Matching 双目标联合优化，并通过分层学习率与梯度隔离保护通用语义空间。</figcaption>
</figure>

---

## 13.4 `8×H100` 显存估算与高吞吐 I/O 配置

以全书统一训练基准 **`8×H100`（80 GB HBM3/卡，NVLink 900 GB/s）** 预训练一个 **3.3B 参数 VLA（PaliGemma-3B VLM + 300M Flow Matching Action Expert，BF16 + AdamW + FSDP ZeRO-2 / Sharded Optim）** 为例，估算单卡显存占用与训练吞吐：

| 显存组成部分 | 计算公式与规格（`per_gpu_bs = 32`，3 路图 `224×224` 共 768 视觉 Token + 64 文本 + 50 动作块 = 882 seq） | 单卡显存占用 |
| --- | --- | --- |
| **模型权重（BF16）** | $3.3\text{B} \times 2\text{ Byte}$（ZeRO-2 完整副本） | 6.6 GB |
| **梯度（BF16 分片）** | $3.3\text{B} \times 2\text{ Byte} / 8$ | 0.8 GB |
| **优化器状态（FP32 Master + m/v 分片）** | $3.3\text{B} \times (4 + 4 + 4)\text{ Byte} / 8$ | 5.0 GB |
| **前向激活值（开启选择性重计算）** | 3 视角 SigLIP Vision Encoder + 18 层 VLM + Action Expert 在 `bs=32` 下激活 | **~34.5 GB** |
| **CUDA Context、通信缓冲与碎片余量** | NCCL AllReduce Buffer + PyTorch Caching Allocator | ~7.5 GB |
| **单卡总显存合计** | 保留约 25 GB 余量，可直接扩展至 `bs=48` 或 `384×384` 高清视觉输入 | **54.4 GB / 80 GB** |

- **有效吞吐与训练时长估算**：全局 `batch_size = 32 × 8 = 256`（若开启梯度累积 `grad_accum = 2` 则为 `512`），单步耗时实测约 **0.32 s**（吞吐约 **800 样本/秒**，有效 MFU ~42%）。训练 **50,000 steps**（约 1,280 万步轨迹片段，覆盖约 50 万条轨迹的 1 轮精选采样 + 30% 图文协同样本）约需 **$50{,}000 \times 0.32\text{ s} \approx 4.4\text{ 小时}$**（`grad_accum=2` 为 **8.9 小时**），单次 8 卡预训练云端算力费用约 **180–360 美元**。
- **I/O 吞吐瓶颈排查**：800 样本/秒 × 3 路相机 = **2,400 帧/秒**的随机解码需求。训练前应遵循第 10 章 `GOP <= 15` 规约；若发现 `nvidia-smi` 利用率周期性降至 20% 以下，可按以下三类症状定位：

| I/O 瓶颈症状 | 根因诊断 | 修复方案 |
| --- | --- | --- |
| **CPU 软解占满 100%，GPU 空等** | 视频 `GOP=250` 或开启 B 帧导致随机寻址开销显著放大 | 离线重编为 `GOP=15` 无 B 帧 H.265，或开启 NVIDIA DALI / NVDEC 硬件解码 |
| **云盘读带宽锯齿波动、偶发超时** | LeRobot v2 百万级小 MP4 触发 S3/OSS 高并发元数据限流 | 合并为 LeRobot v3 大分片（每片 256–512 MB）+ 本地 NVMe 环形预取缓存 |
| **前 10 分钟满速，随后 OOM 崩溃** | PyTorch 多进程 DataLoader 共享 Python list 触发写时复制内存泄漏 | 索引表改用 `pyarrow` / `numpy memmap` 只读共享内存，固定 `num_workers = 8–12` |

在分布式 DataLoader 与优化器中推荐采用如下基准配置：

```yaml
# pretrain_8xh100_cotrain.yaml — 8×H100 协同预训练核心超参与 I/O 配置
data_mix:
  robot_real_oxe_droid: 0.45       # 温度 α=0.45 重加权，单子集上限 5 epoch
  robot_sim_synthetic: 0.25        # MimicGen + Isaac Lab 域随机化合成池
  vlm_grounding_vqa: 0.30          # PixMo-Points / RefCOCO / Embodied Subtask VQA
dataloader:
  backend: "lerobot_v3_nvdec"      # 硬件解码或每卡 12 个 PyAV worker + prefetch_factor=4
  shuffle_buffer_episodes: 4096    # 块内与跨块二级打乱，防连续相关帧主导单 Batch
optimizer:
  precision: "bf16"
  global_batch_size: 512           # 8 GPU × 32 micro_bs × 2 grad_accum
  lr_schedule: "cosine_with_2k_warmup"
  lr_groups: {vision: 1.0e-5, vlm_backbone: 3.0e-5, action_expert: 1.0e-4}
  ema_decay: 0.999                 # 动作专家必须维护 EMA 权重，显著降低真机轨迹抖动
```

::: warning 预训练阶段的两个常见隐蔽问题
1. **单 Batch 内强时间自相关导致优化震荡**：如果直接按时间顺序将整条轨迹的相邻帧放入同一个 Batch，相邻 32 个样本几乎对应同一秒内的相似画面，梯度方差会被严重低估，验证集表现也会明显恶化；必须保证每个 Batch 的样本均匀打散自**数百条不同轨迹与不同时间步**（采用大窗口 Episode-level Shuffle + 帧随机抽样）。
2. **忽略动作专家的 EMA 权重**：对于 <a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="将机器人动作块生成建模为条件去噪扩散过程，擅长拟合人类示范中的多峰连续动作分布的策略架构">Diffusion</a> / Flow Matching 动作头，最后一步的原始权重常因随机流时间步 $\tau \in [0,1]$ 的采样方差而残留高频毛刺；开启 `EMA (decay = 0.999)` 额外开销很低，却能让真机测试成功率稳定提升 4%–8%，同时明显减轻机械臂高频啸叫。
:::

::: tip 工程落地检查点
不要只盯训练集动作 MSE / Flow Loss——预训练期间每 5,000 步应同步运行两项**在线轻量探针**：一是冻结集上的开放词汇目标指代准确率（监控图文能力是否退化），二是标准仿真基准（如 LIBERO / SimplerEnv）零样本闭环成功率（监控跨本体控制先验是否持续增强）。
:::

完成通用骨干预训练后，绝大多数应用团队面对的是更加贴近实际业务的场景：手头只有目标产线或客户现场采集回来的 **50–300 条真机轨迹**，以及单张 H100 或 4090 的算力预算。如何在有限数据与显存下将预训练 VLA 适配到特定本体与工位，同时避开动作归一化毛刺与过拟合隐患？下一章将深入介绍面向真实场景的高效微调方法。
