# 第 4 章 视觉编码、3D 空间注入与 VLM 基座选型

<p class="chapter-summary">剖析 VLA 的视觉感知与多模态主干设计：分析 SigLIP 语义编码器与 DINOv2 几何编码器的互补机制，量化多视角高分辨率图像带来的视觉 Token 增长与 Prefill 延迟预算，系统梳理 RGB-D 点云、3D 位置编码、相机射线注入与空间 Co-training 四条 3D 感知路径，并通过 OpenVLA、π₀ 与 SmolVLA 的端到端架构对比和 π₀ 前向张量流实例，完整串联各模块的接线关系。</p>

进入第二篇，我们从最前端的视觉感知与语言理解主干开始拆解 VLA 模型。在纯图文问答（VQA）任务中，视觉编码器只要识别出“画面里有一只红色马克杯”即可；但在真机操作中，VLA 必须同时回答两个不同层次的问题：**“画面中哪个物体是用户所指的红色陶瓷杯？”（开放语义）**，以及**“杯柄边缘距离左夹爪指尖在三维空间里还差几毫米、倾角是多少度？”（细粒度几何与<a class="term-ref" href="/books/embodied-vla/glossary#visual_grounding" title="将自然语言指令中的物体、部件与空间方位精准锚定到图像像素区域或三维物理坐标的能力">视觉定位</a>）**。本章分析视觉编码、3D 空间注入与 VLM 基座三层设计在精度与延迟之间的权衡。

---

## 4.1 语义对齐与几何感知：单视觉塔与双视觉塔的互补

当前主流 VLA 的视觉前端主要集中在两类预训练视觉 Transformer（ViT）及其融合结构上：
1. **图文对比视觉塔（SigLIP / CLIP）**：在数十亿图文对上训练，擅长开放词表语义识别、材质属性分辨与指令对齐（如区分“拧紧的矿泉水瓶”与“带吸管的运动水壶”）。但对比学习主要监督全局池化特征，**空间细粒度定位较弱，局部边缘几何表征偏模糊**。
2. **自监督稠密几何塔（DINOv2）**：通过掩码图像建模与局部-全局自蒸馏学习，其 Patch 级特征包含清晰的物体轮廓、表面法向、遮挡边界与跨视角局部对应关系，但缺乏语言对齐语义。

因此，**OpenVLA（Prismatic VLM 架构）**采用 **SigLIP-SO400M + DINOv2-Large 双塔并行拼接**，将两路同分辨率 Patch 特征沿通道维拼接后经 MLP 投影送入语言主干，在精细抓取定位上较单 SigLIP 稳定提升 8–12 pp。而 **$\pi_0$（PaliGemma-3B）** 与 **SmolVLA（SmolVLM-500M）** 受端侧推理延迟与显存带宽约束，选用单 **SigLIP** 视觉编码器，并借助大规模机器人轨迹微调或 Pixel Shuffle 空间压缩来弥补几何细节。

---

## 4.2 多视角视觉 Token 预算：Prefill 算力的主要瓶颈

双臂平台（ALOHA 14-DoF / SO-101 12-DoF）通常配置 $V = 3$ 路相机（顶部全局视角 + 左、右腕部视角），单臂 Franka 也至少配置 $V = 2$ 路相机。输入 VLM 的总视觉 Token 数由下式决定：

$$
N_{\text{vis}} \;=\; V \cdot \left\lfloor \frac{H_{\text{img}}}{P \cdot r_{\text{pool}}} \right\rfloor \cdot \left\lfloor \frac{W_{\text{img}}}{P \cdot r_{\text{pool}}} \right\rfloor, \qquad
C_{\text{prefill}} \;\approx\; 2\,N_{\text{param}}\,(N_{\text{vis}} + N_{\text{txt}} + N_{\text{state}})
$$

其中 $P$ 为 ViT Patch 边长（通常为 14 或 16），$r_{\text{pool}}$ 为空间下采样（Pixel Shuffle / Patch Merge）倍率。由于自注意力还附带 $O(N_{\text{vis}}^2)$ 的二次计算开销，**不加压缩地提高图像分辨率会显著增加端侧 Prefill 延迟**。

### 数值算例：3 路相机在不同视觉前端下的 Token 数与 3B VLM 延迟估算

以双臂 $V = 3$ 路相机加上 $N_{\text{txt}} + N_{\text{state}} = 52$ 个非视觉 Token，接入 **3B 参数 BF16/FP16 VLM** 为例（Prefill 阶段以计算受限为主，RTX 4090 有效算力按 180 TFLOPS 计，Jetson AGX Orin 64GB 按 42 TFLOPS 计）：

| 视觉前端配置 | 单图分辨率 / $P$ / $r_{\text{pool}}$ | 单视角 Token | 3 路总 $N_{\text{vis}}$ | Prefill 算力 $C_{\text{prefill}}$ | RTX 4090（ViT+Prefill） | Orin 64GB（ViT+Prefill） | 典型采用架构 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **原生高分无压缩** | $384\times 384,\; P=14,\; r=1$ | 729 | **2,187** | 13.4 TFLOPs | ~82 ms | **~345 ms**（严重超预算） | 未优化多图 VLM |
| **双塔标准 224** | $224\times 224,\; P=14,\; r=1$ | 256（双倍通道） | 768 | 4.9 TFLOPs | ~36 ms | ~148 ms | OpenVLA（双塔高开销） |
| **单塔标准 224** | $224\times 224,\; P=14,\; r=1$ | 256 | **768** | 4.9 TFLOPs | **~24 ms** | **~92 ms** | $\pi_0$ / PaliGemma |
| **高分 + $4\times$ 空间压缩** | $512\times 512,\; P=16,\; r=4$ | **64** | **192** | **1.5 TFLOPs** | **~11 ms** | **~40 ms** | SmolVLA / Eagle-2 轻量路 |

对比结果非常直观：将 $N_{\text{vis}}$ 从 2,187 压缩到 192–768，直接决定了 3B 级模型在 Orin 64GB 上是能实现 10–25 Hz 闭环，还是受限于 2.8 Hz 的低频更新。因此，端侧 VLA 普遍采用 **Pixel Shuffle（将 $2\times 2$ 或 $4\times 4$ 相邻 Patch 拼接进通道维再线性投影）**，在保留高分辨率细小物体辨识度的同时，将语言侧注意力负载降低 $4\times\text{–}16\times$。在部署阶段，还可以结合第 18 章的**时序静态背景视觉 Token 剪枝**（桌面背景在连续 0.5 s 内像素变化很小，仅保留前景目标与夹爪运动区域的 40%–60% 动态 Patch），使 Orin 64GB 上的 Prefill 耗时再降低 30%–45%，同时基本保持抓取成功率不变。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch04-vision-3d-tokens.svg" alt="多视角视觉编码、3D 空间位置注入与 VLM 基座 Token 预算架构图" loading="lazy">
  <figcaption><span class="book-figure__label">图 4-1</span>左侧展示全局顶视、腕部特写、相机内外参与本体状态输入；中间汇总 SigLIP 与 DINOv2 双视觉塔及 3D 位置/射线注入方式；右侧对比主流 VLM 基座在双视角输入下的 Token 序列布局与端侧 Prefill 延迟开销。</figcaption>
</figure>

---

## 4.3 弥补 2D 深度缺失：四种 3D 空间注入工程路线

单目 2D RGB 图像天然存在沿相机光轴的**尺度—深度歧义**（近处的小杯子与远处的大杯子在像素上可能重合），且第三视角相机一旦发生平移或俯仰角偏移，纯 2D 策略容易出现空间错估。目前工程实践主要形成四条 3D 空间注入路线：

| 3D 注入路线 | 输入依赖 | 核心机制 | 工程优势 | 真机主要短板 |
| --- | --- | --- | --- | --- |
| **1. RGB-D 点云独立编码（DP3 / 3D-VLA）** | 深度相机 + 精确外参 | 深度图反投影至基座系点云，经轻量 PointNet/MLP 提取特征 | 对相机视角变动鲁棒，小样本几何泛化较强 | RealSense 对**反光金属、透明玻璃、细软线缆**存在明显深度空洞 |
| **2. 2D 特征 + 3D 位置编码（SpatialVLA / Ego3D）** | RGB + 估计/实测深度 + 相机内外参 | 将每个 2D Patch 中心反投影至 3D 坐标 $(x,y,z)$，编码为位置偏置叠加到 ViT 特征上 | **不破坏 VLM 预训练权重**，兼容现有 SigLIP/PaliGemma | 依赖单目深度估计器精度或离线标定质量 |
| **3. Plücker 相机射线注入** | RGB + 相机内外参 | 为每像素生成 6D Plücker 射线 $(\mathbf{d}, \mathbf{o}\times\mathbf{d})$ 拼入视觉特征 | 多视角注意力可学习三角测量，能容忍支架微小位移 | 需在多视角、多样外参数据上联合训练才能生效 |
| **4. 2D 空间指向与坐标 Co-training（$\pi_{0.5}$ / Molmo）** | 纯多视角 RGB（含腕部） | 在 VLM 预训练或协同训练中混入 2D 框选、关键点定位与空间关系问答 | **不依赖脆弱的深度传感器**，纯 RGB 即可获得较强空间推理能力 | 需要大规模图文定位语料支撑（第 13 章） |

近期真机工程实践正在向**路线 2 与路线 4 结合**收敛：硬件上优先采用**多视角纯 RGB（第三视角加腕部相机形成立体几何互补）**，以避开红外深度相机在金属、玻璃与强光环境下的性能退化；算法上通过 3D 位置编码或图文指向 Co-training，使 VLM 内部建立稳定的空间位置表征。

---

## 4.4 本体状态 $\mathbf{q}_t$ 注入方式与 VLM 基座选型

除图像与文本外，当前关节角、末端位姿与夹爪开度 $\mathbf{q}_t \in \mathbb{R}^{d_q}$ 同样需要输入策略主干。工程上主要有三种注入方式：
1. **文本离散拼接（OpenVLA / $\pi_0\text{-FAST}$）**：将归一化后的 $\mathbf{q}_t$ 离散为整数写入文本 Prompt（如 `State: 128 94 201 ...`），可直接兼容纯自回归 VLM，但会占用上下文 Token，且在双臂 14-DoF 场景下容易损失亚毫米精度。
2. **连续线性投影单 Token（$\pi_0$ / SmolVLA）**：经单层线性投影 $W_q \mathbf{q}_t + \mathbf{b}_q$ 映射为 1 个连续特征 Token，直接输入动作专家侧（而非插入 VLM 文本主干），既保留浮点数精度，又**避免本体状态干扰预训练 VLM 的视觉-语言注意力分布**。
3. **AdaLN / FiLM 条件调制（GR00T N1 / Diffusion Policy）**：将 $\mathbf{q}_t$ 与扩散时间步 $\tau$ 拼接后，用于调制动作专家每一层的缩放与偏移参数，在高频接触力反馈融合中表现细腻。

视觉编码与本体注入确定后，VLM 基座的参数规模直接决定了训练开销、显存占用与端侧推理上限（参考 [《LLM 推理工程》](/books/llm-inference/) 的权重访存带宽分析）：

| VLM 基座档位 | 代表基座与 VLA 模型 | FP16 / W4A16 权重显存 | `8×H100` 全参微调效率 | Orin 64GB 可达状态 | 工程定位 |
| --- | --- | --- | --- | --- | --- |
| **轻量级（0.4B–0.6B）** | SmolVLM-500M（**SmolVLA**） | 1.0 GB / 0.35 GB | 很快（单卡 4090 亦可训） | **原生支持 25–50 Hz** | 预算敏感桌面臂（SO-101）、快速验证与高频单一产线 |
| **主力推荐档位（1.5B–3B）** | PaliGemma-3B（**$\pi_0$/$\pi_{0.5}$**）、Eagle-2（**GR00T N1**）、Qwen2.5-VL-3B | 6.0 GB / 1.9 GB | 高效（5–8 小时完成场景收敛） | 量化加异步分块稳定运行 **20–50 Hz** | **当前工业主力**：在语义泛化、空间推理与端侧延迟间取得较好平衡 |
| **重型基座（7B+）** | Prismatic/Llama-2 7B（**OpenVLA**）、Qwen2.5-VL-7B、**Helix S2** | 14.0 GB / 4.2 GB | 需 LoRA 或多节点 ZeRO-3 | 同步不足 5 Hz，**需拆分为 S2** | 开放世界长程复杂规划，作为第 7 章慢速 System 2 异步运行 |

### 数值核对：3B 基座在单张 Orin 64GB 上的显存余量

以 **PaliGemma-3B + 300M 动作专家（总计 3.3B）** 部署在 Jetson AGX Orin 64GB（CPU 与 GPU 共享 64 GB 统一内存）为例：直接运行 BF16 权重占用 **6.6 GB**，加上 TensorRT 推理引擎激活工作区（2.8 GB）、3 路相机帧缓冲与 ROS 2 中间件（2.5 GB）以及 Ubuntu 桌面与驱动常驻开销（4.5 GB），总占用约 **16.4 GB**，内存容量非常充裕。**真正制约 Orin 推理速度的通常不是 64 GB 显存容量，而是 204.8 GB/s 的内存读写带宽**（第 6、18 章将结合 Roofline 模型进一步拆解）。

### 视觉预处理管线对齐要点（腕部相机常见裁剪问题）

不同预训练视觉塔对输入图像的几何变换与数值分布有严格约定，上线前必须逐项核对，以免出现“程序不报错但抓取偏差 3 cm”的隐蔽故障：

| 视觉塔家族 | 通道顺序与归一化 $(\mu, \sigma)$ | 缩放裁剪策略推荐 | 真机腕部相机专项警示 |
| --- | --- | --- | --- |
| **SigLIP（$\pi_0$/SmolVLA）** | RGB；$\mu=0.5,\; \sigma=0.5$ | **Letterbox 黑边等比填充** | 严禁使用 `CenterCrop`，否则腕部画面底部两侧的夹爪指尖会被直接裁掉 |
| **DINOv2（OpenVLA 双塔）** | RGB；ImageNet $(\mu,\sigma)$ | 等比缩放 + 对齐 Patch 整数倍 | 双塔并行时两路须分别使用各自均值方差，不可共用同一归一化常数 |
| **Eagle-2 / Qwen2.5-VL** | RGB；动态纵横比切片 | 原生多尺度动态分块（控最大块数） | 须限制 `max_pixels` 上限，防偶发高分帧触发动态图重编译导致延迟尖峰 |

::: tip 选型实操要点：多视角先控 Token，基座优先 2B–3B，视觉塔谨慎解冻
① 在双臂 3 路相机配置下，先核算 $N_{\text{vis}}$ 总量，优先启用 Pixel Shuffle 将单图控制在 64–256 tokens；② 小样本真机微调（$< 200$ 条演示）时，**不要用高学习率直接全量微调预训练视觉塔**——通常冻结视觉编码器或仅施加 $0.1\times$ 极低学习率，可避免覆盖预训练获得的开放物体语义（详见第 14 章）。
:::

::: warning 警惕图像预处理与预训练分布的“静默失配”
SigLIP 预训练采用均值 $[0.5, 0.5, 0.5]$、标准差 $[0.5, 0.5, 0.5]$，并常使用 Letterbox 保持宽高比填充；而 OpenCV 默认读取为 **BGR 通道**，部分工程实现还会直接拉伸缩放（Stretch Resize）把 $640\times 480$ 压扁为 $224\times 224$。通道反转或宽高比畸变不会触发运行时报错，但可能导致零样本物体泛化率下降 30% 以上。
:::

---

## 4.5 端到端模型架构对比与张量流实例

把前面四节的视觉编码、Token 压缩、本体状态注入与 VLM 基座组合起来，不同 VLA 模型的接线差异就能看得很清楚。图 4-2 并排展示了 **OpenVLA（7.5B）**、**$\pi_0$（3.3B）** 与 **SmolVLA（0.45B）** 三种代表性开源模型的完整数据流：

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch04-vla-architecture-compare.svg" alt="OpenVLA、π₀ 与 SmolVLA 三种代表性 VLA 端到端架构接线对比" loading="lazy">
  <figcaption><span class="book-figure__label">图 4-2</span>三种代表性 VLA 模型的端到端接线对比：OpenVLA 采用双视觉塔拼接与单流自回归；π₀ 将“只算 1 次的 VLM 主干”与“循环 10 步的 300M 动作专家”通过 18 层只读 KV Cache 解耦；SmolVLA 借助 4× Pixel Shuffle、VLM 截断前半层与交替注意力进一步压低边缘算力开销。</figcaption>
</figure>

### 1. 逐架构拆解图 4-2：三个模型分别如何工作

初次看架构图时，最容易困惑的是**为什么不同模型的连线方式差别这么大、各自省下了哪部分计算**。下面按图中的 A、B、C 三栏逐一拆开：

- **A. OpenVLA（7.5B）：把机器人当成“看图吐字”的语言模型**
  1. **双塔拼接与维度对齐**：同一张 $224\times 224$ 图像并行送入 SigLIP（每 Patch 输出 1,152 维语义特征）和 DINOv2（每 Patch 输出 1,024 维几何特征），由于两者 Patch 网格均为 $16\times 16 = 256$ 个，直接在通道维拼接得到 $256 \times 2{,}176$，再经一个 2 层 MLP 映射到 Llama-2 7B 的隐藏维度 4,096。
  2. **词表复用与串行延迟瓶颈**：OpenVLA 没有单独的动作网络，而是借用了 Llama-2 词表里最少用到的最后 256 个 Token 作为动作分箱（详见第 5 章）。这意味着要输出一个 7-DoF 单步动作，Llama-2 7B 必须像聊天回复一样**逐个 Token 串行生成 7 次**，每生成一个数字都要重新读一遍 7B 权重，导致原版在 RTX 4090 上只能跑到约 6–7 Hz。
  3. **后续改进（OpenVLA-OFT）**：正因为串行解码太慢，2025 年的 OpenVLA-OFT 将输出端改为一次性并行解码一整段连续动作块（L1 回归），推理速度随之提升 25× 以上。

- **B. $\pi_0$（3.3B）：为什么拆成“只算 1 次的 VLM”与“循环 10 步的 300M 窄塔”**
  1. **不是简单串联，而是“同层并排、单向读取”**：图 4-2 中把 PaliGemma-3B 和 300M Action Expert 画成上下两条通路，是因为二者共享相同的 **18 层 Transformer 深度**，但使用两套独立权重与不同宽度（VLM 隐藏维 2,048，动作专家窄塔隐藏维 1,024），属于混合专家（MoE）式双塔设计。
  2. **单向块因果掩码决定计算解耦**：在每一层注意力计算中，**上方 VLM 的视觉与文本 Token 只能互看，绝不看下方的动作专家**；而**下方动作专家的 Token 可以同时读取上方同层的 KV Cache 以及自身内部所有动作槽位**。这一掩码设计带来了一个直接收益：面对当前帧画面，庞大的 3B VLM **只需要执行 1 次 Prefill**，把 18 层算好的 KV Cache 留在显存里；随后 Flow Matching 迭代去噪 10 步时，**完全不用再跑 VLM**，只需让轻量的 300M 窄塔循环 10 次、只读这份 KV Cache 即可，大幅压缩了单周期延迟。
  3. **为什么把 $\mathbf{q}_t$ 和噪声动作块放进下方专家**：一方面，本体关节角和带噪动作是高频连续浮点数，不送入上方 VLM 可以避免破坏预训练的图文语义分布；另一方面，下方专家序列很短（仅 51 个 Token）且宽度减半，每步去噪计算量极小。

- **C. SmolVLA（0.45B）：面向边缘设备的三项压缩设计**
  1. **4× Pixel Shuffle 空间压缩**：单张 $512\times 512$ 图像按 $P=16$ 切分原本会产生 $32\times 32 = 1{,}024$ 个 Patch；Pixel Shuffle 将空间上相邻的 $4\times 4 = 16$ 个 Patch 折叠拼接到通道维，再通过线性层投影压缩回主干维度，使每张图仅保留 $8\times 8 = 64$ 个视觉 Token（3 路相机合计仅 192 个），既保留了高分原图中的小目标线索，又把注意力计算量缩减了一个数量级。
  2. **VLM 截断前半层（Layer Skipping）**：SmolVLA 消融实验发现，视觉运动控制更依赖 VLM 前半段保留的空间与物体特征，最顶层的深层语言抽象对操作增益有限。因此推理时直接**跳过 VLM 后半段 Transformer 层**，用前半段中间层的输出喂给动作专家，使 Prefill 耗时直接减半。
  3. **动作专家交替 Cross-Attn / Self-Attn**：100M 轻量动作专家并不是每一层都去读 VLM 的视觉-语言 KV Cache，而是奇偶层交替执行——一层做跨模态 Cross-Attention 读取视觉语义，下一层只在动作块内部做 Self-Attention 平滑轨迹，进一步减少推理时的显存读写开销。

---

### 2. 前向张量流实例：$\pi_0$ 驱动双臂 14-DoF 机器人（单次闭环推理）

为把上述结构落到具体代码维度，假设双臂 ALOHA 机器人配置 3 路相机（顶部 + 左腕 + 右腕，均经 Letterbox 缩放至 $224\times 224$）、文本指令长度 $N_{\text{txt}} = 24$、本体状态 $\mathbf{q}_t \in \mathbb{R}^{14}$，目标生成 50 Hz 下未来 1.0 秒的动作块（$H = 50,\; d_a = 14$）。以批次 $B = 1$ 为例，一次完整前向推理的张量变化如下：

| 阶段 | 模块 | 输入张量形状 | 输出张量形状 | 维度含义与说明 |
| --- | --- | --- | --- | --- |
| **1. 视觉编码** | SigLIP-SO400M（$P=14$） | `imgs`: `[3, 3, 224, 224]` | `[3, 256, 1152]` | 3 路 RGB 并行编码；$224/14=16$，每图 $16\times 16=256$ Patch，每 Patch 1,152 维 |
| **2. 模态投影** | Linear Projector + 展平 | `[3, 256, 1152]` | `vis_emb`: `[1, 768, 2048]` | 将 1,152 维映射至 Gemma-2B 宽度 2,048，并把 3 路相机拼成 $3\times 256=768$ 序列 |
| **3. VLM Prefill** | PaliGemma-3B（18 层） | `concat(vis_emb, txt_emb)`: `[1, 792, 2048]` | `kv_cache`: 18 层 × `[1, 1, 792, 256]` | 序列长 $768+24=792$；Gemma-2B 采用单头 MQA（1 个 KV Head，头宽 256），**只算 1 次** |
| **4. 专家输入构造** | 本体投影 + 噪声动作投影 | `q_t`: `[1, 14]`，`a_tau`: `[1, 50, 14]` | `suffix_emb`: `[1, 51, 1024]` | `q_t` 映射为 1 个状态 Token，50 步带噪动作叠加时间步 $\tau$ 映射为 50 个 Token，合计 51 个 |
| **5. 迭代去噪** | 300M Action Expert（$K=10$） | `suffix_emb` + 只读 `kv_cache` | `v_pred`: `[1, 50, 14]` | 循环 10 次读取同一份 `kv_cache`，每步预测速度场并做 Euler 更新，得到 $\hat{\mathbf{a}}_{t:t+50}$ |

其中最容易让人停下来核对的是第 3 步 `kv_cache` 的形状 `18 层 × [1, 1, 792, 256]`：
- `18 层`：PaliGemma-3B 语言主干（Gemma-2B）的 Transformer 层数，每一层各存一份 Key 和一份 Value；
- `[1, 1, 792, 256]` 依次对应 `[batch=1, num_kv_heads=1, seq_len=792, head_dim=256]`——因为 Gemma-2B 使用多查询注意力（MQA，所有 Query 头共享 1 组 KV），整份多模态 KV Cache 在 BF16 下仅占 $18 \times 2 \times 792 \times 256 \times 2\text{ B} \approx \mathbf{14.6\text{ MB}}$，动作专家反复读取几乎没有显存容量压力。

用简化的 PyTorch 风格伪代码串联上述 5 步，可以清楚看到“**上方 VLM 只跑 1 次，下方动作专家循环 10 次**”的真实控制流：

```python
def pi0_forward(imgs, text_ids, q_t, K_denoise=10):
    # imgs: [3, 3, 224, 224], text_ids: [1, 24], q_t: [1, 14]
    vis_tok = proj_vis(siglip(imgs)).reshape(1, 768, 2048)     # 3 路 × 256 视觉 Token
    txt_tok = embed_text(text_ids)                             # [1, 24, 2048]
    kv_cache = paligemma_prefill(concat([vis_tok, txt_tok]))   # 3B 主干每周期仅执行 1 次

    state_tok = proj_state(q_t).unsqueeze(1)                   # [1, 1, 1024]，与 VLM 空间隔离
    a = randn(1, 50, 14)                                       # 初始高斯噪声（H=50, d_a=14）
    dt = 1.0 / K_denoise
    for step in range(K_denoise):                              # 300M 窄塔循环去噪 10 次
        tau = step * dt
        act_tok = proj_action(a, tau)                          # [1, 50, 1024]，融合时间步 τ
        suffix = concat([state_tok, act_tok])                  # [1, 51, 1024]
        v_pred = action_expert(suffix, kv_cache=kv_cache)      # 18 层只读上方 KV Cache
        a = a + dt * v_pred[:, 1:, :]                          # 跳过第 0 位状态槽，更新 50 步动作
    return a                                                   # 输出 [1, 50, 14] 连续动作块
```

把这三种模型放在一起对照，就能明白为什么 2025–2026 年的高频 VLA 普遍从 OpenVLA 式单流自回归演进为 $\pi_0$ / SmolVLA 式混合架构：**先把多模态语义压缩或缓存下来，再把高频迭代计算局限在轻量动作专家内部**。

至此，图像观测 $\mathbf{o}_t$、语言指令 $\ell$ 与本体状态 $\mathbf{q}_t$ 如何送入多模态主干已经清晰。接下来两章将聚焦动作解码头本身的设计分歧：第 5 章分析离散动作 Token 化（从 256 档均匀分箱到 FAST 频域编码），第 6 章深入 ACT、Diffusion Policy 与 Flow Matching 连续动作专家。
