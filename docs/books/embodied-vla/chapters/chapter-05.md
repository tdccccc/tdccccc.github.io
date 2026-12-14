# 第 5 章 离散动作 Token 化：从均匀分箱到频域编码（FAST）

<p class="chapter-summary">系统拆解自回归 VLA 的离散动作 Token 化范式：从 RT-2 / OpenVLA 的 256 档均匀分箱与分位数归一化起步，量化分析其在 50 Hz 高频控制下遭遇的“时间冗余坍缩陷阱”与序列长度爆炸，深入推导 FAST（DCT 频域变换 + 稀疏量化 + BPE）动作分词器的数学原理，并算清压缩比、重建误差与端侧自回归解码延迟账。</p>

如何让一个原本只会“接龙预测下一个文本词”的大语言模型直接控制机械臂？最简洁、最优雅、也是最早跑通大规模预训练的思路，就是**<a class="term-ref" href="/books/embodied-vla/glossary#action_tokenization" title="将连续机器人动作或动作序列离散化为有限词表整数索引，以统一使用语言模型交叉熵目标训练的技术">离散动作 Token 化（Action Tokenization）</a>**：把连续的多维动作向量离散编码成整数 Token ID，直接复用 LLM 原生的交叉熵损失（Cross-Entropy）与 Next-Token Prediction 训练管线。这种方法天然支持任意多峰动作分布（Softmax 概率覆盖全部档位，彻底规避第 3 章的 MSE 平均坍缩），但在跨入 50 Hz 高频精细操作时代后，却一头撞上了严重的序列冗余墙与解码延迟墙。本章把从均匀分箱到 FAST 频域编码的演化账彻底算清。

---

## 5.1 均匀分箱（Uniform Binning）：RT-2 与 OpenVLA 的经典配方

以 RT-2 和 **OpenVLA（7B）** 为代表的第一代主流自回归 VLA，采用**逐维均匀分箱**将单步 7-DoF 相对末端动作（3 平移 + 3 旋转 + 1 夹爪）翻译为 7 个离散 Token：
1. **抗离群分位数归一化**：先用训练集的 1% 与 99% 分位数（而非极易受遥操作抖动毛刺污染的全局 min/max）执行<a class="term-ref" href="/books/embodied-vla/glossary#quantile_norm" title="利用数据分布的 1% 与 99% 分位数而非最大最小值将连续动作映射到 [-1, 1] 的鲁棒归一化方法">分位数归一化</a>，将每维动作 $a_j$ 截断映射至 $\tilde{a}_j \in [-1, 1]$。
2. **256 档均匀量化**：将 $[-1, 1]$ 等分为 $B = 256$ 个离散桶，覆盖语言模型词表中最末尾的 256 个极低频词元（如 Llama-2 词表的最后 256 个 ID），训练目标与纯文本完全统一：

$$
b_j = \mathrm{clip}\!\left(\left\lfloor \frac{\tilde{a}_j + 1}{2}\,(B - 1) + 0.5 \right\rfloor,\, 0,\, B - 1\right), \qquad
\mathcal{L}_{\text{AR}} = -\sum_{m=1}^{L_{\text{act}}} \log p_\theta\!\left(z_m \mid z_{<m},\, \mathbf{o}_t,\, \mathbf{q}_t,\, \ell\right)
$$

**量化精度手算**：在低频（5–10 Hz）相对末端增量（Delta EEF）控制下，假设单步平移量程为 $[-0.05, +0.05]\text{ m}$（总跨度 100 mm），则单档分辨率高达 $100 / 255 \approx \mathbf{0.39\text{ mm}}$，最大截断误差仅 $\pm 0.20\text{ mm}$，完全满足常规抓取精度。但若强行用于绝对坐标空间（如 Franka 桌面跨度 800 mm），单档分辨率立刻劣化至 $800 / 255 \approx \mathbf{3.14\text{ mm}}$，对精密插装而言已难以接受。

---

## 5.2 高频控制下的“时间冗余坍缩陷阱”

一旦把均匀分箱直接搬到 **50 Hz 高频动作分块**（例如双臂 14-DoF ALOHA 预测未来 1 秒动作块 $H = 50$），这套简洁的配方会瞬间遭遇双重灾难（Pertsch et al., 2025）：

1. **序列长度爆炸**：逐维逐帧分箱会把一个动作块膨胀为 $L_{\text{raw}} = H \times d_a = 50 \times 14 = \mathbf{700\text{ 个动作 Token}}$！不仅训练注意力矩阵剧烈膨胀，推理时必须自回归串联前向 700 次。
2. **边际信息熵归零与视觉梯度消失**：在 50 Hz 采样下，相邻两帧时间间隔仅 20 ms，物理惯性决定了 $\tilde{a}_{h+1, j} \approx \tilde{a}_{h, j}$，导致绝大多数相邻分箱完全相同（$b_{h+1, j} = b_{h, j}$）。此时条件熵 $H(z_{m} \mid z_{m-14}) \to 0$，自回归 Transformer 只需学会**盲目复读前一个时间步的动作 Token**就能把交叉熵损失压到极低，几乎不再向视觉编码器回传有效梯度！结果就是模型在高频真机上表现为“无视画面变化、一路惯性漂移或僵死不动”。

---

## 5.3 FAST（频域动作序列分词器）：DCT + 稀疏量化 + BPE

为了打破高频时间冗余魔咒，Physical Intelligence 提出<a class="term-ref" href="/books/embodied-vla/glossary#fast_tokenizer" title="利用离散余弦变换（DCT）将高频平滑动作块变换至频域、截断量化稀疏高频分量后再经 BPE 压缩为紧凑离散 Token 序列的动作编码器">FAST（Frequency-space Action Sequence Tokenization）</a>，直接借用 JPEG/MP3 信号压缩的经典智慧，在进入 LLM 之前先把连续轨迹里的时空冗余彻底榨干：

1. **分位数归一化**：先按 1%–99% 分位数将动作块 $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times d_a}$ 归一化到 $[-1, 1]$。
2. **沿时间轴 Type-II 离散余弦变换（DCT）**：对每个动作维度 $j \in \{1,\dots,d_a\}$ 单独执行正交频域变换：
   $$C_{k,j} = \alpha_k \sum_{h=0}^{H-1} \tilde{a}_{h,j} \cos\!\left(\frac{\pi (2h + 1)\,k}{2H}\right), \qquad k = 0, 1, \dots, H-1$$
   由于电机带宽与连杆惯性，合法的物理轨迹都是高度平滑的低通信号——**95% 以上的轨迹能量高度集中在最低的几个频率分量 $k = 0, 1, \dots, 5$ 上**，其余高频分量接近于零。
3. **缩放取整（天然稀疏化）**：按尺度因子 $\gamma$（典型取 $\gamma = 10$）缩放并四舍五入为整数：$Q_{k,j} = \mathrm{round}(\gamma \cdot C_{k,j})$。几乎所有中高频系数瞬间归零，原本稠密的 $H \times d_a$ 矩阵变成了一张高度稀疏的整数表。
4. **展平与 BPE 词表合并**：按低频优先顺序展平该稀疏整数矩阵，并在大规模跨本体数据集上训练一套固定大小（如 $V_{\text{FAST}} = 1{,}024\text{–}2{,}048$）的字节对编码（BPE）分词器。BPE 自动把成片的连续零值以及跨关节协同的频域基元（如“双臂同步向内收拢”）合并为单个高信息熵 Token！推理解码时只需按 **逆 BPE → 除以 $\gamma$ 反量化 → 逆 DCT（IDCT） → 反归一化** 即可毫秒级还原连续轨迹（零依赖纯 Python 可运行编解码器见 [参考工具箱](/books/embodied-vla/toolkit/reference-code)）。

### 数值解析：50 Hz 机械臂平滑轨迹的 DCT 频域能量集中与 $\gamma$ 权衡

取单条 $H = 50$（1.0 s @ 50 Hz）Franka 末端 $X$ 轴平滑 S 型推进轨迹（归一化全量程 $[-1, +1]$ 对应 $40\text{ cm}$ 行程，该轨迹落在 $[-0.8, +0.8]$ 区间内），沿时间轴做正交 Type-II DCT 后：
- **直流与低频主干（$k = 0\text{–}4$，仅占 10% 系数）**：汇聚了整条轨迹 **$99.1\%$ 以上的能量**（例如 $C_0 \approx 0.0$、$|C_1| \approx 3.62$、$|C_3| \approx 0.41$、$|C_5| \approx 0.08$）；
- **中高频余波（$k = 6\text{–}49$，占 88% 系数）**：幅值普遍小于 $0.03$，乘以缩放因子 $\gamma = 10$ 并四舍五入后几乎**全部归零**！

调整缩放因子 $\gamma$ 对 ALOHA 14-DoF（$H=50$）块的压缩比与毫米级重建精度的直接影响如下：

| 缩放因子 $\gamma$ | 平均有效非零 DCT 系数占比 | BPE 后平均序列长度 $L_{\text{FAST}}$ | 相对 700 原始值压缩比 | 归一化重建 RMSE（折算 40 cm 行程） | 适用工程场景 |
| --- | --- | --- | --- | --- | --- |
| **$\gamma = 5$** | ~6% | **28–38 tokens** | **$20\times$** | $0.028$（约 5.6 mm） | 粗抓取、低精度导航，极致压缩解码时间 |
| **$\gamma = 10$（默认）** | ~12% | **45–60 tokens** | **$13\times$** | **$0.012$（约 2.4 mm）** | **通用甜点区**：兼顾精细抓放与 4090 异步闭环 |
| **$\gamma = 20$** | ~24% | 95–125 tokens | $6\times$ | $0.005$（约 1.0 mm） | 亚毫米精密插装，但自回归解码耗时翻倍 |

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch05-action-tokenization-fast.svg" alt="均匀分箱高频冗余坍缩陷阱与 FAST（DCT+量化+BPE）频域压缩编解码流水线对比图" loading="lazy">
  <figcaption><span class="book-figure__label">图 5-1</span>上方揭示 50 Hz 逐帧均匀分箱如何产生 700 个高度重复 Token 并诱发条件熵坍缩；下方展示 FAST 依次经由 1%–99% 分位数归一化、时间轴 DCT 能量集中、缩放稀疏量化与 BPE 合并，将 700 维动作块高保真压缩至约 45–60 个高熵 Token 的全链路。</figcaption>
</figure>

---

## 5.4 数值算例：压缩比、重建精度与端侧自回归解码延迟账

以 **ALOHA 双臂 14-DoF，$f_{\text{ctrl}} = 50\text{ Hz}$，$H = 50$（1.0 s 动作块）** 为统一算例，在 3B 参数 FP16/INT8 VLM 上对比四大离散化方案的吞吐与闭环可行性（参考 [《LLM 推理工程》](/books/llm-inference/) 的 Decode 访存带宽受限公式，3B 模型单步自回归吞吐在 RTX 4090 上约 120 tok/s，在 Jetson AGX Orin 64GB 上约 35 tok/s）：

| 离散化方案 | 词表规模 | 14-DoF×50 步 Token 数 | 归一化重建 RMSE | RTX 4090 总 $T_{\text{infer}}$（Prefill+Decode） | Orin 64GB 总 $T_{\text{infer}}$ | 端侧 50 Hz 闭环可行性 |
| --- | --- | --- | --- | --- | --- | --- |
| **逐帧均匀分箱（OpenVLA 扩展）** | 256 | 700 | $\approx 0.004$ | $22 + 5{,}833 = \mathbf{5{,}855\text{ ms}}$ | $\mathbf{20{,}075\text{ ms}}$ | **完全不可用**（且训练坍缩） |
| **单步均匀分箱（OpenVLA 原版）** | 256 | 14（仅 $H=1$） | $\approx 0.004$ | $22 + 117 = 139\text{ ms}$（7.2 Hz） | $75 + 400 = 475\text{ ms}$ | 仅适配 5–10 Hz 低频单臂 |
| **残差 VQ-VAE / VQ-BeT** | $512\text{–}1024$ | 16–32（固定码本） | $0.02\text{–}0.04$ | $22 + 200 = 222\text{ ms}$ | $75 + 686 = 761\text{ ms}$ | 码本易坍缩、跨本体难通用 |
| **FAST / FAST+（DCT + BPE）** | **2,048** | **45–60（均值 50）** | **$< 0.015$** | $22 + 417 = \mathbf{439\text{ ms}}$ | $75 + 1{,}429 = \mathbf{1{,}504\text{ ms}}$ | 4090 配合 $s_{\text{exec}}=25$ 勉强异步闭环；**Orin 仍超预算** |

### 工程账本深层洞察：为何“训练爱 FAST，部署爱连续专家”？

这组数字揭示了 2025–2026 年 VLA 架构演进中最关键的洞察：
- **训练阶段，FAST 是绝对的效率王者**：实验表明，使用 FAST 离散交叉熵预训练 3B VLA（$\pi_0\text{-FAST}$），达到同等任务成功率所需的 `8×H100` 训练步数仅为纯 Diffusion/Flow Matching 的 **$1/5$**！因为每一个高熵 FAST Token 都提供稠密、低方差的分类交叉熵梯度，能极快地把互联网 VLM 的语义特征与物理轨迹对齐。
- **部署阶段，自回归串行解码撞上了显存带宽硬墙**：哪怕压缩到只剩 50 个 Token，每吐出 1 个 Token 都要把 3B 模型全部权重从显存搬进计算单元一次。在显存带宽仅 204.8 GB/s 的 Jetson AGX Orin 64GB 上，50 步串行解码仍高达 **1.43 秒**，彻底突破了 50 Hz 异步分块（$0.5\text{ s}$ 执行窗）的生死线！这正是后来的 **$\pi_{0.5}$ 等前沿架构采用“知识绝缘协同：训练期用 FAST 迅速对齐 VLM 语义 + 推理期切到 Flow Matching 连续动作专家高速输出”** 的根本原因。

### 延伸视角：$\pi_0\text{-FAST}$ 与“双头联合训练”工程配方

在 `8×H100` 大规模预训练或百小时级多任务微调中，如果既想要 FAST 带来的 $5\times$ 语义收敛速度，又想要部署时 $< 35\text{ ms}$ 的端侧响应，最前沿的工程配方是**训练期双目标联合监督（Hybrid FAST + Flow Matching）**：
- **VLM 主干侧**：直接挂接 FAST 离散预测头，计算稠密的交叉熵损失 $\mathcal{L}_{\text{FAST}}$，高速牵引视觉特征与开放语言指令完成空间对齐；
- **连续动作专家侧**：共享冻结或止梯度的 VLM KV 表示，同步计算第 6 章的流匹配损失 $\mathcal{L}_{\text{FM}}$；推理上线时直接摘除自回归 FAST 头，仅保留毫秒级并行的 Flow Matching 动作专家！

### FAST 动作块编解码最小实现逻辑（完整纯 Python 版本见工具箱）

```python
def fast_encode_chunk(chunk_hd, q01, q99, bpe_tokenizer, gamma=10.0):
    norm = clip(2.0 * (chunk_hd - q01) / (q99 - q01) - 1.0, -1.0, 1.0)
    dct_coeff = dct_type2(norm, axis=0)                  # 沿时间轴 H 做能量集中
    quantized = round(gamma * dct_coeff).astype(int)     # 高频系数自动归零
    return bpe_tokenizer.encode(flatten_low_freq_first(quantized))

def fast_decode_chunk(token_ids, H, d_a, q01, q99, bpe_tokenizer, gamma=10.0):
    flat = pad_or_truncate(bpe_tokenizer.decode(token_ids), H * d_a, fill=0)
    dct_coeff = unflatten(flat, H, d_a) / gamma
    norm = idct_type2(dct_coeff, axis=0)                 # 逆变换还原平滑连续轨迹
    return (norm + 1.0) * 0.5 * (q99 - q01) + q01
```

::: tip FAST 工程调参三要点
① **缩放系数 $\gamma$ 控制精度—长度权衡**：$\gamma$ 越小（如 5），高频归零越多、序列更短但重建平滑失真；$\gamma$ 越大（如 20），重建越精细但 Token 数翻倍；桌面操作通用甜点区为 $\gamma \in [10, 15]$。② **必须过滤全零异常块**：训练数据中残留的大段静止死区（Idle Frames）会让 FAST 频域全零占比畸高，入库前务必先跑第 10 章的<a class="term-ref" href="/books/embodied-vla/glossary#idle_trimming" title="裁剪演示轨迹首尾或中途长时间无有效运动的静止帧以防模型学出停顿发呆行为">静止帧裁剪</a>。③ **解码越界兜底**：自回归偶发输出非法/截断 BPE 序列时，解码器必须捕获长度异常并零填充高频项，绝不可向底层控制器下发 `NaN` 或爆表动作！
:::

::: warning 切忌在跨本体场景下复用单一机器人的私有 FAST 词表
如果在单臂 7-DoF 数据上拟合出的 BPE 词表直接拿去微调双臂 14-DoF ALOHA，BPE 合并效率会暴跌 $3\times$ 以上（压缩比从 12× 跌至 3×）。跨本体部署应使用覆盖多构型、多频率的通用预训练词表（如 `FAST+`），或在第 6 章直接转向连续动作专家。
:::

既然自回归离散解码在端侧不可避免地撞上了串行访存带宽墙，那么有没有办法让昂贵的 3B VLM 只做**一次** Prefill，把高频连续动作块交给一个轻巧且支持**全序列并行生成**的专用连续小脑？下一章，我们深入连续动作专家三部曲：ACT、Diffusion Policy 与 Flow Matching。
