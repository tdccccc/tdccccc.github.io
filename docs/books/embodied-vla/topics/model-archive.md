# 专题 A：经典 VLA 模型、数据集与开源框架全景档案

<p class="chapter-summary">整理 2023–2026 年具有代表性的 VLA 模型、真机与人类视频具身数据集及开源训练和仿真框架，统一对照骨干参数量、动作生成方式、控制频率、端侧显存与延迟、跨本体适配机制、数据格式及许可协议，作为技术选型与基线复现的索引。</p>

具身智能与 <a class="term-ref" href="/books/embodied-vla/glossary#vla" title="融合视觉、语言与本体感知并端到端输出机器人动作的模型范式">VLA</a> 文献横跨机器人学（RSS / CoRL / ICRA）、计算机视觉与大模型系统三大社区，模型命名与评测口径高度分散——同样号称“支持 50 Hz 控制”，有的指底层插值频率、有的指动作块采样率、有的则是真实端侧闭环吞吐。本档案以截至 **2026 年** 的一手论文、技术报告与官方开源仓库为准，按模型、数据、框架与端侧实测口径四大维度建立统一对照表。全书符号与延迟估算口径遵循 [核心公式、坐标系与延迟估算速查表](/books/embodied-vla/toolkit/formulas-and-ledgers)。

---

## A.1 里程碑 VLA 与通用具身策略架构档案（第 4–8 章）

| 模型 | 年份 / 机构 | VLM / 骨干与参数量 | 动作生成机制与块长 $H$ | 典型推理与控制特性 | 开源状态与工程定位 | 本书位置 |
| --- | --- | --- | --- | --- | --- | --- |
| **ACT** | 2023 · Stanford (ALOHA) | ResNet + CVAE Transformer (~80M) | 条件变分自编码器 + <a class="term-ref" href="/books/embodied-vla/glossary#action_chunking" title="单次推理输出未来连续 H 步动作序列的机制">动作分块</a>（$H=50\text{–}100$）+ <a class="term-ref" href="/books/embodied-vla/glossary#temporal_ensembling" title="对重叠预测动作块按指数权重加权平均的平滑机制">时间集成</a> | 消费级 GPU 50 Hz 闭环，极高双臂精细操作样本效率 | MIT 开源；单任务低成本双臂基线标杆，不具备开放语言泛化 | [第 6 章](/books/embodied-vla/chapters/chapter-06) · [第 17 章](/books/embodied-vla/chapters/chapter-17) |
| **Diffusion Policy** | 2023 · Columbia / TRI | ResNet / ViT + 1D-CNN / Transformer | DDPM / DDIM <a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="用迭代去噪模型生成连续多峰动作块的策略范式">扩散策略</a>（$H=16$, $K=10\text{–}16$） | 端侧 10–30 Hz；解决了多峰演示轨迹在均方误差回归下的均值塌缩问题 | MIT 开源；现代连续动作专家头（$\pi_0$/GR00T）的直接思想源头 | [第 6 章](/books/embodied-vla/chapters/chapter-06) |
| **RT-2** | 2023 · Google DeepMind | PaLI-X (55B) / PaLM-E (12B) | 256 桶逐维离散 <a class="term-ref" href="/books/embodied-vla/glossary#action_tokenization" title="将连续动作映射为有限词表整数 Token 的编码方法">动作分词</a>（$H=1$） | 云端 TPU 推理 1–5 Hz；开创 Web 图文-动作协同训练范式 | 闭源；奠基性概念验证，证明 VLM 语义可零样本迁移至操作 | [第 1 章](/books/embodied-vla/chapters/chapter-01) · [第 5 章](/books/embodied-vla/chapters/chapter-05) |
| **Octo** | 2024 · UC Berkeley 等 | 轻量 ViT + Transformer (27M / 93M) | 轻量扩散动作头（$H=4\text{–}10$） | 端侧 20–50 Hz；支持任务图/语言双条件与跨本体观测插槽 | MIT 开源；轻量级 <a class="term-ref" href="/books/embodied-vla/glossary#cross_embodiment" title="在统一模型中联合利用多种异构机器人数据的学习范式">跨本体</a> 预训练标杆，消费级单卡可微调 | [第 6 章](/books/embodied-vla/chapters/chapter-06) · [第 8 章](/books/embodied-vla/chapters/chapter-08) |
| **OpenVLA / OFT** | 2024–2025 · Stanford / Berkeley | Prismatic (SigLIP + DINOv2) + Llama-2 7B | 原版 256 桶离散；OFT 版引入并行解码 + 连续 L1 头 + 分块 | 原版 ~6 Hz（RTX 4090）；OFT 并行分块提速 25× 以上 | MIT 开源；学术界复现度最高的 7B 开源 VLA 基准与微调基线 | [第 5 章](/books/embodied-vla/chapters/chapter-05) · [第 14 章](/books/embodied-vla/chapters/chapter-14) |
| **RDT-1B** | 2024 · 清华 | SigLIP + T5-XXL + 1.2B DiT | 纯扩散 Transformer + 128 维统一跨本体物理动作空间 | 专注双臂 14-DoF 高难度灵巧操作与长程任务 | MIT 开源；验证“大规模双臂扩散主干 + 统一物理向量”路线 | [第 8 章](/books/embodied-vla/chapters/chapter-08) |
| **$\pi_0$ / $\pi_0$-FAST** | 2024–2025 · Physical Intelligence | PaliGemma 3B + 300M Action Expert | $\pi_0$ 采用 <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="沿近似直线速度场经少量 ODE 积分步生成连续动作块的方法">Flow Matching</a>（$H=50$, $K=10$）；FAST 版用 <a class="term-ref" href="/books/embodied-vla/glossary#fast_tokenizer" title="结合 DCT 频域压缩与 BPE 合并的动作块分词算法">DCT+BPE</a> 自回归 | 支持 50 Hz 灵巧折叠/装盒；搭配 <a class="term-ref" href="/books/embodied-vla/glossary#rtc" title="以前序动作块未执行前缀引导新块生成的异步拼接机制">RTC</a> 支持异步无停顿连续执行 | OpenPI (Apache-2.0)；确立 VLM + 独立连续动作专家的主流工程范式 | [第 5 章](/books/embodied-vla/chapters/chapter-05) · [第 6 章](/books/embodied-vla/chapters/chapter-06) · [第 17 章](/books/embodied-vla/chapters/chapter-17) |
| **$\pi_{0.5}$** | 2025.04 · Physical Intelligence | PaliGemma 骨架 + 分层子任务推理 | 异构数据 <a class="term-ref" href="/books/embodied-vla/glossary#co_training" title="混合通用图文问答与机器人轨迹训练防止泛化遗忘">协同训练</a> + 知识隔离（Stop-Gradient）：FAST 离散损失训 VLM，Flow Matching 训动作头 | 聚焦未见过真实家庭环境的开放世界长程移动操作泛化 | OpenPI 生态跟进；验证高层语义链、知识隔离与低层连续控制融合 | [第 7 章](/books/embodied-vla/chapters/chapter-07) · [第 8 章](/books/embodied-vla/chapters/chapter-08) · [第 13 章](/books/embodied-vla/chapters/chapter-13) |
| **$\pi^*_{0.6}$（RECAP）** | 2025.11 · Physical Intelligence | $\pi$ 系列 VLM + 连续动作专家 + 价值模型 | 优势条件真机强化学习（RECAP）：利用部署经验与人类纠错切片迭代改进策略 | 显著提升复杂长程操作（折纸盒、冲咖啡等）的吞吐量与鲁棒性 | 闭源技术报告；验证在线 RL 突破纯模仿学习上限的工程路径 | [第 8 章](/books/embodied-vla/chapters/chapter-08) · [第 15 章](/books/embodied-vla/chapters/chapter-15) |
| **$\pi_{0.7}$** | 2026.04 · Physical Intelligence | 多上下文条件通用 VLA 基座 | 万小时异构数据（示范 + 自主/失败轨迹 + 通用多模态），支持语言/子目标图/元数据条件引导 | 开箱即用的可控性与零样本组合泛化，可跨本体组合已有技能完成新任务 | 闭源前沿参考；代表 VLA 从“单任务微调”向“可引导通才”演进 | [第 8 章](/books/embodied-vla/chapters/chapter-08) |
| **GR00T N1 / N1.5 / N1.6** | 2025–2026 · NVIDIA | Eagle-2（N1/N1.5）→ Cosmos-2B 原生纵横比（N1.6）+ 16→32 层 DiT | <a class="term-ref" href="/books/embodied-vla/glossary#dual_system" title="解耦低频语义慢系统与高频连续动作快系统的分层架构">快慢双系统</a> + 本体专属投影路由；N1.5 引入 FLARE 未来对齐；N1.6 转向相对动作块 | Jetson Thor / RTX 4090 低延迟推理，覆盖桌面双臂至人形全身移动操作 | 开源权重与微调脚手架（NVIDIA 开放许可）；整合真实、人类视频与仿真三路数据 | [第 7 章](/books/embodied-vla/chapters/chapter-07) · [第 8 章](/books/embodied-vla/chapters/chapter-08) |
| **Gemini Robotics / 1.5** | 2025 · Google DeepMind | Gemini 原生多模态主干（含 ER 空间推理版与 On-Device 端侧版） | 3D 边界框与抓取轨迹理解；1.5 版引入 Thinking Before Acting 思维链与 Motion Transfer 跨本体迁移 | 兼顾云端长程推理与 On-Device 本地低延迟闭环，面向多构型与人形平台 | 闭源（早期合作伙伴与 API 形态）；代表原生多模态大模型直接下沉物理控制 | [第 7 章](/books/embodied-vla/chapters/chapter-07) · [第 8 章](/books/embodied-vla/chapters/chapter-08) |
| **SmolVLA** | 2025 · Hugging Face | SmolVLM-2 (~450M) 截断深层 + 轻量 Flow Matching 头 | 跳跃层特征提取 + 视觉 Token 像素重排压缩 + 异步执行队列 | 适配消费级 GPU 与边缘设备，单卡数小时即可完成微调并部署到真机 | Apache-2.0 原生集成 LeRobot；小算力团队与 SO-101 实践常用起点 | [第 18 章](/books/embodied-vla/chapters/chapter-18) · [第 23 章](/books/embodied-vla/chapters/chapter-23) |
| **Helix** | 2025 · Figure AI | 7B 开源 VLM（System 2, 7–9 Hz）+ 80M 视觉运动策略（System 1, 200 Hz） | 异步解耦双系统：S2 输出连续潜语义向量喂给 200 Hz S1 控制人形双臂与灵巧手 | 完整端上双 GPU 运行，实现 35-DoF 上半身高频协同抓取 | 闭源工业标杆；明确验证“慢语义潜向量 + 200 Hz 快伺服”的双系统工程分工 | [第 7 章](/books/embodied-vla/chapters/chapter-07) · [专题 C](/books/embodied-vla/topics/navigation-humanoid-wbc) |

---

## A.2 核心真机轨迹与人类视频数据集档案（第 9–12 章）

| 数据集 | 年份 / 机构 | 规模与本体覆盖 | 存储格式与模态 | 主要特点与使用注意事项 | 本书位置 |
| --- | --- | --- | --- | --- | --- |
| **Open X-Embodiment (OXE)** | 2023–2024 · DeepMind + 34 机构 | 1M+ 轨迹 · 22 种本体 · 60 个子集 | RLDS / TFDS（正逐步镜像至 Parquet） | 首个大规模跨本体联合预训练数据集；各子集的采样频率（3–50 Hz）、坐标系与画质差异较大，直接等权混训容易引发负迁移 | [第 8 章](/books/embodied-vla/chapters/chapter-08) · [第 13 章](/books/embodied-vla/chapters/chapter-13) |
| **DROID** | 2024 · Stanford / Berkeley 等 | 76K 轨迹（350h）· 564 真实场景 · 统一 Franka | RLDS + 立体三视角 RGB + 相机外参 | 场景多样性高，有助于缓解单一实验室桌面环境的过拟合；单臂构型固定，且部分批次存在遥操作 <a class="term-ref" href="/books/embodied-vla/glossary#idle_trimming" title="裁剪遥操作停顿零位移片段防止模型学会原地卡死">静止死区</a> | [第 9 章](/books/embodied-vla/chapters/chapter-09) · [第 10 章](/books/embodied-vla/chapters/chapter-10) |
| **BridgeData V2** | 2023 · UC Berkeley | 60K 轨迹 · WidowX 250 6-DoF · 24 个厨房环境 | TFDS / LeRobot 转换版 | 语言指令覆盖广、最常用的开源仿真-真机对照基准（SIMPLER 核心评估源之一）；但仅含固定低分辨率单/双视角 | [第 10 章](/books/embodied-vla/chapters/chapter-10) · [第 21 章](/books/embodied-vla/chapters/chapter-21) |
| **AgiBot World (Alpha/Beta)** | 2024–2025 · 智元机器人 | 1M+ 轨迹 · 双臂轮式/灵巧手 · 100+ 工业化场景 | 多目 RGB-D + 触觉/力矩 + 精细子任务标注 | 大规模流水线式真机采集的代表性数据集，覆盖双臂长程复杂操作；子集体量庞大，需按子任务切片并采用流式按需加载 | [第 9 章](/books/embodied-vla/chapters/chapter-09) · [第 10 章](/books/embodied-vla/chapters/chapter-10) |
| **LeRobot Community Hub** | 2024–2026 · Hugging Face 社区 | 数万个开源任务集 · SO-101 / ALOHA / Franka 等 | <a class="term-ref" href="/books/embodied-vla/glossary#lerobot_format" title="结合 Parquet 状态表、硬件解码 MP4 与 JSON 索引的具身数据存储格式">LeRobot v2/v3</a>（Parquet + MP4） | 生态格式统一、复现门槛较低；社区上传数据质量参差不齐，复用前应先通过第 10 章的物理一致性清洗流程 | [第 10 章](/books/embodied-vla/chapters/chapter-10) · [第 23 章](/books/embodied-vla/chapters/chapter-23) |
| **Ego4D / Ego-Exo4D** | 2022–2024 · Meta + 联盟 | 3,670h 第一视角 + 1,286h 同步多视角人类操作 | 原始视频 + 音频 + 3D 手部/眼动标注 | 缓解真机数据稀缺的重要视频语料，常用于 <a class="term-ref" href="/books/embodied-vla/glossary#latent_action" title="从无标注视频帧演化中自监督学习的紧凑动作表征">潜动作</a> 与 <a class="term-ref" href="/books/embodied-vla/glossary#world_model" title="给定历史观测与动作预测未来环境演化的生成式动力学模型">世界模型</a> 预训练；缺少关节力矩真值，且存在人机形态差异 | [第 12 章](/books/embodied-vla/chapters/chapter-12) · [专题 D](/books/embodied-vla/topics/world-models-sim2real) |

---

## A.3 开源训练、仿真与真机框架选型对照（第 11、18、19 章）

| 开源框架 | 核心定位与语言栈 | 工程优势 | 主要局限与注意事项 | 许可协议 |
| --- | --- | --- | --- | --- |
| **LeRobot (Hugging Face)** | 具身数据标准 + 采数/训练/真机推理一体化（PyTorch） | ACT、Diffusion、SmolVLA、$\pi_0$、HIL-SERL 全套接口统一，SO-101 / Koch / ALOHA 硬件开箱即用 | 极低延迟 C++ 实时伺服控制仍需外接底层控制器或 ROS 2 桥接 | Apache-2.0 |
| **OpenPI (Physical Intelligence)** | $\pi_0$ / $\pi_0$-FAST / $\pi_{0.5}$ 官方训练与推理栈（JAX / PyTorch） | 工程质量高，原生支持 <a class="term-ref" href="/books/embodied-vla/glossary#quantile_norm" title="用 1%-99% 分位数归一化连续动作以防毛刺压缩有效量程">分位数归一化</a>、FAST 分词、RTC 异步推理与 WebSocket 远程策略服务 | JAX 环境编译与显存配置上手门槛略高于纯 PyTorch，端侧嵌入式原生部署需额外导出 | Apache-2.0 |
| **NVIDIA Isaac Lab / Sim** | 高并发 GPU 刚体/柔体物理仿真 + 逼真光线追踪（PhysX 5） | 单卡数千环境并发、原生集成 MimicGen 与 GR00T 管线、支持高质量 3DGS 与域随机化渲染 | 显存占用与硬件门槛高（需 RTX / 数据中心 GPU），复杂软体接触调参周期长 | BSD-3 / Omniverse 许可 |
| **MuJoCo MJX / Playground** | 轻量、可微且高吞吐的刚体物理仿真器（JAX / C） | 接触力学数值稳定性好、单卡仿真吞吐高，是人形 WBC 强化学习与 Sim-to-Real 的常用平台 | 写实渲染能力弱于 Omniverse，视觉策略训练常需配合外部 3DGS 渲染器补足外观 | Apache-2.0 |
| **Genesis** | 统一多物理求解器（刚体/MPM 柔体/流体）+ 生成式仿真（Python） | 纯 Python 接口且并发吞吐高，适合可变形物体与多物理耦合的合成数据生成 | 生态工具链与真实工业机械臂 URDF/控制器插件仍在快速演进期 | Apache-2.0 |
| **ROS 2 + ros2_control** | 工业级机器人实时通信中间件与硬件抽象层（C++ / Python） | 确定性 DDS 零拷贝传输、严格生命周期节点、工业安全急停与多传感器时间同步标准 | 配置样板代码偏多，需配合实时内核（PREEMPT_RT）与精细 QoS 策略避免掉帧 | Apache-2.0 |

---

## A.4 代表模型端侧显存、推理延迟与微调算力横评（第 14、18 章）

以下口径以双视角 `224×224` 图像输入、BF16/FP16 常规推理与单任务 LoRA/全量微调为参照系（使用 TensorRT 与 INT8/W4A16 或 RTX 4090/Jetson Thor 上的 FP8 量化，以及视觉 Token 剪枝后，延迟还可进一步降低，详见 [第 18 章](/books/embodied-vla/chapters/chapter-18)）：

| 模型代表 | 权重显存（BF16） | 单次块推理 $T_{\text{infer}}$（RTX 4090） | 单次块推理 $T_{\text{infer}}$（Jetson AGX Orin 64GB） | 最低微调显存门槛（LoRA / 全量） |
| --- | --- | --- | --- | --- |
| **ACT / Octo-Base (~90M)** | ~0.2 GB | 4–12 ms | 12–28 ms | 8 GB / 12 GB（单消费卡） |
| **SmolVLA (~450M)** | ~1.0 GB | 12–25 ms | 35–65 ms | 12 GB / 24 GB（单消费卡） |
| **GR00T N1 (~2.2B)** | ~4.5 GB | 25–45 ms | 75–120 ms（INT8 / W4A16 + TRT 可压至 < 60 ms） | 24 GB / 48 GB（单卡或 2×A100） |
| **$\pi_0$ (~3.3B, $K=10$)** | ~6.6 GB | 35–65 ms | 95–155 ms（配合 RTC 异步稳跑 50 Hz） | 24 GB / 80 GB（单卡 LoRA 或 8×H100） |
| **OpenVLA-OFT (7B)** | ~14.5 GB | 45–80 ms（并行分块） | 140–240 ms（须 INT8 / W4A16 量化） | 40 GB / 4×80 GB |

---

## A.5 开源复现与工程部署的四项核查要点

综合上述模型与框架，2025–2026 年主流 VLA 工程栈大致收敛为“**2B–7B 预训练 VLM 负责 <a class="term-ref" href="/books/embodied-vla/glossary#visual_grounding" title="将自然语言指令准确对应到图像像素或三维空间坐标的能力">视觉定位</a> + 80M–300M 连续动作专家输出高频动作块 + LeRobot 统一数据格式**”。复用开源模型或数据集前，建议重点核查以下四项：

1. **动作归一化统计量（`norm_stats.json`）绑定**：微调与真机部署必须严格使用同一份训练集分位数统计文件；误把预训练 OXE 的统计量套到自有真机关节角上，上电执行时极易触发剧烈的关节越界动作。
2. **图像预处理与坐标系手性对齐**：OpenVLA、$\pi_0$ 与 SmolVLA 在中心裁剪（Center Crop）vs 保持纵横比黑边填充（Letterbox）、BGR/RGB 通道顺序及末端相对增量坐标系方向上各有约定，错一项即导致抓取稳定偏移 3–5 cm。
3. **权重与上游数据许可审计**：部分开源仓库代码挂 Apache-2.0，但模型权重或部分子数据集附带非商用研究条款（NC）或特定硬件限制，进入商业产线前须做合规清查。
4. **真机安全门禁先于模型加载**：任何外部下载权重首次上机前，必须经 [真机采集、标定与上机安全检查清单](/books/embodied-vla/toolkit/deployment-checklist) 完成空跑与限速验证。

---

## A.6 按研发阶段与算力预算的落地选型矩阵

| 研发场景与预算档位 | 推荐 VLA 主干与动作头 | 推荐数据与仿真栈 | 目标硬件与推理形态 | 优先精读章节 |
| --- | --- | --- | --- | --- |
| **高校入门 / 个人首套闭环**（硬件 < 1 万元，单卡 4090） | ACT（纯单任务基线）→ SmolVLA（语言泛化） | SO-101 主从遥操作（50–100 条）+ LeRobot v3 | 单张 RTX 4090 / Orin Nano，本地 30–50 Hz 闭环 | [第 9–10 章](/books/embodied-vla/chapters/chapter-09) · [第 23 章](/books/embodied-vla/chapters/chapter-23) |
| **实验室多任务与算法创新**（1–8×H100 / A100） | OpenVLA-OFT 或 OpenPI（$\pi_0$ / $\pi_0$-FAST） | DROID / BridgeV2 预训练权重 + 自采 200–500 条微调 | RTX 4090 / AGX Orin，搭配异步 <a class="term-ref" href="/books/embodied-vla/glossary#rtc" title="以前序动作块未执行前缀引导新块生成的异步拼接机制">RTC</a> 队列 | [第 5–6 章](/books/embodied-vla/chapters/chapter-05) · [第 14 章](/books/embodied-vla/chapters/chapter-14) · [第 17 章](/books/embodied-vla/chapters/chapter-17) |
| **高可靠性工业/商用桌面原型**（成功率目标 > 95%） | $\pi_0$ / GR00T N1 + <a class="term-ref" href="/books/embodied-vla/glossary#hil_serl" title="结合少量示范与人类实时纠错的高样本效率真机在线 RL 框架">HIL-SERL</a> / <a class="term-ref" href="/books/embodied-vla/glossary#hg_dagger" title="策略自主运行、人类按门控接管纠偏的在线模仿学习方法">HG-DAgger</a> | 真机精标 + Isaac Lab / MimicGen 增广 + 线上人机纠偏迭代 | TensorRT（4090/Thor FP8 或 Orin INT8）加速 + ROS 2 实时阻抗控制与安全急停保护 | [第 15–16 章](/books/embodied-vla/chapters/chapter-15) · [第 18–20 章](/books/embodied-vla/chapters/chapter-18) |
| **双臂移动操作与人形研发**（跨本体长程任务） | GR00T N1 / $\pi_{0.5}$ 快慢双系统 + 底层 WBC | 多本体混合预训练 + 人类视频潜动作 + MuJoCo MJX RL | 双 Orin 或单 Jetson Thor 隔离 L3/L2 与 500 Hz L1 | [第 7–8 章](/books/embodied-vla/chapters/chapter-07) · [专题 C](/books/embodied-vla/topics/navigation-humanoid-wbc) |

::: tip 快速定位一手复现入口
如果目标是**在一周内完成首条真实机械臂闭环部署**，建议直接从 **LeRobot + SO-101 + SmolVLA** 入手（参见 [第 23 章](/books/embodied-vla/chapters/chapter-23)）；如果目标是**搭建团队通用的双臂 VLA 研发管线**，可以以 **OpenPI（$\pi_0$）+ RTC + HG-DAgger** 为主体框架，并配合 [第 21 章](/books/embodied-vla/chapters/chapter-21) 的真机统计评测协议检验每次迭代的实际提升。
:::
