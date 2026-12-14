# 术语表

正文首次出现的专业术语均链接至本页；将鼠标悬停在带虚线下划线的术语上即可查看精简释义。

[核心公式、坐标系与延迟估算速查表](/books/embodied-vla/toolkit/formulas-and-ledgers) · [真机采集、标定与上机安全检查清单](/books/embodied-vla/toolkit/deployment-checklist) · [最小可运行 Python VLA 工具箱](/books/embodied-vla/toolkit/reference-code)

## 视觉-语言-动作模型（Vision-Language-Action, VLA） {#vla}

以预训练视觉-语言大模型（VLM）为感知与语义规划主干，直接融合多视角图像观测 $\mathbf{o}_t$、本体状态 $\mathbf{q}_t$ 与自然语言指令 $\ell$，端到端输出机器人控制动作或动作块 $\mathbf{a}_{t:t+H}$ 的具身通用策略范式。

常见写法：`VLA`、`视觉-语言-动作模型`、`Vision-Language-Action`。

## 本体感知状态（Proprioception） {#proprioception}

机器人内部传感器实时反馈的自身物理构型与受力状态向量 $\mathbf{q}_t \in \mathbb{R}^{d_q}$，通常包含各关节角、关节角速度、末端位姿、夹爪开合度以及关节力矩或六维力/力矩读数。

常见写法：`本体感知`、`Proprioception`、`关节本体状态`。

## 三维特殊欧氏群（$\mathrm{SE}(3)$） {#se3}

描述三维空间刚体位姿（3D 旋转矩阵 $\mathbf{R} \in \mathrm{SO}(3)$ 与 3D 平移向量 $\mathbf{t} \in \mathbb{R}^3$）的李群，常表示为 $4\times 4$ 齐次变换矩阵，是机械臂基座、末端执行器与多目相机坐标系之间刚体变换的数学基础。

常见写法：`SE(3)`、`齐次刚体变换`、`末端 6D 位姿`。

## 6D 连续旋转表征（Rot6D） {#rot6d}

由 Zhou 等（2019）提出的无奇异点三维旋转表示法：取旋转矩阵 $\mathbf{R} \in \mathrm{SO}(3)$ 的前两列共 6 个实数作为网络输出，再经 Gram-Schmidt 正交化与叉积唯一重构合法旋转矩阵，规避欧拉角万向锁与四元数双倍覆盖（$\mathbf{q} \equiv -\mathbf{q}$）不连续问题。

常见写法：`Rot6D`、`6D 旋转表征`、`连续 6D 旋转`。

## 增量动作空间（Delta Action） {#delta_action}

策略不直接预测全局绝对关节角或绝对世界坐标，而是输出相对当前本体状态或当前末端坐标系的单步位移增量 $\Delta \mathbf{a}_t$（如 $\Delta \mathbf{p}, \Delta \mathbf{R}, g$）；相比绝对动作空间，对相机外参漂移和初始位姿变化更具局部泛化性，但需搭配高频闭环防止累积漂移。

常见写法：`Delta Action`、`增量动作`、`相对位姿动作`。

## 累积误差与协变量偏移（Compounding Error / Covariate Shift） {#compounding_error}

在纯离线行为克隆（BC）中，策略执行时产生的微小预测误差会将机器人推离专家示范分布，触发更大的分布外（OOD）预测偏差并呈二次方级放大（误差上界 $O(\epsilon T_{\text{ep}}^2)$），最终导致抓取偏离或任务失败的现象。

常见写法：`累积误差`、`Compounding Error`、`协变量偏移`。

## 动作分块（Action Chunking） {#action_chunking}

策略在每个推理时刻不再只预测单步动作，而是一次性输出未来连续 $H$ 步的动作序列块 $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times d_a}$（如 ACT、Diffusion Policy、$\pi_0$）。分块既缩短了有效决策视野以抑制累积误差，又可建模多峰演示轨迹并摊薄大模型推理延迟。

常见写法：`Action Chunking`、`动作分块`、`动作块`。

## 闭环控制时间预算（Control Loop Budget） {#control_loop_budget}

真机闭环控制中，单周期内传感器采帧同步（$T_{\text{sense}}$）、策略推理（$T_{\text{infer}}$）、通信队列传输（$T_{\text{comm}}$）与底层伺服解算（$T_{\text{ctrl}}$）之和，必须控制在执行周期 $\Delta t_{\text{exec}} = 1/f_{\text{ctrl}}$（或异步前瞻窗口）以内的端到端延迟预算约束。

常见写法：`闭环控制时间预算`、`Control Loop Budget`、`延迟预算`。

## 视觉空间定位（Visual Grounding） {#visual_grounding}

将自然语言指令中的物体语义、属性与空间关系（如“红色杯子左侧的蓝色积木”）准确对应到图像二维像素坐标、掩码或三维物理坐标 $(x, y, z)$ 的跨模态感知能力，是 VLA 实现跨物体泛化的基础能力。

常见写法：`Visual Grounding`、`视觉定位`、`空间指代理解`。

## 动作词元化（Action Tokenization） {#action_tokenization}

将连续的多维机器人控制信号离散映射为有限词表内的整数 Token 序列，从而让自回归 VLM 能够以统一的下一个词元预测（Next-Token Prediction）交叉熵目标联合训练文本与动作的编码方法。

常见写法：`Action Tokenization`、`动作分词`、`动作 Token 化`。

## 频域动作分词器（FAST, Frequency-space Action Sequence Tokenization） {#fast_tokenizer}

Physical Intelligence 提出的动作块无损/低损压缩分词算法：先对连续动作块沿时间轴执行离散余弦变换（DCT）将平滑轨迹能量集中到低频系数，再经标度量化与字节对编码（BPE）合并高频运动基元，在高控制频率下比逐维均匀分箱压缩率提升 5–10 倍。

常见写法：`FAST`、`FAST 分词器`、`DCT+BPE 动作编码`。

## 扩散策略（Diffusion Policy） {#diffusion_policy}

由 Chi 等（2023）提出，将机器人动作块生成建模为视觉观测条件下的去噪扩散概率模型（DDPM/DDIM）；通过多步迭代去噪从高斯噪声采样连续动作块，天然支持多模态动作分布（如绕过障碍物的左/右两条等价路径）而不会发生均方误差平均塌缩。

常见写法：`Diffusion Policy`、`扩散策略`。

## 流匹配动作生成（Flow Matching） {#flow_matching}

通过学习将高斯先验分布沿近似直线传输路径映射到目标动作分布的条件速度场 $\mathbf{v}_\theta(\mathbf{a}^\tau, \tau \mid \mathbf{o}_t, \mathbf{q}_t, \ell)$ 的连续生成范式（如 $\pi_0$、GR00T N1）；推理时只需少量 Euler/Heun ODE 积分步（常取 $K_{\text{denoise}} = 5\text{–}10$ 步）即可生成亚毫米级平滑动作块，显著快于传统多步扩散。

常见写法：`Flow Matching`、`流匹配`、`条件速度场`。

## 快慢双系统架构（Dual-System: System 2 + System 1） {#dual_system}

将具身智能解耦为低频、强语义的慢系统（System 2，多模态大模型以 1–5 Hz 执行场景理解、长程任务拆解与隐状态/子目标输出）和高频、低延迟的快系统（System 1，轻量连续动作专家或运动控制器以 30–200 Hz 闭环执行精细操作）的分层协同范式（如 Helix、GR00T N1、$\pi_{0.5}$）。

常见写法：`快慢双系统`、`Dual-System`、`System 2 + System 1`。

## 跨本体学习与对齐（Cross-Embodiment） {#cross_embodiment}

在同一套 VLA 模型与训练框架下联合利用多种自由度、构型、相机视角与动作空间迥异的机器人数据（如单臂 Franka、双臂 ALOHA、移动操作底盘与人形机器人），通过动作空间补零/掩码、本体提示词或独立投影头共享通用感知与操作先验的方法。

常见写法：`Cross-Embodiment`、`跨本体`、`跨构型泛化`。

## 真机遥操作（Teleoperation） {#teleoperation}

由人类操作员借助主从同构机械臂（如 ALOHA / GELLO / SO-101 Leader-Follower）、VR 手柄、动作捕捉手套或外骨骼实时驱动真实机器人完成物理操作，并同步录制多视角图像、本体状态与控制动作示范轨迹的数据采集方式。

常见写法：`遥操作`、`Teleoperation`、`主从臂数采`。

## 手眼标定（Hand-Eye Calibration） {#hand_eye_calibration}

求解机器人基座坐标系、末端执行器坐标系与相机光心坐标系之间刚体变换矩阵 $\mathbf{T} \in \mathrm{SE}(3)$ 的几何标定过程（分为眼在手外 Eye-to-Hand 与眼在手上 Eye-in-Hand 两类，核心求解 $\mathbf{A}\mathbf{X} = \mathbf{X}\mathbf{B}$），是 3D 视觉注入与跨机位迁移的精度前提。

常见写法：`手眼标定`、`Hand-Eye Calibration`、`外参标定`。

## LeRobot 数据集格式（LeRobot Format） {#lerobot_format}

Hugging Face LeRobot 生态推行的具身数据存储格式标准（v2/v3）：将高频状态、动作与时间戳列存为 Apache Parquet 表，将多视角同步视频压缩为硬件可解码的 MP4/AV1 视频流，并以轻量 JSON 元数据记录帧索引、统计分位数与任务描述，兼顾高压缩比与流式随机寻址。

常见写法：`LeRobot 格式`、`LeRobot Format`、`Parquet+MP4 具身格式`。

## 静止死区裁剪（Idle Trimming） {#idle_trimming}

在具身轨迹清洗中自动检测并剔除遥操作员思考停顿、换手或未触碰手柄导致的连续近似零位移片段（如连续多帧 $\lVert \Delta \mathbf{a}_t \rVert < \varepsilon$ 且夹爪无变化），防止行为克隆策略把“原地僵直不动”学成高概率模态。

常见写法：`静止死区裁剪`、`Idle Trimming`、`死区过滤`。

## 域随机化（Domain Randomization） {#domain_randomization}

在物理仿真训练与合成数据生产中，于可控先验分布内系统性随机扰动视觉因子（材质纹理、HDRI 光照、相机外参微抖、干扰物）与动力学因子（摩擦系数、质量质心、关节阻尼、控制延迟），以迫使策略学到对真实环境摄动鲁棒的不变特征。

常见写法：`域随机化`、`Domain Randomization`、`DR`。

## 实到仿重建（Real-to-Sim） {#real_to_sim}

利用多视角重建、3D Gaussian Splatting（3DGS）、网格/铰接体识别与系统辨识（System Identification），将真实场景的几何外观、物体物理属性与机械臂动力学参数重构到物理仿真器中，以支撑低成本仿真增广与策略上机前预评测的管线。

常见写法：`Real-to-Sim`、`实到仿`、`数字孪生重建`。

## 潜动作表征（Latent Action） {#latent_action}

无需真实关节动作标签，直接从无标注人类操作视频的相邻帧变换 $(\mathbf{o}_t, \mathbf{o}_{t+k})$ 中通过逆动力学瓶颈与向量量化自监督学得的紧凑离散/连续变化表征 $\mathbf{z}_t$（如 LAPA、Genie、UniVLA），用于将大规模互联网视频纳入具身预训练，缓解真机标注数据稀缺的问题。

常见写法：`潜动作`、`Latent Action`、`无监督动作表征`。

## 物理世界模型（World Model） {#world_model}

给定历史观测与候选动作（或语言意图），在像素空间或潜空间预测未来物理环境演化 $\hat{\mathbf{o}}_{t+1:t+K}$ 的生成式动力学模型；在具身工程中既可作为动作条件神经仿真器执行策略评测与合成回放，也可用于前瞻想象规划（MPC / Planning）。

常见写法：`世界模型`、`World Model`、`神经仿真器`。

## 图文-动作协同训练（Co-Training） {#co_training}

在 VLA 预训练或微调阶段，将机器人多模态控制轨迹与大规模通用图文问答、目标检测、空间指代（VQA / Grounding）等网络多模态语料按受控配比混合训练，以防止模型在适应少量狭窄桌面场景时丢失 VLM 原生开放世界语义与指令泛化能力。

常见写法：`协同训练`、`Co-Training`、`图文联合训练`。

## 分位数动作归一化（Quantile Normalization） {#quantile_norm}

使用训练集每个动作维度的 1% 与 99% 分位数（而非极值 min/max 或易受偏态干扰的均值方差）将连续动作线性映射至 $[-1, 1]$ 并截断离群点的预处理规范（见 OpenVLA / $\pi_0$），可防止个别传感器毛刺或极端奇异帧大幅压缩正常操作区间的有效分辨率。

常见写法：`分位数归一化`、`Quantile Normalization`、`1%-99% 归一化`。

## 人在回路真机强化学习（HIL-SERL） {#hil_serl}

由 Luo 等（2024）提出的面向真机高样本效率的在线强化学习框架（Human-in-the-Loop Sample-Efficient Robotic RL）：结合少量专家示范预热、人类实时纠错介入缓冲区、视觉分类器奖励与高更新比（UTD）Actor-Critic 训练，通常可在 1–2.5 小时真机交互内将精细接触操作任务的成功率提升至接近 100%。

常见写法：`HIL-SERL`、`真机在线 RL`、`人在回路强化学习`。

## 人类门控数据集聚合（HG-DAgger） {#hg_dagger}

Human-Gated DAgger：让已部署策略在真机上自主运行，人类监督员仅在策略即将偏离安全边界或进入失败状态时按下门控键接管纠偏，并将纠偏片段增量加入训练集持续迭代的在线模仿学习方法，能够以较少人工干预显著缓解长尾协变量偏移。

常见写法：`HG-DAgger`、`人类门控纠偏`、`在线接管模仿学习`。

## 时间集成（Temporal Ensembling） {#temporal_ensembling}

针对动作分块策略在相邻推理周期产生的重叠动作预测，对同一目标时刻 $t$ 的历史多批候选动作按指数衰减权重 $w_i = \exp(-m \cdot i)$ 加权平均的平滑机制（源自 ACT）；它能有效抑制跨块切换时的跳变抖动，但在多模态分叉场景下可能混合两条互斥路径导致折中碰撞。

常见写法：`Temporal Ensembling`、`时间集成`、`指数加权平滑`。

## 实时异步动作块拼接（Real-Time Chunking, RTC） {#rtc}

Physical Intelligence 提出的异步推理-执行同步机制：当策略因单次推理耗时 $T_{\text{infer}}$ 跨越 $d_{\text{inf}} = \lceil T_{\text{infer}} / \Delta t_{\text{exec}} \rceil$ 个控制步而无法在单周期内完成时，机器人在后台继续执行旧动作块的前缀，同时新动作块推理以旧块未执行的剩余前缀为软引导/修复条件（Inpainting / Guided Flow），在避免停顿的同时降低轨迹切换时的加加速度（Jerk），实现平滑过渡。

常见写法：`RTC`、`Real-Time Chunking`、`异步动作块拼接`。

## 屋顶线性能模型（Roofline Model） {#roofline}

以算术强度（Arithmetic Intensity，每字节访存对应的浮点运算次数 FLOPs/Byte）为横轴、硬件可达吞吐为纵轴的硬件瓶颈分析模型；用于界定端侧 VLA 推理中各算子（如 Vision Encoder 卷积/GEMM 与自回归/小批量动作头）究竟受限于芯片算力上限（Compute-bound）还是显存带宽上限（Memory-bound）。

常见写法：`Roofline`、`屋顶线模型`、`算力-带宽瓶颈分析`。

## 阻抗控制（Impedance Control） {#impedance_control}

不强行追求无限刚性的绝对位置跟踪，而是通过软件在末端或关节空间建立虚拟弹簧-阻尼-惯性动力学关系 $\mathbf{F} = \mathbf{K}_p \Delta \mathbf{x} + \mathbf{K}_d \Delta \dot{\mathbf{x}}$ 的柔顺控制范式；让机械臂在插孔、擦拭、推门等接触丰富任务中既能稳健施力，又能在发生意外碰触时柔顺让位避免损坏硬件。

常见写法：`阻抗控制`、`Impedance Control`、`柔顺力控`。

## 真机安全包络（Safety Envelope） {#safety_envelope}

在高层神经网络策略与底层电机驱动之间独立运行的确定性安全防护层，通过硬编码的笛卡尔工作空间限位、关节位置/速度/加速度/力矩钳位、看门狗心跳超时保护与硬件级急停开关（E-Stop）构成多层防护，确保即使 VLA 输出异常指令也不会引发设备碰撞损坏或人员伤害。

常见写法：`安全包络`、`Safety Envelope`、`上机安全防护层`。

## 仿实鸿沟（Sim-to-Real Gap） {#sim_real_gap}

物理仿真环境与真实物理世界在外观渲染（反光、透明材质、传感器噪声）及接触动力学（柔性形变、微滑移、齿轮背隙、线缆阻力、通信延迟）上的系统性分布偏差，是纯仿真策略直接迁移至真机时成功率骤降的根本原因。

常见写法：`Sim-to-Real Gap`、`仿实鸿沟`、`虚实迁移落差`。

## 灵巧手运动重定向（Dexterous Retargeting） {#dexterous_retargeting}

将人类手部三维姿态（如视觉估计或动捕手套输出的 MANO 21 关键点骨架）通过几何优化映射为不同自由度、指长比例与运动学结构的多指机械灵巧手关节角目标（如 Allegro、Shadow、Leap、Inspire Hand）的算法，需重点保持指尖相对捏取位置与接触闭合语义不变。

常见写法：`灵巧手重定向`、`Dexterous Retargeting`、`人手-灵巧手映射`。

## 人形全身控制（Whole-Body Control, WBC） {#wbc}

针对高自由度（通常 25–45 DoF）浮动基座人形或轮足机器人，在严格满足零力矩点/质心平衡、足端摩擦锥与关节力矩约束的前提下，协同控制下肢行走站立与上肢双臂末端操作的底层高频控制架构（经典优化 QP/MPC 或强化学习 Sim-to-Real 跟踪策略，常运行于 50–500 Hz）。

常见写法：`WBC`、`全身控制`、`Whole-Body Control`。
