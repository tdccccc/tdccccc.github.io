# 专题 C：移动操作、VLN 与人形全身控制 WBC

<p class="chapter-summary">将 VLA 从固定桌面工作站扩展到开放活动空间，介绍轮式移动操作、视觉语言导航（VLN）与 3D 语义场景图记忆、人形机器人“高层 VLA 语义与操作规划 × 底层 50–500 Hz 全身控制（WBC）”的分层接口、Sim-to-Real 跟踪训练方法以及机载算力与功耗预算。</p>

固定基座机械臂（Franka / ALOHA）的工作半径通常不超过 0.85 米，所有任务物体都在相机视野内触手可及。一旦进入家庭厨房、医院配药、商超理货或柔性产线，机器人必须跨越房间寻找目标、推门避障、蹲下拾取地面杂物，同时维持自身动态平衡。这要求 <a class="term-ref" href="/books/embodied-vla/glossary#vla" title="融合视觉、语言与本体感知并端到端输出机器人动作的模型范式">VLA</a> 从静态桌面的手眼协调扩展为**大范围移动导航（VLN）、移动操作（Mobile Manipulation）与人形全身控制（<a class="term-ref" href="/books/embodied-vla/glossary#wbc" title="在满足平衡与力矩约束下协同控制上下肢的底层高频控制架构">WBC</a>）**相结合的分层系统。本专题与 [第 7 章](/books/embodied-vla/chapters/chapter-07) 快慢双系统、[第 8 章](/books/embodied-vla/chapters/chapter-08) 跨本体对齐及 [第 19 章](/books/embodied-vla/chapters/chapter-19) 底层控制架构直接衔接。

---

## C.1 三类具身平台对比：自由度、稳定性与控制分层

| 具身形态 | 代表硬件平台 | 典型自由度 | 动力学稳定性与安全风险 | 推荐分层控制架构 |
| --- | --- | --- | --- | --- |
| **固定桌面单/双臂** | Franka / UR5e / ALOHA / SO-101 | 7–14 DoF | 静态稳定；碰撞风险局限于桌面临近区域 | 单层 VLA 动作块（20–50 Hz）+ 底层关节/阻抗伺服 |
| **轮式移动操作（MM）** | Mobile ALOHA / TidyBot++ / AgiBot G1 | 3 底盘 + 14 双臂 + 升降/头部（~20 DoF） | 准静态稳定；急停或重物伸臂需防倾覆与底盘碰撞 | 导航规划/VLN + 上下身联合 VLA（10–30 Hz）+ 底盘里程计闭环 |
| **双足人形机器人** | Unitree G1 / Figure 02 / Tesla Optimus / GR-1 | 25–45 DoF（含双腿 12 + 腰颈 + 双臂 + 灵巧手） | **本质欠驱动与动态不稳定**；单步失衡即整机倾倒毁损 | 严格解耦：高层 VLA（5–30 Hz 末端/速度指令）× 底层 WBC（50–500 Hz 平衡跟踪） |

---

## C.2 视觉语言导航（VLN）与开放词汇空间记忆

当指令变为“去客厅茶几上把那副黑色眼镜拿回书房充电座”，目标物体在当前时刻完全不在画面中，纯反应式短视窗 VLA（仅看最近 $k$ 帧图像）会原地茫然打转。工业界形成两条互补路线：

1. **显式 3D 语义拓扑图 + 工具化导航（Modular / Hybrid）**：利用 RGB-D SLAM 构建三维地图，结合开放词汇检测器（Grounded-SAM / SigLIP）与 VLM 摘要维护轻量 **3D 语义场景图（如 ConceptGraphs / Clio）**，记录房间拓扑节点与物体持久坐标。当 System 2 规划器收到跨房间指令时，先检索场景图生成航路点，由经典局部避障规划器（Nav2 / MPPI）驱动底盘抵达目标工位，再切换至局部 VLA 执行精细操作。
2. **端到端导航 VLA（NavVLA / NaVILA / Mobility VLA）**：将历史关键帧按视觉显著性抽帧压缩为长时序视觉记忆 Token，直接由 VLM 输出连续航点或底盘线速度/角速度指令 $(v_x, v_y, \omega_z)$。其优势是能直接理解“绕过地上刚洒的咖啡、从椅子缝隙穿过去”等开放语义约束，但在超大建筑（> 500 $\text{m}^2$）中仍需结合拓扑记忆库控制 KV Cache 显存膨胀（呼应 [《LLM 推理工程》](/books/llm-inference/) 长上下文调度）。

---

## C.3 移动操作的底盘协同与里程计漂移抑制

在轮式移动操作（如开门、推车、从灶台端锅到水槽）中，将“先导航停车”与“再固定做机械臂操作”机械拆分往往容易失败——例如推开一扇带弹簧铰链的门时，底盘必须与机械臂实时同步画弧前进。工程落地有三项核心设计：

- **上下身统一增量动作空间**：将底盘平面速度指令 $(v_x, v_y, \omega_z)$ 与双臂相对末端位姿 <a class="term-ref" href="/books/embodied-vla/glossary#delta_action" title="输出相对当前状态单步增量的动作空间">Delta Action</a> 打包进同一动作块 $\mathbf{a}_{t:t+H} \in \mathbb{R}^{H \times (3 + 14)}$，由同一个 Flow Matching / ACT 策略端到端联合预测，自然学会“边伸手、边微调底盘站位”的全身协同。
- **浮动基座坐标链与里程计解耦**：在移动与人形平台上，末端在世界坐标系中的真实位姿由移动底盘/骨盆的浮动基座变换 $\mathbf{T}_{\text{world}}^{\text{base}}(t) \in \mathrm{SE}(3)$ 与上肢正运动学 $\mathbf{T}_{\text{base}}^{\text{ee}}(\mathbf{q}_t)$ 串联决定：

$$
\mathbf{T}_{\text{world}}^{\text{ee}}(t) = \mathbf{T}_{\text{world}}^{\text{base}}(t)\,\mathbf{T}_{\text{base}}^{\text{ee}}(\mathbf{q}_t), \qquad
\mathbf{T}_{\text{base}}^{\text{obj}} = \mathbf{T}_{\text{base}}^{\text{cam}}(\mathbf{q}_{\text{neck}})\,\mathbf{T}_{\text{cam}}^{\text{obj}}
$$

由于 $\mathbf{T}_{\text{world}}^{\text{base}}(t)$ 随行走打滑必然存在厘米级 SLAM 漂移，**不应让 VLA 预测世界坐标绝对点位**；而应将所有上肢动作定义在**当前躯干/骨盆局部坐标系**（或当前末端局部系）下，仅依赖实时腕部与经过精确 <a class="term-ref" href="/books/embodied-vla/glossary#hand_eye_calibration" title="求解机器人基座、末端与相机坐标系刚体变换矩阵的标定过程">手眼标定</a> 的头部相机闭环对齐 $\mathbf{T}_{\text{base}}^{\text{obj}}$，从而避免全局里程计漂移对末端操作精度的直接影响。
- **动态停靠可达性裕度**：当底盘从导航切入操作前，目标物体往往落在机械臂工作空间边缘（容易触碰奇异点或逆运动学无解）；应在切入阶段保留 15–25 cm 的站位裕度并允许 VLA 在操作中微调底盘。

### 移动操作高频失败模式速查

| 故障现象 | 根因定位 | 工程解决措施 |
| --- | --- | --- |
| 底盘刚刹停就抓空 3–5 cm | 底盘急刹引发车体俯仰晃动与相机外参瞬态偏移 | 导航末段加 S 型加减速平滑；引入 200 ms 稳态阻尼等待或腕部视觉实时伺服 |
| 拉抽屉/开门到一半卡死过载 | 底盘固定不动，机械臂到达工作空间边界奇异点 | 启用上下身联合动作块，或底层导纳控制器将末端超阈拉力自动映射为底盘后退速度 |
| 跨房间后忘记目标在桌面上何处 | 纯短视窗 VLA 缺乏持久空间记忆 | 维护轻量 3D 语义场景图并在 System 2 子任务提示词中注入局部地标锚点 |

---

## C.4 人形全身控制（WBC）：三层分层接口与 RL 跟踪训练

直接用 3B/7B VLM 以 20 Hz 端到端预测人形机器人全部 35 个关节的目标角度或力矩，在控制频率和稳定性上都不可行：VLM 单次推理通常耗时 40–100 ms（对应 10–25 Hz），而双足人形倒立摆的失稳时间常数仅约 200–300 ms，一次 P99 尾延迟就足以导致整机倾倒。

因此，当前主流人形系统（Helix、GR00T N1、HumanPlus、ExBody2、OmniH2O、TWIST）普遍采用 **<a class="term-ref" href="/books/embodied-vla/glossary#dual_system" title="解耦低频语义慢系统与高频连续动作快系统的分层架构">快慢双系统</a> + 底层 <a class="term-ref" href="/books/embodied-vla/glossary#wbc" title="在满足平衡与力矩约束下协同控制上下肢的底层高频控制架构">WBC</a>** 的三层分层接口：

| 层次 | 典型频率 | 模型/求解器形态 | 输入与输出接口契约 |
| --- | --- | --- | --- |
| **L3 语义规划层（System 2）** | 1–5 Hz | 预训练 VLM（多视角图 + 长程语言任务） | 输出当前子目标文本、空间关键点或连续语义潜向量 $\mathbf{z}_{\text{sem}}$ |
| **L2 操作策略层（System 1 / VLA）** | 20–50 Hz | 轻量 Flow Matching / Diffusion 动作专家 | 输入视觉 + 本体状态 + $\mathbf{z}_{\text{sem}}$；输出**底盘/骨盆速度与高度 $(v_x, v_y, \omega_z, h_{\text{pelvis}})$ + 上肢双臂/灵巧手末端目标 $\mathbf{T}_{\text{L/R}} \in \mathrm{SE}(3)$** |
| **L1 全身运动控制层（WBC）** | 50–500 Hz | 仿真大规模 RL 跟踪策略（PPO + 域随机化）或经典模型预测控制（MPC + QP） | 输入 L2 目标指令 + IMU 角速度/姿态 + 全身关节编码器；在满足质心零力矩点（ZMP）、足端摩擦锥与力矩上限下，实时解算全部下肢与腰臂关节目标及 PD 力矩 |

### L1 RL-WBC 仿真跟踪策略的典型训练配置

在 Isaac Lab 或 MuJoCo MJX 上单卡并发 4,096 个环境训练一套稳健的 L1 人形全身跟踪器，关键不在于网络规模（通常仅需 3 层 MLP 或轻量 LSTM，推理 < 0.8 ms），而在于**参考轨迹覆盖与奖励函数正则**：
1. **跨源参考姿态混合**：将人类动捕库（AMASS）经运动学重定向为机器人全身参考动作，再叠加大量“蹲起、转身、单手伸远、双手负重”合成指令，确保 L2 发出任意合法上肢末端位姿时 L1 都见过对应平衡姿态。
2. **复合奖励与强域随机化**：奖励函数平衡四项——**骨盆速度/高度跟踪 + 上肢末端 $\mathrm{SE}(3)$ 跟踪 + 关节加速度/力矩平滑惩罚 + 足端轻柔落地正则**；物理端对地面摩擦（0.2–1.5）、连杆质量（±15%）、电机 PD 增益、IMU 偏置、动作传输延迟（10–30 ms）以及**双手随机外力脉冲（0–50 N）**施加大范围 <a class="term-ref" href="/books/embodied-vla/glossary#domain_randomization" title="在仿真中随机扰动视觉与动力学因子以增强真机鲁棒性的方法">域随机化</a>。

---

## C.5 机载算力功耗预算与人形上机四项安全约束

移动与人形平台无法拖着机柜电源线走遍房间，三层策略必须在有限机载电池热设计功耗（TDP）下严格隔离 CPU/GPU 资源，杜绝高层 VLM 抢占底层 WBC 实时算力（联动 [第 18 章](/books/embodied-vla/chapters/chapter-18) 与 [第 20 章](/books/embodied-vla/chapters/chapter-20)）：

| 机载硬件配置 | 整机计算 TDP | 推荐分层部署切分 | 故障隔离与实时保障 |
| --- | --- | --- | --- |
| **双 Jetson AGX Orin 64GB（分离式）** | 2 × 50–60 W | 卡 A 跑 L3 VLM + L2 Action Expert；卡 B 独占 L1 WBC（500 Hz）+ SLAM + 安全看门狗 | 物理硬件隔离；即便卡 A 发生 OOM 或崩溃，卡 B 在 20 ms 内接管并原地稳站 |
| **单 Jetson Thor（下一代统一计算）** | 75–130 W | GPU MIG / 独立算力分区隔离 L3/L2 FP8 TensorRT 推理；实时核（PREEMPT_RT）独占 L1 WBC | 省去跨板网口通信延迟，须通过 cgroups/CUDA Stream 优先级确保 L1 周期抖动控制在 0.5 ms 以内 |

**移动与人形部署的四项关键要求**：
1. **上肢负载扰动在线适应**：人形机器人空手站立与双手拎起 3 kg 重物时，质心前移数厘米；未做负载域随机化的 L1 策略一抓重物即前扑。
2. **头部主动视觉追踪（Active Vision）**：将 2-DoF 颈部俯仰/偏航纳入动作空间或独立视觉伺服环，确保蹲起与跨步全程操作物体留在视场中心。
3. **分级安全包络与物理吊装验证**：人形首次实机联调新 VLA 权重必须遵循 <a class="term-ref" href="/books/embodied-vla/glossary#safety_envelope" title="位于高层策略与底层驱动之间的确定性安全防护层">安全包络</a> 递增流程：MuJoCo/Isaac 闭环通过 → 龙门架安全绳悬吊空跑 → 限速慢走与小幅伸臂 → 解除吊装进入开放场地。
4. **断链降级协议（Safe Fallback）**：一旦高层 L2/L3 心跳超时超过 100 ms，L1 WBC 必须平滑将骨盆速度减速归零、上肢保持当前阻抗阻尼姿态，严禁直接切断下肢电机使能导致整机自由落体砸毁。

::: tip 跨章节联动路线
若你的团队聚焦轮式移动操作或人形双臂：请先精读 [第 7 章](/books/embodied-vla/chapters/chapter-07) 的双系统接口设计、[第 11 章](/books/embodied-vla/chapters/chapter-11) 的高并发物理仿真 RL 与域随机化，再直接对照 [第 19–20 章](/books/embodied-vla/chapters/chapter-19) 搭建“高频 C++ WBC + 低频异步 VLA”的通信隔离与安全急停架构。
:::
