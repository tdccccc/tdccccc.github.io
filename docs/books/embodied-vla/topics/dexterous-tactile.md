# 专题 B：灵巧手、触觉传感与力控融合

<p class="chapter-summary">面向超越平行二指夹爪的精细操作需求，系统介绍 16–24 DoF 多指灵巧手的动作空间约束、MANO 运动重定向与遥操作方案、视触觉（GelSight/DIGIT）与力矩多模态 Token 融合、接触任务中的模态消融规律，以及高层 VLA 与底层 1 kHz 阻抗控制的解耦架构。</p>

全书主线聚焦单臂 7-DoF 与双臂 14-DoF 平行夹爪操作（抓放、叠衣、插拔基础件），它们已能覆盖工业物流与半结构化家务中约 70% 的需求。然而，一旦进入**手内重定向（In-hand Reorientation）、拧开瓶盖、使用剪刀/螺丝刀、捏取脆弱浆果或盲摸插接精密接插件**等场景，1-DoF 平行夹爪便会受限于自身构型——它缺乏多接触点力封闭（Force Closure）的自由度冗余，也无法在视觉被手掌遮挡时感知微小的接触滑移。本专题在 [第 2 章](/books/embodied-vla/chapters/chapter-02) 动作空间、[第 9 章](/books/embodied-vla/chapters/chapter-09) 遥操作与 [第 19 章](/books/embodied-vla/chapters/chapter-19) 底层控制基础上，展开灵巧手与触觉力控融合的关键工程栈。

---

## B.1 从 1-DoF 夹爪到 24-DoF 灵巧手：维度扩展与硬件选型

平行夹爪把末端抓握压缩为一个标量开合度 $g \in [0, 1]$，而仿人五指灵巧手把单手动作维度增加 6–24 倍，不仅让 <a class="term-ref" href="/books/embodied-vla/glossary#action_tokenization" title="将连续动作映射为有限词表整数 Token 的编码方法">离散动作分词</a> 的序列长度成倍增长，也使关节耦合与接触状态的不确定性大幅增加：

| 末端执行器类型 | 代表硬件 | 主动自由度（DoF） | 驱动方式与力控特性 | 典型成本区间 | 对 VLA 策略的核心约束 |
| --- | --- | --- | --- | --- | --- |
| **平行二指夹爪** | Franka Hand / Robotiq 2F-85 | 1 DoF | 伺服直驱/连杆，仅单轴夹紧力 | 0.5K–5K 美元 | 仅支持静态抓放，难完成手内旋转与工具扳机操作 |
| **欠驱动灵巧手** | Inspire（因时）/ BrainCo / Psyonic | 6 主动 / 12 关节 | 微型直线推杆 + 连杆耦合，结构紧凑、耐用性好 | 3K–12K 美元 | 动作维度可控，适合通用抓取与按压，但指尖侧摆受限 |
| **直驱/准直驱多指手** | Allegro Hand / LEAP Hand | 16 DoF（4 指 × 4） | 关节直驱舵机，易做透明 <a class="term-ref" href="/books/embodied-vla/glossary#impedance_control" title="通过虚拟弹簧-阻尼建立柔顺接触动力学的控制范式">阻抗控制</a> | 2K（开源 LEAP）–18K 美元 | 开源 Sim-to-Real 生态最成熟，外形较人手略粗大 |
| **腱绳驱动高自由度手** | Shadow Hand / Sanctuary / Tesollo | 20–24 DoF（5 指） | 远端电机 + 腱绳传动，极接近人手包络 | 30K–100K+ 美元 | 腱绳弹性蠕变与摩擦滞回显著放大 <a class="term-ref" href="/books/embodied-vla/glossary#sim_real_gap" title="物理仿真与真实世界外观及接触动力学的系统性偏差">仿实鸿沟</a>，维护成本极高 |

正因如此，双臂灵巧手（双臂 14 + 双手 32 = 46 DoF）几乎不可能沿用逐维 256 桶自回归分词（单步即占 46 tokens），工业界普遍采用 **<a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过条件速度场经少量积分步生成连续动作块的范式">Flow Matching</a> 连续动作块** 或 **手指协同主成分（Synergy / PCA / VAE 潜空间）** 压缩高维指间冗余，把单手有效控制流形压回 6–10 维主协同方向。

---

## B.2 灵巧手遥操作与运动重定向（Dexterous Retargeting）

与双臂主从同构臂（如 ALOHA）不同，人类五指骨架与机械灵巧手在指长比例、关节轴线偏置与自由度数目上天然**异构**，采集人类灵巧示范必须引入 <a class="term-ref" href="/books/embodied-vla/glossary#dexterous_retargeting" title="将人手三维姿态优化映射为不同结构灵巧手关节角的算法">灵巧手运动重定向</a> 管线：

1. **人手姿态捕获前端**：主要分为两路——**无穿戴视觉方案**（Apple Vision Pro / 双目红外相机 + HaMeR / WiLoR 实时输出 MANO 21 关键点，成本低但手掌自遮挡与指尖捏合精度受限）和**穿戴式动捕手套/外骨骼方案**（Manus / DexCap / HATO / AirExo，抗遮挡且可达 120 Hz，部分支持被动或主动指尖力反馈）。
2. **关键点向量优化重定向**：不直接照搬人手关节角度（因为连杆长度不同会导致“人手捏紧了、机械手还差 8 mm 没碰到”），而是以**指尖相对矢量与拇指-食指闭合向量**为优化目标，在 100 Hz 周期内求解带关节限位与平滑正则的非线性优化（如开源 `dex-retargeting`）：

$$
\mathbf{q}_{\text{hand}}^* = \arg\min_{\mathbf{q} \in [\mathbf{q}_{\min}, \mathbf{q}_{\max}]} \sum_{i=1}^{5} w_i \left\| \beta_i \mathbf{v}_i^{\text{human}} - \mathbf{v}_i^{\text{robot}}(\mathbf{q}) \right\|_2^2 + \lambda_{\text{smooth}} \left\| \mathbf{q} - \mathbf{q}_{t-1} \right\|_2^2
$$

其中 $\mathbf{v}_i$ 为掌心到指尖（或拇指尖到其余指尖）的三维相对向量，$\beta_i$ 为手掌尺度缩放系数。实操中必须在捏取接触态自动加大拇指-食指闭合向量权重 $w_{\text{pinch}}$，否则操作员难以完成薄纸、硬币或细线抓取。

---

## B.3 触觉传感谱系与 VLA 多模态 Token 融合

在抓握瞬间，指尖与物体的接触区域被手指本身严重遮挡，纯 RGB 视觉甚至无法判断“物体是抓稳了还是正在打滑”。将触觉纳入 VLA 观测 $\mathbf{o}_t = (\mathbf{I}_t^{\text{rgb}}, \mathbf{I}_t^{\text{tac}}, \mathbf{f}_t^{\text{ft}})$ 是突破接触丰富任务的核心：

| 触觉传感路线 | 代表传感器 | 原始数据形态与采样率 | 空间分辨率与物理量 | 核心工程痛点与 VLA 编码方式 |
| --- | --- | --- | --- | --- |
| **视触觉（Visuotactile）** | GelSight Mini / DIGIT / 9DTact | 微型相机 RGB 图像（30–60 Hz） | 亚毫米级微几何纹理、法向压力与切向滑移场 | 硅胶弹性体易磨损老化、跨传感器光学标定漂移；用轻量 CNN/ViT 编成 16–64 个触觉 Token 注入 VLM |
| **压阻 / 磁致 / 霍尔阵列** | Paxini / Xela uSkin / AnySkin | 16–256 路 3 轴力矢量（100–500 Hz） | 毫米级空间分布 + 真实法向/切向三轴力 | 抗撕裂耐高温、漂移小但纹理细节弱；经 MLP/PointNet 编码为紧凑力场 Token 与本体状态拼接 |
| **腕部六维力/力矩（6-Axis F/T）** | ATI Mini45 / 宇立 / 内置关节力矩 | 6 维 $[F_x, F_y, F_z, \tau_x, \tau_y, \tau_z]$（500–1000 Hz） | 全局广义接触力与力矩，无局部接触点位置 | 需精确做重力补偿（滤除夹爪自重随姿态变化分量）；取历史窗口 1D-CNN 编码馈入 Action Expert |

**多模态融合陷阱（视觉主导淹没）**：当 VLM 一次读入 3 路相机共 768 个视觉 Token，却只拼接了 6 个触觉力向量数字时，交叉注意力几乎完全忽略触觉信号（梯度信噪比被淹没）。工程上常用的处理方式有三种（联动 [第 4 章](/books/embodied-vla/chapters/chapter-04) 与 [第 14 章](/books/embodied-vla/chapters/chapter-14)）：
- **随机视觉遮挡 / 触觉 Dropout 反转**：训练期以 15%–25% 概率在接触帧对腕部 RGB 施加重度模糊或局部掩码，促使策略依靠触觉 Token 判断接触状态与滑移；
- **多频分流注入**：将 30 Hz 视触觉图像送入 VLM 语义层或专用对齐适配器，同时将 100–500 Hz 高频力/触觉历史窗口**直连 Action Expert（System 1）**，跳过慢系统延迟；
- **多频同步入库（LeRobot 扩展）**：在 [第 10 章](/books/embodied-vla/chapters/chapter-10) 的 <a class="term-ref" href="/books/embodied-vla/glossary#lerobot_format" title="结合 Parquet 状态表、硬件解码 MP4 与 JSON 索引的具身数据存储格式">LeRobot 格式</a> 中，将每步控制周期内的 10–20 帧高频 F/T 读数经低通抗混叠滤波后打包为定长历史窗口张量写入 Parquet，视触觉图像则作为独立视频流与 RGB 硬件触发同步落盘。

### 算例：双臂灵巧手与视触觉系统的多模态 Token 与通信开销估算

以一套“双臂 14-DoF + 双 16-DoF LEAP Hand + 3 路外部/腕部 RGB（`224×224`, 30 Hz）+ 4 个指尖 DIGIT 视触觉（`160×120`, 30 Hz）+ 2 个腕部 6D F/T（500 Hz）”系统为例：
- **视觉 Token 预算**：3 路 RGB 经 ViT 压缩为 $3 \times 256 = 768$ 个 Token；若将 4 路 DIGIT 图像直接输入同一主 ViT，会额外增加 1,024 个 Token，显著拉长 VLM Prefill 耗时；改用轻量 4 层 ResNet/ConvNeXt 编码器压为每指 16 个 Token（共 64 Token），仅增加约 **8%** 序列长度即可保留接触几何与滑移梯度。
- **高频力窗打包**：30 Hz 控制周期（33.3 ms）内包含约 16 帧 500 Hz 腕部 F/T 采样，直接拼为 `(16, 12)` 历史窗口张量送入 Action Expert 的 1D-CNN 分支，单次推理额外开销不足 **0.3 ms**。

---

## B.4 接触丰富任务中的力位混合控制与模态消融规律

即便 VLA 读懂了触觉图像，如果底层仍然执行**高刚度纯位置伺服**，1 mm 的预测误差在刚性金属轴孔装配（Peg-in-Hole）中就会产生超过 50 N 的瞬时卡死冲击力，直接触发急停（见 [第 20 章](/books/embodied-vla/chapters/chapter-20)）。不同接触任务对触觉与力控的敏感度存在显著阶梯差异（综合工业插装与学术基准规律）：

| 任务类别 | 典型物理公差 | 纯视觉位置策略上限 | 引入触觉 / 6D F/T 与阻抗控制后的改善 |
| --- | --- | --- | --- |
| **开放桌面抓放 / 叠衣** | 5–15 mm | 高（85%–95%） | 边际增益较小，主要用于检测薄布滑脱与减少过度捏皱 |
| **易碎品 / 软体抓取（草莓、纸杯）** | 力控上限 1–4 N | 中低（极易捏爆或打滑） | 切向滑移特征 + 力矩钳位显著降低破损率，可将稳健抓握成功率提升 30 个百分点以上 |
| **精密插拔（USB / RAM / 轴孔）** | 0.2–0.5 mm | 极低（< 30%，频繁卡死） | 结合底层 1 kHz 柔顺导纳/阻抗搜索策略，成功率可从不足 30% 提升至 90% 以上 |
| **盲摸 / 重度遮挡工具操作** | 视觉完全被手掌挡住 | 失效（无法判定接触态） | 视触觉提供局部接触几何闭环，支撑手内旋拧与工具对准 |

现代灵巧力控 VLA 普遍采用**分层力位解耦架构**：
1. **高层 VLA（20–50 Hz）**：不仅预测未来轨迹位姿 $\mathbf{x}_{t:t+H}^{\text{des}}$，还同步预测**目标接触力或柔顺刚度档位** $(\mathbf{f}_{t:t+H}^{\text{des}}, \mathbf{K}_{p,t})$（或输出相对于当前位姿的小步增量 <a class="term-ref" href="/books/embodied-vla/glossary#delta_action" title="输出相对当前位姿的单步位移增量动作空间">Delta Action</a>，让平衡点平滑前推产生受控推力）；
2. **底层阻抗 / 导纳控制器（500–1000 Hz）**：在实时控制环路内按 $\mathbf{F}_{\text{cmd}} = \mathbf{K}_p (\mathbf{x}^{\text{des}} - \mathbf{x}) - \mathbf{K}_d \dot{\mathbf{x}} + \mathbf{f}^{\text{des}}$ 解算关节力矩 $\boldsymbol{\tau} = \mathbf{J}(\mathbf{q})^\top \mathbf{F}_{\text{cmd}} + \mathbf{g}(\mathbf{q})$。在自由空间移动段自动调高刚度保证轨迹精度，进入接触装配段降低法向刚度并启用力前馈，在毫秒尺度上吸收模型误差与零件公差。

---

## B.5 灵巧手与触觉系统上电前五步标定快检

在 [真机采集、标定与上机安全检查清单](/books/embodied-vla/toolkit/deployment-checklist) 之外，配备灵巧手与触觉传感器的平台每次开机应额外执行五项检查：
1. **手指零位与电流软限幅核验**：逐指空载慢速扫过 `[0%, 100%]` 行程，确认无腱绳松弛或舵机堵转过流（微型指关节持续堵转 3 秒即可烧毁减速箱）；
2. **指尖空载基线抓帧（Tare）**：记录未接触态的视触觉参考帧 $\mathbf{I}_0^{\text{tac}}$ 与腕部 6D F/T 零点偏置，写入本次会话元数据；
3. **重力补偿残差检验**：末端在三个正交姿态静止悬停，确认补偿后腕部残余外力模长 $\lVert \mathbf{f}_{\text{res}} \rVert < 0.3\text{ N}$；
4. **重定向捏合闭环校准**：操作员用拇指与食指轻捏一枚 1 mm 硬币，验证机械灵巧手指尖恰好零间隙接触且力矩读数落入安全设定窗；
5. **接触安全力上限触发测试**：用手轻推末端执行器，确认超过设定法向力阈值（如 15 N）时底层阻抗环能够及时柔顺退让或触发软停机。

::: warning 灵巧手与触觉系统上机前的三项注意事项
1. **先验证单指接触再上 24-DoF**：不要一开始就给全手 24 个自由度配纯行为克隆；先用 <a class="term-ref" href="/books/embodied-vla/glossary#hil_serl" title="结合少量示范与人类实时纠错的高样本效率真机在线 RL 框架">HIL-SERL</a> 或底层阻抗限幅验证单次装配力阈值，确认安全包络不会在卡滞时烧毁微型指关节舵机。
2. **防范硅胶触觉垫更换导致的特征偏移**：视触觉凝胶垫磨损更换后，表面反光与微颗粒分布会改变；部署管线必须使用相对差帧（$\mathbf{I}_t^{\text{tac}} - \mathbf{I}_0^{\text{tac}}$）或光流/深度预提取表征，而非直接把原始 RGB 像素喂给未做域随机化的模型。
3. **强制做力传感器重力与惯性补偿**：腕部 6-DoF F/T 传感器随末端翻转会叠加数牛顿的夹爪重力分量，未标定质心与质量直接入库会导致策略把“翻转手腕”误判为“撞到桌子”。
:::
