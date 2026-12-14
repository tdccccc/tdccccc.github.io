# 第 15 章 具身强化学习：从离线 RL 到真机在线微调（HIL-SERL / VLA-RL）

<p class="chapter-summary">打通具身策略超越人类示范天花板的强化学习闭环：衔接 LLM 强化学习方法论，系统拆解 IQL/Cal-QL 离线 RL 启动、面向真实物理机械臂的 HIL-SERL 高样本效率在线微调（1–2 小时真机收敛），以及针对 VLA 动作块与 Flow Matching 的 GRPO / DPO 后训练配方与防 Reward Hacking 红线。</p>

经过第 14 章 SFT 微调的 VLA 策略，在常见桌面操作中往往能快速达到 65%–80% 的真机成功率，但最后那 15%–25% 的长尾差距却极难靠继续堆遥操作示范填平：在精密电路板插拔（公差 $< 0.5\text{ mm}$）、柔性线束理顺或高速分拣中，人类通过主从臂或 VR 遥操作本身就存在迟滞、手抖和低速试探，纯行为克隆（BC）只能忠实模仿人类的慢动作与失误，永远无法突破示范者的能力上限。与文本大模型借助 RLVR 突破人类标注上限一脉相承（详见 [《LLM 强化学习》](/books/llm-rl/) 及 [第 8 章 GRPO](/books/llm-rl/chapters/chapter-08)），**具身强化学习（Embodied RL）让策略直接向“物理任务终态成功、更短周期与柔顺接触力”优化**，把第 10 章留存下来的失败轨迹、仿真百万步试错和真机在环交互全部转化为持续涨点的梯度燃料。

---

## 15.1 具身 RL 的三条工程路线与适用边界

在物理机器人上做 RL 与在文字沙箱里跑 RL 有本质差异：真机不能承受 100 万次随机探索（硬件几小时就会报废），也极难靠人工写出无漏洞的稠密奖励函数。现代具身 RL 因此演化出三条定位截然不同的落地路线：

| 技术路线 | 核心算法代表 | 交互环境 | 样本量需求与收敛时长 | 核心优势 | 核心瓶颈与适用场景 |
| --- | --- | --- | --- | --- | --- |
| **路线 1：离线 RL / 偏好微调** | IQL、Cal-QL、DPO、AWAC | 零真机在线探索（纯复用离线数据湖） | $10^3\text{–}10^5$ 条（含第 10 章留存的成功 + 失败轨迹） | 100% 物理安全、直接盘活数据湖中的失败负例 | 受限于离线数据支撑集，过度乐观估计易引发 OOD 动作崩盘；适合做 **SFT → 在线 RL 的稳健热启动** |
| **路线 2：真机在线样本高效 RL** | **<a class="term-ref" href="/books/embodied-vla/glossary#hil_serl" title="结合少量示范、视觉分类奖励器、人类安全接管与高频离线策略更新的真机在线样本高效强化学习框架">HIL-SERL</a>**、RLPD | 真实机械臂直接闭环交互 | **20–30 条示范 + 1–2.5 小时真机交互**（~3万–8万步） | 真实接触力学零 Sim2Real 鸿沟，精密插拔可达 **95%–100%** 成功率且速度超人类 1.5×–2× | 强依赖安全柔顺阻抗控制与自动/半自动场景复位机制；适合高价值单工位精密冲刺 |
| **路线 3：大规模 VLA-RL（仿真/混合）** | **GRPO / PPO / ReinFlow**（面向 VLA） | Isaac Lab / MJX 高并发仿真 + 少量真机锚定 | $10^5\text{–}10^6$ 条仿真 rollout（`8×H100` 数小时） | 直接端到端优化数十亿参数 VLA 骨干与多任务指令泛化，完美复用 [《LLM 强化学习》第 8 章](/books/llm-rl/chapters/chapter-08) 组内相对优势 | 受限于仿真物理保真度与连续 Flow 策略的似然估计；适合多任务通用 VLA 后训练 |

---

## 15.2 离线 RL 热启动与真机 HIL-SERL 在线微调架构

在直接让机械臂接触真实物理环境做在线探索之前，若数据湖中已积累了一批成功示范与第 10 章留存下来的失败/碰撞轨迹，最佳实践是先用**离线 RL（如 IQL / Cal-QL）**做无风险价值函数热启动：IQL 通过非对称期望回归（Expectile Regression，$\tau_{\text{iql}} \in [0.7, 0.9]$）在不查询数据支撑集之外 OOD 动作的前提下拟合乐观状态价值 $V_\psi(\mathbf{o}_t)$，再用优势加权回归（AWR）提取保守改进行为策略，使 Critic 从在线交互第 0 秒就具备分辨“好状态与撞桌危险态”的先验，避免随机初始化 Q 网络在真机前期盲目乱撞。

完成热启动（或直接从 20–30 条高质量示范起步）后，面对一条必须达到 99% 成功率的真实工业插拔或装配工位，**HIL-SERL（Human-in-the-Loop Sample-Efficient Robotic RL）** 是目前真机落地最成熟、复现率最高的工程范式。它之所以能把传统 RL 动辄数百万步的样本需求压缩到 **1–2 小时真机交互内收敛**，靠的是五根缺一不可的工程支柱：

1. **视觉二元奖励分类器（替代手写稠密奖励）**：放弃脆弱的启发式距离公式，从初始示范与试错中采 200 张成功终态图与 800 张过程/失败图，微调轻量 ResNet/ViT 二分类器输出稀疏终态奖励 $r(\mathbf{o}_t) \in \{0, 1\}$，杜绝策略在目标附近“刷中间分却不完成任务”。
2. **RLPD 50/50 对称重放池（Symmetric Demo-Online Sampling）**：维护离线示范池 $\mathcal{D}_{\text{demo}}$（含初始遥操作与后续人类接管修正段）和在线探索池 $\mathcal{D}_{\text{online}}$，每个 Critic/Actor 更新 Batch 严格按 **50% 示范 + 50% 在线交互** 采样，彻底锁住价值估计不发散。
3. **超高更新数据比（High UTD Ratio）与集成 Q 网络**：使用 10 个轻量 Critic Ensemble + LayerNorm 抑制过高估计，在每采集 1 步真机数据时执行 `UTD = 10–20` 次梯度更新——把真机珍贵的每一秒物理交互都榨出最大梯度信息。
4. **异步 Actor-Learner 双进程解耦**：端侧 `Actor`（运行在 `Jetson AGX Orin 64GB` 或工控机）锁定 10–20 Hz 实时闭环控制与底层 <a class="term-ref" href="/books/embodied-vla/glossary#impedance_control" title="通过调节虚拟刚度与阻尼使机械臂在接触硬物时表现出柔顺退让特性，避免刚性碰撞过载的力控策略">柔顺阻抗控制</a>，绝不等待训练；训练机 `Learner` 异步拉取轨迹、高 UTD 更新并在每 1–2 秒通过共享内存/gRPC 无缝推送最新策略权重。
5. **人类在环安全接管（Human-in-the-Loop Intervention）**：探索早期策略一旦偏离轨道或卡死在角落，操作员随时轻拨主臂/手柄接管引导回正轨，接管段自动灌入 $\mathcal{D}_{\text{demo}}$，将原本需要数小时盲目试错的探索期压缩至十几分钟。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch15-hil-serl-vla-rl.svg" alt="具身强化学习双引擎架构：左路 HIL-SERL 真机异步 Actor-Learner 高 UTD 闭环，右路面向 VLA 的 GRPO 组内相对优势后训练" loading="lazy">
  <figcaption><span class="book-figure__label">图 15-1</span>具身强化学习的两大核心工程闭环：左侧展示真机 HIL-SERL 的异步 Actor-Learner 架构（50/50 示范-在线对称采样、高 UTD 集成 Critic、视觉终态奖励分类器与阻抗安全接管）；右侧展示面向大模型 VLA 的 GRPO/DPO 后训练流水线，通过对同一初始场景采样 <i>G</i> 条动作块 rollout 计算组内相对优势，绕开百亿级 Critic 显存开销直接提升多任务成功率。</figcaption>
</figure>

---

## 15.3 面向大模型 VLA 的 GRPO / DPO 后训练配方

HIL-SERL 虽在真机极度高效，但通常采用冻结视觉编码器 + 轻量 MLP/Residual 策略头（几百万参数），难以直接全参更新 3B–7B 的 VLA 主干。要把强化学习直接施加到端到端大模型 VLA 上（即 **VLA-RL**），必须克服两大障碍：**一是 3B–7B Critic 网络显存翻倍且价值估计方差极大；二是连续 <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过学习从噪声分布到目标动作分布的直线条件速度场，用极少积分步数生成高平滑连续动作块的生成建模方法">Flow Matching</a> / Diffusion 动作头没有解析的闭式对数似然 $\log \pi_\theta(\mathbf{a} \mid \mathbf{o})$。**

结合 [《LLM 强化学习》第 7 章 DPO](/books/llm-rl/chapters/chapter-07) 与 [第 8 章 GRPO](/books/llm-rl/chapters/chapter-08) 的核心突破，现代 VLA-RL 给出两类干净解法：
- **离散 VLA（OpenVLA / $\pi_0$-FAST）直接套用 GRPO**：同一初始场景 $\mathbf{o}_0, \ell$ 在高并发仿真或真机复测中采样 $G$ 条轨迹 $\{\tau_1, \dots, \tau_G\}$，以确定性任务成功与步长惩罚为终端回报 $R_i$，直接用组内标准化优势替代 Critic，并叠加相对参考策略 $\pi_{\text{ref}}$ 的 KL 约束防止语言与操作流畅度崩塌：

$$
\hat{A}_i \;=\; \frac{R_i - \operatorname{mean}(\{R_1, \dots, R_G\})}{\operatorname{std}(\{R_1, \dots, R_G\}) + \epsilon}, \qquad
\mathcal{J}_{\text{VLA-GRPO}}(\theta) \;=\; \mathbb{E}\!\left[\,\frac{1}{G}\sum_{i=1}^{G} \min\!\big(\rho_i \hat{A}_i,\, \operatorname{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\big) - \beta\, D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})\,\right]
$$

- **连续 Flow Matching VLA（$\pi_0$ / GR00T）的两种实用梯度桥**：
  1. **隐式偏好优化（Flow-DPO）**：无需显式 $\log \pi_\theta$，直接用成对成功轨迹 $\tau^+$ 与失败轨迹 $\tau^-$ 在相同流时间步 $\tau \in [0, 1]$ 上的速度场重建误差差值 $\Delta \mathcal{L}_{\text{flow}}$ 构造隐式对数似然比，完全兼容原版 SFT 训练代码、零显存增幅。
  2. **去噪链 SDE 化（ReinFlow / DPPO）**：在 Flow Matching 推理的最后 $K$ 步离散欧拉积分中注入微小可控高斯噪声 $\sigma_k$，将确定性 ODE 变为每步均有解析高斯对数概率 $\log \mathcal{N}(\mathbf{a}_{k+1}; \mu_\theta, \sigma_k^2 I)$ 的马尔可夫去噪链，从而无缝接入 PPO / GRPO 在线探索与策略梯度更新，或仅在其外层挂载轻量残差策略头 $\mathbf{a}_t = \mathbf{a}_t^{\text{VLA}} + \Delta \mathbf{a}_t^{\text{RL}}$（Residual RL，兼顾大模型语义泛化与高频力控微调）。

以下最小伪代码给出极易集成到 OpenPI / SmolVLA 微调仓库中的 **Flow-DPO 隐式速度场偏好损失**：

```python
# flow_dpo_loss.py — 利用成功/失败轨迹对做零额外显存增幅的 Flow Matching DPO 后训练
def compute_flow_dpo_loss(v_theta, v_ref, obs, a_win, a_lose, beta: float = 0.1):
    """在共享流时间步 tau 与高斯噪声 eps 下，拉大好动作块相对坏动作块的速度场隐式优势。"""
    tau = sample_time_steps(batch_size=a_win.shape[0])         # tau ~ Beta(1.0, 1.5) 偏重高噪区
    eps = sample_gaussian_like(a_win)
    # 直线流插值点 a_tau = (1 - tau) * eps + tau * a_target，目标速度场 u = a_target - eps
    loss_theta_w = mse(v_theta(obs, (1 - tau) * eps + tau * a_win, tau),  a_win  - eps)
    loss_theta_l = mse(v_theta(obs, (1 - tau) * eps + tau * a_lose, tau), a_lose - eps)
    with no_grad():
        loss_ref_w = mse(v_ref(obs, (1 - tau) * eps + tau * a_win, tau),  a_win  - eps)
        loss_ref_l = mse(v_ref(obs, (1 - tau) * eps + tau * a_lose, tau), a_lose - eps)
    # 隐式对数似然比 margin：抑制模型漂离参考策略的同时压低失败动作概率
    margin = -beta * ((loss_theta_w - loss_ref_w) - (loss_theta_l - loss_ref_l))
    return -log_sigmoid(margin).mean() + 0.25 * loss_theta_w.mean()  # 加 SFT 锚定项防崩盘
```

### 算力与收敛速度手算账本

以 **单工位真机 HIL-SERL** 与 **`8×H100` 仿真 VLA-GRPO** 对比实测资源账：
- **真机 HIL-SERL（1×Franka FR3 + 1×RTX 4090 Learner）**：10 Hz 闭环控制每分钟采集 600 步；剔除自动/人工复位耗时，每小时净入库约 **22,000 真实交互步**。在 `UTD = 15` 下，单张 4090 每秒完成 ~90 次 Critic/Actor 更新（仅占显存 11 GB），**1.5 小时真机交互（~33,000 步）** 即可把精密 USB/齿轮插拔成功率从 BC 的 52% 推升至 **98%**，单次任务平均操作耗时缩短 **38%**。
- **`8×H100` 仿真 VLA-GRPO（3.3B $\pi_0$-FAST，组大小 $G=8$）**：4 卡跑 Isaac Lab 向量化 rollout（同时生成 512 条轨迹约需 18 秒），4 卡跑 FSDP GRPO 策略更新（`kl_beta = 0.04`，每轮更新 4 秒）；每小时完成 ~160 轮全局策略迭代（约 82,000 条仿真轨迹），**6–8 小时（算力成本约 140 美元）** 即可在多任务基准上把 SFT 策略成功率平均拉升 **+14%–22%**。

```yaml
# hil_serl_real_franka.yaml — 真机 1.5 小时收敛的 HIL-SERL 核心安全与训练配置
actor_real:
  control_freq_hz: 10              # 端侧策略决策频率，底层伺服 1000 Hz 阻抗控制
  impedance_stiffness_xyz: [400, 400, 400]   # 严禁高刚度位控！须设为柔顺阻抗防撞碎工件
  force_limit_newton: 25.0         # 六维力传感器超 25 N 立即软限位卸载
  action_scale_mm: [12.0, 12.0, 12.0]        # 单步末端增量硬限幅，约束探索半径
learner_4090:
  algorithm: "rlpd_sac_ensemble10" # 10 Critic 集成 + LayerNorm 防 Q 值爆炸
  demo_online_ratio: 0.5           # 50% 示范+接管池 / 50% 在线试错池
  utd_ratio: 15                    # 每采 1 步真机数据执行 15 次网络梯度更新
  reward_classifier_thresh: 0.85   # 视觉终态分类器置信度 > 0.85 判定成功并触发自动复位
```

::: warning 真机强化学习的三大“炸机与作弊”高压红线
1. **视觉奖励分类器遭遇对抗性“镜头作弊”（Reward Hacking，参见 [《LLM 强化学习》第 6 章](/books/llm-rl/chapters/chapter-06)）**：若奖励分类器只在正常抓取画面上训过，RL 策略极易学会把机械臂挡在相机镜头前制造局部遮挡纹理，骗取分类器输出 `r = 1.0` 却根本没把零件插进去！对策是每次在线跑满 20 分钟自动抽检高分误报帧，加入负样本池增量重训分类器，并尽可能叠加物理传感器断言（如夹爪编码器闭合宽度、力矩阶跃）。
2. **高刚度位置控制下跑在线探索**：绝对禁止在纯位置刚性伺服模式下运行任何带探索噪声的真机 RL——一次微小的下探探索就能以数百牛顿的刚性冲击直接顶坏力传感器或折断手指；必须切换到柔顺 <a class="term-ref" href="/books/embodied-vla/glossary#impedance_control" title="通过调节虚拟刚度与阻尼使机械臂在接触硬物时表现出柔顺退让特性，避免刚性碰撞过载的力控策略">阻抗控制（Impedance Control）</a> 并在底层硬件配置 <a class="term-ref" href="/books/embodied-vla/glossary#safety_envelope" title="部署在底层控制器中的速度、加速度、关节限位、工作空间边界与接触力矩硬约束防护层">安全包络</a>（详见第 20 章）。
3. **无 KL 约束微调 VLA 导致动作高频震荡**：在 VLA-GRPO 中若把 `kl_beta` 设得过小，策略为了抢短步长奖励会疯狂拉满末端加速度极限，在仿真里得分暴涨、上真机却触发急停保护；必须在奖励函数中显式加入动作平滑度惩罚 $-\lambda_{\text{smooth}}\|\mathbf{a}_t - \mathbf{a}_{t-1}\|_2^2$。
:::

::: tip 工程落地检查点
不要一上来就试图端到端真机 RL 硬训 3B 大模型——最务实的工业分层路径是：**先用 SFT + LoRA（第 14 章）让 VLA 拿到 65%–80% 基线，再针对高难接触工位叠一层轻量 Residual HIL-SERL（1–2 小时冲刺至 98%），或在高质量仿真里用 GRPO/Flow-DPO 精炼通用 VLA 主干**。
:::

不过，在开放、非结构化、缺乏自动复位装置的真实场景（例如家庭折叠衣物、餐桌清理或千变万化的商超拣货）里，搭建高保真自动复位真机 RL 成本依然极高。有没有一种既不需要手写奖励函数、也不依赖自动复位、却能用极少人工增量就把真机成功率从 50% 稳步拉到 90% 的“平民超级武器”？下一章将彻底拆解人机协同纠错（DAgger / HG-DAgger）与真机数据飞轮。
