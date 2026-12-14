# 第 3 章 策略退化、协变量偏移与高频闭环时间账

<p class="chapter-summary">剖析离线监督学习搬上真机闭环后迅速崩溃的三大底层机理：严格推导行为克隆协变量偏移引发的 <i>O</i>(ε<i>T</i><sub>ep</sub><sup>2</sup>) 误差滚雪球定理，解释 L2/MSE 回归在多峰示范分布上的平均坍缩陷阱，量化 Action Chunking 在误差压缩与扰动响应间的双刃剑权衡，并给出 RTX 4090、Jetson AGX Orin 64GB 与 Thor 上的端到端高频闭环时间账本。</p>

每一个亲手训过模仿学习（Imitation Learning）的工程师都经历过同一个令人崩溃的瞬间：训练集和验证集上的动作预测误差已经压到毫米级，代码检查了三遍毫无 Bug，但一点击真机运行，机械臂刚伸向目标杯子就越走越歪，或者在杯口上方诡异地反复停顿、前后抽搐，最后彻底跑出工作空间触发急停。这不是模型容量不够，也不是代码写错了，而是**离线独立同分布（i.i.d.）监督学习与在线序贯物理闭环之间存在不可调和的数学鸿沟**。本章拆清这笔误差账与时间账，为第二篇的架构革命铺平道路。

---

## 3.1 协变量偏移与行为克隆的 $O(\epsilon T_{\text{ep}}^2)$ 误差滚雪球

标准行为克隆（Behavioral Cloning, BC）假设训练样本 $(\mathbf{o}_t, \mathbf{q}_t, \mathbf{a}_t)$ 从专家轨迹分布 $d_{\pi^\star}$ 中独立同分布采样，并最小化单步监督损失。然而一旦学得的策略 $\pi_\theta$ 真正接管机械臂控制权，**策略在 $t$ 时刻产生的微小动作偏差，会直接改变物理世界在 $t+1$ 时刻的状态分布**，导致在线访问分布 $d_{\pi_\theta}$ 迅速偏离训练分布 $d_{\pi^\star}$——这就是经典的<a class="term-ref" href="/books/embodied-vla/glossary#compounding_error" title="模仿学习中单步微小预测误差引起状态分布偏离专家轨迹，进而诱发更大误差并呈二次方级累积放大的退化现象">协变量偏移与误差复合（Compounding Error）</a>。

Ross, Gordon & Bagnell（2011）给出了最核心的理论界：若策略在专家分布上的单步出错概率上限为 $\epsilon$，则一个长达 $T_{\text{ep}}$ 步的完整回合，其期望累计代价误差 $J(\pi_\theta) - J(\pi^\star)$ 满足：

$$
\text{纯离线行为克隆（BC）：}\; J(\pi_\theta) - J(\pi^\star) \;\le\; \epsilon\, T_{\text{ep}}^2
\qquad\text{vs}\qquad
\text{在线交互纠错（DAgger）：}\; J(\pi_\theta) - J(\pi^\star) \;\le\; \epsilon\, T_{\text{ep}}
$$

二次方项 $T_{\text{ep}}^2$ 在高频机器人控制中具有毁灭性威力。只要机械臂滑出专家示范包络（例如夹爪偏离物体中心 1 cm），网络面对的便是一张从未见过的腕部画面，于是输出更离谱的动作，形成不可逆的正反馈雪崩。此外，高频演示中还潜伏着**因果混淆（Causal Confusion）**：由于相邻两帧的本体状态 $\mathbf{q}_t$ 与 $\mathbf{q}_{t-1}$ 高度相关，如果把历史速度或过去多帧状态喂给策略，网络会偷懒学会“照抄上一帧的惯性方向”，而完全无视相机里目标物体的真实位置！

### 数值算例：50 Hz 单步控制如何被 0.4% 单步失误率摧毁

考虑一个仅耗时 $10\text{ s}$ 的桌面抓取任务，运行在 $f_{\text{ctrl}} = 50\text{ Hz}$，整条轨迹包含 $T_{\text{ep}} = 500$ 个决策步。假设离线微调后的策略已经相当优秀，每一步滑出专家分布的概率仅为 $\epsilon = 0.004$（单步准确率高达 99.6%）：
- **单步自回归执行（$H = 1$）**：假设每步滑出即难以自愈，全程不出轨的存活率仅剩 $(1 - 0.004)^{500} \approx \mathbf{13.5\%}$，也就是说 **86.5% 的真机回合会中途跑偏失败**！
- **引入动作分块（$H = 50$，每 $s_{\text{exec}} = 25$ 步重规划）**：等效决策步数瞬间压缩 $25\times$ 至 $T_{\text{eff}} = 500 / 25 = 20$ 个块决策点，若块级失误率维持相当水平，回合存活率跃升至 $(1 - 0.004)^{20} \approx \mathbf{92.3\%}$——这正是 Action Chunking 成为现代 VLA 标配的第一性数学动因。

### 历史窗口长度 $k$ 的反直觉规律：为什么多喂历史帧反而更差？

直觉上，给策略输入更长的历史观测 $\mathbf{o}_{t-k:t}$ 和历史关节状态 $\mathbf{q}_{t-k:t}$ 似乎能帮助模型推断速度与加速度。但大量真机消融（包括 Diffusion Policy、ACT 与 $\pi_0$）证实了一个反直觉现象：**当历史关节状态窗口 $k \ge 3$ 时，离线验证损失大幅下降，真机闭环成功率却暴跌 20–40 pp！** 原因正是上文所述的因果混淆——神经网络发现用线性外推 $\mathbf{q}_t + (\mathbf{q}_t - \mathbf{q}_{t-1})$ 就能以极低代价猜中下一步动作，于是偷懒放弃了从复杂图像中定位目标物体的梯度路径。因此现代 VLA 工程形成了一条铁律：**视觉与本体观测默认仅输入当前帧（$k = 0$）或至多 2 帧短历史（$k = 1$）**，并在训练期对本体状态 $\mathbf{q}_t$ 施加轻微高斯噪声注入（$\sigma \approx 0.005\text{–}0.01\text{ rad}$）或随机状态 Dropout，强迫策略紧盯视觉闭环。

---

## 3.2 多峰动作分布坍缩：为什么 MSE 回归会直接撞墙？

即便把误差滚雪球按住，传统确定性回归头（直接用 L2 / MSE 损失预测动作均值 $\hat{\mathbf{a}} = f_\theta(\mathbf{o}_t, \mathbf{q}_t)$）在真实操作任务中依然会惨败。考虑一个最简单的避障场景：机械臂面前立着一个水瓶，人类遥操作员收集了 100 条完美演示，其中 50 条选择**从左侧绕过**（$a_y = -0.10\text{ m/s}$），另外 50 条选择**从右侧绕过**（$a_y = +0.10\text{ m/s}$）。

最小化平方误差 $\min_{\hat{a}} \mathbb{E}[(a - \hat{a})^2]$ 的唯一解析最优解是条件期望 $\hat{a}^\star = \mathbb{E}[a \mid \mathbf{o}_t] = 0.5\times(-0.10) + 0.5\times(+0.10) = \mathbf{0.00\text{ m/s}}$！结果模型既不向左也不向右，而是**笔直一头撞翻水瓶**。类似的多峰歧义在双臂协同、衣物抓点选择与避障路径中无处不在，L1 损失也仅能缓解而无法根治。要彻底消灭平均坍缩，策略必须放弃单点均值回归，转向**真正能表达任意多峰条件概率分布的生成式建模**——也就是第 5 章的离散多分类自回归，以及第 6 章的 CVAE、Diffusion Policy 与 Flow Matching。

---

## 3.3 Action Chunking 的双刃剑：误差压缩 vs 扰动响应

<a class="term-ref" href="/books/embodied-vla/glossary#action_chunking" title="策略单次前向推理预测未来连续 H 步动作序列而非仅预测单步动作的机制">动作分块（Action Chunking）</a>不仅把有效规划步数缩短为 $T_{\text{ep}}/s_{\text{exec}}$，还一举治愈了人类遥操作数据中的**非马尔可夫停顿陷阱**（人类在抓取前常犹豫停顿 0.3 秒，单步策略极易学会在物体上方死循环发呆，而预测未来 $0.5\text{–}1.0\text{ s}$ 整段轨迹会迫使模型穿越停顿区）。但块长度 $H$ 与执行视野 $s_{\text{exec}}$ 绝非越大越好，下表以 $f_{\text{ctrl}} = 50\text{ Hz}$（$\Delta t_{\text{exec}} = 20\text{ ms}$）为基准量化这一权衡：

| 块配置（$H / s_{\text{exec}}$） | 单次开环时长 | 等效决策压缩比 | 动态扰动响应延迟 | 典型工程表现与适用场景 |
| --- | --- | --- | --- | --- |
| **$H = 1, s_{\text{exec}} = 1$** | 20 ms | $1\times$ | 极快（20 ms） | 严重协变量偏移 + 停顿死循环；仅适合高频反应式底层伺服 |
| **$H = 16, s_{\text{exec}} = 8$** | 160 ms | $8\times$ | 较快（160 ms） | 兼顾响应与平滑，适合动态物体追踪、接触力反馈密集任务 |
| **$H = 50, s_{\text{exec}} = 25$** | **500 ms** | **$25\times$** | 中等（500 ms） | **$\pi_0$ / ACT / ALOHA 黄金甜点区**：静态桌面精细操作最稳 |
| **$H = 100, s_{\text{exec}} = 80$** | 1,600 ms | $80\times$ | 迟钝（1.6 s） | 严重退化为开环盲走：物体一旦滑移即抓空，且块衔接处易跳变 |

此外，在相邻两个动作块的切换边界，由于视觉噪声或模式切换，新块首帧与旧块尾帧可能出现速度不连续（大加加速度 Jerk），引发机械臂共振异响。以 **Franka Research 3** 为例，其底层固件的关节加加速度硬保护上限为 $|\dddot{q}_{\max}| = 7{,}500\text{ rad/s}^3$，在 $1\text{ kHz}$（$\Delta t = 10^{-3}\text{ s}$）伺服周期内允许的三阶差分跳变上限仅为 $|\Delta^3 q| \le 7{,}500 \times (10^{-3})^3 = \mathbf{7.5 \times 10^{-6}\text{ rad}}$；若 50 Hz 动作块在衔接处突然出现 $\Delta q = 0.04\text{ rad}$ 的位置台阶且未经平滑滤波直接下发，等效瞬时加加速度将瞬间击穿硬保护阈值并触发 `reflex_mode` 急停！解决这一问题需要第 17 章深入展开的<a class="term-ref" href="/books/embodied-vla/glossary#temporal_ensembling" title="对多个历史预测动作块在当前时间步上的重叠动作进行指数加权平均以平滑轨迹的技术">时间集成（Temporal Ensembling）</a>与<a class="term-ref" href="/books/embodied-vla/glossary#rtc" title="实时动作分块：异步后台推理并通过前缀条件引导平滑拼接新旧动作块的低延迟执行机制">实时异步分块（RTC）</a>，配合底层低通/三次样条插值器将指令光滑化。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch03-control-loop-budget.svg" alt="行为克隆误差滚雪球、多峰回归平均坍缩与高频闭环时间预算拆解图" loading="lazy">
  <figcaption><span class="book-figure__label">图 3-1</span>左上方示意单步 BC 的二次误差漂移与多峰均值撞障陷阱；右上方展示 Action Chunking 的误差压缩机制；下方拆解从相机曝光 <i>T</i><sub>sense</sub>、模型推理 <i>T</i><sub>infer</sub>、通信 <i>T</i><sub>comm</sub> 到伺服执行 <i>T</i><sub>ctrl</sub> 的完整闭环时间线，并标明同步阻塞停顿与异步前瞻的本质区别。</figcaption>
</figure>

---

## 3.4 高频闭环时间账：三大端侧硬件逐段实测拆解

回到第 1 章的实时性铁律：$T_{\text{loop}} = T_{\text{sense}} + T_{\text{infer}} + T_{\text{comm}} + T_{\text{ctrl}} \le \Delta t_{\text{exec}}$。很多团队只盯着 GPU 上的模型前向耗时 $T_{\text{infer}}$，上线后却发现端到端总延迟竟然多了 25–40 ms！真实物理闭环的每一毫秒都必须记入明账：
- **$T_{\text{sense}}$（传感与预处理，8–18 ms）**：USB/GMSL 相机曝光与读出（5–12 ms）+ JPEG/H.264 解码或 Bayer ISP + CPU/GPU Resize 与归一化（3–6 ms）。用廉价 UVC 相机跑 30 fps 时，仅等待最新一帧出图的排队抖动就可能吃掉 16–33 ms！
- **$T_{\text{infer}}$（VLA 模型前向，12–290 ms）**：视觉编码器 + VLM 主干 Prefill + 动作头（自回归解码或 $K_{\text{denoise}}$ 步去噪）。
- **$T_{\text{comm}}$（中间件与总线下发，1–5 ms）**：ROS 2 DDS 序列化、局域网/本机共享内存传输及机械臂 CAN-FD / Ethernet 帧下发（第 19 章）。
- **$T_{\text{ctrl}}$（底层伺服闭环，0.5–1.5 ms）**：运行在 1,000 Hz 实时核上的轨迹三次样条插值与关节 PD / <a class="term-ref" href="/books/embodied-vla/glossary#impedance_control" title="通过虚拟弹簧-阻尼模型调节末端接触刚度与柔顺性的力位混合控制方法">阻抗控制</a>。

### 完整数值算例：三大硬件档位在 50 Hz（$\Delta t_{\text{exec}} = 20\text{ ms}$）下的闭环延迟与物理过冲账

以主力模型 **$\pi_0$（3B VLM + 300M Flow Matching 动作专家，$K_{\text{denoise}} = 10$，2 路相机）** 为基准，对比三种端侧推理平台：

| 端侧算力平台 | 显存带宽 / 典型算力 | $T_{\text{sense}}$ | $T_{\text{infer}}$（TRT 标准 $K=10$） | $T_{\text{comm}} + T_{\text{ctrl}}$ | 端到端 $T_{\text{loop}}$ | 延迟步数 $d_{\text{inf}}$（@50Hz） | 0.4 m/s 盲走过冲距离 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX 4090（桌面本地）** | 1,008 GB/s / 330 TFLOPS FP16 | 10 ms | **30 ms** | 3 ms | **43 ms** | 3 步（需异步分块） | 17.2 mm |
| **Jetson Thor（端侧新代）** | 273 GB/s / ~250 TFLOPS FP16（500 FP8） | 10 ms | **50 ms**（剪枝+$K=5$ 可至 28 ms） | 3 ms | **63 ms** | 4 步（流畅异步闭环） | 25.2 mm |
| **Jetson AGX Orin 64GB** | 204.8 GB/s / ~69 TFLOPS FP16 | 12 ms | **115 ms**（剪枝+$K=5$ 可至 66 ms） | 4 ms | **131 ms** | **7 步**（同步必卡顿） | **52.4 mm** |

请重点盯住最后一列：**当机械臂末端以 $v = 0.40\text{ m/s}$ 接近脆弱陶瓷杯时，若 Orin 64GB 产生 $T_{\text{loop}} = 131\text{ ms}$ 延迟，物理过冲距离高达 $v \cdot T_{\text{loop}} = 0.40 \times 0.131 = \mathbf{52.4\text{ mm}}$**！若采用同步阻塞等待（执行完 $s_{\text{exec}}$ 步后原地停住等 131 ms 推理返回），机械臂会出现肉眼可见的“一顿一顿”机械舞步；而若采用异步队列，则必须在送入策略时补偿 $d_{\text{inf}} = \lceil T_{\text{loop}} / \Delta t_{\text{exec}} \rceil = 7$ 步的滞后动作前缀（第 17 章 RTC 核心公式）。

### 端到端闭环时间账实时核验清单（别只看 P50 平均耗时！）

在真机控制里，决定安全性的从来不是平均延迟（P50），而是**百次周期里的最坏尾延迟（P99）**——只要一次 Python 垃圾回收（GC）或系统后台日志刷盘导致某帧推理飙升至 240 ms，机械臂就可能突破安全包络：

$$
T_{\text{loop}}^{\text{P99}} \;=\; T_{\text{sense}}^{\text{P99}} + T_{\text{infer}}^{\text{P99}} + T_{\text{comm}}^{\text{P99}} + T_{\text{ctrl}}^{\text{P99}} \;\le\; s_{\text{exec}} \cdot \Delta t_{\text{exec}} - T_{\text{margin}}
$$

上线前务必逐项核验四条红线：
1. **关闭 Python 动态 GC 与内存频繁分配**：在推理主循环预分配全部 GPU/CPU 输入输出张量，启用 CUDA Graphs 消除核函数发射抖动（第 18 章），将 $T_{\text{infer}}^{\text{P99}} / T_{\text{infer}}^{\text{P50}}$ 压在 $1.15\times$ 以内。
2. **保留至少 20% 异步执行裕量 $T_{\text{margin}}$**：若 $s_{\text{exec}} \cdot \Delta t_{\text{exec}} = 500\text{ ms}$，则最坏 P99 总延迟不得超过 400 ms，否则队列耗空将诱发硬停顿。
3. **强制校验相机曝光时间戳**：丢弃任何龄期超过 $1.5\,\Delta t_{\text{exec}}$ 的陈旧缓存帧（清空 UVC 驱动内核缓冲队列，只读最新一帧）。
4. **底层独立看门狗兜底**：当通信心跳超时超过 100 ms，L1 实时核自动执行平滑零速制动（Soft Brake），防止失控漂移。

::: tip 把延迟账压到预算内的三条杠杆
① **传感侧减脂**：桌面真机尽量换用硬同步触发的 60–90 fps 全局快门或低延迟 GMSL/USB3 相机，并将图像缩放/归一化搬进 GPU CUDA 核，把 $T_{\text{sense}}$ 死死压在 10 ms 以内；② **算法侧降步**：用 4–10 步 Flow Matching 取代 50–100 步 DDPM 去噪（第 6 章）；③ **系统侧异步**：永远不要在主控循环里同步阻塞等 VLM 前向，采用双线程异步执行 + Chunk 拼接（第 17 章）。
:::

::: warning 警惕“高频率采集、低质量同步”的隐形时间错位
不少团队把摄像头开到 60 fps、关节编码器读到 500 Hz，但没有做硬件时间戳对齐，导致图像帧比关节状态滞后 40–80 ms。模型在训练时实际学到的是“看过去画面预测未来动作”，一旦部署机器换了 CPU 负载导致延迟变化，策略立刻失稳。第 9 章将给出完整的零漂移时间同步工程方案。
:::

至此，第一篇的三把底层尺子——**物理双账本、$\mathrm{SE}(3)$ 几何动作空间、误差复合与高频时间账**——已经全部交到你手里。带着这三把尺子，我们正式进入第二篇，由外向内逐层拆解现代 VLA 模型的“眼睛、大脑与小脑”：下一章先看视觉编码器、3D 空间注入与 VLM 基座选型。
