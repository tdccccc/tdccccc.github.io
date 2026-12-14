# 第 17 章 动作分块、时间集成与实时异步执行（RTC）

<p class="chapter-summary">解决 VLA 端侧推理耗时高于控制周期的实时性矛盾：量化同步阻塞执行引发的启停机械抖动，推导指数加权时间集成（Temporal Ensembling）在多峰分布下的均化问题，并解析实时异步块推理（Real-Time Chunking, RTC）的延迟步数 <i>d</i><sub>inf</sub> 前瞻冻结与软掩码平滑拼接机制。</p>

在第 3 章确立的<a class="term-ref" href="/books/embodied-vla/glossary#control_loop_budget" title="端到端感知、策略推理、通信传输与底层控制器耗时之和不得超过单步控制周期的硬实时约束">控制循环时间预算</a>中，我们看到一个贯穿现代 VLA 落地的核心矛盾：双臂精细操作往往需要 $f_{\text{ctrl}} = 50\text{ Hz}$（$\Delta t_{\text{exec}} = 20\text{ ms}$）的动作流，但一个 3B–7B 参数的 <a class="term-ref" href="/books/embodied-vla/glossary#vla" title="视觉-语言-动作统一模型，直接将多视角图像、本体状态与自然语言指令映射为机器人动作序列">VLA</a> 模型即便在 RTX 4090 或 Jetson AGX Orin 上经过优化，单次完整前向推理耗时 $T_{\text{infer}}$ 仍常在 40–140 ms 之间——**推理比控制慢了 2 到 7 倍**。如果模型必须算完一整步才能继续运动，机械臂就会出现明显的周期性停顿与冲击。本章系统介绍工程上解决这一时序矛盾的三类核心方法：动作分块（Action Chunking）、时间集成（Temporal Ensembling）与实时异步块推理（RTC）。

---

## 17.1 动作分块执行的收益与同步阻塞停顿根因

设策略在时刻 $t$ 采集观测 $(\mathbf{o}_t, \mathbf{q}_t, \ell)$ 后，通过<a class="term-ref" href="/books/embodied-vla/glossary#action_chunking" title="策略单次前向推理一次性预测未来连续 H 步动作序列而非单步动作，以摊薄推理开销并抑制累积误差">动作分块（Action Chunking）</a>一次性预测未来长度为 $H$ 的动作块 $\mathbf{a}_{t:t+H} = (\mathbf{a}_t, \mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+H-1})$，实际只按开环方式连续执行前 $s_{\text{exec}} \le H$ 步（执行视野 Execution Horizon），随后重新采集最新图像发起下一轮推理。

### 同步阻塞（Synchronous Blocking）的物理代价

在最朴素的同步部署架构中，控制线程执行完 $s_{\text{exec}}$ 步后才触发推理，并在等待 $T_{\text{infer}}$ 返回期间**停止下发新目标位姿**（即保持最后一帧目标不动）。按全书统一符号（详见 [核心公式、坐标系与延迟估算速查表](/books/embodied-vla/toolkit/formulas-and-ledgers)），由于底层 1 kHz 伺服控制耗时 $T_{\text{ctrl}}$ 在实时线程中与高层推理并行执行，策略往返链路跨越的离散控制步数为**推理延迟步数**：

$$
d_{\text{inf}} \;=\; \left\lceil \frac{T_{\text{sense}} + T_{\text{infer}} + T_{\text{comm}}}{\Delta t_{\text{exec}}} \right\rceil
$$

以 $f_{\text{ctrl}} = 50\text{ Hz}$（$\Delta t_{\text{exec}} = 20\text{ ms}$）、块长 $H = 50$（1.0 s）、执行视野 $s_{\text{exec}} = 25$（500 ms）为例，若单次端到端推理总耗时为 $100\text{ ms}$，则 $d_{\text{inf}} = 5$ 步。同步阻塞执行会立即暴露三类典型工程问题：
1. **周期性停顿（Stuttering）**：每运动 500 ms，机械臂就要停顿 100 ms，等效平均速度折损 $d_{\text{inf}} / (s_{\text{exec}} + d_{\text{inf}}) = 16.7\%$，且高频启停产生的惯性冲击容易导致夹爪中的易碎或光滑物体滑脱。
2. **块边界不连续与高 Jerk 尖峰**：新预测的动作块起点 $\mathbf{a}^{\text{new}}_0$ 与旧块终点 $\mathbf{a}^{\text{old}}_{s_{\text{exec}}-1}$ 之间缺乏动力学连续约束，尤其当推理期间发生环境扰动或模型在两个等效模式（如从左侧或右侧绕过障碍）间切换时，瞬间位置阶跃 $\Delta q$ 会被底层 PD 控制器放大为明显的加速度尖峰与加加速度（Jerk $= \dddot{q}$）冲击。
3. **响应滞后与开环盲区**：为了摊薄停顿占比，工程师往往被迫调大 $s_{\text{exec}}$（例如从 10 步拉长到 40 步），但这会让系统在长达 800 ms 的开环盲区内无法响应目标滑动或碰撞，显著放大<a class="term-ref" href="/books/embodied-vla/glossary#compounding_error" title="模仿学习在闭环执行中微小的单步误差随时间步逐级放大、把策略推向训练集未覆盖的分布外状态的退化现象">累积误差</a>。

---

## 17.2 时间集成（Temporal Ensembling）：平滑机制与多峰均化陷阱

为了既保留高频视觉反馈（小 $s_{\text{exec}}$，甚至每步重推理）又抑制块间抖动，ACT（Zhao et al., 2023）提出了<a class="term-ref" href="/books/embodied-vla/glossary#temporal_ensembling" title="对不同历史时刻预测出的同一目标时刻动作进行指数衰减加权平均，以平滑轨迹抖动的后处理策略">时间集成（Temporal Ensembling）</a>。当模型在多个历史时刻 $t_k \le t$ 都对当前执行时刻 $t$ 给出了动作预测 $\hat{\mathbf{a}}_{t \mid t_k}$（需满足 $t - t_k \lt H$），控制端按指数衰减权重 $w_i = \exp(-m \cdot i)$ 对这些重叠预测做加权融合：

$$
\mathbf{a}^{\text{ens}}_t \;=\; \frac{\sum_{i=0}^{L-1} \exp(-m \cdot i)\,\hat{\mathbf{a}}_{t \mid t - i}}{\sum_{i=0}^{L-1} \exp(-m \cdot i)}, \qquad m \gt 0
$$

其中 $i = t - t_k$ 为预测的“陈旧度”（距离发起推理已过去多少步），超参 $m$ 控制新旧预测的权重分配：
- **$m$ 越大（如 $m = 0.1\text{–}0.2$）**：权重迅速向最新观测集中，响应敏捷但平滑效果减弱；
- **$m$ 越小（如 $m = 0.01$）**：几乎等权平均历史多帧，轨迹更平滑但会引入明显相位滞后（约 $(L-1)/2$ 步）。

::: warning 时间集成的关键局限：与多峰生成策略（Diffusion / Flow Matching）的冲突
时间集成仅在**单峰确定性动作分布**（如固定工位抓取、ACT 的单模态 VAE 解码）下表现良好。在面对多峰策略（如 <a class="term-ref" href="/books/embodied-vla/glossary#diffusion_policy" title="通过去噪扩散概率模型建模多峰连续动作块分布的机器人模仿学习策略">Diffusion Policy</a> 或 <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过学习从高斯噪声到目标动作块的直线条件速度场，在少量 ODE 积分步内生成高质量连续动作的生成式方法">Flow Matching</a>）时，如果 $t-1$ 时刻采样到“从障碍物左侧绕行”（$\Delta y = -5\text{ cm}$），而 $t$ 时刻采样到“从右侧绕行”（$\Delta y = +5\text{ cm}$），指数加权平均会直接算出 $\Delta y = 0$——**导致机械臂直接朝障碍物正中央移动并发生碰撞**。因此，现代生成式 VLA（如 $\pi_0$、GR00T N1）已逐步弃用朴素跨块平均，转而采用异步条件修复拼接。
:::

---

## 17.3 实时异步执行与实时块推理（RTC）原理解析

要同时缓解停顿、相位滞后与多峰均化问题，核心思路是**将控制执行线程与 GPU 推理线程解耦**，让机械臂在执行当前动作块 $\mathbf{A}^{\text{prev}}$ 的同时，GPU 在后台并行计算下一动作块 $\mathbf{A}^{\text{next}}$——这正是 Physical Intelligence 提出的<a class="term-ref" href="/books/embodied-vla/glossary#rtc" title="Real-Time Chunking：控制线程执行旧动作块的同时后台异步生成新动作块，并将推理延迟期间不可逆的已执行前缀作为条件约束做软掩码修复拼接的实时算法">实时异步块推理（Real-Time Chunking, RTC）</a>的核心设计。

### 异步流水线的时间几何约束

假设当前动作块 $\mathbf{A}^{\text{prev}}$ 长度为 $H$，控制线程按 $\Delta t_{\text{exec}}$ 匀速消费其中的动作。当消费到第 $s_{\text{exec}}$ 步时，系统抓取最新观测 $\mathbf{o}_{t}$ 唤醒后台推理线程；但推理需要消耗 $d_{\text{inf}}$ 步才能返回新块 $\mathbf{A}^{\text{next}}$。因此，在推理完成并完成队列热切换（Hot-Swap）的时刻，旧块已经执行到了第 $s_{\text{exec}} + d_{\text{inf}}$ 步。为确保队列不发生缓冲耗尽（Buffer Underrun），三者必须满足异步实时不等式：

$$
d_{\text{inf}} \;\le\; s_{\text{exec}} \;\le\; H - d_{\text{inf}} \qquad \Longrightarrow \qquad H \;\ge\; 2\,d_{\text{inf}}
$$

这一不等式划定了三条基本时序约束：
1. **$s_{\text{exec}} \ge d_{\text{inf}}$**：新推理触发间隔不得短于单次推理耗时，否则后台推理请求会发生重叠堆积（单卡无并发情况下）；
2. **$s_{\text{exec}} + d_{\text{inf}} \le H$**：新块返回前旧块必须仍有足够余量，否则队列耗尽后会退化为同步停顿；
3. **重叠过渡区间 $[d_{\text{inf}}, H - s_{\text{exec}})$**：旧块尾部尚余 $H - s_{\text{exec}}$ 步未执行，其中前 $d_{\text{inf}}$ 步在推理期间已经被机器人不可逆地执行，剩下的 $H - s_{\text{exec}} - d_{\text{inf}}$ 步则构成新旧两块的时空重叠窗。

### RTC 软掩码修复（Soft-Mask Inpainting）拼接公式

如何让后台基于 Flow Matching / Diffusion 生成的 $\mathbf{A}^{\text{next}}$ 在第 $d_{\text{inf}}$ 步处平滑衔接旧块，同时保留对新视觉观测的即时响应？RTC 将跨块拼接建模为**测试时条件修复（Inference-Time Inpainting）问题**，对新块的 $H$ 个时间步施加三段式权重掩码 $W_k \in [0, 1]$（$k = 0, \dots, H-1$）：

$$
W_k \;=\; \begin{cases}
1, & 0 \le k \lt d_{\text{inf}} \quad \text{（已承诺执行的冻结前缀，强约束贴合旧块）} \\[4pt]
c_k \cdot \frac{e^{c_k} - 1}{e - 1}, & d_{\text{inf}} \le k \lt H - s_{\text{exec}} \quad \text{（指数平滑衰减的软引导过渡带）} \\[4pt]
0, & k \ge H - s_{\text{exec}} \quad \text{（完全自由生成区，充分响应最新观测）}
\end{cases}
$$

其中 $c_k = \frac{(H - s_{\text{exec}}) - k}{H - s_{\text{exec}} - d_{\text{inf}}} \in (0, 1]$。在去噪或 Flow Matching 的每一步 ODE 积分中，RTC 通过伪逆引导（Pseudo-Inverse Guidance, $\Pi$GDM）把旧块剩余前缀 $\mathbf{A}^{\text{prev}}_{s_{\text{exec}}:H}$ 按权重 $W_k$ 注入速度场修正项，使新块在 $k \lt d_{\text{inf}}$ 处紧密对齐已执行的物理轨迹，并在过渡带平滑切换至新模态，从而有效避免多峰均化碰撞与块边界加速度跳变。

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch17-rtc-async-chunking.svg" alt="同步阻塞停顿与异步 RTC 动作块前瞻拼接时序对比图" loading="lazy">
  <figcaption><span class="book-figure__label">图 17-1</span>三种动作块执行方式的时序与加速度剖面对比：同步阻塞在每个推理窗产生 <i>d</i><sub>inf</sub> 步停顿与高 Jerk 尖峰；异步简单覆盖在切换点产生位置阶跃；RTC 通过冻结前 <i>d</i><sub>inf</sub> 步并用软掩码 <i>W</i><sub><i>k</i></sub> 引导新块生成，实现零停顿且 <i>C</i><sup>2</sup> 级平滑的连续轨迹。</figcaption>
</figure>

---

## 17.4 四种块执行策略的量化对照与参数设计参考

在 50 Hz 控制频率（$\Delta t_{\text{exec}} = 20\text{ ms}$）、块长 $H = 50$（1.0 s）、端到端推理延迟 $T_{\text{infer}} = 100\text{ ms}$（$d_{\text{inf}} = 5$）的典型双臂插接任务下，四种执行策略的工程指标对比如下：

| 执行策略 | 执行视野 $s_{\text{exec}}$ | 停顿时间占比 | 多峰分布兼容性 | 块边界最大 Jerk | 动态目标响应延迟 | 典型适用场景 |
| --- | --- | --- | --- | --- | --- | --- |
| **同步阻塞（Sync Chunking）** | 25 步（500 ms） | **16.7%** | 高（不跨块混合） | 极高（阶跃冲击） | 500–600 ms | 仅适合静态桌面早期验证 |
| **时间集成（Temporal Ensembling）** | 1–5 步 | 0%（需异步） | **极差（易均化碰撞）** | 极低（平滑滤波） | 250–450 ms（相位滞后） | ACT 等确定性单峰任务 |
| **异步双缓冲硬切（Naive Async）** | 15 步（300 ms） | 0% | 高 | 中高（切换点微跳） | 100–300 ms | 动作缓变、带底层平滑插值的抓放 |
| **异步 RTC 软掩码拼接** | **10–15 步** | **0%** | **高（条件锁定单模态）** | **低（连续平滑）** | **100–200 ms** | **$\pi_0$ / Flow Matching 动态精细操作** |

### 工程参数速查与双线程落地细节

在生产代码（可参见 [最小可运行 Python 工具箱](/books/embodied-vla/toolkit/reference-code) 中的 `RtcAsyncActionQueue`）中部署异步块队列时，需注意三条实现细节：
1. **以推理 P99 而非 P50 定 $d_{\text{inf}}$**：若推理 P50 为 60 ms（3 步），但 P99 为 115 ms（6 步），按 3 步设冻结窗口会导致 1% 的切换帧出现“预测尚未返回，机器人已越过对齐点”的时空错位。工程上应取 $d_{\text{inf}} = \lceil T_{\text{P99}} / \Delta t_{\text{exec}} \rceil + 1$ 预留 1 步抖动余量。
2. **相对增量（Delta）vs 绝对位姿（Absolute）切换基准**：使用 <a class="term-ref" href="/books/embodied-vla/glossary#delta_action" title="以当前状态为参考原点输出相对位置/姿态增量而非全局绝对目标的动作编码方式">相对增量动作</a> 时，新块必须以**发起推理那一刻记录的观测锚点 $\mathbf{q}_{t_0}$** 为基准累加展开，严禁以新块到达时的最新状态 $\mathbf{q}_{t_0 + d_{\text{inf}}}$ 重新叠加，否则会把推理期间走过的位移重复累加两遍。
3. **尾部平滑退化保护（Buffer Drain Fallback）**：如果推理节点出现网络抖动且超过 $H - s_{\text{exec}}$ 步，控制队列剩余动作不足 3 步时，必须自动触发指数速度衰减直至安全悬停（Zero-Velocity Hold），避免重复下发最后一帧增量动作导致机械臂持续漂移并撞击桌面。

你可以通过下方交互实验调节推理延迟 $T_{\text{infer}}$、控制频率 $f_{\text{ctrl}}$、块长 $H$ 与执行视野 $s_{\text{exec}}$，直观观察同步阻塞停顿与异步 RTC 轨迹在位置、速度及最大 Jerk 上的显著差异：

<VlaRtcChunkWidget />

::: tip 何时优先选用 Naive Async + 样条过渡，而非梯度引导 RTC？
如果你的模型是低延迟轻量 VLA（如 SmolVLA 端到端 $T_{\text{infer}} \le 30\text{ ms}$，$d_{\text{inf}} = 2$）且动作频率不超过 30 Hz，在切换边界做 3–4 步的**五次多项式（Quintic Spline）或三次 Hermite 轨迹过渡**通常就能将 Jerk 降低约 80%，且不增加反向传播显存开销；只有当 $d_{\text{inf}} \ge 4$ 且任务涉及高速动态交互（如接球、叠衣、插拔）时，完整 RTC 引导的边际收益才最为明显。
:::

解决了执行侧隐藏推理延迟的问题后，约束将回到推理本身：即便启用 RTC，只要 $T_{\text{infer}}$ 超过 $H \cdot \Delta t_{\text{exec}} / 2$，异步实时不等式依然无法满足。下一章将围绕 VLA 推理管线，结合 Roofline 模型与 P99 延迟剖析定位各阶段瓶颈，通过剪枝、量化与编译优化将单帧推理延迟压缩到目标预算内。
