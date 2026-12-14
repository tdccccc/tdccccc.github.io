# 来源、口径与许可

<p class="chapter-summary">说明本书在 Tdccccc's Atlas 五部曲中从数字智能迈向物理具身的架构定位、一手论文与开源生态引用口径、2026 年前沿边界与硬件基准，以及 CC BY 4.0 知识共享许可。</p>

## 一、定位与五部曲工程闭环

《具身智能与 VLA 工程：原理、训练与真机落地》是 **Tdccccc's Atlas** 的第五本系统技术专著，与前四部专著体例严格对齐，把大模型的工程方法论完整延伸至三维物理世界，构成从数字智能到物理具身的 **五维全栈工程体系**：

- **第一本** [《LLM 推理工程：原理与方法》](/books/llm-inference/)：沉淀 Roofline 性能建模、KV Cache 显存账、量化与算子调度，为本书第 18 章的 Jetson Orin/Thor 与 RTX 4090 端侧 VLA 延迟 Profiling 和 TensorRT 加速提供底层方法论底座；
- **第二本** [《LLM 强化学习：原理与后训练实践》](/books/llm-rl/)：系统拆解策略梯度、Actor-Critic、DPO 与 GRPO 训练稳定性，与本书第 15 章的离线 RL、HIL-SERL 真机在线微调和 VLA-RL 形成算法与系统直连；
- **第三本** [《LLM 与 Agent 评测：原理、基准与工程实践》](/books/llm-eval/)：建立置信区间、配对显著性检验与统计功效框架，在本书第 21 章直接落地为高昂真机评测成本下的最小样本量与 Sim-Real 相关性协议；
- **第四本** [《LLM 与 Agent 数据工程：原理、配方与迭代飞轮》](/books/llm-data/)：构建多模态视频湖仓、Trajectory IR、清洗漏斗与生产回流飞轮（其中 [专题 C](/books/llm-data/topics/embodied-vla-data) 是本书第三篇的前导引子），在本书全面升维为遥操作同步、LeRobot 物理清洗与 HG-DAgger 真机数据飞轮；
- **第五本（本书）**：把散落在机器人控制、多模态大模型、物理仿真与真机系统工程之间的“跨学科暗知识”彻底打通，围绕**物理闭环延迟、安全包络与真机数据飞轮**三条红线，完整回答 VLA **怎么建模、怎么采数与训练、怎么端侧实时上机、怎么评测与排障**四大工程命题。

全书采用 **6 篇 23 章** 布局，涵盖物理控制底座（第 1–3 章）、VLA 核心架构（第 4–8 章）、具身数据与世界模型（第 9–12 章）、预训练微调与具身 RL（第 13–16 章）、实时端侧部署与防炸机安全（第 17–20 章）及真机评测排障与 SO-101 端到端实战（第 21–23 章），并辅以 4 篇前沿专题（模型档案、灵巧手触觉、移动操作与人形 WBC、视频世界模型）和 3 份工位级工具箱。

---

## 二、资料选用与数字口径原则

1. **一手技术报告与开源生态优先**：书中剖析的代表模型、算法与数据生态（如 RT-2、Octo、OpenVLA、ACT、Diffusion Policy、$\pi_0$/$\pi_{0.5}$、FAST、RTC、GR00T N1、SmolVLA、Helix、OXE、DROID、AgiBot World、LeRobot、Isaac Lab、MuJoCo MJX、Genesis、MimicGen、LAPA、HIL-SERL、HG-DAgger、SIMPLER、LIBERO 等）均追溯至一手论文、技术报告或官方开源实现，并在 [专题 A：经典 VLA 模型、数据集与开源框架全景档案](/books/embodied-vla/topics/model-archive) 集中汇总口径。
2. **时间截点与前沿边界**：本书内容整理截至 **2026 年 11 月**。具体模型权重版本与硬件价格持续迭代，正文着力沉淀**跨代际有效的第一性原理：$\mathrm{SE}(3)$ 几何与动作表征、控制闭环时间账、物理一致性清洗红线、异步推理拼接与硬件级防炸机体系**。
3. **教学算例与基准硬件口径声明**：正文、速查卡与交互实验中的统一参考硬件为单臂 7-DoF（Franka / UR5e）、双臂 14-DoF（ALOHA）与双臂 12-DoF（SO-101，单臂 6-DoF 含夹爪）机械臂本体，`8×H100` 训练节点及 `Jetson AGX Orin 64GB / Jetson Thor / RTX 4090` 端侧推理平台。涉及的端侧耗时、硬件采购报价与微调步数均取 2025–2026 年代表性工程区间作为教学算例，实际部署务必以本机实测 Nsight / PyTorch Profiler 剖面和真实安全标定参数为准。
4. **全局符号唯一源**：全书 23 章与 4 篇专题严格遵循 [核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers)，统一区分控制周期 $\Delta t_{\text{exec}}$、单次推理延迟 $T_{\text{infer}}$、异步延迟步数 $d_{\text{inf}}$、动作块长度 $H$、执行视野 $s_{\text{exec}}$ 与去噪步数 $K_{\text{denoise}}$，避免跨社区文献符号混用。

---

## 三、许可协议

本书全部正文、24 张原创机制矢量图、3 个交互实验组件与参考工具箱代码遵循 **[知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)** 共享。欢迎在保留署名与原站链接的前提下用于具身算法团队内训、高校机器人课程与工程实践二次改编；真机上电运行前请务必先逐项核验 [真机数采、标定与上机防炸机红线清单](/books/embodied-vla/toolkit/deployment-checklist)。
