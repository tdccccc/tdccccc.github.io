# 来源、口径与许可

<p class="chapter-summary">说明本书在 Tdccccc's Atlas 系列中的定位、一手论文与开源项目引用原则、内容时间截点与参考硬件基准，以及 CC BY 4.0 知识共享许可协议。</p>

## 一、系列定位与全书结构

《具身智能与 VLA 工程：原理、训练与真机落地》是 **Tdccccc's Atlas** 的第五本技术专著。全书沿用前四本的写作体例，将大模型系统工程的方法延伸至三维物理环境与机器人控制，形成衔接软件模型与物理执行系统的系列工程参考：

- **第一本** [《LLM 推理工程：原理与方法》](/books/llm-inference/)：建立 Roofline 性能建模、KV Cache 显存预算、量化与算子调度方法，为本书第 18 章在 Jetson Orin/Thor 与 RTX 4090 上开展端侧 VLA 性能剖析和 TensorRT 加速提供计算分析基础；
- **第二本** [《LLM 强化学习：原理与后训练实践》](/books/llm-rl/)：分析策略梯度、Actor-Critic、DPO 与 GRPO 的训练稳定性，直接衔接本书第 15 章的离线强化学习、HIL-SERL 真机在线微调与 VLA 强化学习方法；
- **第三本** [《LLM 与 Agent 评测：原理、基准与工程实践》](/books/llm-eval/)：给出置信区间、配对显著性检验与统计功效框架，在本书第 21 章应用于高成本真机评测中的最小样本量估算与 Sim-Real 相关性验证协议；
- **第四本** [《LLM 与 Agent 数据工程：原理、配方与迭代飞轮》](/books/llm-data/)：介绍多模态视频存储、Trajectory IR、数据清洗管线与线上数据回流机制（其中 [专题 C](/books/llm-data/topics/embodied-vla-data) 是本书第三篇的前导内容），在本书中进一步具体化为遥操作同步采集、LeRobot 物理一致性清洗与 HG-DAgger 真机人机纠偏迭代；
- **第五本（本书）**：系统梳理机器人控制、多模态大模型、物理仿真与真机系统工程之间的衔接细节，围绕**闭环控制延迟约束、真机安全边界与线上数据迭代**三条主线，回答 VLA 系统的**建模设计、数据采集与训练、端侧实时部署、评测与故障排查**四个核心问题。

全书共 **6 篇 23 章**，涵盖物理控制与问题建模基础（第 1–3 章）、VLA 核心架构（第 4–8 章）、具身数据与世界模型（第 9–12 章）、预训练微调与具身强化学习（第 13–16 章）、实时端侧部署与真机安全防护（第 17–20 章），以及真机评测、排障归因与 SO-101 端到端实践（第 21–23 章），并附带 4 篇扩展专题（模型档案、灵巧手与触觉、移动操作与人形 WBC、视频世界模型）和 3 份工程参考工具箱。

---

## 二、资料选用与数字口径原则

1. **一手技术报告与开源生态优先**：书中剖析的代表模型、算法与数据生态（如 RT-2、Octo、OpenVLA/OFT、ACT、Diffusion Policy、$\pi_0$/$\pi_0$-FAST/$\pi_{0.5}$/$\pi^*_{0.6}$/$\pi_{0.7}$、RTC、GR00T N1/N1.5/N1.6、Gemini Robotics 1.5、SmolVLA、Helix、OXE、DROID、AgiBot World、LeRobot、Isaac Lab、MuJoCo MJX、Genesis、MimicGen、LAPA、HIL-SERL、HG-DAgger、SIMPLER、LIBERO 等）均追溯至一手论文、技术报告或官方开源实现，并在 [专题 A：经典 VLA 模型、数据集与开源框架全景档案](/books/embodied-vla/topics/model-archive) 集中汇总口径。
2. **时间截点与内容侧重**：本书内容整理截至 **2026 年 11 月**。具体模型权重版本与硬件价格会持续变化，正文着重保留**不随单个模型版本轻易失效的基础工程原理：$\mathrm{SE}(3)$ 几何与动作表征、控制闭环延迟预算、物理一致性清洗规则、异步动作块拼接以及硬件级安全防护机制**。
3. **教学算例与基准硬件口径声明**：正文、速查表与交互实验中的统一参考硬件为单臂 7-DoF（Franka / UR5e）、双臂 14-DoF（ALOHA）与双臂 12-DoF（SO-101，单臂 6-DoF 含夹爪）机械臂本体，`8×H100` 训练节点及 `Jetson AGX Orin 64GB / Jetson Thor / RTX 4090` 端侧推理平台。涉及的端侧耗时、硬件采购报价与微调步数均取 2025–2026 年代表性工程区间作为教学算例，实际部署务必以本机实测 Nsight / PyTorch Profiler 剖面和真实安全标定参数为准。
4. **全局符号唯一源**：全书 23 章与 4 篇专题严格遵循 [核心公式、坐标系与延迟估算速查表](/books/embodied-vla/toolkit/formulas-and-ledgers)，统一区分控制周期 $\Delta t_{\text{exec}}$、单次推理延迟 $T_{\text{infer}}$、异步延迟步数 $d_{\text{inf}}$、动作块长度 $H$、执行视野 $s_{\text{exec}}$ 与去噪步数 $K_{\text{denoise}}$，避免跨社区文献符号混用。

---

## 三、许可协议

本书全部正文、26 张原创机制矢量图、3 个交互实验组件与参考工具箱代码遵循 **[知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)** 共享。欢迎在保留署名与原站链接的前提下用于具身算法团队内训、高校机器人课程与工程实践二次改编；真机上电运行前请务必先逐项核验 [真机采集、标定与上机安全检查清单](/books/embodied-vla/toolkit/deployment-checklist)。
