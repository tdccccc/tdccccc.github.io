# 第一篇：物理控制与问题建模基础

<p class="chapter-summary">本篇首先明确具身智能与 VLA 工程中的物理控制约束：梳理从经典模块化机器人到通用 VLA 模型的技术演进，建立 SE(3) 刚体几何、旋转参数化与动作空间的建模基础，并量化分析行为克隆的累积误差、多峰分布坍缩以及高频闭环的实时延迟预算。</p>

## 本篇导览

许多从纯文本大语言模型（LLM）或多模态视觉方向转入具身智能的团队，容易陷入一个常见误区：**把机器人动作生成简单视为“更换词表的文本续写”**。但在真实物理环境中，动作执行不可撤销——坐标系偏差 2 度、欧拉角遇到万向锁、均方误差（MSE）回归在“绕左还是绕右”之间输出均值导致碰撞，或是一次 180 ms 的推理延迟抖动，都可能直接触发 Franka 或 UR5e 机械臂的急停保护。

本篇用三章建立全书的物理建模与控制基础：第 1 章给出贯穿全书的概率动作建模与实时闭环约束，对比三代机器人控制方法并分析 VLA 面临的四类物理限制；第 2 章系统介绍世界、基座、末端与相机坐标系的变换关系、$\mathrm{SE}(3)$ 刚体几何、6D 连续旋转以及四种主流动作空间的工程权衡；第 3 章从数学上分析分布偏移导致的 $O(\epsilon T_{\text{ep}}^2)$ 累积误差与多峰平均坍缩，并拆解从传感器曝光到 1 kHz 伺服执行的端到端闭环延迟预算。

阅读时可随时对照 [核心公式、坐标系变换与控制延迟速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) 与 [最小可运行 Python VLA 工具箱](/books/embodied-vla/toolkit/reference-code)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-01">
    <div>
      <div class="part-card__num">CHAPTER 01</div>
      <div class="part-card__title">第 1 章 · 从模块化机器人到 VLA 的演进</div>
      <p class="part-card__desc">全书统一的概率建模与实时控制约束、三代机器人控制方法对比、VLA 四类物理限制，以及数据、算力与延迟估算。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-02">
    <div>
      <div class="part-card__num">CHAPTER 02</div>
      <div class="part-card__title">第 2 章 · 空间几何、运动学与动作空间建模</div>
      <p class="part-card__desc">SE(3) 坐标系变换链、手眼外参误差传播、欧拉角/四元数/6D 连续旋转对比，以及关节与末端动作空间选型。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-03">
    <div>
      <div class="part-card__num">CHAPTER 03</div>
      <div class="part-card__title">第 3 章 · 累积误差、分布偏移与实时控制约束</div>
      <p class="part-card__desc">分布偏移导致的二次累积误差、多峰回归坍缩、动作分块的工程权衡，以及 Orin、Thor 与 RTX 4090 的闭环延迟预算。</p>
    </div>
  </a>
</div>
