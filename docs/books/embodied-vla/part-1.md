# 第一篇：具身第一性原理与物理控制底座

<p class="chapter-summary">先把具身智能与 VLA 工程的“物理闭环账本”算清楚：厘清从经典模块化机器人到通用 VLA 基座的范式迁徙，夯实 SE(3) 刚体几何、旋转参数化与动作空间建模，并量化行为克隆误差滚雪球、多峰坍缩与端到端高频闭环时间账。</p>

## 本篇导览

许多从纯文本 LLM 或视觉多模态转入具身智能的团队，最容易掉进一个致命误区：**把机器人动作生成当成“换了个词表的文本续写”**。然而在物理世界里，没有 `Ctrl+Z` 也没有重试按钮——坐标系差 2 度、欧拉角撞上万向锁、MSE 回归在“绕左还是绕右”中取均值撞墙，或者一次 180 ms 的推理毛刺，都会在毫秒间把几万美元的 Franka 或 UR5e 机械臂送上急停红灯。

本篇用三章夯实全书的第一性原理与物理底座：第 1 章立下全书统一的概率动作生成与实时闭环双账本，拆解三代机器人范式的演进与 VLA 面临的四大物理鸿沟；第 2 章系统讲透世界/基座/末端/相机坐标系变换、$\mathrm{SE}(3)$ 刚体几何、6D 连续旋转与四种主流动作空间的工程取舍；第 3 章从数学上剖析协变量偏移导致的 $O(\epsilon T_{\text{ep}}^2)$ 策略退化、多峰分布平均坍缩，并拆解从传感器曝光到 1 kHz 伺服执行的高频闭环时间账。

阅读时可随时对照 [核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) 与 [最小可运行 Python VLA 工具箱](/books/embodied-vla/toolkit/reference-code)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-01">
    <div>
      <div class="part-card__num">CHAPTER 01</div>
      <div class="part-card__title">第 1 章 · 从模块化机器人到 VLA：具身智能的范式迁徙</div>
      <p class="part-card__desc">全书统一物理闭环账本、三代机器人范式代差、VLA 四大物理鸿沟与数据-算力-延迟端到端总账。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-02">
    <div>
      <div class="part-card__num">CHAPTER 02</div>
      <div class="part-card__title">第 2 章 · 空间几何、运动学与动作空间建模</div>
      <p class="part-card__desc">SE(3) 坐标系链、手眼外参误差传播、欧拉角/四元数/6D 连续旋转对比与关节/末端动作空间选型。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-03">
    <div>
      <div class="part-card__num">CHAPTER 03</div>
      <div class="part-card__title">第 3 章 · 策略退化、协变量偏移与高频闭环时间账</div>
      <p class="part-card__desc">协变量偏移与二次误差滚雪球、多峰回归坍缩、Action Chunking 双刃剑及 Orin/Thor/4090 闭环延迟账。</p>
    </div>
  </a>
</div>
