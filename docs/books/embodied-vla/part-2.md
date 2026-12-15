# 第二篇：VLA 核心架构与动作生成范式

<p class="chapter-summary">深入剖析现代 VLA 模型的核心组件：从多视角视觉编码器、3D 空间信息注入与 VLM 基座选型出发，系统对比离散动作 Token 化（含 FAST 频域压缩）与连续动作专家（ACT、Diffusion Policy、Flow Matching）在精度与延迟上的取舍，并进一步讨论快慢双系统分层架构与跨本体统一表征。</p>

## 本篇导览

理解物理闭环的实时与几何约束之后，架构设计不再是盲目追随最新论文，而是在**语义泛化能力、亚毫米级连续控制精度、端侧推理延迟与跨本体迁移性**四个维度之间做工程权衡。例如，为什么 OpenVLA 的 256 档均匀分箱在 50 Hz 高频控制下会出现时间冗余问题？为什么 $\pi_0$ 与 GR00T N1 都采用“VLM 主干 + 连续 Flow Matching 动作专家”的混合结构？当单臂 7-DoF Franka 与双臂 14-DoF ALOHA 共用同一个训练集时，不同的自由度与相机视角又该如何对齐？

本篇用五章梳理现代 VLA 的核心架构：第 4 章分析 SigLIP 与 DINOv2 双视觉编码器、3D 深度/点云/相机位姿注入方法以及 VLM 基座的算力预算；第 5 章介绍从 RT-2、OpenVLA 均匀分箱到 FAST（DCT + BPE）频域动作压缩的原理与解码延迟；第 6 章推导 ACT、Diffusion Policy 与 Flow Matching 的数学联系及采样加速方法（附交互实验）；第 7 章分析 System 2 慢速规划与 System 1 快速控制的异步双系统架构（Helix、GR00T N1、$\pi_{0.5}$）；第 8 章总结跨本体动作空间对齐策略，并对六种主流 VLA 架构进行系统对比。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-04">
    <div>
      <div class="part-card__num">CHAPTER 04</div>
      <div class="part-card__title">第 4 章 · 视觉编码、3D 空间注入与 VLM 基座选型</div>
      <p class="part-card__desc">SigLIP 与 DINOv2 双编码器互补、多相机视觉 Token 预算、3D 空间注入路径，以及 OpenVLA / π₀ / SmolVLA 架构对比与 π₀ 前向张量流实例。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-05">
    <div>
      <div class="part-card__num">CHAPTER 05</div>
      <div class="part-card__title">第 5 章 · 离散动作 Token 化：从均匀分箱到频域编码（FAST）</div>
      <p class="part-card__desc">256 档均匀分箱的量化误差、高频相邻步冗余问题、FAST 的 DCT + BPE 频域压缩与自回归解码延迟分析。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-06">
    <div>
      <div class="part-card__num">CHAPTER 06</div>
      <div class="part-card__title">第 6 章 · 连续动作专家：ACT、Diffusion Policy 与 Flow Matching</div>
      <p class="part-card__desc">CVAE 隐变量、DDPM/DDIM 扩散去噪、直线流匹配 ODE 与混合动作专家跨模态注意力（附交互实验）。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-07">
    <div>
      <div class="part-card__num">CHAPTER 07</div>
      <div class="part-card__title">第 7 章 · 快慢双系统（System 2 + System 1）与分层具身规划</div>
      <p class="part-card__desc">7–9 Hz 语义规划与 50–200 Hz 运动控制的频率解耦、潜向量与子指令接口，以及 Helix、GR00T N1 与 π0.5 架构分析。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-08">
    <div>
      <div class="part-card__num">CHAPTER 08</div>
      <div class="part-card__title">第 8 章 · 跨本体（Cross-Embodiment）统一表征与架构横评</div>
      <p class="part-card__desc">零填充、本体 Token 与投影路由三种异构对齐方法，主流 VLA 横向对比，以及 π₀→π₀.₇、GR00T N1–N1.6、Gemini Robotics 与开源生态的代际演化。</p>
    </div>
  </a>
</div>
