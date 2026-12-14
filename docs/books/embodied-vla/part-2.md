# 第二篇：VLA 核心架构与动作生成范式

<p class="chapter-summary">深入解剖现代 VLA 模型的“眼睛、大脑与小脑”：从多视角视觉编码器、3D 空间位置注入与 VLM 基座选型出发，正面拆解离散动作 Token 化（含 FAST 频域压缩）与连续动作专家（ACT / Diffusion Policy / Flow Matching）的精度与延迟博弈，并延伸至快慢双系统分层架构与跨本体统一表征横评。</p>

## 本篇导览

理解了物理闭环的硬约束后，架构设计不再是“盲目追最新论文”，而是在**语义泛化能力、亚毫米连续控制精度、端侧推理延迟与跨本体迁移性**四维帕累托前沿上做精准工程权衡。为什么 OpenVLA 的 256 档均匀分箱在 50 Hz 高频控制下会遭遇“时间冗余陷阱”？为什么 $\pi_0$ 与 GR00T N1 不约而同地转向“VLM 主干 + 连续 Flow Matching 动作专家”的混合架构？当单臂 7-DoF Franka 与双臂 14-DoF ALOHA 混入同一个训练集时，不同自由度与视角该如何对齐？

本篇用五章构建完整的 VLA 架构全景：第 4 章拆解 SigLIP/DINOv2 双视觉塔、3D 深度/点云/相机位姿注入与 VLM 基座选型算力账；第 5 章剖析从 RT-2/OpenVLA 均匀分箱到 FAST（DCT + BPE）频域动作压缩的理论极限与解码成本；第 6 章推演 ACT、Diffusion Policy 与 Flow Matching 的数学等价与采样加速（含交互实验）；第 7 章拆解 System 2 慢思考与 System 1 快控制的异步双系统（Helix / GR00T N1 / $\pi_{0.5}$）；第 8 章汇总跨本体动作空间对齐策略，并给出六大主流开源/标杆 VLA 架构的硬核工程横评。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-04">
    <div>
      <div class="part-card__num">CHAPTER 04</div>
      <div class="part-card__title">第 4 章 · 视觉编码、3D 空间注入与 VLM 基座选型</div>
      <p class="part-card__desc">SigLIP + DINOv2 双塔语义与几何互补、多相机视觉 Token 预算账、3D 空间注入路径与 0.5B–7B 基座权衡。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-05">
    <div>
      <div class="part-card__num">CHAPTER 05</div>
      <div class="part-card__title">第 5 章 · 离散动作 Token 化：从均匀分箱到频域编码（FAST）</div>
      <p class="part-card__desc">256 档均匀分箱量化误差、高频相邻步坍缩陷阱、FAST 的 DCT + BPE 频域压缩与自回归解码延迟账。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-06">
    <div>
      <div class="part-card__num">CHAPTER 06</div>
      <div class="part-card__title">第 6 章 · 连续动作专家：ACT、Diffusion Policy 与 Flow Matching</div>
      <p class="part-card__desc">CVAE 隐变量、DDPM/DDIM 分数匹配、直线流匹配 ODE 与混合专家跨模态注意力（含交互实验）。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-07">
    <div>
      <div class="part-card__num">CHAPTER 07</div>
      <div class="part-card__title">第 7 章 · 快慢双系统（System 2 + System 1）与分层具身规划</div>
      <p class="part-card__desc">7–9 Hz 语义规划与 50–200 Hz 运动控制的频率解耦、潜在目标/子指令接口与 Helix/GR00T N1/π0.5 剖析。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-08">
    <div>
      <div class="part-card__num">CHAPTER 08</div>
      <div class="part-card__title">第 8 章 · 跨本体（Cross-Embodiment）统一表征与架构横评</div>
      <p class="part-card__desc">零填充/本体 Token/投影路由三种异构融合范式，及 OpenVLA/Octo/π0/GR00T N1/SmolVLA/Helix 全面横评。</p>
    </div>
  </a>
</div>
