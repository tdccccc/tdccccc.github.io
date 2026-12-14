# 第三篇：具身数据工程、仿真与世界模型

<p class="chapter-summary">系统拆解 VLA 时代最稀缺也最昂贵的“物理燃料工厂”：从真机遥操作硬件选型、手眼标定与微秒级多模态同步，到 LeRobot 数据湖与六道物理一致性清洗漏斗，再到高并发 GPU 仿真增广、Real-to-Sim 数字孪生，以及第一视角人类视频、潜动作与世界模型预训练。</p>

## 本篇导览

前两篇已经确立了 VLA 的物理控制底座与主流模型架构，但真机落地中最残酷的瓶颈从来不在网络结构本身，而在**高质量物理轨迹的规模、纯度与边际成本**。文本大模型可以低成本抓取百 TB 网页，而机器人真机每一条操作轨迹 $\tau = (\mathbf{o}_0, \mathbf{q}_0, \mathbf{a}_0, \dots, \mathbf{o}_T)$ 都受限于现实物理时钟、硬件磨损与人工复位。若采集端存在 30 ms 图像-关节不同步、支架松动导致的标定漂移，或者把遥操作员走神停顿的静止死区与暴力碰撞片段直接喂给模型，再先进的 <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="通过学习从噪声分布到目标动作分布的直线条件速度场，用极少积分步数生成高平滑连续动作块的生成建模方法">Flow Matching</a> 或 <a class="term-ref" href="/books/embodied-vla/glossary#fast_tokenizer" title="结合离散余弦变换与 BPE 压缩高频连续动作块的频域分词方法">FAST</a> 架构也只会在真机上学会高频抖动、原地卡死甚至砸桌。

本篇将 [《LLM 与 Agent 数据工程》专题 C](/books/llm-data/topics/embodied-vla-data) 的速览框架彻底展开为工业级四层数据供应链：第 9 章深入真机遥操作采集系统的硬件成本账、$AX = XB$ 手眼标定与 PTP/硬件触发同步工程；第 10 章构建以 <a class="term-ref" href="/books/embodied-vla/glossary#lerobot_format" title="由 Hugging Face LeRobot 推行的具身数据湖标准格式：Parquet 存储高频状态动作表，MP4 存储多视角视频流">LeRobot v2/v3</a> 为核心的具身数据湖与物理一致性清洗留存漏斗；第 11 章借助 Isaac Lab、MuJoCo MJX、Genesis、MimicGen 与 3DGS 把真机种子数据放大 100–1,000 倍；第 12 章打通互联网海量第一视角人类操作视频，拆解潜动作（LAPA/Genie）与视频世界模型的预训练范式。

阅读本篇时，建议配合 [真机数采、标定与入库红线清单](/books/embodied-vla/toolkit/deployment-checklist) 与 [最小可运行 VLA 参考代码箱](/books/embodied-vla/toolkit/reference-code) 中的物理轨迹清洗模块同步对照；对神经仿真器前沿有更深需求的读者可延伸至 [专题 D：视频世界模型与神经仿真器前沿深潜](/books/embodied-vla/topics/world-models-sim2real)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-09">
    <div>
      <div class="part-card__num">CHAPTER 09</div>
      <div class="part-card__title">第 9 章 · 真机遥操作采集系统：硬件选型、标定与同步工程</div>
      <p class="part-card__desc">主从同构臂（ALOHA/SO-101）vs VR/外骨骼成本账、手眼标定数学与复检、硬件触发同步与多路带宽账本。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-10">
    <div>
      <div class="part-card__num">CHAPTER 10</div>
      <div class="part-card__title">第 10 章 · 具身数据湖、LeRobot 格式与物理一致性清洗流水线</div>
      <p class="part-card__desc">RLDS 到 LeRobot v2/v3（Parquet + MP4）存储跃迁、GOP 与随机解码吞吐账、六道物理清洗留存漏斗。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-11">
    <div>
      <div class="part-card__num">CHAPTER 11</div>
      <div class="part-card__title">第 11 章 · 高并发仿真、域随机化与 Real-to-Sim-to-Real 合成工厂</div>
      <p class="part-card__desc">Isaac Lab / MJX / Genesis 吞吐横评、视觉与动力学域随机化、MimicGen 轨迹增广与 3DGS 数字孪生。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-12">
    <div>
      <div class="part-card__num">CHAPTER 12</div>
      <div class="part-card__title">第 12 章 · 人类第一视角视频、潜动作与世界模型预训练</div>
      <p class="part-card__desc">Ego4D / Ego-Exo4D 数据形态差、人手 MANO 重定向、LAPA 潜动作码本与动作条件视频世界模型数据账。</p>
    </div>
  </a>
</div>
