# 第四篇：VLA 预训练、微调与具身强化学习

<p class="chapter-summary">打通从海量多模态原料到真机高成功率策略的完整训练闭环：拆解大规模 VLA 预训练的图文协同配方与 8×H100 显存吞吐账、面向具体工位的高效微调与 1%–99% 分位数动作归一化、真机在线强化学习（HIL-SERL / VLA-RL），以及人机协同纠错（HG-DAgger）驱动的真机数据飞轮。</p>

## 本篇导览

把干净的真机轨迹、仿真合成轨迹与人类第一视角视频装进 LeRobot 数据湖之后，真正的工程分水岭才刚刚开始：**如何把这些异构多模态数据炼成一个既保留通用语言泛化与视觉定位能力，又能在真机上以 90%+ 成功率稳定完成接触丰富任务的策略？**

直接拿几百条真机轨迹暴力全参微调 VLM 基座，往往三轮内就会引发语言遗忘与视觉过拟合；沿用均值-方差标准化动作空间，一颗传感器跳变毛刺就能把有效控制量程压缩十倍；而只做离线行为克隆（BC），在长程任务中又逃不过 <a class="term-ref" href="/books/embodied-vla/glossary#compounding_error" title="离线模仿学习中每步微小预测误差随时间步累积，使状态逐步偏离示范分布最终导致任务失控的现象">协变量偏移与误差累积</a> 的宿命。本篇四章逐级攻破上述痛点：第 13 章揭示大规模 VLA 预训练与 <a class="term-ref" href="/books/embodied-vla/glossary#co_training" title="在 VLA 训练中按一定比例混入通用 VLM 图文问答与定位数据，防止语言与视觉语义泛化退化的联合训练方法">图文协同训练（Co-Training）</a> 的采样配比、数据加载 I/O 与 `8×H100` 训练算力账；第 14 章聚焦面向真实产线与桌面的高效适配，深挖 Full SFT vs LoRA vs Action Expert 微调谱系及 <a class="term-ref" href="/books/embodied-vla/glossary#quantile_norm" title="使用 1% 与 99% 分位数替代极值对连续动作各维归一化，避免单点传感器毛刺压缩有效动作量程的标准化方法">1%–99% 分位数归一化</a> 的隐形雷区；第 15 章衔接 [《LLM 强化学习》](/books/llm-rl/) 的策略优化方法论，落地离线 RL、真机在环 <a class="term-ref" href="/books/embodied-vla/glossary#hil_serl" title="结合少量示范、视觉分类奖励器、人类安全接管与高频离线策略更新的真机在线样本高效强化学习框架">HIL-SERL</a> 与面向 VLA 的 GRPO/DPO 后训练；第 16 章则构建可复用的 <a class="term-ref" href="/books/embodied-vla/glossary#hg_dagger" title="策略自主执行过程中仅在偏离安全轨迹或即将失误时由人类即时接管修正，并将修正段回流训练的交互式模仿学习闭环">HG-DAgger</a> 人机协同纠错飞轮，把每一条真机失败日志变成下一版的成功率跃升。

阅读本篇可随时对照 [核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) 与 [经典 VLA 模型、数据集与开源框架全景档案](/books/embodied-vla/topics/model-archive)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-13">
    <div>
      <div class="part-card__num">CHAPTER 13</div>
      <div class="part-card__title">第 13 章 · 大规模 VLA 预训练与图文协同训练（Co-Training）配方</div>
      <p class="part-card__desc">跨本体采样温度重加权、VLM 图文混训防遗忘、两阶段冻结-解冻课程、视频解码 I/O 与 8×H100 显存吞吐账。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-14">
    <div>
      <div class="part-card__num">CHAPTER 14</div>
      <div class="part-card__title">第 14 章 · 面向真实场景的高效微调（SFT / LoRA / 动作归一化）</div>
      <p class="part-card__desc">OpenPI 与 SmolVLA 微调范式对比、1%–99% 分位数归一化防毛刺、训练-推理归一化统计锁死与小样本泛化排雷。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-15">
    <div>
      <div class="part-card__num">CHAPTER 15</div>
      <div class="part-card__title">第 15 章 · 具身强化学习：从离线 RL 到真机在线微调（HIL-SERL / VLA-RL）</div>
      <p class="part-card__desc">突破人类示范天花板、IQL/Cal-QL 离线启动、HIL-SERL 1–2 小时真机收敛架构，以及 GRPO/DPO 在 VLA 中的落地。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-16">
    <div>
      <div class="part-card__num">CHAPTER 16</div>
      <div class="part-card__title">第 16 章 · 人机协同纠错（DAgger / HG-DAgger）与真机数据飞轮</div>
      <p class="part-card__desc">打破 BC 误差平方律、人类门控接管（HG-DAgger）分叉点采样、纠错权重配比、防自测隔离与多轮迭代 ROI 账本。</p>
    </div>
  </a>
</div>
