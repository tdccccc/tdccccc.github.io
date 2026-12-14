# 第六篇：评测基准、排障归因与端到端实战

<p class="chapter-summary">建立经得起统计学检验的真机评测体系与工程排障手册：用置信区间与功效分析告别“跑 5 次报喜”的伪提升，用二分归因定位从相机标定到策略推理的每一类失败根因，并完整复盘一套从零硬件搭建到 HG-DAgger 拉升至 88% 成功率的开源 VLA 真机闭环实战。</p>

## 本篇导览

具身智能研发中最容易陷入的陷阱，是**“Demo 驱动的盲目调参”**：挑一条光线完美、物体摆正的录屏对外展示，或在真机上只跑 5 个回合看到成功率从 60% 涨到 80% 就匆忙合入主干，结果隔天换了桌面角度或灯光就暴跌回 20%；更常见的是真机突然抓偏、原地抽搐或无视语言指令时，算法、数据与机电团队互相甩锅，白白耗费数周排查时间。

本篇用三章为全书收官，把评测、诊断与端到端工程交付串成闭环：
- **第 21 章（仿真与真机统计评测）**：联动 [《LLM 与 Agent 评测》](/books/llm-eval/) 的测量学框架，建立仿真基准（SIMPLER / LIBERO / CALVIN）与真机网格化固定初态协议，推导 Wilson 置信区间、配对 A/B 检验最小回合数 $N_{\text{ep}}$ 及 Sim-Real 相关性度量 $r_{\text{sr}}$。
- **第 22 章（失败谱系与系统化排障）**：将 VLA 真机异常归纳为感知定位、坐标系/归一化、时间/延迟、接触物理与长程语义五大失败谱系，给出 6 步二分隔离定位（Bisect）与离线回放重演（Replay）排障手册。
- **第 23 章（端到端实战复盘）**：以开源低成本 **SO-101 双臂桌面操作** 为蓝本，完整公开从 BOM 硬件成本账、标定与 LeRobot 100 条遥操作采集清洗、SmolVLA / $\pi_0$ 微调超参、TensorRT 异步上机实测，到 2 轮 HG-DAgger 纠错将成功率从 **45% 拉升至 88%** 的全链路数据飞轮账本。

实战落地时，可直接复用 [最小可运行 Python VLA 工程工具箱](/books/embodied-vla/toolkit/reference-code) 中的分位数归一化、RTC 队列、轨迹清洗与 Wilson 区间脚本。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-21">
    <div>
      <div class="part-card__num">CHAPTER 21</div>
      <div class="part-card__title">第 21 章 · 仿真评测与真机可复现统计协议</div>
      <p class="part-card__desc">SIMPLER/LIBERO 仿真对齐、真机网格化初态协议、Wilson 置信区间、功效分析最小 <i>N</i><sub>ep</sub> 与 <i>r</i><sub>sr</sub> 检验（含交互实验）。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-22">
    <div>
      <div class="part-card__num">CHAPTER 22</div>
      <div class="part-card__title">第 22 章 · VLA 失败谱系与系统化排障归因手册</div>
      <p class="part-card__desc">五大失败谱系特征指纹、零猜想二分隔离定位流、离线确定性回放诊断与高频炸机/退化排障速查。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-23">
    <div>
      <div class="part-card__num">CHAPTER 23</div>
      <div class="part-card__title">第 23 章 · 端到端实战：从零搭一套开源 VLA 真机闭环系统</div>
      <p class="part-card__desc">SO-101 硬件成本账、LeRobot 100 轨数采与清洗、SmolVLA/π₀ 微调、TensorRT 异步部署与 2 轮 HG-DAgger（45%→88%）复盘。</p>
    </div>
  </a>
</div>
