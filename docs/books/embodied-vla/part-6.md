# 第六篇：评测基准、排障归因与端到端实战

<p class="chapter-summary">建立可复现、可做统计检验的真机评测体系与系统化排查流程：用置信区间与功效分析避免基于极小样本的误判，用二分隔离定位从相机标定到策略推理的各类故障根因，并完整复盘从零搭建开源 VLA 真机系统到通过 HG-DAgger 将成功率提升至 88% 的端到端实战。</p>

## 本篇导览

具身智能研发中一个常见误区，是依赖少量演示片段而非统计评测来判断改动是否有效：例如只挑选光照理想、物体摆正的录屏，或在真机上仅测 5 个回合，看到成功率从 60% 升至 80% 就合并代码，次日桌面角度或光照略有变化，成功率便回落到 20%。另一个高频问题是，当真机出现抓偏、抖动或忽略语言指令时，缺乏系统化的归因方法，导致算法、数据与机电团队难以快速定位问题所在。

本篇通过三章完成评测、排查与端到端工程实践的衔接：
- **第 21 章（仿真与真机统计评测）**：衔接 [《LLM 与 Agent 评测》](/books/llm-eval/) 的测量学框架，建立仿真基准（SIMPLER / LIBERO / CALVIN）与真机网格化固定初态协议，推导 Wilson 置信区间、配对 A/B 检验最小回合数 $N_{\text{ep}}$ 及 Sim-Real 相关性度量 $r_{\text{sr}}$。
- **第 22 章（常见故障分类与系统化排查）**：将 VLA 真机异常归纳为感知定位、坐标系/归一化、时间/延迟、接触物理与长程语义五类常见故障，给出 6 步二分隔离定位（Bisect）与离线回放重演（Replay）排查流程。
- **第 23 章（端到端实战复盘）**：以开源低成本 **SO-101 双臂桌面操作** 为例，完整记录 BOM 硬件成本明细、标定与 LeRobot 100 条遥操作采集清洗、SmolVLA / $\pi_0$ 微调超参、TensorRT 异步上机实测，以及通过 2 轮 HG-DAgger 在线纠错迭代将成功率从 **45% 提升至 88%** 的全过程数据记录。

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
      <div class="part-card__title">第 22 章 · 常见故障分类与系统化排查</div>
      <p class="part-card__desc">五类常见故障特征指纹、基于证据的二分隔离定位流程、离线确定性回放诊断与高频异常排查速查。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-23">
    <div>
      <div class="part-card__num">CHAPTER 23</div>
      <div class="part-card__title">第 23 章 · 端到端实战：从零搭建开源 VLA 真机系统</div>
      <p class="part-card__desc">SO-101 硬件成本明细、LeRobot 100 轨数采与清洗、SmolVLA/π₀ 微调、TensorRT 异步部署与 2 轮 HG-DAgger（45%→88%）复盘。</p>
    </div>
  </a>
</div>
