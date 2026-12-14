# 第五篇：实时推理部署、端侧加速与真机系统工程

<p class="chapter-summary">打通从离线 Checkpoint 到 50 Hz 物理闭环的“最后一公里”：用异步动作块拼接（RTC）消除推理停顿，以 Roofline 与 P99 尾延迟剖析压榨端侧 Orin/Thor 算力，借 ROS 2 实时总线与 1 kHz 阻抗控制器衔接机电底层，并用软硬件多层安全包络守住永不炸机的工程底线。</p>

## 本篇导览

在 GPU 训练集群上跑出漂亮的验证集 Loss，甚至在仿真器里拿到 90% 成功率，距离一台能够稳定运行 8 小时的真机系统依然隔着四道硬核工程鸿沟：

1. **时间同步鸿沟**：VLA 单次前向耗时动辄 40–120 ms，而机械臂控制循环要求每 20 ms（50 Hz）下发一帧动作。若采用朴素同步阻塞执行，机械臂会在每次推理窗口原地“急停—猛冲”，诱发剧烈机械抖动与物体滑脱。
2. **算力与尾延迟鸿沟**：真机系统关心的不是离线平均吞吐，而是 **P95/P99 尾延迟**。哪怕平均延迟只有 35 ms，只要 1% 的帧因为显存带宽打满、CPU 图像解码抢占或 GC 停顿飙升到 150 ms，高速抓取就会撞桌或错位。
3. **跨层通信与底层控制鸿沟**：模型输出的目标位姿或关节角，必须穿过 DDS 中间件、局域网云边链路与 500–1,000 Hz 底层阻抗/力矩控制器，才能转化为安全平顺的电机电流；任何一环的时钟漂移或队列堆积都会把相位滞后直接放大为闭环振荡。
4. **物理安全鸿沟**：大模型产生幻觉最多输出一段胡言乱语，VLA 产生动作幻觉则会以 2 m/s 撞毁数万元机械臂或击伤操作员。上线前必须建立独立于策略网络的硬软件安全包络与硬件在环（HIL）验机红线。

本篇用四章完整拆解真机实时部署栈：第 17 章深入动作分块执行策略、时间集成与实时异步块拼接（RTC）；第 18 章引入 Roofline 与端侧 Latency Profiling 方法论，落地 Jetson AGX Orin 64GB / Thor 与 RTX 4090 的量化与 TensorRT 加速；第 19 章构建 ROS 2 DDS 零拷贝通信、云边协同与高频底层控制器集成；第 20 章给出真机安全包络、急停链与 HIL 防炸机验收规范。

阅读时建议随时对照 [核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) 与 [首次上机安全防炸机红线清单](/books/embodied-vla/toolkit/deployment-checklist)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-17">
    <div>
      <div class="part-card__num">CHAPTER 17</div>
      <div class="part-card__title">第 17 章 · 动作分块、时间集成与实时异步执行（RTC）</div>
      <p class="part-card__desc">同步阻塞顿挫根因、指数加权时间集成、延迟步数 <i>d</i><sub>inf</sub> 前瞻拼接与实时异步块推理（含交互实验）。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-18">
    <div>
      <div class="part-card__num">CHAPTER 18</div>
      <div class="part-card__title">第 18 章 · VLA 推理加速、量化与端侧部署实战</div>
      <p class="part-card__desc">Roofline 与 P95/P99 Profiling 方法论、Orin/Thor/4090 逐段延迟拆账、视觉 Token 剪枝、FP8/INT8/W4A16 与 TensorRT 编译。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-19">
    <div>
      <div class="part-card__num">CHAPTER 19</div>
      <div class="part-card__title">第 19 章 · 机器人通信中间件、云边协同与底层控制器集成</div>
      <p class="part-card__desc">ROS 2 DDS QoS 与 Iceoryx 零拷贝、云边双机 gRPC/WebRTC 延迟预算、PTP 时钟同步与 1 kHz 阻抗控制器衔接。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-20">
    <div>
      <div class="part-card__num">CHAPTER 20</div>
      <div class="part-card__title">第 20 章 · 真机安全包络、急停体系与硬件在环（HIL）防炸机工程</div>
      <p class="part-card__desc">关节/笛卡尔空间软限位与速度加速度钳位、独立看门狗与双回路急停、影子模式与四级 HIL 渐进放行体系。</p>
    </div>
  </a>
</div>
