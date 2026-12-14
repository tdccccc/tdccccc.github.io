# 第五篇：实时推理部署、端侧加速与真机系统工程

<p class="chapter-summary">围绕从离线 Checkpoint 到 50 Hz 真机闭环控制的部署链路展开：采用异步动作块拼接（RTC）消除推理停顿，基于 Roofline 与 P99 尾延迟分析优化端侧 Orin/Thor 推理性能，借助 ROS 2 实时通信与 1 kHz 阻抗控制器衔接机电底层，并通过软硬件多层安全包络保障真机运行安全。</p>

## 本篇导览

在 GPU 训练集群上获得较低的验证集 Loss，甚至在仿真器中达到 90% 的成功率，与能够稳定运行 8 小时的真机系统之间，仍然存在四类关键工程问题：

1. **时间同步问题**：VLA 单次前向耗时通常在 40–120 ms，而机械臂控制循环要求每 20 ms（50 Hz）下发一帧动作。若采用朴素同步阻塞执行，机械臂会在每个推理窗口反复启停，诱发机械抖动与物体滑脱。
2. **算力与尾延迟问题**：真机系统关注的不只是离线平均吞吐，更是 **P95/P99 尾延迟**。即便平均延迟只有 35 ms，只要有 1% 的帧因显存带宽饱和、CPU 图像解码抢占或 GC 停顿上升到 150 ms，高速抓取就可能发生碰撞或错位。
3. **跨层通信与底层控制问题**：模型输出的目标位姿或关节角，需要经过 DDS 中间件、局域网云边链路与 500–1,000 Hz 底层阻抗/力矩控制器，才能转化为平顺、可控的电机电流；任一环节的时钟漂移或队列积压，都会把相位滞后放大为闭环振荡。
4. **物理安全问题**：大语言模型产生错误输出最多影响文本质量，VLA 输出异常动作则可能使机械臂以 2 m/s 的速度撞击夹具、损坏设备甚至危及操作员。上线前必须建立独立于策略网络的软硬件安全包络与硬件在环（HIL）验证流程。

本篇用四章拆解真机实时部署栈：第 17 章分析动作分块执行策略、时间集成与实时异步块拼接（RTC）；第 18 章引入 Roofline 与端侧 Latency Profiling 方法论，落地 Jetson AGX Orin 64GB / Thor 与 RTX 4090 的量化与 TensorRT 加速；第 19 章构建 ROS 2 DDS 零拷贝通信、云边协同与高频底层控制器集成；第 20 章给出真机安全包络、急停链与 HIL 硬件安全保护验收规范。

阅读时建议随时对照 [核心公式、坐标系与延迟估算速查表](/books/embodied-vla/toolkit/formulas-and-ledgers) 与 [真机采集、标定与上机安全检查清单](/books/embodied-vla/toolkit/deployment-checklist)。

## 本篇章节

<div class="part-card-grid">
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-17">
    <div>
      <div class="part-card__num">CHAPTER 17</div>
      <div class="part-card__title">第 17 章 · 动作分块、时间集成与实时异步执行（RTC）</div>
      <p class="part-card__desc">同步阻塞停顿根因、指数加权时间集成、延迟步数 <i>d</i><sub>inf</sub> 前瞻拼接与实时异步块推理（含交互实验）。</p>
    </div>
  </a>
  <a class="part-card" href="/books/embodied-vla/chapters/chapter-18">
    <div>
      <div class="part-card__num">CHAPTER 18</div>
      <div class="part-card__title">第 18 章 · VLA 推理加速、量化与端侧部署实战</div>
      <p class="part-card__desc">Roofline 与 P95/P99 Profiling 方法论、Orin/Thor/4090 逐段延迟分解、视觉 Token 剪枝、FP8/INT8/W4A16 与 TensorRT 编译。</p>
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
      <div class="part-card__title">第 20 章 · 真机安全包络、急停与硬件在环（HIL）保护</div>
      <p class="part-card__desc">关节/笛卡尔空间软限位与速度加速度限幅、独立看门狗与双回路急停、影子模式与四级 HIL 渐进放行流程。</p>
    </div>
  </a>
</div>
