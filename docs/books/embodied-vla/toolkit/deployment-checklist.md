# 真机数采、标定、入库与首次上机防炸机清单

<p class="chapter-summary">工位与实验室常备一页式实操手册：覆盖五类典型具身部署场景的架构选型矩阵、从遥操作数采与标定到首次真机闭环运行的 15 项防炸机硬红线清单、工程安全起手阈值、8 类高频真机异常快速排障表，以及模型发版最小安全清单模板。</p>

> 配套工具：[核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) · [最小可运行 Python VLA 工程工具箱](/books/embodied-vla/toolkit/reference-code)

---

## 一、按本体与场景选型的 VLA 工程决策矩阵

| 落地场景与本体 | 推荐策略范式与动作空间 | 数据采集与迭代策略 | 必配延迟、底层控制与安全底座 | 本书主线 |
| --- | --- | --- | --- | --- |
| **桌面低成本双臂（SO-101 12-DoF / ALOHA 14-DoF）** | ACT / SmolVLA / $\pi_0$ + <a class="term-ref" href="/books/embodied-vla/glossary#action_chunking" title="一次预测未来 H 步连续动作块以抑制复合误差与放宽推理频率">动作分块</a>（关节角绝对/增量） | 主从同构 <a class="term-ref" href="/books/embodied-vla/glossary#teleoperation" title="人类操作员通过主从臂、VR 或空间鼠标实时演示并录制轨迹">遥操作</a> 50–150 条 + 2 轮 <a class="term-ref" href="/books/embodied-vla/glossary#hg_dagger" title="人类在策略跑偏时实时接管纠错并仅回流干预段的数据飞轮">HG-DAgger</a> | <a class="term-ref" href="/books/embodied-vla/glossary#lerobot_format" title="Parquet 状态动作表与 MP4 多视角视频分片同步存储的具身标准格式">LeRobot</a> 清洗 + 异步 <a class="term-ref" href="/books/embodied-vla/glossary#temporal_ensembling" title="对重叠预测动作块按指数衰减加权平均以平滑轨迹">时间集成</a> + 速度/力矩软钳位 | [第 9、16、23 章](/books/embodied-vla/part-6) |
| **工业单臂 7-DoF（Franka / UR5e）** | <a class="term-ref" href="/books/embodied-vla/glossary#flow_matching" title="学习从高斯噪声到动作块直线速度场的少步连续动作生成范式">Flow Matching</a> + 末端 <a class="term-ref" href="/books/embodied-vla/glossary#se3" title="三维空间刚体旋转与平移构成的李群变换">SE(3)</a> <a class="term-ref" href="/books/embodied-vla/glossary#rot6d" title="通过矩阵前两列与 Gram-Schmidt 正交化消除奇异性的连续旋转表示">6D 旋转</a>增量 | 高精度 <a class="term-ref" href="/books/embodied-vla/glossary#hand_eye_calibration" title="求解相机坐标系与机械臂基座或末端之间刚体变换矩阵的标定流程">手眼标定</a> + 空间鼠标/VR 遥操 + 仿真扩增 | 1 kHz 底层伺服 + <a class="term-ref" href="/books/embodied-vla/glossary#impedance_control" title="通过虚拟弹簧阻尼调节接触刚度以实现柔顺防撞的底层控制">阻抗控制</a> + 独立物理急停 | [第 2、19、20 章](/books/embodied-vla/part-5) |
| **高接触精细装配 / 插拔任务** | 视觉-本体-触觉/六维力多模态策略 + 在线 <a class="term-ref" href="/books/embodied-vla/glossary#hil_serl" title="结合人类实时干预与离线高效样本强化学习的真机在线微调框架">HIL-SERL</a> | 少量人类演示冷启动 + 真机受限包络在线 RL | 力矩上限硬切断 + 导纳顺应控制 + <a class="term-ref" href="/books/embodied-vla/glossary#rtc" title="在后台异步推理下一动作块并冻结前缀重叠平滑拼接的实时执行机制">RTC</a> 异步低延迟 | [第 15、17 章](/books/embodied-vla/part-4) |
| **长程多步任务 / 跨场景泛化** | <a class="term-ref" href="/books/embodied-vla/glossary#dual_system" title="低频语义规划 System 2 与高频运动控制 System 1 解耦的快慢分层架构">快慢双系统</a>（VLM 规划 1–5 Hz + 动作专家 50 Hz） | 大规模 <a class="term-ref" href="/books/embodied-vla/glossary#co_training" title="机器人动作轨迹与互联网图文数据联合训练以保住语义泛化">图文协同训练</a> + 人类第一视角视频预训练 | 云边协同解耦 + 断网本地降级悬停看门狗 | [第 7、13、19 章](/books/embodied-vla/part-2) |
| **全离网端侧部署（Orin / Thor）** | 轻量主干（0.5B–3B）+ 少步 Flow（$K_{\text{denoise}} \le 10$） | 目标任务精微调 + <a class="term-ref" href="/books/embodied-vla/glossary#quantile_norm" title="使用 1%–99% 经验分位数将动作映射至 [-1,1] 抵御离群毛刺的归一化">1%–99% 分位数归一化</a> | TensorRT 量化（Thor FP8 / Orin INT8·W4A16）+ Nsight 延迟拆账 + 散热锁频 | [第 14、18 章](/books/embodied-vla/part-5) |

---

## 二、数采、标定、入库与首次上机 15 项防炸机红线清单

任何新采集数据集入库训练，或新权重首次接入真实机械臂通电运行前，必须逐项勾选过闸；**凡标有“硬阻断”的红线失守，严禁上电使能机械臂**：

### 阶段 A：数采与硬件标定（第 9 章）
- [ ] **1. 多视角相机与本体时钟硬件同步**：开启硬件触发或 PTP/NTP 校时，校验同一帧图像时间戳与关节编码器时间戳最大偏差 **$< 5\text{ ms}$**，严禁使用 USB 软轮询导致手眼画面错位。
- [ ] **2. 手眼外参标定与重投影门禁**：使用 ChArUco 标定板完成 Eye-in-Hand / Eye-to-Hand 标定，确保重投影误差 **$< 1.5\text{ px}$**、末端触针物理复测误差 **$< 2\text{ mm}$**，且相机支架螺丝打防松胶并拍照留档。
- [ ] **3. 坐标系右手定则与夹爪符号核对**：逐轴点动验证 $+X / +Y / +Z$ 方向、旋转正方向（右手螺旋）以及夹爪 `0/1` 开闭语义在遥操主手、采集脚本与底层驱动三端完全一致。
- [ ] **4. 成像与光照参数锁定**：关闭所有相机自动曝光、自动白平衡与自动对焦（防止抓手遮挡瞬间画面骤亮骤暗），记录环境照度基准并避免桌面强镜面反光。

### 阶段 B：数据入库、清洗与训练快照（第 10、14 章）
- [ ] **5. LeRobot 格式完整性与帧率单调性体检**：验证 100% MP4 视频可无错随机寻帧解码，视频帧数与 Parquet 状态/动作行数逐条严格对齐，时间戳单调递增且无连续丢帧断崖。
- [ ] **6. 静止死区裁剪与物理尖峰清洗**：执行 <a class="term-ref" href="/books/embodied-vla/glossary#idle_trimming" title="裁剪轨迹首尾及中间停顿的无动作死区帧以防策略学会原地发呆">静止死区裁剪</a> 剔除采集起止犹豫帧；扫描速度与加加速度（Jerk）尖峰，拦截因编码器跳变或遥操断连产生的瞬时大步长脏帧。
- [ ] **7. 1%–99% 分位数归一化统计量指纹锁定**：按每个任务/本体生成独立 `norm_stats.json`，与模型 Checkpoint 哈希绑定存证；核对极端异常值未压扁正常动作量程。
- [ ] **8. 训练—评测物理场景隔离与版本归档**：锁定评测专用初始位姿网格与未见干扰物清单，确保微调数据与评测测试集无同帧/同回合泄漏，并写入不可变数据快照血缘。

### 阶段 C：首次上机安全包络与 HIL 防炸机（第 19、20 章）
- [ ] **9. 独立物理急停（E-Stop）上电前实测（硬阻断）**：开机前空载手动拍下独立硬连线急停按钮，确认直接切断驱动器使能/触发机械抱闸（绝不依赖软件进程或 Wi-Fi 指令停机）。
- [ ] **10. 软件安全包络四重钳位开启（硬阻断）**：在底层控制器侧强制启用 <a class="term-ref" href="/books/embodied-vla/glossary#safety_envelope" title="位于底层控制器的工作空间、关节、速度、加速度与力矩硬限位防炸机边界">安全包络</a>：① 桌面与夹具防撞 XYZ 工作空间盒限位（尤其 Z 轴桌面软限位 $+5\text{ mm}$）② 关节软限位 ③ 单步最大速度/加速度钳位 ④ 关节电流/力矩超限自动卸力。
- [ ] **11. 动作空间与单位指纹自动断言（硬阻断）**：推理客户端启动时自动校验模型元数据声明的动作定义（绝对关节角 vs 相对 <a class="term-ref" href="/books/embodied-vla/glossary#delta_action" title="以当前位姿或关节为基准的相对增量动作指令">Delta 增量</a>、弧度 vs 角度、6D 旋转 vs 轴角、夹爪二值化阈值）与真机控制器严格一致。
- [ ] **12. 离线回放与 20% 限速“无物空跑”（Dry-Run）**：先用训练集中一条真实轨迹开环回放核验驱动无反向；新策略首次上机必须清空桌面易碎品、将速度上限压至 **20%–30%**、手持急停开关观察至少 3 个完整周期。
- [ ] **13. 通信超时看门狗（Watchdog）与安全降级验证**：拔掉推理机网线或人为注入 `500 ms` 延迟，验证底层控制器在超过 $2\text{–}3\times$ 周期未收到新动作块后自动**平滑减速并锁死当前位姿（Hold Position）**，严禁回零位或继续外推旧速度。
- [ ] **14. 底层低刚度阻抗起手与端侧延迟压测**：首次真机接触任务开启柔顺阻抗模式（降低 $K_p$ 刚度与最大接触力）；上机前连续压测 500 帧确认端侧 $P99$ 推理延迟满足 $d_{\text{inf}} \le s_{\text{exec}} \le H - d_{\text{inf}}$。
- [ ] **15. 黑匣子全量遥测录包开启**：开启高频环形缓存录包（多视角图像 + 原始模型输出 Chunk + 钳位后下发指令 + 实际编码器反馈 + 每帧耗时），确保任何一次失败可在 5 分钟内精确回放定位。

---

## 三、工程安全起手阈值与上电前 60 秒口头核对

首次把一条新 VLA 策略接入真实机械臂时，可直接采用以下经实机验证的保守安全起手参数，待连续 10 回合零碰撞后再逐步放宽：

- **数采与同步基线**：每任务冷启动先采 **50–100 条**高质量遥操轨迹（覆盖目标位姿与光照扰动）；多机位与编码器时钟偏差 **$< 5\text{ ms}$**，时间戳抖动容忍 **$< 30\%$ $\Delta t_{\text{exec}}$**；静止死区阈值取关节增量 $< 10^{-3}\text{ rad}$ 或末端位移 $< 0.5\text{ mm}$。
- **首次上机限幅基线**：单步速度钳位起步设为额定上限的 **25%–30%**（如末端 $\le 0.15\text{ m/s}$、关节 $\le 0.8\text{ rad/s}$）；单步加速度钳位压至额定上限的 **20%**；Watchdog 超时门槛设 **$100\text{–}200\text{ ms}$**；异步队列默认启用 **4–6 步**边界平滑过渡。
- **端侧延迟与评测基线**：$50\text{ Hz}$ 闭环下建议 $T_{\text{loop}} \le 120\text{ ms}$（$d_{\text{inf}} \le 6$ 步，$H = 50, s_{\text{exec}} = 15\text{–}25$）；正式真机 A/B 对比采用**固定初始位姿网格配对评测**，每组不少于 **$N_{\text{ep}} = 30\text{–}50$ 回合**并报告 Wilson 95% 置信区间与仿真相关性 $r_{\text{sr}} \ge 0.85$。

> **上电前 60 秒四人/双人确认口令**：① **急停在手**（物理急停已实测且操作员手不离开关）→ ② **清场空跑**（工作空间无易碎物、人员退至安全半径外）→ ③ **指纹一致**（`norm_stats` 哈希、动作空间与相机通道已打印确认）→ ④ **低速柔顺**（限速 25%、低刚度阻抗与黑匣子录包已就绪）。

---

## 四、8 类高频真机异常 → 根因快速排障表（第 22 章）

| 真机异常现象 | 最可能的工程根因（按概率排序） | 立即止血与二分定位动作 |
| --- | --- | --- |
| **一使能机械臂就猛甩向限位或末端疯狂自旋** | ① 动作单位/符号错配（角度当弧度、Delta 当绝对角） ② 误加载其他本体的 `norm_stats.json` ③ 旋转矩阵列序或四元数 `xyzw/wxyz` 错位 | 立即拍急停！用空载离线轨迹重放核对单轴正方向；打印首帧原始输出与反归一化值，跑 `reference-code.md` 的 SE(3) 往返断言 |
| **机械臂移到物体上方后停滞“发呆”或原地微抖** | ① 数据集残留大量静止犹豫帧未做 Idle Trimming ② 单峰 L1/MSE 回归在多模态路径分叉处输出均值坍缩 | 统计训练动作近零步占比；裁剪静止死区并切换 Flow Matching / Diffusion 多模态动作头 |
| **运动呈明显阶梯顿挫，每半秒卡顿伴随关节异响** | ① 同步阻塞执行且 $T_{\text{infer}} \gg \Delta t_{\text{exec}}$ 造成执行断流 ② Chunk 切换边界未开 RTC 或 Temporal Ensembling | 抓取黑匣子时间线检查指令下发间隔；开启异步队列与边界平滑，核验 $H \ge s_{\text{exec}} + d_{\text{inf}}$ |
| **总能看到物体但抓偏 2–5 cm，换位置偏移更明显** | ① 相机支架被碰歪导致手眼外参漂移 ② 多视角图像通道在推理端喂反（腕部图与第三视角互换） ③ 图像 resize 裁剪改变了主点内参 | 实时叠加显示送入 VLM 的实际预处理画面；用标定板快速复测重投影误差并检查 `image_keys` 映射 |
| **离线验证集误差极低，真机执行几秒后越偏越远** | ① 典型协变量偏移（<a class="term-ref" href="/books/embodied-vla/glossary#compounding_error" title="微小单步预测误差不断把状态推入未见分布导致轨迹发散的现象">复合误差</a>），策略从未见过轻微偏离后的纠错状态 ② 动作块过长开环盲跑无法响应滑移 | 缩短执行视野 $s_{\text{exec}}$；跑 1–2 轮 HG-DAgger 在偏离点实时接管录制 20–30 条纠错段回流微调 |
| **夹爪接触桌面或硬物瞬间报过流急停甚至撞损指尖** | ① 底层纯刚性位置控制（高 $K_p$）遇到毫米级高度误差即产生极大接触力 ② 未设桌面 Z 轴安全包络软限位 | 下调底层阻抗刚度 $K_p$ 与最大力矩阈值；补齐 Z 轴桌面软限位并在数据中补充轻微接触退让恢复轨迹 |
| **换一句近义指令或桌面多放一个无关杂物就彻底失效** | ① 小数据集全参微调过拟合引发语言-视觉灾难性遗忘 ② 采集背景与光照过于单一 | 改用 LoRA 或混入 20%–30% 通用图文/多任务 Co-Training 数据；补充桌面杂物与光照扰动采集 |
| **刚开机流畅，连续跑 10 分钟后突然掉帧并动作滞后** | ① Jetson 端侧温控降频（Thermal Throttling） ② 录包写盘 I/O 或 Python GC 抢占主控制线程 | 锁定 `nvpmodel` 与最高风扇策略，监控 `tegrastats` 温度与频点；把录包编码剥离到独立低优先级进程并绑核 |

---

## 五、真机模型发版最小安全清单模板（YAML）

模型权重晋升至实验室或产线真机运行前，须在部署包根目录附带不可变 `vla_release_manifest.yaml`：

```yaml
vla_release_manifest:
  release_id: "vla-so101-fold-v1.3@sha256:4e9b..."
  embodiment: "so101_bimanual_12dof (urdf_sha: 9c21a4)"
  action_contract:
    space: "joint_position_abs_rad + gripper_0_1"
    chunk_horizon_H: 50
    exec_horizon_s: 16
    control_freq_hz: 50
    norm_stats_sha256: "7a1d88c0..."         # 1%-99% 分位数统计量哈希强绑定
  calibration_and_data:
    dataset_snapshot: "lerobot-so101-v3@sha256:3b2f..."
    hand_eye_reproj_px: 0.84                 # < 1.5 px
    camera_sync_skew_ms: 2.1                 # < 5.0 ms
  edge_runtime_and_safety:
    target_hardware: "Jetson AGX Orin 64GB (TRT INT8/W4A16, 60W locked)"
    latency_p99_ms: 112.0                    # d_inf = 6 <= s_exec = 16 <= H - d_inf = 44
    watchdog_timeout_ms: 150
    safety_envelope: "xyz_box + joint_limits + vel<=0.8rad/s + torque_cutoff"
    estop_verified_by: "operator_id (2026-12-14)"
  eval_gate:
    protocol: "paired_30_grid_mcnemar"
    real_success_rate: "26/30 (86.7%, Wilson 95% CI [70.3%, 94.7%])"
    sim_real_corr_r: 0.86                    # >= 0.85
```
