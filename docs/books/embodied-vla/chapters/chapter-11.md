# 第 11 章 高并发仿真、域随机化与 Real-to-Sim-to-Real 合成工厂

<p class="chapter-summary">系统拆解突破真机采集吞吐限制的仿真数据合成流水线：横向对比 Isaac Lab、MuJoCo MJX 与 Genesis 的 GPU 并行物理与渲染吞吐，建立视觉-动力学双维域随机化配置体系，落地 MimicGen 示范增广与 3DGS Real-to-Sim 数字孪生流程，并给出可验证的真机-仿真混训配比实验结果。</p>

第 9 章估算过真机采集的成本与吞吐：即便单工位连续运转，双臂真机每小时也只能产出 40–50 条有效轨迹；若要覆盖 50 种物体姿态、10 种光照色温和 20 种桌面干扰物组合，仅靠遥操作需要数百万美元与数月人工。此外，真机也难以按需复现极端边缘姿态或低成本执行上千次策略试错。现代具身工程的做法不是“用仿真替代真机”，而是构建 **<a class="term-ref" href="/books/embodied-vla/glossary#real_to_sim" title="通过三维重建、系统辨识与物理参数对齐，将真实场景与机器人动力学高保真映射至仿真环境以规模化生成训练与评测数据的迭代流程">Real-to-Sim-to-Real</a> 合成流水线**：先用少量真机数据锚定物理接触与视觉外观，再在 GPU 物理引擎中将 10–50 条种子示范低成本扩展 **100–1,000 倍**，最终按合理配比回流至 VLA 训练。

---

## 11.1 三大 GPU 物理仿真器选型与吞吐、成本估算

从传统单核 CPU 仿真（PyBullet / Gazebo，约 $10^2\text{–}10^3$ 步/秒）跨入全 GPU 向量化仿真后，数据生成吞吐提升了 3–4 个数量级。当前三大主流引擎的工程取舍如下：

| 引擎生态 | 物理求解器与渲染管线 | 纯物理吞吐（单张 H100/4090） | 带 3 视角 RGB 渲染吞吐（`256×256`） | 柔体/布料/流体支持 | 工程适用定位 |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA Isaac Lab / Sim** | PhysX 5 GPU + RTX 实时光线追踪（USD 资产体系） | $5\times 10^4\text{–}2\times 10^5$ env-steps/s | **1,500–4,000 帧/s**（并行 128–512 环境） | 刚体强、Deformable 有限支持、渲染逼真度最高 | **视觉 VLA 合成主力**：光照/材质/反射更接近真机，原生对接 MimicGen 与 GR00T |
| **MuJoCo MJX / Playground** | JAX 全栈编译广义坐标求解器（接触精度高）+ Madrona/Warp 光栅化 | **$5\times 10^5\text{–}2\times 10^6$ env-steps/s** | 3,000–8,000 帧/s（需接批量光栅化渲染器） | 刚体接触数值稳定，柔体支持较弱 | **高频本体 RL、灵巧手与 <a class="term-ref" href="/books/embodied-vla/glossary#wbc" title="协调人形机器人移动底盘、腿部平衡与双臂操作多任务约束的全身动力学控制框架">全身控制（WBC）</a>** 策略训练，接触求解较少穿模 |
| **Genesis** | Taichi/CUDA 统一多物理内核（刚体 + MPM 柔体 + PBD 布料 + 流体） | $1\times 10^6+$ 刚体 env-steps/s（MPM 视粒子数而定） | 2,000–6,000 帧/s（内置批量光栅化与 LuisaRender） | **原生统一多物理场（叠衣/倒水/揉面）** | 柔性物体操控、可微物理系统辨识与跨物理场数据生成 |

### 合成轨迹成本与算力吞吐估算

以单台 **`8×H100` 集群运行 Isaac Lab 视觉合成任务**为例：每张 H100 并行托管 `256` 个桌面双臂操作环境，3 视角 `320×240` RTX 光栅渲染有效步进速率取保守值 `1,200 env-steps/s`（8 卡合计 `9,600 env-steps/s`）。设单条有效轨迹长 15 秒（30 Hz 即 450 步），逆运动学重规划与终态物理断言综合通过率 $\eta_{\text{sim}} = 62\%$，则 8 卡集群每小时可生成：

$$
N_{\text{sim/hr}} \;=\; \frac{9{,}600 \times 3{,}600}{450} \times 0.62 \;=\; 47{,}616\text{ 条有效视觉轨迹/小时}
$$

按 `8×H100` 云端租用成本约 20 美元/小时计算，单条带多视角 RTX 图像与精确物理真值的合成轨迹成本低至 **0.00042 美元 / 条**，约为第 9 章真机遥操作单价（1.04 美元 / 条）的 **1/2,400**。当然，这并不意味着仿真轨迹能与真机轨迹 1:1 等价；其实际价值取决于团队能否系统性缩小 <a class="term-ref" href="/books/embodied-vla/glossary#sim_real_gap" title="仿真环境与真实物理世界在光学外观、接触摩擦、柔性形变与传感器噪声上的系统性分布差异">Sim-to-Real 鸿沟</a>。

---

## 11.2 视觉与动力学双维域随机化（Domain Randomization）

不少团队遇到过“仿真中成功率 99%，部署到真机却接近 0%”的情况，根源通常在于仿真环境过于理想化——固定单一顶灯、恒定桌面摩擦系数 `0.5`、零延迟理想伺服。要让策略学到跨环境的几何与接触不变量，需要按设定范围对光照、材质、相机外参和动力学参数做 <a class="term-ref" href="/books/embodied-vla/glossary#domain_randomization" title="在仿真生成与训练期间按设定范围随机扰动视觉纹理、光照、相机外参与动力学参数以提升真机迁移能力的方法">域随机化（Domain Randomization）</a>，并在“随机化不足（过拟合仿真）”与“随机化过度（物理失真、策略保守）”之间把握合理边界：

```yaml
# dr_factory_config.yaml — 面向 Franka / ALOHA 桌面操作的双维域随机化配置
visual_randomization:
  hdri_lighting:
    intensity_scale: [0.55, 1.65]        # 覆盖阴天室内到强射灯，避免过曝全白
    color_temp_kelvin: [3200, 6500]      # 暖白灯至冷日光
  camera_extrinsics_jitter:
    position_mm: [-8.0, 8.0]             # 吸收真机日常支架 2-5 mm 轻微偏移
    rotation_deg: [-1.8, 1.8]
  surface_materials:
    table_texture_pool: "pbr_wood_metal_mat_500"
    specular_roughness: [0.15, 0.85]
  sensor_noise:
    motion_blur_prob: 0.25               # 模拟真实快门运动模糊与轻度 JPEG 压缩伪影
dynamics_randomization:
  object_mass_scale: [0.6, 1.5]          # 质量误差覆盖常见同体积替代物
  friction_coeff: [0.35, 1.15]           # 覆盖光滑塑料到硅胶防滑垫
  joint_pd_gains_scale: [0.80, 1.25]     # 对齐真机电机温升与齿轮间隙
  action_latency_steps: [0, 2]           # 50 Hz 下随机注入 0-40 ms 真实控制延迟
```

---

## 11.3 MimicGen 示范增广与 3DGS Real-to-Sim 数字孪生流程

传统仿真脚本需要工程师为每个任务手写状态机与轨迹规划，开发周期长达数周。现代合成管线结合“**3DGS 场景重建 + 系统辨识 + MimicGen 示范增广**”，可在数日内为新工位搭建起仿真数据生成流程：

<figure class="book-figure">
  <img src="/figures/embodied-vla/ch11-sim2real-pipeline.svg" alt="Real-to-Sim-to-Real 合成工厂全景：手机扫描 3DGS 重建、真机系统辨识、MimicGen 轨迹分裂增广与真机混训回流" loading="lazy">
  <figcaption><span class="book-figure__label">图 11-1</span>Real-to-Sim-to-Real 合成流水线：左侧从真实工位采集少量多视角照片（3DGS 视觉外观重建）与 20 条真机种子轨迹（动力学系统辨识）；中段在 GPU 物理引擎中以物体为中心拆分技能子段，执行 MimicGen 姿态重排、双维域随机化与确定性终态物理验收；右侧按真机-仿真配比注入 VLA 训练，并依据真机评测误差校准物理参数。</figcaption>
</figure>

1. **视觉 Real-to-Sim（3D Gaussian Splatting + 交互网格解耦）**：用手机或腕部相机绕真实工位拍摄 60–120 张多视角图像，重建静态背景的 **3DGS 辐射场**（渲染效果更贴近真实相机，显著改善传统纹理贴图与实拍图像的外观差异），同时用 SAM / FoundationPose 将可抓取前景物体分割为独立刚体碰撞网格（Convex Decomposition + 真实质量测量），嵌入物理引擎协同渲染。
2. **动力学系统辨识（System Identification, SysID）**：回放 10 条真机自由运动与抓取轨迹，用 CMA-ES 或可微物理（Genesis / MJX）最小化仿真关节角与真机关节角的轨迹残差 $\sum_t \|\mathbf{q}_t^{\text{sim}}(\phi) - \mathbf{q}_t^{\text{real}}\|_2^2$，自动校准电机 PD 增益、静摩擦、阻尼与通信死区延迟 $\phi$。
3. **MimicGen / DexMimicGen 示范倍增**：将每条人类真机种子示范自动切分为以目标物体坐标系为锚点的若干原子子段（如“接近杯柄 → 闭合抓取 → 移至托盘上方 → 释放”）。在仿真中将物体随机摆放到新的 $\mathrm{SE}(3)$ 位姿 $T_{\text{obj}}'$，把子段末端轨迹刚体变换为 $T_{\text{ee}}'(t) = T_{\text{obj}}' (T_{\text{obj}})^{-1} T_{\text{ee}}(t)$，段间用线性或样条平滑插值并经逆运动学重算无碰撞关节指令，仅保留**通过确定性物理成功判定且无自碰撞、无桌撞**的轨迹入库——**10 条人类真机示范即可在 20 分钟内自动扩展为 5,000 条空间泛化轨迹**。

以下核心伪代码展示了 MimicGen 子段重定位与严格物理验收过滤器的最小实现：

```python
# mimicgen_augment.py — 物体锚定子段变换与仿真物理验收过滤
def generate_augmented_episode(env, seed_subtasks, new_obj_poses, max_penetration_mm=2.5):
    """将真机种子子轨迹刚体映射到新物体位姿，经仿真执行并强制校验物理穿模与终态成功。"""
    env.reset_objects(new_obj_poses)
    traj = []
    for sub in seed_subtasks:
        T_old = sub["anchor_obj_pose"]                     # 种子示范中目标物体 SE(3)
        T_new = env.get_object_pose(sub["anchor_obj_id"])  # 当前随机化物体 SE(3)
        delta_T = T_new @ np.linalg.inv(T_old)
        # 将原子技能子段末端轨迹变换至新位姿，并用光滑样条衔接上一子段末端
        target_ee_seq = interpolate_and_transform(env.ee_pose, sub["ee_traj"], delta_T)
        for ee_goal, grip_cmd in target_ee_seq:
            q_cmd = env.solve_collision_free_ik(ee_goal)
            obs, info = env.step(q_cmd, grip_cmd)
            if info["max_contact_penetration_mm"] > max_penetration_mm or info["self_collision"]:
                return None                                # 拦截穿模“幽灵抓取”与自碰撞废片
            traj.append((obs, q_cmd, grip_cmd))
    return traj if env.check_deterministic_success() else None
```

---

## 11.4 真机与仿真混训配比：防止仿真分布主导策略

在工程落地中，纯仿真零样本迁移（Zero-shot Sim2Real）对刚体抓取可达 70%–85%，但对反光透明物体、柔性线缆和精密插拔仍容易失效。更稳健的做法是**真机 + 仿真联合共训（Real-Sim Co-Training）**。在同等 50 条真机种子下，典型配比实验结果如下：

| 训练数据配比方案 | 真机种子条数 | 仿真增广条数 | 已知桌面位姿成功率 | 新位姿 + 新光照泛化成功率 | 核心现象诊断 |
| --- | --- | --- | --- | --- | --- |
| **纯真机微调（Baseline）** | 50 | 0 | 68% | 24% | 明显过拟合采集位姿与当日光照 |
| **纯仿真零样本（Zero-shot）** | 0 | 5,000 | 42% | 39% | 空间覆盖较广，但对真机接触刚度与阴影存在分布偏差 |
| **简单混合（未重采样）** | 50 | 5,000（占比 99%） | 51% | 46% | 真机梯度被 100 倍仿真样本淹没，策略仍偏向仿真动力学 |
| **1:1 批次重采样混训（推荐）** | 50 | 5,000（**每 Batch 固定 50% 真机 + 50% 仿真**） | **86%** | **78%** | 仿真扩展空间几何与光照泛化，真机每步锚定真实接触与传感器分布 |

::: warning 仿真合成中的三个常见物理失真问题
1. **碰撞网格穿模导致的“幽灵抓取”**：若 3D 重建网格未做细粒度凸分解（VHACD/CoACD），杯口或凹槽会被包成实心凸包，或者夹爪以微小穿透深度“粘住”物体，生成在真机上无法抓起的虚假成功轨迹；入库前应检查最大接触穿透深度 $< 2.5\text{ mm}$ 与夹爪合力闭合条件。
2. **过度域随机化淹没任务信号**：将物体颜色或桌面光照随机化到连人类都难以辨认“拿起红色积木”的程度，会导致视觉编码器学不到语义区分度；随机化参数应以**不破坏语言指令 $\ell$ 对应的语义不变量**为基本原则。
3. **未隔离仿真特权传感器信息**：切忌把仿真中可直接读取的精确物体 6D 位姿隐蔽输入动作头，而在真机推理时无法获取；所有输入 VLA 策略的观测必须与真机相机分辨率、裁剪比例及本体感知维度保持一致。
:::

::: tip 工程落地检查点
评估仿真合成流水线是否有效，不能只看仿真内的成功率曲线，还应计算仿真评测分与真机网格化评测分之间的 **Sim-Real 相关系数 $r_{\text{sr}}$**（详见 [第 21 章](/books/embodied-vla/chapters/chapter-21)）：当 $r_{\text{sr}} > 0.85$ 时，数字孪生环境才具备替代部分真机筛选模型与扩充训练数据的工程可用性。
:::

真机遥操作与仿真合成虽然解决了特定本体与工位的数据供给，但二者合计的规模仍远小于互联网上数以万计小时的**人类日常第一视角操作视频**。这些没有关节编码器真值、却包含丰富物理常识与灵巧手交互规律的无动作标签视频，如何转化为 VLA 预训练的通用先验？下一章将介绍人类第一视角视频、潜动作与世界模型预训练。
