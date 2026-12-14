# 最小可运行 Python VLA 工程工具箱

<p class="chapter-summary">零外部重依赖纯 Python 3.10+ 标准库实现，与全书公式与延迟账本速查卡严格对齐：覆盖 SE(3) 相对位姿变换与 6D 连续旋转正交化、1%–99% 分位数动作归一化、DCT-II / 简化版 FAST 动作块频域编解码、1D/2D Flow Matching ODE 欧拉积分、Temporal Ensembling 与 RTC 异步安全动作队列，以及物理轨迹清洗门禁与真机 Wilson 置信区间，附完整可运行单元测试。</p>

具身智能工程最危险的 Bug 往往不在百亿参数权重里，而藏在几十行前处理与控制胶水代码中：旋转矩阵少转置一次、动作归一化被单个毛刺压扁、异步队列边界少算一个延迟步数 $d_{\text{inf}}$，上机瞬间就会引发机械臂剧烈抖动甚至撞机。下面整套模块**仅依赖 Python 3.10+ 标准库**，所有数学定义与 [核心公式、坐标系变换与控制延迟账本速查卡](/books/embodied-vla/toolkit/formulas-and-ledgers) 逐行一致，可直接保存为 `vla_toolkit.py` 运行自检并嵌入数据清洗与真机部署 CI 门禁。

```python
"""具身智能与 VLA 工程核心工具箱（纯 Python 3.10+ 标准库，零外部依赖）。"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

Vec = Sequence[float]
Mat3 = list[list[float]]
Mat4 = list[list[float]]


def _dot(a: Vec, b: Vec) -> float: return sum(x * y for x, y in zip(a, b))
def _norm(v: Vec) -> float: return math.sqrt(_dot(v, v))
def _cross(a: Vec, b: Vec) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


# === 1. SE(3) 相对位姿变换与 6D 连续旋转正交化（第 2 章） ===

def rot6d_to_matrix(rot6d: Vec, eps: float = 1e-12) -> Mat3:
    """将 6D 连续旋转表示 [a1; a2] 经 Gram-Schmidt 正交化唯一还原为 SO(3) 旋转矩阵。"""
    if len(rot6d) != 6:
        raise ValueError(f"rot6d 长度必须为 6，收到 {len(rot6d)}")
    a1, a2 = list(rot6d[:3]), list(rot6d[3:])
    n1 = _norm(a1)
    if n1 < eps:
        raise ValueError("第一列向量退化为零向量，无法正交化")
    b1 = [x / n1 for x in a1]
    proj = _dot(b1, a2)
    u2 = [a2[i] - proj * b1[i] for i in range(3)]
    n2 = _norm(u2)
    if n2 < eps:
        raise ValueError("两列向量共线，无法张成有效 SO(3) 旋转矩阵")
    b2 = [x / n2 for x in u2]
    b3 = _cross(b1, b2)
    return [[b1[i], b2[i], b3[i]] for i in range(3)]


def matrix_to_rot6d(rot: Sequence[Vec]) -> list[float]:
    """提取 SO(3) 旋转矩阵的前两列为 6D 连续旋转向量 [col0; col1]。"""
    if len(rot) != 3 or any(len(row) != 3 for row in rot):
        raise ValueError("旋转矩阵必须为 3x3")
    return [rot[0][0], rot[1][0], rot[2][0], rot[0][1], rot[1][1], rot[2][1]]


def make_se3(rot: Sequence[Vec], trans: Vec) -> Mat4:
    """由 3x3 旋转矩阵与 3D 平移向量构造 4x4 SE(3) 齐次变换矩阵。"""
    if len(trans) != 3:
        raise ValueError("平移向量长度必须为 3")
    return [[rot[i][0], rot[i][1], rot[i][2], trans[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def se3_compose(t_a: Sequence[Vec], t_b: Sequence[Vec]) -> Mat4:
    """SE(3) 刚体变换链式合成 T_a @ T_b。"""
    return [[sum(t_a[i][k] * t_b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def se3_relative_transform(t_curr: Sequence[Vec], t_next: Sequence[Vec]) -> Mat4:
    """计算相对末端增量变换 ΔT = T_curr^{-1} @ T_next（正交转置精确求逆）。"""
    r1 = [row[:3] for row in t_curr[:3]]
    r2 = [row[:3] for row in t_next[:3]]
    dp = [t_next[i][3] - t_curr[i][3] for i in range(3)]
    r_rel = [[sum(r1[k][i] * r2[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    p_rel = [sum(r1[k][i] * dp[k] for k in range(3)) for i in range(3)]
    return make_se3(r_rel, p_rel)


# === 2. 1%–99% 分位数动作归一化器（第 5、14 章） ===

def _empirical_quantile(sorted_vals: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass
class QuantileActionNormalizer:
    """按维度统计 1%–99% 分位数并将动作稳健映射至 [-1, 1]，防遥操毛刺压缩有效量程。"""

    q_low: float = 0.01
    q_high: float = 0.99
    eps: float = 1e-6
    lows: list[float] = field(default_factory=list)
    highs: list[float] = field(default_factory=list)

    def fit(self, actions: Sequence[Vec]) -> QuantileActionNormalizer:
        if not actions or not (0.0 <= self.q_low < self.q_high <= 1.0):
            raise ValueError("动作数据集不能为空且须满足 0 <= q_low < q_high <= 1")
        dim = len(actions[0])
        if dim == 0 or any(len(a) != dim for a in actions):
            raise ValueError("所有动作向量必须具有相同的非零维度")
        self.lows, self.highs = [], []
        for j in range(dim):
            col = sorted(a[j] for a in actions)
            self.lows.append(_empirical_quantile(col, self.q_low))
            self.highs.append(_empirical_quantile(col, self.q_high))
        return self

    def normalize(self, action: Vec, clip: bool = True) -> list[float]:
        if len(action) != len(self.lows):
            raise ValueError("动作维度与已拟合统计量不一致")
        out = [2.0 * (x - lo) / (hi - lo + self.eps) - 1.0 for x, lo, hi in zip(action, self.lows, self.highs)]
        return [max(-1.0, min(1.0, v)) for v in out] if clip else out

    def denormalize(self, norm_action: Vec) -> list[float]:
        if len(norm_action) != len(self.lows):
            raise ValueError("归一化动作维度与统计量不一致")
        return [0.5 * (y + 1.0) * (hi - lo + self.eps) + lo for y, lo, hi in zip(norm_action, self.lows, self.highs)]


# === 3. DCT-II / DCT-III（IDCT-II）与简化版 FAST 动作块频域编解码器（第 5 章） ===

def dct_1d(signal: Vec) -> list[float]:
    """正交 Type-II 1D 离散余弦变换（DCT-II）。"""
    n = len(signal)
    if n == 0:
        raise ValueError("输入序列不能为空")
    c0, ck = math.sqrt(1.0 / n), math.sqrt(2.0 / n)
    return [
        (c0 if u == 0 else ck) * sum(signal[i] * math.cos(math.pi * (2 * i + 1) * u / (2 * n)) for i in range(n))
        for u in range(n)
    ]


def idct_1d(coeffs: Vec) -> list[float]:
    """正交 DCT-III（即 IDCT-II，与 dct_1d 互为精确逆变换）。"""
    n = len(coeffs)
    if n == 0:
        raise ValueError("系数序列不能为空")
    c0, ck = math.sqrt(1.0 / n), math.sqrt(2.0 / n)
    return [
        c0 * coeffs[0] + ck * sum(coeffs[u] * math.cos(math.pi * (2 * i + 1) * u / (2 * n)) for u in range(1, n))
        for i in range(n)
    ]


@dataclass
class FastActionCodec:
    """简化版 FAST 动作块频域量化编解码器（逐维 DCT-II + 缩放取整 + 高频零裁剪）。"""

    scale: float = 12.0

    def encode(self, chunk: Sequence[Vec]) -> dict[str, Any]:
        if not chunk or not chunk[0]:
            raise ValueError("动作块不能为空")
        horizon, dim = len(chunk), len(chunk[0])
        if any(len(row) != dim for row in chunk):
            raise ValueError("动作块每一帧的动作维度必须一致")
        streams: list[list[int]] = []
        active_tokens = 0
        for d in range(dim):
            q_coeffs = [int(round(self.scale * c)) for c in dct_1d([chunk[t][d] for t in range(horizon)])]
            last_nz = next((i for i in range(horizon - 1, -1, -1) if q_coeffs[i] != 0), -1)
            compact = q_coeffs[: last_nz + 1]
            streams.append(compact)
            active_tokens += len(compact)
        raw_scalars = horizon * dim
        return {
            "horizon": horizon, "dim": dim, "streams": streams,
            "raw_scalars": raw_scalars, "active_tokens": active_tokens,
            "compression_ratio": raw_scalars / max(active_tokens, 1),
        }

    def decode(self, payload: dict[str, Any]) -> list[list[float]]:
        horizon, dim = int(payload["horizon"]), int(payload["dim"])
        cols = [
            idct_1d([q / self.scale for q in compact] + [0.0] * (horizon - len(compact)))
            for compact in payload["streams"]
        ]
        return [[cols[d][t] for d in range(dim)] for t in range(horizon)]


# === 4. 极简 1D/2D Flow Matching ODE 欧拉积分器（第 6 章） ===

class FlowMatchingStepper:
    """直线条件流匹配（CFM）损失与前向 Euler 积分器，附双峰解析边际速度场用于步数消融。"""

    @staticmethod
    def interpolate(x0: Vec, x1: Vec, tau: float) -> list[float]:
        return [(1.0 - tau) * a + tau * b for a, b in zip(x0, x1)]

    @staticmethod
    def cfm_loss(pred_v: Vec, x0: Vec, x1: Vec) -> float:
        return sum((pv - (b - a)) ** 2 for pv, a, b in zip(pred_v, x0, x1)) / len(x0)

    @staticmethod
    def euler_integrate(
        x0: Vec, velocity_fn: Callable[[list[float], float], list[float]], k_denoise: int
    ) -> list[float]:
        if k_denoise < 1:
            raise ValueError("k_denoise 必须为正整数")
        x, dt = list(x0), 1.0 / k_denoise
        for step in range(k_denoise):
            v = velocity_fn(x, step * dt)
            x = [xi + dt * vi for xi, vi in zip(x, v)]
        return x

    @staticmethod
    def mixture_marginal_velocity(
        x: Vec, tau: float, modes: Sequence[Vec], sigma: float = 0.25
    ) -> list[float]:
        """多模态高斯动作分布 p1 = avg N(mu_m, sigma^2 I) 下的精确闭式边际速度场 E[x1-x0 | x_tau=x]。"""
        var_t = (1.0 - tau) ** 2 + (tau * sigma) ** 2
        cov_vt = tau * (sigma ** 2) - (1.0 - tau)
        log_w, cond_vs = [], []
        for mu in modes:
            diff = [xi - tau * mi for xi, mi in zip(x, mu)]
            log_w.append(-0.5 * sum(d * d for d in diff) / var_t)
            cond_vs.append([mi + (cov_vt / var_t) * di for mi, di in zip(mu, diff)])
        max_lw = max(log_w)
        weights = [math.exp(lw - max_lw) for lw in log_w]
        z = sum(weights)
        return [sum((w / z) * cv[d] for w, cv in zip(weights, cond_vs)) for d in range(len(x))]


# === 5. Temporal Ensembling 与 RTC 异步安全动作队列（第 17、20 章） ===

class TemporalEnsembler:
    """时间集成（Temporal Ensembling）：按块龄指数衰减加权聚合重叠动作块。"""

    def __init__(self, decay_m: float = 0.05) -> None:
        if decay_m < 0.0:
            raise ValueError("decay_m 须非负")
        self.decay_m = decay_m
        self._preds: dict[int, list[tuple[int, list[float]]]] = {}

    def push_chunk(self, start_step: int, chunk: Sequence[Vec]) -> None:
        for offset, act in enumerate(chunk):
            self._preds.setdefault(start_step + offset, []).append((start_step, list(act)))

    def query(self, step: int) -> list[float]:
        entries = self._preds.pop(step, None)
        if not entries:
            raise KeyError(f"时刻 {step} 无可用动作预测")
        dim = len(entries[0][1])
        weights = [math.exp(-self.decay_m * max(0, step - s0)) for s0, _ in entries]
        w_sum = sum(weights)
        return [sum(w * act[d] for w, (_, act) in zip(weights, entries)) / w_sum for d in range(dim)]


class RtcAsyncActionQueue:
    """RTC 异步动作队列：延迟前瞻拼接 + 前缀冻结平滑过渡 + 底层速度/加速度安全钳位。"""

    def __init__(
        self, dt: float, d_inf: int, s_exec: int, max_vel: float, max_acc: float, blend_steps: int = 4
    ) -> None:
        if dt <= 0.0 or d_inf < 0 or s_exec < max(1, d_inf) or max_vel <= 0.0 or max_acc <= 0.0:
            raise ValueError("须满足 dt > 0, s_exec >= max(1, d_inf), max_vel > 0, max_acc > 0")
        self.dt, self.d_inf, self.s_exec = dt, d_inf, s_exec
        self.max_vel, self.max_acc, self.blend_steps = max_vel, max_acc, blend_steps
        self._queue: list[list[float]] = []
        self._last_action: list[float] | None = None
        self._last_vel: list[float] | None = None

    def commit_chunk(self, new_chunk: Sequence[Vec]) -> None:
        if len(new_chunk) < self.s_exec + self.d_inf:
            raise ValueError(f"违反 RTC 约束 H >= s_exec + d_inf：{len(new_chunk)} < {self.s_exec + self.d_inf}")
        if not self._queue:
            self._queue = [list(a) for a in new_chunk]
            return
        # 若队列发生部分欠载（0 < len < d_inf），按实际余量冻结并无缝续接，避免跳过中间步
        k_freeze = min(len(self._queue), self.d_inf)
        frozen, old_tail = self._queue[:k_freeze], self._queue[k_freeze:]
        new_tail = [list(a) for a in new_chunk[k_freeze:]]
        n_blend = min(self.blend_steps, len(old_tail), len(new_tail))
        blended = [
            [(1.0 - (k + 1) / (n_blend + 1)) * o + ((k + 1) / (n_blend + 1)) * n for o, n in zip(old_tail[k], new_tail[k])]
            for k in range(n_blend)
        ]
        self._queue = frozen + blended + new_tail[n_blend:]

    def pop_safe_action(self) -> list[float]:
        if not self._queue:
            raise IndexError("动作队列已空（触发 Watchdog 应保持当前位姿）")
        target = self._queue.pop(0)
        if self._last_action is None:
            self._last_action, self._last_vel = target, [0.0] * len(target)
            return list(target)
        assert self._last_vel is not None
        safe, new_vel = [], []
        for tgt, prev, pv in zip(target, self._last_action, self._last_vel):
            lo_v = max(-self.max_vel, pv - self.max_acc * self.dt)
            hi_v = min(self.max_vel, pv + self.max_acc * self.dt)
            clamped_v = max(lo_v, min(hi_v, (tgt - prev) / self.dt))
            safe.append(prev + clamped_v * self.dt)
            new_vel.append(clamped_v)
        self._last_action, self._last_vel = safe, new_vel
        return list(safe)


# === 6. 物理轨迹清洗门禁与真机评测 Wilson 置信区间（第 10、21 章） ===

def clean_physical_trajectory(
    timestamps: Vec, actions: Sequence[Vec],
    idle_eps: float = 1e-3, max_vel: float = 3.0, max_jerk: float = 150.0,
    max_dt_jitter: float = 0.35, min_active_frames: int = 10,
) -> dict[str, Any]:
    """裁剪首尾静止死区，并联合核验最短有效帧数、时间戳漂移、速度尖峰与 Jerk 异常。"""
    n = len(timestamps)
    if n < 4 or n != len(actions) or min_active_frames < 4:
        raise ValueError("timestamps 与 actions 长度必须一致且不少于 4 帧，min_active_frames >= 4")
    dts = [timestamps[i] - timestamps[i - 1] for i in range(1, n)]
    pos_dts = [d for d in dts if d > 0.0]
    med_dt = statistics.median(pos_dts) if pos_dts else 0.0
    dt_anomalies = [
        i + 1 for i, d in enumerate(dts)
        if d <= 0.0 or (med_dt > 0.0 and abs(d - med_dt) / med_dt > max_dt_jitter)
    ]
    dim = len(actions[0])
    step_norms = [_norm([actions[i][d] - actions[i - 1][d] for d in range(dim)]) for i in range(1, n)]
    active = [i for i, nm in enumerate(step_norms) if nm >= idle_eps]
    if not active:
        return {
            "cleaned_timestamps": [], "cleaned_actions": [], "trimmed_idle_count": n,
            "vel_spikes": [], "jerk_spikes": [], "dt_anomalies": dt_anomalies,
            "too_short": True, "passed_gate": False,
        }
    s_idx, e_idx = active[0], active[-1] + 1
    c_ts, c_acts = list(timestamps[s_idx : e_idx + 1]), [list(a) for a in actions[s_idx : e_idx + 1]]
    too_short = len(c_ts) < min_active_frames

    vels = [[(c_acts[i][d] - c_acts[i - 1][d]) / max(c_ts[i] - c_ts[i - 1], 1e-6) for d in range(dim)] for i in range(1, len(c_ts))]
    vel_spikes = [s_idx + i for i, v in enumerate(vels, start=1) if _norm(v) > max_vel]
    accs = [[(vels[i][d] - vels[i - 1][d]) / max(c_ts[i + 1] - c_ts[i], 1e-6) for d in range(dim)] for i in range(1, len(vels))]
    jerk_spikes = [
        s_idx + i + 2 for i in range(1, len(accs))
        if _norm([(accs[i][d] - accs[i - 1][d]) / max(c_ts[i + 2] - c_ts[i + 1], 1e-6) for d in range(dim)]) > max_jerk
    ]
    return {
        "cleaned_timestamps": c_ts, "cleaned_actions": c_acts, "trimmed_idle_count": n - len(c_ts),
        "vel_spikes": vel_spikes, "jerk_spikes": jerk_spikes, "dt_anomalies": dt_anomalies,
        "too_short": too_short, "passed_gate": not (too_short or dt_anomalies or vel_spikes or jerk_spikes),
    }


def wilson_ci(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """计算真机评测成功率的 Wilson Score 置信区间，返回 (p_hat, lower, upper)。"""
    if trials < 1 or not (0 <= successes <= trials):
        raise ValueError("须满足 trials >= 1 且 0 <= successes <= trials")
    p, z2 = successes / trials, z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / trials) + (z2 / (4.0 * trials * trials)))
    return p, max(0.0, center - half), min(1.0, center + half)


# === 7. 自检单元测试：保存为 vla_toolkit.py 后直接 python3 运行 ===

if __name__ == "__main__":
    # 1) 6D 连续旋转正交化与 SE(3) 相对末端位姿往返精度断言
    rot = rot6d_to_matrix([0.0, 2.0, 0.0, 0.5, 1.0, 1.5])
    rtr = [[sum(rot[k][i] * rot[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    assert all(math.isclose(rtr[i][j], 1.0 if i == j else 0.0, abs_tol=1e-9) for i in range(3) for j in range(3))
    det_r = _dot([rot[0][0], rot[1][0], rot[2][0]], _cross([rot[0][1], rot[1][1], rot[2][1]], [rot[0][2], rot[1][2], rot[2][2]]))
    assert math.isclose(det_r, 1.0, abs_tol=1e-9)
    rot_rt = rot6d_to_matrix(matrix_to_rot6d(rot))
    assert max(abs(rot[i][j] - rot_rt[i][j]) for i in range(3) for j in range(3)) < 1e-9

    t_curr = make_se3(rot, [0.42, -0.15, 0.30])
    t_next = make_se3(rot6d_to_matrix([0.8, 0.6, 0.0, -0.6, 0.8, 0.1]), [0.45, -0.10, 0.28])
    rebuilt = se3_compose(t_curr, se3_relative_transform(t_curr, t_next))
    assert max(abs(rebuilt[i][j] - t_next[i][j]) for i in range(4) for j in range(4)) < 1e-9

    # 2) 1%-99% 分位数归一化抗离群毛刺与精确往返
    normal_acts = [[-0.5 + i / 199.0, 0.2 * math.sin(i * 0.1)] for i in range(200)]
    normer = QuantileActionNormalizer(0.01, 0.99).fit(normal_acts + [[50.0, -40.0]])
    norm_normal = [normer.normalize(a) for a in normal_acts]
    assert (max(a[0] for a in norm_normal) - min(a[0] for a in norm_normal)) > 1.95
    assert normer.normalize([50.0, -40.0]) == [1.0, -1.0]
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip([0.123, -0.075], normer.denormalize(normer.normalize([0.123, -0.075]))))

    # 3) DCT-II/DCT-III(IDCT-II) 精确可逆 + 简化版 FAST 7-DoF (H=50) 压缩比与重建 RMSE
    sig = [math.sin(0.2 * t) + 0.3 * math.cos(0.08 * t) for t in range(50)]
    assert max(abs(a - b) for a, b in zip(sig, idct_1d(dct_1d(sig)))) < 1e-9
    smooth_chunk = [[0.6 * math.sin(0.06 * t + 0.4 * d) + 0.2 * math.cos(0.03 * t - d) for d in range(7)] for t in range(50)]
    codec = FastActionCodec(scale=12.0)
    enc = codec.encode(smooth_chunk)
    dec = codec.decode(enc)
    rmse = math.sqrt(sum((smooth_chunk[t][d] - dec[t][d]) ** 2 for t in range(50) for d in range(7)) / 350.0)
    assert enc["compression_ratio"] > 5.0 and rmse < 0.02
    try:
        codec.encode([[0.1, 0.2], [0.3]])
        raise AssertionError("应拦截维度不一致的锯齿动作块")
    except ValueError:
        pass

    # 4) Flow Matching CFM 损失与多步 K_denoise Euler 误差对比
    stepper = FlowMatchingStepper()
    assert math.isclose(stepper.cfm_loss([2.0, -1.0], [0.0, 1.0], [2.0, 0.0]), 0.0, abs_tol=1e-12)
    v_fn = lambda x, tau: stepper.mixture_marginal_velocity(x, tau, [[-1.2, 0.8], [1.2, -0.8]], sigma=0.25)
    ref = stepper.euler_integrate([0.25, 0.10], v_fn, k_denoise=200)
    errs = [_norm([a - b for a, b in zip(stepper.euler_integrate([0.25, 0.10], v_fn, k), ref)]) for k in (1, 5, 20)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.03

    # 5) Temporal Ensembling 加权 + RTC 异步拼接、约束校验与速度/加速度硬钳位
    te = TemporalEnsembler(decay_m=0.2)
    te.push_chunk(0, [[0.0], [1.0], [2.0]])
    te.push_chunk(1, [[1.4], [2.4], [3.4]])
    assert 1.2 < te.query(1)[0] < 1.4

    q_rtc = RtcAsyncActionQueue(dt=0.02, d_inf=3, s_exec=10, max_vel=1.5, max_acc=40.0, blend_steps=4)
    try:
        q_rtc.commit_chunk([[0.0]] * 12)  # H=12 < s_exec(10) + d_inf(3)
        raise AssertionError("应拦截违反 H >= s_exec + d_inf 的短动作块")
    except ValueError:
        pass
    q_rtc.commit_chunk([[0.01 * t] for t in range(20)])
    emitted = [q_rtc.pop_safe_action()[0] for _ in range(5)]
    q_rtc.commit_chunk([[0.01 * t + 0.35] for t in range(20)])
    emitted.extend(q_rtc.pop_safe_action()[0] for _ in range(15))
    vels = [(emitted[i] - emitted[i - 1]) / 0.02 for i in range(1, len(emitted))]
    accs = [(vels[i] - vels[i - 1]) / 0.02 for i in range(1, len(vels))]
    assert max(abs(v) for v in vels) <= 1.5 + 1e-6 and max(abs(a) for a in accs) <= 40.0 + 1e-6
    # 边界：队列部分欠载（仅余 1 步 < d_inf=3）时按实际余量续接不跳步
    q_under = RtcAsyncActionQueue(dt=0.02, d_inf=3, s_exec=5, max_vel=2.0, max_acc=100.0)
    q_under.commit_chunk([[0.01 * t] for t in range(10)])
    for _ in range(9):
        q_under.pop_safe_action()
    q_under.commit_chunk([[0.09 + 0.01 * t] for t in range(10)])
    assert math.isclose(q_under.pop_safe_action()[0], 0.09, abs_tol=1e-9)
    assert math.isclose(q_under.pop_safe_action()[0], 0.10, abs_tol=1e-9)

    # 6) 物理轨迹清洗门禁（静止裁剪 + 过短拦截 + 时间戳漂移 + 速度/Jerk 尖峰）与 Wilson 置信区间
    ts = [0.02 * i for i in range(30)]
    acts = [[0.0]] * 6 + [[0.01 * (i - 5)] for i in range(6, 24)] + [[0.18]] * 6
    clean_ok = clean_physical_trajectory(ts, acts)
    assert clean_ok["passed_gate"] and clean_ok["trimmed_idle_count"] == 11 and not clean_ok["too_short"]
    short_res = clean_physical_trajectory(ts[:12], [[0.0]] * 5 + [[0.01], [0.02]] + [[0.02]] * 5)
    assert not short_res["passed_gate"] and short_res["too_short"]

    bad_ts, bad_acts = list(ts), [list(a) for a in acts]
    bad_ts[15] += 0.015
    bad_acts[12] = [0.85]
    clean_bad = clean_physical_trajectory(bad_ts, bad_acts)
    assert not clean_bad["passed_gate"] and 15 in clean_bad["dt_anomalies"]
    assert 12 in clean_bad["vel_spikes"] and len(clean_bad["jerk_spikes"]) > 0

    p_hat, lo, hi = wilson_ci(16, 20)
    assert math.isclose(p_hat, 0.80, abs_tol=1e-9) and 0.58 < lo < 0.59 and 0.91 < hi < 0.92
    assert wilson_ci(0, 20)[1] == 0.0 and wilson_ci(0, 20)[2] > 0.15 and wilson_ci(20, 20)[2] == 1.0

    print("All embodied VLA engineering toolkit self-tests passed!")
```

> **工程集成建议**：在 LeRobot 数据入库流水线与真机部署前置脚本中，可将 `clean_physical_trajectory`、`QuantileActionNormalizer` 与 `RtcAsyncActionQueue` 直接挂接为强制门禁与底层安全壳，并将 `wilson_ci` 输出写入每次真机发版的 `vla_release_manifest.yaml`（参见 [真机数采、标定、入库与首次上机防炸机清单](/books/embodied-vla/toolkit/deployment-checklist)）。
