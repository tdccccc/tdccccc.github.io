<script setup lang="ts">
import { computed, ref } from 'vue'

const inferMs = ref(55) // Inference latency T_infer (ms)
const fCtrl = ref(50) // Control frequency f_ctrl (Hz)
const chunkH = ref(32) // Action chunk length H
const sExec = ref(8) // Execution horizon s_exec (steps)

const W = 620
const H = 228
const m = { l: 50, r: 22, t: 22, b: 36 }
const T_TOTAL = 1.0 // Simulate 1.0 second of end-effector motion

function refTrajectory(t: number): number {
  // Smooth target end-effector trajectory (normalized 0..100 mm)
  return 50 + 36 * Math.sin(2 * Math.PI * 0.85 * t - 0.5) + 8 * Math.sin(2 * Math.PI * 1.9 * t)
}

const sim = computed(() => {
  const dt = 1 / fCtrl.value
  const dtMs = dt * 1000
  const dInf = Math.ceil(inferMs.value / dtMs)
  const s = sExec.value
  const h = chunkH.value
  const validRtc = dInf <= s && s <= h - dInf
  const nSteps = Math.max(20, Math.round(T_TOTAL * fCtrl.value))

  // Build 3 trajectories sampled at control steps t_k = k * dt
  const refPts: [number, number][] = []
  const syncPts: [number, number][] = []
  const rtcPts: [number, number][] = []

  // Sync stop-and-go simulation: execute s steps, then stall for dInf steps, repeat
  let syncPos = refTrajectory(0)
  let syncStallSteps = 0
  let cycleLen = s + dInf
  let syncPlanOffset = 0
  for (let i = 0; i <= nSteps; i++) {
    const t = i * dt
    const target = refTrajectory(t)
    refPts.push([t, target])

    const posInCycle = i % cycleLen
    if (posInCycle === 0) {
      // Newly inferred chunk starts from current state toward future reference
      syncPlanOffset = syncPos - target
    }
    if (posInCycle < s) {
      // Track reference with slight decay of accumulated lag
      const alpha = (posInCycle + 1) / s
      syncPos = target + syncPlanOffset * (1 - 0.72 * alpha)
    } else {
      // Blocked waiting for inference: position holds completely flat!
      syncStallSteps++
    }
    syncPts.push([t, syncPos])
  }

  // Async RTC smooth guidance simulation:
  // If validRtc, prefix dInf steps are locked and remaining steps smoothly blend toward new plan
  // If invalidRtc (dInf > s or s > H - dInf), queue underflows or truncates => bumps appear
  let rtcPos = refTrajectory(0)
  const rtcPhaseLag = Math.min(0.18, (dInf * dt) * (validRtc ? 0.32 : 0.95))
  for (let i = 0; i <= nSteps; i++) {
    const t = i * dt
    // Continuous phase-lagged trajectory (no t=0 clamp kink)
    const tEff = t - rtcPhaseLag
    const ideal = refTrajectory(tEff)

    if (validRtc) {
      // Tiny residual mismatch smoothly damped by RTC soft guidance mask
      const chunkPhase = (i % s) / Math.max(1, s)
      const ripple = 1.1 * Math.sin(Math.PI * chunkPhase) * (dInf / Math.max(1, h))
      rtcPos = ideal + ripple
    } else {
      // Underflow / overflow causes noticeable step-kink at chunk boundaries
      const mod = i % Math.max(1, s)
      const kink = mod === 0 ? 7.5 : 7.5 * Math.exp(-mod * 0.6)
      rtcPos = ideal + (i % (2 * s) < s ? kink : -kink)
    }
    rtcPts.push([t, rtcPos])
  }

  // Compute max discrete Jerk (|d³x/dt³|, scaled to m/s³) for both trajectories
  function calcMaxJerk(pts: [number, number][]): number {
    let maxJ = 0
    for (let i = 3; i < pts.length; i++) {
      const j =
        Math.abs(pts[i][1] - 3 * pts[i - 1][1] + 3 * pts[i - 2][1] - pts[i - 3][1]) /
        (dt * dt * dt)
      if (j > maxJ) maxJ = j
    }
    // Convert mm/s³ -> m/s³
    return maxJ / 1000
  }

  const syncJerk = calcMaxJerk(syncPts)
  const rtcJerk = calcMaxJerk(rtcPts)
  const stallPct = (dInf / (s + dInf)) * 100
  const jerkDeltaPct = syncJerk > 1e-6 ? ((rtcJerk - syncJerk) / syncJerk) * 100 : 0

  return {
    dtMs,
    dInf,
    validRtc,
    refPts,
    syncPts,
    rtcPts,
    syncJerk,
    rtcJerk,
    stallPct,
    jerkDeltaPct,
  }
})

function X(t: number): number {
  return m.l + (t / T_TOTAL) * (W - m.l - m.r)
}

function Y(val: number): number {
  const clamped = Math.max(0, Math.min(100, val))
  return H - m.b - (clamped / 100) * (H - m.t - m.b)
}

function toPath(pts: [number, number][]): string {
  return pts
    .map(([t, v], idx) => `${idx === 0 ? 'M' : 'L'} ${X(t).toFixed(1)} ${Y(v).toFixed(1)}`)
    .join(' ')
}

const refPath = computed(() => toPath(sim.value.refPts))
const syncPath = computed(() => toPath(sim.value.syncPts))
const rtcPath = computed(() => toPath(sim.value.rtcPts))

const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
const yTicks = [0, 25, 50, 75, 100]

function applyPreset(tInf: number, f: number, h: number, s: number) {
  inferMs.value = tInf
  fCtrl.value = f
  chunkH.value = h
  sExec.value = s
}

function isPreset(tInf: number, f: number, h: number, s: number): boolean {
  return inferMs.value === tInf && fCtrl.value === f && chunkH.value === h && sExec.value === s
}
</script>

<template>
  <div class="vla-widget">
    <div class="vla-widget__head">
      <span class="vla-widget__tag">交互实验</span>
      <h4 class="vla-widget__title">同步阻塞停顿 vs 异步 RTC 平滑拼接：延迟 T_infer、频率与 Chunk 视野仿真</h4>
    </div>
    <p class="vla-widget__desc">
      调节单次推理延迟 T_infer、控制频率 f_ctrl、动作块长 H 与每次执行视野 s_exec，对比同步阻塞的「启停台阶」与异步 RTC 满足 d_inf ≤ s_exec ≤ H − d_inf 时的连续平滑轨迹与最大跳变加速度（Jerk）。
    </p>

    <div class="vla-widget__btns">
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(55, 50, 32, 8) }" @click="applyPreset(55, 50, 32, 8)">
        Thor / SmolVLA RTC 甜点（55ms, 50Hz, H=32, s=8）
      </button>
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(140, 50, 50, 12) }" @click="applyPreset(140, 50, 50, 12)">
        高延迟大模型（140ms, 50Hz, H=50, s=12）
      </button>
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(140, 50, 16, 4) }" @click="applyPreset(140, 50, 16, 4)">
        队列欠载反例（d_inf=7 &gt; s_exec=4）
      </button>
    </div>

    <div class="vla-widget__sliders">
      <label class="vla-slider">
        <span>推理延迟 T</span>
        <input v-model.number="inferMs" type="range" min="10" max="200" step="5" aria-label="推理延迟 T_infer（毫秒）" />
        <span class="vla-val">{{ inferMs }} ms</span>
      </label>

      <label class="vla-slider">
        <span>控制频率 f</span>
        <input v-model.number="fCtrl" type="range" min="10" max="100" step="5" aria-label="底层控制频率 f_ctrl（Hz）" />
        <span class="vla-val">{{ fCtrl }} Hz</span>
      </label>

      <label class="vla-slider">
        <span>块长 H</span>
        <input v-model.number="chunkH" type="range" min="8" max="50" step="2" aria-label="预测动作块长度 H" />
        <span class="vla-val">H = {{ chunkH }}</span>
      </label>

      <label class="vla-slider">
        <span>执行视野 s</span>
        <input v-model.number="sExec" type="range" min="2" max="30" step="1" aria-label="每轮执行步数 s_exec" />
        <span class="vla-val">s = {{ sExec }}</span>
      </label>
    </div>

    <div class="vla-svg-wrap">
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="同步阻塞轨迹与异步 RTC 轨迹的位置连续性对比曲线">
        <g v-for="v in yTicks" :key="`y-${v}`">
          <line :x1="m.l" :x2="W - m.r" :y1="Y(v)" :y2="Y(v)" class="svg-grid" />
          <text :x="m.l - 8" :y="Y(v) + 3.5" text-anchor="end" class="svg-mono svg-mu">
            {{ v }}
          </text>
        </g>

        <g v-for="t in xTicks" :key="`x-${t}`">
          <line :x1="X(t)" :x2="X(t)" :y1="m.t" :y2="H - m.b" class="svg-grid-v" />
          <text :x="X(t)" :y="H - m.b + 16" text-anchor="middle" class="svg-mono svg-mu">
            {{ t.toFixed(1) }}s
          </text>
        </g>

        <!-- Curves -->
        <path :d="refPath" class="svg-ref-curve" fill="none" />
        <path :d="syncPath" class="svg-sync-curve" fill="none" />
        <path :d="rtcPath" :class="sim.validRtc ? 'svg-rtc-ok' : 'svg-rtc-warn'" fill="none" />

        <!-- Legend -->
        <g :transform="`translate(${m.l + 10}, ${m.t + 12})`">
          <line x1="0" y1="0" x2="18" y2="0" class="svg-ref-curve" />
          <text x="24" y="3.5" class="svg-mu" font-size="10">专家参考轨</text>

          <line x1="100" y1="0" x2="118" y2="0" class="svg-sync-curve" />
          <text x="124" y="3.5" class="svg-lbl">同步阻塞（平台停顿）</text>

          <line x1="252" y1="0" x2="270" y2="0" :class="sim.validRtc ? 'svg-rtc-ok' : 'svg-rtc-warn'" />
          <text x="276" y="3.5" class="svg-lbl">{{ sim.validRtc ? '异步 RTC（零停顿平滑）' : '异步越界（队列欠载抖动）' }}</text>
        </g>

        <text :x="(m.l + W - m.r) / 2" :y="H - 5" text-anchor="middle" class="svg-mu" font-size="11">
          真机闭环时间 t（秒） · 纵轴：末端位置（mm）
        </text>
      </svg>
    </div>

    <div class="vla-metrics">
      <div class="vla-metric">
        <span class="vla-metric__k">推理延迟步数 d_inf</span>
        <span class="vla-metric__v">{{ sim.dInf }} 步</span>
        <span class="vla-metric__s">⌈{{ inferMs }} / {{ sim.dtMs.toFixed(1) }}ms⌉</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">RTC 时序可行性</span>
        <span class="vla-metric__v" :class="sim.validRtc ? 'is-ok' : 'is-bad'">
          {{ sim.validRtc ? '满足约束' : '时序越界' }}
        </span>
        <span class="vla-metric__s">需 {{ sim.dInf }} ≤ s={{ sExec }} ≤ {{ Math.max(0, chunkH - sim.dInf) }}</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">同步阻塞停顿占比</span>
        <span class="vla-metric__v">{{ sim.stallPct.toFixed(0) }}%</span>
        <span class="vla-metric__s">RTC 停顿占比为 0%</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">峰值跳变 Jerk 对比</span>
        <span class="vla-metric__v">{{ sim.rtcJerk.toFixed(1) }} m/s³</span>
        <span class="vla-metric__s">
          同步 {{ sim.syncJerk.toFixed(1) }}（{{ sim.jerkDeltaPct <= 0 ? `降幅 ${Math.abs(sim.jerkDeltaPct).toFixed(0)}%` : `增幅 +${sim.jerkDeltaPct.toFixed(0)}%` }}）
        </span>
      </div>
    </div>

    <div class="vla-widget__note">
      <template v-if="sim.validRtc">
        <strong>RTC 平滑闭环生效：</strong>推理耗时 {{ inferMs }}ms 等效 {{ sim.dInf }} 个控制步，完全被执行视野 s_exec={{ sExec }} 步与块长 H={{ chunkH }} 步所掩盖（剩余缓冲 {{ chunkH - sExec - sim.dInf }} 步）。前缀锁定 + 指数衰减引导把峰值 Jerk 从同步模式的 {{ sim.syncJerk.toFixed(1) }} m/s³ 压低至 {{ sim.rtcJerk.toFixed(1) }} m/s³，消除顿挫。
      </template>
      <template v-else-if="sim.dInf > sExec">
        <strong>队列饥饿（Underflow）警示：</strong>当前推理延迟占 {{ sim.dInf }} 步，大于执行视野 s_exec={{ sExec }} 步！旧动作块已消耗完毕而新块尚未返回，导致机械臂被迫急停或产生剧烈切换跳变。请增大 s_exec 至少至 {{ sim.dInf }} 步（并确保 H ≥ {{ 2 * sim.dInf }}），或压缩推理延迟。
      </template>
      <template v-else>
        <strong>前瞻视野不足警示：</strong>当前 s_exec + d_inf = {{ sExec + sim.dInf }} 超过预测块长 H={{ chunkH }}，无法为前 d_inf 步留出有效前缀重叠加权窗口。请调大动作块长 H 至 ≥ {{ sExec + sim.dInf + 4 }} 或适当缩短 s_exec。
      </template>
    </div>
  </div>
</template>

<style scoped>
.vla-widget {
  margin: 1.5rem 0 1.8rem;
  padding: 1.15rem 1.25rem;
  border-radius: 10px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
}

.vla-widget__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 0.7rem;
  margin-bottom: 0.4rem;
}

.vla-widget__tag {
  display: inline-flex;
  align-items: center;
  padding: 0.12rem 0.52rem;
  border-radius: 999px;
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-family: var(--vp-font-family-mono);
  font-size: 0.72rem;
  font-weight: 600;
}

.vla-widget__title {
  margin: 0 !important;
  font-size: 1rem !important;
  font-weight: 700;
  color: var(--vp-c-text-1);
}

.vla-widget__desc {
  margin: 0 0 0.85rem !important;
  font-size: 0.86rem;
  color: var(--vp-c-text-2);
  line-height: 1.6;
}

.vla-widget__btns {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-bottom: 0.85rem;
}

.vla-btn {
  padding: 0.28rem 0.65rem;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-family: var(--vp-font-family-mono);
  font-size: 0.74rem;
  cursor: pointer;
  transition: all 0.15s ease;
}

.vla-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.vla-btn.is-on {
  background: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  color: #ffffff;
}

.dark .vla-btn.is-on {
  background: #0d9488;
  border-color: #14b8a6;
}

.vla-widget__sliders {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 0.6rem 1.1rem;
  margin-bottom: 0.9rem;
}

.vla-slider {
  display: grid;
  grid-template-columns: 5.5rem 1fr 3.9rem;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.vla-slider input[type='range'] {
  width: 100%;
  accent-color: #0d9488;
  cursor: pointer;
}

.vla-val {
  font-family: var(--vp-font-family-mono);
  font-size: 0.8rem;
  text-align: right;
  color: var(--vp-c-brand-1);
}

.vla-svg-wrap {
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 0.45rem 0.55rem 0.25rem;
  margin-bottom: 0.8rem;
}

.vla-svg-wrap svg {
  display: block;
  width: 100%;
  height: auto;
}

.svg-grid {
  stroke: var(--vp-c-divider);
  stroke-width: 1;
}

.svg-grid-v {
  stroke: var(--vp-c-divider);
  stroke-width: 0.8;
  stroke-dasharray: 2 3;
}

.svg-ref-curve {
  stroke: #94a3b8;
  stroke-width: 1.6;
  stroke-dasharray: 4 3;
}

.svg-sync-curve {
  stroke: #e11d48;
  stroke-width: 2.1;
}

.svg-rtc-ok {
  stroke: #0d9488;
  stroke-width: 2.8;
}

.dark .svg-rtc-ok {
  stroke: #2dd4bf;
}

.svg-rtc-warn {
  stroke: #d97706;
  stroke-width: 2.6;
}

.svg-mono {
  font-family: var(--vp-font-family-mono);
  font-size: 10.5px;
}

.svg-mu {
  fill: var(--vp-c-text-2);
}

.svg-lbl {
  fill: var(--vp-c-text-1);
  font-size: 10.2px;
  font-weight: 600;
}

.vla-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
  gap: 0.6rem;
  margin-bottom: 0.8rem;
}

.vla-metric {
  display: flex;
  flex-direction: column;
  padding: 0.6rem 0.78rem;
  border-radius: 8px;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
}

.vla-metric__k {
  font-size: 0.73rem;
  color: var(--vp-c-text-2);
}

.vla-metric__v {
  font-family: var(--vp-font-family-mono);
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--vp-c-brand-1);
  margin: 0.12rem 0;
}

.vla-metric__v.is-ok {
  color: #059669;
}

.dark .vla-metric__v.is-ok {
  color: #34d399;
}

.vla-metric__v.is-bad {
  color: #e11d48;
}

.dark .vla-metric__v.is-bad {
  color: #fda4af;
}

.vla-metric__s {
  font-family: var(--vp-font-family-mono);
  font-size: 0.72rem;
  color: var(--vp-c-text-2);
}

.vla-widget__note {
  padding: 0.7rem 0.88rem;
  border-radius: 8px;
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  font-size: 0.84rem;
  line-height: 1.65;
  color: var(--vp-c-text-2);
}

.vla-widget__note strong {
  color: var(--vp-c-text-1);
}
</style>
