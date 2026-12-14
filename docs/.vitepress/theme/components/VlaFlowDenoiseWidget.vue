<script setup lang="ts">
import { computed, ref } from 'vue'

type HardwareKey = 'orin' | 'thor' | 'rtx4090'

interface HardwareSpec {
  label: string
  prefillDefault: number // VLM Prefill (ms) at 3-cam pruned tokens
  stepBaseMs: number // Action Expert per-step latency at H=50 (ms)
  overheadMs: number // Image decode + Vision Encoder + sync/return (ms)
  note: string
}

// Calibrated to Ch18 Table 18.2 (3B Flow-VLA optimized P95: Orin 66ms > Thor 27.5ms > RTX 4090 18.0ms)
const HARDWARE: Record<HardwareKey, HardwareSpec> = {
  orin: {
    label: 'Jetson AGX Orin 64GB',
    prefillDefault: 31,
    stepBaseMs: 1.65,
    overheadMs: 18.5,
    note: 'TensorRT INT8/W4A16 + CUDA Graph · 204.8 GB/s 访存受限',
  },
  thor: {
    label: 'Jetson AGX Thor',
    prefillDefault: 11.5,
    stepBaseMs: 0.78,
    overheadMs: 8.2,
    note: 'Blackwell FP8 TensorRT · 273 GB/s 机载双系统平台',
  },
  rtx4090: {
    label: 'RTX 4090',
    prefillDefault: 7.2,
    stepBaseMs: 0.54,
    overheadMs: 5.4,
    note: 'FP8 TensorRT · 1,008 GB/s 高带宽（端侧近端服务器最快）',
  },
}

const hw = ref<HardwareKey>('orin')
const kDenoise = ref(10)
const chunkH = ref(50)
const vlmPrefillMs = ref(31)

function selectHardware(key: HardwareKey) {
  hw.value = key
  vlmPrefillMs.value = HARDWARE[key].prefillDefault
}

// Unified noise floor (1.8 mm) so equivalent DDIM steps grow strictly monotonically with K
function flowErrorMm(k: number): number {
  return 1.8 + 18.0 / Math.pow(k, 1.35)
}

function ddimErrorMm(k: number): number {
  return 1.8 + 68.0 / Math.pow(k, 1.08)
}

const metrics = computed(() => {
  const spec = HARDWARE[hw.value]
  const k = kDenoise.value
  const h = chunkH.value
  const prefill = vlmPrefillMs.value

  // Action Expert step time scales gently with chunk length H (memory-bound weights + small attention over H)
  const stepMs = spec.stepBaseMs * (0.76 + 0.24 * (h / 50))
  const denoiseMs = k * stepMs
  const totalLoopMs = spec.overheadMs + prefill + denoiseMs

  const flowErr = flowErrorMm(k)
  const ddimErr = ddimErrorMm(k)

  // Analytical equivalent DDIM step count to match current Flow Matching truncation error
  const targetExcess = Math.max(1e-6, flowErr - 1.8)
  const ddimEqStepsRaw = Math.ceil(Math.pow(68.0 / targetExcess, 1 / 1.08))
  const ddimEqOverflow = ddimEqStepsRaw > 100
  const ddimEqStepsCapped = Math.min(100, ddimEqStepsRaw)
  const ddimTotalMs = spec.overheadMs + prefill + ddimEqStepsCapped * stepMs

  const syncHz = 1000 / totalLoopMs
  const asyncExecSteps = Math.max(4, Math.min(Math.floor(h / 3), 16))
  const asyncBudgetMs = asyncExecSteps * 20 // 50Hz => 20ms/step
  const canAsync50Hz = totalLoopMs <= asyncBudgetMs
  const denoiseSharePct = (denoiseMs / totalLoopMs) * 100

  return {
    spec,
    stepMs,
    denoiseMs,
    totalLoopMs,
    flowErr,
    ddimErr,
    ddimEqStepsRaw,
    ddimEqOverflow,
    ddimTotalMs,
    syncHz,
    asyncExecSteps,
    asyncBudgetMs,
    canAsync50Hz,
    denoiseSharePct,
  }
})

// SVG chart geometry
const W = 620
const H = 228
const m = { l: 54, r: 22, t: 22, b: 38 }
const K_MAX = 40
const ERR_MAX = 45

function X(k: number): number {
  return m.l + ((k - 1) / (K_MAX - 1)) * (W - m.l - m.r)
}

function Y(err: number): number {
  const clamped = Math.max(0, Math.min(ERR_MAX, err))
  return H - m.b - (clamped / ERR_MAX) * (H - m.t - m.b)
}

const flowPath = computed(() => {
  const pts: string[] = []
  for (let k = 1; k <= K_MAX; k++) {
    pts.push(`${k === 1 ? 'M' : 'L'} ${X(k).toFixed(1)} ${Y(flowErrorMm(k)).toFixed(1)}`)
  }
  return pts.join(' ')
})

const ddimPath = computed(() => {
  const pts: string[] = []
  for (let k = 1; k <= K_MAX; k++) {
    pts.push(`${k === 1 ? 'M' : 'L'} ${X(k).toFixed(1)} ${Y(ddimErrorMm(k)).toFixed(1)}`)
  }
  return pts.join(' ')
})

const xTicks = [1, 5, 10, 15, 20, 30, 40]
const yTicks = [0, 10, 20, 30, 40]
const cursorK = computed(() => Math.min(K_MAX, kDenoise.value))
</script>

<template>
  <div class="vla-widget">
    <div class="vla-widget__head">
      <span class="vla-widget__tag">交互实验</span>
      <h4 class="vla-widget__title">Flow Matching vs Diffusion DDIM：去噪步数 K、块长 H 与端侧闭环频率权衡</h4>
    </div>
    <p class="vla-widget__desc">
      切换端侧硬件档位（对齐第 18 章优化后 P95 延迟分解：RTX 4090 &lt; Thor &lt; Orin），调节去噪步数 K_denoise、动作块长 H 与 VLM Prefill 耗时，观察直线流场在 5–10 步内的精度与耗时权衡。
    </p>

    <div class="vla-widget__btns">
      <button
        v-for="(spec, key) in HARDWARE"
        :key="key"
        type="button"
        class="vla-btn"
        :class="{ 'is-on': hw === key }"
        @click="selectHardware(key as HardwareKey)"
      >
        {{ spec.label }}
      </button>
    </div>

    <div class="vla-widget__sliders">
      <label class="vla-slider">
        <span>去噪步数 K</span>
        <input v-model.number="kDenoise" type="range" min="1" max="40" step="1" aria-label="去噪积分步数 K_denoise" />
        <span class="vla-val">{{ kDenoise }} 步</span>
      </label>

      <label class="vla-slider">
        <span>动作块长 H</span>
        <input v-model.number="chunkH" type="range" min="8" max="50" step="2" aria-label="动作块长度 H" />
        <span class="vla-val">H = {{ chunkH }}</span>
      </label>

      <label class="vla-slider">
        <span>VLM Prefill</span>
        <input v-model.number="vlmPrefillMs" type="range" min="5" max="100" step="0.5" aria-label="VLM Prefill 耗时（毫秒）" />
        <span class="vla-val">{{ vlmPrefillMs.toFixed(1) }} ms</span>
      </label>
    </div>

    <div class="vla-svg-wrap">
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="Flow Matching 与 Diffusion DDIM 随去噪步数变化的末端轨迹截断误差对比曲线">
        <!-- Precision target band (<5mm) -->
        <rect
          :x="m.l"
          :y="Y(5)"
          :width="W - m.l - m.r"
          :height="Y(0) - Y(5)"
          class="svg-zone-good"
        />
        <text :x="W - m.r - 6" :y="Y(2.2)" text-anchor="end" class="svg-zone-lbl-good">
          精细抓取精度带（RMSE &lt; 5 mm）
        </text>

        <!-- Flow sweet spot band K in [5, 10] -->
        <rect
          :x="X(5)"
          :y="m.t"
          :width="X(10) - X(5)"
          :height="H - m.t - m.b"
          class="svg-zone-sweet"
        />
        <text :x="(X(5) + X(10)) / 2" :y="m.t + 13" text-anchor="middle" class="svg-zone-lbl-sweet">
          Flow 推荐区
        </text>

        <!-- Horizontal grid -->
        <g v-for="v in yTicks" :key="`y-${v}`">
          <line :x1="m.l" :x2="W - m.r" :y1="Y(v)" :y2="Y(v)" class="svg-grid" />
          <text :x="m.l - 8" :y="Y(v) + 3.5" text-anchor="end" class="svg-mono svg-mu">
            {{ v }}mm
          </text>
        </g>

        <!-- Vertical ticks -->
        <g v-for="k in xTicks" :key="`x-${k}`">
          <line :x1="X(k)" :x2="X(k)" :y1="m.t" :y2="H - m.b" class="svg-grid-v" />
          <text :x="X(k)" :y="H - m.b + 16" text-anchor="middle" class="svg-mono svg-mu">
            {{ k }}
          </text>
        </g>

        <!-- Curves -->
        <path :d="ddimPath" class="svg-ddim-curve" fill="none" />
        <path :d="flowPath" class="svg-flow-curve" fill="none" />

        <!-- Cursor at K_denoise -->
        <line :x1="X(cursorK)" :x2="X(cursorK)" :y1="m.t" :y2="H - m.b" class="svg-cursor" />
        <circle :cx="X(cursorK)" :cy="Y(metrics.ddimErr)" r="4.8" class="svg-dot-ddim" />
        <circle :cx="X(cursorK)" :cy="Y(metrics.flowErr)" r="5.5" class="svg-dot-flow" />

        <!-- Legend -->
        <g :transform="`translate(${W - m.r - 208}, ${m.t + 14})`">
          <line x1="0" y1="0" x2="18" y2="0" class="svg-flow-curve" />
          <text x="24" y="3.5" class="svg-lbl">Flow Matching 截断误差</text>
          <line x1="0" y1="17" x2="18" y2="17" class="svg-ddim-curve" />
          <text x="24" y="20.5" class="svg-mu" font-size="10.5">Diffusion DDIM 截断误差</text>
        </g>

        <text :x="(m.l + W - m.r) / 2" :y="H - 5" text-anchor="middle" class="svg-mu" font-size="11">
          去噪 / ODE 积分步数 K_denoise（步）
        </text>
      </svg>
    </div>

    <!-- Latency breakdown bar -->
    <div class="vla-bar-box">
      <div class="vla-bar-head">
        <span>单帧闭环总耗时 T_loop 分解（{{ metrics.spec.label }}）</span>
        <span class="vla-mono">
          视觉/回传 {{ metrics.spec.overheadMs.toFixed(1) }}ms + VLM {{ vlmPrefillMs.toFixed(1) }}ms + Action {{ metrics.denoiseMs.toFixed(1) }}ms =
          <strong>{{ metrics.totalLoopMs.toFixed(1) }} ms</strong>
        </span>
      </div>
      <div class="vla-bar-track">
        <div
          class="vla-bar-seg vla-bar-seg--ov"
          :style="{ width: `${(metrics.spec.overheadMs / metrics.totalLoopMs) * 100}%` }"
        />
        <div
          class="vla-bar-seg vla-bar-seg--vlm"
          :style="{ width: `${(vlmPrefillMs / metrics.totalLoopMs) * 100}%` }"
        />
        <div
          class="vla-bar-seg vla-bar-seg--act"
          :style="{ width: `${(metrics.denoiseMs / metrics.totalLoopMs) * 100}%` }"
        />
      </div>
    </div>

    <div class="vla-metrics">
      <div class="vla-metric">
        <span class="vla-metric__k">Flow 轨迹截断误差</span>
        <span class="vla-metric__v">{{ metrics.flowErr.toFixed(1) }} mm</span>
        <span class="vla-metric__s">同 K 下 DDIM 为 {{ metrics.ddimErr.toFixed(1) }} mm</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">单帧闭环总耗时 T_loop</span>
        <span class="vla-metric__v">{{ metrics.totalLoopMs.toFixed(1) }} ms</span>
        <span class="vla-metric__s">去噪占比 {{ metrics.denoiseSharePct.toFixed(0) }}%（{{ metrics.stepMs.toFixed(2) }}ms/步）</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">可达闭环频率</span>
        <span class="vla-metric__v">{{ metrics.canAsync50Hz ? '50 Hz 异步' : `${metrics.syncHz.toFixed(1)} Hz` }}</span>
        <span class="vla-metric__s">同步上限 {{ metrics.syncHz.toFixed(1) }}Hz · 异步窗 {{ metrics.asyncBudgetMs }}ms</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">DDIM 达同等精度需步数</span>
        <span class="vla-metric__v">{{ metrics.ddimEqOverflow ? '&gt;100 步' : `${metrics.ddimEqStepsRaw} 步` }}</span>
        <span class="vla-metric__s">对应耗时 {{ metrics.ddimEqOverflow ? '&gt;' : '' }}{{ metrics.ddimTotalMs.toFixed(0) }} ms</span>
      </div>
    </div>

    <div class="vla-widget__note">
      <strong>{{ metrics.spec.label }} 工程诊断（{{ metrics.spec.note }}）：</strong>
      <template v-if="kDenoise < 5">
        当前去噪步数 K={{ kDenoise }} 偏少，即使 Flow Matching 误差也升至 {{ metrics.flowErr.toFixed(1) }}mm（DDIM 高达 {{ metrics.ddimErr.toFixed(1) }}mm），精密插拔易偏位；建议至少设为 5–10 步。
      </template>
      <template v-else-if="kDenoise <= 12 && metrics.canAsync50Hz">
        处于推荐工作区间：Flow Matching 用 {{ kDenoise }} 步即可达到 {{ metrics.flowErr.toFixed(1) }}mm 精度，单帧总耗时 T_loop={{ metrics.totalLoopMs.toFixed(1) }}ms，低于 50Hz 异步执行窗口 {{ metrics.asyncBudgetMs }}ms（s_exec={{ metrics.asyncExecSteps }} 步），相比同等精度 DDIM（需 {{ metrics.ddimEqOverflow ? '&gt;100' : metrics.ddimEqStepsRaw }} 步 / {{ metrics.ddimEqOverflow ? '&gt;' : '' }}{{ metrics.ddimTotalMs.toFixed(0) }}ms）明显降低了端侧延迟。
      </template>
      <template v-else-if="!metrics.canAsync50Hz">
        <strong>延迟超出预算：</strong>当前总耗时 {{ metrics.totalLoopMs.toFixed(1) }}ms 超过 50Hz 异步窗口（{{ metrics.asyncBudgetMs }}ms）。建议将 K 降至 5–10 步、增大动作块 H，或对 VLM 主干采用视觉 Token 剪枝与 TensorRT 量化。
      </template>
      <template v-else>
        <strong>步数过多提示：</strong>将 K 提高到 {{ kDenoise }} 步时，Flow Matching 误差仅小幅降至 {{ metrics.flowErr.toFixed(1) }}mm，而去噪阶段已占总推理耗时的 {{ metrics.denoiseSharePct.toFixed(0) }}%。直线速度场通常在 5–10 步即可收敛，继续增加步数的边际收益很低。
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
  padding: 0.28rem 0.68rem;
  border-radius: 6px;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-family: var(--vp-font-family-mono);
  font-size: 0.75rem;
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
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.6rem 1.1rem;
  margin-bottom: 0.9rem;
}

.vla-slider {
  display: grid;
  grid-template-columns: 5.5rem 1fr 4.1rem;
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
  margin-bottom: 0.75rem;
}

.vla-svg-wrap svg {
  display: block;
  width: 100%;
  height: auto;
}

.svg-zone-good {
  fill: rgba(16, 185, 129, 0.1);
}

.svg-zone-sweet {
  fill: rgba(13, 148, 136, 0.09);
}

.svg-zone-lbl-good {
  fill: #059669;
  font-size: 9.8px;
  font-weight: 600;
}

.dark .svg-zone-lbl-good {
  fill: #34d399;
}

.svg-zone-lbl-sweet {
  fill: #0d9488;
  font-size: 9.8px;
  font-weight: 600;
}

.dark .svg-zone-lbl-sweet {
  fill: #2dd4bf;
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

.svg-ddim-curve {
  stroke: #ea580c;
  stroke-width: 2.3;
  stroke-dasharray: 5 3;
}

.svg-flow-curve {
  stroke: #0d9488;
  stroke-width: 2.8;
}

.dark .svg-flow-curve {
  stroke: #2dd4bf;
}

.svg-cursor {
  stroke: var(--vp-c-brand-1);
  stroke-width: 1.5;
  stroke-dasharray: 3 3;
}

.svg-dot-ddim {
  fill: #ea580c;
  stroke: var(--vp-c-bg);
  stroke-width: 1.8;
}

.svg-dot-flow {
  fill: #0d9488;
  stroke: var(--vp-c-bg);
  stroke-width: 2;
}

.dark .svg-dot-flow {
  fill: #2dd4bf;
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
  font-size: 11px;
  font-weight: 600;
}

.vla-bar-box {
  background: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  padding: 0.55rem 0.78rem;
  margin-bottom: 0.8rem;
}

.vla-bar-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.35rem;
  font-size: 0.76rem;
  color: var(--vp-c-text-2);
  margin-bottom: 0.42rem;
}

.vla-mono {
  font-family: var(--vp-font-family-mono);
}

.vla-bar-head strong {
  color: var(--vp-c-text-1);
}

.vla-bar-track {
  display: flex;
  width: 100%;
  height: 11px;
  border-radius: 999px;
  overflow: hidden;
  background: var(--vp-c-divider);
  gap: 2px;
}

.vla-bar-seg {
  height: 100%;
  transition: width 0.15s ease;
}

.vla-bar-seg--ov {
  background: #38bdf8;
}

.vla-bar-seg--vlm {
  background: #6366f1;
}

.vla-bar-seg--act {
  background: #0d9488;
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
