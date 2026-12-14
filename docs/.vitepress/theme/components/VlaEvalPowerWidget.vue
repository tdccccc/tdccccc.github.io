<script setup lang="ts">
import { computed, ref } from 'vue'

const nEp = ref(40) // Episodes per policy N_ep
const pA = ref(0.45) // Baseline success rate
const pB = ref(0.875) // Candidate VLA success rate

const W = 620
const H = 196
const m = { l: 96, r: 24, t: 26, b: 36 }
const Z95 = 1.959964
const Z80 = 0.841621

function erfcApprox(x: number): number {
  const z = Math.abs(x)
  const t = 1 / (1 + 0.5 * z)
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t *
                                  (1.48851587 +
                                    t * (-0.82215223 + t * 0.17087277))))))))
    )
  return x >= 0 ? ans : 2 - ans
}

function twoSidedP(z: number): number {
  return Math.min(1, Math.max(1e-9, erfcApprox(Math.abs(z) / Math.SQRT2)))
}

function wilsonCI(p: number, n: number): [number, number] {
  const z2 = Z95 * Z95
  const denom = 1 + z2 / n
  const center = (p + z2 / (2 * n)) / denom
  const half = (Z95 * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom
  return [Math.max(0, center - half), Math.min(1, center + half)]
}

const stats = computed(() => {
  const n = nEp.value
  const a = pA.value
  const b = pB.value
  const diff = b - a
  const absDiff = Math.abs(diff)

  const ciA = wilsonCI(a, n)
  const ciB = wilsonCI(b, n)

  // Independent two-proportion pooled Z-test (two-sided)
  const pPool = (a + b) / 2
  const sePool = Math.sqrt((2 * pPool * (1 - pPool)) / n)
  const zStat = sePool > 1e-9 ? diff / sePool : 0
  const pVal = twoSidedP(zStat)
  const significant = pVal < 0.05
  const sigImprove = significant && diff > 0
  const sigRegress = significant && diff < 0

  // Required N_ep per arm for 80% statistical power at two-sided alpha=0.05
  let nReq = 9999
  if (absDiff > 1e-4) {
    const term1 = Z95 * Math.sqrt(2 * pPool * (1 - pPool))
    const term2 = Z80 * Math.sqrt(a * (1 - a) + b * (1 - b))
    nReq = Math.ceil(Math.pow(term1 + term2, 2) / (absDiff * absDiff))
  }

  // Approximate achieved power at current N_ep
  const seUnpooled = Math.sqrt((a * (1 - a) + b * (1 - b)) / n)
  const zCrit = Z95 * sePool
  const zPower = seUnpooled > 1e-9 ? (absDiff - zCrit) / seUnpooled : 0
  const power = Math.min(0.999, Math.max(0.05, 1 - 0.5 * erfcApprox(zPower / Math.SQRT2)))

  // Estimated wall-clock robot evaluation minutes (1.5 min / episode including reset)
  const totalReqMin = nReq < 9000 ? 2 * nReq * 1.5 : 0

  return {
    diff,
    absDiff,
    ciA,
    ciB,
    pVal,
    significant,
    sigImprove,
    sigRegress,
    nReq,
    power,
    totalReqMin,
    succA: Math.round(a * n),
    succB: Math.round(b * n),
  }
})

function X(p: number): number {
  return m.l + Math.max(0, Math.min(1, p)) * (W - m.l - m.r)
}

function labelX(p: number): number {
  return Math.max(m.l + 102, Math.min(W - m.r - 102, X(p)))
}

const xTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

function fmtPct(v: number, digits = 1): string {
  const pct = v * 100
  return Math.abs(pct - Math.round(pct)) < 0.05 && digits === 0
    ? `${Math.round(pct)}%`
    : `${pct.toFixed(digits)}%`
}

function fmtP(p: number): string {
  if (p < 0.0001) return '< 0.0001'
  return p.toFixed(4)
}

function applyPreset(n: number, a: number, b: number) {
  nEp.value = n
  pA.value = a
  pB.value = b
}

function isPreset(n: number, a: number, b: number): boolean {
  return nEp.value === n && Math.abs(pA.value - a) < 1e-4 && Math.abs(pB.value - b) < 1e-4
}
</script>

<template>
  <div class="vla-widget">
    <div class="vla-widget__head">
      <span class="vla-widget__tag">交互实验</span>
      <h4 class="vla-widget__title">真机 VLA 评测统计功效：Wilson 95% 置信区间、双侧 Z 检验与最少真机回合数</h4>
    </div>
    <p class="vla-widget__desc">
      拖动每组真机评测回合数 N_ep 与基线/候选模型成功率，基于独立双样本比例 Z 检验（Two-Proportion Z-Test）与 Wilson Score 95% 置信区间，实时评估差异显著性与达到 80% 统计功效的真机工时成本。
    </p>

    <div class="vla-widget__btns">
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(10, 0.60, 0.80) }" @click="applyPreset(10, 0.60, 0.80)">
        草率小试（N=10, 60% → 80%）
      </button>
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(30, 0.55, 0.80) }" @click="applyPreset(30, 0.55, 0.80)">
        标准门禁（N=30, 55% → 80%）
      </button>
      <button type="button" class="vla-btn" :class="{ 'is-on': isPreset(40, 0.45, 0.875) }" @click="applyPreset(40, 0.45, 0.875)">
        SO-101 飞轮验收（N=40, 45.0% → 87.5%）
      </button>
    </div>

    <div class="vla-widget__sliders">
      <label class="vla-slider">
        <span>每组回合 N</span>
        <input v-model.number="nEp" type="range" min="5" max="150" step="5" aria-label="每组真机评测回合数 N_ep" />
        <span class="vla-val">{{ nEp }} 次</span>
      </label>

      <label class="vla-slider">
        <span>基线 p_A</span>
        <input v-model.number="pA" type="range" min="0.10" max="0.90" step="0.005" aria-label="基线模型成功率 p_A" />
        <span class="vla-val">{{ fmtPct(pA, 1) }}</span>
      </label>

      <label class="vla-slider">
        <span>新模型 p_B</span>
        <input v-model.number="pB" type="range" min="0.10" max="0.98" step="0.005" aria-label="新模型成功率 p_B" />
        <span class="vla-val">{{ fmtPct(pB, 1) }}</span>
      </label>
    </div>

    <div class="vla-svg-wrap">
      <svg :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="基线模型 A 与新模型 B 的真机成功率 Wilson 95% 置信区间对比图">
        <!-- Vertical grid -->
        <g v-for="v in xTicks" :key="v">
          <line :x1="X(v)" :x2="X(v)" :y1="m.t" :y2="H - m.b" class="svg-grid" />
          <text :x="X(v)" :y="H - m.b + 16" text-anchor="middle" class="svg-mono svg-mu">
            {{ fmtPct(v, 0) }}
          </text>
        </g>

        <!-- Row 1: Baseline A Wilson CI -->
        <text :x="m.l - 10" y="70" text-anchor="end" class="svg-lbl">基线模型 A</text>
        <line :x1="X(stats.ciA[0])" :x2="X(stats.ciA[1])" y1="66" y2="66" class="svg-bar-a" />
        <line :x1="X(stats.ciA[0])" :x2="X(stats.ciA[0])" y1="58" y2="74" class="svg-bar-a" />
        <line :x1="X(stats.ciA[1])" :x2="X(stats.ciA[1])" y1="58" y2="74" class="svg-bar-a" />
        <circle :cx="X(pA)" cy="66" r="5.5" class="svg-dot-a" />
        <text :x="labelX(pA)" y="49" text-anchor="middle" class="svg-mono svg-mu">
          {{ fmtPct(pA, 1) }} ({{ stats.succA }}/{{ nEp }}) · [{{ fmtPct(stats.ciA[0], 1) }}, {{ fmtPct(stats.ciA[1], 1) }}]
        </text>

        <!-- Row 2: New Model B Wilson CI -->
        <text :x="m.l - 10" y="126" text-anchor="end" class="svg-lbl">新模型 B</text>
        <line
          :x1="X(stats.ciB[0])"
          :x2="X(stats.ciB[1])"
          y1="122"
          y2="122"
          :class="stats.sigImprove ? 'svg-bar-b-sig' : stats.sigRegress ? 'svg-bar-b-reg' : 'svg-bar-b-ns'"
        />
        <line
          :x1="X(stats.ciB[0])"
          :x2="X(stats.ciB[0])"
          y1="114"
          y2="130"
          :class="stats.sigImprove ? 'svg-bar-b-sig' : stats.sigRegress ? 'svg-bar-b-reg' : 'svg-bar-b-ns'"
        />
        <line
          :x1="X(stats.ciB[1])"
          :x2="X(stats.ciB[1])"
          y1="114"
          y2="130"
          :class="stats.sigImprove ? 'svg-bar-b-sig' : stats.sigRegress ? 'svg-bar-b-reg' : 'svg-bar-b-ns'"
        />
        <circle
          :cx="X(pB)"
          cy="122"
          r="5.5"
          :class="stats.sigImprove ? 'svg-dot-b-sig' : stats.sigRegress ? 'svg-dot-b-reg' : 'svg-dot-b-ns'"
        />
        <text :x="labelX(pB)" y="105" text-anchor="middle" class="svg-mono svg-mu">
          {{ fmtPct(pB, 1) }} ({{ stats.succB }}/{{ nEp }}) · [{{ fmtPct(stats.ciB[0], 1) }}, {{ fmtPct(stats.ciB[1], 1) }}]
        </text>

        <!-- Top right p-value badge -->
        <text
          :x="W - m.r"
          y="18"
          text-anchor="end"
          class="svg-mono"
          :class="stats.sigImprove ? 'svg-sig-txt' : stats.sigRegress ? 'svg-reg-txt' : 'svg-ns-txt'"
        >
          Δ = {{ stats.diff >= 0 ? '+' : '' }}{{ (stats.diff * 100).toFixed(1) }}pp · p = {{ fmtP(stats.pVal) }} · {{ stats.sigImprove ? '显著提升 (p < 0.05)' : stats.sigRegress ? '显著退化 (红警拦截)' : '不显著 (噪音难排)' }}
        </text>

        <text :x="(m.l + W - m.r) / 2" :y="H - 5" text-anchor="middle" class="svg-mu" font-size="11">
          真机任务成功率与 Wilson Score 95% 置信区间（独立双样本 Z 检验，每组 N_ep = {{ nEp }} 次）
        </text>
      </svg>
    </div>

    <div class="vla-metrics">
      <div class="vla-metric">
        <span class="vla-metric__k">基线 A Wilson 95% CI</span>
        <span class="vla-metric__v">[{{ fmtPct(stats.ciA[0], 1) }}, {{ fmtPct(stats.ciA[1], 1) }}]</span>
        <span class="vla-metric__s">区间宽 {{ ((stats.ciA[1] - stats.ciA[0]) * 100).toFixed(1) }}pp</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">新模型 B Wilson 95% CI</span>
        <span class="vla-metric__v">[{{ fmtPct(stats.ciB[0], 1) }}, {{ fmtPct(stats.ciB[1], 1) }}]</span>
        <span class="vla-metric__s">区间宽 {{ ((stats.ciB[1] - stats.ciB[0]) * 100).toFixed(1) }}pp</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">独立双侧 Z 检验 p 值</span>
        <span class="vla-metric__v" :class="stats.sigImprove ? 'is-ok' : stats.sigRegress ? 'is-reg' : 'is-bad'">{{ fmtP(stats.pVal) }}</span>
        <span class="vla-metric__s">当前功效 ≈ {{ (stats.power * 100).toFixed(0) }}%</span>
      </div>
      <div class="vla-metric">
        <span class="vla-metric__k">80% 功效所需回合数</span>
        <span class="vla-metric__v">{{ stats.nReq < 9000 ? `${stats.nReq} 次/组` : '差异过小' }}</span>
        <span class="vla-metric__s">
          <template v-if="stats.nReq < 9000">共 {{ 2 * stats.nReq }} 次（约 {{ (stats.totalReqMin / 60).toFixed(1) }}h）</template>
          <template v-else>Δ ≈ 0 不可区分</template>
        </span>
      </div>
    </div>

    <div class="vla-widget__note">
      <template v-if="stats.absDiff < 0.005">
        <strong>无实际差异：</strong>两模型成功率几乎一致，请拉开 p_A 与 p_B 差值以观测样本量需求曲线。
      </template>
      <template v-else-if="stats.sigRegress">
        <strong>显著退化红警拦截：</strong>候选模型 B 相对基线 A 出现 <strong>{{ (stats.diff * 100).toFixed(1) }}pp</strong> 的显著下滑（独立双样本 Z 检验 p={{ fmtP(stats.pVal) }} &lt; 0.05），必须立刻阻断发版并回退，对照第 22 章二分定位树排查归一化、坐标轴序或过拟合回归。
      </template>
      <template v-else-if="!stats.significant">
        <strong>假阳性/功效不足警示：</strong>虽然账面成功率相差 {{ stats.diff >= 0 ? '+' : '' }}{{ (stats.diff * 100).toFixed(1) }}pp，但 N_ep={{ nEp }} 时独立双样本 Z 检验 p={{ fmtP(stats.pVal) }} ≥ 0.05，两条 Wilson 置信区间高度重叠。若要以 80% 功效可靠证实此变化，独立检验至少需要每组 <strong>{{ stats.nReq }} 次</strong>（共 {{ 2 * stats.nReq }} 次，按 1.5 分钟/回合含复位约需 {{ (stats.totalReqMin / 60).toFixed(1) }} 小时）；实际工程中建议叠加同网格点位配对 A/B（McNemar 检验）进一步压低所需样本量。
      </template>
      <template v-else>
        <strong>显著正向通过统计门禁：</strong>在 N_ep={{ nEp }} 回合独立双样本 Z 检验下，+{{ (stats.diff * 100).toFixed(1) }}pp 的提升达到统计显著（p={{ fmtP(stats.pVal) }}，当前统计功效约 {{ (stats.power * 100).toFixed(0) }}%）。配合第 21 章网格盲测协议，可作为版本迭代或真机放行的可靠依据。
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

.svg-mono {
  font-family: var(--vp-font-family-mono);
  font-size: 10px;
}

.svg-mu {
  fill: var(--vp-c-text-2);
}

.svg-lbl {
  fill: var(--vp-c-text-1);
  font-size: 11.5px;
  font-weight: 600;
}

.svg-bar-a {
  stroke: #64748b;
  stroke-width: 2.6;
}

.svg-dot-a {
  fill: #64748b;
  stroke: var(--vp-c-bg);
  stroke-width: 1.6;
}

.svg-bar-b-sig {
  stroke: #059669;
  stroke-width: 3;
}

.svg-dot-b-sig {
  fill: #059669;
  stroke: var(--vp-c-bg);
  stroke-width: 1.8;
}

.dark .svg-bar-b-sig {
  stroke: #34d399;
}

.dark .svg-dot-b-sig {
  fill: #34d399;
}

.svg-bar-b-reg {
  stroke: #e11d48;
  stroke-width: 3;
}

.svg-dot-b-reg {
  fill: #e11d48;
  stroke: var(--vp-c-bg);
  stroke-width: 1.8;
}

.dark .svg-bar-b-reg {
  stroke: #fb7185;
}

.dark .svg-dot-b-reg {
  fill: #fb7185;
}

.svg-bar-b-ns {
  stroke: #d97706;
  stroke-width: 2.8;
}

.svg-dot-b-ns {
  fill: #d97706;
  stroke: var(--vp-c-bg);
  stroke-width: 1.8;
}

.svg-sig-txt {
  fill: #059669;
  font-weight: 700;
}

.dark .svg-sig-txt {
  fill: #34d399;
}

.svg-reg-txt {
  fill: #e11d48;
  font-weight: 700;
}

.dark .svg-reg-txt {
  fill: #fda4af;
}

.svg-ns-txt {
  fill: #d97706;
  font-weight: 700;
}

.dark .svg-ns-txt {
  fill: #fbbf24;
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
  font-size: 1.02rem;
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

.vla-metric__v.is-reg {
  color: #e11d48;
}

.dark .vla-metric__v.is-reg {
  color: #fda4af;
}

.vla-metric__v.is-bad {
  color: #d97706;
}

.dark .vla-metric__v.is-bad {
  color: #fbbf24;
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
