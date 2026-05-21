import * as React from "react"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Slider } from "@/components/ui/slider"
import { Label } from "@/components/ui/label"
import { Badge } from "@/components/ui/badge"
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import {
  ToggleGroup,
  ToggleGroupItem,
} from "@/components/ui/toggle-group"
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart"
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  XAxis,
  YAxis,
} from "recharts"
import {
  TrendingDownIcon,
  DollarSignIcon,
  ZapIcon,
  ServerIcon,
} from "lucide-react"

// ----- GPU $/GPU-hr capital cost -----
// Source: SemiAnalysis AI Cloud TCO model (Neocloud Giant customer profile),
// "Capital Cost per Unit, per Hour". Cluster capex amortized over 6 years
// at WACC 10.25% (Equity 20% / Debt 7% / 25% equity downpayment).
// Pure CAPEX amortization — no power, service, or networking opex.
// Two fabric variants for rack-scale SKUs: InfiniBand vs Spectrum-X.
type Fabric = "ib" | "spectrum"

type GpuSpec = {
  id: string
  label: string
  tdpW: number
  // Cluster Capex per GPU/hr from CSV row 38.
  // Some SKUs only have IB variant; others have both.
  costIB: number
  costSpectrum?: number
  // Whether this SKU is rack-scale (NVL72) — UI labels these distinctly.
  rackScale?: boolean
}

const GPUS: GpuSpec[] = [
  // NVIDIA accelerators
  { id: "h100", label: "H100 SXM", tdpW: 700, costIB: 1.112 },
  { id: "h200", label: "H200 SXM", tdpW: 700, costIB: 1.154 },
  { id: "b200", label: "B200 SXM 8×HBM 1000W", tdpW: 1000, costIB: 1.528 },
  { id: "b300", label: "B300 1200W 2-Layers", tdpW: 1200, costIB: 1.918 },
  {
    id: "gb200",
    label: "GB200 NVL72",
    tdpW: 1200,
    costIB: 1.635,
    costSpectrum: 1.673,
    rackScale: true,
  },
  {
    id: "gb300",
    label: "GB300 NVL72",
    tdpW: 1400,
    costIB: 2.067,
    costSpectrum: 2.126,
    rackScale: true,
  },
  {
    id: "vr",
    label: "VR NVL72 2300W (Rubin)",
    tdpW: 2300,
    costIB: 3.484,
    costSpectrum: 3.299,
    rackScale: true,
  },
  // AMD accelerators
  { id: "mi300x", label: "MI300X", tdpW: 750, costIB: 0.796 },
  { id: "mi325x", label: "MI325X", tdpW: 1000, costIB: 0.872 },
  { id: "mi4xx", label: "MI4XX (Arista)", tdpW: 1400, costIB: 2.682, rackScale: true },
  { id: "mi5xx", label: "MI5XX (Arista)", tdpW: 1500, costIB: 3.357, rackScale: true },
]

const gpuCost = (g: GpuSpec, fabric: Fabric) =>
  fabric === "spectrum" && g.costSpectrum ? g.costSpectrum : g.costIB

// ----- Model presets -----
// Following InferenceX's tracked set (packages/constants/src/models.ts):
//   llama70b = Llama-3.3-70B-Instruct-FP8 (not 3.1)
//   dsr1     = DeepSeek-R1-0528
//   dsv4     = DeepSeek-V4 Pro
//   kimik2.6 = Kimi K2.6 1T MoE
//   qwen3.5  = Qwen-3.5-397B-A17B
//   glm5/5.1 = Zhipu GLM-5 / GLM-5.1
//
// InferenceX does NOT publish prefill/decode TPS constants — it measures real
// throughput from benchmark runs. The values below are typical operating
// points at 1K-prompt, mid-concurrency on the listed reference cluster, and
// should be replaced with your own measured tput_per_gpu for production
// planning. (See inferencex.com for live curves.)
type Attention = "GQA" | "MLA" | "MLA+DSA"

type ModelPreset = {
  id: string
  label: string
  attention: Attention
  totalB: number
  activeB: number
  kvBytesPerToken: number
  // Cluster-aggregate throughput at default operating point.
  prefillTps: number
  decodeTps: number
  // Reference cluster: how many of which GPU.
  gpuId: string
  gpuCount: number
  note?: string
}

// KV bytes/token: cross-referenced against MLCommons KV cache benchmark v3
// (mlcommons/storage/kv_cache_benchmark/config.yaml:225-357 — Jan 2026).
// GQA formula:  2 × num_layers × kv_heads × head_dim × dtype_bytes
// MLA formula:  num_layers × (kv_lora_rank + qk_rope_head_dim) × dtype_bytes
// Authoritative values from MLCommons:
//   Llama 3.1 70B          327,680 B  ≈ 320 KiB
//   Llama 3.1 405B       1,048,576 B  = 1024 KiB
//   Llama 3.1 8B / Mistral 131,072 B  = 128 KiB
//   Qwen3-32B              262,144 B  = 256 KiB
//   DeepSeek-V3 (MLA)       70,272 B  ≈ 68 KiB
//   GPT-OSS 120B            73,728 B  = 72 KiB  (was wrong in earlier preset)
//   GPT-OSS 20B             49,152 B  = 48 KiB
const MODEL_PRESETS: ModelPreset[] = [
  {
    id: "llama70b",
    label: "Llama 3.3 70B FP8",
    attention: "GQA",
    totalB: 70,
    activeB: 70,
    kvBytesPerToken: 320 * 1024,
    prefillTps: 7000,
    decodeTps: 1800,
    gpuId: "h200",
    gpuCount: 1,
    note: "InferenceX reference build: FP8 weights, FP8 KV optional",
  },
  {
    id: "llama8b",
    label: "Llama 3.1 8B",
    attention: "GQA",
    totalB: 8,
    activeB: 8,
    kvBytesPerToken: 128 * 1024,
    prefillTps: 30000,
    decodeTps: 6000,
    gpuId: "h100",
    gpuCount: 1,
  },
  {
    id: "llama405b",
    label: "Llama 3.1 405B",
    attention: "GQA",
    totalB: 405,
    activeB: 405,
    kvBytesPerToken: 1024 * 1024,
    prefillTps: 2500,
    decodeTps: 600,
    gpuId: "h200",
    gpuCount: 8,
  },
  {
    id: "dsr1",
    label: "DeepSeek-R1-0528",
    attention: "MLA",
    totalB: 671,
    activeB: 37,
    kvBytesPerToken: 70 * 1024,
    prefillTps: 9500,
    decodeTps: 2600,
    gpuId: "h200",
    gpuCount: 8,
    note: "Reasoning model; long output sequences dominate decode cost",
  },
  {
    id: "dsv3",
    label: "DeepSeek-V3 671B",
    attention: "MLA",
    totalB: 671,
    activeB: 37,
    kvBytesPerToken: 70 * 1024,
    prefillTps: 9000,
    decodeTps: 2500,
    gpuId: "h200",
    gpuCount: 8,
  },
  {
    id: "dsv32",
    label: "DeepSeek-V3.2 (MLA+DSA)",
    attention: "MLA+DSA",
    totalB: 671,
    activeB: 37,
    kvBytesPerToken: 70 * 1024,
    prefillTps: 12000,
    decodeTps: 3500,
    gpuId: "h200",
    gpuCount: 8,
    note: "DeepSeek sparse attention ~2-3× effective KV bandwidth reduction",
  },
  {
    id: "dsv4",
    label: "DeepSeek-V4 Pro",
    attention: "MLA",
    totalB: 750,
    activeB: 42,
    kvBytesPerToken: 70 * 1024,
    prefillTps: 11000,
    decodeTps: 3200,
    gpuId: "b200",
    gpuCount: 8,
    note: "Tracked in InferenceX as dsv4; B200-class reference cluster",
  },
  {
    id: "kimik26",
    label: "Kimi K2.6 1T",
    attention: "MLA",
    totalB: 1040,
    activeB: 32,
    kvBytesPerToken: 70 * 1024,
    prefillTps: 8000,
    decodeTps: 2200,
    gpuId: "h200",
    gpuCount: 8,
    note: "384 routed experts, MLA borrowed from DeepSeek",
  },
  {
    id: "qwen35",
    label: "Qwen 3.5 397B-A17B",
    attention: "GQA",
    totalB: 397,
    activeB: 17,
    kvBytesPerToken: 256 * 1024,
    prefillTps: 9000,
    decodeTps: 2800,
    gpuId: "h200",
    gpuCount: 8,
  },
  {
    id: "glm5",
    label: "GLM-5 355B",
    attention: "GQA",
    totalB: 355,
    activeB: 32,
    kvBytesPerToken: 368 * 1024,
    prefillTps: 7000,
    decodeTps: 1800,
    gpuId: "h200",
    gpuCount: 8,
  },
  {
    id: "glm51",
    label: "GLM-5.1 ~400B",
    attention: "GQA",
    totalB: 400,
    activeB: 35,
    kvBytesPerToken: 368 * 1024,
    prefillTps: 7500,
    decodeTps: 2000,
    gpuId: "h200",
    gpuCount: 8,
  },
  {
    id: "gptoss120b",
    label: "GPT-OSS-120B",
    attention: "GQA",
    totalB: 120,
    activeB: 120,
    kvBytesPerToken: 72 * 1024,
    prefillTps: 8500,
    decodeTps: 2400,
    gpuId: "h200",
    gpuCount: 4,
    note: "KV from MLCommons: 73,728 B/tok (small KV per layer)",
  },
  {
    id: "gptoss20b",
    label: "GPT-OSS-20B",
    attention: "GQA",
    totalB: 20,
    activeB: 20,
    kvBytesPerToken: 48 * 1024,
    prefillTps: 22000,
    decodeTps: 5500,
    gpuId: "h100",
    gpuCount: 1,
  },
  {
    id: "qwen3-32b",
    label: "Qwen3-32B",
    attention: "GQA",
    totalB: 32,
    activeB: 32,
    kvBytesPerToken: 256 * 1024,
    prefillTps: 14000,
    decodeTps: 3500,
    gpuId: "h200",
    gpuCount: 1,
  },
]

// ----- Storage tiers -----
// $/GB-hr amortized (hardware + power), and read bandwidth for the load path.
const STORAGE_PRESETS = [
  { id: "local-nvme", label: "Local Gen5 NVMe", bwGBs: 14, costGBHr: 0.000005 },
  { id: "nvme-of", label: "NVMe-oF (RDMA)", bwGBs: 10, costGBHr: 0.000012 },
  { id: "shared-flash", label: "Shared all-flash array", bwGBs: 6, costGBHr: 0.00003 },
  { id: "object-store", label: "Object store (S3)", bwGBs: 1, costGBHr: 0.000032 },
]

const fmtUsd = (n: number, frac = 2) =>
  n.toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: frac,
    maximumFractionDigits: frac,
  })

const fmtUsdSmart = (n: number) =>
  n >= 100 ? fmtUsd(n, 0) : n >= 1 ? fmtUsd(n, 2) : fmtUsd(n, 3)

function computeCost(args: {
  model: ModelPreset
  clusterCostPerHr: number
  inputTokens: number
  outputTokens: number
  hitRate: number
  nvmeBwGBs: number
  storageCostGBHr: number
  cacheRetainHours: number
}) {
  const {
    model,
    clusterCostPerHr,
    inputTokens,
    outputTokens,
    hitRate,
    nvmeBwGBs,
    storageCostGBHr,
    cacheRetainHours,
  } = args

  const gpuCostPerSec = clusterCostPerHr / 3600

  // RECOMPUTE COST (the baseline we compare against).
  // Per user instruction: baseline = $/GPU-hr × prefill_seconds. Decode is
  // unchanged regardless of cache hit, so it's excluded from the headline
  // comparison (it's the same on both sides).
  const recomputeSec = inputTokens / model.prefillTps
  const recomputeCost = recomputeSec * gpuCostPerSec

  // CACHE HIT PATH: load cached prefix from NVMe + prefill the cold portion +
  // amortized storage cost.
  const cachedTokens = inputTokens * hitRate
  const recomputeTokensOnHit = inputTokens - cachedTokens
  const cachedBytes = cachedTokens * model.kvBytesPerToken
  const loadSec = cachedBytes / (nvmeBwGBs * 1024 * 1024 * 1024)
  const cachePrefillSec = recomputeTokensOnHit / model.prefillTps
  const cacheGpuSec = cachePrefillSec + loadSec
  const cacheGpuCost = cacheGpuSec * gpuCostPerSec

  // Storage cost amortized over expected reuses per stored prefix.
  const storageGB = (inputTokens * model.kvBytesPerToken) / (1024 ** 3)
  const reusesPerPrefix = Math.max(1, hitRate * 20)
  const storageCost =
    (storageGB * storageCostGBHr * cacheRetainHours) / reusesPerPrefix
  const cacheTotalCost = cacheGpuCost + storageCost

  // Express headline numbers as $/M input tokens — this is where the cache
  // benefit shows up cleanly (decode $/M output is unchanged).
  const recomputePerMInput = (recomputeCost / inputTokens) * 1_000_000
  const cachedPerMInput = (cacheTotalCost / inputTokens) * 1_000_000

  // Decode cost (informational, unchanged in both paths) — for $/M output.
  const decodeSec = outputTokens / model.decodeTps
  const decodeCost = decodeSec * gpuCostPerSec
  const baselinePerMOutput =
    ((recomputeCost + decodeCost) / outputTokens) * 1_000_000
  const cachedPerMOutput =
    ((cacheTotalCost + decodeCost) / outputTokens) * 1_000_000

  // Latency: time to first token (TTFT) — prefill + (load if cache hit).
  const recomputeTtftMs = recomputeSec * 1000
  const cacheTtftMs = (cachePrefillSec + loadSec) * 1000

  return {
    recomputeCost,
    cacheGpuCost,
    storageCost,
    cacheTotalCost,
    recomputeSec,
    cacheGpuSec,
    loadSec,
    cachePrefillSec,
    decodeSec,
    decodeCost,
    recomputeTtftMs,
    cacheTtftMs,
    recomputePerMInput,
    cachedPerMInput,
    baselinePerMOutput,
    cachedPerMOutput,
    savingsPct: 1 - cacheTotalCost / recomputeCost,
    cachedBytes,
  }
}

const chartConfig = {
  recompute: { label: "Recompute (baseline)", color: "var(--chart-3)" },
  cached: { label: "Cache hit", color: "var(--chart-1)" },
  prefill: { label: "Prefill GPU", color: "var(--chart-1)" },
  load: { label: "NVMe load", color: "var(--chart-2)" },
  storage: { label: "Storage", color: "var(--chart-4)" },
} satisfies ChartConfig

export function TCOModel() {
  const [modelId, setModelId] = React.useState(MODEL_PRESETS[3].id) // DeepSeek-R1 by default
  const [storageId, setStorageId] = React.useState(STORAGE_PRESETS[0].id)
  const [fabric, setFabric] = React.useState<Fabric>("ib")
  const [inputTokens, setInputTokens] = React.useState(32_000)
  const [outputTokens, setOutputTokens] = React.useState(500)
  const [hitRate, setHitRate] = React.useState(0.6)
  const [retainHours, setRetainHours] = React.useState(4)

  const model = MODEL_PRESETS.find((m) => m.id === modelId) ?? MODEL_PRESETS[0]
  const gpu = GPUS.find((g) => g.id === model.gpuId) ?? GPUS[0]
  const storage =
    STORAGE_PRESETS.find((s) => s.id === storageId) ?? STORAGE_PRESETS[0]

  const perGpuCostPerHr = gpuCost(gpu, fabric)
  const clusterCostPerHr = perGpuCostPerHr * model.gpuCount
  const clusterKw = (gpu.tdpW / 1000) * model.gpuCount

  const result = computeCost({
    model,
    clusterCostPerHr,
    inputTokens,
    outputTokens,
    hitRate,
    nvmeBwGBs: storage.bwGBs,
    storageCostGBHr: storage.costGBHr,
    cacheRetainHours: retainHours,
  })

  const recomputePer1M = result.recomputePerMInput
  const cachedPer1M = result.cachedPerMInput
  const savingsPer1M = recomputePer1M - cachedPer1M

  // Hit-rate sweep is over $/M input tokens — the clean comparison since
  // decode cost is unchanged in both paths.
  const hitRateSweep = React.useMemo(() => {
    const points = []
    for (let h = 0; h <= 100; h += 5) {
      const r = computeCost({
        model,
        clusterCostPerHr,
        inputTokens,
        outputTokens,
        hitRate: h / 100,
        nvmeBwGBs: storage.bwGBs,
        storageCostGBHr: storage.costGBHr,
        cacheRetainHours: retainHours,
      })
      points.push({
        hitRate: h,
        recompute: +r.recomputePerMInput.toFixed(2),
        cached: +r.cachedPerMInput.toFixed(2),
      })
    }
    return points
  }, [
    model,
    clusterCostPerHr,
    storage,
    inputTokens,
    outputTokens,
    retainHours,
  ])

  // Breakdown per 1M INPUT tokens (apples-to-apples: prefill / load / storage
  // only — decode is unchanged in both paths and not shown).
  const breakdownScale = 1_000_000 / inputTokens
  const gpuCostPerSec = clusterCostPerHr / 3600
  const breakdown = [
    {
      tier: "Recompute",
      prefill: +(result.recomputeCost * breakdownScale).toFixed(2),
      load: 0,
      storage: 0,
    },
    {
      tier: "Cache hit",
      prefill: +(
        result.cachePrefillSec *
        gpuCostPerSec *
        breakdownScale
      ).toFixed(2),
      load: +(result.loadSec * gpuCostPerSec * breakdownScale).toFixed(2),
      storage: +(result.storageCost * breakdownScale).toFixed(2),
    },
  ]

  return (
    <div className="flex flex-col gap-6">
      <Card>
        <CardHeader>
          <CardTitle>KV Cache TCO Model</CardTitle>
          <CardDescription>
            Recompute cost (
            <code className="rounded bg-muted px-1 py-0.5 text-xs">
              $/GPU-hr × prefill_seconds
            </code>
            ) is the baseline. Cache-hit path swaps GPU prefill for NVMe load +
            residual prefill. GPU $/hr from{" "}
            <span className="font-medium text-foreground">
              SemiAnalysis Neocloud Giant TCO
            </span>{" "}
            (capital cost per unit per hour); KV
            bytes/token cross-checked against MLCommons KV cache benchmark v3.
            Numbers are op-points — swap in your own measured{" "}
            <code className="rounded bg-muted px-1 py-0.5 text-xs">
              tput_per_gpu
            </code>{" "}
            for production planning.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <Label htmlFor="model-select">Model</Label>
              <Select value={modelId} onValueChange={setModelId}>
                <SelectTrigger id="model-select">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectGroup>
                    {MODEL_PRESETS.map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
              <div className="flex flex-col gap-1 text-xs text-muted-foreground">
                <div className="flex flex-wrap items-center gap-1.5">
                  <Badge variant="outline" className="text-[10px] font-mono">
                    {model.attention}
                  </Badge>
                  <span>
                    {model.activeB === model.totalB
                      ? `${model.totalB}B dense`
                      : `${model.activeB}B active / ${model.totalB}B total`}
                  </span>
                  <span>·</span>
                  <span>
                    {model.gpuCount}× {gpu.label}
                  </span>
                </div>
                <div>
                  {(model.kvBytesPerToken / 1024).toFixed(0)} KiB/token KV ·{" "}
                  {model.prefillTps.toLocaleString()} prefill tok/s ·{" "}
                  {model.decodeTps.toLocaleString()} decode tok/s
                </div>
                {model.note && <div className="italic">{model.note}</div>}
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <Label>Network fabric</Label>
              <ToggleGroup
                type="single"
                value={fabric}
                onValueChange={(v) => v && setFabric(v as Fabric)}
                variant="outline"
                className="w-fit"
                disabled={!gpu.costSpectrum}
              >
                <ToggleGroupItem value="ib">InfiniBand</ToggleGroupItem>
                <ToggleGroupItem value="spectrum" disabled={!gpu.costSpectrum}>
                  Spectrum-X
                </ToggleGroupItem>
              </ToggleGroup>
              <div className="flex flex-col gap-0.5 text-xs text-muted-foreground">
                <div>
                  {fmtUsd(perGpuCostPerHr, 3)}/GPU-hr · cluster ={" "}
                  <span className="font-medium text-foreground">
                    {fmtUsd(clusterCostPerHr)}/hr
                  </span>
                </div>
                <div>
                  {clusterKw.toFixed(1)} kW · TDP {gpu.tdpW} W/GPU
                  {gpu.rackScale ? " · rack-scale (NVL72)" : ""}
                </div>
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <Label htmlFor="storage-select">Storage tier</Label>
              <Select value={storageId} onValueChange={setStorageId}>
                <SelectTrigger id="storage-select">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectGroup>
                    {STORAGE_PRESETS.map((s) => (
                      <SelectItem key={s.id} value={s.id}>
                        {s.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
              <div className="text-xs text-muted-foreground">
                {storage.bwGBs} GB/s read · ${storage.costGBHr.toFixed(6)}/GB-hr
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Cache retention (hours)</Label>
                <Badge variant="secondary">{retainHours}h</Badge>
              </div>
              <Slider
                value={[retainHours]}
                onValueChange={(v) => setRetainHours(v[0])}
                min={1}
                max={168}
                step={1}
              />
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Input tokens (prompt + history)</Label>
                <Badge variant="secondary">
                  {inputTokens.toLocaleString()}
                </Badge>
              </div>
              <Slider
                value={[inputTokens]}
                onValueChange={(v) => setInputTokens(v[0])}
                min={1000}
                max={256_000}
                step={1000}
              />
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Output tokens</Label>
                <Badge variant="secondary">
                  {outputTokens.toLocaleString()}
                </Badge>
              </div>
              <Slider
                value={[outputTokens]}
                onValueChange={(v) => setOutputTokens(v[0])}
                min={50}
                max={8000}
                step={50}
              />
            </div>

            <div className="flex flex-col gap-2 md:col-span-2">
              <div className="flex items-center justify-between">
                <Label>KV cache hit rate</Label>
                <Badge variant="secondary">
                  {(hitRate * 100).toFixed(0)}%
                </Badge>
              </div>
              <Slider
                value={[hitRate * 100]}
                onValueChange={(v) => setHitRate(v[0] / 100)}
                min={0}
                max={100}
                step={1}
              />
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <DollarSignIcon className="size-3.5" />
              Recompute · $/1M input tokens
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtUsdSmart(recomputePer1M)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Baseline: $/GPU-hr × prefill_seconds. Decode excluded (unchanged
            in both paths).
          </CardContent>
        </Card>

        <Card className="border-primary/40">
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <DollarSignIcon className="size-3.5" />
              Cache hit · $/1M input tokens
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums text-primary">
              {fmtUsdSmart(cachedPer1M)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            NVMe load + residual prefill on cold portion + amortized storage.
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <TrendingDownIcon className="size-3.5" />
              Savings vs recompute
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtUsdSmart(savingsPer1M)}{" "}
              <span className="text-sm font-normal text-muted-foreground">
                ({(result.savingsPct * 100).toFixed(1)}%)
              </span>
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Per 1M input tokens at {(hitRate * 100).toFixed(0)}% hit rate.
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <ZapIcon className="size-3.5" />
              TTFT (recompute → cached)
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {result.recomputeTtftMs.toFixed(0)} →{" "}
              <span className="text-primary">
                {result.cacheTtftMs.toFixed(0)} ms
              </span>
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {(
              result.recomputeTtftMs / Math.max(1, result.cacheTtftMs)
            ).toFixed(1)}
            × faster to first token on cache hit.
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardDescription className="flex items-center gap-1.5">
            <ServerIcon className="size-3.5" />
            Reference cluster
          </CardDescription>
          <CardTitle className="font-mono text-base">
            {model.gpuCount}× {gpu.label} · {fmtUsd(clusterCostPerHr)}/hr ·{" "}
            {clusterKw.toFixed(1)} kW
          </CardTitle>
        </CardHeader>
        <CardContent className="text-xs text-muted-foreground">
          $/GPU-hr is the{" "}
          <span className="font-medium text-foreground">
            capital cost per unit per hour
          </span>{" "}
          from SemiAnalysis Neocloud Giant TCO (
          <a
            href="https://semianalysis.com/ai-cloud-tco-model/"
            target="_blank"
            rel="noopener"
            className="text-primary underline underline-offset-2"
          >
            semianalysis.com/ai-cloud-tco-model
          </a>
          ) — cluster capex amortized over 6 years at WACC 10.25% (20% equity
          downpayment, 7% debt cost, 20% equity cost). Includes server +
          backend fabric + storage + service capex; excludes power, networking
          opex, and tenant gross margin.
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              $/1M input tokens vs cache hit rate
            </CardTitle>
            <CardDescription>
              Recompute baseline is flat at $/GPU-hr × prefill_seconds.
              Crossover happens once NVMe load + residual prefill beat full
              recompute.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              config={chartConfig}
              className="aspect-auto h-[280px] w-full"
            >
              <LineChart data={hitRateSweep}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="hitRate"
                  tickFormatter={(v) => `${v}%`}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                />
                <YAxis
                  tickFormatter={(v) => `$${v}`}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                />
                <ChartTooltip
                  content={
                    <ChartTooltipContent
                      labelFormatter={(v) => `Hit rate ${v}%`}
                      formatter={(value, name) => [
                        ` ${fmtUsdSmart(value as number)}`,
                        ` ${chartConfig[name as keyof typeof chartConfig]?.label ?? name}`,
                      ]}
                    />
                  }
                />
                <Line
                  type="monotone"
                  dataKey="recompute"
                  stroke="var(--color-recompute)"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="cached"
                  stroke="var(--color-cached)"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ChartContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Cost breakdown</CardTitle>
            <CardDescription>
              Per 1M input tokens, decomposed by tier (decode excluded — same
              in both paths).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              config={chartConfig}
              className="aspect-auto h-[280px] w-full"
            >
              <AreaChart
                data={breakdown}
                stackOffset="none"
                layout="vertical"
                margin={{ left: 16 }}
              >
                <CartesianGrid horizontal={false} />
                <XAxis
                  type="number"
                  tickFormatter={(v) => `$${v}`}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  dataKey="tier"
                  type="category"
                  tickLine={false}
                  axisLine={false}
                  width={80}
                />
                <ChartTooltip
                  content={
                    <ChartTooltipContent
                      formatter={(value, name) => [
                        ` ${fmtUsdSmart(value as number)}`,
                        ` ${chartConfig[name as keyof typeof chartConfig]?.label ?? name}`,
                      ]}
                    />
                  }
                />
                <Area
                  type="step"
                  dataKey="prefill"
                  stackId="1"
                  stroke="var(--color-prefill)"
                  fill="var(--color-prefill)"
                />
                <Area
                  type="step"
                  dataKey="load"
                  stackId="1"
                  stroke="var(--color-load)"
                  fill="var(--color-load)"
                />
                <Area
                  type="step"
                  dataKey="storage"
                  stackId="1"
                  stroke="var(--color-storage)"
                  fill="var(--color-storage)"
                />
              </AreaChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Methodology &amp; sources</CardTitle>
        </CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          <ul className="list-disc space-y-1.5 pl-6">
            <li>
              <span className="font-medium text-foreground">
                Baseline = recompute
              </span>{" "}
              ={" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                $/cluster-hr × (input_tokens ÷ prefill_tps) ÷ 3600
              </code>
              . This is the pure cost of prefilling the full context on every
              request, with no cache reuse. Decode cost is unchanged regardless
              of cache state, so it&apos;s excluded from the headline
              comparison (shown only as $/M output for context).
            </li>
            <li>
              <span className="font-medium text-foreground">
                Cache hit cost
              </span>{" "}
              ={" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                load_seconds + residual_prefill_seconds
              </code>{" "}
              priced at $/cluster-hr, plus amortized storage. Load_seconds =
              cached_bytes ÷ storage_BW.
            </li>
            <li>
              <span className="font-medium text-foreground">
                $/M tokens formula
              </span>{" "}
              follows InferenceX (
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                useThroughputData.ts:35
              </code>
              ): $/M tokens = $/cluster-hr ÷ (tput × 3600 / 1e6).
            </li>
            <li>
              <span className="font-medium text-foreground">GPU $/hr</span>{" "}
              comes from the{" "}
              <a
                href="https://semianalysis.com/ai-cloud-tco-model/"
                target="_blank"
                rel="noopener"
                className="text-primary underline underline-offset-2"
              >
                SemiAnalysis AI Cloud TCO model
              </a>{" "}
              (Neocloud Giant customer profile, &quot;Capital Cost per Unit,
              per Hour&quot;). Covers H100/H200/B200/B300/GB200 NVL72/GB300
              NVL72/VR NVL72 plus AMD MI300X/MI325X/MI4XX/MI5XX. Two fabric
              variants for rack-scale: InfiniBand vs Spectrum-X.
            </li>
            <li>
              <span className="font-medium text-foreground">Cluster kW</span>{" "}
              shown is GPU TDP × count — does not include datacenter overhead
              (PUE) since the capital cost line is capex-only,
              excluding power opex.
            </li>
            <li>
              <span className="font-medium text-foreground">Prefill/decode TPS</span>{" "}
              are op-point estimates. InferenceX itself doesn&apos;t publish
              constants — it measures{" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                input_tput_per_gpu
              </code>{" "}
              /{" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                output_tput_per_gpu
              </code>{" "}
              from real benchmark runs and Pareto-fronts them across
              concurrency. Pull live data from{" "}
              <a
                href="https://inferencex.semianalysis.com/"
                target="_blank"
                rel="noopener"
                className="text-primary underline underline-offset-2"
              >
                inferencex.semianalysis.com
              </a>{" "}
              for production planning.
            </li>
            <li>
              <span className="font-medium text-foreground">KV bytes/token</span>{" "}
              cross-checked against MLCommons KV cache benchmark v3 (
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                mlcommons/storage/kv_cache_benchmark/config.yaml
              </code>
              ). GQA: 2 × layers × kv_heads × head_dim × bytes_per_elem. MLA
              (DeepSeek-V3/V3.2/V4, Kimi K2): (kv_lora_rank +
              qk_rope_head_dim) × bytes × layers ≈ 70 KiB/token — ~5× smaller
              than Llama 70B GQA. See arXiv:2412.19437.
            </li>
            <li>
              <span className="font-medium text-foreground">Caveat</span>: for
              disaggregated serving (Dynamo, MoRI) InferenceX&apos;s reported
              costs are per-decode-GPU or per-prefill-GPU, not aggregated —
              don&apos;t directly compare to this $/M token figure.
            </li>
          </ul>
        </CardContent>
      </Card>
    </div>
  )
}
