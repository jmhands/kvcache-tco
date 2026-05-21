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
  HardDriveIcon,
  UsersIcon,
  GaugeIcon,
  ClockIcon,
  ZapIcon,
} from "lucide-react"

type Attention = "GQA" | "MLA" | "MLA+DSA"

type ModelGeo = {
  id: string
  label: string
  attention: Attention
  kvBytesPerToken: number
  decodeTpsPerUser: number
}

// KV bytes/token: GQA = 2 × layers × kv_heads × head_dim × bytes.
// MLA (DeepSeek-V3/V3.2/V4, Kimi K2) = (kv_lora_rank 512 + qk_rope 64) × 2 ×
// 61 layers ≈ 70 KiB. Per-user decode TPS reflects batched serving on the
// target cluster (cluster decode tput ÷ concurrency).
const MODELS: ModelGeo[] = [
  {
    id: "llama70b",
    label: "Llama 3.3 70B FP8 · GQA · 320 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 320 * 1024,
    decodeTpsPerUser: 40,
  },
  {
    id: "llama70b-fp8kv",
    label: "Llama 3.3 70B · FP8 KV · 160 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 160 * 1024,
    decodeTpsPerUser: 40,
  },
  {
    id: "llama8b",
    label: "Llama 3.1 8B · GQA · 128 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 128 * 1024,
    decodeTpsPerUser: 100,
  },
  {
    id: "llama405b",
    label: "Llama 3.1 405B · GQA · 1024 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 1024 * 1024,
    decodeTpsPerUser: 20,
  },
  {
    id: "deepseek-v3",
    label: "DeepSeek-V3 671B · MLA · 70 KiB/tok",
    attention: "MLA",
    kvBytesPerToken: 70 * 1024,
    decodeTpsPerUser: 50,
  },
  {
    id: "deepseek-v32",
    label: "DeepSeek-V3.2 · MLA+DSA · 70 KiB/tok",
    attention: "MLA+DSA",
    kvBytesPerToken: 70 * 1024,
    decodeTpsPerUser: 70,
  },
  {
    id: "deepseek-v4",
    label: "DeepSeek-V4 Pro · MLA · 70 KiB/tok",
    attention: "MLA",
    kvBytesPerToken: 70 * 1024,
    decodeTpsPerUser: 60,
  },
  {
    id: "kimi-k2",
    label: "Kimi K2.6 1T · MLA · 70 KiB/tok",
    attention: "MLA",
    kvBytesPerToken: 70 * 1024,
    decodeTpsPerUser: 45,
  },
  {
    id: "qwen35",
    label: "Qwen 3.5 397B-A17B · GQA · 256 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 256 * 1024,
    decodeTpsPerUser: 55,
  },
  {
    id: "glm-5",
    label: "GLM-5 355B · GQA · 368 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 368 * 1024,
    decodeTpsPerUser: 35,
  },
  {
    id: "glm-51",
    label: "GLM-5.1 ~400B · GQA · 368 KiB/tok",
    attention: "GQA",
    kvBytesPerToken: 368 * 1024,
    decodeTpsPerUser: 35,
  },
]

const fmtBytes = (b: number) => {
  if (b > 1e12) return `${(b / 1e12).toFixed(2)} TB`
  if (b > 1e9) return `${(b / 1e9).toFixed(2)} GB`
  if (b > 1e6) return `${(b / 1e6).toFixed(2)} MB`
  return `${(b / 1e3).toFixed(2)} KB`
}

const fmtGBs = (g: number) =>
  g >= 1000 ? `${(g / 1000).toFixed(2)} TB/s` : `${g.toFixed(2)} GB/s`

const fmtMs = (ms: number) => {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`
  if (ms >= 1) return `${ms.toFixed(1)} ms`
  if (ms >= 0.001) return `${(ms * 1000).toFixed(0)} µs`
  return `${(ms * 1000).toFixed(2)} µs`
}

// MLCommons KV cache benchmark v3 thresholds and assumptions
// (mlcommons/storage/kv_cache_benchmark, Jan 2026).
const MLCOMMONS = {
  // Pass/fail latency thresholds (cache.py:836-926).
  readP95Ms: 200,
  writeP95Ms: 500,
  // Saturation triggers (config.yaml:205-209).
  readSaturationMs: 100,
  writeSaturationMs: 50,
  // Decode read batching (config.yaml:190): each decode batch loads the
  // updated KV block. num_batched_reads = ceil(generate_tokens / 32).
  decodeBatchTokens: 32,
  // QoS mix from the random-mix sampler (config.yaml:106-107).
  qosMix: { interactive: 0.15, responsive: 0.35, batch: 0.5 },
}

function compute({
  model,
  users,
  inputTokens,
  outputTokens,
  hitRate,
  thinkSec,
  ttftBudgetMs,
}: {
  model: ModelGeo
  users: number
  inputTokens: number
  outputTokens: number
  hitRate: number
  thinkSec: number
  ttftBudgetMs: number
}) {
  // Per-request KV block sizes. MLCommons treats the entire per-request KV
  // (all layers × all heads × sequence) as a SINGLE block read, not paged.
  // An 8K Llama-70B context is ONE ~2.5 GiB read, not many small ones.
  const cachedBlockBytes = inputTokens * hitRate * model.kvBytesPerToken
  const writeBlockBytes = inputTokens * (1 - hitRate) * model.kvBytesPerToken

  // Decode-side read amplification (config.yaml:190; benchmark.py:611):
  // each batch of 32 generated tokens triggers another block read of the
  // updated KV. Effective reads per request = 1 (prefill prefix) + decode batches.
  const decodeReads = Math.ceil(outputTokens / MLCOMMONS.decodeBatchTokens)
  const totalReadsPerRequest = 1 + decodeReads

  // Bytes per request (read side): one full-prefix read on cache hit + decode
  // batched reads. Each decode read is the *growing* KV — approximate the
  // average size as (input + output/2) × kvBytesPerToken on hit rate share.
  const decodeReadBytes =
    decodeReads *
    (inputTokens + outputTokens / 2) *
    model.kvBytesPerToken *
    hitRate
  const totalReadBytesPerRequest = cachedBlockBytes + decodeReadBytes

  const decodeSec = outputTokens / model.decodeTpsPerUser
  const sessionSec = decodeSec + thinkSec
  const ttftSec = ttftBudgetMs / 1000

  // Aggregate read BW required = (users × bytes_per_request) ÷ session_sec.
  const avgReadGBs =
    (users * totalReadBytesPerRequest) / (sessionSec * 1024 ** 3)
  const avgWriteGBs = (users * writeBlockBytes) / (sessionSec * 1024 ** 3)
  const avgTotalGBs = avgReadGBs + avgWriteGBs

  // Peak burst BW: 10% of users overlap a TTFT load window — the failure
  // mode that sizes capacity.
  const peakReadGBs = (users * 0.1 * cachedBlockBytes) / (ttftSec * 1024 ** 3)

  // Per-stream BW needed to deliver one full prefix block within TTFT.
  const perRequestBwGBs = cachedBlockBytes / ttftSec / 1024 ** 3

  // Block-load latency at a reference NVMe BW (14 GB/s Gen5). This is the
  // METRIC THAT MATTERS per MLCommons — "200 MiB block ÷ 1 GiB/s NVMe =
  // ~200 ms" (benchmark.py:1505). Not page-based.
  const refNvmeBwGBs = 14
  const blockLoadLatencyMs =
    (cachedBlockBytes / (refNvmeBwGBs * 1024 ** 3)) * 1000

  // P95 vs MLCommons thresholds.
  const meetsReadP95 = blockLoadLatencyMs <= MLCOMMONS.readP95Ms
  const meetsReadSaturation = blockLoadLatencyMs <= MLCOMMONS.readSaturationMs

  return {
    cachedBlockBytes,
    writeBlockBytes,
    totalReadsPerRequest,
    decodeReads,
    sessionSec,
    avgReadGBs,
    avgWriteGBs,
    avgTotalGBs,
    peakReadGBs,
    perRequestBwGBs,
    blockLoadLatencyMs,
    meetsReadP95,
    meetsReadSaturation,
  }
}

const chartConfig = {
  read: { label: "Cache read", color: "var(--chart-1)" },
  write: { label: "Cache write", color: "var(--chart-2)" },
  peak: { label: "Peak burst", color: "var(--chart-3)" },
  bw: { label: "BW required", color: "var(--chart-1)" },
} satisfies ChartConfig

export function StorageModel() {
  const [modelId, setModelId] = React.useState(MODELS[0].id)
  const [users, setUsers] = React.useState(500)
  const [inputTokens, setInputTokens] = React.useState(32_000)
  const [outputTokens, setOutputTokens] = React.useState(500)
  const [hitRate, setHitRate] = React.useState(0.6)
  const [thinkSec, setThinkSec] = React.useState(20)
  const [ttftBudgetMs, setTtftBudgetMs] = React.useState(500)

  const model = MODELS.find((m) => m.id === modelId) ?? MODELS[0]

  const result = compute({
    model,
    users,
    inputTokens,
    outputTokens,
    hitRate,
    thinkSec,
    ttftBudgetMs,
  })

  const sweepUsers = React.useMemo(() => {
    const points = []
    const max = Math.max(users * 2, 2000)
    const step = Math.max(50, Math.floor(max / 40))
    for (let u = 0; u <= max; u += step) {
      const r = compute({
        model,
        users: u,
        inputTokens,
        outputTokens,
        hitRate,
        thinkSec,
        ttftBudgetMs,
      })
      points.push({
        users: u,
        read: +r.avgReadGBs.toFixed(2),
        write: +r.avgWriteGBs.toFixed(2),
        peak: +r.peakReadGBs.toFixed(2),
      })
    }
    return points
  }, [model, users, inputTokens, outputTokens, hitRate, thinkSec, ttftBudgetMs])

  const sweepSeq = React.useMemo(() => {
    const points = []
    const lengths = [4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000]
    for (const len of lengths) {
      const r = compute({
        model,
        users,
        inputTokens: len,
        outputTokens,
        hitRate,
        thinkSec,
        ttftBudgetMs,
      })
      points.push({
        len: `${len / 1000}K`,
        bw: +r.avgTotalGBs.toFixed(2),
      })
    }
    return points
  }, [model, users, outputTokens, hitRate, thinkSec, ttftBudgetMs])

  return (
    <div className="flex flex-col gap-6">
      <Card>
        <CardHeader>
          <CardTitle>Storage Performance Requirements</CardTitle>
          <CardDescription>
            For the chosen workload, compute the aggregate bandwidth and
            per-access latency the storage tier must sustain to keep KV cache
            loads off the critical path. Drive selection is out of scope —
            just the required envelope.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
            <div className="flex flex-col gap-2">
              <Label htmlFor="storage-model">Model · KV geometry</Label>
              <Select value={modelId} onValueChange={setModelId}>
                <SelectTrigger id="storage-model">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectGroup>
                    {MODELS.map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
              <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                <Badge variant="outline" className="text-[10px] font-mono">
                  {model.attention}
                </Badge>
                <span>
                  {(model.kvBytesPerToken / 1024).toFixed(0)} KiB/token ·{" "}
                  {model.decodeTpsPerUser} decode tok/s/user
                </span>
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Concurrent users</Label>
                <Badge variant="secondary">{users.toLocaleString()}</Badge>
              </div>
              <Slider
                value={[users]}
                onValueChange={(v) => setUsers(v[0])}
                min={1}
                max={10_000}
                step={1}
              />
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>TTFT budget</Label>
                <Badge variant="secondary">{ttftBudgetMs} ms</Badge>
              </div>
              <Slider
                value={[ttftBudgetMs]}
                onValueChange={(v) => setTtftBudgetMs(v[0])}
                min={100}
                max={5000}
                step={50}
              />
              <div className="text-xs text-muted-foreground">
                Total time available for KV load on cache hit
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Input tokens</Label>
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

            <div className="flex flex-col gap-2">
              <div className="flex items-center justify-between">
                <Label>Cache hit rate (read share)</Label>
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

            <div className="flex flex-col gap-2 md:col-span-2 lg:col-span-1">
              <div className="flex items-center justify-between">
                <Label>User think time between turns</Label>
                <Badge variant="secondary">{thinkSec}s</Badge>
              </div>
              <Slider
                value={[thinkSec]}
                onValueChange={(v) => setThinkSec(v[0])}
                min={0}
                max={120}
                step={1}
              />
              <div className="text-xs text-muted-foreground">
                Session length ≈ {result.sessionSec.toFixed(1)}s (decode +
                think)
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <HardDriveIcon className="size-3.5" />
              KV block per request
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtBytes(result.cachedBlockBytes)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            One single read (not paged) · {fmtBytes(result.writeBlockBytes)}{" "}
            write on miss · {result.totalReadsPerRequest} total reads/request.
          </CardContent>
        </Card>

        <Card className="border-primary/40">
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <GaugeIcon className="size-3.5" />
              Aggregate BW required
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums text-primary">
              {fmtGBs(result.avgTotalGBs)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {fmtGBs(result.avgReadGBs)} read · {fmtGBs(result.avgWriteGBs)}{" "}
            write, sustained. Includes ×{result.decodeReads} decode-batch
            re-reads/request.
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <UsersIcon className="size-3.5" />
              Peak burst BW
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtGBs(result.peakReadGBs)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            10% of users overlap a TTFT-window load.
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <ZapIcon className="size-3.5" />
              Per-stream BW required
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtGBs(result.perRequestBwGBs)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Single user, full block delivered within TTFT.
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Card
          className={
            !result.meetsReadP95
              ? "border-destructive/60"
              : !result.meetsReadSaturation
                ? "border-amber-500/60"
                : "border-primary/40"
          }
        >
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <ClockIcon className="size-3.5" />
              Block-load latency @ Gen5 NVMe (14 GB/s)
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {fmtMs(result.blockLoadLatencyMs)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Block size ÷ device BW (MLCommons methodology, not page-based).
            MLCommons P95 fail-line:{" "}
            <span className="font-medium text-foreground">200 ms read</span> ·
            saturation:{" "}
            <span className="font-medium text-foreground">100 ms</span>.
            {!result.meetsReadP95 ? (
              <>
                {" "}
                <span className="font-medium text-destructive">
                  Exceeds P95 read threshold
                </span>{" "}
                — single-device NVMe insufficient; stripe or move warm tier
                to CXL.
              </>
            ) : !result.meetsReadSaturation ? (
              <>
                {" "}
                <span className="font-medium text-amber-500">
                  Above saturation watermark
                </span>{" "}
                — tail will breach P95 under load.
              </>
            ) : (
              <> Within MLCommons SLA envelope.</>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardDescription className="flex items-center gap-1.5">
              <ClockIcon className="size-3.5" />
              TTFT window vs decode time
            </CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {ttftBudgetMs} ms TTFT ·{" "}
              {fmtMs(result.sessionSec * 1000 - thinkSec * 1000)} decode
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            KV load must finish before token 1; decode happens in HBM, with
            re-reads every {MLCOMMONS.decodeBatchTokens} generated tokens.
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              Bandwidth required vs concurrent users
            </CardTitle>
            <CardDescription>
              Sustained read + write share, plus peak burst.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              config={chartConfig}
              className="aspect-auto h-[300px] w-full"
            >
              <AreaChart data={sweepUsers}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="users"
                  tickFormatter={(v) => `${v.toLocaleString()}`}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                />
                <YAxis
                  tickFormatter={(v) => `${v} GB/s`}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                />
                <ChartTooltip
                  content={
                    <ChartTooltipContent
                      labelFormatter={(v) =>
                        `${(v as number).toLocaleString()} users`
                      }
                      formatter={(value, name) => [
                        ` ${fmtGBs(value as number)}`,
                        ` ${chartConfig[name as keyof typeof chartConfig]?.label ?? name}`,
                      ]}
                    />
                  }
                />
                <Area
                  type="monotone"
                  dataKey="read"
                  stackId="1"
                  stroke="var(--color-read)"
                  fill="var(--color-read)"
                  fillOpacity={0.5}
                />
                <Area
                  type="monotone"
                  dataKey="write"
                  stackId="1"
                  stroke="var(--color-write)"
                  fill="var(--color-write)"
                  fillOpacity={0.5}
                />
                <Line
                  type="monotone"
                  dataKey="peak"
                  stroke="var(--color-peak)"
                  strokeWidth={2}
                  dot={false}
                />
              </AreaChart>
            </ChartContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              Bandwidth required vs input sequence length
            </CardTitle>
            <CardDescription>
              Holding users, output, hit rate, and think time constant.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ChartContainer
              config={chartConfig}
              className="aspect-auto h-[300px] w-full"
            >
              <LineChart data={sweepSeq}>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="len"
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                />
                <YAxis
                  tickFormatter={(v) => `${v}`}
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  label={{
                    value: "GB/s",
                    angle: -90,
                    position: "insideLeft",
                    style: { textAnchor: "middle", fill: "currentColor" },
                  }}
                />
                <ChartTooltip
                  content={
                    <ChartTooltipContent
                      labelFormatter={(v) => `Input ${v} tokens`}
                      formatter={(value) => [
                        ` ${fmtGBs(value as number)}`,
                        " BW required",
                      ]}
                    />
                  }
                />
                <Line
                  type="monotone"
                  dataKey="bw"
                  stroke="var(--color-bw)"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ChartContainer>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Methodology &amp; sources</CardTitle>
          <CardDescription>
            Aligned with MLCommons KV cache benchmark v3 (
            <a
              href="https://github.com/mlcommons/storage/tree/main/kv_cache_benchmark"
              target="_blank"
              rel="noopener"
              className="text-primary underline underline-offset-2"
            >
              mlcommons/storage
            </a>
            , Jan 2026).
          </CardDescription>
        </CardHeader>
        <CardContent className="text-sm text-muted-foreground">
          <ul className="list-disc space-y-1.5 pl-6">
            <li>
              <span className="font-medium text-foreground">
                Block, not page
              </span>{" "}
              — MLCommons treats the entire per-request KV (all layers × all
              heads × sequence) as a single I/O. An 8K Llama-70B context is one
              ~2.5 GiB read. Block-load latency = block ÷ device BW (
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                benchmark.py:1505
              </code>
              ).
            </li>
            <li>
              <span className="font-medium text-foreground">
                P95 SLA thresholds
              </span>{" "}
              from{" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                cache.py:836-926
              </code>
              : read P95 &lt; 200 ms, write P95 &lt; 500 ms, cache hit rate &gt; 30%.
              Saturation watermarks: read P95 &gt; 100 ms / write P95 &gt; 50 ms /
              queue depth &gt; 100 (
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                config.yaml:205-209
              </code>
              ).
            </li>
            <li>
              <span className="font-medium text-foreground">
                Decode read amplification
              </span>{" "}
              = ⌈output_tokens ÷ 32⌉ (
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                config.yaml:190
              </code>
              ). Each decode batch re-reads the updated KV block — storage is
              hit far more than once per request.
            </li>
            <li>
              <span className="font-medium text-foreground">
                Aggregate BW
              </span>{" "}
              = users × bytes_per_request ÷ session_seconds, where
              bytes_per_request includes one prefix load + decode-batch
              re-reads.
            </li>
            <li>
              <span className="font-medium text-foreground">Peak burst</span>{" "}
              assumes 10% of users overlap their TTFT-window load. Multi-turn
              and RAG paths add 10–50× read amplification on top (MLCommons
              proposal §3.11) — not modeled here.
            </li>
            <li>
              <span className="font-medium text-foreground">
                KV bytes/token
              </span>{" "}
              cross-checked against{" "}
              <code className="rounded bg-muted px-1 py-0.5 text-xs">
                config.yaml:225-357
              </code>
              . Llama 3.1 70B = 327,680 B; DeepSeek-V3 (MLA) = 70,272 B;
              GPT-OSS 120B = 73,728 B; Qwen3-32B = 262,144 B.
            </li>
            <li>
              <span className="font-medium text-foreground">Not modeled</span>:
              QoS class mix (interactive 15% / responsive 35% / batch 50%),
              GPU backpressure pacing (30 ms/token A100), and BurstGPT trace
              replay — see MLCommons workload.py for the full simulation.
            </li>
          </ul>
        </CardContent>
      </Card>
    </div>
  )
}
