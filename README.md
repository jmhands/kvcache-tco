# kvcache-tco

Interactive total-cost-of-ownership and storage-performance models for **KV cache offload to NVMe** in LLM inference, plus a viewer for three deep-research reports on the topic.

Live at: _set after first Cloudflare Pages deploy_.

## What's inside

Three sidebar-nav sections, all in one shadcn/ui SPA.

### 1. Reports

Three deep-research markdown reports rendered in a native shadcn docs-style layout (sidebar nav + prose + right TOC with active-section highlighting):

| Report | Audience | Length |
| --- | --- | --- |
| Executive Briefing & Deck Outline | Leadership | ~12 min |
| Deep Research Report | Architects | ~25 min |
| Comprehensive Technical Reference | Engineers | ~75 min |

Rendering pipeline strips Anthropic Research private-use unicode citation wrappers (U+E200–U+E2FF) and converts LaTeX delimiters (`\[..\]`, `\(..\)`) to KaTeX-compatible math syntax via `remark-math` + `rehype-katex`.

### 2. TCO model

Recompute cost as the baseline, compared to the cache-hit path, expressed as **$/M input tokens** (decode is unchanged regardless of cache state and excluded from the headline).

```
Recompute  = $/GPU-hr × (input_tokens ÷ prefill_tps) ÷ 3600
Cache hit  = NVMe load + residual prefill + amortized storage
```

Inputs: model preset, network fabric, input/output tokens, KV cache hit rate, cache retention hours, storage tier.

Model presets aligned with the [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) tracked set:

- Llama 3.x (8B / 70B FP8 / 405B), Mixtral 8×7B
- DeepSeek-V3 / V3.2 / V4 Pro, DeepSeek-R1-0528
- Kimi K2.6 1T, Qwen3-32B, Qwen 3.5 397B-A17B
- GLM-5 / 5.1, GPT-OSS 20B / 120B

GPU pricing pulled from the [SemiAnalysis AI Cloud TCO model](https://semianalysis.com/ai-cloud-tco-model/) (Neocloud Giant customer profile, "Capital Cost per Unit, per Hour") — cluster capex amortized over 6 years at WACC 10.25%. Values are baked into [`src/components/tco-model.tsx`](src/components/tco-model.tsx). SKUs: H100/H200/B200/B300/GB200 NVL72/GB300 NVL72/VR NVL72 + AMD MI300X/MI325X/MI4XX/MI5XX. InfiniBand vs Spectrum-X fabric toggle for rack-scale SKUs.

KV bytes/token cross-checked against the [MLCommons KV cache benchmark v3](https://github.com/mlcommons/storage/tree/main/kv_cache_benchmark) (`config.yaml:225-357`). MLA models (DeepSeek, Kimi) use ~70 KiB/tok vs ~320 KiB/tok for Llama-class GQA — a 5× difference that materially changes the offload economics.

### 3. Storage performance

Aligned with the MLCommons KV cache benchmark v3 methodology:

- **Block-based latency** (block ÷ device BW), not page-based. An 8K Llama-70B context is one ~2.5 GiB read, not many small ones.
- **Decode read amplification** = `1 + ⌈output_tokens / 32⌉` per request — each 32-token decode batch re-reads the updated KV block.
- **P95 SLA thresholds** from `cache.py:836-926`: read P95 < 200 ms (fail-line), 100 ms saturation watermark.
- Aggregate / peak / per-stream BW requirements with TTFT budget slider.

## Tech stack

- [Vite](https://vitejs.dev/) + React 19 + TypeScript
- [shadcn/ui](https://ui.shadcn.com/) nova/zinc/lime preset, Tailwind v4
- [Recharts](https://recharts.org/) for the cost / bandwidth charts
- [react-markdown](https://github.com/remarkjs/react-markdown) + remark-gfm + remark-math + rehype-katex
- Bun as the package manager + runtime

## Run it locally

```bash
bun install
bun run dev          # vite dev server on :5173
bun run typecheck    # tsc --noEmit
bun run build        # production bundle to dist/
```

## Deploy

Cloudflare Pages:

```bash
bun run build
bunx wrangler pages deploy ./dist --project-name=kvcache-tco
```

Or hook up the Pages project to this GitHub repo for auto-deploys on push to `main` (build command `bun run build`, output directory `dist`).

## Sources

- **SemiAnalysis TCO model** — [semianalysis.com/ai-cloud-tco-model](https://semianalysis.com/ai-cloud-tco-model/)
- **SemiAnalysis InferenceX** — [inferencex.semianalysis.com](https://inferencex.semianalysis.com/) · [github.com/SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX/)
- **MLCommons KV cache benchmark** — [github.com/mlcommons/storage/tree/main/kv_cache_benchmark](https://github.com/mlcommons/storage/tree/main/kv_cache_benchmark)
- **DeepSeek-V3 Technical Report** — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- **Mooncake (USENIX FAST '25)** — [usenix.org/system/files/fast25-qin.pdf](https://www.usenix.org/system/files/fast25-qin.pdf)
- **Dell + vLLM + LMCache + NIXL** — [infohub.delltechnologies.com](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/)
- **NVIDIA Dynamo / NIXL** — [docs.nvidia.com/dynamo](https://docs.nvidia.com/dynamo/v-0-9-1/design-docs/overall-architecture)

## Caveats

- **Prefill/decode TPS** values in the model presets are op-point estimates. InferenceX itself doesn't publish constants — it measures `tput_per_gpu` from real benchmark runs. Replace with your own measurements for production planning.
- **Disaggregated serving** (Dynamo, MoRI SGLang) reports per-decode-GPU or per-prefill-GPU costs — not directly comparable to this aggregated $/M-tok figure.
- **Storage cost amortization** uses a simple `max(1, hit_rate × 20)` reuses-per-prefix heuristic. Production prefix popularity is heavy-tailed and workload-specific.
- **MLCommons workload nuances not modeled here**: QoS class mix (15% interactive / 35% responsive / 50% batch), GPU backpressure pacing (30 ms/tok A100), and BurstGPT trace replay. See `workload.py` for the full simulation.
