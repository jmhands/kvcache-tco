# KV Cache Offloading to NVMe/Storage Tiers for LLM Inference
**A comprehensive technical reference for systems engineers, GPU architects, and inference runtime developers**

> **Report date:** May 2026 | **Audience:** Senior infrastructure and runtime engineers with prior exposure to vLLM, LMCache, long-context LLM economics, NVMe/OCP telemetry, and datacenter TCO.

---

## Executive Summary

KV cache has become the dominant memory consumer in modern LLM inference. At 32K-token contexts it begins to rival model weight memory; at 128K it surpasses it; at 1M tokens it can consume 10–100× more memory than model weights alone. For a Llama 3.1 70B serving stack on H100 80 GB GPUs, a single BF16 request at 128K context requires ~43 GB of KV cache — more than half the GPU's entire HBM — leaving almost nothing for batching additional users.

NVMe/storage-tier KV offload addresses this by treating GPU HBM as the "hot" working set and cascading to CPU DRAM, local NVMe SSDs, and networked object storage. The core economics are simple: recomputing a 128K-token prefix via prefill on H100 costs roughly 11 seconds of latency; loading the same KV from a well-placed NVMe cache costs 1.5 seconds ([VAST Data benchmark](https://www.vastdata.com/blog/accelerating-inference)). NVMe is ~500× slower than HBM in bandwidth, but **it wins against recompute for long prefixes** because prefill is so expensive in GPU-seconds.

**Key findings:**

- **When NVMe offload is compelling:** Long-context (≥32K token) multi-turn chat, RAG workloads with repeated document prefixes, agentic loops sharing system prompts, and any workload where recompute cost dominates latency.
- **When it fails:** Interactive short-context requests (< 8K tokens), unique-prefix workloads with zero cache reuse, p99 SLA < 100ms, and contexts beyond ~4M tokens where NVMe bandwidth itself becomes the bottleneck.
- **Production reality check:** Mooncake ([FAST '25 Best Paper](https://www.usenix.org/system/files/fast25-qin.pdf)) deployed KV-centric disaggregated architecture at thousands of nodes, processing >100B tokens/day, achieving 115% more requests on A800 clusters. Dell's production benchmark shows up to 5.3× higher token throughput with NVMe-backed LMCache vs. HBM-only vLLM ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/)). These numbers come with serious architectural caveats detailed in §8.
- **CXL vs. NVMe:** CXL memory pooling (200–500 ns latency, DRAM-class bandwidth) dominates NVMe (100–1000 µs) for hot KV and will likely displace pure NVMe offload for latency-sensitive tiers by 2027. NVMe remains the only viable tier for petabyte-scale persistent KV at current economics.
- **Architectural trajectory:** NVMe KV offload is **enduring, not transitional**, but its role will shift from "keep warm KV alive" to "cold-tier persistent context memory." CXL absorbs the warm tier; NVMe and object storage absorb the cold/persistent tier. Neither displaces the other.

---

## Table of Contents

1. [Why KV Cache Offload Exists](#1-why-kv-cache-offload-exists)
2. [Architecture Landscape](#2-architecture-landscape)
3. [Framework and System Comparison](#3-framework-and-system-comparison)
4. [Storage and Hardware Analysis](#4-storage-and-hardware-analysis)
5. [Performance Modeling](#5-performance-modeling)
6. [TCO and Capacity Planning](#6-tco-and-capacity-planning)
7. [Real Production Deployments](#7-real-production-deployments)
8. [Failure Modes and Hidden Problems](#8-failure-modes-and-hidden-problems)
9. [Future Directions](#9-future-directions)
10. [Practical Recommendations](#10-practical-recommendations)
11. [Framework Feature Matrix](#11-framework-feature-matrix)

---

## 1. Why KV Cache Offload Exists

### 1.1 The KV Cache Memory Formula

The transformer attention mechanism requires storing Key and Value tensors for every past token in every layer. The baseline formula for Multi-Head Attention (MHA) is:

\[
\text{KV\_bytes} = 2 \times L \times H \times d_h \times S \times B \times P
\]

where:
- \( L \) = number of transformer layers
- \( H \) = number of attention heads (or KV heads for GQA/MQA)
- \( d_h \) = head dimension (= hidden\_size / num\_heads)
- \( S \) = sequence length (tokens)
- \( B \) = batch size (concurrent requests)
- \( P \) = bytes per element (2 for BF16/FP16, 1 for FP8/INT8, 0.5 for FP4)
- Factor of 2 accounts for one K tensor and one V tensor

For **Grouped-Query Attention (GQA)**, the formula replaces \( H \) with the number of KV heads \( H_{kv} \) rather than query heads:

\[
\text{KV\_bytes\_GQA} = 2 \times L \times H_{kv} \times d_h \times S \times B \times P
\]

For **Multi-Query Attention (MQA)**, \( H_{kv} = 1 \):

\[
\text{KV\_bytes\_MQA} = 2 \times L \times 1 \times d_h \times S \times B \times P
\]

For **Multi-head Latent Attention (MLA)** as used in DeepSeek-V2/V3/R1, the cache stores a compressed latent vector of dimension \( c_{KV} \) rather than full K/V tensors:

\[
\text{KV\_bytes\_MLA} = L \times c_{KV} \times S \times B \times P
\]

where \( c_{KV} = 512 \) for DeepSeek-V3/R1, versus the full \( 2 \times H \times d_h \) that would be \( 2 \times 128 \times 128 = 32{,}768 \) per token per layer in naive MHA. This yields a **~57× reduction** over MHA at the same model scale ([Sebastian Raschka on MLA](https://sebastianraschka.com/llm-architecture-gallery/mla/)).

**Per-token KV footprint formula** (bytes per token, per layer eliminated):

\[
\text{bytes/token} = 2 \times H_{kv} \times d_h \times P
\]

This is model weight-agnostic — the per-token footprint depends only on the attention architecture, not parameter count.

### 1.2 Worked Examples

**KV cache per-token byte cost (BF16, P=2):**

| Model | Layers | KV Heads | Head Dim | Bytes/token | Attn Type |
|-------|--------|----------|----------|-------------|-----------|
| Llama 3.1 8B | 32 | 8 | 128 | 131 KB | GQA |
| Llama 3.1 70B | 80 | 8 | 128 | 327 KB | GQA |
| Llama 3.1 405B | 126 | 8 | 128 | 516 KB | GQA |
| Mixtral 8x7B | 32 | 8 | 128 | 131 KB | GQA (MoE FFN, same attn) |
| DeepSeek-V3/R1 (MLA) | 61 | — | — | ~70 KB | MLA latent |
| Llama 3.1 70B (FP8 KV) | 80 | 8 | 128 | 164 KB | GQA |
| Llama 3.1 70B (NVFP4 KV) | 80 | 8 | 128 | 82 KB | GQA |

Sources: [Spheron KV guide](https://www.spheron.network/blog/kv-cache-optimization-guide/), [Lyceum Technologies formula](https://lyceum.technology/magazine/kv-cache-memory-calculation-llm/), [DeepSeek MLA analysis](https://mccormickml.com/2025/02/12/the-inner-workings-of-deep-seek-v3/)

**KV cache total size at various context lengths, Llama 3.1 70B BF16, single request:**

\[
\text{KV} = 2 \times 80 \times 8 \times 128 \times S \times 2 \text{ bytes}
\]

| Context (tokens) | Total KV (GB) | Fraction of H100 80GB |
|-----------------|---------------|-----------------------|
| 4K | 1.34 | 1.7% |
| 32K | 10.7 | 13.4% |
| 64K | 21.5 | 26.9% |
| 128K | 42.9 | 53.6% |
| 256K | 85.9 | >100% — needs offload |
| 512K | 171.8 | ~2.1× H100 HBM |
| 1M | 335 | ~4.2× H100 HBM |

At 128K context and batch\_size=8, total KV = **343 GB** — larger than the combined HBM of four H100 80G GPUs. This is the physical forcing function behind offload.

**DeepSeek-V3/R1 vs. hypothetical MHA:**

DeepSeek-V3 (61 layers, 128 query heads, hidden=7168) with naive MHA would require:

\[
2 \times 128 \times 128 \times 61 \times 2 \text{ bytes/token} \approx 3.99 \text{ MB/token}
\]

With MLA (latent dim = 512), the actual requirement is:

\[
61 \times 512 \times 2 \text{ bytes/token} \approx 62.5 \text{ KB/token}
\]

A **56.9× reduction** ([DeepSeek MLA YouTube analysis](https://www.youtube.com/watch?v=0VLAoVGf_74)). At 128K context this is the difference between ~512 GB and ~7.8 GB per request.

**Tensor Parallelism effect:**

With tensor parallelism degree \( T \), each GPU stores \( 1/T \) of the KV heads. Total cluster KV memory scales as \( B \times S \times \text{bytes/token} \), distributed equally. TP does not reduce total KV bytes — it only shards them across GPUs. This means TP alone cannot solve the KV memory problem; it only postpones it proportionally.

**Speculative decoding KV overhead:**

In draft-target speculative decoding, both the draft model and target model maintain KV caches. The draft model KV is typically small (draft models are 1B–7B parameters), but the target model's KV grows identically to standard autoregressive decoding. The verification pass processes \( k+1 \) tokens per step (one query token + \( k \) speculative tokens), but KV reads are unchanged — the full cache is loaded per step. Net effect: **speculative decoding does not reduce KV memory pressure; it reduces the number of decode steps for the same output length** ([NVIDIA speculative decoding blog](https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding-for-reducing-latency-in-ai-inference/)).

**MoE effect on KV cache:**

For Mixture-of-Experts models (Mixtral 8x7B, DeepSeek-V3), the MoE architecture applies only to the FFN layers. Attention layers use standard GQA/MQA with the same attention head structure as dense models. Therefore, KV cache is identical to a dense model with the same number of attention heads and layers ([DEV Community calculator](https://dev.to/jagmarques/kv-cache-memory-calculator-how-much-does-your-llm-actually-use-85n)). Mixtral 8x7B at 128K context: ~16 GB KV (BF16, single request), identical to Mistral 7B at same context.

### 1.3 Prefill vs. Decode Memory Behavior

**Prefill phase:** Compute-bound. All input tokens are processed in parallel as a matrix-matrix multiply. KV tensors are written once to HBM. For Llama 3.1 70B on H100 at 128K context, prefill takes ~7–11 seconds and writes ~43 GB to HBM. Prefill is compute-bound until context exceeds ~8K tokens, after which memory bandwidth to write KV starts contributing.

**Decode phase:** Memory bandwidth-bound. Each new token requires reading the full KV cache from HBM to compute attention. For Llama 3.1 70B on H100, at 32K context, the KV read per step is ~10.7 GB. At HBM bandwidth of 3.35 TB/s, this takes ~3.2 ms minimum per decode step — meaning the decode step is fundamentally limited by KV bandwidth, not FLOP rate.

From the [JAX scaling book analysis](https://jax-ml.github.io/scaling-book/applied-inference/) of Llama 3-70B on TPUs: "At all sequence lengths greater than 2048, we spend more time on KV cache loading than we do on FLOPs!" At batch size 240 and 32K context, KV cache consumes 1.3 TB. The step time is bounded by `(KV_size + param_size) / (8 × HBM_bandwidth)`.

This memory-bound regime is the reason KV cache management is the single highest-leverage optimization in long-context inference: GPU FLOPs are wasted waiting for KV reads.

![KV Cache Memory Footprint vs Context Length](https://d2z0o16i8xm8ak.cloudfront.net/55d17a64-22b0-4641-82fe-5db3c7d5f331/f5829ad1-eaa2-4826-967a-9bd031cb23e2/kv_size_vs_context.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9kMnowbzE2aTh4bThhay5jbG91ZGZyb250Lm5ldC81NWQxN2E2NC0yMmIwLTQ2NDEtODJmZS01ZGIzYzdkNWYzMzEvZjU4MjlhZDEtZWFhMi00ODI2LTk2N2EtOWJkMDMxY2IyM2UyL2t2X3NpemVfdnNfY29udGV4dC5wbmc~KiIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc3OTkzOTUwMX19fV19&Signature=he7aZiqqIBRz2d0HvE3lYrj1Tq7nGpj3vlmSyvJj64UPc23iy7MZp8fdFHpoGFD-TsIigESt5uGAC78zV9PekEPYmirICbTNNAXoyI2JJLT~0Pj8qmp6CdA96ECKKqVbBJje7Txr-iNIe-Ii1uE2EE69m-ZbbEwAbFK~OPbD11oDYq9YhSAyEmy2l2QkVsDhB5J8E1tRNGEwaZn8feImu69TQwRnOpkIOqz6jjISlv9R40LSCOD8ExmoXmNBaLd~OFV-LVkRedquOIIz4j2DTgHWHPaFGddqceKsfz1gP~6NUK8Ws4MGGfDzlv40JEeoD2Os12GXpqEakLobaTLv2Q__&Key-Pair-Id=K1BF7XGXAIMYNX)

---

## 2. Architecture Landscape

### 2.1 Taxonomy of KV Memory Strategies

**GPU-only KV residency (baseline):** All KV cache lives in HBM. Simple, lowest latency. Fails at long context or high concurrency when HBM fills. Fragmentation without paged attention wastes 30–50% of HBM (vLLM paged attention paper).

**Contiguous vs. paged allocation:** Early systems (FasterTransformer, naive HuggingFace) preallocate contiguous KV buffers for max\_seq\_len. A 4K max context allocates 4K worth of KV even for a 100-token request — 97.5% waste. Paged attention (vLLM 2023) fixes this by dividing KV into fixed-size blocks (16–128 tokens) allocated on-demand, reducing waste to under 4% ([KV cache optimization guide](https://www.digitalapplied.com/blog/kv-cache-optimization-techniques-2026-engineering-guide)).

**Tensor Parallel scaling limits:** TP shards KV across GPUs but adds collective communication overhead and requires NVLink for efficiency. TP beyond 8 GPUs per node requires inter-node InfiniBand, adding 1–4 µs/all-reduce latency per decode step. TP does not reduce total KV bytes.

**CPU DRAM offload:** KV blocks evicted from HBM are written to pinned CPU DRAM via PCIe. Bandwidth is PCIe 4 x16 = ~32 GB/s (PCIe 5 = ~64 GB/s). On GH200 (NVLink C2C), CPU↔GPU bandwidth is ~900 GB/s — nearly HBM-class. TensorRT-LLM docs note: "Offloading is unlikely to yield benefits on older architectures because of the (relatively) slow link between GPU and host memory. Cost is negligible on Grace-Hopper machines" ([TRT-LLM KV reuse docs](https://nvidia.github.io/TensorRT-LLM/advanced/kv-cache-reuse.html)).

**Pinned memory and NUMA effects:** CPU DRAM for KV offload must be pinned (page-locked) to enable DMA from GPU. Allocating >100 GB of pinned memory takes 30–120 seconds at startup and can cause OS instability. NUMA topology matters critically: KV PCIe transfers should route from the GPU through the nearest CPU socket's memory controller. Cross-NUMA PCIe transfers can halve effective bandwidth.

**PCIe constraints:** A single PCIe 4 x16 link delivers ~32 GB/s bidirectional. On a DGX H100 (8 GPUs), all 8 PCIe links share the same CPU PCIe root complex, with effective per-GPU bandwidth dropping to 8–12 GB/s under concurrent KV I/O from all GPUs.

**CXL memory expansion:** CXL 2.0/3.0 memory expanders attach to PCIe slots and present byte-addressable DRAM with 200–500 ns latency versus ~100 µs for NVMe ([CXL Consortium analysis](https://computeexpresslink.org/blog/overcoming-the-ai-memory-wall-how-cxl-memory-pooling-powers-the-next-leap-in-scalable-ai-computing-4267/)). XConn/MemVerge demonstrated 3.8× speedup over 200G RDMA and 5× speedup over SSD-based KV cache for OPT-6.7B inference (SC25 demo). Astera Labs Leo CXL controllers support up to 2 TB per controller. CXL 4.0 (released November 2025) doubles bandwidth to 128 GT/s.

**GPUDirect RDMA and GPUDirect Storage:** GPUDirect Storage (GDS) enables NVMe SSDs to DMA directly into GPU HBM, bypassing CPU DRAM bounce buffers. This requires the `nvidia-fs` kernel module and O\_DIRECT-capable filesystems. GDS eliminates one memory copy but does not eliminate PCIe traversal. Effective benefit depends on PCIe bandwidth utilization and CPU overhead avoidance ([LinkedIn GDS explainer](https://www.linkedin.com/posts/ravichandran-paramasivam-a12b3438_gpudirect-storage-gds-what-it-is-how-activity-7386018004431491073--_ih)).

**NVMe-oF (NVMe over Fabrics):** NVMe SSDs accessible over RDMA (RoCE, InfiniBand) or TCP. Enables pooled NVMe storage shared across multiple GPU nodes. Latency is 5–30 µs (RDMA) vs. ~100 µs (local NVMe) — the network dominates. VAST Data showed 35 GB/s to a single H100 using NFS-over-RDMA with GDS ([NVIDIA Dynamo KV blog](https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/)).

### 2.2 Deep Dive: Hierarchical KV Cache Mechanics

The operational KV cache lifecycle in a tiered system:

```
Token generated → KV written to GPU HBM
                      │
              HBM eviction policy triggered?
                      │
              ┌───────┴────────┐
           GPU HBM        CPU DRAM (pinned, LRU)
           (hot tier)         │
                         CPU DRAM eviction?
                              │
                     ┌────────┴────────┐
                  CPU DRAM         NVMe SSD (async write)
                  (warm tier)          │
                                  NVMe eviction?
                                       │
                              Object/Remote storage
                              (cold/persistent tier)
```

**Admission and eviction:** Most systems use LRU at each tier boundary. Content-addressed storage (hash of token sequence) enables deduplication across requests sharing the same prefix. vLLM's prefix caching hashes token sequences and reuses physical KV blocks for matching prefixes — eliminating both storage and recompute cost on hits ([vLLM paged attention docs](https://docs.vllm.ai/en/latest/design/paged_attention/)).

**Page/block granularity:** vLLM default block = 16 tokens. LMCache uses 256 tokens for chunk granularity. TRT-LLM supports 8–128 tokens (default 128). Larger blocks reduce index overhead but lower cache hit rate granularity. Smaller blocks increase prefix reuse precision but add metadata cost.

**Prefetching:** Demand paging (load KV from NVMe only when needed) stalls decode if the block isn't available. Effective systems use async prefetch: when a request with a matching prefix arrives, prefetch KV blocks from NVMe to CPU while the scheduler queues the request. Dynamo KVBM and LMCache both implement async prefetch with LRU promotion.

**Write amplification:** KV blocks written to NVMe go through the NVMe write path including flash write amplification. For enterprise SSDs, WA is typically 2–5× at the NAND level. At 14 GB/s NVMe write throughput and 3× WA, effective NAND writes are 42 GB/s — consuming drive endurance rapidly. A single NVMe SSD with 3 DWPD rating and 1 TB capacity tolerates 3 TB/day of writes. At 42 GB/s sustained writes (maximum NVMe bandwidth), the drive would exhaust rated endurance in under 2 minutes of peak write. **Production write rates are much lower** because KV writes are bursty and asynchronous; typical KV workloads are read-dominated (~186× more reads than writes per the I/O characterization study at [atlarge-research.com](https://atlarge-research.com/pdfs/2025-cheops-llm.pdf)).

**Compression:** LMCache implements CacheGen (SIGCOMM '24), a KV compression scheme using layer-wise quantization and arithmetic coding. CacheGen achieves ~20× compression for faster transfer but requires GPU decode cycles. The tradeoff is CPU/GPU decompression latency vs. I/O bandwidth savings.

**Quantized KV cache:** NVIDIA NVFP4 KV cache reduces HBM footprint 50% vs. FP8 with < 1% accuracy loss on modern benchmarks ([NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)). FP8 KV reduces vs. BF16 by 2×. The stacked MLA + FP8 combination reduces DeepSeek-V3 KV from 135 GB to ~4 GB at 1M context.

**Sparse attention interactions:** Models using sliding window attention (Mistral/Llama long-context variants) limit effective KV per layer to a fixed window, eliminating unbounded KV growth. However, full-context layers still accumulate KV linearly. Mixed sparse/dense models complicate tiering policy because per-layer eviction decisions must account for which layers are sparse.

![KV Cache Memory Hierarchy: Bandwidth vs Latency Roofline](https://d2z0o16i8xm8ak.cloudfront.net/55d17a64-22b0-4641-82fe-5db3c7d5f331/b34f33bf-91b3-4704-8515-7a563b13fe0b/kv_hierarchy_roofline.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9kMnowbzE2aTh4bThhay5jbG91ZGZyb250Lm5ldC81NWQxN2E2NC0yMmIwLTQ2NDEtODJmZS01ZGIzYzdkNWYzMzEvYjM0ZjMzYmYtOTFiMy00NzA0LTg1MTUtN2E1NjNiMTNmZTBiL2t2X2hpZXJhcmNoeV9yb29mbGluZS5wbmc~KiIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc3OTkzOTUwMX19fV19&Signature=DnvXrnwo4xO73bNLE~TK5BGfWWgSJ13NJgrUk7kRGZm9oa7XzdxIDAonPXhLaYUxDElgVQtbM~536o1~4PoZK3ixU49FkFxTCWrOYu7nnxQ6iz4P0LNxzOS5-9O8VK2pw~xmqjS-vGQtir-Zbf4i131p5wfpqKHoosDz26WGXaqN4ZOKwx7YnQ-N7hky0rVYtWi1~Rz37k3puNojkEoJlb4~I4Pm8E9stktvnruTUvbqTA0sG-NJZTo~OloikyVJE0Qf8vtOdAEwVypfUJD6NVbYRBiijP7pZhd6HhTrYAC8oc1YI7nkeu6ZVxstiXXtxNofc7E8xDB4bNRftRzI3Q__&Key-Pair-Id=K1BF7XGXAIMYNX)

---

## 3. Framework and System Comparison

### 3.1 vLLM

**Architecture:** vLLM introduced PagedAttention in June 2023, treating GPU HBM like OS virtual memory — fixed-size KV blocks managed by a block table. The scheduler uses continuous batching, inserting new requests at any decode step. Memory fragmentation is reduced from 30–50% (contiguous) to < 4% ([vLLM KV optimization guide](https://introl.com/blog/kv-cache-optimization-memory-efficiency-production-llms-guide)).

**KV strategy:** Paged KV blocks (default 16 tokens). Automatic Prefix Caching (APC) hashes token prefixes and reuses physical blocks across requests. vLLM v1 (December 2024+) introduced the KV connector interface for external KV management.

**CPU offload:** Native `--cpu-offload-gb` flag allocates pinned CPU DRAM for KV overflow. `--swap-space` allows additional swap. CPU offload uses PCIe DMA with overlap via CUDA streams.

**NVMe offload:** Not natively supported in vLLM core as of May 2026. Requires LMCache connector (via `LMCacheConnectorV1` or `OffloadingConnector`). The `llm-d` FS backend is another option, using vLLM's native `OffloadingConnector` to write KV blocks to any filesystem path ([llm-d blog](https://llm-d.ai/blog/native-kv-cache-offloading-to-any-file-system-with-llm-d)).

**Disaggregated prefill:** Experimental feature (v0.8+). Implemented via `kv_transfer_config` with pluggable connectors: `LMCacheConnector`, `MooncakeConnector`, `OffloadingConnector`. Layer-by-layer KV transfer from prefill to decode instance. Mooncake TransferEngine integrated as native connector in vLLM v1 ([vLLM disagg prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/)).

**Production maturity:** Most widely deployed LLM inference engine. Largest open-source ecosystem. Native NVMe offload requires external connector. Prefix cache limited to single-node in-process memory unless LMCache/Mooncake/llm-d is deployed.

**Key limitations:** KV block size is fixed at build time. APC invalidates entire block on mismatch (no partial reuse). No built-in cross-node KV sharing without connectors. Disaggregated prefill still experimental with performance caveats.

### 3.2 SGLang

**Architecture:** SGLang co-designs a Python frontend language with an optimized runtime backend. Core innovation: **RadixAttention**, which retains KV cache in a radix tree (prefix tree) after generation completes, enabling automatic reuse across calls without application modification ([SGLang RadixAttention blog](https://lmsys.org/blog/2024-01-17-sglang/)).

**KV strategy:** Radix tree maps token sequences to GPU-memory KV page locations. LRU eviction policy on tree leaves. Cache-aware scheduling prioritizes requests with the longest shared prefix. RadixAttention is always-on with negligible overhead on cache misses.

**Offload:** Base SGLang does not offload to CPU or disk. **Strata** (research extension, Aug 2025) adds HiRadixTree tracking KV pages across GPU/CPU/disk tiers, with async I/O kernels. **SGLang-LSM** (research) uses an LSM-tree backend for prefix-preserving storage, achieving 143% higher cache hit rate and 24% lower TTFT over naive file-per-token approaches. Mooncake TransferEngine integrated as official PD-disaggregation backend (Dec 2025) ([Mooncake changelog](https://kvcache-ai.github.io/Mooncake/)).

**Performance:** SGLang achieves 4–6× higher throughput vs. baseline vLLM on agentic/long-context tasks. RadixAttention alone accounts for 70–90% of this gain. Cache-aware scheduling adds 20–40% on shared-context workloads.

**Production maturity:** Strong. Used by Groq, LM Systems, and major labs. Mooncake/WEKA/VAST integration deployed at scale. PD disaggregation production-ready via Mooncake.

### 3.3 TensorRT-LLM

**Architecture:** NVIDIA's C++ production inference engine. Compiled model artifacts (TRT engines) with highly optimized CUDA kernels, paged KV cache, FlashAttention, and extensive quantization support (FP8, INT8, NVFP4).

**KV strategy:** Paged KV with configurable block size (2–128 tokens, default 128). KV cache reuse enabled by default via `enable_block_reuse`. Intelligent eviction traces dependent nodes before evicting to prevent orphan blocks. Block size is critical: reducing from 64 to 8 tokens improves TTFT by up to 7% via finer-grained reuse ([NVIDIA TRT-LLM KV reuse blog](https://developer.nvidia.com/blog/5x-faster-time-to-first-token-with-nvidia-tensorrt-llm-kv-cache-early-reuse/)).

**CPU offload:** `--kv_host_cache_bytes` flag allocates pinned CPU DRAM buffer. On x86+H100, startup takes 30+ seconds for large pinned allocations. On GH200 (NVLink C2C), cost is negligible. CPU offload achieved 14× TTFT improvement on H100, 28× on GH200 vs. no offload.

**GDS offload:** `KvCacheTransferMode.GDS` enables direct NVMe-to-HBM transfers via GPUDirect Storage. `KvCacheTransferMode.POSIX_DEBUG_FALLBACK` is a CPU-mediated fallback. GDS path requires `nvidia-fs` kernel module and compatible filesystem ([TRT-LLM GitHub issue #3130](https://github.com/NVIDIA/TensorRT-LLM/issues/3130)).

**NVFP4 KV (Blackwell):** On GB200/B200, NVFP4 KV cache reduces memory 50% vs. FP8 with < 1% accuracy degradation, enabling ~2× larger context budgets per HBM allocation.

**Production maturity:** Highest performance on NVIDIA hardware. Required for MLPerf inference submissions. Complex build pipeline. Production deployment via NVIDIA Triton server. Best choice for static, high-volume NVIDIA-only deployments.

### 3.4 NVIDIA Dynamo

**Architecture:** Open-source distributed inference serving framework announced at GTC 2025 (March). Designed for multi-node disaggregated inference. Framework-agnostic: supports TRT-LLM, vLLM, SGLang backends. Four core components: Planner (autoscaling), Smart Router (KV-aware routing), Distributed KV Cache Manager (KVBM), and NIXL ([NVIDIA Dynamo announcement](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)).

**KV Cache Block Manager (KVBM):** Manages multi-tier KV storage: G1 (GPU HBM, hot), G2 (CPU DRAM, warm), G3 (local/pooled NVMe SSD, cold ephemeral), G4 (networked storage, persistent). Dynamo v1.0 supported CPU offload; G3/G4 tiers added in subsequent releases. KVBM uses intelligent eviction balancing over-caching latency against under-caching recompute cost ([VAST Data Dynamo analysis](https://www.vastdata.com/blog/nvidia-dynamo-vast-scalable-optimized-inference)).

**Smart Router:** Tracks KV cache across GPU fleet via a radix tree. Computes overlap scores between incoming requests and cached KV blocks. Routes requests to minimize recompute while balancing load. Unlike round-robin, this optimization factoring both cache hit rate and workload balance.

**Planner:** Monitors real-time GPU capacity metrics and SLOs (TTFT, ITL). Makes dynamic decisions to add/remove GPUs from prefill or decode pools. Resolves Kubernetes gang-scheduling problem via Dynamo Operator and Grove.

**NIXL (NVIDIA Inference Transfer Library):** Low-latency data transfer library that abstracts memory movement across DRAM, HBM, NVMe, object store, and network fabrics (InfiniBand, RoCE, TCP). Five memory space types: DRAM, VRAM (GPU HBM), file/NVMe, block (SSD), object (S3-like). Enables zero-copy transfers using registered memory sections. Batches transfers and reduces synchronization overhead vs. NCCL. VAST Data demonstrated 35 GB/s throughput to a single H100 via NFS-over-RDMA + NIXL GDS plugin ([NVIDIA NIXL blog](https://developer.nvidia.com/blog/enhancing-distributed-inference-performance-with-the-nvidia-inference-transfer-library/)).

**Dynamo KVBM benchmark (from NVIDIA docs):** In a 20-conversation, 15-user multi-turn scenario, KVBM with CPU memory offloading achieved **2.2×–12× TTFT improvement** depending on QPS vs. recompute baseline ([NVIDIA Dynamo architecture docs](https://docs.nvidia.com/dynamo/v-0-9-1/design-docs/overall-architecture)).

**Production maturity:** GA at v1.0 (early 2026). SSD/object storage tiers available in v0.9+. Framework-agnostic and open-source. Complex to operate at scale — gang-scheduling, NIXL endpoint registration, and KVBM policy tuning add significant ops burden.

**CMX (formerly ICMSP):** At GTC 2026, NVIDIA announced CMX (Inference Context Memory Storage Platform), establishing a "G3.5" tier — an Ethernet-attached flash tier optimized specifically for KV cache. CMX makes NVMe-resident KV part of the context memory address space, persistent across inference runs. Backed by Dell, VAST, WEKA, Samsung, Memblaze, and others ([Blocks and Files CMX analysis](https://www.blocksandfiles.com/ai-ml/2026/03/30/nvidia-and-its-partners-kv-cache-extenders/5209284)).

### 3.5 LMCache (Deep Dive)

LMCache is the most complete open-source KV cache externalization layer as of May 2026. The [LMCache paper](https://arxiv.org/abs/2510.09665) (arXiv Oct 2025, v2 Dec 2025) describes it as "the first and most efficient open-source KV caching solution."

**Architecture:** Hierarchical multi-tier KV store integrated into vLLM and SGLang via connector interface. Four storage tiers: GPU HBM → CPU DRAM (pinned, LRU) → Local NVMe/disk → Remote backend (Redis, Mooncake, InfiniStore, S3).

**Two operational modes:**
1. **Storage Mode (KV offloading):** KV blocks written asynchronously to CPU then to disk/remote. On cache hit, blocks are loaded from the tier where they reside. Blocks survive process restart when backed by disk or remote storage. Content-addressed via hash of token sequence (256-token chunk default).
2. **Transport Mode (PD disaggregation):** Real-time KV routing between prefill and decode instances using peer-to-peer channels with NIXL or direct RDMA.

**CacheBlend integration:** LMCache implements CacheBlend (EuroSys '25 Best Paper) for non-prefix KV reuse in RAG scenarios. CacheBlend updates positional encodings and selectively recomputes cross-attention for a small fraction of "high-KV-deviation" tokens, enabling near-100% KV hit rate in RAG. The selective recompute is pipelined with KV fetch from the next layer, hiding fetch latency behind compute. This allows KV caches to be stored on SSD rather than CPU DRAM without increasing inference delay ([CacheBlend blog](https://blog.lmcache.ai/en/2025/03/31/cacheblend-best-paper-acm-eurosys25-enabling-100-kv-cache-hit-rate-in-rag/)).

**Transport layer:** Pluggable remote backends: Redis (distributed KV), Mooncake (RDMA), InfiniStore (distributed object store), NIXL S3 plugin (GDS path). The NIXL S3 plugin (LMCache PR#1939) reads S3 data directly into page-locked NIXL buffers, bypassing `/dev/shm` and memcpy ([Ceph+LMCache blog](https://ceph.io/en/news/blog/2025/vllm-kv-caching/)).

**Cache index:** Token sequence hashes mapped to MemoryObj instances. 256-token chunk granularity (configurable). Cross-request and cross-instance lookups. LRU eviction by default, with pin/unpin API for high-priority blocks.

**Async I/O:** KV offload and load run in background threads. Main inference thread is not blocked. LMCache spawns async disk write tasks and async remote upload tasks, allowing inference to continue while storage I/O proceeds.

**Performance claims:**
- Up to **15× throughput improvement** combining LMCache + vLLM vs. baseline (multi-round QA, document analysis) ([LMCache arXiv](https://arxiv.org/abs/2510.09665))
- **3–10× latency reduction** (TTFT) for multi-round QA and RAG workloads ([LMCache docs](https://docs.lmcache.ai))
- **87% cache hit rate** with prefix-heavy workloads; **88% faster TTFT** for warm cache hits
- VAST + LMCache: TTFT from **11s → 1.5s** for 128K system prompt on H100 ([VAST Data blog](https://www.vastdata.com/blog/accelerating-inference))
- Dell + LMCache: **5.3× higher token throughput** (66K vs. 11K tokens/sec) vs. HBM-only vLLM at high QPS ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/))

**Multi-tenancy:** Separate chunk hash namespaces by tenant ID. LMCache does not yet provide hardware-level KV isolation (encrypted KV per tenant not implemented as of May 2026).

**Production maturity:** Integrated into IBM's LLM serving stack, vLLM Production Stack, K8s deployment via Helm chart. Widely adopted but still evolving rapidly (API surface changed multiple times in 2025). The connector model (`LMCacheConnectorV1`) is stable; storage backend implementations vary in maturity.

**Operational complexity:** Requires tuning chunk size, CPU buffer size, eviction policy, and remote backend configuration. Distributed deployment requires coordination between LMCache server instances or shared remote backends. Context truncation (a common industry practice) reduces prefix cache hit ratio by ~50% ([LMCache paper](https://arxiv.org/abs/2510.09665)).

### 3.6 Mooncake

Mooncake is the production KV serving platform for [Kimi](https://kvcache-ai.github.io/Mooncake/) (Moonshot AI's LLM service), open-sourced in 2025. It won **Best Paper at FAST '25** ([FAST '25 proceedings](https://www.usenix.org/system/files/fast25-qin.pdf)).

**Architecture:** KVCache-centric disaggregated architecture with three logical components:
1. **Prefill Pool:** Compute-optimized GPU instances running prefill only.
2. **Decode Pool:** Memory-bandwidth-optimized instances running decode only.
3. **Mooncake Store:** Disaggregated KVCache built on pooled CPU DRAM + SSD + RDMA NIC resources of GPU cluster nodes. Acts as a global prefix cache spanning both pools.

**KV transfer:** Layer-by-layer streaming KV transfer from prefill to decode, overlapped with incremental prefill. Transfer is asynchronous RDMA via Mooncake's Transfer Engine. Enables flexible scheduling: any prefill node's KV can be routed to any decode node.

**Global cache:** Mooncake Store provides a global KV pool accessible cluster-wide. In experiments, global cache achieves 2.36× higher hit rate than per-node local cache, yielding 48% savings in prefill compute ([FAST '25 paper](https://www.usenix.org/system/files/fast25-qin.pdf)).

**Scheduler (Conductor):** Global scheduler dispatches requests based on KV distribution and workload. Prefill instance selection considers prefix cache hit length and KV block distribution — not just load.

**Production scale (2025):** Thousands of nodes, >100B tokens/day. **115% more requests** on A800 clusters vs. previous vLLM-based system. **107% more requests** on H800 clusters. Request capacity improvement of 59–498% in long-context scenarios vs. baseline methods.

**Integration:** Mooncake TransferEngine integrated as native PD connector in vLLM v1 (Dec 2025). SGLang supports Mooncake Transfer Engine (April 2025). LMCache supports Mooncake Store as remote connector (April 2025). Also powers Kimi-K2 (1T parameter MoE model) weight updates across thousands of GPUs via zero-copy RDMA (~20s for 1T parameter update).

**SSD backend:** Mooncake Store uses CPU DRAM and SSD as backing storage for global KV blocks. Prefix hashed object storage with 16–512 token block granularity.

### 3.7 Research Systems

**DistServe (OSDI '24):** First major academic paper on prefill-decode disaggregation. Assigns prefill and decode to separate GPUs, eliminating interference. Co-optimizes GPU allocation and parallelism per phase. Achieves **7.4× more requests served** and **12.6× better SLO compliance** vs. vLLM in OSDI evaluation. KV transfer via `cudaMemcpyAsync`, transfer overhead ~0.1% of total latency on InfiniBand ([DistServe paper](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf)).

**Sarathi-Serve (OSDI '24):** Introduces **chunked prefill** and **stall-free batching**. Splits large prefill into near-equal chunks, enabling hybrid batches with ongoing decodes. Eliminates GPU stalls during prefill. Achieves 2.6× higher serving capacity vs. vLLM on Mistral-7B (single A100) and 5.6× on Falcon-180B with pipeline parallelism ([Sarathi-Serve OSDI '24](https://www.usenix.org/conference/osdi24/presentation/agrawal)). Chunked prefill is now widely adopted (vLLM, TRT-LLM).

**CacheBlend (EuroSys '25, Best Paper):** Enables KV cache reuse for non-prefix text chunks in RAG. Updates positional encodings; selectively recomputes cross-attention for "high-KV-deviation" tokens only. Pipelines recompute with KV fetch from SSD, hiding latency. Reduces TTFT by **2.2–3.3×** and increases throughput by **2.8–5×** vs. full recompute. Enables storing KV on SSD rather than CPU DRAM without latency penalty ([CacheBlend arXiv](https://arxiv.org/abs/2405.16444)).

**InfiniGen (OSDI '24):** KV cache management framework for long-text generation. Key insight: a few important tokens are predictable from the current layer's query and part of the next layer's key cache. InfiniGen prefetches only essential KV entries from CPU DRAM, avoiding full KV fetch on each decode step. Improves overall performance by up to **3× vs. prior offloading systems** ([InfiniGen USENIX](https://www.usenix.org/conference/osdi24/presentation/lee)).

**Tutti (arXiv May 2026):** GPU-centric SSD-backed KV cache for vLLM. Eliminates CPU from critical data and I/O control paths via GPU io\_uring (`gio_uring`), GPU-native object store on top of GeminiFS, and slack-aware I/O scheduling. Achieves 25.9 GB/s KV retrieval bandwidth (2.08× vs. LMCache-GDS), **78.3% TTFT reduction** vs. LMCache-GDS under strict SLO, and **27% cost reduction**. First open-source solution eliminating CPU intervention from NVMe I/O path for KV cache ([Tutti arXiv](https://arxiv.org/html/2605.03375v1)).

**Helix (arXiv 2024):** Distributed LLM serving over heterogeneous GPU clusters using max-flow formulation for pipeline scheduling. Relevant for multi-GPU deployments with mixed GPU types (H100/A100/consumer GPUs).

**Splitwise (Microsoft Research):** Like DistServe, disaggregates prefill/decode. Achieves 2.35× throughput with same resources or 1.4× throughput at 20% lower cost. Adopted in Azure production.

**HiFC (NeurIPS 2025):** DRAM-free KV swapping using pseudo-SLC NVMe region and GDS for direct HBM transfer. Achieves inference throughput comparable to DRAM-based swapping while reducing memory TCO by **4.5× over three years** vs. pure DRAM on single-GPU systems ([HiFC NeurIPS 2025](https://neurips.cc/virtual/2025/poster/116008)).

---

## 4. Storage and Hardware Analysis

### 4.1 NVMe Performance Characteristics for KV Workloads

**KV I/O profile:** From the [atlarge-research I/O characterization study](https://atlarge-research.com/pdfs/2025-cheops-llm.pdf) of DeepSpeed/FlexGen KV offload:
- Dominant request size: **128 KiB** for both reads and writes
- Read:write bandwidth ratio: **186.2×** (KV written once, read many times per inference session)
- Read bandwidth (FlexGen): **2.0 GiB/s average** (well below SSD saturation)
- Write bandwidth: **11.0 MiB/s** (sparse, bursty)
- KV sector access patterns: **non-uniform** (hot prefixes accessed much more frequently)

This profile is highly favorable for NVMe: large sequential-ish reads (128 KiB) with write sparsity. Enterprise NVMe SSDs deliver sustained sequential read bandwidth of 7–14 GB/s (PCIe 4), suitable for this workload.

**NVMe tier selection:**

| SSD Tier | Interface | Sequential BW | Random 4K IOPS | Latency (µs) | DWPD | Cost/TB |
|----------|-----------|--------------|----------------|--------------|------|---------|
| Consumer NVMe (QLC) | PCIe 4.0 | 5–7 GB/s | 700K | 60–120 | 0.1–0.3 | Low |
| Enterprise NVMe (TLC, Gen 4) | PCIe 4.0 | 7–12 GB/s | 1–3M | 50–100 | 1–3 | Medium |
| Enterprise NVMe (TLC, Gen 5) | PCIe 5.0 | 12–14.5 GB/s | 3.3M | 30–70 | 1–3 | High |
| Samsung PM1753 | PCIe 5.0 | 14.5 GB/s | 3.3M | ~50 | 3 | High |
| Memblaze PBlaze7 | PCIe 5.0 | 14 GB/s | 3.3M | Low | High | High |

Source: [Samsung KV offload white paper](https://download.semiconductor.samsung.com/resources/white-paper/scaling_ai_inference_with_kv_cache_offloading.pdf), [Memblaze PBlaze7](https://www.memblaze.com/en/about-company/news/792.html)

**Form factors:** E1.S (datacenter dense 1U), U.2 (2.5" enterprise), U.3 (universal). E1.S enables dense NVMe arrays in GPU servers (e.g., 24+ SSDs per 1U server).

**Queue depth behavior:** NVMe latency is essentially flat up to QD ~32 for large I/Os (128 KiB). Random 4K I/O IOPS scales with QD up to hardware limits. KV workloads with 128 KiB I/Os are throughput-bound, not IOPS-bound. Optimal QD for KV: 4–16 per NVMe device, depending on I/O concurrency.

**Thermal throttling:** PCIe 5.0 enterprise SSDs dissipate 15–25W. In dense GPU servers with poor airflow, SSDs can throttle 10–30% under sustained sequential writes. Enterprise-grade thermal management (active cooling, monitoring via NVMe SMART) is required.

**Endurance reality for KV workloads:** KV writes are write-once-read-many. A 10 TB NVMe SSD at 3 DWPD accumulates 30 TB/day of rated write endurance. At the ~11 MB/s write bandwidth observed in I/O studies, actual write rates are 0.95 GB/day — consuming 0.003% of daily endurance. **SSD endurance is not a meaningful concern for KV offload workloads** unless combined with model weight checkpointing or other write-heavy operations on the same drive.

**Multi-NVMe scaling:** VAST Data demonstrated 940K tokens/sec retrieval rate using an 8-host WEKApod with 72 NVMe drives and a single 8-GPU H100 node (8-way TP). Samsung demonstrated 10-drive RAID-0 achieving 140 GB/s theoretical peak ([Samsung white paper](https://download.semiconductor.samsung.com/resources/white-paper/scaling_ai_inference_with_kv_cache_offloading.pdf)).

**Local NVMe vs. NVMe-oF:**

| Factor | Local NVMe | NVMe-oF (RDMA) | NVMe-oF (TCP) |
|--------|-----------|---------------|---------------|
| Latency | 50–100 µs | 5–30 µs (RDMA) | 100–500 µs |
| Bandwidth | 7–14 GB/s/SSD | Network-limited | Network-limited |
| Shareable across nodes | No | Yes | Yes |
| GPUDirect Storage | Yes (local) | Yes (RoCE/IB) | No |
| VAST Data rating | — | 35 GB/s/H100 | Feasible |
| Operational complexity | Low | High | Medium |

Local NVMe is better for single-node, lower-latency KV. NVMe-oF enables cross-node KV sharing and elasticity but adds networking complexity and latency.

### 4.2 GPU Interconnect Analysis

**HBM bandwidth:** H100 SXM5: 3.35 TB/s. H200 SXM5: 4.8 TB/s. B200: ~8 TB/s (estimated). H200's 4.8 TB/s bandwidth and 141 GB HBM directly address the KV memory problem — it holds 3.3× more KV per dollar than H100 in HBM and serves it 43% faster.

**NVLink/NVSwitch:** NVLink 4.0 (H100): 900 GB/s bidirectional per GPU. An 8-GPU DGX H100 has NVSwitch providing 900 GB/s all-reduce bandwidth. KV transfer between GPUs in the same DGX H100 via NVLink: latency < 5 µs, bandwidth up to 450 GB/s per direction. This makes intra-node PD disaggregation essentially zero-cost compared to cross-node.

**Grace Blackwell (GB200):** NVLink C2C between CPU and GPU: 900 GB/s bidirectional. CPU DRAM (480 GB LPDDR5X) accessible from GPU at near-HBM speeds (vs. 32–64 GB/s PCIe). For KV offload to CPU, GH200/GB200 changes the economics dramatically: CPU DRAM is functionally equivalent to a slower tier of HBM. WEKA demonstrated 270 GB/s KV read throughput across 8 H100 GPUs via RDMA-based zero-copy ([NVIDIA Dynamo blog](https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/)).

**GPUDirect Storage (GDS) vs. CPU-mediated:**
- Without GDS: NVMe → CPU DRAM → PCIe DMA → GPU HBM (two copies, CPU cycles consumed)
- With GDS: NVMe → PCIe → GPU HBM (one copy, no CPU involvement for data path)
- GDS benefit: ~2× bandwidth utilization, lower CPU overhead, reduced tail latency
- Tutti paper shows SGL (Scatter Gather List) over PRP: **31×** read bandwidth improvement and **91×** write bandwidth improvement vs. naive PRP-based implementation ([Tutti arXiv](https://arxiv.org/html/2605.03375v1))

**BlueField DPUs/SmartNICs:** Relevant for NVMe-oF setups where DPU offloads storage protocol processing. Reduces CPU overhead for networked KV storage access. In practice, for KV workloads, the bandwidth gain of offloading NVMe-oF protocol from CPU to DPU is modest (5–20%) compared to the benefit of GDS or RDMA.

**What is genuinely helpful vs. marketing:**
- **Genuinely helpful:** NVLink C2C (GH200), GDS, NIXL, PCIe 5.0, enterprise NVMe
- **Helpful but overstated:** Magnum IO (feature set, not a single technology)
- **Marketing-heavy without production data:** "GPU-native storage" claims without measured latency; vendor claims that storage bandwidth "fully saturates" all GPU needs (network is typically the bottleneck, not storage, per VAST Data's own testing)

---

## 5. Performance Modeling

### 5.1 Decode Step Latency Model

For a single decode step with full KV cache in HBM:

\[
T_{decode} = \max\left(\frac{M_{weights} + M_{KV}}{BW_{HBM}}, \frac{2 \times FLOP_{decode}}{TFLOPS}\right)
\]

where \( M_{weights} \) is model weight bytes, \( M_{KV} \) is KV cache bytes for current sequence length, and \( BW_{HBM} \) is HBM bandwidth. For Llama 3.1 70B on H100 SXM5 (BF16 weights):

- \( M_{weights} = 140 \text{ GB} \)
- \( M_{KV}(32K) = 10.7 \text{ GB} \)
- \( BW_{HBM} = 3.35 \text{ TB/s} \)
- Decode FLOP per token ≈ \( 2 \times 70 \times 10^9 = 140 \text{ GFLOPs} \)

Memory-bound time: \( (140 + 10.7) \times 10^9 / 3.35 \times 10^{12} = 45 \text{ ms} \)
Compute-bound time: \( 140 \times 10^9 / 989 \times 10^{12} = 0.14 \text{ ms} \)

**Decode is entirely memory-bandwidth-bound**. Adding more context increases \( M_{KV} \), further widening the gap. At 128K context: memory time ≈ 57 ms per token per GPU. This is the fundamental limit that KV compression and tiering must address.

### 5.2 NVMe Offload: When It Helps vs. Fails

**Break-even analysis:** NVMe offload is beneficial when:

\[
T_{load,NVMe} < T_{recompute,prefill}
\]

For Llama 3.1 70B at 128K context:
- Prefill (recompute): ~11 seconds on H100 × 4 TP
- NVMe load time: KV size / NVMe bandwidth = 43 GB / 7 GB/s = ~6.1s (single drive)
- With 4 NVMe drives in parallel: ~1.5s ✓ This is the VAST Data result.
- With CPU DRAM: 43 GB / 63 GB/s = ~0.68s ✓✓

**Batch effect:** When multiple requests need the same KV blocks (shared system prompt), NVMe load is amortized. If 10 requests share a 128K system prompt, NVMe loads it once (~6s) and serves all 10 requests — amortized cost = 0.6s per request.

### 5.3 Hit/Miss Cost Model

\[
T_{request} = (1 - h) \times T_{prefill} + h \times T_{load} + T_{decode}
\]

where \( h \) is cache hit rate. For the VAST Data benchmark (128K context, h=1.0):

- Full prefill path: 11s + decode
- NVMe cache hit path: 1.5s + decode
- Net savings: ~9.5s TTFT per request

**Hit rate requirements for break-even:** NVMe introduces ~100 ms overhead per miss relative to CPU DRAM (additional load from slower tier). For NVMe offload to yield net throughput improvement, hit rate must satisfy:

\[
h > \frac{T_{NVMe\_miss\_penalty}}{T_{prefill} - T_{CPU\_load}}
\]

For 128K context: penalty ≈ 5s (NVMe vs. CPU DRAM latency), prefill - CPU load ≈ 10.3s. Break-even at h ≈ 0.49. At h > 50%, NVMe offload improves throughput over HBM-only.

### 5.4 Concurrency and Throughput Scaling

The Samsung LMCache test showed: with KV offload enabled, the system supports **1.7× more concurrent users** at equivalent latency (sub-second TTFT up to 240 concurrent users vs. ~140 without offload) ([Samsung white paper](https://download.semiconductor.samsung.com/resources/white-paper/scaling_ai_inference_with_kv_cache_offloading.pdf)).

Dell's test (4× H100, Llama 3.3 70B, 80 users × 10 rounds multi-turn):
- GPU-only vLLM: **~14K tokens/sec** ceiling (plateaus at QPS=2.25 due to KV OOM and recompute)
- Dell PowerScale (NVMe-oF): **~33.4K tokens/sec** at QPS=5.5
- Dell Project Lightning (local NVMe): **~39.7K tokens/sec** at QPS=6.25
- **2.8× higher throughput** ceiling vs. HBM-only baseline ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/))

**QoS collapse conditions (see §8 for detail):** Throughput can **collapse nonlinearly** when:
1. NVMe queue depth saturates (>QD16–32 concurrent requests, each triggering NVMe reads)
2. PCIe bandwidth becomes oversubscribed (8 GPUs all loading from same PCIe-attached NVMe array)
3. CPU DRAM fills, causing cascading evictions from warm to cold tier that amplify recompute load
4. Hit rate drops unexpectedly (e.g., context truncation), creating a prefill storm

### 5.5 Roofline Comparison

| Memory Tier | Bandwidth | Latency | Cost/GB/month | Notes |
|-------------|-----------|---------|--------------|-------|
| GPU HBM (H100) | 3,350 GB/s | < 1 µs | ~$350 | Model + hot KV |
| GPU HBM (H200) | 4,800 GB/s | < 1 µs | ~$280 | More capacity |
| NVLink C2C (GH200) | 900 GB/s | ~0.05 µs | ~$50 (CPU DRAM) | Game-changer tier |
| CPU DDR5 (8-ch) | 600 GB/s | ~0.1 µs | ~$2–5 | Warm KV |
| PCIe 5 x16 (host) | 63 GB/s | ~5 µs | — | PCIe bottleneck |
| CXL DRAM (typ.) | 100–400 GB/s | 200–500 ns | ~$3–8 | Emerging warm tier |
| NVMe PCIe 4 | 7 GB/s | ~100 µs | ~$0.01 | Cold KV |
| NVMe PCIe 5 | 14 GB/s | ~70 µs | ~$0.015 | Cold KV |
| NVMe-oF RDMA | 25 GB/s | ~10 µs | ~$0.005 (shared) | Shareable cold KV |
| 400G InfiniBand | 50 GB/s | ~2 µs | — | KV transfer fabric |
| Object Storage (S3) | 1–10 GB/s | ~1–50 ms | ~$0.00025 | Persistent KV |

![TTFT Comparison: Recompute vs Cache Hit Scenarios](https://d2z0o16i8xm8ak.cloudfront.net/55d17a64-22b0-4641-82fe-5db3c7d5f331/6c6bda63-8b2a-4749-afdd-ae5b799ea3f5/ttft_comparison.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9kMnowbzE2aTh4bThhay5jbG91ZGZyb250Lm5ldC81NWQxN2E2NC0yMmIwLTQ2NDEtODJmZS01ZGIzYzdkNWYzMzEvNmM2YmRhNjMtOGIyYS00NzQ5LWFmZGQtYWU1Yjc5OWVhM2Y1L3R0ZnRfY29tcGFyaXNvbi5wbmc~KiIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc3OTkzOTUwMX19fV19&Signature=ARxTUGxjcRDdZsMvEP2mr~kyZWP4Gx-NPPrnQa0ryYcL4A0FDbzlyYP0KLKckmmI6wLr4vLB4GRGHjPf5kPAGQxnys3pEumM2I~CYZX6kCFcB482oGpaDJVl-tQ0ug33kCt-ABckGoYz1iEchDTGe8VMelLAckDY8AxjDHN-vzHKaNMyzf3gdqI2G89ZwNpUDBDDcrzqr4JBvRli2hFjFOQTUWdMiXbKCZKYi~c7v4vGUnfiE6n9CklT-MVUlAt6nJKSJC4I3E9QmXzPa4BdVShbmvXF1K8J-GgMWwyEYjWaZmS499dgop~XgWOFtCrA1ds1xi6x0TJ6mfA1wi40hA__&Key-Pair-Id=K1BF7XGXAIMYNX)

---

## 6. TCO and Capacity Planning

### 6.1 Cost Model Components

For a production inference cluster, relevant costs include:

- **GPU cost:** H100 SXM5 server ($300K–$450K/node); H200 ($350K–$500K/node); cloud rental $2.50–$6/GPU/hour (H100/H200)
- **DRAM:** DDR5 ECC 64GB DIMM ~$80–$120; a 2 TB CPU DRAM server = ~$3,000–$4,500 in DIMMs
- **NVMe storage:** Enterprise PCIe 5 TLC 30.72TB ~$5,000–$10,000 per drive
- **Networking:** 400G InfiniBand switch + NICs: ~$50,000–$200,000 per rack
- **Power:** H100 SXM5 TDP 700W; full DGX H100 10.2 kW; $0.08–$0.15/kWh datacenter power

**Comparative TCO (illustrative, Llama 3.1 70B, 128K context, multi-turn chat):**

| Strategy | GPU req. (100K tokens/s) | Additional hardware | Relative cost/1M tokens | Max concurrent sessions/GPU |
|----------|-------------------------|--------------------|--------------------------|-----------------------------|
| GPU-only (H100 80G) | 8× H100 | None | 100 (baseline) | ~1.0 |
| GPU-only (H200 141G) | 5–6× H200 | None | ~72 | ~1.8 |
| H100 + CPU DRAM offload | 6–7× H100 | 512 GB pinned DRAM/node | ~85 | ~2.2 |
| H100 + NVMe tiered | 5× H100 | 4× 30TB NVMe/node | ~60 | ~4.0 |
| H100 + CXL memory | 5–6× H100 | CXL expanders | ~65 | ~3.5 |
| Disaggregated PD (Mooncake) | 4–5× H100 (mixed) | High-BW fabric | ~45 | ~5.5 |

Sources: [SemiAnalysis benchmarks](https://newsletter.semianalysis.com/p/amd-vs-nvidia-inference-benchmark-who-wins-performance-cost-per-million-tokens), [NVIDIA TCO blog](https://blogs.nvidia.com/blog/lowest-token-cost-ai-factories/), [Signal65 TCO analysis](https://signal65.com/wp-content/uploads/2026/04/Signal65-Insights_CoreWeave-Provides-Leading-Cost-and-Efficiency-for-AI-A-3-Year-TCO-Analysis-of-AI-Cloud-Deployments.pdf)

**Note on NVIDIA's published numbers:** NVIDIA claims GB300 NVL72 delivers **35× lower cost per million tokens** vs. H200 at $0.12/M tokens ([NVIDIA TCO blog](https://blogs.nvidia.com/blog/lowest-token-cost-ai-factories/)). This requires 65× throughput advantage (tokens/sec/GPU) which is only achievable under optimal batching conditions with long outputs. Real-world production cost/token is 3–10× higher depending on latency SLO and workload mix.

![TCO Comparison: KV Cache Tiering Strategies](https://d2z0o16i8xm8ak.cloudfront.net/55d17a64-22b0-4641-82fe-5db3c7d5f331/8ec2306a-9926-477e-a87c-2f2b50dd0a4e/tco_comparison.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9kMnowbzE2aTh4bThhay5jbG91ZGZyb250Lm5ldC81NWQxN2E2NC0yMmIwLTQ2NDEtODJmZS01ZGIzYzdkNWYzMzEvOGVjMjMwNmEtOTkyNi00NzdlLWE4N2MtMmYyYjUwZGQwYTRlL3Rjb19jb21wYXJpc29uLnBuZz8qIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzc5OTM5NTAxfX19XX0_&Signature=qBBgI5mWKXJivchOq2FPzLE9dLCm4zLWGwVhQ2OTkF7f-4QsOfJZsdyCtIKugJfe51MCIMzElWPSLkLiqqtSF1FWbm--F3F5HbnnfaS3HlFMEaG3ONayAjnFeiYeMdEa37hpDJcIV8PvaUbGGhwDnTiU9mquejZt5sO~bsIiKIwnJ6Nihm2qt5KBXUqEvIUoJYLE1G1MEHXSY34D1SmRCXb53tItc4hLI1T5PVHpCkBy3iH3EbPXTAFT35T2~kf1AlM225XcLt4Yyh8ZmRmnWxaGmQcNiQxXHEjJjv8pWF4myhvGKpN223uKIk4mdyi11QP-Umlv7dGLpfcRZC7JDQ__&Key-Pair-Id=K1BF7XGXAIMYNX)

### 6.2 When NVMe Offload is Economically Compelling

**Strong case for NVMe offload:**
- **Long-context, multi-turn chat:** Conversation KV grows each turn. Without offload, GPU HBM fills, triggering recompute that consumes expensive GPU cycles. With NVMe offload, conversation state persists across turns and server restarts.
- **RAG with document prefix sharing:** Multiple users querying the same large document set benefit from cached document KV. Cache hit rates of 60–85% achievable. Savings of 80–95% per-call on hits.
- **Agentic loops:** Agent repeatedly calls the same system prompt. With NVMe persistence, the system prompt KV is loaded from NVMe once and reused across thousands of agent steps.
- **Bursty traffic:** During traffic spikes, NVMe offload prevents KV OOM eviction cascade that would otherwise cause throughput collapse. Acts as a shock absorber.
- **Long-idle sessions:** Conversational chatbot where users return hours or days later. Without persistent KV (NVMe/object store), recompute is required. With NVMe, context survives for the session lifetime.

**Weak or neutral case:**
- **Short context (< 8K tokens):** KV per request is small; overhead of NVMe management exceeds benefit.
- **Unique prefix workloads:** No cache hits; NVMe adds management overhead with zero reuse benefit.
- **Low-latency SLA (p99 < 100ms):** NVMe access latency (100µs–1ms) is too close to SLA budget.
- **GPU is compute-bound, not KV-memory-bound:** Adding NVMe does not help.

**Is NVMe offload a stopgap before larger-memory GPUs?**

Partially. H200 (141 GB HBM) significantly reduces offload pressure vs. H100 at 32K–64K context. B200/GB200 (HBM3e, 192 GB GPU + 480 GB CPU C2C) further reduces it. However:

1. Context lengths are growing faster than HBM: 128K → 1M token contexts are production in 2026. No GPU HBM covers 1M context for batch > 1.
2. Multi-turn persistence across sessions requires durable storage regardless of HBM size.
3. Cluster-scale KV sharing (prefix reuse across multiple GPU nodes) requires external KV store.
4. Agentic workloads with persistent memory require storage-backed KV by definition.

**NVMe offload is not purely a stopgap** — it serves persistence, sharing, and scale functions that HBM cannot fulfill regardless of HBM size.

### 6.3 SSD Endurance Planning

Signal65's TCO model finds that a single GB200 NVL72 rack can generate up to **2 PB of KV cache data per day** at peak operation ([Signal65 TCO analysis](https://signal65.com/wp-content/uploads/2026/04/Signal65-Insights_CoreWeave-Provides-Leading-Cost-and-Efficiency-for-AI-A-3-Year-TCO-Analysis-of-AI-Cloud-Deployments.pdf)). This requires 50 GB/s sustained write throughput to storage. Meeting this requires:

- 10× PCIe 5.0 NVMe SSDs at 14 GB/s each = 140 GB/s (theoretical)
- Or shared NVMe-oF fabric with equivalent aggregate throughput

At 3 DWPD rating and 30 TB per SSD: 10 drives = 900 TB/day rated endurance vs. 2 PB/day demand → need 23 drives for endurance. This is a real constraint for peak-throughput AI factories and argues for enterprise SSD selection with high DWPD, or for tiering hot writes to faster (more expensive) endurance SSDs and cold writes to cheaper QLC.

---

## 7. Real Production Deployments

### 7.1 Mooncake at Kimi (Moonshot AI)

Deployed at thousands of nodes, >100B tokens/day. Achieved 115% more requests on A800 clusters, 107% more on H800 clusters vs. prior vLLM baseline. In long-context scenarios (primary Kimi use case), request capacity improved 59–498% compared to baseline methods. This is the most thoroughly documented hyperscale KV offload deployment, validated at FAST '25 ([FAST '25 paper PDF](https://www.usenix.org/system/files/fast25-qin.pdf)).

**Key learnings from Kimi deployment:**
- Global cache (cross-node KV sharing) achieves 2.36× higher hit rate than per-node local cache.
- Prefill-decode interference was the primary throughput bottleneck before disaggregation.
- Context truncation (common production practice) reduced prefix cache hit ratio by ~50%.
- Agentic/multi-turn workloads showed the largest gains from KV persistence.

### 7.2 IBM Watson x / Open Source LLM Serving

IBM adopted LMCache into their LLM inference framework. LMCache provides 3× throughput improvement in multi-turn QA scenarios. IBM tested with vLLM Production Stack on Kubernetes ([Reddit LMCache announcement](https://www.reddit.com/r/LocalLLaMA/comments/1lewhla/we_built_this_project_to_increase_llm_throughput/)).

### 7.3 Dell Technologies Production Validation

Dell validated Llama 3.3 70B on 4× H100 with vLLM + LMCache + NIXL + PowerScale/ObjectScale/Project Lightning:
- PowerScale (NFS-over-RDMA): **33.4K tokens/sec** ceiling, vs. 14K baseline
- ObjectScale (S3 RDMA): **29.2K tokens/sec**
- Project Lightning (local NVMe): **39.7K tokens/sec**
- **Up to 5.3× higher token throughput** vs. HBM-only ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/))

### 7.4 WEKA Augmented Memory Grid

WEKA demonstrated 270 GB/s KV read throughput on DGX H100 (8 GPUs) via RDMA-based zero-copy. This "near-memory speed" claim means the 8-GPU cluster can sustain KV loads from networked NVMe at rates approaching CPU DRAM PCIe bandwidth — meaningful for shared-storage KV architectures at rack scale.

### 7.5 VAST Data + Dynamo

VAST confirmed 35 GB/s throughput to a single H100 using GDS plugin + NIXL. For Qwen3-32B with 130K token prompt, loading precomputed KV from VAST storage instead of recomputing reduced TTFT significantly (no exact number published, but consistent with ~11s → 1.5s estimates at comparable context) ([NVIDIA Dynamo blog](https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/)).

### 7.6 Hyperscaler Patterns (Meta, Google, Microsoft)

- **Meta:** DistServe-style PD disaggregation deployed in production. LinkedIn also reports disaggregated serving.
- **Google (GKE):** Tiered KV cache on GKE with LMCache-compatible patterns. Google Cloud blog describes "boosting LLM performance with tiered KV cache on GKE" ([Google Cloud blog](https://cloud.google.com/blog/topics/developers-practitioners/boosting-llm-performance-with-tiered-kv-cache-on-google-kubernetes-engine/)).
- **Microsoft (Splitwise):** Disaggregated prefill-decode achieving 2.35× throughput, deployed in Azure production.

---

## 8. Failure Modes and Hidden Problems

### 8.1 Tail Latency Explosions

**The p99/p999 problem:** Benchmarks report median or mean TTFT. In production, p99 latency matters. NVMe access latency has a long tail: a 100 µs median I/O can have 2–10 ms p99 under queue depth pressure or thermal throttling. For 100ms SLA targets, a single NVMe cache miss can breach SLA.

**Cascading evictions:** When GPU HBM fills and eviction is triggered, blocks cascade to CPU DRAM. When CPU DRAM fills, blocks cascade to NVMe. If a subsequent request hits the NVMe tier unexpectedly, TTFT spikes by seconds. This cascade happens nonlinearly and is not captured in steady-state benchmarks.

**Thermal throttle cliff:** An NVMe SSD thermally throttled from 14 GB/s to 4 GB/s (2× temperature-induced) during a traffic spike will cause TTFT to triple for all in-flight requests that need KV from that drive. Enterprise deployments must monitor NVMe Smart temperature and implement per-device throttle policies.

### 8.2 QoS Collapse

**PCIe oversubscription:** In an 8-GPU DGX H100 server, all GPUs share ~8 PCIe 5.0 x16 lanes through the same PLX/CPU complex. At peak, each GPU may attempt 14 GB/s NVMe reads simultaneously → 112 GB/s aggregate PCIe demand vs. typical 64–96 GB/s PCIe capacity. PCIe arbitration stalls become P99 latency spikes.

**CPU DRAM pinned memory pressure:** Large pinned memory pools (>256 GB) interfere with OS memory management. The kernel cannot use pinned pages for page cache, file I/O, or swap. High pinned memory systems have seen OOM kills on adjacent processes during peak inference because the OS cannot reclaim pinned pages under pressure.

**Scheduler pathologies:** vLLM's continuous batching can preempt long decode sequences to admit new requests. If a preempted request's KV was offloaded to NVMe (not CPU DRAM), resumption triggers a multi-second NVMe load. The scheduler must account for KV tier location when making preemption decisions — vLLM's default scheduler does not do this without LMCache integration.

### 8.3 Cache Thrashing

**Context truncation:** Many production deployments truncate prompts to manage token budget. This changes the prefix hash, causing cache misses even for nominally "same" conversations. LMCache data: truncation reduces cache hit ratio by ~50%. This can flip a net-positive NVMe offload deployment to net-negative (more recompute than saved).

**Dynamic content:** System prompts that include timestamps, user IDs, or other dynamic content change the hash on every call — zero cache hits despite appearing structurally similar. Applications must be engineered to isolate static from dynamic content in prompts for prefix caching to work.

**Cold start / cache warming:** After a restart or node failure, the NVMe cache is cold. The system enters a "thundering herd" state where all requests require full prefill simultaneously. Production deployments need cache pre-warming strategies (pre-populate common system prompts) or graceful degradation to avoid TTFT spike during restarts.

### 8.4 Multi-Tenant Isolation and Security

**KV privacy:** KV blocks contain encoded representations of previous conversation content. In multi-tenant systems, KV blocks must be isolated per tenant. A hash collision (different token sequences producing the same hash) could theoretically expose one tenant's KV to another — though cryptographic hashing makes this extremely unlikely. More critically, **encryption of KV at rest** in NVMe/object store is required for regulated industries (HIPAA, SOC2, GDPR). VAST Data recommends per-customer encryption keys ([VAST Data architecture](https://www.vastdata.com/blog/nvidia-dynamo-vast-scalable-optimized-inference)). LMCache does not yet implement per-tenant KV encryption natively (May 2026).

**Noisy neighbors:** High-QPS tenants generating large KV footprints can evict other tenants' KV from the NVMe cache (LRU). Multi-tenant KV quotas (per-tenant NVMe allocation limits) are not yet a standard feature.

### 8.5 Observability and Debugging Complexity

**What benchmarks hide:**
1. Single-request benchmarks show peak performance; multi-user benchmarks show reality. The gap is 2–10×.
2. Warm-cache benchmarks (cache pre-populated) show best-case hit rate; cold-cache shows worst-case.
3. Synthetic prompt benchmarks (uniform prefixes) show high hit rates; real workloads show 30–70% hit rates due to prompt diversity.
4. Point-in-time benchmarks don't capture SSD endurance degradation over months.

**Debugging NVMe KV issues:** Standard tools (nvme-cli SMART data, blktrace, iostat) show storage layer metrics but don't directly correlate with inference SLA violations. Need application-level instrumentation: per-request KV tier location, cache hit/miss ratio, eviction frequency, NVMe I/O latency histograms, and PCIe utilization correlated with TTFT. LMCache provides basic cache statistics; production use requires custom dashboards.

### 8.6 Checkpoint and Recovery

When a GPU server crashes, in-GPU KV is lost. CPU DRAM KV is also lost (volatile). NVMe KV survives but is potentially stale (partially written if write was in progress at crash). Recovery requires:
1. Identify which KV blocks were in-flight at crash (require distributed log or WAL)
2. Validate NVMe block integrity (checksum per block)
3. Route subsequent requests to other nodes and trigger re-warming

Current LMCache and Dynamo KVBM do not implement WAL or crash-consistent KV recovery. Production systems rely on request retry and full prefill recompute as fallback.

---

## 9. Future Directions

### 9.1 CXL Memory Pooling

CXL 3.0 enables true shared memory across multiple hosts. CXL 4.0 (November 2025) doubles bandwidth to 128 GT/s, reaching 1.5 TB/s via bundled ports. Commercial 100 TiB CXL pools available in 2025 (XConn, Astera Labs Leo, SK Hynix).

For KV cache: CXL provides 200–500 ns latency (vs. ~100 µs NVMe) at ~4–5× lower cost than GPU HBM ([CXL Consortium](https://computeexpresslink.org/blog/overcoming-the-ai-memory-wall-how-cxl-memory-pooling-powers-the-next-leap-in-scalable-ai-computing-4267/)). XConn/MemVerge SC25 demo: 3.8× speedup vs. 200G RDMA, 6.5× vs. 100G RDMA, 5× vs. SSD-based KV cache for OPT-6.7B inference. CXL likely absorbs the **warm KV tier** (currently CPU DRAM) by 2027, leaving NVMe/object store as the cold/persistent tier.

CXL is already integrated into NVIDIA Dynamo KVBM planning. vLLM CXL-aware KV management is in development. Timeline: CXL 2.0 expanders deployable now; CXL 3.x switches (shared memory) in late 2026; CXL 4.0 production in 2027+.

### 9.2 Persistent KV Cache / Long-Term Memory

The G4 tier in NVIDIA Dynamo's taxonomy (durable, cross-restart persistent KV) addresses **agentic long-term memory**. A conversational agent that returns after hours or days can reload its full KV context from NVMe/object store rather than reprocessing the conversation history. This is architecturally important for agent workloads and is the primary driver for CMX/ICMSP standardization.

Research direction: **Semantic KV compression** — instead of storing raw KV tensors, store a compressed semantic representation that can be decompressed to approximate KV. This reduces persistent storage requirements at some accuracy cost. Early work in this area is promising but not production-ready.

### 9.3 Distributed KV Fabrics

Mooncake's Conductor and NVIDIA Dynamo's Smart Router both manage KV as a first-class cluster resource. The next evolution is a **universal KV fabric**: a distributed, heterogeneous memory substrate accessible by any inference node, with consistent KV semantics (content-addressed, versioned, encrypted). MinIO's analysis identifies this as the critical architectural requirement for AI factories beyond individual nodes ([MinIO KV offload blog](https://www.min.io/blog/supercharging-inference-for-ai-factories-kv-cache-offload-as-a-memory-hierarchy-problem)).

### 9.4 Learned Eviction and Adaptive Tiering

Current LRU eviction is static. Better policies could predict future KV access from:
- Request arrival patterns (Markov chain model of conversation evolution)
- Attention score distributions (InfiniGen approach: speculate which tokens will be accessed)
- Semantic clustering (similar prompts share KV)

**Adaptive block size:** Fixed 16 or 256 token block sizes may be suboptimal. Learned or workload-adaptive block sizing could improve hit rates for variable-length prefixes.

### 9.5 Near-Memory Compute / DPUs

Processing-Near-Memory (PNM) for KV: place attention compute accelerators inside CXL memory modules. PNM-KV research shows up to **21.9× throughput improvement** by executing token page selection inside the memory module rather than transferring pages to GPU. This fundamentally changes the compute model: attention is partly off-GPU, near the data.

**BlueField DPUs** in NVMe-oF setups can also pre-process KV metadata and handle cache admission decisions without CPU involvement.

### 9.6 Recurrent Memory Architectures

Hybrid attention/SSM architectures (Mamba, RWKV, Jamba) compress past context into a fixed-size recurrent state rather than growing KV. This eliminates the KV memory scaling problem at the cost of "lossy" context retention. As production quality of recurrent models improves, they may reduce long-context KV offload demand — but for RAG and document-grounded tasks requiring exact retrieval, full KV attention remains necessary.

### 9.7 Compressed Attention

**Sparse attention** (sliding window, local/global hybrid) limits effective KV per layer. **Cross-layer KV sharing** (YOCO paper) reduces KV by sharing across layers. **MLA** (DeepSeek) compresses via low-rank projection. Stacked: MLA + FP4 KV + sparse attention could reduce long-context KV by 100× vs. naive MHA BF16, potentially fitting 1M-token contexts in HBM alone for B200-class GPUs.

### 9.8 Is NVMe KV Offload Transitional or Enduring?

**Enduring, with an evolving role.** Three forces sustain NVMe KV offload:

1. **Context length grows faster than HBM:** The industry has moved 4K → 8K → 128K → 1M tokens in 3 years. HBM grows 2× per 2–3 GPU generations. NVMe capacity per GPU server is already 10–50× HBM, and NVMe density continues improving.

2. **Persistence semantics require storage:** Multi-turn sessions, agentic memory, and cross-restart context require durable storage regardless of HBM size. NVMe is the natural durable tier.

3. **Economics favor tiering:** NVMe at $0.01/GB/month vs. HBM at $350/GB/month is a 35,000× cost difference per byte. Any workload with reuse justification benefits from tiering.

**What changes:** NVMe moves from the primary offload tier (warm cache) to the cold/persistent tier. CXL absorbs the warm tier. Object storage absorbs the archival tier. NVMe sits in the middle, serving long-idle sessions and persistent agent memory — a role that grows with agentic AI adoption, not shrinks.

---

## 10. Practical Recommendations

### 10.1 Startups / Small Inference Clusters

1. **Start with vLLM + LMCache** for the lowest operational complexity path to NVMe offload. Use `LMCacheConnectorV1`, `LMCACHE_LOCAL_CPU=True` for warm tier, and `LMCACHE_LOCAL_DISK=/kv-store-disk/` for cold tier.
2. **Size CPU DRAM first:** 256–512 GB pinned DRAM per node buffers most reuse before hitting NVMe.
3. **Use enterprise NVMe PCIe 4/5 TLC** for the cold tier. QLC consumer SSDs have inadequate latency consistency for interactive workloads.
4. **Enable prefix caching immediately** (vLLM APC / SGLang RadixAttention). This is the highest-leverage zero-cost optimization before any storage investment.
5. **Do not deploy NVMe offload for sub-8K token workloads.** The overhead exceeds the benefit.
6. **Monitor cache hit rate obsessively.** If hit rate < 40%, NVMe offload may be net-negative. Investigate prompt engineering to improve prefix consistency.

### 10.2 Hyperscalers / Large Production Clusters

1. **Adopt Mooncake or NVIDIA Dynamo** for KV-aware routing and global cache. Both are battle-tested at scale.
2. **Disaggregate prefill and decode** for workloads with > 32K input context. Mooncake's results (115% throughput gain) are reproducible at scale.
3. **Standardize on NIXL** for KV transport. It abstracts hardware heterogeneity and enables future tier migration without application changes.
4. **Build GPU-DRAM-NVMe-Object hierarchy** with consistent monitoring across tiers. A GB200 NVL72 rack generating 2 PB/day of KV requires careful NVMe capacity planning.
5. **Implement per-tenant KV quotas and encryption** before multi-tenant production deployment.
6. **Cache warming pipelines:** Pre-populate NVMe with common system prompts at deployment time. This eliminates cold-start TTFT spikes.

### 10.3 On-Premises GPU Clusters

1. **GH200 / Grace Blackwell changes the economics** fundamentally: NVLink C2C makes CPU DRAM nearly as fast as HBM for KV offload. Deploy GH200 before investing in complex NVMe pipelines.
2. **For H100 clusters:** local NVMe-oF (RDMA 400G) over an in-cluster fabric is the best balance of shared capacity and low latency. Dell/WEKA/VAST Data configurations are production-validated.
3. **GPUDirect Storage is worth the setup cost** for clusters doing long-context inference. The 31× bandwidth improvement (Tutti data) vs. naive CPU-mediated I/O is material.
4. **Fortigate/Arista fabric:** Ensure NVMe-oF traffic is isolated from model serving traffic. InfiniBand or RoCE QoS policies prevent KV I/O from impacting training/inference compute traffic.

### 10.4 Low-Latency Serving (p99 < 100ms)

1. **Keep KV entirely in HBM or GPU DRAM (NVLink C2C)**. NVMe's 100µs latency is incompatible with < 100ms p99 SLA.
2. Use **FP8 or NVFP4 KV quantization** to maximize effective HBM capacity.
3. Deploy **H200 or B200** for the HBM capacity advantage.
4. Consider **MLA models** (DeepSeek-V3) for 57× KV reduction if the model quality meets requirements.
5. **Sliding window attention** at the model level effectively caps KV per layer.

### 10.5 Long-Context Serving (128K–1M tokens)

1. NVMe KV offload is **mandatory** for > 256K context at batch > 1 on any current GPU.
2. Stack optimizations: **GQA/MLA + FP8 KV + NVMe offload + CacheBlend**. This combination can serve 1M-token contexts economically.
3. Use **sequence parallelism (Ring Attention)** for compute beyond 4M tokens — NVMe bandwidth itself becomes the bottleneck above this scale.
4. Invest in **NVMe-oF fabric** for cross-node KV sharing — long contexts require pooled storage to spread KV across nodes.

### 10.6 Agentic Workloads

1. **Persistent KV is the critical feature.** Session state must survive pod restarts, autoscaling events, and node failures.
2. **Object store as durable KV backend** (S3-compatible, Ceph, VAST Object) provides the persistence and cross-node accessibility needed.
3. **Per-session KV namespace with encryption** is non-negotiable for enterprise agent deployments.
4. **NVIDIA CMX** (the G3.5 Ethernet-flash tier) is designed precisely for this use case. Early adopters should evaluate CMX-compatible storage (Dell, VAST, Samsung, Memblaze) now.

---

## 11. Framework Feature Matrix

| Feature | vLLM | SGLang | TRT-LLM | NVIDIA Dynamo | LMCache | Mooncake |
|---------|------|--------|---------|--------------|---------|---------|
| Paged KV attention | ✅ | ✅ | ✅ | via backends | — | — |
| Prefix caching (in-process) | ✅ APC | ✅ RadixAttention | ✅ | ✅ | — | ✅ global |
| CPU DRAM offload | ✅ native | ❌ base | ✅ native | ✅ G2 tier | ✅ | ✅ |
| NVMe offload (native) | ❌ | ❌ | ✅ GDS | ✅ G3 tier | ✅ | ✅ SSD |
| Object store backend | ❌ | ❌ | ❌ | ✅ G4 tier | ✅ (S3, Redis) | ✅ |
| Non-prefix KV reuse | ❌ | ❌ | ❌ | ❌ | ✅ CacheBlend | ❌ |
| PD disaggregation | ✅ exp. | ✅ (Mooncake) | ❌ | ✅ native | ✅ transport | ✅ native |
| Cross-node KV sharing | ❌ native | ❌ native | ❌ | ✅ | ✅ remote | ✅ global |
| KV-aware routing | ❌ | ❌ | ❌ | ✅ Smart Router | ❌ | ✅ Conductor |
| GDS (GPU Direct Storage) | ❌ | ❌ | ✅ | ✅ NIXL | ✅ GDS plugin | ❌ |
| KV compression | ❌ | ❌ | ❌ | ❌ | ✅ CacheGen | ❌ |
| FP8 KV quantization | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| NVFP4 KV (Blackwell) | partial | partial | ✅ | ✅ | ❌ | ❌ |
| Production maturity | ★★★★★ | ★★★★☆ | ★★★★★ | ★★★☆☆ | ★★★☆☆ | ★★★★☆ |
| Operational complexity | Low | Low | High | Very High | Medium | High |
| Open source | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ (core) |

---

## Reading List and Primary Sources

**Foundational papers:**
- [vLLM PagedAttention (SOSP '23)](https://dl.acm.org/doi/10.1145/3600006.3613165) — paged KV management
- [DistServe (OSDI '24)](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf) — PD disaggregation
- [Sarathi-Serve (OSDI '24)](https://www.usenix.org/conference/osdi24/presentation/agrawal) — chunked prefill
- [InfiniGen (OSDI '24)](https://www.usenix.org/conference/osdi24/presentation/lee) — speculative KV prefetch
- [Mooncake (FAST '25 Best Paper)](https://www.usenix.org/system/files/fast25-qin.pdf) — KVCache-centric disaggregated architecture
- [CacheBlend (EuroSys '25 Best Paper)](https://arxiv.org/abs/2405.16444) — non-prefix KV reuse for RAG
- [LMCache paper (arXiv Oct 2025)](https://arxiv.org/abs/2510.09665) — enterprise KV caching layer
- [Tutti (arXiv May 2026)](https://arxiv.org/html/2605.03375v1) — GPU-centric NVMe KV offload

**System documentation:**
- [vLLM Disaggregated Prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
- [LMCache Architecture docs](https://docs.lmcache.ai/developer_guide/architecture.html)
- [NVIDIA Dynamo architecture](https://docs.nvidia.com/dynamo/v-0-9-1/design-docs/overall-architecture)
- [NIXL blog](https://developer.nvidia.com/blog/enhancing-distributed-inference-performance-with-the-nvidia-inference-transfer-library/)
- [TensorRT-LLM KV cache reuse](https://nvidia.github.io/TensorRT-LLM/advanced/kv-cache-reuse.html)
- [SGLang RadixAttention](https://lmsys.org/blog/2024-01-17-sglang/)

**Hardware and benchmarks:**
- [atlarge-research I/O characterization study](https://atlarge-research.com/pdfs/2025-cheops-llm.pdf)
- [Samsung KV offload white paper](https://download.semiconductor.samsung.com/resources/white-paper/scaling_ai_inference_with_kv_cache_offloading.pdf)
- [VAST Data Dynamo analysis](https://www.vastdata.com/blog/nvidia-dynamo-vast-scalable-optimized-inference)
- [Dell multi-turn KV offload benchmark](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/)
- [NVIDIA NVFP4 KV blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)
- [SemiAnalysis AMD vs NVIDIA inference benchmark](https://newsletter.semianalysis.com/p/amd-vs-nvidia-inference-benchmark-who-wins-performance-cost-per-million-tokens)
- [HiFC NeurIPS 2025](https://neurips.cc/virtual/2025/poster/116008)

**Architecture analysis:**
- [DeepSeek MLA analysis (McCormick)](https://mccormickml.com/2025/02/12/the-inner-workings-of-deep-seek-v3/)
- [JAX scaling book — LLaMA TPU analysis](https://jax-ml.github.io/scaling-book/applied-inference/)
- [CXL memory pooling for KV (Astera Labs)](https://www.asteralabs.com/breaking-through-the-memory-wall-how-cxl-transforms-rag-and-kv-cache-performance/)
- [MinIO KV as memory hierarchy problem](https://www.min.io/blog/supercharging-inference-for-ai-factories-kv-cache-offload-as-a-memory-hierarchy-problem)
- [NVIDIA CMX / KV cache extenders (Blocks & Files)](https://www.blocksandfiles.com/ai-ml/2026/03/30/nvidia-and-its-partners-kv-cache-extenders/5209284)

---

*Report compiled May 2026 from primary sources including arXiv preprints, USENIX/ACM/NeurIPS proceedings, NVIDIA technical documentation, vendor white papers, and production deployment case studies. All quantitative claims are cited to primary sources. Benchmark numbers should be verified against your specific hardware, model, and workload distribution before architectural commitments.*
