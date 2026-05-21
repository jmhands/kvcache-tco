# KV Cache Offload to NVMe: Executive Briefing and Deck Outline

**Audience:** infrastructure leadership, GPU platform owners, inference runtime leads, and datacenter/TCO planners  
**Purpose:** compress the full technical report into decision-ready guidance and a slide narrative.

## Executive Briefing

### Bottom line

NVMe KV-cache offload is worth serious evaluation when the serving workload has long contexts, repeated prefixes, multi-turn sessions, RAG document reuse, or agentic loops where recomputing prefill dominates GPU time. It is not a generic latency accelerator. It is a memory-capacity, persistence, and reuse strategy that trades HBM scarcity for a more complex GPU/DRAM/NVMe/object-store hierarchy.

The strongest argument is economic: recomputing a 128K-token prefix can cost roughly 11 seconds of H100 prefill latency, while loading the same KV from an optimized NVMe-backed cache can be around 1.5 seconds in reported benchmark conditions ([VAST Data](https://www.vastdata.com/blog/accelerating-inference)). The production evidence is also real but workload-dependent: Mooncake reports thousands of nodes, more than 100B tokens/day, and 115% more requests on A800 clusters versus its prior baseline ([USENIX FAST ’25 Mooncake paper](https://www.usenix.org/system/files/fast25-qin.pdf)), while Dell reports up to 5.3× higher token throughput with vLLM + LMCache + NIXL + storage offload versus HBM-only vLLM in its benchmark setup ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/)).

### Why leadership should care

- **GPU utilization:** Long-context inference increasingly wastes expensive accelerators on prefill recomputation and KV-memory pressure rather than forward-pass math. HBM capacity, not peak FLOPs, becomes the limiting resource once context length and concurrency rise.
- **Concurrency:** A single long-context request can consume tens of GB of KV cache on H100-class GPUs. At 128K context, Llama-class 70B serving leaves little room for batching, so concurrency collapses unless KV is quantized, paged, offloaded, or recomputed.
- **Persistence:** HBM cannot preserve conversational or agent state across pod restarts, autoscaling, node failures, or multi-hour idle sessions. Storage-backed KV enables persistent context as an infrastructure primitive.
- **Datacenter economics:** Buying more GPUs or moving from H100 to H200/B200 improves HBM headroom, but it does not solve cross-node KV sharing, persistent session state, or petabyte-scale cold context. NVMe and object storage address those tiers.

### Recommended decision framework

| Question | If yes | If no |
|---|---|---|
| Are contexts usually above 32K tokens? | Evaluate tiered KV immediately. | Start with in-HBM prefix caching and KV quantization. |
| Do requests reuse system prompts, RAG documents, or conversation prefixes? | NVMe/cache reuse can materially reduce TTFT and GPU prefill work. | Offload may add complexity without benefit. |
| Is p99 SLA below 100 ms? | Avoid NVMe in the critical path; keep hot KV in HBM/DRAM/NVLink-C2C tiers. | NVMe can be acceptable if misses are hidden or scheduled. |
| Is traffic bursty or session-oriented? | Persistent KV can prevent recompute storms and improve user-return latency. | Simpler GPU-only or DRAM-only approaches may be enough. |
| Can the team operate storage, NUMA, PCIe, RDMA, and scheduler observability? | Consider LMCache, Dynamo/NIXL, Mooncake-style designs. | Avoid complex storage offload until observability and operational ownership exist. |

### Technology posture

- **Near-term default:** Use vLLM or SGLang prefix caching first. Add LMCache when reuse spans turns, pods, or nodes. This is the lowest-friction path for most teams because vLLM has strong ecosystem maturity and LMCache provides CPU, local disk, remote, and object-store backends ([LMCache architecture docs](https://docs.lmcache.ai/developer_guide/architecture.html)).
- **NVIDIA-heavy stack:** Evaluate TensorRT-LLM and Dynamo/NIXL when peak NVIDIA throughput, GDS, multi-node disaggregation, and GPU-aware KV transport justify higher operational complexity. NVIDIA positions Dynamo and NIXL around disaggregated serving, memory tiering, and KV movement across heterogeneous storage and memory tiers ([NVIDIA Dynamo architecture](https://docs.nvidia.com/dynamo/v-0-9-1/design-docs/overall-architecture), [NVIDIA NIXL blog](https://developer.nvidia.com/blog/enhancing-distributed-inference-performance-with-the-nvidia-inference-transfer-library/)).
- **Hyperscale pattern:** Mooncake-style global KV routing and prefill/decode disaggregation are the most convincing published production architecture for long-context serving, but they require serious scheduler, routing, RDMA/storage, and multi-tenant isolation investment ([USENIX FAST ’25 Mooncake paper](https://www.usenix.org/system/files/fast25-qin.pdf)).
- **Future tiering model:** HBM remains hot, CPU DRAM/CXL becomes warm, NVMe becomes cold/persistent, and object storage becomes durable/shared. NVMe offload is therefore not purely a stopgap; its role shifts from warm-tier memory expansion toward persistent context infrastructure.

### Key risks

- **Tail latency:** NVMe has long-tail behavior under queue-depth pressure, thermal throttling, and PCIe contention. Median TTFT wins can disappear at p99/p999.
- **Cache hit-rate fragility:** Prefix changes, context truncation, prompt randomization, tenant-specific wrappers, and tool-call variation can destroy cache reuse. Mooncake reports that context truncation reduced prefix cache hit ratio by around 50% in production ([USENIX FAST ’25 Mooncake paper](https://www.usenix.org/system/files/fast25-qin.pdf)).
- **PCIe and NUMA traps:** Multi-GPU nodes can oversubscribe PCIe root complexes when several GPUs pull KV from NVMe simultaneously. Poor NVMe/GPU/NUMA placement can turn an architectural win into a latency cliff.
- **SSD endurance:** Large AI-factory workloads can generate PB/day-scale KV writes. A Signal65 model cited in the full report estimates up to 2 PB/day of KV data for a GB200 NVL72 rack, which can exceed the endurance envelope of small SSD counts and force enterprise high-DWPD planning ([Signal65 TCO analysis](https://signal65.com/wp-content/uploads/2026/04/Signal65-Insights_CoreWeave-Provides-Leading-Cost-and-Efficiency-for-AI-A-3-Year-TCO-Analysis-of-AI-Cloud-Deployments.pdf)).
- **Operational complexity:** Once KV becomes distributed state, teams inherit cache consistency, eviction policy, namespace isolation, encryption, quota enforcement, debug tooling, warmup workflows, and failure recovery problems.

### Practical recommendation

For a production evaluation, run a staged bake-off:

1. **Baseline:** vLLM or SGLang with prefix caching, paged attention, FP8 KV where acceptable, and no storage offload.
2. **Warm-tier:** Add CPU DRAM offload and pinned-memory tuning. Measure p50/p95/p99 TTFT, decode throughput, GPU utilization, and cache hit rate.
3. **Cold-tier:** Add LMCache local NVMe with enterprise TLC SSDs. Keep NVMe out of the decode hot path where possible; use it for session persistence and long-prefix reuse.
4. **Shared tier:** Evaluate NIXL, RDMA/NVMe-oF, Dynamo, or Mooncake-style global cache only if cross-node reuse or prefill/decode disaggregation is required.
5. **Go/no-go metric:** Proceed only if cache hit rate stays above roughly 40–60%, p99 TTFT improves under realistic traffic, SSD endurance is budgeted, and operational ownership is clear.

## Slide-Deck Outline

### Slide 1: Title

**KV Cache Offload to NVMe: When Storage Becomes Part of the Inference Memory Hierarchy**

- Subtitle: Long-context LLM serving, GPU economics, and production tradeoffs.
- Speaker note: Frame the topic as memory hierarchy design, not storage marketing.

### Slide 2: The problem

- KV cache grows linearly with sequence length and concurrency.
- Long-context serving turns HBM into the primary bottleneck.
- GPU FLOPs can sit idle because HBM capacity and memory movement limit batching.

**Visual:** stacked bar showing model weights vs. KV cache at 8K, 32K, 128K, and 1M context.

### Slide 3: Why recompute is expensive

- Prefill for long prompts is GPU-expensive.
- Reused KV can avoid repeated prefill for system prompts, RAG documents, and multi-turn sessions.
- Reported 128K example: ~11s recompute versus ~1.5s load from optimized storage-backed KV ([VAST Data](https://www.vastdata.com/blog/accelerating-inference)).

**Visual:** TTFT comparison: recompute path vs. cache-hit path.

### Slide 4: Memory hierarchy model

- HBM: hot, lowest latency, tiny capacity.
- CPU DRAM/CXL: warm, larger capacity, moderate latency.
- Local NVMe: cold, large capacity, latency-sensitive.
- Object storage: durable/shared, persistence tier.

**Visual:** pyramid or ladder: HBM → DRAM/CXL → NVMe → object store.

### Slide 5: When NVMe offload wins

- Long-context ≥32K tokens.
- Multi-turn chat with repeated context.
- RAG workloads with shared document prefixes.
- Agentic loops with stable system/tool prompts.
- Bursty workloads where persistent KV prevents recompute storms.

### Slide 6: When NVMe offload loses

- Short contexts below ~8K tokens.
- Unique-prefix workloads with low hit rates.
- p99 SLA below 100 ms.
- PCIe-oversubscribed 8-GPU nodes.
- Consumer SSDs, QLC latency cliffs, or weak thermal design.

### Slide 7: Framework landscape

| Stack | Best fit | Caveat |
|---|---|---|
| vLLM + LMCache | Lowest-friction production evaluation | Needs hit-rate discipline and storage ops |
| SGLang | Strong in-process prefix reuse | Base NVMe story depends on extensions |
| TensorRT-LLM | Peak NVIDIA performance/GDS path | Higher operational complexity |
| Dynamo + NIXL | NVIDIA multi-node memory tiering | Emerging and complex |
| Mooncake | Hyperscale KV-centric architecture | Requires serious platform investment |

### Slide 8: Production evidence

- Mooncake: thousands of nodes, >100B tokens/day, 115% more A800 requests ([USENIX FAST ’25 Mooncake paper](https://www.usenix.org/system/files/fast25-qin.pdf)).
- Dell: up to 5.3× token throughput with vLLM + LMCache + NIXL + storage offload ([Dell InfoHub](https://infohub.delltechnologies.com/p/scaling-multi-turn-llm-inference-with-kv-cache-storage-offload-and-dell-rdma-accelerated-architecture/)).
- VAST + Dynamo/NIXL: storage-backed KV load path designed around GDS/NIXL integration ([NVIDIA Dynamo blog](https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/)).

### Slide 9: TCO framing

- Compare five options: more GPUs, larger-HBM GPUs, CPU DRAM offload, NVMe tiering, and disaggregated serving.
- Key metric is not just cost/token; it is cost per concurrent long-context session at target p99.
- NVMe is compelling when it raises useful GPU utilization and avoids recompute without breaking tail latency.

**Visual:** cost/concurrency matrix by workload type.

### Slide 10: Failure modes leadership must fund

- Tail latency instrumentation.
- Cache hit/miss tracing.
- Per-tier bandwidth and latency telemetry.
- SSD endurance and thermal monitoring.
- Tenant-aware KV namespaces, quotas, and encryption.
- Recovery logic for lost or corrupted KV tiers.

### Slide 11: Recommended pilot

- Use vLLM + LMCache as the first controlled test path.
- Test three workloads: short chat, 128K RAG, and multi-turn/agent loop.
- Measure hit rate, TTFT p50/p95/p99, tokens/sec/GPU, GPU memory pressure, SSD write rate, and queue-depth latency.
- Gate rollout on realistic trace replay rather than synthetic happy-path benchmarks.

### Slide 12: Strategic conclusion

- NVMe offload is not a universal performance feature.
- It is a durable memory-tiering strategy for long-context and persistent-session inference.
- HBM gets hotter, CXL/DRAM absorbs warm state, NVMe/object store becomes cold/persistent context.
- The right question is not “Can storage replace GPU memory?” but “Which KV state deserves which tier?”

## Appendix: One-Slide Recommendation

**Recommendation:** Run a 4–6 week pilot of vLLM + LMCache with enterprise local NVMe and realistic trace replay before committing to Dynamo/NIXL or Mooncake-style global KV architecture.

**Success criteria:**

- Cache hit rate above 40–60% on target workloads.
- p99 TTFT improves or remains within SLA.
- GPU utilization improves without decode QoS collapse.
- SSD endurance supports peak writes with safety margin.
- Ops team has per-tier observability, alerting, and recovery playbooks.

**Decision:** If the pilot succeeds, expand to shared KV with RDMA/NVMe-oF or NIXL only for workloads that require cross-node reuse or prefill/decode disaggregation. If it fails, prioritize HBM capacity, KV quantization, prompt canonicalization, and prefix-caching hygiene before revisiting storage offload.
