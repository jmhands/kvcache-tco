# KV Cache Offload to NVMe for LLM Inference

## Executive Summary

KV cache offload exists because long-context inference runs into a memory problem before it runs into a math problem. During autoregressive decoding, every generated token needs access to previously computed keys and values, so KV memory grows linearly with live context length and concurrency. Paged-attention runtimes reduce fragmentation, but they do not change the underlying growth law. That is why modern production stacks increasingly treat KV as a tiered memory problem spanning GPU HBM, CPU DRAM, local SSD, and now remote shared storage. citeturn9search0turn6search0turn32search9

For a concrete anchor, Llama 3.1 70B uses Grouped-Query Attention with 80 layers, hidden size 8192, 64 attention heads, and 8 KV heads in public config mirrors; combined with Meta’s model-card statement that Llama 3.1 uses GQA and supports 128K context, that yields a derived BF16 KV footprint of about **320 KiB per token**, or about **39 GiB at 128k tokens** and **305 GiB at 1,000,000 tokens** for a single sequence. That is already beyond the entire HBM budget of a single standard H100, and it is a major fraction of a single H200 even before weights, activations, fragmentation, and scheduler overhead are considered. citeturn36search1turn37search2turn37search6turn31search4turn23search5

A simple but critical implication follows: **naive SSD reads of the whole historical KV on every decode step are not viable for interactive serving**. A single Micron 9550 Gen5 SSD is rated at up to 14 GB/s sequential read, while H200 HBM is 4.8 TB/s and B200-class Blackwell GPUs are in the 8 TB/s range. Even a well-striped SSD pool remains orders of magnitude below HBM bandwidth, so successful NVMe offload has to win through a combination of **partial residency, block paging, overlap, prefetch, reuse, KV quantization, selective fetch, and disaggregation**, not through blind swap behavior. citeturn17search8turn23search5turn23search17turn26search0

The framework landscape has also matured. vLLM now has native CPU KV offload and an LMCache backend; SGLang has hierarchical cache paths and HiCache-oriented benchmark tooling; TensorRT-LLM has paged KV, reuse across requests, host offload, prioritized eviction, and a KV Cache Connector for persistence; NVIDIA Dynamo publicly frames KV as a multi-tier storage problem and uses NIXL to move KV between GPU memory and CPU RAM, local SSDs, or remote storage. LMCache sits across several of these ecosystems as the most visible open component for GPU/CPU/disk/S3 KV reuse. citeturn7search0turn7search2turn8search0turn39view1turn6search0turn6search1turn6search2turn6search6turn32search9turn15search9

Third-party storage vendors are no longer just “storage attached to inference”; they are building explicit KV-aware products. Lightbits positions LightInferra as a KV-cache engine with proactive prefetching and claims materially better TTFT/TPOT and throughput at million-token scale. WEKA frames KV as an “augmented memory grid” problem spanning HBM, RAM, SSD, and shared storage, and has contributed GDS/NIXL-related integration work around LMCache, TensorRT-LLM, and Dynamo. VAST has open-sourced VUA, moved much of its vLLM connector functionality into LMCache’s generic GDS backend, and publicly reports large prefill/context-reuse gains with NIXL plus GPUDirect Storage. citeturn35search0turn35search4turn35search7turn33search12turn33search6turn33search7turn34search1turn34search0turn34search4turn34search20

From a TCO standpoint, NVMe tiering is compelling because **HBM is a performance tier, not a capacity tier**. Using public cloud rental/storage prices as a rough proxy, H100/H200/B200 HBM capacity rents at roughly **$0.03–$0.036 per GB-hour**, while persistent network storage can be around **$0.00007 per GB-hour**, which is a roughly **450–530×** difference in cost per GB-hour. That does not mean every token should go to disk; it means **only reusable or selectively fetched KV should be persisted**, and GPU HBM should be reserved for hot working sets and tail-latency-critical decode. citeturn30view0turn30view1turn30view2turn29view0

The strongest practical recommendation is therefore not “use NVMe offload everywhere.” It is: **use GPU-only for short contexts and low reuse; add CPU DRAM for moderate oversubscription; add NVMe or remote shared KV only when you have either long contexts, high prefix reuse, or bursty traffic that converts storage capacity into avoided GPU overprovisioning.** For 1M-token-class serving, NVMe offload is usually necessary but still insufficient on its own; you also need sparse/selective loading, quantized KV, or disaggregated serving. citeturn26search0turn14search0turn15search0turn16search1

## Why KV Offload Exists

The core accounting is straightforward. For each cached token, a decoder stores both **K** and **V** for every transformer layer. A useful sizing formula is:

\[
\text{KV bytes per token} = 2 \times L \times H_{kv} \times d_{head} \times b
\]

where \(L\) is the number of layers, \(H_{kv}\) is the number of KV heads, \(d_{head}\) is head dimension, and \(b\) is bytes per element. For multi-head attention without GQA/MQA, \(H_{kv}=H_{attn}\); for GQA or MQA, \(H_{kv}\) is smaller, which is exactly why GQA matters so much for long-context inference. Paged-attention systems such as vLLM, TGI, and TensorRT-LLM manage this cache in blocks/pages to reduce fragmentation and improve allocation/reuse, but the total bytes still scale linearly with tokens. citeturn9search0turn6search15turn6search0

For **Llama 3.1 70B**, public config mirrors show hidden size 8192, 80 layers, 64 attention heads, and 8 KV heads; Meta’s Llama 3.1 materials describe the family as using GQA and supporting 128K context. That gives \(d_{head}=8192/64=128\). At BF16 or FP16, \(b=2\), so:

- KV bytes/token = \(2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\) bytes  
- That is **320 KiB/token**  
- At **128k tokens**, KV is about **39.1 GiB**  
- At **1,000,000 tokens**, KV is about **305 GiB**  

At FP8 or INT8 KV, those footprints are roughly halved. citeturn36search1turn37search2turn37search6

For **Mixtral 8x7B**, the practical story is different even though the model is “larger than 7B” in FFN capacity because it is an MoE. A representative public Mixtral 8x7B configuration yields a BF16 KV footprint of roughly **128 KiB/token**, or about **15.6 GiB at 128k** and **122 GiB at 1,000,000 tokens**. The general lesson is the important one: KV footprint is driven far more by **attention geometry and layer count** than by total FFN parameter count, so MoE models can still have comparatively manageable KV budgets while being large in parameters. citeturn38search3turn38search4

For **Qwen**, the same principle applies: Qwen long-context checkpoints are in the same general regime where GQA dramatically suppresses KV growth relative to old-style full-MHA designs. The exact 72B-class per-token number depends on the specific checkpoint geometry; the surfaced public model page here did not expose the machine-readable config fields directly, so the high-confidence takeaway is that modern 70B-class GQA checkpoints still land in the **“tens of GiB at 128k, hundreds at 1M”** range rather than the **“hundreds at 128k”** range that a full-MHA design would imply. citeturn39view0turn37search6

The operational difference between **prefill** and **decode** is where offload design becomes real. Prefill writes KV once for the prompt, so the write volume is approximately:

\[
W_{\text{prefill}} \approx S_{kv} \times T_{\text{prompt}}
\]

Decode is harder because each newly generated token conceptually needs access to all prior cached K/V. In the worst cold-cache case, a decode step must read historical KV of about:

\[
R_{\text{decode, worst}} \approx S_{kv} \times T_{\text{live}}
\]

plus write the KV for the new token. For Llama 3.1 70B BF16 at 128k context, that worst-case historical read is roughly **39 GiB per output token**. At 14 GB/s from a single Gen5 SSD, that is roughly **2.8 seconds of read time per token** before overhead; even eight perfectly striped drives would still leave this at roughly **0.35 seconds per token**. That is why serious systems do not “swap the whole context from SSD every step”; they depend on hot working sets in HBM, selective residency, prefetch, compression, reuse, or sparse/partial fetch. citeturn17search8turn26search0

The hardware numbers explain the urgency. Standard H100-class parts remain around **80 GB** HBM, H200 raises that to **141 GB at 4.8 TB/s**, and HGX B200 systems are built around **180 GB per B200 GPU** with Blackwell-class memory bandwidth in the **8 TB/s** range. Even H200 or B200 do not make million-token KV “free”; they merely move the cliff. Contrast that with GH200-class Grace Hopper systems, where NVIDIA explicitly positions NVLink-C2C and CPU memory sharing as a way to improve KV offload and use CPU memory when GPU memory is insufficient. citeturn31search4turn23search5turn22search12turn23search17turn32search6turn21search7

```mermaid
flowchart LR
    HBM["GPU HBM<br/>hot working set<br/>~TB/s"]
    DRAM["CPU DRAM / unified memory<br/>warm tier<br/>~10s-100s GB/s"]
    NVMe["Local NVMe SSD<br/>cold / reusable KV tier<br/>~14 GB/s per Gen5 x4 drive"]
    Remote["Remote shared storage / NVMe-oF<br/>persistent fleet-wide KV"]
    HBM -->|evict / prefetch blocks| DRAM
    DRAM -->|spill reusable or cold blocks| NVMe
    NVMe -->|share / persist across replicas| Remote
```

## Architectural Landscape

At one extreme is the **GPU-only** design: all live KV stays in HBM, usually with paged/block allocation. This gives the lowest decode latency and the simplest tail behavior, which is why runtimes like vLLM, TGI, and TensorRT-LLM all begin with a paged KV abstraction on GPU memory. Its limitation is obvious: once context length and concurrency grow, HBM becomes the hard cap on throughput, even if compute is still available. citeturn9search0turn6search15turn6search0

The second tier is **CPU DRAM offload**. This is now standard enough to be mainstream: vLLM documents native CPU KV offloading and also exposes an LMCache backend; TensorRT-LLM supports offloading reusable blocks to host memory and explicitly warns that offload/onboard has a cost; NVIDIA’s Grace Hopper / Grace Blackwell messaging centers CPU-GPU memory sharing as a way to improve KV offload efficiency when HBM is insufficient. DRAM offload wins when the access pattern still needs relatively low latency, when there is enough CPU memory locally, and when the CPU-GPU interconnect is strong enough that transfer time can be partially hidden. citeturn7search0turn7search2turn6search2turn32search6turn7search6

The third tier is **NVMe or SSD offload**. This can mean local SSD, JBOF/NVMe-oF, or shared storage accessed through GPUDirect-capable paths. Once KV is pushed this far down the hierarchy, a runtime needs much more than “swap.” It needs at least most of the following: **page/block addressing, hot/cold separation, prefetch, admission control, selective persistence, reuse indexing, and overlap with compute.** That is exactly the design language that now appears across NVIDIA Dynamo, LMCache, TensorRT-LLM’s KV connector, SGLang HiCache work, and third-party platforms from VAST, WEKA, and Lightbits. citeturn32search9turn15search9turn6search6turn39view1turn34search0turn33search12turn35search0

The key design knobs are consistent across systems:

- **Paging/blocking.** PagedAttention and paged KV caches turn growing sequences into a table of fixed-size blocks, reducing fragmentation and making eviction/persistence tractable. citeturn9search0turn6search15  
- **Prefetch.** Predict what KV pages will be needed next and move them before decode stalls. Research systems like InfiniGen and vendor systems like LightInferra make this first-class rather than reactive. citeturn14search0turn35search9  
- **Eviction.** GPU HBM should hold only the hottest working set. TensorRT-LLM explicitly describes prioritized eviction and host offload for reusable blocks. citeturn6search2turn6search14  
- **Compression and quantized KV.** TensorRT-LLM documents INT8 and FP8 KV cache, and recommends FP8 KV on Hopper/Ada because it typically hurts accuracy less than INT8. Quantized KV can double effective capacity before any storage-tiering is introduced. citeturn6search13  
- **DMA and direct paths.** GPUDirect Storage exists precisely to avoid CPU bounce buffers when moving data between storage and GPU memory; NVIDIA also positions GDS for local and remote storage, including NVMe-oF. citeturn17search1turn17search2  
- **Overlap.** All useful offload systems try to hide at least part of the storage or interconnect delay behind compute. ZeRO-Inference uses the same logic for weight streaming, and the same principle applies to KV movement. citeturn11search2turn26search0

There is also a major architectural split between **private, per-request offload** and **persistent/shared KV**. Private offload is about oversubscription and live-session capacity. Shared KV is about skipping repeated prefill for common prefixes, shared documents, system prompts, or multi-turn history across sessions and replicas. TensorRT-LLM, LMCache, NVIDIA Dynamo, VAST VUA, WEKA’s augmented memory-grid framing, and LightInferra all lean toward the second model because that is where SSD economics become most attractive. citeturn6search6turn15search9turn32search9turn34search0turn33search12turn35search0

## Frameworks, Research Systems, and Third-Party Platforms

### Runtime and serving framework comparison

| System | Native KV model | Offload / persistence tiers | Notable mechanics | Current read on maturity |
|---|---|---|---|---|
| **vLLM** | PagedAttention; block-oriented KV manager | Native CPU KV offload; LMCache backend; KV transfer connectors for disaggregated serving | Native KV offload in vLLM v1 focuses on CPU storage, and the production stack uses LMCache for CPU or disk KV offloading and reuse across deployments. citeturn7search0turn7search2turn8search0turn8search2turn32search5 | Strong OSS momentum, but public docs still show CPU-first native offload; disk-tier persistence is mostly delegated to LMCache or external ecosystems. citeturn8search0turn8search2 |
| **SGLang** | RadixAttention plus hierarchical cache paths | GPU + hierarchical cache; Mooncake Store support in the broader ecosystem | Benchmark tooling exposes `--enable-hierarchical-cache`, and SGLang explicitly notes benefit rises when reusable tokens are large relative to GPU memory. Current roadmap work also highlights selective loading between CPU/remote and GPU for sparse/hybrid models. citeturn39view1turn39view2turn15search3 | Fast-moving and feature-rich, but still evolving fast enough that sparse/hybrid HiCache work is visibly active rather than “finished.” citeturn39view2 |
| **TensorRT-LLM** | Paged KV cache with reuse across requests | Host memory offload; external KV connector to disk/remote; UCX-based KV transfer for disaggregated serving | Host offload, prioritized eviction, KV connector, and explicit KV transfer/decode disaggregation make TensorRT-LLM one of the most complete public KV-management stacks. It also documents FP8/INT8 KV quantization. citeturn6search0turn6search1turn6search2turn6search6turn6search8turn6search13 | High maturity on NVIDIA hardware; strongest if your stack is already TensorRT-LLM/NVIDIA-centric. citeturn6search7 |
| **NVIDIA Dynamo** | KV as a multi-tier infrastructure resource | CPU RAM, local SSD, remote storage | NVIDIA’s public guidance is explicit: Dynamo offloads KV directly from GPU memory to CPU RAM, local SSDs, or remote network storage, using NIXL for low-latency transfer. citeturn32search9 | Strategically important and aligned with NVIDIA’s ICMS/context-memory direction, but still young compared with vLLM as a broad OSS serving runtime. citeturn32search9 |
| **NIXL** | Transport/data-movement layer rather than a cache itself | GPU↔CPU↔SSD and remote paths depending plugins | Public examples show NIXL used with Dynamo and LMCache for disaggregated prefill and KV movement; in practice it is the transfer substrate, not the serving engine. citeturn32search9turn8search6 | Important glue layer, especially for GDS/RDMA-enabled paths. citeturn32search9 |
| **LMCache** | External KV store and reuse layer | GPU, CPU, disk, and S3 | The project explicitly positions itself as storing reusable KV “all over the datacenter,” including GPU, CPU, disk, and S3, with zero-copy, NIXL, and GDS acceleration, and it integrates with vLLM and SGLang. citeturn15search9turn8search6turn8search0 | The most visible open ecosystem component for shared/persistent KV today. citeturn15search9 |
| **BentoML with vLLM** | Uses vLLM backend | Inherits vLLM offload/disaggregation options | BentoML’s vLLM example specifically calls out prefill/decode disaggregation and KV cache offloading. Bento’s routing guidance also emphasizes prefix-aware routing and KV-awareness in distributed inference. citeturn12search0turn12search15 | Better viewed as deployment/orchestration around vLLM than a separate KV algorithm. citeturn12search0 |
| **HF TGI** | PagedAttention / chunking | Primarily GPU-local public docs; no first-class public NVMe KV tier surfaced here | TGI clearly documents paged attention and chunking, and discusses constrained KV cache behavior, but its public repo was archived in March 2026 and the surfaced docs did not show a comparable public SSD-tier KV system. citeturn9search0turn9search6turn9search12 | Good historical reference; less compelling as a forward-looking KV-offload platform today. citeturn9search12 |
| **DeepSpeed-Inference / FastGen** | Kernel and parallelism-focused inference runtime | Stronger public story for weight streaming via CPU/NVMe than for mainstream KV tiering | DeepSpeed’s public materials emphasize ZeRO-Inference, which streams weights from CPU/NVMe and claims weight quantization plus KV cache offloading, but the current public inference docs focus more on optimized kernels and model parallelism than on a polished NVMe KV service layer. citeturn11search2turn11search14turn10search3 | Relevant historically and for large-model streaming, but less central than vLLM / TRT-LLM / LMCache in today’s KV-offload discussion. citeturn11search2 |
| **Xinference** | Multi-engine orchestrator | Primarily through backend runtimes such as vLLM | Recent releases and repo structure show vLLM integration and “hybrid KV cache fix” work, but not a distinct native NVMe KV subsystem comparable to LMCache or Dynamo. citeturn13search0turn13search1 | Useful control plane/orchestrator; KV story depends on the selected backend. citeturn13search1 |

### Research systems and ecosystem platforms that matter

| System / platform | Core idea | Why it matters for NVMe-tier KV |
|---|---|---|
| **DistServe** | Disaggregate prefill and decode to different GPUs and optimize for latency SLOs | Offload becomes much more practical when prefill and decode are separated and the system can place data movement around network/storage constraints. citeturn14search3turn14search11 |
| **Sarathi-Serve** | Chunked prefills and stall-free scheduling | Reduces prefill/decode interference and improves throughput under tail-latency constraints, which is often a prerequisite before storage-tiering pays off. citeturn14search2turn14search14 |
| **InfiniGen** | Dynamic KV management with selective “essential KV” prefetch | A direct answer to HDD/DRAM/SSD offload overheads; it reports up to **3.0×** better performance than prior KV-management methods in offloading-based systems. citeturn14search0turn14search4 |
| **Apt-Serve** | Hybrid cache plus adaptive request scheduling | Shows that scheduling and cache policy are coupled; reports up to **8.8×** improvement in effective throughput on real datasets. citeturn14search1turn14search5 |
| **Mooncake** | KV-cache-centric disaggregated architecture using CPU, DRAM, SSD, and NIC resources | One of the strongest public production-aligned reports: Moonshot AI says Mooncake helps Kimi handle **75% more requests** under real workloads and uses CPU/DRAM/SSD as a disaggregated KV tier. citeturn15search0turn15search7turn15search10 |
| **CacheBlend** | Reuse and fuse cached chunks even when they are not a strict prefix | Important for RAG and document reuse. It explicitly notes that small recomputation can be pipelined with cache retrieval from slower devices and reports **2.2–3.3×** TTFT reduction and **2.8–5×** throughput gains. citeturn15search1turn15search8 |
| **Helix Parallelism** | Shard KV across GPUs for multi-million-token decode | Not an SSD offload system per se, but crucial for the future: once KV reaches multi-million-token scale, parallelism strategy and memory hierarchy become inseparable. NVIDIA reports up to **32× larger batches** at the same latency budget. citeturn16search1turn16search0 |
| **Lightbits LightInferra** | KV-aware storage engine with proactive prefetch | Explicitly built for long-context inference, with vendor claims of **3× throughput**, **10× TTFT/TPOT**, and operation from **1M to 10M+ tokens**. These are vendor benchmarks rather than neutral audits, but the product direction is directly relevant. citeturn35search0turn35search4turn35search2turn35search7 |
| **WEKA Augmented Memory Grid** | Treat KV as a memory-grid problem across HBM, RAM, SSD, and shared storage | WEKA’s messaging closely mirrors NVIDIA’s multi-tier ICMS framing and highlights open-source contributions around LMCache, TensorRT-LLM, and NIXL plugins. citeturn33search12turn33search6turn33search7 |
| **VAST VUA / VAST AI OS** | Global KV storage and GDS/NIXL-backed context reuse | VAST supports vLLM, LMCache, and Dynamo-oriented workflows, and notes that its dedicated vLLM connector has largely consolidated into LMCache’s generic GDS backend. Public VAST material claims **10×** prefill and **20×** context-reuse improvements in selected workloads. citeturn34search1turn34search0turn34search4turn34search20 |

## Storage and Hardware Realities

The storage side of this topic is often discussed too abstractly. In practice, the important boundaries are simple. A single high-end **Micron 9550** Gen5 NVMe SSD is publicly positioned at up to **14 GB/s** sequential read and **3.3M IOPS** with capacities up to **30.72 TB**. **Kioxia CM7-R** advertises up to **2.7M random-read IOPS** on PCIe 5.0 / NVMe 2.0. For extreme write endurance, **Solidigm D7-P5810** advertises up to **50 DWPD**. Those are excellent storage numbers, but they still sit far below GPU-local HBM bandwidth. citeturn17search8turn17search3turn18search2

This difference matters because decode is brutally bandwidth-sensitive. H200 offers **141 GB HBM3e at 4.8 TB/s**, and Blackwell-class B200 systems are publicly described around **180 GB HBM3e per GPU** with **8 TB/s** memory bandwidth. The gap between these TB/s classes and SSD-tier GB/s classes is the gap every offload system has to bridge with prefetch, overlap, and locality. citeturn23search5turn22search12turn23search17

PCIe and fabrics matter almost as much as SSD choice. Broadcom quotes up to **128 GB/s raw bandwidth per x16 Gen5 port** on its PEX89000 switch family, while NVIDIA’s ConnectX-7 adapters deliver **up to 400 Gb/s** and explicitly support GPUDirect Storage. BlueField-3 is also positioned as a **400 Gb/s** DPU with storage acceleration. That means that, architecturally, the industry is converging on a few viable data paths: local SSD over PCIe, remote NVMe-oF over RDMA/Ethernet/InfiniBand, and DPU/NIC-assisted GPU-direct pipelines. citeturn24search0turn24search2turn18search3

GPUDirect Storage is especially important because it removes the CPU memory bounce path. NVIDIA’s overview guide defines GDS as a direct DMA path between storage and GPU memory; the developer page explicitly says this applies to local or remote storage, including NVMe and NVMe-oF. Without GDS, an NVMe KV tier can still work, but the CPU and system DRAM become part of the data path, which raises latency, burns memory bandwidth, and increases jitter. citeturn17search1turn17search2

NVMe-oF deserves a separate note because it changes the economics of shared context reuse. The NVM Express organization positions NVMe-oF as extending end-to-end NVMe over RDMA, FC, or other fabrics while keeping very low latency, and NVIDIA’s GDS page explicitly includes NVMe-oF in the supported storage types. That does not make remote storage “free”; it means remote shared KV becomes plausible when the network fabric is fast enough and the cache is reusable enough to justify moving it out of a single host. citeturn25search5turn17search2

The right SSD for KV is usually **not** the same SSD you would buy for a workstation. Public Samsung 990 PRO pages emphasize gaming and pro-client use, whereas enterprise products like the D7-P5810 are explicitly engineered around much heavier sustained write intensity and much stronger endurance. For a persistent or semi-persistent KV service, enterprise SSDs are the default choice. citeturn19search1turn19search2turn18search2

One derived rule of thumb is useful for endurance planning. A **single** Llama 3.1 70B BF16 prefix at **128k tokens** is about **39 GiB** of KV. If a service persisted **100,000 unique** such prefixes in a day, that would be about **3.8 PiB/day** of writes. Spread over one 30.72 TB SSD, that is well above **100 DWPD**, which exceeds what even very write-heavy enterprise drives are built for. This is why production systems should persist **reusable** prefixes and shared documents, not every unique session indiscriminately. citeturn36search1turn17search8turn18search2

## Performance Modeling

A useful first-order latency model for offloaded decode is:

\[
t_{\text{decode}} \approx t_{\text{compute}} + \rho_{\text{miss}}\cdot\max(0,\;L_{\text{fetch}} + \frac{B_{\text{fetched}}}{BW_{\text{eff}}} - O)
\]

where \(\rho_{\text{miss}}\) is miss fraction for the required KV blocks, \(L_{\text{fetch}}\) is service latency per fetch, \(B_{\text{fetched}}\) is bytes fetched, \(BW_{\text{eff}}\) is effective—not advertised—path bandwidth, and \(O\) is overlap hidden under compute. This is deliberately simple, but it matches the way practical systems behave: once the exposed fetch time dominates the compute step, the GPU becomes a waiter rather than a worker. The 2025 analytical paper on KV offloading makes the same broad point much more formally, deriving a critical cached-to-prefill-token ratio and reporting that typical workloads exceed it badly enough that **99% of latency** can end up in transfer rather than compute. citeturn26search0

That paper’s empirical observation—that offloaded serving can leave GPUs using only **28% of rated TDP**—is one of the most important signals in the entire topic. It means a bad offload implementation does not merely add latency; it destroys the economics of the GPU fleet by turning a compute accelerator into an I/O-bound endpoint. NVMe offload is therefore only worthwhile when it improves **system goodput** more than it harms **per-token service time**, either by enabling much larger concurrency, by avoiding repeated prefill, or by serving contexts that could not otherwise fit. citeturn26search0

A roofline-style way to see the same problem is to compare tiers directly:

- **H200 HBM:** 4.8 TB/s  
- **B200 HBM:** ~8 TB/s  
- **Micron 9550 single Gen5 x4 SSD:** 14 GB/s  
- **PCIe Gen5 x16 raw port bandwidth:** 128 GB/s  
- **ConnectX-7 / BlueField-3 fabric:** up to 400 Gb/s (~50 GB/s line rate)  

Even before protocol overhead, queueing, and software effects, SSD and fabric tiers are vastly slower than HBM. The implication is that **hit ratio and prefetch correctness matter more than peak SSD spec-sheet throughput**. A slow-cold but highly reusable persistent prefix can be a huge win; a low-reuse decode history with poor locality can be a disaster. citeturn23search5turn23search17turn17search8turn24search0turn24search2turn18search3

Tail latency is where production deployments usually fail first. Intel’s enterprise SSD guidance explicitly warns that many data center applications are sensitive to service-time outliers, and USENIX work on ultra-low-latency SSDs shows that long-tail latency can degrade severely as queue depth rises. In other words, maximizing headline IOPS at deep queue depth can make p99 decode time worse, not better. For interactive LLMs, that usually means: lower queue-depth microbursts, more striping, better admission control, and more conservative prefetch than raw benchmark culture would suggest. citeturn20search2turn20search8

Another useful operational curve is concurrency. Let \(M_{HBM}^{free}\) be HBM available to KV after weights, runtime buffers, CUDA graphs, and fragmentation. Then GPU-resident concurrency for a given request class is roughly:

\[
N_{\text{resident}} \approx \frac{M_{HBM}^{free}}{S_{kv}\cdot T_{\text{live}}}
\]

This explains why KV quantization and GQA can be so powerful: they do not just save memory, they change concurrency. TensorRT-LLM’s public recommendation to prefer FP8 KV on Hopper/Ada, where supported, is exactly a concurrency/TCO optimization disguised as a datatype choice. citeturn6search13

The most important practical modeling distinction is between **cache hit cost** and **cache miss cost**:

- **GPU-resident hit:** near-zero storage penalty; decode remains compute- and HBM-bound.  
- **CPU-DRAM miss / warm hit:** often acceptable if interconnect is strong and fetches are overlapped.  
- **SSD miss:** acceptable only when fetch can be hidden, when the missing data is a reusable prefix rather than every-step decode history, or when there is no alternative because context scale would otherwise be impossible.  

That is why most successful real designs are **hybrid**. They keep hot working sets in HBM, warm spill in DRAM, and cooler reusable KV in SSD or shared-storage tiers. citeturn32search9turn6search2turn35search9

## Economics, Production Guidance, and Failure Modes

The cleanest economic comparison is **capacity cost**, not compute cost. Using public on-demand proxies:

- H100 PCIe on Runpod: **$2.89/hr** for **80 GB**  
- H200 on Runpod: **$4.39/hr** for **141 GB**  
- B200 on Runpod: **$5.89/hr** as a public rental proxy  
- Persistent network storage on Runpod: **$0.05/GB/month** above 1 TB, or roughly **$0.000068/GB-hour**  

On that basis, HBM rents around **$0.031–$0.036 per GB-hour**, while persistent storage is roughly **$0.000068 per GB-hour**. That is approximately **450–530× cheaper per GB-hour** for the capacity tier. These are public-cloud proxies rather than OEM list prices, but they capture the direction of the economics well. citeturn30view0turn30view1turn30view2turn29view0

That ratio makes persistent prefix cache extremely attractive. A single **39.1 GiB** Llama 3.1 70B / 128k prefix “occupies” about **$1.2/hr** of H200-class HBM capacity in rental terms, but only about **$0.0027/hr** of persistent storage. If that prefix is heavily reused, the economics strongly favor keeping it out of HBM and only bringing the hottest portion back to the GPU when necessary. If it is not reused, persistent storage becomes a wear and metadata burden with little benefit. citeturn36search1turn30view1turn29view0

That leads to four distinct workload classes:

| Workload profile | Best default architecture | Why |
|---|---|---|
| **Short-context chat** | GPU-only paged KV, maybe FP8 KV before any offload | Context is too small for SSD latency to pay back. GPU-local simplicity wins. citeturn9search0turn6search13 |
| **Mid-context chat / copilot** | GPU + CPU DRAM warm spill | Mild oversubscription and strong interconnect often suffice without introducing SSD tail latency. citeturn7search0turn6search2turn32search6 |
| **RAG / agent / repeated system prompts** | Hybrid HBM + DRAM + SSD/shared persistent KV | Reuse of shared documents, tool contexts, or prompt prefixes converts storage capacity into avoided prefill compute and lower TTFT. citeturn15search1turn15search8turn35search0turn34search0 |
| **Ultra-long context 128k–1M+** | Tiered offload plus sparse/selective fetch or disaggregated serving | Storage alone is not enough; offload must be paired with algorithmic or scheduling techniques. citeturn14search0turn15search0turn16search1 |

Several public production or production-adjacent examples support that split. Moonshot AI’s Mooncake is the clearest long-context case study, explicitly using CPU, DRAM, SSD, and network resources to build a disaggregated KV tier and reporting **75% more requests** in real workloads. VAST publicly reports that vLLM/LMCache plus NIXL and GDS produced **10×**-class prefill improvements in selected scenarios, and WEKA openly argues that shared KV becomes a platform resource rather than a local runtime detail in NVIDIA’s direction of travel. Lightbits’ LightInferra is earlier and more vendor-claim-heavy, but it is notable because it is purpose-built around the same problem rather than retrofitting storage into serving. citeturn15search0turn34search4turn34search20turn33search9turn35search1turn35search16

The main failure modes are predictable. **Tail latency** is first: as queue depth rises and SSDs enter non-ideal states, p99s climb, which directly hits TPOT and user experience. **NUMA and PCIe oversubscription** are second: if CPU DRAM offload or GDS paths cross sockets or congested switches, the theoretical win disappears into transport overhead. **Endurance** is third: indiscriminate persistence can burn SSD write budget rapidly. **Multi-tenant interference** is fourth: QoS on shared NVMe or NVMe-oF is still an active systems problem. **Security / correctness** is fifth: cross-request reuse requires careful isolation, which is why TensorRT-LLM now documents salting for secure cache reuse. citeturn20search2turn20search8turn7search6turn25search8turn6search14

The bug and issue trackers also show where the sharp edges still are. vLLM’s issue history includes cases where memory allocation order and offload configuration still produced OOM-adjacent operational surprises. SGLang’s HiCache roadmap is visibly active around sparse and hybrid models. DeepSpeed has had user-reported KV-related inference correctness issues in ZeRO-3 contexts. The conclusion is not that these projects are immature; it is that **KV offload is still an active systems frontier**, and teams should budget meaningful engineering time for validation, not just for integration. citeturn8search4turn39view2turn11search13

A practical recommendation set follows naturally:

- Start with **paged GPU KV** and **KV quantization** before adding storage tiers. That usually gives the cheapest first doubling of capacity. citeturn9search0turn6search13  
- Add **CPU DRAM offload** before SSD if your problem is modest oversubscription rather than huge prefix reuse. citeturn7search0turn6search2  
- Add **NVMe / shared KV** only for workloads with either **large reusable prefixes**, **high burstiness**, or **contexts that categorically do not fit in HBM/DRAM**. citeturn15search1turn32search9turn35search0  
- Prefer **enterprise Gen5 SSDs**, **GDS-capable paths**, and if possible **striping** or **fabric parallelism**; do not expect a single SSD to support interactive cold decode. citeturn17search8turn18search2turn17search2  
- Treat persistent KV as a **cache**, not a dump. Persist only what is likely to be reused, and set TTL/admission policies explicitly. citeturn34search0turn33search12turn35search9  
- For **1M+ context**, pair offload with **InfiniGen-like selective prefetch**, **Mooncake-like disaggregation**, **Helix/context-parallel sharding**, or sparse/selective loading. Pure SSD tiering alone is not enough. citeturn14search0turn15search0turn16search1turn16search13  

### Open questions and limitations

A few points remain incomplete in the public material surfaced here. The exact machine-readable config for the specific Qwen checkpoint requested did not appear in the retrieved snippets, so I avoided pretending to have a source-grounded exact KV/token number for that model. Several third-party benchmark claims from Lightbits, WEKA, and VAST are clearly vendor-produced rather than neutral cross-lab comparisons; they are still useful because they reveal architectural direction, but they should be validated against your own prompts, token-reuse profile, and target SLOs before procurement. No public source surfaced here provided enough defensible data to build a single universal “cost per 1M tokens” ranking across H100/H200/B200, because that depends heavily on runtime, batch shape, prompt length, reuse rate, and tail-latency target rather than just hardware list price. citeturn39view0turn35search1turn34search4turn33search12

## Bibliography

The most useful primary runtime sources were the **TensorRT-LLM KV Cache System**, **KV Cache Reuse**, **KV Cache Offloading**, **KV Cache Connector**, and **KV transfer/disaggregated serving** documentation; vLLM’s **KV offload**, **cache config**, **engine args**, and **production-stack LMCache** docs; SGLang’s hierarchical-cache benchmark tooling and HiCache roadmap; and LMCache’s own repository/README. citeturn6search0turn6search1turn6search2turn6search6turn6search8turn7search0turn7search2turn7search6turn8search0turn39view1turn39view2turn15search9

The most useful primary research sources were **DistServe**, **Sarathi-Serve**, **InfiniGen**, **Apt-Serve**, **Mooncake**, **CacheBlend**, **Helix Parallelism**, and the 2025 analysis **Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading**. citeturn14search3turn14search2turn14search0turn14search1turn15search0turn15search1turn16search1turn26search0

The most useful hardware and transport sources were NVIDIA’s **H100**, **H200**, **GRACE Hopper / Blackwell**, **GPUDirect Storage**, and **ConnectX/BlueField** materials, along with Micron 9550, Kioxia CM7-R, and Solidigm D7-P5810 SSD product materials. citeturn31search1turn23search5turn23search17turn32search6turn17search1turn17search2turn24search2turn18search3turn17search8turn17search3turn18search2

For third-party ecosystem direction, the most relevant sources were Lightbits’ **LightInferra** product and technical materials, WEKA’s **augmented memory grid** and shared-KV articles, and VAST’s **VUA**, **Open and Undivided Attention**, and GDS/NIXL-backed inference posts. citeturn35search0turn35search4turn35search9turn33search12turn33search6turn33search7turn34search1turn34search0turn34search4turn34search15