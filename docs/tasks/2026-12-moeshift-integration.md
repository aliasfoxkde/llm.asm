# R16 — SSD-backed MoE expert working set

**Status:** todo / feasibility-gated  
**Size:** M–L  
**Research:** [MoEShift audit](../research/2026-12-moeshift-ssd-expert-offload.md)

Do not start runtime implementation until R16.0 proves there is an executable MoE baseline and a measurable capacity problem.

| ID | Task | Acceptance |
|---|---|---|
| R16.0 | Model/backend feasibility and memory/I/O budget | Identify an actually supported MoE checkpoint, exact quantization, router output, expert layout, device topology, and resident baseline. Produce go/no-go with measured memory deficit and SSD/PCIe bandwidth. |
| R16.1 | Expert-route trace instrumentation | Capture per-layer selected expert IDs, active-set size, reuse distance, hit opportunities and trace hashes without storing prompts or generated text. |
| R16.2 | Versioned expert packer/manifest | Repack routed tensors by layer and expert without changing bytes; record quantization, shapes, strides, offsets and checksums; byte-verify against source GGUF. |
| R16.3 | Bounded host/SSD expert store | Implement bounded slots, explicit FREE/PENDING/READY states, safe concurrent reads, demand fallback, cancellation and I/O error handling. |
| R16.4 | Phase-specific residency | Separate bulk prefill residency from per-layer decode windows; quantify memory and prefill/decode impact independently. |
| R16.5 | Demand cache and advisory prefetch | Compare LRU/LFU/LRFU on captured traces; add next-layer prefetch only if hit opportunity and overlap justify it. Router output remains authoritative. |
| R16.6 | Backend staging and overlap | Use backend-specific pinned staging, async transfers and readiness events; execute resident work while missing weights transfer; fall back safely for unsupported graphs. |
| R16.7 | Correctness and lifecycle gates | Cover byte integrity, route/slot mapping, cache eviction, partial reads, concurrency, cancellation, phase changes, restore and failure cleanup. |
| R16.8 | End-to-end performance/energy qualification | Compare resident/offloaded, cold/warm SSD, 1/2/4/8 streams; report TTFT, prefill/decode, bytes/token, hit/prefetch rates, exposed I/O wait, peak memory, power and tokens/joule. Require repeatable improvement or explicitly classify as capacity-only. |

## Non-goals

- No Metal-specific port.
- No immediate learned predictor.
- No general storage manager for dense models.
- No mandatory SSD dependency or implicit unified-memory oversubscription.
- No code copied from MoEShift, FlashMoE, Diff-MoE or DuoServe-MoE.

