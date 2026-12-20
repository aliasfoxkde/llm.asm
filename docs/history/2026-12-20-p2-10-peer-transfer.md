# P2.10 — Multi-GPU peer transfer measurement

**Date:** 2026-12-20
**Host:** T5500 (2× Tesla V100-SXM2-16GB, driver 580.196.07, CUDA 13.0)
**Lock:** `~/LLM/.gpu.lock` held for the full run; GPU0 user service untouched.

## Method

`scripts/benchmark_gpu_peer_transfer.py` (CUDA Driver API via ctypes, no nvcc):

- Per ordered pair: `cuDeviceCanAccessPeer`, 64 MiB peer copy bandwidth (best of 5),
  4 KiB round-trip latency (median of 20), data-integrity check (0xAB pattern),
  and disabled-peer failure characterization.
- Buffers allocated under their owning context; src initialized **before**
  `cuCtxEnablePeerAccess` (CUDA 13 driver bug: writes to the peer buffer after
  enabling peer access are invisible to subsequent peer copies — see below).

## Results

| Direction | Bandwidth | Latency | Integrity | Disabled-copy |
|-----------|-----------|---------|-----------|---------------|
| GPU0 → GPU1 | 5.05 GB/s | 37.2 µs | ✓ | error 0, 5.51 GB/s fallback |
| GPU1 → GPU0 | 5.06 GB/s | 39.4 µs | ✓ | error 0, 5.55 GB/s fallback |

Bandwidth is consistent with PCIe Gen3 x16 (~15.75 GB/s theoretical, ~5 GB/s
effective for peer-to-peer through the PHB path per `nvidia-smi topo -m`).

## Driver bug: enable-peer-access invalidates prior peer-buffer writes

On the CUDA 13 driver tested, `cuMemsetD8` (or `cuMemcpyHtoD`) to a peer buffer
**after** `cuCtxEnablePeerAccess` returns success but the data is invisible to
subsequent `cuMemcpyPeerAsync` copies. The copy also returns success (error 0)
and transfers stale/zero data. Workaround: initialize the peer buffer before
enabling peer access. This is documented in the script and affects any code
that writes to a peer buffer after enabling peer access.

## Disabled-peer behavior

`cuCtxDisablePeerAccess` returns success, but subsequent `cuMemcpyPeerAsync`
also returns success at the same bandwidth (~5.5 GB/s). The driver silently
falls back to a non-peer path rather than returning an error. Callers cannot
rely on the error code to detect disabled peer access on this driver.

## Evidence

- [Raw JSON](../evidence/2026-12-20-p2-10-peer-transfer/peer-bench.json)
- [Script](../../../scripts/benchmark_gpu_peer_transfer.py)
