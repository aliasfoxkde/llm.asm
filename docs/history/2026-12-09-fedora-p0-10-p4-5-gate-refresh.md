# Fedora P0.10 and P4.5 live gate refresh

**Observed:** 2026-12-09 01:46:07 UTC on Fedora Linux 44, host `fedora` (`192.168.1.202`), with the repository GPU lock held for the passive query.

The RTX 5060 Ti (UUID `GPU-9b9761ed-3e79-ef75-167b-10d3a905532f`) was occupied: 15,126/16,311 MiB allocated, 100% utilization, 126.59 W of its configured 180 W limit, and 74°C. The compute-process query attributed 15,046 MiB to PID 3632761, the existing `basalt` process. The process used about 171% CPU. System memory showed 2.36 GB available and 468 MB free. The GPU lock was free after this read-only snapshot.

No project workload was launched, and no process, GPU allocation, or system setting was changed. This refresh confirms that P0.10 still has no idle RTX window. It also blocks the Fedora CPU thread/affinity measurement in P4.5: the active service is using CPU and memory, so adding a benchmark would contaminate results and consume the remaining memory headroom. Keep the service running and retry only after it exits and a fresh resource preflight shows adequate free CPU and RAM.

**Evidence:** [lock-held raw snapshot and manifest](evidence/2026-12-09-fedora-p0-10-p4-5-gate/).
