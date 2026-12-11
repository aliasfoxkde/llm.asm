# P4.3 fail-closed capability preflight

## Result

Added a reusable evaluator for candidate requirements covering runtime CPU ISA, host RAM, GPU compute capability/VRAM/UUID, backend driver version, model architecture/layer shape, and named physical safety gates. Required but absent observations reject eligibility. The CLI exits zero only when every listed candidate is eligible and exits 2 if any candidate is rejected, so callers can gate benchmark launch with `&&`.

The existing one-off benchmark commands are not wrapped by this evaluator. New calibration/tuning callers must explicitly invoke it before launching work. This avoids implying that historical benchmark evidence was capability-gated retroactively.

## Validation

- `python3 scripts/test_capability_filter.py` — 7 passed.
- Rejection cases include X5675 AVX2, V100 CC8-only, undersized host memory, unknown/insufficient model shape, unsupported driver requirement, architecture mismatch, and uncleared physical safety gate.
- Positive cases include the T5500 SSE4.2/CC7.0 capability combination and Fedora AVX2/FMA plus memory requirements.
- `python3 -m compileall -q scripts/capability_filter.py scripts/test_capability_filter.py` — passed.
- `git diff --check` — passed.

## Evidence limits

The hardware fingerprints are dated inventories, not live probes. Callers must refresh hardware/environment data and provide current physical-gate state before a benchmark. Capability eligibility is not a performance or model-quality claim.
