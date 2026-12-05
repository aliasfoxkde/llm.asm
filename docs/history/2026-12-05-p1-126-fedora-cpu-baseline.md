# P1.126 current-head Fedora CPU baseline

- **Date:** 2026-12-05
- **Target:** Fedora 44, Linux `7.2.9-200.fc44.x86_64`, Intel Core i5-13600K (20 online logical CPUs, 14 cores), 32 GiB RAM.
- **Source:** clean branch `planning/inkling-cpu-quant-hybrid-autotune`, commit `e2b266ccfe551657a450a3e635b273d325996047`.
- **Build:** `make build/asm-llm FAST_Q8=1`; static CPU executable SHA256 `49558d3bedd3b2bdaf58c6f757b7f0a6c789ff16bf0d46d3d61eadb16f5e2867`.
- **Model:** pinned Qwen3-0.6B Q8_0 `.asmbin`, SHA256 `20b8484b445c7632ae8f054131fa5e90bddd06700693aaed854c94f9910d1fd8`; tokenizer path supplied explicitly. Input token IDs `[785,13940,57203]`; greedy 32-token generation; nice 19; CPUs 0–3; two threads; one warmup and five measured runs.
- **Results:** decode median 34.16 tok/s (28.35–37.18); prefill median 36.26 tok/s (34.14–36.54); maximum observed RSS 638,828 KiB. Output-token hashes matched across warmup and all measured runs. The host had material shared load, so treat this as a reproducibility baseline, not a stable performance claim.
- **Validation:** `scripts/test_server_responses.py` passed all 16 tests in 30.9 seconds against the same current-head CPU binary and explicitly pinned Qwen3 model/tokenizer. This validates server protocol behavior only; no Inkling inference, adapter behavior, or semantic quality test was performed.
- **Regression coverage:** the filtered local Python suite passed 279 tests. The unfiltered 283-test run had three environment errors: one PTX case could not load `libcuda.so.1`, and two server cases lacked their default tokenizer/model paths. The server-specific suite was then run successfully on Fedora with explicit pinned asset paths (16/16).
- **GPU status:** no GPU API, module, or kernel was used. Existing RTX occupancy and T5500 V100 safety gates remain closed.
- **Comparison limit:** the executable and model hashes match the earlier P1.60 CPU fixture, but host load and benchmark conditions are not controlled identically. Do not claim a performance gain or regression from the numerical difference.
- **Evidence:** [machine-readable benchmark manifest](evidence/2026-12-05-fedora-qwen3-cpu-benchmark.json), [server response test output](evidence/2026-12-05-p1-126-server-tests.txt), [filtered Python suite](evidence/2026-12-05-p1-126-python-suite-cpu-filtered.txt), [unfiltered Python suite and environment errors](evidence/2026-12-05-p1-126-python-suite-unfiltered.txt).

## Next

P1.127 — define and implement a minimal architecture-specific tokenizer/conversion boundary only after proving it against the pinned Inkling token fixture and source runtime metadata; keep recurrent model execution and adapter application gated until their independent acceptance tests exist.
