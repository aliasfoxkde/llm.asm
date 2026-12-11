# T5500 llama.cpp device visibility observation

The installed upstream llama.cpp 1.1.0-dev binary at commit 72a780e initializes its CUDA backend and enumerates both V100 devices even for llama-bench --version when CUDA_VISIBLE_DEVICES is unset. No model load, inference, benchmark or extra compute-app process was observed from this command. The existing user-hosted llama-server on GPU0 remained untouched; GPU1 stayed at 0 MiB.

For future GPU1 commands, set CUDA_VISIBLE_DEVICES=GPU-027a17b6-6c89-5218-6011-b90f4980362d; for CPU-only commands set it to the empty string. This observation does not establish any llm.asm behavior. The [raw output and before/after snapshots](evidence/2026-12-08-t5500-llama-device-enumeration.txt) preserve the exact check.
