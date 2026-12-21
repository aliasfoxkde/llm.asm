# --- GPU build: pure NASM host + hand-written PTX, dynamically linked to libcuda.so.1 ---
GPU_BUILD   := $(BUILD)/gpu
GPU_TARGET  := $(BUILD)/asm-llm-gpu
GPU_AFLAGS  := $(AFLAGS) -DGPU
CUDA_LIBDIR ?= $(or $(shell ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 / { sub(/\/[^/]+$$/, "", $$NF); print $$NF; exit }'),/usr/lib/wsl/lib)
GPU_LDFLAGS := --gc-sections -s -z noexecstack -dynamic-linker /lib64/ld-linux-x86-64.so.2 -L$(CUDA_LIBDIR) -l:libcuda.so.1
GPU_OBJS    := $(addprefix $(GPU_BUILD)/,cpu_features.o syscalls.o math.o math_scalar.o matmul.o threads.o tensor_metadata.o tokenizer.o transformer.o gpu.o main.o serve.o)

.PHONY: check-cuda-driver-lib
check-cuda-driver-lib:
	@test -f "$(CUDA_LIBDIR)/libcuda.so.1" || { \
		echo "error: libcuda.so.1 not found in $(CUDA_LIBDIR); set CUDA_LIBDIR to its directory" >&2; \
		exit 1; \
	}

gpu: $(GPU_TARGET) check-cuda-driver-lib

$(GPU_BUILD):
	mkdir -p $(GPU_BUILD)

$(GPU_BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/gpu.o: $(SHARED_DIR)/gpu.asm $(SHARED_DIR)/kernels.ptx $(SHARED_DIR)/kernels_t2.ptx.inc $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_BUILD)/serve.o: $(P1_DIR)/serve.asm $(SHARED_DIR)/constants.inc | $(GPU_BUILD)
	$(NASM) $(GPU_AFLAGS) $< -o $@

$(GPU_TARGET): $(GPU_OBJS) | check-cuda-driver-lib
	$(LD) $(GPU_OBJS) $(GPU_LDFLAGS) -o $@
	@ls -l $@

# Variant with an FP16 KV cache (less attention traffic, slightly less accurate)
gpu-kv16: $(GPU_TARGET) check-cuda-driver-lib
	mkdir -p $(GPU_BUILD)-kv16
	$(NASM) $(GPU_AFLAGS) -DKV16 $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-kv16/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-kv16/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-kv16
	@ls -l $(BUILD)/asm-llm-gpu-kv16

# Variant with an int8 KV cache (one scale per row: 4x less KV memory, faster long-context decode)
gpu-kv8: $(GPU_TARGET) check-cuda-driver-lib
	mkdir -p $(GPU_BUILD)-kv8
	$(NASM) $(GPU_AFLAGS) -DKV8 $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-kv8/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-kv8/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-kv8
	@ls -l $(BUILD)/asm-llm-gpu-kv8

# Variant with Programmatic Dependent Launch (sm_90+): each kernel is dispatched while the
# previous one drains; matvecs prefetch their weights into L2 before griddepcontrol.wait
gpu-pdl: $(GPU_TARGET) check-cuda-driver-lib
	mkdir -p $(GPU_BUILD)-pdl
	PDL=1 python3 scripts/gen_t2_ptx.py > $(GPU_BUILD)-pdl/kernels_t2_pdl.inc
	python3 scripts/pdl_ptx.py $(SHARED_DIR)/kernels.ptx $(GPU_BUILD)-pdl/kernels_t2_pdl.inc > $(GPU_BUILD)-pdl/kernels_pdl.ptx
	$(NASM) $(GPU_AFLAGS) -DPDL -I$(GPU_BUILD)-pdl/ $(SHARED_DIR)/gpu.asm -o $(GPU_BUILD)-pdl/gpu.o
	$(LD) $(filter-out $(GPU_BUILD)/gpu.o,$(GPU_OBJS)) $(GPU_BUILD)-pdl/gpu.o $(GPU_LDFLAGS) -o $(BUILD)/asm-llm-gpu-pdl
	@ls -l $(BUILD)/asm-llm-gpu-pdl

gpu-test: check-cuda-driver-lib
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_TEST_DEVICE) python3 scripts/test_ptx.py

GPU_VOLTA_BUILD := $(BUILD)/gpu-volta-safe/host
GPU_VOLTA_TARGET := $(BUILD)/asm-llm-gpu-volta
GPU_VOLTA_AFLAGS := $(AFLAGS) -DSAFE_CPU=1 -DGPU -DGPU_VOLTA -DNO_TC_ATTN -DNO_MMA3 -I$(BUILD)/gpu-volta/
GPU_VOLTA_OBJS := $(addprefix $(GPU_VOLTA_BUILD)/,cpu_features.o syscalls.o math.o math_scalar.o matmul.o threads.o tensor_metadata.o tokenizer.o transformer.o gpu.o main.o serve.o)

# T5500 GPU1 is selected by UUID so visible Driver API ordinal 0 maps to the
# intended physical device, even if host enumeration order changes after reboot.
GPU_VOLTA_DEVICE ?= GPU-027a17b6-6c89-5218-6011-b90f4980362d
GPU_TEST_DEVICE ?= $(GPU_VOLTA_DEVICE)
GPU_LOCK ?= $(HOME)/LLM/.gpu.lock

gpu-volta: $(GPU_VOLTA_TARGET) check-cuda-driver-lib

# Reuse the audited CC7 host objects with explicit reduced-precision KV layouts.
GPU_VOLTA_CPU_OBJS := $(filter-out $(GPU_VOLTA_BUILD)/gpu.o,$(GPU_VOLTA_OBJS))
GPU_VOLTA_KV8_BUILD := $(BUILD)/gpu-volta-safe-kv8/host
GPU_VOLTA_KV16_BUILD := $(BUILD)/gpu-volta-safe-kv16/host
GPU_VOLTA_KV8_GPU_OBJ := $(GPU_VOLTA_KV8_BUILD)/gpu.o
GPU_VOLTA_KV16_GPU_OBJ := $(GPU_VOLTA_KV16_BUILD)/gpu.o
GPU_VOLTA_KV8_TARGET := $(BUILD)/asm-llm-gpu-volta-kv8
GPU_VOLTA_KV16_TARGET := $(BUILD)/asm-llm-gpu-volta-kv16

$(GPU_VOLTA_KV8_BUILD) $(GPU_VOLTA_KV16_BUILD):
	mkdir -p $@

$(GPU_VOLTA_KV8_GPU_OBJ): $(SHARED_DIR)/gpu.asm $(BUILD)/gpu-volta/kernels_volta.ptx $(SHARED_DIR)/constants.inc | $(GPU_VOLTA_KV8_BUILD)
	$(NASM) $(GPU_VOLTA_AFLAGS) -DKV8 $< -o $@

$(GPU_VOLTA_KV16_GPU_OBJ): $(SHARED_DIR)/gpu.asm $(BUILD)/gpu-volta/kernels_volta.ptx $(SHARED_DIR)/constants.inc | $(GPU_VOLTA_KV16_BUILD)
	$(NASM) $(GPU_VOLTA_AFLAGS) -DKV16 $< -o $@

$(GPU_VOLTA_KV8_TARGET): $(GPU_VOLTA_CPU_OBJS) $(GPU_VOLTA_KV8_GPU_OBJ) | check-cuda-driver-lib
	$(LD) $^ $(GPU_LDFLAGS) -o $@
	@ls -l $@

$(GPU_VOLTA_KV16_TARGET): $(GPU_VOLTA_CPU_OBJS) $(GPU_VOLTA_KV16_GPU_OBJ) | check-cuda-driver-lib
	$(LD) $^ $(GPU_LDFLAGS) -o $@
	@ls -l $@

gpu-volta-kv8: $(GPU_VOLTA_KV8_TARGET) check-cuda-driver-lib
gpu-volta-kv16: $(GPU_VOLTA_KV16_TARGET) check-cuda-driver-lib

.PHONY: test-volta-kv-build test-p2-13j-volta-kv-evidence
test-volta-kv-build: $(GPU_VOLTA_KV8_GPU_OBJ) $(GPU_VOLTA_KV16_GPU_OBJ)
	python3 scripts/test_volta_kv_targets.py
	python3 scripts/audit_isa.py --no-avx $(GPU_VOLTA_KV8_GPU_OBJ)
	python3 scripts/audit_isa.py --no-avx $(GPU_VOLTA_KV16_GPU_OBJ)

test-p2-13j-volta-kv-evidence: test-volta-kv-build
	python3 -m pytest scripts/test_p2_13j_volta_kv_evidence.py -v

$(GPU_VOLTA_BUILD):
	mkdir -p $@

$(BUILD)/gpu-volta/kernels_volta.ptx: scripts/build_volta_ptx.py scripts/extract_volta_kernel_ptx.py shared/kernels.ptx shared/kernels_t2.ptx.inc | test-volta-ptx-extraction
	python3 scripts/build_volta_ptx.py $@

$(GPU_VOLTA_BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc | $(GPU_VOLTA_BUILD) $(BUILD)/gpu-volta/kernels_volta.ptx
	$(NASM) $(GPU_VOLTA_AFLAGS) $< -o $@

$(GPU_VOLTA_BUILD)/gpu.o: $(SHARED_DIR)/gpu.asm $(BUILD)/gpu-volta/kernels_volta.ptx $(SHARED_DIR)/constants.inc
	$(NASM) $(GPU_VOLTA_AFLAGS) $< -o $@

$(GPU_VOLTA_BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc
	$(NASM) $(GPU_VOLTA_AFLAGS) $< -o $@

$(GPU_VOLTA_BUILD)/serve.o: $(P1_DIR)/serve.asm $(SHARED_DIR)/constants.inc
	$(NASM) $(GPU_VOLTA_AFLAGS) $< -o $@

$(GPU_VOLTA_TARGET): $(GPU_VOLTA_OBJS) | check-cuda-driver-lib
	$(LD) $(GPU_VOLTA_OBJS) $(GPU_LDFLAGS) -o $@
	@ls -l $@

$(BUILD)/gpu-volta/matvec_t2q.ptx: shared/kernels_t2.ptx.inc scripts/extract_volta_kernel_ptx.py scripts/test_extract_volta_kernel_ptx.py | test-volta-ptx-extraction
	python3 scripts/extract_volta_kernel_ptx.py $@

$(BUILD)/gpu-volta/matmul_t2q.ptx: shared/kernels_t2.ptx.inc scripts/extract_volta_kernel_ptx.py scripts/test_extract_volta_kernel_ptx.py | test-volta-ptx-extraction
	python3 scripts/extract_volta_kernel_ptx.py --entry matmul_t2q $@

$(BUILD)/gpu-volta/matvec_q8.ptx: shared/kernels.ptx scripts/extract_volta_kernel_ptx.py scripts/test_extract_volta_kernel_ptx.py | test-volta-ptx-extraction
	python3 scripts/extract_volta_kernel_ptx.py --entry matvec_q8 $@

.PHONY: test-volta-ptx-extraction
test-volta-ptx-extraction:
	python3 scripts/test_extract_volta_kernel_ptx.py
	python3 scripts/test_build_volta_ptx.py

.PHONY: gpu-volta-module-test
gpu-volta-module-test: $(BUILD)/gpu-volta/kernels_volta.ptx check-cuda-driver-lib
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) python3 scripts/test_volta_module.py $<

gpu-volta-matvec-test: $(BUILD)/gpu-volta/matvec_t2q.ptx check-cuda-driver-lib
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) python3 scripts/test_volta_matvec_t2q.py $<

gpu-volta-matmul-test: $(BUILD)/gpu-volta/matmul_t2q.ptx check-cuda-driver-lib
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) python3 scripts/test_volta_matmul_t2q.py $<

gpu-volta-q8-matvec-test: $(BUILD)/gpu-volta/matvec_q8.ptx check-cuda-driver-lib
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) python3 scripts/test_volta_matvec_q8.py $<

CUDA_INCLUDE_DIR ?= /usr/local/cuda/include

.PHONY: gpu-volta-smoke
gpu-volta-smoke: $(BUILD)/gpu-volta-smoke
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $<

$(BUILD)/gpu-volta-smoke: 01-qwen3-inference/test_volta_ptx_smoke.c shared/volta_smoke.ptx | $(BUILD) check-cuda-driver-lib
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I$(CUDA_INCLUDE_DIR) $< -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -l:libcuda.so.1 -o $@
