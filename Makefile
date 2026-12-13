# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 compile-time toggle so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.fast_q8_$(FAST_Q8)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
SAFE_TARGET := $(BUILD)/asm-llm-safe
TEST    := $(BUILD)/test_math
CPU_FEATURES_TEST := $(BUILD)/test_cpu_features
CPU_GATE_TEST := $(BUILD)/test_cpu_gate
CPU_REJECT_TEST := $(BUILD)/test_cpu_reject
Q4_KERNEL_TEST := $(BUILD)/test_q4_0
Q4K_KERNEL_TEST := $(BUILD)/test_q4_k_q8_k
Q4K_RUNTIME_TEST := $(BUILD)/test_q4_k_runtime
Q5K_KERNEL_TEST := $(BUILD)/test_q5_k_q8_k
Q6K_KERNEL_TEST := $(BUILD)/test_q6_k_q8_k
Q6K_RUNTIME_TEST := $(BUILD)/test_q6_k_runtime
IQ4NL_RUNTIME_TEST := $(BUILD)/test_iq4_nl_runtime
MOE_DISPATCH_TEST := $(BUILD)/test_inkling_moe_dispatch
IQ4NL_DISPATCH_TEST := $(BUILD)/test_inkling_iq4_nl_dispatch
IQ4NL_DISPATCH_LIB := $(BUILD)/libinkling_iq4_nl_dispatch.so
INKLING_STATE_TEST := $(BUILD)/test_inkling_state
MEMORY_REGION_TEST := $(BUILD)/test_memory_region
READONLY_FILE_REGION_TEST := $(BUILD)/test_readonly_file_region
QWEN4_PLE_TEST := $(BUILD)/test_qwen4_ple
PINNED_STAGING_POOL_TEST := $(BUILD)/test_pinned_staging_pool
HOT_ROW_CACHE_TEST := $(BUILD)/test_hot_row_cache
EXPERT_RESIDENCY_TEST := $(BUILD)/test_expert_residency
EXPERT_HOST_STAGING_TEST := $(BUILD)/test_expert_host_staging
EXPERT_HOST_PROMOTION_CUDA_TEST := $(BUILD)/test_expert_host_promotion_cuda
EXPERT_DEVICE_PROMOTION_TEST := $(BUILD)/test_expert_device_promotion
PINNED_STAGING_CUDA_TEST := $(BUILD)/test_pinned_staging_cuda
QWEN4_PLE_TRACE_CUDA_TEST := $(BUILD)/test_qwen4_ple_trace_cuda
QWEN4_PLE_TABLE ?= /data/models/qwen4-test/ISTA-GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
QWEN4_PLE_TRACE_ROWS ?= docs/history/evidence/2026-12-09-p3-6b-qwen4-ple-trace/rows-for-cuda.txt
INKLING_CONV_TEST := $(BUILD)/test_inkling_conv
INKLING_CONV_LIB := $(BUILD)/libinkling_conv.so
SAFE_MATH_TEST := $(BUILD)/test_safe_math
SAFE_SAMPLER_COMPARE := $(BUILD)/test_safe_sampler_compare
SAFE_Q8_TEST := $(BUILD)/test_safe_q8
SAFE_TP_Q8_TEST := $(BUILD)/test_safe_tp_q8
SAFE_Q4_TEST := $(BUILD)/test_safe_q4_0
TP_Q4_TEST := $(BUILD)/test_tp_q4_0
SAFE_TP_Q4_TEST := $(BUILD)/test_safe_tp_q4_0
TENSOR_METADATA_TEST := $(BUILD)/test_tensor_metadata
Q4_DEQUANT_TEST := $(BUILD)/test_q4_0_dequant
SAFE_CPU_GATE_TEST := $(BUILD)/test_cpu_safe_gate

P1_SHARED_OBJS := \
	$(BUILD)/cpu_features.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tensor_metadata.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o $(BUILD)/serve.o $(BUILD)/math_scalar.o
SAFE_CPU_OBJS := $(BUILD)/safe/cpu_features.o $(BUILD)/syscalls.o $(BUILD)/math_scalar.o \
	$(BUILD)/tokenizer.o $(BUILD)/safe/threads.o $(BUILD)/tensor_metadata.o $(BUILD)/safe/transformer.o \
	$(BUILD)/safe/main.o $(BUILD)/safe/serve.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/math_scalar.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tensor_metadata.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

PHONY_GPU := gpu gpu-kv16 gpu-kv8 gpu-pdl gpu-test gpu-volta gpu-volta-kv8 gpu-volta-kv16 gpu-volta-smoke gpu-volta-matvec-test gpu-volta-matmul-test gpu-volta-q8-matvec-test gpu-volta-module-test
.PHONY: $(PHONY_GPU) all inference inference-safe test-math test-cpu-features test-cpu-gate test-cpu-topology test-q4-kernel test-q4-k-q8-k test-q4-k-runtime test-iq4-nl-runtime test-iq4-nl-dispatch test-iq4-nl-model-projection test-inkling-control test-inkling-norm test-inkling-state-mix test-inkling-f32-matvec test-inkling-controller-gates test-inkling-controller-output test-inkling-loop-message test-inkling-controller-loop-message test-inkling-controller-loop-message-raw test-inkling-loop-message-raw capture-inkling-loop-message-raw audit-inkling-loop-message-sources audit-inkling-ffn-mix-sources capture-inkling-ffn-mix-raw test-inkling-ffn-mix-raw test-inkling-controller-ffn-mix-raw test-inkling-controller-ffn-mix-raw-computed-topk test-inkling-controller-ffn-router-logits test-inkling-router-probabilities test-inkling-router-bias test-inkling-computed-router-ffn test-inkling-router-gather test-inkling-router-gather-kernel test-inkling-router-normalize-kernel test-inkling-router-normalize test-inkling-router-normalize-aggregate test-inkling-current-residual-mix test-inkling-initial-token-state-mix test-inkling-layer5-state-mix audit-inkling-router-weight-normalization audit-inkling-ffn-raw-state-sources audit-inkling-ffn-block-state-sources audit-inkling-ffn-layer5-state-source capture-inkling-ffn-layer5-operands test-inkling-ffn-layer5-operands test-inkling-bf16-gather verify-inkling-token-embedding test-inkling-residual-add-kernel test-inkling-residual-add audit-inkling-controller-message audit-inkling-control-connector audit-inkling-remaining-router-inputs audit-inkling-router-score-sources test-audit-inkling-remaining-router-inputs test-inkling-topk test-inkling-moe-dispatch test-q5-kernel test-q5-matvec test-q8-k-quantizer test-q6-kernel test-q6-runtime test-safe-q4-kernel test-safe-tp-q4 test-tp-q4 test-tensor-metadata test-q4-dequant test-inference-q4 test-safe-math test-safe-q8 test-safe-tp-q8 test-safe-dispatch test-inference-safe docs-check check os-check os-iso os-run train train-check check-all clean
.PHONY: audit-inkling-ffn-layer4-state-source
.PHONY: capture-inkling-ffn-layer4-operands test-inkling-ffn-layer4-operands
.PHONY: test-inkling-layer4-state-mix
.PHONY: test-inkling-layer3-state-mix
.PHONY: test-inkling-layer2-state-mix
.PHONY: test-inkling-layer1-state-mix
.PHONY: test-inkling-layer0-state-mix
.PHONY: audit-inkling-ffn-layer3-state-source
.PHONY: audit-inkling-ffn-layer2-state-source
.PHONY: audit-inkling-ffn-layer1-state-source
.PHONY: audit-inkling-ffn-layer0-state-source
.PHONY: audit-inkling-layer0-operator-sources
.PHONY: capture-inkling-layer0-q-projection
.PHONY: test-inkling-layer0-q-projection
.PHONY: audit-inkling-layer0-k-projection
.PHONY: audit-inkling-layer0-v-projection
.PHONY: audit-inkling-layer0-relative-projection test-inkling-layer0-relative-projection-capture
.PHONY: extract-inkling-layer0-relative-payloads test-inkling-layer0-relative-projection
.PHONY: test-inkling-layer0-relative-projection-assembly test-inkling-layer0-relative-projection-sse2 test-inkling-layer0-relative-projection-dispatch test-inkling-layer0-relative-projection-batch4 test-inkling-layer0-relative-projection-batch8 test-inkling-layer0-relative-projection-batch-variable test-inkling-layer0-relative-projection-batch-variable-8 test-inkling-layer0-relative-projection-avx2 test-inkling-layer0-relative-projection-avx2-staged test-inkling-layer0-relative-projection-avx2-nasm test-inkling-bf16-generic-dispatch benchmark-inkling-bf16-generic-dispatch benchmark-inkling-bf16-projection-avx2 benchmark-inkling-bf16-projection-avx2-staged benchmark-inkling-bf16-projection-avx2-nasm analyze-inkling-bf16-weight-loads benchmark-inkling-bf16-projection benchmark-inkling-bf16-projection-sse2 benchmark-inkling-bf16-projection-batch4 benchmark-inkling-bf16-projection-batch8 benchmark-inkling-bf16-projection-batch-sizes benchmark-inkling-bf16-projection-cache
.PHONY: capture-inkling-layer0-k-projection test-inkling-layer0-k-projection
.PHONY: benchmark-inkling-bf16-cache-dispatch
.PHONY: test-inkling-bf16-generic-dispatch-nasm benchmark-inkling-bf16-generic-dispatch-nasm
.PHONY: capture-inkling-layer0-v-projection test-inkling-layer0-v-projection
.PHONY: capture-inkling-ffn-layer3-operands test-inkling-ffn-layer3-operands
.PHONY: capture-inkling-ffn-layer2-operands test-inkling-ffn-layer2-operands
.PHONY: capture-inkling-ffn-layer1-operands test-inkling-ffn-layer1-operands
.PHONY: capture-inkling-ffn-layer0-operands test-inkling-ffn-layer0-operands

all: inference $(TEST) os train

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
	python3 scripts/test_p2_13j_volta_kv_evidence.py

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

# --- Phase 1 Targets ---
inference: $(TARGET)

inference-safe: $(SAFE_TARGET)

test-inference-safe: $(SAFE_TARGET) $(SAFE_CPU_GATE_TEST)
	python3 scripts/audit_isa.py --no-avx $(SAFE_TARGET)
	$(SAFE_CPU_GATE_TEST)
	python3 scripts/test_safe_inference.py --bin $(SAFE_TARGET)

test-math: $(TEST)
	python3 scripts/test_math.py $(TEST)

test-cpu-features: $(CPU_FEATURES_TEST) $(TARGET)
	python3 scripts/test_cpu_features.py --bin $(TARGET) --mock-bin $(CPU_FEATURES_TEST)

test-cpu-gate: $(CPU_GATE_TEST) $(CPU_REJECT_TEST) $(TARGET)
	python3 scripts/test_cpu_gate.py --bin $(TARGET) --mock-bin $(CPU_GATE_TEST) --reject-bin $(CPU_REJECT_TEST)

test-cpu-topology: $(TARGET)
	python3 scripts/test_cpu_topology.py --bin $(TARGET) --p-cpu 0 --e-cpu 12

$(MOE_DISPATCH_TEST): 01-qwen3-inference/test_inkling_moe_dispatch.c shared/inkling_moe_dispatch.c shared/inkling_moe_dispatch.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/inkling_moe_dispatch.c -o $@

test-inkling-moe-dispatch: $(MOE_DISPATCH_TEST)
	python3 scripts/audit_isa.py --no-avx $(MOE_DISPATCH_TEST)
	$(MOE_DISPATCH_TEST)

$(INKLING_STATE_TEST): 01-qwen3-inference/test_inkling_state.c shared/inkling_state.c shared/inkling_state.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/inkling_state.c -o $@

.PHONY: test-memory-region test-readonly-file-region test-qwen4-ple test-pinned-staging-pool test-hot-row-cache test-expert-residency test-expert-host-staging test-expert-host-promotion-cuda test-expert-device-promotion gpu-pinned-staging-test gpu-host-mapped-read-test gpu-mapped-read-benchmark gpu-async-staging-test gpu-qwen4-ple-trace-benchmark
$(MEMORY_REGION_TEST): 01-qwen3-inference/test_memory_region.c shared/memory_region.c shared/memory_region.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/memory_region.c -o $@

test-memory-region: $(MEMORY_REGION_TEST)
	python3 scripts/audit_isa.py --no-avx $(MEMORY_REGION_TEST)
	$(MEMORY_REGION_TEST)

$(READONLY_FILE_REGION_TEST): 01-qwen3-inference/test_readonly_file_region.c shared/readonly_file_region.c shared/readonly_file_region.h shared/memory_region.c shared/memory_region.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/readonly_file_region.c shared/memory_region.c -o $@

test-readonly-file-region: $(READONLY_FILE_REGION_TEST)
	python3 scripts/audit_isa.py --no-avx $(READONLY_FILE_REGION_TEST)
	$(READONLY_FILE_REGION_TEST)

$(QWEN4_PLE_TEST): 01-qwen3-inference/test_qwen4_ple.c shared/qwen4_ple.c shared/qwen4_ple.h shared/readonly_file_region.c shared/readonly_file_region.h shared/memory_region.c shared/memory_region.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/qwen4_ple.c shared/readonly_file_region.c shared/memory_region.c -o $@

test-qwen4-ple: $(QWEN4_PLE_TEST)
	python3 scripts/test_qwen4_ple_reference.py
	python3 scripts/audit_isa.py --no-avx $(QWEN4_PLE_TEST)
	$(QWEN4_PLE_TEST)

$(PINNED_STAGING_POOL_TEST): 01-qwen3-inference/test_pinned_staging_pool.c shared/pinned_staging_pool.c shared/pinned_staging_pool.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/pinned_staging_pool.c -o $@

test-pinned-staging-pool: $(PINNED_STAGING_POOL_TEST)
	python3 scripts/audit_isa.py --no-avx $(PINNED_STAGING_POOL_TEST)
	$(PINNED_STAGING_POOL_TEST)

$(HOT_ROW_CACHE_TEST): 01-qwen3-inference/test_hot_row_cache.c shared/hot_row_cache.c shared/hot_row_cache.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -pthread $< shared/hot_row_cache.c -o $@

test-hot-row-cache: $(HOT_ROW_CACHE_TEST)
	python3 scripts/audit_isa.py --no-avx $(HOT_ROW_CACHE_TEST)
	$(HOT_ROW_CACHE_TEST)

$(EXPERT_RESIDENCY_TEST): 01-qwen3-inference/test_expert_residency.c shared/expert_residency.c shared/expert_residency.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -pthread $< shared/expert_residency.c -o $@

test-expert-residency: $(EXPERT_RESIDENCY_TEST)
	python3 scripts/audit_isa.py --no-avx $(EXPERT_RESIDENCY_TEST)
	$(EXPERT_RESIDENCY_TEST)

$(EXPERT_HOST_STAGING_TEST): 01-qwen3-inference/test_expert_host_staging.c shared/expert_host_staging.c shared/expert_host_staging.h shared/expert_residency.c shared/expert_residency.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -pthread $< shared/expert_host_staging.c shared/expert_residency.c -o $@

test-expert-host-staging: $(EXPERT_HOST_STAGING_TEST)
	python3 scripts/audit_isa.py --no-avx $(EXPERT_HOST_STAGING_TEST)
	$(EXPERT_HOST_STAGING_TEST)

$(EXPERT_HOST_PROMOTION_CUDA_TEST): 01-qwen3-inference/test_expert_host_promotion_cuda.c shared/expert_device_promotion.c shared/expert_device_promotion.h shared/expert_host_staging.c shared/expert_host_staging.h shared/expert_residency.c shared/expert_residency.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -pthread $< shared/expert_device_promotion.c shared/expert_host_staging.c shared/expert_residency.c -ldl -o $@

test-expert-host-promotion-cuda: $(EXPERT_HOST_PROMOTION_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(EXPERT_HOST_PROMOTION_CUDA_TEST)

$(EXPERT_DEVICE_PROMOTION_TEST): 01-qwen3-inference/test_expert_device_promotion.c shared/expert_device_promotion.c shared/expert_device_promotion.h shared/expert_host_staging.c shared/expert_host_staging.h shared/expert_residency.c shared/expert_residency.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -pthread $< shared/expert_device_promotion.c shared/expert_host_staging.c shared/expert_residency.c -o $@

test-expert-device-promotion: $(EXPERT_DEVICE_PROMOTION_TEST)
	python3 scripts/audit_isa.py --no-avx $(EXPERT_DEVICE_PROMOTION_TEST)
	$(EXPERT_DEVICE_PROMOTION_TEST)

$(PINNED_STAGING_CUDA_TEST): 01-qwen3-inference/test_pinned_staging_cuda.c shared/pinned_staging_pool.c shared/pinned_staging_pool.h shared/readonly_file_region.c shared/readonly_file_region.h shared/memory_region.c shared/memory_region.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/pinned_staging_pool.c shared/readonly_file_region.c shared/memory_region.c -ldl -o $@

gpu-pinned-staging-test: $(PINNED_STAGING_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(PINNED_STAGING_CUDA_TEST)

gpu-host-mapped-read-test: $(PINNED_STAGING_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(PINNED_STAGING_CUDA_TEST) --mapped-read

gpu-mapped-read-benchmark: $(PINNED_STAGING_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(PINNED_STAGING_CUDA_TEST) --benchmark-mapped-read

$(QWEN4_PLE_TRACE_CUDA_TEST): 01-qwen3-inference/test_qwen4_ple_trace_cuda.c | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< -ldl -o $@

gpu-qwen4-ple-trace-benchmark: $(QWEN4_PLE_TRACE_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(QWEN4_PLE_TRACE_CUDA_TEST) $(QWEN4_PLE_TABLE) $(QWEN4_PLE_TRACE_ROWS)

gpu-async-staging-test: $(PINNED_STAGING_CUDA_TEST)
	flock -xn $(GPU_LOCK) env CUDA_VISIBLE_DEVICES=$(GPU_VOLTA_DEVICE) $(PINNED_STAGING_CUDA_TEST) --async-staging-pipeline

test-inkling-state: $(INKLING_STATE_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_STATE_TEST)
	$(INKLING_STATE_TEST)

$(INKLING_CONV_TEST): 01-qwen3-inference/test_inkling_conv.c shared/inkling_conv.c shared/inkling_conv.h shared/inkling_state.c shared/inkling_state.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $< shared/inkling_conv.c shared/inkling_state.c -lm -o $@

$(INKLING_CONV_LIB): shared/inkling_conv.c shared/inkling_conv.h shared/inkling_state.c shared/inkling_state.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c shared/inkling_conv.c shared/inkling_state.c -lm -o $@

test-inkling-conv: $(INKLING_CONV_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_CONV_TEST)
	$(INKLING_CONV_TEST)

test-inkling-control:
	python3 scripts/test_inkling_control_c.py --trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz

test-inkling-norm:
	python3 scripts/test_inkling_norm_c.py --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz

test-inkling-state-mix:
	python3 scripts/test_inkling_state_mix_c.py --trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-278-state-mix-validation.json

test-inkling-f32-matvec:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/test_inkling_f32_matvec.py --model "$(INKLING_MODEL)" --sidecar docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --out docs/history/evidence/2026-12-06-p1-282-validation.json

test-inkling-controller-gates:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/test_inkling_controller_gates.py --model "$(INKLING_MODEL)" --projection-sidecar docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-283-validation.json

test-inkling-controller-output:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/test_inkling_controller_output.py --model "$(INKLING_MODEL)" --projection-sidecar docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-284-validation.json

test-inkling-loop-message:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_loop_message.py --model "$(INKLING_MODEL)" --message-sidecar docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-287-validation.json

test-inkling-controller-loop-message:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-trace docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --out docs/history/evidence/2026-12-06-p1-288-validation.json

test-inkling-controller-loop-message-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --out docs/history/evidence/2026-12-06-p1-291-validation.json

test-inkling-controller-ffn-mix-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --out docs/history/evidence/2026-12-06-p1-294-validation.json

test-inkling-controller-ffn-mix-raw-computed-topk:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-topk --out docs/history/evidence/2026-12-06-p1-297-validation.json

test-inkling-controller-ffn-router-logits:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-topk --compute-router-logits --out docs/history/evidence/2026-12-06-p1-299-validation.json

test-inkling-router-probabilities:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --router-logits-only --out docs/history/evidence/2026-12-06-p1-300-validation.json

test-inkling-router-bias:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --router-logits-only --out docs/history/evidence/2026-12-06-p1-301-validation.json

test-inkling-router-gather-kernel:
	python3 scripts/test_inkling_router_gather.py -v

test-inkling-router-normalize-kernel:
	python3 scripts/test_inkling_router_normalize.py -v

test-inkling-router-gather:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --compute-router-topk --compute-router-gather --router-logits-only --out docs/history/evidence/2026-12-06-p1-303-validation.json

test-inkling-router-normalize:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --compute-router-topk --compute-router-gather --compute-router-normalization --router-logits-only --out docs/history/evidence/2026-12-06-p1-305-validation.json

test-inkling-router-normalize-aggregate:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --compute-router-topk --compute-router-gather --compute-router-normalization --out docs/history/evidence/2026-12-06-p1-306-validation.json

test-inkling-current-residual-mix:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz $(if $(filter 1,$(INKLING_LAYER5_STATE)),--layer5-raw-operands-trace docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz,) $(if $(filter 1,$(INKLING_LAYER4_STATE)),--layer4-raw-operands-trace docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz,) $(if $(filter 1,$(INKLING_LAYER3_STATE)),--layer3-raw-operands-trace docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz,) $(if $(filter 1,$(INKLING_LAYER2_STATE)),--layer2-raw-operands-trace docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz,) $(if $(filter 1,$(INKLING_LAYER1_STATE)),--layer1-raw-operands-trace docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz,) $(if $(filter 1,$(INKLING_LAYER0_STATE)),--layer0-raw-operands-trace docs/history/evidence/2026-12-06-p1-329-layer0-operands.tsv.gz,) --compute-current-raw-residual $(if $(filter 1,$(INKLING_INITIAL_TOKEN_STATE)),--compute-initial-token-state,) --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --compute-router-topk --compute-router-gather --compute-router-normalization --out $(if $(filter 1,$(INKLING_LAYER0_STATE)),docs/history/evidence/2026-12-06-p1-330-validation.json,$(if $(filter 1,$(INKLING_LAYER1_STATE)),docs/history/evidence/2026-12-06-p1-327-validation.json,$(if $(filter 1,$(INKLING_LAYER2_STATE)),docs/history/evidence/2026-12-06-p1-324-validation.json,$(if $(filter 1,$(INKLING_LAYER3_STATE)),docs/history/evidence/2026-12-06-p1-321-validation.json,$(if $(filter 1,$(INKLING_LAYER4_STATE)),docs/history/evidence/2026-12-06-p1-318-validation.json,$(if $(filter 1,$(INKLING_LAYER5_STATE)),docs/history/evidence/2026-12-06-p1-315-validation.json,$(if $(filter 1,$(INKLING_INITIAL_TOKEN_STATE)),docs/history/evidence/2026-12-06-p1-312-validation.json,docs/history/evidence/2026-12-06-p1-309-validation.json)))))))

test-inkling-initial-token-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1

test-inkling-layer5-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1

test-inkling-layer4-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1 INKLING_LAYER4_STATE=1

test-inkling-layer3-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1 INKLING_LAYER4_STATE=1 INKLING_LAYER3_STATE=1

test-inkling-layer2-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1 INKLING_LAYER4_STATE=1 INKLING_LAYER3_STATE=1 INKLING_LAYER2_STATE=1

test-inkling-layer1-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1 INKLING_LAYER4_STATE=1 INKLING_LAYER3_STATE=1 INKLING_LAYER2_STATE=1 INKLING_LAYER1_STATE=1

test-inkling-layer0-state-mix:
	$(MAKE) test-inkling-current-residual-mix INKLING_INITIAL_TOKEN_STATE=1 INKLING_LAYER5_STATE=1 INKLING_LAYER4_STATE=1 INKLING_LAYER3_STATE=1 INKLING_LAYER2_STATE=1 INKLING_LAYER1_STATE=1 INKLING_LAYER0_STATE=1

audit-inkling-ffn-block-state-sources:
	python3 scripts/audit_inkling_ffn_block_state_sources.py --out docs/history/evidence/2026-12-06-p1-310-audit.json

audit-inkling-ffn-layer5-state-source:
	python3 scripts/audit_inkling_ffn_layer5_state_source.py --out docs/history/evidence/2026-12-06-p1-313-audit.json

audit-inkling-ffn-layer4-state-source:
	python3 scripts/audit_inkling_ffn_layer4_state_source.py --out docs/history/evidence/2026-12-06-p1-316-audit.json

audit-inkling-ffn-layer3-state-source:
	python3 scripts/audit_inkling_ffn_layer3_state_source.py --out docs/history/evidence/2026-12-06-p1-319-audit.json

audit-inkling-ffn-layer2-state-source:
	python3 scripts/audit_inkling_ffn_layer2_state_source.py --out docs/history/evidence/2026-12-06-p1-322-audit.json

audit-inkling-ffn-layer1-state-source:
	python3 scripts/audit_inkling_ffn_layer1_state_source.py --out docs/history/evidence/2026-12-06-p1-325-audit.json

audit-inkling-ffn-layer0-state-source:
	python3 scripts/audit_inkling_ffn_layer0_state_source.py --out docs/history/evidence/2026-12-06-p1-328-audit.json

audit-inkling-layer0-operator-sources:
	python3 scripts/audit_inkling_layer0_operator_sources.py --out docs/history/evidence/2026-12-06-p1-331-audit.json

capture-inkling-layer0-q-projection:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to the pinned IQ3_S GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_layer0_q_projection_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_layer0_q_projection_capture_p1_332
	CUDA_VISIBLE_DEVICES= build/inkling_layer0_q_projection_capture_p1_332 "$(INKLING_MODEL)" build/p1-332-layer0-q-projection.tsv
	gzip -n -c build/p1-332-layer0-q-projection.tsv > docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz
	python3 scripts/verify_inkling_layer0_q_projection_capture.py --model "$(INKLING_MODEL)" --capture docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz --out docs/history/evidence/2026-12-07-p1-332-validation.json

INKLING_Q4_WEIGHT_PAYLOAD ?= build/p1-333-attn-q-weight.bin
INKLING_Q_PROJECTION_OUT ?= docs/history/evidence/2026-12-07-p1-333-validation.json

test-inkling-layer0-q-projection: $(Q4K_RUNTIME_TEST) $(Q5K_KERNEL_TEST)
	@test -f "$(INKLING_Q4_WEIGHT_PAYLOAD)" || { echo 'set INKLING_Q4_WEIGHT_PAYLOAD to exact blk.0.attn_q.weight payload bytes' >&2; exit 2; }
	python3 scripts/verify_inkling_layer0_q_projection_runtime.py --weight-payload "$(INKLING_Q4_WEIGHT_PAYLOAD)" --model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb --capture docs/history/evidence/2026-12-07-p1-332-layer0-q-projection.tsv.gz --upstream-trace docs/history/evidence/2026-12-05-p1-178-upstream-all-q4-projections.tsv --runtime $(Q4K_RUNTIME_TEST) --quantizer $(Q5K_KERNEL_TEST) --out "$(INKLING_Q_PROJECTION_OUT)"

audit-inkling-layer0-k-projection:
	python3 scripts/audit_inkling_layer0_k_projection.py --out docs/history/evidence/2026-12-07-p1-334-audit.json

audit-inkling-layer0-v-projection:
	python3 scripts/audit_inkling_layer0_v_projection.py --out docs/history/evidence/2026-12-07-p1-337-audit.json

audit-inkling-layer0-relative-projection:
	python3 scripts/audit_inkling_layer0_relative_projection.py --out docs/history/evidence/2026-12-07-p1-340-audit.json

.PHONY: audit-inkling-layer0-attention-join
INKLING_LAYER0_ATTENTION_JOIN_OUT ?= docs/history/evidence/2026-12-07-p1-364-audit.json

audit-inkling-layer0-attention-join:
	python3 scripts/audit_inkling_layer0_attention_join.py --out "$(INKLING_LAYER0_ATTENTION_JOIN_OUT)"

INKLING_UPSTREAM ?= build/p1-165-upstream
INKLING_UPSTREAM_BUILD ?= build/p1-165-upstream-build
INKLING_ATTENTION_CAPTURE_BIN ?= $(BUILD)/inkling_layer0_attention_capture
INKLING_ATTENTION_CAPTURE_MODEL ?= /home/mkinney/models/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
INKLING_ATTENTION_CAPTURE_TRACE ?= $(BUILD)/p1-365-layer0-attention.tsv
INKLING_ATTENTION_CAPTURE_OUT ?= $(BUILD)/p1-365-validation.json

.PHONY: build-inkling-layer0-attention-capture capture-inkling-layer0-attention test-inkling-layer0-attention-capture
.PHONY: build-inkling-layer0-flash-attn-capture capture-inkling-layer0-flash-attn test-inkling-layer0-flash-attn
.PHONY: build-inkling-layer0-attn-gate-capture capture-inkling-layer0-attn-gate test-inkling-layer0-attn-gate
build-inkling-layer0-attention-capture: $(INKLING_ATTENTION_CAPTURE_BIN)

$(INKLING_ATTENTION_CAPTURE_BIN): scripts/reference/inkling_layer0_attention_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-attention: $(INKLING_ATTENTION_CAPTURE_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_ATTENTION_CAPTURE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_ATTENTION_CAPTURE_TRACE)"

test-inkling-layer0-attention-capture: capture-inkling-layer0-attention
	python3 scripts/verify_inkling_layer0_attention_capture.py \
		--trace "$(INKLING_ATTENTION_CAPTURE_TRACE)" \
		--model "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		--source-file "$(INKLING_UPSTREAM)/src/models/inkling2.cpp" \
		--out "$(INKLING_ATTENTION_CAPTURE_OUT)"

INKLING_FLASH_CAPTURE_BIN ?= $(BUILD)/inkling_layer0_flash_attn_capture
INKLING_FLASH_CAPTURE_TRACE ?= $(BUILD)/p1-366-layer0-flash-attn.tsv
INKLING_FLASH_CAPTURE_OUT ?= $(BUILD)/p1-366-validation.json

build-inkling-layer0-flash-attn-capture: $(INKLING_FLASH_CAPTURE_BIN)

$(INKLING_FLASH_CAPTURE_BIN): scripts/reference/inkling_layer0_flash_attn_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-flash-attn: $(INKLING_FLASH_CAPTURE_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_FLASH_CAPTURE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_FLASH_CAPTURE_TRACE)"

test-inkling-layer0-flash-attn: capture-inkling-layer0-flash-attn
	python3 scripts/verify_inkling_layer0_flash_attn.py \
		--capture "$(INKLING_FLASH_CAPTURE_TRACE)" \
		--model "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		--source-file "$(INKLING_UPSTREAM)/src/models/inkling2.cpp" \
		--out "$(INKLING_FLASH_CAPTURE_OUT)"

INKLING_GATE_CAPTURE_BIN ?= $(BUILD)/inkling_layer0_attn_gate_capture
INKLING_GATE_CAPTURE_TRACE ?= $(BUILD)/p1-367-layer0-attn-gate.tsv
INKLING_GATE_CAPTURE_OUT ?= $(BUILD)/p1-367-validation.json
INKLING_GATE_Q5_TRACE ?= docs/history/evidence/2026-12-05-p1-174-upstream-all-q5-projections.tsv
INKLING_GATE_Q5_VALIDATION ?= docs/history/evidence/2026-12-05-p1-174-all-q5-projections.json
INKLING_GATE_FLASH_TRACE ?= docs/history/evidence/2026-12-07-p1-366-layer0-flash-attn.tsv.gz
INKLING_GATE_FLASH_VALIDATION ?= docs/history/evidence/2026-12-07-p1-366-validation.json

build-inkling-layer0-attn-gate-capture: $(INKLING_GATE_CAPTURE_BIN)

$(INKLING_GATE_CAPTURE_BIN): scripts/reference/inkling_layer0_attn_gate_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-attn-gate: $(INKLING_GATE_CAPTURE_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_GATE_CAPTURE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_GATE_CAPTURE_TRACE)"

test-inkling-layer0-attn-gate: capture-inkling-layer0-attn-gate
	python3 scripts/verify_inkling_layer0_attn_gate.py \
		--capture "$(INKLING_GATE_CAPTURE_TRACE)" \
		--flash-capture "$(INKLING_GATE_FLASH_TRACE)" \
		--flash-validation "$(INKLING_GATE_FLASH_VALIDATION)" \
		--q5-trace "$(INKLING_GATE_Q5_TRACE)" \
		--q5-validation "$(INKLING_GATE_Q5_VALIDATION)" \
		--model "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		--source-file "$(INKLING_UPSTREAM)/src/models/inkling2.cpp" \
		--out "$(INKLING_GATE_CAPTURE_OUT)"

INKLING_OUTPUT_PROJECTION_BIN ?= $(BUILD)/inkling_layer0_output_projection_capture
INKLING_OUTPUT_PROJECTION_TRACE ?= $(BUILD)/p1-368-layer0-output-projection.tsv
INKLING_OUTPUT_PROJECTION_WEIGHT ?= $(BUILD)/p1-368-attn-output-q6-k.bin
INKLING_OUTPUT_PROJECTION_CAPTURE ?= docs/history/evidence/2026-12-07-p1-368-layer0-output-projection.tsv.gz
INKLING_OUTPUT_PROJECTION_OUT ?= build/p1-368-validation.json

build-inkling-layer0-output-projection: $(INKLING_OUTPUT_PROJECTION_BIN)

$(INKLING_OUTPUT_PROJECTION_BIN): scripts/reference/inkling_layer0_output_projection_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-output-projection: $(INKLING_OUTPUT_PROJECTION_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_OUTPUT_PROJECTION_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_OUTPUT_PROJECTION_TRACE)" \
		"$(INKLING_OUTPUT_PROJECTION_WEIGHT)"

test-inkling-layer0-output-projection: capture-inkling-layer0-output-projection
	python3 scripts/verify_inkling_layer0_output_projection.py \
		--capture "$(INKLING_OUTPUT_PROJECTION_TRACE)" \
		--weight-payload "$(INKLING_OUTPUT_PROJECTION_WEIGHT)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_output_projection_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_OUTPUT_PROJECTION_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_OUTPUT_PROJECTION_OUT)"

INKLING_POST_CONV_BIN ?= $(BUILD)/inkling_layer0_post_conv_capture
INKLING_POST_CONV_TRACE ?= $(BUILD)/p1-369-post-conv.tsv
INKLING_POST_CONV_CAPTURE ?= docs/history/evidence/2026-12-07-p1-369-post-conv.tsv.gz
INKLING_POST_CONV_OUT ?= build/p1-369-validation.json

build-inkling-layer0-post-conv: $(INKLING_POST_CONV_BIN)

$(INKLING_POST_CONV_BIN): scripts/reference/inkling_layer0_post_conv_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-post-conv: $(INKLING_POST_CONV_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_POST_CONV_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_POST_CONV_TRACE)"

test-inkling-layer0-post-conv: capture-inkling-layer0-post-conv
	python3 scripts/verify_inkling_layer0_post_conv.py \
		--capture "$(INKLING_POST_CONV_TRACE)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_post_conv_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_POST_CONV_BIN) | cut -d' ' -f1)" \
		--upstream-source-sha256 "$$(sha256sum $(INKLING_UPSTREAM)/src/models/inkling2.cpp | cut -d' ' -f1)" \
		--out "$(INKLING_POST_CONV_OUT)"

INKLING_POSITION_AUDIT_OUT ?= build/p1-370-validation.json

test-inkling-layer0-batch-positions:
	python3 scripts/verify_inkling_layer0_batch_positions.py \
		--prior-trace docs/history/evidence/2026-12-05-p1-177-upstream-all-q6-projections.tsv \
		--prior-validation docs/history/evidence/2026-12-05-p1-177-all-q6-projections.json \
		--legacy-replay docs/history/evidence/2026-12-07-p1-370-replay-q6.tsv \
		--zero-position-capture docs/history/evidence/2026-12-07-p1-368-layer0-output-projection-zero-position-superseded.tsv.gz \
		--positioned-capture docs/history/evidence/2026-12-07-p1-368-layer0-output-projection.tsv.gz \
		--batch-source $(INKLING_UPSTREAM)/src/llama-batch.cpp \
		--batch-header $(INKLING_UPSTREAM)/src/llama-batch.h \
		--out "$(INKLING_POSITION_AUDIT_OUT)"

INKLING_FFN_JOIN_OUT ?= build/p1-372-validation.json

test-inkling-layer0-ffn-input-join:
	python3 scripts/verify_inkling_layer0_ffn_input_join.py \
		--capture docs/history/evidence/2026-12-07-p1-369-post-conv.tsv.gz \
		--post-conv-validation docs/history/evidence/2026-12-07-p1-369-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--context-source $(INKLING_UPSTREAM)/src/llama-context.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out "$(INKLING_FFN_JOIN_OUT)"

.PHONY: build-inkling-layer0-ffn-mix capture-inkling-layer0-ffn-mix test-inkling-layer0-ffn-mix

INKLING_FFN_MIX_BIN ?= $(BUILD)/inkling_layer0_ffn_mix_capture
INKLING_FFN_MIX_TRACE ?= $(BUILD)/p1-373-ffn-mix.tsv
INKLING_FFN_MIX_OUT ?= build/p1-373-validation.json

build-inkling-layer0-ffn-mix: $(INKLING_FFN_MIX_BIN)

$(INKLING_FFN_MIX_BIN): scripts/reference/inkling_layer0_ffn_mix_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-ffn-mix: $(INKLING_FFN_MIX_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_FFN_MIX_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_FFN_MIX_TRACE)"

test-inkling-layer0-ffn-mix: capture-inkling-layer0-ffn-mix
	python3 scripts/verify_inkling_layer0_ffn_mix.py \
		--capture "$(INKLING_FFN_MIX_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_ffn_mix_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_FFN_MIX_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_FFN_MIX_OUT)"

.PHONY: build-inkling-layer0-moe-router capture-inkling-layer0-moe-router test-inkling-layer0-moe-router
INKLING_MOE_ROUTER_BIN ?= $(BUILD)/inkling_layer0_moe_router_capture
INKLING_MOE_ROUTER_TRACE ?= $(BUILD)/p1-374-moe-router.tsv
INKLING_MOE_ROUTER_OUT ?= build/p1-374-validation.json

build-inkling-layer0-moe-router: $(INKLING_MOE_ROUTER_BIN)

$(INKLING_MOE_ROUTER_BIN): scripts/reference/inkling_layer0_moe_router_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-moe-router: $(INKLING_MOE_ROUTER_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_MOE_ROUTER_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_MOE_ROUTER_TRACE)"

test-inkling-layer0-moe-router: capture-inkling-layer0-moe-router
	python3 scripts/verify_inkling_layer0_moe_router.py \
		--capture "$(INKLING_MOE_ROUTER_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_moe_router_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_MOE_ROUTER_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_MOE_ROUTER_OUT)"

.PHONY: build-inkling-layer1-moe-router capture-inkling-layer1-moe-router test-inkling-layer1-moe-router
INKLING_LAYER1_MOE_ROUTER_SRC ?= scripts/reference/inkling_layer1_moe_router_capture.cpp
INKLING_LAYER1_MOE_ROUTER_REMOTE_BIN ?= /tmp/p1-387-moe-router
INKLING_LAYER1_MOE_ROUTER_TRACE ?= $(BUILD)/p1-387-moe-router.tsv
INKLING_LAYER1_MOE_ROUTER_OUT ?= build/p1-387-validation.json
INKLING_LAYER1_MOE_ROUTER_FFN_MIX_CAPTURE ?= docs/history/evidence/2026-12-07-p1-386-layer1-ffn-mix.tsv.gz

build-inkling-layer1-moe-router: $(INKLING_LAYER1_MOE_ROUTER_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-387-moe-router.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-387-moe-router.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_MOE_ROUTER_REMOTE_BIN)'

capture-inkling-layer1-moe-router: build-inkling-layer1-moe-router
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_MOE_ROUTER_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-387-moe-router.tsv >/tmp/p1-387-run.log 2>&1; tail -n 3 /tmp/p1-387-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_MOE_ROUTER_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-387-moe-router.tsv $(INKLING_LAYER1_MOE_ROUTER_TRACE)

test-inkling-layer1-moe-router: capture-inkling-layer1-moe-router
	python3 scripts/verify_inkling_layer1_moe_router.py \
		--capture "$(INKLING_LAYER1_MOE_ROUTER_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--ffn-mix-capture "$(INKLING_LAYER1_MOE_ROUTER_FFN_MIX_CAPTURE)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_MOE_ROUTER_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_MOE_ROUTER_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_MOE_ROUTER_OUT)"

.PHONY: build-inkling-layer2-moe-router capture-inkling-layer2-moe-router test-inkling-layer2-moe-router
INKLING_LAYER2_MOE_ROUTER_SRC ?= scripts/reference/inkling_layer2_moe_router_capture.cpp
INKLING_LAYER2_MOE_ROUTER_REMOTE_BIN ?= /tmp/p1-401-moe-router
INKLING_LAYER2_MOE_ROUTER_TRACE ?= $(BUILD)/p1-401-moe-router.tsv
INKLING_LAYER2_MOE_ROUTER_OUT ?= build/p1-401-validation.json
INKLING_LAYER2_MOE_ROUTER_FFN_MIX_CAPTURE ?= docs/history/evidence/2026-12-07-p1-400-ffn-mix.tsv.gz

build-inkling-layer2-moe-router: $(INKLING_LAYER2_MOE_ROUTER_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-401-moe-router.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-401-moe-router.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_MOE_ROUTER_REMOTE_BIN)'

capture-inkling-layer2-moe-router: build-inkling-layer2-moe-router
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_MOE_ROUTER_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-401-moe-router.tsv >/tmp/p1-401-run.log 2>&1; tail -n 3 /tmp/p1-401-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_MOE_ROUTER_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-401-moe-router.tsv $(INKLING_LAYER2_MOE_ROUTER_TRACE)

test-inkling-layer2-moe-router: capture-inkling-layer2-moe-router
	python3 scripts/verify_inkling_layer2_moe_router.py \
		--capture "$(INKLING_LAYER2_MOE_ROUTER_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--ffn-mix-capture "$(INKLING_LAYER2_MOE_ROUTER_FFN_MIX_CAPTURE)" \
		--ffn-mix-validation docs/history/evidence/2026-12-07-p1-400-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_MOE_ROUTER_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_MOE_ROUTER_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER2_MOE_ROUTER_OUT)"

.PHONY: build-inkling-layer1-moe-ffn capture-inkling-layer1-moe-ffn test-inkling-layer1-moe-ffn
INKLING_LAYER1_MOE_FFN_SRC ?= scripts/reference/inkling_layer1_moe_ffn_capture.cpp
INKLING_LAYER1_MOE_FFN_REMOTE_BIN ?= /tmp/p1-388-moe-ffn
INKLING_LAYER1_MOE_FFN_TRACE ?= $(BUILD)/p1-388-moe-ffn.tsv
INKLING_LAYER1_MOE_FFN_OUT ?= build/p1-388-validation.json
INKLING_LAYER1_MOE_ROUTER_CAPTURE ?= docs/history/evidence/2026-12-07-p1-387-layer1-moe-router.tsv.gz

build-inkling-layer1-moe-ffn: $(INKLING_LAYER1_MOE_FFN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-388-moe-ffn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-388-moe-ffn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_MOE_FFN_REMOTE_BIN)'

capture-inkling-layer1-moe-ffn: build-inkling-layer1-moe-ffn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_MOE_FFN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-388-moe-ffn.tsv >/tmp/p1-388-run.log 2>&1; tail -n 3 /tmp/p1-388-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_MOE_FFN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-388-moe-ffn.tsv $(INKLING_LAYER1_MOE_FFN_TRACE)

test-inkling-layer1-moe-ffn: capture-inkling-layer1-moe-ffn
	python3 scripts/verify_inkling_layer1_moe_ffn.py \
		--capture "$(INKLING_LAYER1_MOE_FFN_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--router-capture "$(INKLING_LAYER1_MOE_ROUTER_CAPTURE)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_MOE_FFN_OUT)"

.PHONY: build-inkling-layer2-moe-ffn capture-inkling-layer2-moe-ffn test-inkling-layer2-moe-ffn
INKLING_LAYER2_MOE_FFN_SRC ?= scripts/reference/inkling_layer2_moe_ffn_capture.cpp
INKLING_LAYER2_MOE_FFN_REMOTE_BIN ?= /tmp/p1-402-moe-ffn
INKLING_LAYER2_MOE_FFN_TRACE ?= $(BUILD)/p1-402-moe-ffn.tsv
INKLING_LAYER2_MOE_FFN_OUT ?= build/p1-402-validation.json
INKLING_LAYER2_MOE_ROUTER_CAPTURE ?= docs/history/evidence/2026-12-07-p1-401-moe-router.tsv.gz

build-inkling-layer2-moe-ffn: $(INKLING_LAYER2_MOE_FFN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-402-moe-ffn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-402-moe-ffn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_MOE_FFN_REMOTE_BIN)'

capture-inkling-layer2-moe-ffn: build-inkling-layer2-moe-ffn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_MOE_FFN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-402-moe-ffn.tsv >/tmp/p1-402-run.log 2>&1; tail -n 3 /tmp/p1-402-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_MOE_FFN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-402-moe-ffn.tsv $(INKLING_LAYER2_MOE_FFN_TRACE)

test-inkling-layer2-moe-ffn: capture-inkling-layer2-moe-ffn
	python3 scripts/verify_inkling_layer2_moe_ffn.py \
		--capture "$(INKLING_LAYER2_MOE_FFN_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--router-capture "$(INKLING_LAYER2_MOE_ROUTER_CAPTURE)" \
		--router-validation docs/history/evidence/2026-12-07-p1-401-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER2_MOE_FFN_OUT)"

.PHONY: build-inkling-layer0-moe-ffn capture-inkling-layer0-moe-ffn test-inkling-layer0-moe-ffn
INKLING_MOE_FFN_BIN ?= $(BUILD)/inkling_layer0_moe_ffn_capture
INKLING_MOE_FFN_TRACE ?= $(BUILD)/p1-375-moe-ffn.tsv
INKLING_MOE_FFN_OUT ?= build/p1-375-validation.json

build-inkling-layer0-moe-ffn: $(INKLING_MOE_FFN_BIN)

$(INKLING_MOE_FFN_BIN): scripts/reference/inkling_layer0_moe_ffn_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-moe-ffn: $(INKLING_MOE_FFN_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_MOE_FFN_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_MOE_FFN_TRACE)"

test-inkling-layer0-moe-ffn: capture-inkling-layer0-moe-ffn
	python3 scripts/verify_inkling_layer0_moe_ffn.py \
		--capture "$(INKLING_MOE_FFN_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_moe_ffn_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_MOE_FFN_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_MOE_FFN_OUT)"

.PHONY: build-inkling-layer0-ffn-post-conv capture-inkling-layer0-ffn-post-conv test-inkling-layer0-ffn-post-conv
INKLING_FFN_POST_CONV_BIN ?= $(BUILD)/inkling_layer0_ffn_post_conv_capture
INKLING_FFN_POST_CONV_TRACE ?= $(BUILD)/p1-376-post-conv.tsv
INKLING_FFN_POST_CONV_OUT ?= build/p1-376-validation.json

build-inkling-layer0-ffn-post-conv: $(INKLING_FFN_POST_CONV_BIN)

$(INKLING_FFN_POST_CONV_BIN): scripts/reference/inkling_layer0_ffn_post_conv_capture.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-I$(INKLING_UPSTREAM)/include -I$(INKLING_UPSTREAM)/ggml/include $< \
		-L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(abspath $(INKLING_UPSTREAM_BUILD)/bin) \
		-lllama -lggml -lggml-cpu -lggml-base -o $@

capture-inkling-layer0-ffn-post-conv: $(INKLING_FFN_POST_CONV_BIN)
	CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_FFN_POST_CONV_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" "$(INKLING_FFN_POST_CONV_TRACE)"

test-inkling-layer0-ffn-post-conv: capture-inkling-layer0-ffn-post-conv
	python3 scripts/verify_inkling_layer0_ffn_post_conv.py \
		--capture "$(INKLING_FFN_POST_CONV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum scripts/reference/inkling_layer0_ffn_post_conv_capture.cpp | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(sha256sum $(INKLING_FFN_POST_CONV_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_FFN_POST_CONV_OUT)"

.PHONY: build-inkling-layer1-ffn-post-conv capture-inkling-layer1-ffn-post-conv test-inkling-layer1-ffn-post-conv
INKLING_LAYER1_FFN_POST_CONV_SRC ?= scripts/reference/inkling_layer1_ffn_post_conv_capture.cpp
INKLING_LAYER1_FFN_POST_CONV_REMOTE_BIN ?= /tmp/p1-389-ffn-post-conv
INKLING_LAYER1_FFN_POST_CONV_TRACE ?= $(BUILD)/p1-389-ffn-post-conv.tsv
INKLING_LAYER1_FFN_POST_CONV_OUT ?= build/p1-389-validation.json
INKLING_LAYER1_MOE_FFN_CAPTURE ?= docs/history/evidence/2026-12-07-p1-388-layer1-moe-ffn.tsv.gz
INKLING_LAYER1_FFN_INPUT_JOIN_CAPTURE ?= docs/history/evidence/2026-12-07-p1-385-layer1-ffn-input-join.tsv.gz

build-inkling-layer1-ffn-post-conv: $(INKLING_LAYER1_FFN_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-389-ffn-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-389-ffn-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_FFN_POST_CONV_REMOTE_BIN)'

capture-inkling-layer1-ffn-post-conv: build-inkling-layer1-ffn-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_FFN_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-389-ffn-post-conv.tsv >/tmp/p1-389-run.log 2>&1; tail -n 3 /tmp/p1-389-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_FFN_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-389-ffn-post-conv.tsv $(INKLING_LAYER1_FFN_POST_CONV_TRACE)

test-inkling-layer1-ffn-post-conv: capture-inkling-layer1-ffn-post-conv
	python3 scripts/verify_inkling_layer1_ffn_post_conv.py \
		--capture "$(INKLING_LAYER1_FFN_POST_CONV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-ffn-capture "$(INKLING_LAYER1_MOE_FFN_CAPTURE)" \
		--ffn-input-join-capture "$(INKLING_LAYER1_FFN_INPUT_JOIN_CAPTURE)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_FFN_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_FFN_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_FFN_POST_CONV_OUT)"

.PHONY: build-inkling-layer2-ffn-post-conv capture-inkling-layer2-ffn-post-conv test-inkling-layer2-ffn-post-conv
INKLING_LAYER2_FFN_POST_CONV_SRC ?= scripts/reference/inkling_layer2_ffn_post_conv_capture.cpp
INKLING_LAYER2_FFN_POST_CONV_REMOTE_BIN ?= /tmp/p1-403-ffn-post-conv
INKLING_LAYER2_FFN_POST_CONV_TRACE ?= $(BUILD)/p1-403-ffn-post-conv.tsv
INKLING_LAYER2_FFN_POST_CONV_OUT ?= build/p1-403-validation.json
INKLING_LAYER2_MOE_FFN_CAPTURE ?= docs/history/evidence/2026-12-07-p1-402-moe-ffn.tsv.gz
INKLING_LAYER2_FFN_INPUT_JOIN_CAPTURE ?= docs/history/evidence/2026-12-07-p1-399-ffn-input-join.tsv.gz

build-inkling-layer2-ffn-post-conv: $(INKLING_LAYER2_FFN_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-403-ffn-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-403-ffn-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_FFN_POST_CONV_REMOTE_BIN)'

capture-inkling-layer2-ffn-post-conv: build-inkling-layer2-ffn-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_FFN_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-403-ffn-post-conv.tsv >/tmp/p1-403-run.log 2>&1; tail -n 3 /tmp/p1-403-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_FFN_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-403-ffn-post-conv.tsv $(INKLING_LAYER2_FFN_POST_CONV_TRACE)

test-inkling-layer2-ffn-post-conv: capture-inkling-layer2-ffn-post-conv
	python3 scripts/verify_inkling_layer2_ffn_post_conv.py \
		--capture "$(INKLING_LAYER2_FFN_POST_CONV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-ffn-capture "$(INKLING_LAYER2_MOE_FFN_CAPTURE)" \
		--moe-ffn-validation docs/history/evidence/2026-12-07-p1-402-validation.json \
		--ffn-input-join-capture "$(INKLING_LAYER2_FFN_INPUT_JOIN_CAPTURE)" \
		--ffn-input-join-validation docs/history/evidence/2026-12-07-p1-399-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_FFN_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_FFN_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER2_FFN_POST_CONV_OUT)"

.PHONY: build-inkling-layer2-attention-bridge capture-inkling-layer2-attention-bridge test-inkling-layer2-attention-bridge
INKLING_LAYER2_BRIDGE_SRC ?= scripts/reference/inkling_layer2_attention_bridge_capture.cpp
INKLING_LAYER2_BRIDGE_REMOTE_BIN ?= /tmp/p1-390-attention-bridge
INKLING_LAYER2_BRIDGE_TRACE ?= $(BUILD)/p1-390-attention-bridge.tsv
INKLING_LAYER2_BRIDGE_OUT ?= build/p1-390-validation.json
build-inkling-layer2-attention-bridge: $(INKLING_LAYER2_BRIDGE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-390-attention-bridge.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-390-attention-bridge.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_BRIDGE_REMOTE_BIN)'

capture-inkling-layer2-attention-bridge: build-inkling-layer2-attention-bridge
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_BRIDGE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-390-attention-bridge.tsv >/tmp/p1-390-run.log 2>&1; tail -n 3 /tmp/p1-390-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_BRIDGE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-390-attention-bridge.tsv $(INKLING_LAYER2_BRIDGE_TRACE)

test-inkling-layer2-attention-bridge: capture-inkling-layer2-attention-bridge
	python3 scripts/verify_inkling_layer2_attention_bridge.py \
		--capture "$(INKLING_LAYER2_BRIDGE_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--llama-graph-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--layer1-ffn-capture docs/history/evidence/2026-12-07-p1-389-layer1-ffn-post-conv.tsv.gz \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_BRIDGE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_BRIDGE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER2_BRIDGE_OUT)"

.PHONY: build-inkling-layer3-attention-bridge capture-inkling-layer3-attention-bridge test-inkling-layer3-attention-bridge
INKLING_LAYER3_BRIDGE_SRC ?= scripts/reference/inkling_layer3_attention_bridge_capture.cpp
INKLING_LAYER3_BRIDGE_REMOTE_BIN ?= /tmp/p1-404-attention-bridge
INKLING_LAYER3_BRIDGE_TRACE ?= $(BUILD)/p1-404-attention-bridge.tsv
INKLING_LAYER3_BRIDGE_OUT ?= build/p1-404-validation.json
INKLING_LAYER3_BRIDGE_PRIOR_CAPTURE ?= docs/history/evidence/2026-12-07-p1-403-ffn-post-conv.tsv.gz

build-inkling-layer3-attention-bridge: $(INKLING_LAYER3_BRIDGE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-404-attention-bridge.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-404-attention-bridge.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_BRIDGE_REMOTE_BIN)'

capture-inkling-layer3-attention-bridge: build-inkling-layer3-attention-bridge
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_BRIDGE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-404-attention-bridge.tsv >/tmp/p1-404-run.log 2>&1; tail -n 3 /tmp/p1-404-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_BRIDGE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-404-attention-bridge.tsv $(INKLING_LAYER3_BRIDGE_TRACE)

test-inkling-layer3-attention-bridge: capture-inkling-layer3-attention-bridge
	python3 scripts/verify_inkling_layer3_attention_bridge.py \
		--capture "$(INKLING_LAYER3_BRIDGE_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--llama-graph-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--layer2-ffn-capture "$(INKLING_LAYER3_BRIDGE_PRIOR_CAPTURE)" \
		--layer2-ffn-validation docs/history/evidence/2026-12-07-p1-403-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_BRIDGE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_BRIDGE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER3_BRIDGE_OUT)"

.PHONY: build-inkling-layer2-qkv-projection capture-inkling-layer2-qkv-projection test-inkling-layer2-qkv-projection
INKLING_LAYER2_QKV_SRC ?= scripts/reference/inkling_layer2_qkv_projection_capture.cpp
INKLING_LAYER2_QKV_REMOTE_BIN ?= /tmp/p1-391-qkv-projection
INKLING_LAYER2_QKV_TRACE ?= $(BUILD)/p1-391-qkv-projection.tsv
INKLING_LAYER2_QKV_WEIGHTS ?= $(BUILD)/p1-391-qkv-weights

build-inkling-layer2-qkv-projection: $(INKLING_LAYER2_QKV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-391-qkv-projection.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-391-qkv-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_QKV_REMOTE_BIN)'

capture-inkling-layer2-qkv-projection: build-inkling-layer2-qkv-projection
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; rm -rf /tmp/p1-391-qkv-weights; \
		CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_LAYER2_QKV_REMOTE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" /tmp/p1-391-qkv-projection.tsv \
		/tmp/p1-391-qkv-weights >/tmp/p1-391-run.log 2>&1; tail -n 3 /tmp/p1-391-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_QKV_TRACE)) $(INKLING_LAYER2_QKV_WEIGHTS)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-391-qkv-projection.tsv $(INKLING_LAYER2_QKV_TRACE)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-391-qkv-weights/*.bin $(INKLING_LAYER2_QKV_WEIGHTS)/

$(BUILD)/test_inkling_layer2_qkv_projection: \
		01-qwen3-inference/test_inkling_layer2_qkv_projection.c \
		shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h \
		shared/inkling_q6_k_runtime.c shared/inkling_q6_k_runtime.h \
		$(BUILD)/q5_k_matmul.o $(BUILD)/q6_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-inkling-layer2-qkv-projection: capture-inkling-layer2-qkv-projection $(BUILD)/test_inkling_layer2_qkv_projection test-q5-matvec test-q6-runtime
	python3 scripts/audit_isa.py --no-avx $(BUILD)/test_inkling_layer2_qkv_projection
	python3 scripts/verify_inkling_layer2_qkv_projection.py \
		--capture "$(INKLING_LAYER2_QKV_TRACE)" --weights "$(INKLING_LAYER2_QKV_WEIGHTS)" \
		--upstream-bridge docs/history/evidence/2026-12-07-p1-390-layer1-layer2-attention-bridge.tsv.gz \
		--runner "$(BUILD)/test_inkling_layer2_qkv_projection" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_QKV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_QKV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-391-validation.json

.PHONY: build-inkling-layer3-qkv-projection capture-inkling-layer3-qkv-projection test-inkling-layer3-qkv-projection
INKLING_LAYER3_QKV_SRC ?= scripts/reference/inkling_layer3_qkv_projection_capture.cpp
INKLING_LAYER3_QKV_REMOTE_BIN ?= /tmp/p1-405-qkv-projection
INKLING_LAYER3_QKV_TRACE ?= $(BUILD)/p1-405-qkv-projection.tsv
INKLING_LAYER3_QKV_WEIGHTS ?= $(BUILD)/p1-405-qkv-weights

build-inkling-layer3-qkv-projection: $(INKLING_LAYER3_QKV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-405-qkv-projection.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-405-qkv-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_QKV_REMOTE_BIN)'

capture-inkling-layer3-qkv-projection: build-inkling-layer3-qkv-projection
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; rm -rf /tmp/p1-405-qkv-weights; \
		CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_LAYER3_QKV_REMOTE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" /tmp/p1-405-qkv-projection.tsv \
		/tmp/p1-405-qkv-weights >/tmp/p1-405-run.log 2>&1; tail -n 3 /tmp/p1-405-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_QKV_TRACE)) $(INKLING_LAYER3_QKV_WEIGHTS)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-405-qkv-projection.tsv $(INKLING_LAYER3_QKV_TRACE)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-405-qkv-weights/*.bin $(INKLING_LAYER3_QKV_WEIGHTS)/

$(BUILD)/test_inkling_layer3_qkv_projection: \
		01-qwen3-inference/test_inkling_layer3_qkv_projection.c \
		shared/inkling_q4_k_runtime.c shared/inkling_q4_k_runtime.h \
		$(BUILD)/q4_k_matmul.o $(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-inkling-layer3-qkv-projection: capture-inkling-layer3-qkv-projection $(BUILD)/test_inkling_layer3_qkv_projection test-q4-k-q8-k test-q4-k-runtime
	python3 scripts/audit_isa.py --no-avx $(BUILD)/test_inkling_layer3_qkv_projection
	python3 scripts/verify_inkling_layer3_qkv_projection.py \
		--capture "$(INKLING_LAYER3_QKV_TRACE)" --weights "$(INKLING_LAYER3_QKV_WEIGHTS)" \
		--upstream-bridge docs/history/evidence/2026-12-07-p1-404-attention-bridge.tsv.gz \
		--upstream-bridge-validation docs/history/evidence/2026-12-07-p1-404-validation.json \
		--runner "$(BUILD)/test_inkling_layer3_qkv_projection" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_QKV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_QKV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-405-validation.json

.PHONY: build-inkling-layer4-qkv-projection capture-inkling-layer4-qkv-projection test-inkling-layer4-qkv-projection
INKLING_LAYER4_QKV_SRC ?= scripts/reference/inkling_layer4_qkv_projection_capture.cpp
INKLING_LAYER4_QKV_REMOTE_BIN ?= /tmp/p1-419-qkv-projection
INKLING_LAYER4_QKV_TRACE ?= $(BUILD)/p1-419-qkv-projection.tsv
INKLING_LAYER4_QKV_WEIGHTS ?= $(BUILD)/p1-419-qkv-weights

build-inkling-layer4-qkv-projection: $(INKLING_LAYER4_QKV_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-419-qkv-projection.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-419-qkv-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_QKV_REMOTE_BIN)'

capture-inkling-layer4-qkv-projection: build-inkling-layer4-qkv-projection
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; rm -rf /tmp/p1-419-qkv-weights; \
		CUDA_VISIBLE_DEVICES= taskset -c 0 $(INKLING_LAYER4_QKV_REMOTE_BIN) \
		"$(INKLING_ATTENTION_CAPTURE_MODEL)" /tmp/p1-419-qkv-projection.tsv \
		/tmp/p1-419-qkv-weights >/tmp/p1-419-run.log 2>&1; tail -n 3 /tmp/p1-419-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_QKV_TRACE)) $(INKLING_LAYER4_QKV_WEIGHTS)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-419-qkv-projection.tsv $(INKLING_LAYER4_QKV_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-419-qkv-weights/*.bin $(INKLING_LAYER4_QKV_WEIGHTS)/

$(BUILD)/test_inkling_layer4_qkv_projection: \
		01-qwen3-inference/test_inkling_layer4_qkv_projection.c \
		shared/inkling_iq4_xs_runtime.c shared/inkling_iq4_xs_runtime.h \
		shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h \
		shared/inkling_q6_k_runtime.c shared/inkling_q6_k_runtime.h \
		$(BUILD)/iq4_xs_matmul.o $(BUILD)/q5_k_matmul.o \
		$(BUILD)/q6_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-inkling-layer4-qkv-projection: capture-inkling-layer4-qkv-projection $(BUILD)/test_inkling_layer4_qkv_projection test-iq4-xs-runtime test-q5-kernel test-q6-kernel test-q5-matvec test-q6-runtime
	python3 scripts/audit_isa.py --no-avx $(BUILD)/test_inkling_layer4_qkv_projection
	python3 scripts/verify_inkling_layer4_qkv_projections.py \
		--capture "$(INKLING_LAYER4_QKV_TRACE)" --weights "$(INKLING_LAYER4_QKV_WEIGHTS)" \
		--upstream-bridge docs/history/evidence/2026-12-07-p1-418-attention-bridge.tsv.gz \
		--upstream-bridge-validation docs/history/evidence/2026-12-07-p1-418-validation.json \
		--runner "$(BUILD)/test_inkling_layer4_qkv_projection" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_QKV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_QKV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-420-validation.json

.PHONY: test-iq4-xs-runtime
$(BUILD)/iq4_xs_matmul.o: shared/iq4_xs_matmul.asm | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

$(BUILD)/test_iq4_xs_runtime: 01-qwen3-inference/test_iq4_xs_runtime.c \
		shared/inkling_iq4_xs_runtime.c shared/inkling_iq4_xs_runtime.h \
		$(BUILD)/iq4_xs_matmul.o $(BUILD)/math_scalar.o \
		scripts/reference/iq4_xs_projection_oracle.c
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -lm -o $@

test-iq4-xs-runtime: $(BUILD)/test_iq4_xs_runtime
	python3 scripts/audit_isa.py --no-avx $(BUILD)/iq4_xs_matmul.o
	python3 scripts/audit_isa.py --no-avx $(BUILD)/test_iq4_xs_runtime
	$(BUILD)/test_iq4_xs_runtime
	$(BUILD)/test_iq4_xs_runtime --invalid

.PHONY: benchmark-inkling-layer4-iq4-xs
$(BUILD)/bench_iq4_xs_matmul: 01-qwen3-inference/bench_iq4_xs_matmul.c \
		$(BUILD)/iq4_xs_matmul.o $(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -lm -o $@

benchmark-inkling-layer4-iq4-xs: $(BUILD)/bench_iq4_xs_matmul
	python3 scripts/prepare_iq4_xs_benchmark_fixture.py \
		--capture docs/history/evidence/2026-12-07-p1-419-qkv-projection.tsv.gz \
		--weights build/p1-419-qkv-weights --out build/p1-421-fixture.bin
	scp -o ConnectTimeout=10 01-qwen3-inference/bench_iq4_xs_matmul.c \
		$(BUILD)/iq4_xs_matmul.o $(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o \
		build/p1-421-fixture.bin $(INKLING_LAYER1_BRIDGE_HOST):/tmp/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; \
		gcc -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c \
		/tmp/bench_iq4_xs_matmul.c /tmp/iq4_xs_matmul.o /tmp/q5_k_matmul.o \
		/tmp/math_scalar.o -lm -o /tmp/p1-421-bench; \
		{ date -u +timestamp=%Y-%m-%dT%H:%M:%SZ; lscpu | grep -E "Model name|CPU\\(s\\)|Thread|Core|Socket|NUMA"; \
		grep -m1 "^flags" /proc/cpuinfo; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; \
		cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; \
		nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,power.draw,power.limit --format=csv,noheader; } > /tmp/p1-421-hardware.txt; \
		sha256sum /tmp/p1-421-bench >> /tmp/p1-421-hardware.txt; \
		CUDA_VISIBLE_DEVICES= taskset -c 0 /tmp/p1-421-bench < /tmp/p1-421-fixture.bin > /tmp/p1-421-raw.tsv; \
		{ date -u +timestamp=%Y-%m-%dT%H:%M:%SZ; \
		nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,power.draw,power.limit --format=csv,noheader; } >> /tmp/p1-421-hardware.txt'
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-421-raw.tsv \
		$(BUILD)/p1-421-raw.tsv
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-421-hardware.txt \
		$(BUILD)/p1-421-hardware.txt
	python3 scripts/summarize_iq4_xs_benchmark.py \
		--raw $(BUILD)/p1-421-raw.tsv --out $(BUILD)/p1-421-summary.json

.PHONY: build-inkling-layer2-kv-conv capture-inkling-layer2-kv-conv test-inkling-layer2-kv-conv
INKLING_LAYER2_KV_CONV_SRC ?= scripts/reference/inkling_layer2_kv_conv_capture.cpp
INKLING_LAYER2_KV_CONV_REMOTE_BIN ?= /tmp/p1-392-kv-conv
INKLING_LAYER2_KV_CONV_TRACE ?= $(BUILD)/p1-392-kv-conv.tsv

build-inkling-layer2-kv-conv: $(INKLING_LAYER2_KV_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-392-kv-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-392-kv-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_KV_CONV_REMOTE_BIN)'

capture-inkling-layer2-kv-conv: build-inkling-layer2-kv-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_KV_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-392-kv-conv.tsv >/tmp/p1-392-run.log 2>&1; tail -n 3 /tmp/p1-392-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_KV_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-392-kv-conv.tsv $(INKLING_LAYER2_KV_CONV_TRACE)

test-inkling-layer2-kv-conv: capture-inkling-layer2-kv-conv
	python3 scripts/verify_inkling_layer2_kv_conv.py \
		--capture "$(INKLING_LAYER2_KV_CONV_TRACE)" \
		--qkv-capture docs/history/evidence/2026-12-07-p1-391-layer2-qkv-projection.tsv.gz \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_KV_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_KV_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-392-validation.json

.PHONY: build-inkling-layer3-kv-conv capture-inkling-layer3-kv-conv test-inkling-layer3-kv-conv
INKLING_LAYER3_KV_CONV_SRC ?= scripts/reference/inkling_layer3_kv_conv_capture.cpp
INKLING_LAYER3_KV_CONV_REMOTE_BIN ?= /tmp/p1-406-kv-conv
INKLING_LAYER3_KV_CONV_TRACE ?= $(BUILD)/p1-406-kv-conv.tsv
INKLING_LAYER3_QKV_CAPTURE ?= docs/history/evidence/2026-12-07-p1-405-qkv-projection.tsv.gz

build-inkling-layer3-kv-conv: $(INKLING_LAYER3_KV_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-406-kv-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-406-kv-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_KV_CONV_REMOTE_BIN)'

capture-inkling-layer3-kv-conv: build-inkling-layer3-kv-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_KV_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-406-kv-conv.tsv >/tmp/p1-406-run.log 2>&1; tail -n 3 /tmp/p1-406-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_KV_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-406-kv-conv.tsv $(INKLING_LAYER3_KV_CONV_TRACE)

test-inkling-layer3-kv-conv: capture-inkling-layer3-kv-conv
	python3 scripts/verify_inkling_layer3_kv_conv.py \
		--capture "$(INKLING_LAYER3_KV_CONV_TRACE)" \
		--qkv-capture "$(INKLING_LAYER3_QKV_CAPTURE)" \
		--qkv-validation docs/history/evidence/2026-12-07-p1-405-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_KV_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_KV_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-406-validation.json

.PHONY: build-inkling-layer4-kv-conv capture-inkling-layer4-kv-conv test-inkling-layer4-kv-conv
INKLING_LAYER4_KV_CONV_SRC ?= scripts/reference/inkling_layer4_kv_conv_capture.cpp
INKLING_LAYER4_KV_CONV_REMOTE_BIN ?= /tmp/p1-422-kv-conv
INKLING_LAYER4_KV_CONV_TRACE ?= $(BUILD)/p1-422-kv-conv.tsv

build-inkling-layer4-kv-conv: $(INKLING_LAYER4_KV_CONV_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-422-kv-conv.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-422-kv-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_KV_CONV_REMOTE_BIN)'

capture-inkling-layer4-kv-conv: build-inkling-layer4-kv-conv
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_KV_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-422-kv-conv.tsv >/tmp/p1-422-run.log 2>&1; tail -n 3 /tmp/p1-422-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_KV_CONV_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-422-kv-conv.tsv $(INKLING_LAYER4_KV_CONV_TRACE)

test-inkling-layer4-kv-conv: capture-inkling-layer4-kv-conv
	python3 scripts/verify_inkling_layer4_kv_conv.py \
		--capture "$(INKLING_LAYER4_KV_CONV_TRACE)" \
		--qkv-capture docs/history/evidence/2026-12-07-p1-419-qkv-projection.tsv.gz \
		--qkv-validation docs/history/evidence/2026-12-07-p1-420-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_KV_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_KV_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-422-validation.json

.PHONY: test-inkling-layer4-kv-norm
test-inkling-layer4-kv-norm:
	python3 scripts/verify_inkling_layer4_kv_norm.py \
		--capture docs/history/evidence/2026-12-07-p1-422-kv-conv.tsv.gz \
		--p1422-validation docs/history/evidence/2026-12-07-p1-422-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--cpu-ops-source docs/history/evidence/2026-12-07-p1-423-pinned-ggml-cpu-ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out build/p1-423-validation.json

.PHONY: test-inkling-layer2-kv-norm
test-inkling-layer2-kv-norm:
	python3 scripts/verify_inkling_layer2_kv_norm.py \
		--capture docs/history/evidence/2026-12-07-p1-392-layer2-kv-conv.tsv.gz \
		--p1392-validation docs/history/evidence/2026-12-07-p1-392-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out build/p1-393-validation.json

.PHONY: test-inkling-layer3-kv-norm
test-inkling-layer3-kv-norm:
	python3 scripts/verify_inkling_layer3_kv_norm.py \
		--capture docs/history/evidence/2026-12-07-p1-406-kv-conv.tsv.gz \
		--p1406-validation docs/history/evidence/2026-12-07-p1-406-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out build/p1-407-validation.json

.PHONY: build-inkling-layer2-relative-logits capture-inkling-layer2-relative-logits test-inkling-layer2-relative-logits
INKLING_LAYER2_RELATIVE_SRC ?= scripts/reference/inkling_layer2_relative_logits_capture.cpp
INKLING_LAYER2_RELATIVE_REMOTE_BIN ?= /tmp/p1-394-relative-logits
INKLING_LAYER2_RELATIVE_TRACE ?= $(BUILD)/p1-394-relative-logits.tsv

build-inkling-layer2-relative-logits: $(INKLING_LAYER2_RELATIVE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-394-relative-logits.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-394-relative-logits.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_RELATIVE_REMOTE_BIN)'

capture-inkling-layer2-relative-logits: build-inkling-layer2-relative-logits
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_RELATIVE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-394-relative-logits.tsv >/tmp/p1-394-run.log 2>&1; tail -n 3 /tmp/p1-394-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_RELATIVE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-394-relative-logits.tsv $(INKLING_LAYER2_RELATIVE_TRACE)

test-inkling-layer2-relative-logits: capture-inkling-layer2-relative-logits
	python3 scripts/verify_inkling_layer2_relative_logits.py \
		--capture "$(INKLING_LAYER2_RELATIVE_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_RELATIVE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_RELATIVE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-394-validation.json

.PHONY: build-inkling-layer3-relative-logits capture-inkling-layer3-relative-logits test-inkling-layer3-relative-logits
INKLING_LAYER3_RELATIVE_SRC ?= scripts/reference/inkling_layer3_relative_logits_capture.cpp
INKLING_LAYER3_RELATIVE_REMOTE_BIN ?= /tmp/p1-408-relative-logits
INKLING_LAYER3_RELATIVE_TRACE ?= $(BUILD)/p1-408-relative-logits.tsv

build-inkling-layer3-relative-logits: $(INKLING_LAYER3_RELATIVE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-408-relative-logits.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-408-relative-logits.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_RELATIVE_REMOTE_BIN)'

capture-inkling-layer3-relative-logits: build-inkling-layer3-relative-logits
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_RELATIVE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-408-relative-logits.tsv >/tmp/p1-408-run.log 2>&1; tail -n 3 /tmp/p1-408-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_RELATIVE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-408-relative-logits.tsv $(INKLING_LAYER3_RELATIVE_TRACE)

test-inkling-layer3-relative-logits: capture-inkling-layer3-relative-logits
	python3 scripts/verify_inkling_layer3_relative_logits.py \
		--capture "$(INKLING_LAYER3_RELATIVE_TRACE)" \
		--bridge-capture docs/history/evidence/2026-12-07-p1-404-attention-bridge.tsv.gz \
		--bridge-validation docs/history/evidence/2026-12-07-p1-404-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_RELATIVE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_RELATIVE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-408-validation.json

.PHONY: build-inkling-layer4-relative-logits capture-inkling-layer4-relative-logits test-inkling-layer4-relative-logits
INKLING_LAYER4_RELATIVE_SRC ?= scripts/reference/inkling_layer4_relative_logits_capture.cpp
INKLING_LAYER4_RELATIVE_REMOTE_BIN ?= /tmp/p1-424-relative-logits
INKLING_LAYER4_RELATIVE_TRACE ?= $(BUILD)/p1-424-relative-logits.tsv
INKLING_LAYER4_RELATIVE_WEIGHTS ?= $(BUILD)/p1-424-relative-logits-weights

build-inkling-layer4-relative-logits: $(INKLING_LAYER4_RELATIVE_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-424-relative-logits.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-424-relative-logits.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_RELATIVE_REMOTE_BIN)'

capture-inkling-layer4-relative-logits: build-inkling-layer4-relative-logits
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; rm -rf /tmp/p1-424-relative-logits-weights; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_RELATIVE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-424-relative-logits.tsv /tmp/p1-424-relative-logits-weights >/tmp/p1-424-run.log 2>&1; tail -n 3 /tmp/p1-424-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_RELATIVE_TRACE)) $(INKLING_LAYER4_RELATIVE_WEIGHTS)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-424-relative-logits.tsv $(INKLING_LAYER4_RELATIVE_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-424-relative-logits-weights/*.bin $(INKLING_LAYER4_RELATIVE_WEIGHTS)/

test-inkling-layer4-relative-logits: capture-inkling-layer4-relative-logits
	python3 scripts/verify_inkling_layer4_relative_logits.py \
		--capture "$(INKLING_LAYER4_RELATIVE_TRACE)" \
		--bridge-capture docs/history/evidence/2026-12-07-p1-418-attention-bridge.tsv.gz \
		--bridge-validation docs/history/evidence/2026-12-07-p1-418-validation.json \
		--qkv-capture docs/history/evidence/2026-12-07-p1-419-qkv-projection.tsv.gz \
		--qkv-validation docs/history/evidence/2026-12-07-p1-420-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_RELATIVE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_RELATIVE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-424-validation.json

.PHONY: test-inkling-layer4-bf16-projections
INKLING_LAYER4_BF16_REMOTE_DIR ?= /tmp/p1-425-bf16
INKLING_LAYER4_BF16_REMOTE_RUNTIME ?= $(INKLING_LAYER4_BF16_REMOTE_DIR)/libbf16.so


$(BUILD)/p1-425-bf16-runtime.stamp: $(BUILD)/inkling_bf16_matmul.o
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p $(INKLING_LAYER4_BF16_REMOTE_DIR)'
	scp shared/inkling_bf16_runtime.c shared/inkling_bf16_runtime.h \
		scripts/reference/bf16_matvec_oracle.c $(INKLING_BF16_ASM_OBJECT) \
		$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_BF16_REMOTE_DIR)/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER4_BF16_REMOTE_DIR); \
		gcc -shared -fPIC -O2 -Wall -Wextra -Werror -ffp-contract=off \
		-fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c \
		-I. inkling_bf16_runtime.c bf16_matvec_oracle.c inkling_bf16_matmul.o \
		-o libbf16.so'
	touch $@

test-inkling-layer4-bf16-projections: test-inkling-layer4-relative-logits $(BUILD)/p1-425-bf16-runtime.stamp
	scp scripts/verify_inkling_layer4_bf16_projections.py \
		scripts/verify_inkling_layer4_relative_logits.py \
		$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_BF16_REMOTE_DIR)/
	scp build/p1-424-validation.json \
		$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_BF16_REMOTE_DIR)/p1-424-validation.json
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		python3 $(INKLING_LAYER4_BF16_REMOTE_DIR)/verify_inkling_layer4_bf16_projections.py \
		--capture /tmp/p1-424-relative-logits.tsv \
		--capture-validation $(INKLING_LAYER4_BF16_REMOTE_DIR)/p1-424-validation.json \
		--weights /tmp/p1-424-relative-logits-weights \
		--runtime $(INKLING_LAYER4_BF16_REMOTE_RUNTIME) \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out /tmp/p1-425-validation.json'
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-425-validation.json build/p1-425-validation.json

.PHONY: build-inkling-layer2-flash-attn capture-inkling-layer2-flash-attn test-inkling-layer2-flash-attn
INKLING_LAYER2_FLASH_SRC ?= scripts/reference/inkling_layer2_flash_attn_capture.cpp
INKLING_LAYER2_FLASH_REMOTE_BIN ?= /tmp/p1-395-flash-attn
INKLING_LAYER2_FLASH_TRACE ?= $(BUILD)/p1-395-flash-attn.tsv

build-inkling-layer2-flash-attn: $(INKLING_LAYER2_FLASH_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-395-flash-attn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-395-flash-attn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_FLASH_REMOTE_BIN)'

capture-inkling-layer2-flash-attn: build-inkling-layer2-flash-attn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_FLASH_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-395-flash-attn.tsv >/tmp/p1-395-run.log 2>&1; tail -n 3 /tmp/p1-395-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_FLASH_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-395-flash-attn.tsv $(INKLING_LAYER2_FLASH_TRACE)

test-inkling-layer2-flash-attn: capture-inkling-layer2-flash-attn
	python3 scripts/verify_inkling_layer2_flash_attn.py \
		--capture "$(INKLING_LAYER2_FLASH_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_FLASH_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_FLASH_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-395-validation.json

.PHONY: build-inkling-layer3-flash-attn capture-inkling-layer3-flash-attn test-inkling-layer3-flash-attn
INKLING_LAYER3_FLASH_SRC ?= scripts/reference/inkling_layer3_flash_attn_capture.cpp
INKLING_LAYER3_FLASH_REMOTE_BIN ?= /tmp/p1-409-flash-attn
INKLING_LAYER3_FLASH_TRACE ?= $(BUILD)/p1-409-flash-attn.tsv

build-inkling-layer3-flash-attn: $(INKLING_LAYER3_FLASH_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-409-flash-attn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-409-flash-attn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_FLASH_REMOTE_BIN)'

capture-inkling-layer3-flash-attn: build-inkling-layer3-flash-attn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_FLASH_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-409-flash-attn.tsv >/tmp/p1-409-run.log 2>&1; tail -n 3 /tmp/p1-409-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_FLASH_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-409-flash-attn.tsv $(INKLING_LAYER3_FLASH_TRACE)

test-inkling-layer3-flash-attn: capture-inkling-layer3-flash-attn
	python3 scripts/verify_inkling_layer3_flash_attn.py \
		--capture "$(INKLING_LAYER3_FLASH_TRACE)" \
		--relative-capture docs/history/evidence/2026-12-07-p1-408-relative-logits.tsv.gz \
		--relative-validation docs/history/evidence/2026-12-07-p1-408-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_FLASH_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_FLASH_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-409-validation.json

.PHONY: build-inkling-layer4-flash-attn capture-inkling-layer4-flash-attn test-inkling-layer4-flash-attn
INKLING_LAYER4_FLASH_SRC ?= scripts/reference/inkling_layer4_flash_attn_capture.cpp
INKLING_LAYER4_FLASH_REMOTE_BIN ?= /tmp/p1-426-flash-attn
INKLING_LAYER4_FLASH_TRACE ?= $(BUILD)/p1-426-flash-attn.tsv

build-inkling-layer4-flash-attn: $(INKLING_LAYER4_FLASH_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-426-flash-attn.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-426-flash-attn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_FLASH_REMOTE_BIN)'

capture-inkling-layer4-flash-attn: build-inkling-layer4-flash-attn
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_FLASH_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-426-flash-attn.tsv >/tmp/p1-426-run.log 2>&1; tail -n 3 /tmp/p1-426-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_FLASH_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-426-flash-attn.tsv $(INKLING_LAYER4_FLASH_TRACE)

test-inkling-layer4-flash-attn: capture-inkling-layer4-flash-attn
	python3 scripts/verify_inkling_layer4_flash_attn.py \
		--capture "$(INKLING_LAYER4_FLASH_TRACE)" \
		--relative-capture docs/history/evidence/2026-12-07-p1-424-relative-logits.tsv.gz \
		--relative-validation docs/history/evidence/2026-12-07-p1-424-validation.json \
		--kv-capture docs/history/evidence/2026-12-07-p1-422-kv-conv.tsv.gz \
		--kv-validation docs/history/evidence/2026-12-07-p1-422-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_FLASH_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_FLASH_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-426-validation.json

.PHONY: build-inkling-layer2-attn-gate capture-inkling-layer2-attn-gate test-inkling-layer2-attn-gate
INKLING_LAYER2_GATE_SRC ?= scripts/reference/inkling_layer2_attn_gate_capture.cpp
INKLING_LAYER2_GATE_REMOTE_BIN ?= /tmp/p1-396-attn-gate
INKLING_LAYER2_GATE_TRACE ?= $(BUILD)/p1-396-attn-gate.tsv

build-inkling-layer2-attn-gate: $(INKLING_LAYER2_GATE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-396-attn-gate.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-396-attn-gate.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_GATE_REMOTE_BIN)'

capture-inkling-layer2-attn-gate: build-inkling-layer2-attn-gate
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_GATE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-396-attn-gate.tsv >/tmp/p1-396-run.log 2>&1; tail -n 3 /tmp/p1-396-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_GATE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-396-attn-gate.tsv $(INKLING_LAYER2_GATE_TRACE)

test-inkling-layer2-attn-gate: capture-inkling-layer2-attn-gate
	python3 scripts/verify_inkling_layer2_attn_gate.py \
		--capture "$(INKLING_LAYER2_GATE_TRACE)" \
		--flash-capture docs/history/evidence/2026-12-07-p1-395-flash-attn.tsv.gz \
		--flash-validation docs/history/evidence/2026-12-07-p1-395-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_GATE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_GATE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-396-validation.json

.PHONY: build-inkling-layer3-attn-gate capture-inkling-layer3-attn-gate test-inkling-layer3-attn-gate
INKLING_LAYER3_GATE_SRC ?= scripts/reference/inkling_layer3_attn_gate_capture.cpp
INKLING_LAYER3_GATE_REMOTE_BIN ?= /tmp/p1-410-attn-gate
INKLING_LAYER3_GATE_TRACE ?= $(BUILD)/p1-410-attn-gate.tsv

build-inkling-layer3-attn-gate: $(INKLING_LAYER3_GATE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-410-attn-gate.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-410-attn-gate.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_GATE_REMOTE_BIN)'

capture-inkling-layer3-attn-gate: build-inkling-layer3-attn-gate
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_GATE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-410-attn-gate.tsv >/tmp/p1-410-run.log 2>&1; tail -n 3 /tmp/p1-410-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_GATE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-410-attn-gate.tsv $(INKLING_LAYER3_GATE_TRACE)

test-inkling-layer3-attn-gate: capture-inkling-layer3-attn-gate
	python3 scripts/verify_inkling_layer3_attn_gate.py \
		--capture "$(INKLING_LAYER3_GATE_TRACE)" \
		--flash-capture docs/history/evidence/2026-12-07-p1-409-flash-attn.tsv.gz \
		--flash-validation docs/history/evidence/2026-12-07-p1-409-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_GATE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_GATE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-410-validation.json

.PHONY: build-inkling-layer4-attn-gate capture-inkling-layer4-attn-gate test-inkling-layer4-attn-gate
INKLING_LAYER4_GATE_SRC ?= scripts/reference/inkling_layer4_attn_gate_capture.cpp
INKLING_LAYER4_GATE_REMOTE_BIN ?= /tmp/p1-427-attn-gate
INKLING_LAYER4_GATE_TRACE ?= $(BUILD)/p1-427-attn-gate.tsv
INKLING_LAYER4_GATE_WEIGHT ?= $(BUILD)/p1-427-weights/gate.bin

build-inkling-layer4-attn-gate: $(INKLING_LAYER4_GATE_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-427-attn-gate.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-427-attn-gate.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_GATE_REMOTE_BIN)'

capture-inkling-layer4-attn-gate: build-inkling-layer4-attn-gate
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; rm -rf /tmp/p1-427-weights; mkdir -p /tmp/p1-427-weights; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_GATE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-427-attn-gate.tsv /tmp/p1-427-weights/gate.bin >/tmp/p1-427-run.log 2>&1; tail -n 3 /tmp/p1-427-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_GATE_TRACE)) $(dir $(INKLING_LAYER4_GATE_WEIGHT))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-427-attn-gate.tsv $(INKLING_LAYER4_GATE_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-427-weights/gate.bin $(INKLING_LAYER4_GATE_WEIGHT)

test-inkling-layer4-attn-gate: capture-inkling-layer4-attn-gate $(BUILD)/test_inkling_layer4_qkv_projection
	python3 scripts/verify_inkling_layer4_attn_gate.py \
		--capture "$(INKLING_LAYER4_GATE_TRACE)" \
		--flash-capture docs/history/evidence/2026-12-07-p1-426-flash-attn.tsv.gz \
		--flash-validation docs/history/evidence/2026-12-07-p1-426-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_GATE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_GATE_REMOTE_BIN) | cut -d' ' -f1)" \
		--gate-weight "$(INKLING_LAYER4_GATE_WEIGHT)" \
		--runner "$(BUILD)/test_inkling_layer4_qkv_projection" \
		--out build/p1-427-validation.json

.PHONY: build-inkling-layer4-output-projection capture-inkling-layer4-output-projection test-inkling-layer4-output-projection
INKLING_LAYER4_WO_SRC ?= scripts/reference/inkling_layer4_output_projection_capture.cpp
INKLING_LAYER4_WO_REMOTE_BIN ?= /tmp/p1-428-output-projection
INKLING_LAYER4_WO_REMOTE_WEIGHT ?= /tmp/p1-428-output-weight.bin
INKLING_LAYER4_WO_TRACE ?= $(BUILD)/p1-428-output-projection.tsv
INKLING_LAYER4_WO_WEIGHT ?= $(BUILD)/p1-428-output-weight.bin
INKLING_LAYER4_WO_RUNNER ?= $(BUILD)/p1-428-qk-runner
INKLING_LAYER4_WO_REMOTE_RUNNER ?= /tmp/p1-428-qk-runner

$(INKLING_LAYER4_WO_RUNNER): scripts/reference/qk_runtime_projection_runner.c \
		shared/inkling_q4_k_runtime.c shared/inkling_q4_k_runtime.h \
		shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h \
		shared/inkling_q6_k_runtime.c shared/inkling_q6_k_runtime.h \
		$(BUILD)/q4_k_matmul.o $(BUILD)/q5_k_matmul.o \
		$(BUILD)/q6_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $^ -o $@

build-inkling-layer4-output-projection: $(INKLING_LAYER4_WO_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-428-output-projection.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-428-output-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_WO_REMOTE_BIN)'

capture-inkling-layer4-output-projection: build-inkling-layer4-output-projection $(INKLING_LAYER4_WO_RUNNER)
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_WO_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-428-output-projection.tsv $(INKLING_LAYER4_WO_REMOTE_WEIGHT) \
		>/tmp/p1-428-run.log 2>&1; tail -n 3 /tmp/p1-428-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_WO_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-428-output-projection.tsv $(INKLING_LAYER4_WO_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_WO_REMOTE_WEIGHT) $(INKLING_LAYER4_WO_WEIGHT)
	scp -o ConnectTimeout=10 $(INKLING_LAYER4_WO_RUNNER) $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_WO_REMOTE_RUNNER)

test-inkling-layer4-output-projection: capture-inkling-layer4-output-projection
	python3 scripts/audit_isa.py --no-avx $(INKLING_LAYER4_WO_RUNNER)
	python3 scripts/verify_inkling_layer4_output_projection.py \
		--capture "$(INKLING_LAYER4_WO_TRACE)" \
		--gate-capture docs/history/evidence/2026-12-07-p1-427-attn-gate.tsv.gz \
		--gate-validation docs/history/evidence/2026-12-07-p1-427-validation.json \
		--weight-payload "$(INKLING_LAYER4_WO_WEIGHT)" \
		--runner "$(INKLING_LAYER4_WO_RUNNER)" \
		--remote-runner "$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_WO_REMOTE_RUNNER)" \
		--remote-runner-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_WO_REMOTE_RUNNER) | cut -d' ' -f1)" \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_WO_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_WO_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-428-validation.json

.PHONY: build-inkling-layer4-post-conv capture-inkling-layer4-post-conv test-inkling-layer4-post-conv
INKLING_LAYER4_POST_CONV_SRC ?= scripts/reference/inkling_layer4_post_conv_capture.cpp
INKLING_LAYER4_POST_CONV_REMOTE_BIN ?= /tmp/p1-429-post-conv
INKLING_LAYER4_POST_CONV_TRACE ?= $(BUILD)/p1-429-post-conv.tsv

build-inkling-layer4-post-conv: $(INKLING_LAYER4_POST_CONV_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-429-post-conv.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-429-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_POST_CONV_REMOTE_BIN)'

capture-inkling-layer4-post-conv: build-inkling-layer4-post-conv
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-429-post-conv.tsv >/tmp/p1-429-run.log 2>&1; tail -n 3 /tmp/p1-429-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_POST_CONV_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-429-post-conv.tsv $(INKLING_LAYER4_POST_CONV_TRACE)

test-inkling-layer4-post-conv: capture-inkling-layer4-post-conv
	python3 scripts/verify_inkling_layer4_post_conv.py \
		--capture "$(INKLING_LAYER4_POST_CONV_TRACE)" \
		--projection-capture docs/history/evidence/2026-12-07-p1-428-output-projection.tsv.gz \
		--projection-validation docs/history/evidence/2026-12-07-p1-428-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--cpu-ops-source-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_BRIDGE_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp | cut -d' ' -f1)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-429-validation.json

.PHONY: build-inkling-layer4-ffn-input-join capture-inkling-layer4-ffn-input-join test-inkling-layer4-ffn-input-join
INKLING_LAYER4_FFN_JOIN_SRC ?= scripts/reference/inkling_layer4_ffn_input_join_capture.cpp
INKLING_LAYER4_FFN_JOIN_REMOTE_BIN ?= /tmp/p1-430-ffn-input-join
INKLING_LAYER4_FFN_JOIN_TRACE ?= $(BUILD)/p1-430-ffn-input-join.tsv

build-inkling-layer4-ffn-input-join: $(INKLING_LAYER4_FFN_JOIN_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-430-ffn-input-join.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-430-ffn-input-join.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_FFN_JOIN_REMOTE_BIN)'

capture-inkling-layer4-ffn-input-join: build-inkling-layer4-ffn-input-join
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_FFN_JOIN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-430-ffn-input-join.tsv >/tmp/p1-430-run.log 2>&1; tail -n 3 /tmp/p1-430-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_FFN_JOIN_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-430-ffn-input-join.tsv $(INKLING_LAYER4_FFN_JOIN_TRACE)

test-inkling-layer4-ffn-input-join: capture-inkling-layer4-ffn-input-join
	python3 scripts/verify_inkling_layer4_ffn_input_join.py \
		--capture "$(INKLING_LAYER4_FFN_JOIN_TRACE)" \
		--post-conv-capture docs/history/evidence/2026-12-07-p1-429-post-conv.tsv.gz \
		--post-conv-validation docs/history/evidence/2026-12-07-p1-429-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_FFN_JOIN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_FFN_JOIN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-430-validation.json

.PHONY: build-inkling-layer4-ffn-mix capture-inkling-layer4-ffn-mix test-inkling-layer4-ffn-mix
INKLING_LAYER4_FFN_MIX_SRC ?= scripts/reference/inkling_layer4_ffn_mix_capture.cpp
INKLING_LAYER4_FFN_MIX_REMOTE_BIN ?= /tmp/p1-431-ffn-mix
INKLING_LAYER4_FFN_MIX_TRACE ?= $(BUILD)/p1-431-ffn-mix.tsv

build-inkling-layer4-ffn-mix: $(INKLING_LAYER4_FFN_MIX_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-431-ffn-mix.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-431-ffn-mix.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_FFN_MIX_REMOTE_BIN)'

capture-inkling-layer4-ffn-mix: build-inkling-layer4-ffn-mix
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_FFN_MIX_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-431-ffn-mix.tsv >/tmp/p1-431-run.log 2>&1; tail -n 3 /tmp/p1-431-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_FFN_MIX_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-431-ffn-mix.tsv $(INKLING_LAYER4_FFN_MIX_TRACE)

test-inkling-layer4-ffn-mix: capture-inkling-layer4-ffn-mix
	python3 scripts/verify_inkling_layer4_ffn_mix.py \
		--capture "$(INKLING_LAYER4_FFN_MIX_TRACE)" \
		--ffn-input-capture docs/history/evidence/2026-12-07-p1-430-ffn-input-join.tsv.gz \
		--ffn-input-validation docs/history/evidence/2026-12-07-p1-430-validation.json \
		--model-graph-source docs/history/evidence/2026-12-07-p1-422-pinned-inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_FFN_MIX_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_FFN_MIX_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-431-validation.json

.PHONY: build-inkling-layer4-moe-router capture-inkling-layer4-moe-router test-inkling-layer4-moe-router
INKLING_LAYER4_MOE_ROUTER_SRC ?= scripts/reference/inkling_layer4_moe_router_capture.cpp
INKLING_LAYER4_MOE_ROUTER_REMOTE_BIN ?= /tmp/p1-432-moe-router
INKLING_LAYER4_MOE_ROUTER_REMOTE_WEIGHT ?= /tmp/p1-432-router-weight.bin
INKLING_LAYER4_MOE_ROUTER_TRACE ?= $(BUILD)/p1-432-moe-router.tsv
INKLING_LAYER4_MOE_ROUTER_WEIGHT ?= $(BUILD)/p1-432-router-weight.bin
INKLING_LAYER4_MOE_ROUTER_RUNNER ?= $(BUILD)/p1-432-f32-runner
INKLING_LAYER4_MOE_ROUTER_REMOTE_RUNNER ?= /tmp/p1-432-f32-runner

$(INKLING_LAYER4_MOE_ROUTER_RUNNER): scripts/reference/f32_matvec_projection_runner.c \
		shared/inkling_f32_matvec.c shared/inkling_f32_matvec.h
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-DINKLING_FORCE_SCALAR -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c \
		-Ishared $^ -lm -o $@

build-inkling-layer4-moe-router: $(INKLING_LAYER4_MOE_ROUTER_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-432-moe-router.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-432-moe-router.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_MOE_ROUTER_REMOTE_BIN)'

capture-inkling-layer4-moe-router: build-inkling-layer4-moe-router $(INKLING_LAYER4_MOE_ROUTER_RUNNER)
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_MOE_ROUTER_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-432-moe-router.tsv $(INKLING_LAYER4_MOE_ROUTER_REMOTE_WEIGHT) \
		>/tmp/p1-432-run.log 2>&1; tail -n 3 /tmp/p1-432-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_MOE_ROUTER_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-432-moe-router.tsv $(INKLING_LAYER4_MOE_ROUTER_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_ROUTER_REMOTE_WEIGHT) $(INKLING_LAYER4_MOE_ROUTER_WEIGHT)
	scp -o ConnectTimeout=10 $(INKLING_LAYER4_MOE_ROUTER_RUNNER) $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_ROUTER_REMOTE_RUNNER)

test-inkling-layer4-moe-router: capture-inkling-layer4-moe-router
	python3 scripts/audit_isa.py --no-avx $(INKLING_LAYER4_MOE_ROUTER_RUNNER)
	python3 scripts/verify_inkling_layer4_moe_router.py \
		--capture "$(INKLING_LAYER4_MOE_ROUTER_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--ffn-mix-capture docs/history/evidence/2026-12-07-p1-431-ffn-mix.tsv.gz \
		--ffn-mix-validation docs/history/evidence/2026-12-07-p1-431-validation.json \
		--router-weight "$(INKLING_LAYER4_MOE_ROUTER_WEIGHT)" \
		--runner "$(INKLING_LAYER4_MOE_ROUTER_RUNNER)" \
		--remote-runner "$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_ROUTER_REMOTE_RUNNER)" \
		--remote-runner-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_ROUTER_REMOTE_RUNNER) | cut -d' ' -f1)" \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_MOE_ROUTER_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_ROUTER_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-432-validation.json

.PHONY: build-inkling-layer4-moe-ffn capture-inkling-layer4-moe-ffn test-inkling-layer4-moe-ffn
INKLING_LAYER4_MOE_FFN_SRC ?= scripts/reference/inkling_layer4_moe_ffn_capture.cpp
INKLING_LAYER4_MOE_FFN_REMOTE_BIN ?= /tmp/p1-433-moe-ffn
INKLING_LAYER4_MOE_FFN_TRACE ?= $(BUILD)/p1-433-moe-ffn.tsv
INKLING_LAYER4_MOE_FFN_WEIGHTS ?= $(BUILD)/p1-434-iq4-nl-down-weights.bin
INKLING_LAYER4_MOE_FFN_REMOTE_WEIGHTS ?= /tmp/p1-434-iq4-nl-down-weights.bin
INKLING_LAYER4_MOE_FFN_GATE_INPUT ?= $(BUILD)/p1-435-gate-up-input.f32
INKLING_LAYER4_MOE_FFN_REMOTE_GATE_INPUT ?= /tmp/p1-435-gate-up-input.f32
INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS ?= $(BUILD)/p1-435-iq2-xxs-gate-up-weights.bin
INKLING_LAYER4_MOE_FFN_REMOTE_IQ2_WEIGHTS ?= /tmp/p1-435-iq2-xxs-gate-up-weights.bin

build-inkling-layer4-moe-ffn: $(INKLING_LAYER4_MOE_FFN_SRC)
	scp -o ConnectTimeout=10 $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-433-moe-ffn.cpp
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-433-moe-ffn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN)'

capture-inkling-layer4-moe-ffn: build-inkling-layer4-moe-ffn
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-433-moe-ffn.tsv $(INKLING_LAYER4_MOE_FFN_REMOTE_WEIGHTS) \
		$(INKLING_LAYER4_MOE_FFN_REMOTE_GATE_INPUT) $(INKLING_LAYER4_MOE_FFN_REMOTE_IQ2_WEIGHTS) \
		>/tmp/p1-433-run.log 2>&1; tail -n 3 /tmp/p1-433-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_MOE_FFN_TRACE))
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-433-moe-ffn.tsv $(INKLING_LAYER4_MOE_FFN_TRACE)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_FFN_REMOTE_WEIGHTS) $(INKLING_LAYER4_MOE_FFN_WEIGHTS)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_FFN_REMOTE_GATE_INPUT) $(INKLING_LAYER4_MOE_FFN_GATE_INPUT)
	scp -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER4_MOE_FFN_REMOTE_IQ2_WEIGHTS) $(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS)

test-inkling-layer4-moe-ffn: capture-inkling-layer4-moe-ffn
	python3 scripts/verify_inkling_layer4_moe_ffn.py \
		--capture "$(INKLING_LAYER4_MOE_FFN_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--router-capture docs/history/evidence/2026-12-07-p1-432-moe-router.tsv.gz \
		--router-validation docs/history/evidence/2026-12-07-p1-432-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-433-validation.json

.PHONY: test-inkling-layer4-iq4-nl-down
test-inkling-layer4-iq4-nl-down: capture-inkling-layer4-moe-ffn $(IQ4NL_DISPATCH_LIB)
	python3 scripts/audit_isa.py --no-avx $(IQ4NL_DISPATCH_LIB)
	$(MAKE) test-iq4-nl-dispatch
	python3 scripts/verify_inkling_layer4_iq4_nl_down.py \
		--capture $(INKLING_LAYER4_MOE_FFN_TRACE) \
		--weights $(INKLING_LAYER4_MOE_FFN_WEIGHTS) \
		--runtime $(IQ4NL_DISPATCH_LIB) \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-434-validation.json
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p /tmp/p1-layer4-verify/scripts'
	scp scripts/verify_inkling_layer4_iq4_nl_down.py scripts/verify_inkling_layer4_moe_ffn.py \
		scripts/ggml_q8_0.py scripts/gguf_iq4_nl.py $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/scripts/
	scp $(INKLING_LAYER4_MOE_FFN_TRACE) $(INKLING_LAYER4_MOE_FFN_WEIGHTS) $(IQ4NL_DISPATCH_LIB) \
		$(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd /tmp/p1-layer4-verify; \
		CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 \
		python3 scripts/verify_inkling_layer4_iq4_nl_down.py --capture p1-433-moe-ffn.tsv \
		--weights p1-434-iq4-nl-down-weights.bin --runtime /tmp/p1-layer4-verify/libinkling_iq4_nl_dispatch.so \
		--capture-source-sha256 $(shell sha256sum $(INKLING_LAYER4_MOE_FFN_SRC) | cut -d' ' -f1) \
		--capture-binary-sha256 $(shell ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1) \
		--out p1-434-t5500-validation.json'
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/p1-434-t5500-validation.json build/p1-434-t5500-validation.json
	cmp build/p1-434-validation.json build/p1-434-t5500-validation.json

INKLING_IQ2_XXS_LIB := $(BUILD)/libinkling_iq2_xxs_q8_k.so
INKLING_IQ2_XXS_OBJ := $(BUILD)/iq2_xxs_matmul.o

$(INKLING_IQ2_XXS_OBJ): shared/iq2_xxs_matmul.asm shared/iq2_xxs_tables.inc | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

$(INKLING_IQ2_XXS_LIB): shared/inkling_iq2_xxs_q8_k_runtime.c shared/inkling_iq2_xxs_q8_k_runtime.h $(INKLING_IQ2_XXS_OBJ) $(BUILD)/math_scalar.o
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-fPIC -shared -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c \
		shared/inkling_iq2_xxs_q8_k_runtime.c $(INKLING_IQ2_XXS_OBJ) \
		$(BUILD)/math_scalar.o -lm -o $@

.PHONY: test-inkling-iq2-xxs-kernel test-inkling-layer4-iq2-xxs-gate-up
test-inkling-iq2-xxs-kernel: $(INKLING_IQ2_XXS_LIB)
	python3 scripts/audit_isa.py --no-avx $(INKLING_IQ2_XXS_LIB)
	python3 scripts/test_inkling_iq2_xxs_q8_k_runtime.py --runtime $(INKLING_IQ2_XXS_LIB)

test-inkling-layer4-iq2-xxs-gate-up: capture-inkling-layer4-moe-ffn $(INKLING_IQ2_XXS_LIB)
	$(MAKE) test-inkling-iq2-xxs-kernel
	python3 scripts/verify_inkling_layer4_iq2_xxs_gate_up.py \
		--capture $(INKLING_LAYER4_MOE_FFN_TRACE) \
		--activations $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		--weights $(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) \
		--router-capture docs/history/evidence/2026-12-07-p1-432-moe-router.tsv.gz \
		--runtime $(INKLING_IQ2_XXS_LIB) \
		--compare-isas \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-435-validation.json
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p /tmp/p1-layer4-verify/scripts'
	scp scripts/verify_inkling_layer4_iq2_xxs_gate_up.py scripts/verify_inkling_layer4_moe_ffn.py \
		scripts/test_inkling_iq2_xxs_q8_k_runtime.py scripts/ggml_q8_k.py scripts/gguf_iq2_xxs.py \
		$(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/scripts/
	scp docs/history/evidence/2026-12-07-p1-432-moe-router.tsv.gz \
		$(INKLING_LAYER4_MOE_FFN_TRACE) $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		$(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) $(INKLING_IQ2_XXS_LIB) \
		$(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd /tmp/p1-layer4-verify; \
		CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 \
		python3 scripts/verify_inkling_layer4_iq2_xxs_gate_up.py --capture p1-433-moe-ffn.tsv \
		--activations p1-435-gate-up-input.f32 --weights p1-435-iq2-xxs-gate-up-weights.bin \
		--router-capture 2026-12-07-p1-432-moe-router.tsv.gz \
		--runtime /tmp/p1-layer4-verify/libinkling_iq2_xxs_q8_k.so --compare-isas \
		--capture-source-sha256 $(shell sha256sum $(INKLING_LAYER4_MOE_FFN_SRC) | cut -d' ' -f1) \
		--capture-binary-sha256 $(shell ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1) \
		--out p1-435-t5500-validation.json'
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'cd /tmp/p1-layer4-verify; \
		CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 \
		python3 scripts/test_inkling_iq2_xxs_q8_k_runtime.py \
		--runtime /tmp/p1-layer4-verify/libinkling_iq2_xxs_q8_k.so'
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/p1-435-t5500-validation.json build/p1-435-t5500-validation.json
	cmp build/p1-435-validation.json build/p1-435-t5500-validation.json

INKLING_SITU_LIB := $(BUILD)/libinkling_situ.so
INKLING_MOE_AGGREGATE_LIB := $(BUILD)/libinkling_moe_aggregate.so

$(INKLING_SITU_LIB): shared/inkling_situ.c shared/inkling_situ.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fPIC -shared \
		shared/inkling_situ.c -lm -o $@

$(INKLING_MOE_AGGREGATE_LIB): shared/inkling_moe_aggregate.c shared/inkling_moe_aggregate.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fPIC -shared \
		shared/inkling_moe_aggregate.c -lm -o $@

.PHONY: test-inkling-layer4-moe-ffn-project
test-inkling-layer4-moe-ffn-project: capture-inkling-layer4-moe-ffn \
		$(INKLING_IQ2_XXS_LIB) $(IQ4NL_DISPATCH_LIB) $(INKLING_SITU_LIB) $(INKLING_MOE_AGGREGATE_LIB)
	for binary in $(INKLING_IQ2_XXS_LIB) $(IQ4NL_DISPATCH_LIB) \
		$(INKLING_SITU_LIB) $(INKLING_MOE_AGGREGATE_LIB); do \
		python3 scripts/audit_isa.py --no-avx $$binary || exit $$?; \
	done
	PYTHONPATH=scripts python3 scripts/verify_inkling_layer4_moe_ffn_project.py \
		--capture $(INKLING_LAYER4_MOE_FFN_TRACE) \
		--gate-input $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		--gate-weights $(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) \
		--down-weights $(INKLING_LAYER4_MOE_FFN_WEIGHTS) \
		--iq2-runtime $(INKLING_IQ2_XXS_LIB) --iq4-runtime $(IQ4NL_DISPATCH_LIB) \
		--situ-library $(INKLING_SITU_LIB) --aggregate-library $(INKLING_MOE_AGGREGATE_LIB) \
		--out build/p1-436-validation.json
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p /tmp/p1-layer4-verify/scripts'
	scp scripts/verify_inkling_layer4_moe_ffn_project.py scripts/verify_inkling_layer4_iq2_xxs_gate_up.py \
		scripts/verify_inkling_layer4_iq4_nl_down.py scripts/verify_inkling_layer4_moe_ffn.py \
		scripts/ggml_q8_k.py scripts/gguf_iq2_xxs.py scripts/ggml_q8_0.py scripts/gguf_iq4_nl.py \
		$(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/scripts/
	scp $(INKLING_LAYER4_MOE_FFN_TRACE) $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		$(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) $(INKLING_LAYER4_MOE_FFN_WEIGHTS) \
		$(INKLING_IQ2_XXS_LIB) $(IQ4NL_DISPATCH_LIB) $(INKLING_SITU_LIB) $(INKLING_MOE_AGGREGATE_LIB) \
		$(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd /tmp/p1-layer4-verify; \
		CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0 \
		python3 scripts/verify_inkling_layer4_moe_ffn_project.py \
		--capture p1-433-moe-ffn.tsv --gate-input p1-435-gate-up-input.f32 \
		--gate-weights p1-435-iq2-xxs-gate-up-weights.bin \
		--down-weights p1-434-iq4-nl-down-weights.bin \
		--iq2-runtime ./libinkling_iq2_xxs_q8_k.so --iq4-runtime ./libinkling_iq4_nl_dispatch.so \
		--situ-library ./libinkling_situ.so --aggregate-library ./libinkling_moe_aggregate.so \
		--out p1-436-t5500-validation.json'
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-layer4-verify/p1-436-t5500-validation.json build/p1-436-t5500-validation.json
	python3 scripts/compare_inkling_layer4_moe_ffn_validation.py \
		build/p1-436-validation.json build/p1-436-t5500-validation.json

INKLING_MOE_PROJECT_BENCH := $(BUILD)/inkling_layer4_moe_project_bench
INKLING_MOE_PROJECT_BUNDLE := $(BUILD)/p1-437-bench.bundle
INKLING_WORKTREE_DIRTY := $(shell if test -z "$$(git status --porcelain)"; then echo false; else echo true; fi)

$(INKLING_MOE_PROJECT_BENCH): scripts/reference/inkling_layer4_moe_project_bench.c \
		$(INKLING_IQ2_XXS_LIB) $(IQ4NL_DISPATCH_LIB) $(INKLING_SITU_LIB) $(INKLING_MOE_AGGREGATE_LIB)
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize -pthread \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< \
		-L$(BUILD) -Wl,-rpath,'$$ORIGIN' -linkling_iq2_xxs_q8_k \
		-linkling_iq4_nl_dispatch -linkling_situ -linkling_moe_aggregate -lm -o $@

.PHONY: test-inkling-layer4-moe-ffn-benchmark
test-inkling-layer4-moe-ffn-benchmark: test-inkling-layer4-moe-ffn-project \
		$(INKLING_MOE_PROJECT_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_MOE_PROJECT_BENCH)
	PYTHONPATH=scripts python3 scripts/prepare_inkling_layer4_moe_bench.py \
		--capture $(INKLING_LAYER4_MOE_FFN_TRACE) \
		--gate-input $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		--gate-weights $(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) \
		--down-weights $(INKLING_LAYER4_MOE_FFN_WEIGHTS) --out $(INKLING_MOE_PROJECT_BUNDLE)
	python3 scripts/benchmark_inkling_layer4_moe_project.py \
		--runner $(INKLING_MOE_PROJECT_BENCH) --bundle $(INKLING_MOE_PROJECT_BUNDLE) \
		--raw-csv build/p1-437-local.csv --log build/p1-437-local.log --out build/p1-437-local.json \
		--capture $(INKLING_LAYER4_MOE_FFN_TRACE) \
		--gate-input $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		--gate-weights $(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) \
		--down-weights $(INKLING_LAYER4_MOE_FFN_WEIGHTS) \
		--source-commit $(shell git rev-parse HEAD) --dirty-tree $(INKLING_WORKTREE_DIRTY) \
		--build-flags '$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c' \
		--cpu 0 --warmups 3 --repeats 11 --iq2-isa scalar --iq4-isa scalar
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p /tmp/p1-437-bench'
	scp $(INKLING_MOE_PROJECT_BENCH) $(INKLING_MOE_PROJECT_BUNDLE) \
		$(INKLING_IQ2_XXS_LIB) $(IQ4NL_DISPATCH_LIB) $(INKLING_SITU_LIB) $(INKLING_MOE_AGGREGATE_LIB) \
		$(INKLING_LAYER4_MOE_FFN_TRACE) $(INKLING_LAYER4_MOE_FFN_GATE_INPUT) \
		$(INKLING_LAYER4_MOE_FFN_IQ2_WEIGHTS) $(INKLING_LAYER4_MOE_FFN_WEIGHTS) \
		scripts/benchmark_inkling_layer4_moe_project.py $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-437-bench/
	ssh -o ConnectTimeout=10 $(INKLING_LAYER1_BRIDGE_HOST) 'cd /tmp/p1-437-bench && \
		python3 benchmark_inkling_layer4_moe_project.py --runner ./inkling_layer4_moe_project_bench \
		--bundle ./p1-437-bench.bundle --raw-csv p1-437-t5500.csv --log p1-437-t5500.log \
		--out p1-437-t5500.json --capture p1-433-moe-ffn.tsv \
		--gate-input p1-435-gate-up-input.f32 --gate-weights p1-435-iq2-xxs-gate-up-weights.bin \
		--down-weights p1-434-iq4-nl-down-weights.bin --source-commit $(shell git rev-parse HEAD) \
		--dirty-tree $(INKLING_WORKTREE_DIRTY) \
		--build-flags "$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c" \
		--cpu 0 --warmups 3 --repeats 11 --iq2-isa scalar'
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-437-bench/p1-437-t5500.csv build/p1-437-t5500.csv
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-437-bench/p1-437-t5500.log build/p1-437-t5500.log
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-437-bench/p1-437-t5500.json build/p1-437-t5500.json
	python3 scripts/compare_inkling_layer4_moe_benchmarks.py build/p1-437-local.json \
		build/p1-437-t5500.json --out build/p1-437-parity.json

.PHONY: test-p1-440-scaling-runner
test-p1-440-scaling-runner: $(INKLING_MOE_PROJECT_BENCH)
	python3 -m py_compile scripts/benchmark_inkling_layer4_moe_scaling.py \
		scripts/test_inkling_layer4_moe_scaling.py \
		scripts/test_p1_440_scaling_evidence.py
	python3 scripts/test_inkling_layer4_moe_scaling.py
	python3 scripts/test_p1_440_scaling_evidence.py
	python3 scripts/audit_isa.py --no-avx $(INKLING_MOE_PROJECT_BENCH)

.PHONY: test-p1-441-worker-pool
test-p1-441-worker-pool: $(INKLING_MOE_PROJECT_BENCH)
	python3 -m py_compile scripts/benchmark_inkling_layer4_moe_scaling.py \
		scripts/test_inkling_layer4_moe_scaling.py \
		scripts/test_p1_441_worker_pool_evidence.py
	python3 scripts/test_inkling_layer4_moe_scaling.py
	python3 scripts/test_p1_441_worker_pool_evidence.py
	python3 scripts/audit_isa.py --no-avx $(INKLING_MOE_PROJECT_BENCH)

.PHONY: test-p1-442-benchmark-lifecycle
test-p1-442-benchmark-lifecycle: $(INKLING_MOE_PROJECT_BENCH)
	python3 -m py_compile scripts/test_p1_441_worker_pool_evidence.py \
		scripts/test_p1_442_benchmark_lifecycle_evidence.py
	python3 scripts/test_p1_441_worker_pool_evidence.py
	python3 scripts/test_p1_442_benchmark_lifecycle_evidence.py
	python3 scripts/audit_isa.py --no-avx $(INKLING_MOE_PROJECT_BENCH)

.PHONY: test-p2-13i-t5500-refresh
.PHONY: test-p2-13k-long-context
test-p2-13k-long-context:
	python3 scripts/test_p2_13k_long_context.py

test-p2-13i-t5500-refresh:
	python3 -m py_compile scripts/verify_p2_13i_t5500_refresh.py
	python3 scripts/verify_p2_13i_t5500_refresh.py
	python3 scripts/audit_isa.py --no-avx build/asm-llm-safe
	python3 scripts/audit_isa.py --no-avx docs/history/evidence/2026-12-09-p2-13i-t5500-current-source-refresh/asm-llm-gpu-volta.bin

.PHONY: build-inkling-layer2-output-projection build-inkling-layer2-q5-runtime-runner capture-inkling-layer2-output-projection test-inkling-layer2-output-projection
INKLING_LAYER2_WO_SRC ?= scripts/reference/inkling_layer2_output_projection_capture.cpp
INKLING_LAYER2_WO_REMOTE_BIN ?= /tmp/p1-397-output-projection
INKLING_LAYER2_WO_REMOTE_WEIGHT ?= /tmp/p1-397-wo.bin
INKLING_LAYER2_WO_TRACE ?= $(BUILD)/p1-397-output-projection.tsv
INKLING_LAYER2_WO_WEIGHT ?= $(BUILD)/p1-397-wo.bin
INKLING_LAYER2_WO_RUNNER ?= $(BUILD)/p1-397-q5-runner
INKLING_LAYER2_WO_REMOTE_RUNNER ?= /tmp/p1-397-q5-runner
INKLING_LAYER2_WO_REMOTE_SRC_DIR ?= /tmp/p1-397-q5-runtime

$(INKLING_LAYER2_WO_RUNNER): scripts/reference/q5_k_runtime_projection_runner.c \
		shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h \
		$(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $^ -o $@

build-inkling-layer2-q5-runtime-runner: $(INKLING_LAYER2_WO_RUNNER)
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'mkdir -p $(INKLING_LAYER2_WO_REMOTE_SRC_DIR)'
	scp scripts/reference/q5_k_runtime_projection_runner.c \
		shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h \
		$(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o \
		$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER2_WO_REMOTE_SRC_DIR)/
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; gcc -O2 -Wall -Wextra -Werror \
		-ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 \
		-mno-fma -mno-f16c -I$(INKLING_LAYER2_WO_REMOTE_SRC_DIR) \
		$(INKLING_LAYER2_WO_REMOTE_SRC_DIR)/q5_k_runtime_projection_runner.c \
		$(INKLING_LAYER2_WO_REMOTE_SRC_DIR)/inkling_q5_k_runtime.c \
		$(INKLING_LAYER2_WO_REMOTE_SRC_DIR)/q5_k_matmul.o \
		$(INKLING_LAYER2_WO_REMOTE_SRC_DIR)/math_scalar.o \
		-o $(INKLING_LAYER2_WO_REMOTE_RUNNER)'

build-inkling-layer2-output-projection: $(INKLING_LAYER2_WO_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-397-output-projection.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-397-output-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_WO_REMOTE_BIN)'

capture-inkling-layer2-output-projection: build-inkling-layer2-output-projection
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_WO_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-397-output-projection.tsv $(INKLING_LAYER2_WO_REMOTE_WEIGHT) \
		>/tmp/p1-397-run.log 2>&1; tail -n 3 /tmp/p1-397-run.log'
	mkdir -p $(BUILD)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-397-output-projection.tsv $(INKLING_LAYER2_WO_TRACE)
	scp $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER2_WO_REMOTE_WEIGHT) $(INKLING_LAYER2_WO_WEIGHT)

test-inkling-layer2-output-projection: capture-inkling-layer2-output-projection \
		$(INKLING_LAYER2_WO_RUNNER) build-inkling-layer2-q5-runtime-runner
	python3 scripts/audit_isa.py --no-avx $(INKLING_LAYER2_WO_RUNNER)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q5_k_matmul.o
	python3 scripts/verify_inkling_layer2_output_projection.py \
		--capture "$(INKLING_LAYER2_WO_TRACE)" \
		--gate-capture docs/history/evidence/2026-12-07-p1-396-attn-gate.tsv.gz \
		--gate-validation docs/history/evidence/2026-12-07-p1-396-validation.json \
		--weight-payload "$(INKLING_LAYER2_WO_WEIGHT)" \
		--runner "$(INKLING_LAYER2_WO_RUNNER)" \
		--remote-runner "$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER2_WO_REMOTE_RUNNER)" \
		--remote-runner-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_WO_REMOTE_RUNNER) | cut -d' ' -f1)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_WO_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_WO_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-397-validation.json

.PHONY: build-inkling-layer3-output-projection capture-inkling-layer3-output-projection test-inkling-layer3-output-projection
INKLING_LAYER3_WO_SRC ?= scripts/reference/inkling_layer3_output_projection_capture.cpp
INKLING_LAYER3_WO_REMOTE_BIN ?= /tmp/p1-411-output-projection
INKLING_LAYER3_WO_REMOTE_WEIGHT ?= /tmp/p1-411-wo.bin
INKLING_LAYER3_WO_TRACE ?= $(BUILD)/p1-411-output-projection.tsv
INKLING_LAYER3_WO_WEIGHT ?= $(BUILD)/p1-411-wo.bin
INKLING_LAYER3_WO_RUNNER ?= $(BUILD)/p1-411-q4-runner
INKLING_LAYER3_WO_REMOTE_RUNNER ?= /tmp/p1-411-q4-runner

$(INKLING_LAYER3_WO_RUNNER): scripts/reference/q4_k_runtime_projection_runner.c \
		shared/inkling_q4_k_runtime.c shared/inkling_q4_k_runtime.h \
		$(BUILD)/q4_k_matmul.o $(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize \
		-march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $^ -o $@

build-inkling-layer3-output-projection: $(INKLING_LAYER3_WO_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-411-output-projection.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-411-output-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_WO_REMOTE_BIN)'

capture-inkling-layer3-output-projection: build-inkling-layer3-output-projection $(INKLING_LAYER3_WO_RUNNER)
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_WO_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-411-output-projection.tsv $(INKLING_LAYER3_WO_REMOTE_WEIGHT) \
		>/tmp/p1-411-run.log 2>&1; tail -n 3 /tmp/p1-411-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_WO_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-411-output-projection.tsv $(INKLING_LAYER3_WO_TRACE)
	scp $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER3_WO_REMOTE_WEIGHT) $(INKLING_LAYER3_WO_WEIGHT)
	scp $(INKLING_LAYER3_WO_RUNNER) $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER3_WO_REMOTE_RUNNER)

test-inkling-layer3-output-projection: capture-inkling-layer3-output-projection
	python3 scripts/audit_isa.py --no-avx $(INKLING_LAYER3_WO_RUNNER)
	python3 scripts/verify_inkling_layer3_output_projection.py \
		--capture "$(INKLING_LAYER3_WO_TRACE)" \
		--gate-capture docs/history/evidence/2026-12-07-p1-410-attn-gate.tsv.gz \
		--gate-validation docs/history/evidence/2026-12-07-p1-410-validation.json \
		--weight-payload "$(INKLING_LAYER3_WO_WEIGHT)" \
		--runner "$(INKLING_LAYER3_WO_RUNNER)" \
		--remote-runner "$(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER3_WO_REMOTE_RUNNER)" \
		--remote-runner-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_WO_REMOTE_RUNNER) | cut -d' ' -f1)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_WO_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_WO_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-411-validation.json

.PHONY: build-inkling-layer3-post-conv capture-inkling-layer3-post-conv test-inkling-layer3-post-conv
INKLING_LAYER3_POST_CONV_SRC ?= scripts/reference/inkling_layer3_post_conv_capture.cpp
INKLING_LAYER3_POST_CONV_REMOTE_BIN ?= /tmp/p1-412-post-conv
INKLING_LAYER3_POST_CONV_TRACE ?= $(BUILD)/p1-412-post-conv.tsv

build-inkling-layer3-post-conv: $(INKLING_LAYER3_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-412-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-412-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_POST_CONV_REMOTE_BIN)'

capture-inkling-layer3-post-conv: build-inkling-layer3-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-412-post-conv.tsv >/tmp/p1-412-run.log 2>&1; tail -n 3 /tmp/p1-412-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-412-post-conv.tsv $(INKLING_LAYER3_POST_CONV_TRACE)

test-inkling-layer3-post-conv: capture-inkling-layer3-post-conv
	python3 scripts/verify_inkling_layer3_post_conv.py \
		--capture "$(INKLING_LAYER3_POST_CONV_TRACE)" \
		--projection-capture docs/history/evidence/2026-12-07-p1-411-output-projection.tsv.gz \
		--projection-validation docs/history/evidence/2026-12-07-p1-411-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-412-validation.json

.PHONY: build-inkling-layer3-ffn-input-join capture-inkling-layer3-ffn-input-join test-inkling-layer3-ffn-input-join
INKLING_LAYER3_FFN_JOIN_SRC ?= scripts/reference/inkling_layer3_ffn_input_join_capture.cpp
INKLING_LAYER3_FFN_JOIN_REMOTE_BIN ?= /tmp/p1-413-ffn-input-join
INKLING_LAYER3_FFN_JOIN_TRACE ?= $(BUILD)/p1-413-ffn-input-join.tsv

build-inkling-layer3-ffn-input-join: $(INKLING_LAYER3_FFN_JOIN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-413-ffn-input-join.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-413-ffn-input-join.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_FFN_JOIN_REMOTE_BIN)'

capture-inkling-layer3-ffn-input-join: build-inkling-layer3-ffn-input-join
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_FFN_JOIN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-413-ffn-input-join.tsv >/tmp/p1-413-run.log 2>&1; tail -n 3 /tmp/p1-413-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_FFN_JOIN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-413-ffn-input-join.tsv $(INKLING_LAYER3_FFN_JOIN_TRACE)

test-inkling-layer3-ffn-input-join: capture-inkling-layer3-ffn-input-join
	python3 scripts/verify_inkling_layer3_ffn_input_join.py \
		--capture "$(INKLING_LAYER3_FFN_JOIN_TRACE)" \
		--post-conv-capture docs/history/evidence/2026-12-07-p1-412-post-conv.tsv.gz \
		--post-conv-validation docs/history/evidence/2026-12-07-p1-412-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_FFN_JOIN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_FFN_JOIN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-413-validation.json

.PHONY: build-inkling-layer3-ffn-mix capture-inkling-layer3-ffn-mix test-inkling-layer3-ffn-mix
INKLING_LAYER3_FFN_MIX_SRC ?= scripts/reference/inkling_layer3_ffn_mix_capture.cpp
INKLING_LAYER3_FFN_MIX_REMOTE_BIN ?= /tmp/p1-414-ffn-mix
INKLING_LAYER3_FFN_MIX_TRACE ?= $(BUILD)/p1-414-ffn-mix.tsv

build-inkling-layer3-ffn-mix: $(INKLING_LAYER3_FFN_MIX_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-414-ffn-mix.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-414-ffn-mix.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_FFN_MIX_REMOTE_BIN)'

capture-inkling-layer3-ffn-mix: build-inkling-layer3-ffn-mix
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_FFN_MIX_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-414-ffn-mix.tsv >/tmp/p1-414-run.log 2>&1; tail -n 3 /tmp/p1-414-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_FFN_MIX_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-414-ffn-mix.tsv $(INKLING_LAYER3_FFN_MIX_TRACE)

test-inkling-layer3-ffn-mix: capture-inkling-layer3-ffn-mix
	python3 scripts/verify_inkling_layer3_ffn_mix.py \
		--capture "$(INKLING_LAYER3_FFN_MIX_TRACE)" \
		--ffn-input-capture docs/history/evidence/2026-12-07-p1-413-ffn-input-join.tsv.gz \
		--ffn-input-validation docs/history/evidence/2026-12-07-p1-413-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_FFN_MIX_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_FFN_MIX_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-414-validation.json

.PHONY: build-inkling-layer3-moe-router capture-inkling-layer3-moe-router test-inkling-layer3-moe-router
INKLING_LAYER3_MOE_ROUTER_SRC ?= scripts/reference/inkling_layer3_moe_router_capture.cpp
INKLING_LAYER3_MOE_ROUTER_REMOTE_BIN ?= /tmp/p1-415-moe-router
INKLING_LAYER3_MOE_ROUTER_TRACE ?= $(BUILD)/p1-415-moe-router.tsv

build-inkling-layer3-moe-router: $(INKLING_LAYER3_MOE_ROUTER_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-415-moe-router.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-415-moe-router.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_MOE_ROUTER_REMOTE_BIN)'

capture-inkling-layer3-moe-router: build-inkling-layer3-moe-router
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_MOE_ROUTER_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-415-moe-router.tsv >/tmp/p1-415-run.log 2>&1; tail -n 3 /tmp/p1-415-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_MOE_ROUTER_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-415-moe-router.tsv $(INKLING_LAYER3_MOE_ROUTER_TRACE)

test-inkling-layer3-moe-router: capture-inkling-layer3-moe-router
	python3 scripts/verify_inkling_layer3_moe_router.py \
		--capture "$(INKLING_LAYER3_MOE_ROUTER_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--ffn-mix-capture docs/history/evidence/2026-12-07-p1-414-ffn-mix.tsv.gz \
		--ffn-mix-validation docs/history/evidence/2026-12-07-p1-414-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_MOE_ROUTER_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_MOE_ROUTER_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-415-validation.json

.PHONY: build-inkling-layer3-moe-ffn capture-inkling-layer3-moe-ffn test-inkling-layer3-moe-ffn
INKLING_LAYER3_MOE_FFN_SRC ?= scripts/reference/inkling_layer3_moe_ffn_capture.cpp
INKLING_LAYER3_MOE_FFN_REMOTE_BIN ?= /tmp/p1-416-moe-ffn
INKLING_LAYER3_MOE_FFN_TRACE ?= $(BUILD)/p1-416-moe-ffn.tsv

build-inkling-layer3-moe-ffn: $(INKLING_LAYER3_MOE_FFN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-416-moe-ffn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-416-moe-ffn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_MOE_FFN_REMOTE_BIN)'

capture-inkling-layer3-moe-ffn: build-inkling-layer3-moe-ffn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_MOE_FFN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-416-moe-ffn.tsv >/tmp/p1-416-run.log 2>&1; tail -n 3 /tmp/p1-416-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_MOE_FFN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-416-moe-ffn.tsv $(INKLING_LAYER3_MOE_FFN_TRACE)

test-inkling-layer3-moe-ffn: capture-inkling-layer3-moe-ffn
	python3 scripts/verify_inkling_layer3_moe_ffn.py \
		--capture "$(INKLING_LAYER3_MOE_FFN_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--router-capture docs/history/evidence/2026-12-07-p1-415-moe-router.tsv.gz \
		--router-validation docs/history/evidence/2026-12-07-p1-415-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_MOE_FFN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_MOE_FFN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-416-validation.json

.PHONY: build-inkling-layer3-ffn-post-conv capture-inkling-layer3-ffn-post-conv test-inkling-layer3-ffn-post-conv
INKLING_LAYER3_FFN_POST_CONV_SRC ?= scripts/reference/inkling_layer3_ffn_post_conv_capture.cpp
INKLING_LAYER3_FFN_POST_CONV_REMOTE_BIN ?= /tmp/p1-417-ffn-post-conv
INKLING_LAYER3_FFN_POST_CONV_TRACE ?= $(BUILD)/p1-417-ffn-post-conv.tsv

build-inkling-layer3-ffn-post-conv: $(INKLING_LAYER3_FFN_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-417-ffn-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-417-ffn-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER3_FFN_POST_CONV_REMOTE_BIN)'

capture-inkling-layer3-ffn-post-conv: build-inkling-layer3-ffn-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER3_FFN_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-417-ffn-post-conv.tsv >/tmp/p1-417-run.log 2>&1; tail -n 3 /tmp/p1-417-run.log'
	mkdir -p $(dir $(INKLING_LAYER3_FFN_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-417-ffn-post-conv.tsv $(INKLING_LAYER3_FFN_POST_CONV_TRACE)

test-inkling-layer3-ffn-post-conv: capture-inkling-layer3-ffn-post-conv
	python3 scripts/verify_inkling_layer3_ffn_post_conv.py \
		--capture "$(INKLING_LAYER3_FFN_POST_CONV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--moe-ffn-capture docs/history/evidence/2026-12-07-p1-416-moe-ffn.tsv.gz \
		--moe-ffn-validation docs/history/evidence/2026-12-07-p1-416-validation.json \
		--ffn-input-join-capture docs/history/evidence/2026-12-07-p1-413-ffn-input-join.tsv.gz \
		--ffn-input-join-validation docs/history/evidence/2026-12-07-p1-413-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER3_FFN_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER3_FFN_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-417-validation.json

.PHONY: build-inkling-layer4-attention-bridge capture-inkling-layer4-attention-bridge test-inkling-layer4-attention-bridge
INKLING_LAYER4_BRIDGE_SRC ?= scripts/reference/inkling_layer4_attention_bridge_capture.cpp
INKLING_LAYER4_BRIDGE_REMOTE_BIN ?= /tmp/p1-418-attention-bridge
INKLING_LAYER4_BRIDGE_TRACE ?= $(BUILD)/p1-418-attention-bridge.tsv

build-inkling-layer4-attention-bridge: $(INKLING_LAYER4_BRIDGE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-418-attention-bridge.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-418-attention-bridge.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER4_BRIDGE_REMOTE_BIN)'

capture-inkling-layer4-attention-bridge: build-inkling-layer4-attention-bridge
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER4_BRIDGE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-418-attention-bridge.tsv >/tmp/p1-418-run.log 2>&1; tail -n 3 /tmp/p1-418-run.log'
	mkdir -p $(dir $(INKLING_LAYER4_BRIDGE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-418-attention-bridge.tsv $(INKLING_LAYER4_BRIDGE_TRACE)

test-inkling-layer4-attention-bridge: capture-inkling-layer4-attention-bridge
	python3 scripts/verify_inkling_layer4_attention_bridge.py \
		--capture "$(INKLING_LAYER4_BRIDGE_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--llama-graph-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--ggml-vec-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/vec.cpp \
		--ggml-simd-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/simd-mappings.h \
		--layer3-ffn-capture docs/history/evidence/2026-12-07-p1-417-ffn-post-conv.tsv.gz \
		--layer3-ffn-validation docs/history/evidence/2026-12-07-p1-417-validation.json \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER4_BRIDGE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER4_BRIDGE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-418-validation.json

.PHONY: build-inkling-layer2-post-conv capture-inkling-layer2-post-conv test-inkling-layer2-post-conv
INKLING_LAYER2_POST_CONV_SRC ?= scripts/reference/inkling_layer2_post_conv_capture.cpp
INKLING_LAYER2_POST_CONV_REMOTE_BIN ?= /tmp/p1-398-post-conv
INKLING_LAYER2_POST_CONV_TRACE ?= $(BUILD)/p1-398-post-conv.tsv

build-inkling-layer2-post-conv: $(INKLING_LAYER2_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-398-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-398-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_POST_CONV_REMOTE_BIN)'

capture-inkling-layer2-post-conv: build-inkling-layer2-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-398-post-conv.tsv >/tmp/p1-398-run.log 2>&1; tail -n 3 /tmp/p1-398-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-398-post-conv.tsv $(INKLING_LAYER2_POST_CONV_TRACE)

test-inkling-layer2-post-conv: capture-inkling-layer2-post-conv
	python3 scripts/verify_inkling_layer2_post_conv.py \
		--capture "$(INKLING_LAYER2_POST_CONV_TRACE)" \
		--projection-capture docs/history/evidence/2026-12-07-p1-397-output-projection.tsv.gz \
		--projection-validation docs/history/evidence/2026-12-07-p1-397-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-398-validation.json

.PHONY: build-inkling-layer2-ffn-input-join capture-inkling-layer2-ffn-input-join test-inkling-layer2-ffn-input-join
INKLING_LAYER2_FFN_JOIN_SRC ?= scripts/reference/inkling_layer2_ffn_input_join_capture.cpp
INKLING_LAYER2_FFN_JOIN_REMOTE_BIN ?= /tmp/p1-399-ffn-input-join
INKLING_LAYER2_FFN_JOIN_TRACE ?= $(BUILD)/p1-399-ffn-input-join.tsv

build-inkling-layer2-ffn-input-join: $(INKLING_LAYER2_FFN_JOIN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-399-ffn-input-join.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-399-ffn-input-join.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_FFN_JOIN_REMOTE_BIN)'

capture-inkling-layer2-ffn-input-join: build-inkling-layer2-ffn-input-join
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_FFN_JOIN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-399-ffn-input-join.tsv >/tmp/p1-399-run.log 2>&1; tail -n 3 /tmp/p1-399-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_FFN_JOIN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-399-ffn-input-join.tsv $(INKLING_LAYER2_FFN_JOIN_TRACE)

test-inkling-layer2-ffn-input-join: capture-inkling-layer2-ffn-input-join
	python3 scripts/verify_inkling_layer2_ffn_input_join.py \
		--capture "$(INKLING_LAYER2_FFN_JOIN_TRACE)" \
		--post-conv-capture docs/history/evidence/2026-12-07-p1-398-post-conv.tsv.gz \
		--post-conv-validation docs/history/evidence/2026-12-07-p1-398-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_FFN_JOIN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_FFN_JOIN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-399-validation.json

.PHONY: build-inkling-layer2-ffn-mix capture-inkling-layer2-ffn-mix test-inkling-layer2-ffn-mix
INKLING_LAYER2_FFN_MIX_SRC ?= scripts/reference/inkling_layer2_ffn_mix_capture.cpp
INKLING_LAYER2_FFN_MIX_REMOTE_BIN ?= /tmp/p1-400-ffn-mix
INKLING_LAYER2_FFN_MIX_TRACE ?= $(BUILD)/p1-400-ffn-mix.tsv

build-inkling-layer2-ffn-mix: $(INKLING_LAYER2_FFN_MIX_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-400-ffn-mix.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-400-ffn-mix.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER2_FFN_MIX_REMOTE_BIN)'

capture-inkling-layer2-ffn-mix: build-inkling-layer2-ffn-mix
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER2_FFN_MIX_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-400-ffn-mix.tsv >/tmp/p1-400-run.log 2>&1; tail -n 3 /tmp/p1-400-run.log'
	mkdir -p $(dir $(INKLING_LAYER2_FFN_MIX_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-400-ffn-mix.tsv $(INKLING_LAYER2_FFN_MIX_TRACE)

test-inkling-layer2-ffn-mix: capture-inkling-layer2-ffn-mix
	python3 scripts/verify_inkling_layer2_ffn_mix.py \
		--capture "$(INKLING_LAYER2_FFN_MIX_TRACE)" \
		--ffn-input-capture docs/history/evidence/2026-12-07-p1-399-ffn-input-join.tsv.gz \
		--ffn-input-validation docs/history/evidence/2026-12-07-p1-399-validation.json \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER2_FFN_MIX_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER2_FFN_MIX_REMOTE_BIN) | cut -d' ' -f1)" \
		--out build/p1-400-validation.json

.PHONY: build-inkling-layer1-attention-bridge capture-inkling-layer1-attention-bridge test-inkling-layer1-attention-bridge
INKLING_LAYER1_BRIDGE_SRC ?= scripts/reference/inkling_layer1_attention_bridge_capture.cpp
INKLING_LAYER1_BRIDGE_HOST ?= mkinney@192.168.0.203
INKLING_LAYER1_BRIDGE_UPSTREAM ?= /home/mkinney/repos/llama.cpp-p1-373-pinned
INKLING_LAYER1_BRIDGE_REMOTE_BIN ?= /tmp/p1-377-attn-bridge
INKLING_LAYER1_BRIDGE_TRACE ?= $(BUILD)/p1-377-attn-bridge.tsv
INKLING_LAYER1_BRIDGE_OUT ?= build/p1-377-validation.json

build-inkling-layer1-attention-bridge: $(INKLING_LAYER1_BRIDGE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-377-attn-bridge.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-377-attn-bridge.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_BRIDGE_REMOTE_BIN)'

capture-inkling-layer1-attention-bridge: build-inkling-layer1-attention-bridge
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_BRIDGE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-377-attn-bridge.tsv >/tmp/p1-377-run.log 2>&1; \
		tail -n 3 /tmp/p1-377-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_BRIDGE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-377-attn-bridge.tsv $(INKLING_LAYER1_BRIDGE_TRACE)

test-inkling-layer1-attention-bridge: capture-inkling-layer1-attention-bridge
	python3 scripts/verify_inkling_layer1_attention_bridge.py \
		--capture "$(INKLING_LAYER1_BRIDGE_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--llama-graph-source $(INKLING_UPSTREAM)/src/llama-graph.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_BRIDGE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_BRIDGE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_BRIDGE_OUT)"

.PHONY: build-inkling-layer1-kv-conv capture-inkling-layer1-kv-conv test-inkling-layer1-kv-conv
INKLING_LAYER1_KV_SRC ?= scripts/reference/inkling_layer1_kv_conv_capture.cpp
INKLING_LAYER1_KV_REMOTE_BIN ?= /tmp/p1-378-kv-conv
INKLING_LAYER1_KV_TRACE ?= $(BUILD)/p1-378-kv-conv.tsv
INKLING_LAYER1_KV_OUT ?= build/p1-378-validation.json

build-inkling-layer1-kv-conv: $(INKLING_LAYER1_KV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-378-kv-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-378-kv-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_KV_REMOTE_BIN)'

capture-inkling-layer1-kv-conv: build-inkling-layer1-kv-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_KV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-378-kv-conv.tsv >/tmp/p1-378-run.log 2>&1; tail -n 3 /tmp/p1-378-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_KV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-378-kv-conv.tsv $(INKLING_LAYER1_KV_TRACE)

test-inkling-layer1-kv-conv: capture-inkling-layer1-kv-conv
	python3 scripts/verify_inkling_layer1_kv_conv.py \
		--capture "$(INKLING_LAYER1_KV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_KV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_KV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_KV_OUT)"

.PHONY: test-inkling-layer1-kv-norm
INKLING_LAYER1_KV_ARCHIVE ?= docs/history/evidence/2026-12-07-p1-378-layer1-kv-conv.tsv.gz
INKLING_LAYER1_KV_VALIDATION ?= docs/history/evidence/2026-12-07-p1-378-validation.json
INKLING_LAYER1_KV_NORM_OUT ?= docs/history/evidence/2026-12-07-p1-379-validation.json

test-inkling-layer1-kv-norm:
	python3 scripts/verify_inkling_layer1_kv_norm.py \
		--capture "$(INKLING_LAYER1_KV_ARCHIVE)" \
		--p1378-validation "$(INKLING_LAYER1_KV_VALIDATION)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--out "$(INKLING_LAYER1_KV_NORM_OUT)"

.PHONY: build-inkling-layer1-relative-logits capture-inkling-layer1-relative-logits test-inkling-layer1-relative-logits
INKLING_LAYER1_REL_LOGITS_SRC ?= scripts/reference/inkling_layer1_relative_logits_capture.cpp
INKLING_LAYER1_REL_LOGITS_REMOTE_BIN ?= /tmp/p1-380-relative-logits
INKLING_LAYER1_REL_LOGITS_TRACE ?= $(BUILD)/p1-380-relative-logits.tsv
INKLING_LAYER1_REL_LOGITS_OUT ?= build/p1-380-validation.json

build-inkling-layer1-relative-logits: $(INKLING_LAYER1_REL_LOGITS_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-380-relative-logits.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-380-relative-logits.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_REL_LOGITS_REMOTE_BIN)'

capture-inkling-layer1-relative-logits: build-inkling-layer1-relative-logits
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_REL_LOGITS_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-380-relative-logits.tsv >/tmp/p1-380-run.log 2>&1; tail -n 3 /tmp/p1-380-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_REL_LOGITS_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-380-relative-logits.tsv $(INKLING_LAYER1_REL_LOGITS_TRACE)

test-inkling-layer1-relative-logits: capture-inkling-layer1-relative-logits
	python3 scripts/verify_inkling_layer1_relative_logits.py \
		--capture "$(INKLING_LAYER1_REL_LOGITS_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_REL_LOGITS_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_REL_LOGITS_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_REL_LOGITS_OUT)"

.PHONY: build-inkling-layer1-flash-attn capture-inkling-layer1-flash-attn test-inkling-layer1-flash-attn
INKLING_LAYER1_FLASH_SRC ?= scripts/reference/inkling_layer1_flash_attn_capture.cpp
INKLING_LAYER1_FLASH_REMOTE_BIN ?= /tmp/p1-381-flash-attn
INKLING_LAYER1_FLASH_TRACE ?= $(BUILD)/p1-381-flash-attn.tsv
INKLING_LAYER1_FLASH_OUT ?= build/p1-381-validation.json

build-inkling-layer1-flash-attn: $(INKLING_LAYER1_FLASH_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-381-flash-attn.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-381-flash-attn.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_FLASH_REMOTE_BIN)'

capture-inkling-layer1-flash-attn: build-inkling-layer1-flash-attn
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_FLASH_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-381-flash-attn.tsv >/tmp/p1-381-run.log 2>&1; tail -n 3 /tmp/p1-381-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_FLASH_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-381-flash-attn.tsv $(INKLING_LAYER1_FLASH_TRACE)

test-inkling-layer1-flash-attn: capture-inkling-layer1-flash-attn
	python3 scripts/verify_inkling_layer1_flash_attn.py \
		--capture "$(INKLING_LAYER1_FLASH_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_FLASH_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_FLASH_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_FLASH_OUT)"

.PHONY: build-inkling-layer1-attn-gate capture-inkling-layer1-attn-gate test-inkling-layer1-attn-gate
INKLING_LAYER1_GATE_SRC ?= scripts/reference/inkling_layer1_attn_gate_capture.cpp
INKLING_LAYER1_GATE_REMOTE_BIN ?= /tmp/p1-382-attn-gate
INKLING_LAYER1_GATE_TRACE ?= $(BUILD)/p1-382-attn-gate.tsv
INKLING_LAYER1_GATE_OUT ?= build/p1-382-validation.json
INKLING_LAYER1_GATE_FLASH_CAPTURE ?= docs/history/evidence/2026-12-07-p1-381-layer1-flash-attn.tsv.gz

build-inkling-layer1-attn-gate: $(INKLING_LAYER1_GATE_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-382-attn-gate.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-382-attn-gate.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_GATE_REMOTE_BIN)'

capture-inkling-layer1-attn-gate: build-inkling-layer1-attn-gate
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_GATE_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-382-attn-gate.tsv >/tmp/p1-382-run.log 2>&1; tail -n 3 /tmp/p1-382-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_GATE_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-382-attn-gate.tsv $(INKLING_LAYER1_GATE_TRACE)

test-inkling-layer1-attn-gate: capture-inkling-layer1-attn-gate
	python3 scripts/verify_inkling_layer1_attn_gate.py \
		--capture "$(INKLING_LAYER1_GATE_TRACE)" \
		--flash-capture "$(INKLING_LAYER1_GATE_FLASH_CAPTURE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_GATE_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_GATE_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_GATE_OUT)"

.PHONY: build-inkling-layer1-output-projection capture-inkling-layer1-output-projection test-inkling-layer1-output-projection
INKLING_LAYER1_WO_SRC ?= scripts/reference/inkling_layer1_output_projection_capture.cpp
INKLING_LAYER1_WO_REMOTE_BIN ?= /tmp/p1-383-output-projection
INKLING_LAYER1_WO_REMOTE_WEIGHT ?= /tmp/p1-383-wo.bin
INKLING_LAYER1_WO_TRACE ?= $(BUILD)/p1-383-output-projection.tsv
INKLING_LAYER1_WO_WEIGHT ?= $(BUILD)/p1-383-wo.bin
INKLING_LAYER1_WO_OUT ?= build/p1-383-validation.json
INKLING_LAYER1_WO_GATE_CAPTURE ?= docs/history/evidence/2026-12-07-p1-382-layer1-attn-gate.tsv.gz

build-inkling-layer1-output-projection: $(INKLING_LAYER1_WO_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-383-output-projection.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-383-output-projection.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_WO_REMOTE_BIN)'

capture-inkling-layer1-output-projection: build-inkling-layer1-output-projection
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_WO_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-383-output-projection.tsv $(INKLING_LAYER1_WO_REMOTE_WEIGHT) \
		>/tmp/p1-383-run.log 2>&1; tail -n 3 /tmp/p1-383-run.log'
	mkdir -p $(BUILD)
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-383-output-projection.tsv $(INKLING_LAYER1_WO_TRACE)
	scp $(INKLING_LAYER1_BRIDGE_HOST):$(INKLING_LAYER1_WO_REMOTE_WEIGHT) $(INKLING_LAYER1_WO_WEIGHT)

test-inkling-layer1-output-projection: capture-inkling-layer1-output-projection
	python3 scripts/verify_inkling_layer1_output_projection.py \
		--capture "$(INKLING_LAYER1_WO_TRACE)" \
		--gate-capture "$(INKLING_LAYER1_WO_GATE_CAPTURE)" \
		--weight-payload "$(INKLING_LAYER1_WO_WEIGHT)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_WO_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_WO_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_WO_OUT)"

.PHONY: build-inkling-layer1-post-conv capture-inkling-layer1-post-conv test-inkling-layer1-post-conv
INKLING_LAYER1_POST_CONV_SRC ?= scripts/reference/inkling_layer1_post_conv_capture.cpp
INKLING_LAYER1_POST_CONV_REMOTE_BIN ?= /tmp/p1-384-post-conv
INKLING_LAYER1_POST_CONV_TRACE ?= $(BUILD)/p1-384-post-conv.tsv
INKLING_LAYER1_POST_CONV_OUT ?= build/p1-384-validation.json

build-inkling-layer1-post-conv: $(INKLING_LAYER1_POST_CONV_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-384-post-conv.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-384-post-conv.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_POST_CONV_REMOTE_BIN)'

capture-inkling-layer1-post-conv: build-inkling-layer1-post-conv
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_POST_CONV_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-384-post-conv.tsv >/tmp/p1-384-run.log 2>&1; tail -n 3 /tmp/p1-384-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_POST_CONV_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-384-post-conv.tsv $(INKLING_LAYER1_POST_CONV_TRACE)

test-inkling-layer1-post-conv: capture-inkling-layer1-post-conv
	python3 scripts/verify_inkling_layer1_post_conv.py \
		--capture "$(INKLING_LAYER1_POST_CONV_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--cpu-ops-source $(INKLING_UPSTREAM)/ggml/src/ggml-cpu/ops.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_POST_CONV_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_POST_CONV_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_POST_CONV_OUT)"

.PHONY: build-inkling-layer1-ffn-input-join capture-inkling-layer1-ffn-input-join test-inkling-layer1-ffn-input-join
INKLING_LAYER1_FFN_JOIN_SRC ?= scripts/reference/inkling_layer1_ffn_input_join_capture.cpp
INKLING_LAYER1_FFN_JOIN_REMOTE_BIN ?= /tmp/p1-385-ffn-input-join
INKLING_LAYER1_FFN_JOIN_TRACE ?= $(BUILD)/p1-385-ffn-input-join.tsv
INKLING_LAYER1_FFN_JOIN_OUT ?= build/p1-385-validation.json
INKLING_LAYER1_FFN_JOIN_POST_CONV ?= docs/history/evidence/2026-12-07-p1-384-layer1-post-conv.tsv.gz

build-inkling-layer1-ffn-input-join: $(INKLING_LAYER1_FFN_JOIN_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-385-ffn-input-join.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-385-ffn-input-join.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_FFN_JOIN_REMOTE_BIN)'

capture-inkling-layer1-ffn-input-join: build-inkling-layer1-ffn-input-join
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_FFN_JOIN_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-385-ffn-input-join.tsv >/tmp/p1-385-run.log 2>&1; tail -n 3 /tmp/p1-385-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_FFN_JOIN_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-385-ffn-input-join.tsv $(INKLING_LAYER1_FFN_JOIN_TRACE)

test-inkling-layer1-ffn-input-join: capture-inkling-layer1-ffn-input-join
	python3 scripts/verify_inkling_layer1_ffn_input_join.py \
		--capture "$(INKLING_LAYER1_FFN_JOIN_TRACE)" \
		--post-conv-capture "$(INKLING_LAYER1_FFN_JOIN_POST_CONV)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_FFN_JOIN_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_FFN_JOIN_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_FFN_JOIN_OUT)"

.PHONY: build-inkling-layer1-ffn-mix capture-inkling-layer1-ffn-mix test-inkling-layer1-ffn-mix
INKLING_LAYER1_FFN_MIX_SRC ?= scripts/reference/inkling_layer1_ffn_mix_capture.cpp
INKLING_LAYER1_FFN_MIX_REMOTE_BIN ?= /tmp/p1-386-ffn-mix
INKLING_LAYER1_FFN_MIX_TRACE ?= $(BUILD)/p1-386-ffn-mix.tsv
INKLING_LAYER1_FFN_MIX_OUT ?= build/p1-386-validation.json

build-inkling-layer1-ffn-mix: $(INKLING_LAYER1_FFN_MIX_SRC)
	scp $< $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-386-ffn-mix.cpp
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; cd $(INKLING_LAYER1_BRIDGE_UPSTREAM); \
		g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror \
		-Iinclude -Iggml/include /tmp/p1-386-ffn-mix.cpp \
		-Lbuild-x5675/bin -Wl,-rpath,$(INKLING_LAYER1_BRIDGE_UPSTREAM)/build-x5675/bin \
		-lllama -lggml -lggml-cpu -lggml-base -o $(INKLING_LAYER1_FFN_MIX_REMOTE_BIN)'

capture-inkling-layer1-ffn-mix: build-inkling-layer1-ffn-mix
	ssh $(INKLING_LAYER1_BRIDGE_HOST) 'set -e; CUDA_VISIBLE_DEVICES= taskset -c 0 \
		$(INKLING_LAYER1_FFN_MIX_REMOTE_BIN) "$(INKLING_ATTENTION_CAPTURE_MODEL)" \
		/tmp/p1-386-ffn-mix.tsv >/tmp/p1-386-run.log 2>&1; tail -n 3 /tmp/p1-386-run.log'
	mkdir -p $(dir $(INKLING_LAYER1_FFN_MIX_TRACE))
	scp $(INKLING_LAYER1_BRIDGE_HOST):/tmp/p1-386-ffn-mix.tsv $(INKLING_LAYER1_FFN_MIX_TRACE)

test-inkling-layer1-ffn-mix: capture-inkling-layer1-ffn-mix
	python3 scripts/verify_inkling_layer1_ffn_mix.py \
		--capture "$(INKLING_LAYER1_FFN_MIX_TRACE)" \
		--model-graph-source $(INKLING_UPSTREAM)/src/models/inkling2.cpp \
		--model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb \
		--capture-source-sha256 "$$(sha256sum $(INKLING_LAYER1_FFN_MIX_SRC) | cut -d' ' -f1)" \
		--capture-binary-sha256 "$$(ssh $(INKLING_LAYER1_BRIDGE_HOST) sha256sum $(INKLING_LAYER1_FFN_MIX_REMOTE_BIN) | cut -d' ' -f1)" \
		--out "$(INKLING_LAYER1_FFN_MIX_OUT)"

INKLING_R_CAPTURE ?= docs/history/evidence/2026-12-07-p1-341-layer0-relative-projection.tsv.gz
INKLING_R_CAPTURE_VALIDATION ?= docs/history/evidence/2026-12-07-p1-341-validation.json

test-inkling-layer0-relative-projection-capture:
	python3 scripts/verify_inkling_layer0_relative_projection_capture.py --capture "$(INKLING_R_CAPTURE)" --model-sha256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb --capture-source-sha256 a0b53622f8cf279aceabc91b5d16701cecc4503f87658a641dab745e41e2c33c --capture-binary-sha256 eddab5c6e34ec2cf6c4f0e23a85e773836688d463261137c20d9bc7dea1dd130 --out "$(INKLING_R_CAPTURE_VALIDATION)"

INKLING_R_WEIGHT_PAYLOAD ?= build/p1-342-relative-weight.bin
INKLING_R_CLIP_PAYLOAD ?= build/p1-342-relative-clip.bin
INKLING_R_PAYLOAD_MANIFEST ?= docs/history/evidence/2026-12-07-p1-342-payload-manifest.json
INKLING_R_PROJECTION_OUT ?= docs/history/evidence/2026-12-07-p1-342-validation.json

extract-inkling-layer0-relative-payloads:
	@test -n "$(INKLING_MODEL)" || { echo 'set INKLING_MODEL to the pinned IQ3_S GGUF path' >&2; exit 2; }
	python3 scripts/extract_inkling_layer0_relative_payloads.py --model "$(INKLING_MODEL)" --out-dir build --evidence-dir docs/history/evidence --manifest "$(INKLING_R_PAYLOAD_MANIFEST)"

test-inkling-layer0-relative-projection:
	@test -f "$(INKLING_R_WEIGHT_PAYLOAD)" -a -f "$(INKLING_R_CLIP_PAYLOAD)" || { echo 'run extract-inkling-layer0-relative-payloads first' >&2; exit 2; }
	python3 scripts/verify_inkling_layer0_relative_projection.py --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_R_PROJECTION_OUT)"

INKLING_BF16_ASM_TEST := $(BUILD)/libinkling_bf16_matvec_test.so
INKLING_BF16_ASM_OBJECT := $(BUILD)/inkling_bf16_matmul.o
INKLING_BF16_ASM_OUT ?= docs/history/evidence/2026-12-07-p1-343-validation.json

$(INKLING_BF16_ASM_OBJECT): shared/inkling_bf16_matmul.asm | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

$(INKLING_BF16_ASM_TEST): shared/inkling_bf16_runtime.c shared/inkling_bf16_runtime.h scripts/reference/bf16_matvec_oracle.c $(INKLING_BF16_ASM_OBJECT) | $(BUILD)
	$(CC) -shared -fPIC -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared shared/inkling_bf16_runtime.c scripts/reference/bf16_matvec_oracle.c $(INKLING_BF16_ASM_OBJECT) -o $@

test-inkling-layer0-relative-projection-assembly: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_ASM_OUT)"

INKLING_BF16_SSE2_OUT ?= docs/history/evidence/2026-12-07-p1-345-validation.json

test-inkling-layer0-relative-projection-sse2: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.345 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_SSE2_OUT)"

INKLING_BF16_DISPATCH_OUT ?= docs/history/evidence/2026-12-07-p1-346-validation.json

test-inkling-layer0-relative-projection-dispatch: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.346 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_DISPATCH_OUT)"

INKLING_BF16_BATCH4_OUT ?= docs/history/evidence/2026-12-07-p1-347-validation.json

test-inkling-layer0-relative-projection-batch4: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.347 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_BATCH4_OUT)"

INKLING_BF16_BATCH8_OUT ?= docs/history/evidence/2026-12-07-p1-350-validation.json

test-inkling-layer0-relative-projection-batch8: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.350 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_BATCH8_OUT)"

INKLING_BF16_BATCH_VARIABLE_OUT ?= docs/history/evidence/2026-12-07-p1-348-validation.json

test-inkling-layer0-relative-projection-batch-variable: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.348 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_BATCH_VARIABLE_OUT)"

INKLING_BF16_BATCH_VARIABLE8_OUT ?= docs/history/evidence/2026-12-07-p1-351-validation.json

test-inkling-layer0-relative-projection-batch-variable-8: $(INKLING_BF16_ASM_TEST)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_OBJECT)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_ASM_TEST)
	python3 scripts/verify_inkling_layer0_relative_projection_runtime.py --task P1.351 --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --out "$(INKLING_BF16_BATCH_VARIABLE8_OUT)"

INKLING_BF16_AVX2_TEST := $(BUILD)/libinkling_bf16_avx2_candidate.so
INKLING_BF16_AVX2_OUT ?= docs/history/evidence/2026-12-07-p1-354-validation.json
INKLING_BF16_AVX2_NASM_OBJECT := $(BUILD)/inkling_bf16_batch8_avx2_nasm.o

.PHONY: test-inkling-bf16-mapping
INKLING_BF16_MAPPING_TEST := $(BUILD)/inkling_bf16_mapping_test
INKLING_BF16_MAPPING_LIBRARY := $(BUILD)/libinkling_bf16_mapping_test.so

$(INKLING_BF16_MAPPING_TEST): shared/inkling_bf16_mapping.c shared/inkling_bf16_mapping.h shared/inkling_bf16_runtime.h scripts/reference/inkling_bf16_mapping_test.c | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wsign-conversion -Ishared shared/inkling_bf16_mapping.c scripts/reference/inkling_bf16_mapping_test.c -o $@

$(INKLING_BF16_MAPPING_LIBRARY): shared/inkling_bf16_mapping.c shared/inkling_bf16_mapping.h shared/inkling_bf16_runtime.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wsign-conversion -fPIC -shared -Ishared shared/inkling_bf16_mapping.c -o $@

test-inkling-bf16-mapping: $(INKLING_BF16_MAPPING_TEST)
	$(INKLING_BF16_MAPPING_TEST)

$(INKLING_BF16_AVX2_NASM_OBJECT): shared/inkling_bf16_batch8_avx2_nasm.asm | $(BUILD)
	$(NASM) -f elf64 $< -o $@

$(INKLING_BF16_AVX2_TEST): shared/inkling_bf16_runtime.c shared/inkling_bf16_runtime.h shared/inkling_bf16_batch8_avx2.c shared/inkling_bf16_batch8_avx2_nasm.c scripts/reference/bf16_matvec_oracle.c $(INKLING_BF16_ASM_OBJECT) $(INKLING_BF16_AVX2_NASM_OBJECT) | $(BUILD)
	$(CC) -shared -fPIC -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared shared/inkling_bf16_runtime.c shared/inkling_bf16_batch8_avx2.c shared/inkling_bf16_batch8_avx2_nasm.c scripts/reference/bf16_matvec_oracle.c $(INKLING_BF16_ASM_OBJECT) $(INKLING_BF16_AVX2_NASM_OBJECT) -lm -o $@

.PHONY: test-inkling-bf16-mapped-projection test-inkling-bf16-mapped-model test-inkling-rcur-clip test-inkling-bf16-mapped-rcur test-inkling-bf16-mapped-rcur-model
INKLING_BF16_MAPPED_OUT ?= docs/history/evidence/2026-12-07-p1-362-local-validation.json
INKLING_BF16_MAPPED_MODEL_OUT ?= docs/history/evidence/2026-12-07-p1-362-t5500-validation.json
INKLING_RCUR_CLIP_TEST := $(BUILD)/inkling_rcur_clip_test
INKLING_RCUR_CLIP_LIBRARY := $(BUILD)/libinkling_rcur_clip_test.so
INKLING_RCUR_CLIP_LOCAL_OUT ?= docs/history/evidence/2026-12-07-p1-363-local-validation.json
INKLING_RCUR_CLIP_MODEL_OUT ?= docs/history/evidence/2026-12-07-p1-363-t5500-validation.json

$(INKLING_RCUR_CLIP_TEST): shared/inkling_rcur_clip.c shared/inkling_rcur_clip.h scripts/reference/inkling_rcur_clip_test.c | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wsign-conversion -ffp-contract=off -Ishared shared/inkling_rcur_clip.c scripts/reference/inkling_rcur_clip_test.c -lm -o $@

$(INKLING_RCUR_CLIP_LIBRARY): shared/inkling_rcur_clip.c shared/inkling_rcur_clip.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wsign-conversion -ffp-contract=off -fPIC -shared -Ishared shared/inkling_rcur_clip.c -lm -o $@

test-inkling-rcur-clip: $(INKLING_RCUR_CLIP_TEST)
	$(INKLING_RCUR_CLIP_TEST)

test-inkling-bf16-mapped-projection: $(INKLING_BF16_MAPPING_LIBRARY) $(INKLING_BF16_AVX2_TEST)
	@test -f "$(INKLING_R_WEIGHT_PAYLOAD)" || { echo 'run extract-inkling-layer0-relative-payloads first' >&2; exit 2; }
	python3 scripts/verify_inkling_bf16_mapped_projection.py --mapping-library "$(INKLING_BF16_MAPPING_LIBRARY)" --runtime-library "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_MAPPED_OUT)"

test-inkling-bf16-mapped-model: $(INKLING_BF16_MAPPING_LIBRARY) $(INKLING_BF16_AVX2_TEST)
	@test -n "$(INKLING_MODEL)" || { echo 'set INKLING_MODEL to the pinned IQ3_S GGUF path' >&2; exit 2; }
	python3 scripts/verify_inkling_bf16_mapped_projection.py --mapping-library "$(INKLING_BF16_MAPPING_LIBRARY)" --runtime-library "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --model "$(INKLING_MODEL)" --manifest docs/history/evidence/2026-12-04-inkling-model-manifest.json --inventory docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --sidecar docs/history/evidence/2026-12-05-p1-132-inkling-sidecar-v1.json --role-map docs/history/evidence/2026-12-05-p1-122-inkling-tensor-role-map.json --out "$(INKLING_BF16_MAPPED_MODEL_OUT)"

test-inkling-bf16-mapped-rcur: $(INKLING_BF16_MAPPING_LIBRARY) $(INKLING_BF16_AVX2_TEST) $(INKLING_RCUR_CLIP_LIBRARY)
	@test -f "$(INKLING_R_WEIGHT_PAYLOAD)" -a -f "$(INKLING_R_CLIP_PAYLOAD)" || { echo 'run extract-inkling-layer0-relative-payloads first' >&2; exit 2; }
	python3 scripts/verify_inkling_bf16_mapped_projection.py --mapping-library "$(INKLING_BF16_MAPPING_LIBRARY)" --runtime-library "$(INKLING_BF16_AVX2_TEST)" --clip-library "$(INKLING_RCUR_CLIP_LIBRARY)" --capture "$(INKLING_R_CAPTURE)" --payload "$(INKLING_R_WEIGHT_PAYLOAD)" --clip-payload "$(INKLING_R_CLIP_PAYLOAD)" --out "$(INKLING_RCUR_CLIP_LOCAL_OUT)"

test-inkling-bf16-mapped-rcur-model: $(INKLING_BF16_MAPPING_LIBRARY) $(INKLING_BF16_AVX2_TEST) $(INKLING_RCUR_CLIP_LIBRARY)
	@test -n "$(INKLING_MODEL)" || { echo 'set INKLING_MODEL to the pinned IQ3_S GGUF path' >&2; exit 2; }
	python3 scripts/verify_inkling_bf16_mapped_projection.py --mapping-library "$(INKLING_BF16_MAPPING_LIBRARY)" --runtime-library "$(INKLING_BF16_AVX2_TEST)" --clip-library "$(INKLING_RCUR_CLIP_LIBRARY)" --capture "$(INKLING_R_CAPTURE)" --model "$(INKLING_MODEL)" --manifest docs/history/evidence/2026-12-04-inkling-model-manifest.json --inventory docs/history/evidence/2026-12-04-t5500-inkling-iq3s-runtime-tensors.json --sidecar docs/history/evidence/2026-12-05-p1-132-inkling-sidecar-v1.json --role-map docs/history/evidence/2026-12-05-p1-122-inkling-tensor-role-map.json --out "$(INKLING_RCUR_CLIP_MODEL_OUT)"

test-inkling-layer0-relative-projection-avx2: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/verify_inkling_bf16_avx2_candidate.py --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_AVX2_OUT)"

INKLING_BF16_AVX2_STAGED_OUT ?= docs/history/evidence/2026-12-07-p1-355-validation.json

test-inkling-layer0-relative-projection-avx2-staged: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/verify_inkling_bf16_avx2_candidate.py --task P1.355 --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_AVX2_STAGED_OUT)"

INKLING_BF16_AVX2_NASM_OUT ?= docs/history/evidence/2026-12-07-p1-357-validation.json

test-inkling-layer0-relative-projection-avx2-nasm: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/verify_inkling_bf16_avx2_nasm.py --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_AVX2_NASM_OUT)"

INKLING_BF16_AVX2_NASM_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-357-local.json
INKLING_BF16_AVX2_NASM_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-357-local-raw.tsv

benchmark-inkling-bf16-projection-avx2-nasm: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/benchmark_inkling_bf16_avx2_candidate.py --task P1.357 --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --raw "$(INKLING_BF16_AVX2_NASM_BENCH_RAW)" --out "$(INKLING_BF16_AVX2_NASM_BENCH_JSON)" --warmups 5 --samples 31

INKLING_BF16_AVX2_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-354-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_AVX2_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-354-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

benchmark-inkling-bf16-projection-avx2: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/benchmark_inkling_bf16_avx2_candidate.py --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --raw "$(INKLING_BF16_AVX2_BENCH_RAW)" --out "$(INKLING_BF16_AVX2_BENCH_JSON)" --warmups 5 --samples 31

INKLING_BF16_AVX2_STAGED_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-355-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_AVX2_STAGED_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-355-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

benchmark-inkling-bf16-projection-avx2-staged: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/benchmark_inkling_bf16_avx2_candidate.py --task P1.355 --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --raw "$(INKLING_BF16_AVX2_STAGED_BENCH_RAW)" --out "$(INKLING_BF16_AVX2_STAGED_BENCH_JSON)" --warmups 5 --samples 31

INKLING_BF16_GENERIC_DISPATCH_OUT ?= docs/history/evidence/2026-12-07-p1-356-local-validation.json
INKLING_BF16_GENERIC_BASELINE_OUT ?= docs/history/evidence/2026-12-07-p1-356-local-baseline-validation.json

test-inkling-bf16-generic-dispatch: $(INKLING_BF16_AVX2_TEST) $(INKLING_BF16_ASM_TEST)
	python3 scripts/test_inkling_bf16_generic_dispatch.py --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_GENERIC_DISPATCH_OUT)"
	python3 scripts/test_inkling_bf16_generic_dispatch.py --runtime "$(INKLING_BF16_ASM_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_GENERIC_BASELINE_OUT)"

INKLING_BF16_GENERIC_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-356-local.json
INKLING_BF16_GENERIC_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-356-local-raw.tsv

benchmark-inkling-bf16-generic-dispatch: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/benchmark_inkling_bf16_generic_dispatch.py --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --raw "$(INKLING_BF16_GENERIC_BENCH_RAW)" --out "$(INKLING_BF16_GENERIC_BENCH_JSON)" --warmups 5 --samples 31

INKLING_BF16_NASM_DISPATCH_OUT ?= docs/history/evidence/2026-12-07-p1-357-local-dispatch-validation.json
INKLING_BF16_NASM_BASELINE_OUT ?= docs/history/evidence/2026-12-07-p1-357-local-baseline-validation.json

test-inkling-bf16-generic-dispatch-nasm: $(INKLING_BF16_AVX2_TEST) $(INKLING_BF16_ASM_TEST)
	python3 scripts/test_inkling_bf16_generic_dispatch.py --task P1.357 --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_NASM_DISPATCH_OUT)"
	python3 scripts/test_inkling_bf16_generic_dispatch.py --task P1.357 --runtime "$(INKLING_BF16_ASM_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --out "$(INKLING_BF16_NASM_BASELINE_OUT)"

INKLING_BF16_NASM_DISPATCH_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-357-local-dispatch.json
INKLING_BF16_NASM_DISPATCH_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-357-local-dispatch-raw.tsv

benchmark-inkling-bf16-generic-dispatch-nasm: $(INKLING_BF16_AVX2_TEST)
	python3 scripts/benchmark_inkling_bf16_generic_dispatch.py --task P1.357 --runtime "$(INKLING_BF16_AVX2_TEST)" --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --raw "$(INKLING_BF16_NASM_DISPATCH_BENCH_RAW)" --out "$(INKLING_BF16_NASM_DISPATCH_BENCH_JSON)" --warmups 5 --samples 31

INKLING_BF16_BENCH := $(BUILD)/inkling_bf16_projection_bench
INKLING_BF16_BENCH_LABEL ?= local
INKLING_BF16_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-344-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-344-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_BENCH): scripts/reference/inkling_bf16_projection_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection: $(INKLING_BF16_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection.py --bench $(INKLING_BF16_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-344-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_BENCH_RAW)" --out "$(INKLING_BF16_BENCH_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_SSE2_BENCH := $(BUILD)/inkling_bf16_projection_sse2_bench
INKLING_BF16_SSE2_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-345-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_SSE2_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-345-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_SSE2_BENCH): scripts/reference/inkling_bf16_projection_sse2_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection-sse2: $(INKLING_BF16_SSE2_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_SSE2_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_sse2.py --bench $(INKLING_BF16_SSE2_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-345-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_SSE2_BENCH_RAW)" --out "$(INKLING_BF16_SSE2_BENCH_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_BATCH4_BENCH := $(BUILD)/inkling_bf16_projection_batch4_bench
INKLING_BF16_BATCH4_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-347-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_BATCH4_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-347-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_BATCH4_BENCH): scripts/reference/inkling_bf16_projection_batch4_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection-batch4: $(INKLING_BF16_BATCH4_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_BATCH4_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_batch4.py --bench $(INKLING_BF16_BATCH4_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-347-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_BATCH4_BENCH_RAW)" --out "$(INKLING_BF16_BATCH4_BENCH_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_BATCH8_BENCH := $(BUILD)/inkling_bf16_projection_batch8_bench
INKLING_BF16_BATCH8_BENCH_JSON ?= docs/history/evidence/2026-12-07-p1-350-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_BATCH8_BENCH_RAW ?= docs/history/evidence/2026-12-07-p1-350-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_BATCH8_BENCH): scripts/reference/inkling_bf16_projection_batch8_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection-batch8: $(INKLING_BF16_BATCH8_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_BATCH8_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_batch8.py --bench $(INKLING_BF16_BATCH8_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-350-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_BATCH8_BENCH_RAW)" --out "$(INKLING_BF16_BATCH8_BENCH_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_BATCH_SIZES_BENCH := $(BUILD)/inkling_bf16_projection_batch_sizes_bench
INKLING_BF16_BATCH_SIZES_TASK ?= P1.349
INKLING_BF16_BATCH_SIZES_JSON ?= docs/history/evidence/2026-12-07-p1-349-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_BATCH_SIZES_RAW ?= docs/history/evidence/2026-12-07-p1-349-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_BATCH_SIZES_BENCH): scripts/reference/inkling_bf16_projection_batch_sizes_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection-batch-sizes: $(INKLING_BF16_BATCH_SIZES_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_BATCH_SIZES_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_batch_sizes.py --task $(INKLING_BF16_BATCH_SIZES_TASK) --bench $(INKLING_BF16_BATCH_SIZES_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-$(subst .,,$(INKLING_BF16_BATCH_SIZES_TASK))-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_BATCH_SIZES_RAW)" --out "$(INKLING_BF16_BATCH_SIZES_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_CACHE_BENCH := $(BUILD)/inkling_bf16_projection_cache_bench
INKLING_BF16_CACHE_JSON ?= docs/history/evidence/2026-12-07-p1-352-$(INKLING_BF16_BENCH_LABEL).json
INKLING_BF16_CACHE_RAW ?= docs/history/evidence/2026-12-07-p1-352-$(INKLING_BF16_BENCH_LABEL)-raw.tsv

$(INKLING_BF16_CACHE_BENCH): scripts/reference/inkling_bf16_projection_cache_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_ASM_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_matvec_test.so -o $@

benchmark-inkling-bf16-projection-cache: $(INKLING_BF16_CACHE_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_CACHE_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_cache.py --bench $(INKLING_BF16_CACHE_BENCH) --runtime $(INKLING_BF16_ASM_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-352-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_CACHE_RAW)" --out "$(INKLING_BF16_CACHE_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

INKLING_BF16_CACHE_DISPATCH_BENCH := $(BUILD)/inkling_bf16_cache_dispatch_bench
INKLING_BF16_CACHE_DISPATCH_JSON ?= docs/history/evidence/2026-12-07-p1-358-local.json
INKLING_BF16_CACHE_DISPATCH_RAW ?= docs/history/evidence/2026-12-07-p1-358-local-raw.tsv

$(INKLING_BF16_CACHE_DISPATCH_BENCH): scripts/reference/inkling_bf16_projection_cache_bench.c shared/inkling_bf16_runtime.h $(INKLING_BF16_AVX2_TEST)
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -Ishared $< -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -l:libinkling_bf16_avx2_candidate.so -o $@

benchmark-inkling-bf16-cache-dispatch: $(INKLING_BF16_CACHE_DISPATCH_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_BF16_CACHE_DISPATCH_BENCH)
	python3 scripts/benchmark_inkling_bf16_projection_cache.py --task P1.358 --bench $(INKLING_BF16_CACHE_DISPATCH_BENCH) --runtime $(INKLING_BF16_AVX2_TEST) --capture "$(INKLING_R_CAPTURE)" --weight-payload "$(INKLING_R_WEIGHT_PAYLOAD)" --payload-manifest "$(INKLING_R_PAYLOAD_MANIFEST)" --work-dir build/p1-358-$(INKLING_BF16_BENCH_LABEL) --raw-log "$(INKLING_BF16_CACHE_DISPATCH_RAW)" --out "$(INKLING_BF16_CACHE_DISPATCH_JSON)" --warmups 5 --samples 31 --build-flags '-O2 -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c'

analyze-inkling-bf16-weight-loads:
	python3 scripts/analyze_inkling_bf16_weight_loads.py --assembly shared/inkling_bf16_matmul.asm --out docs/history/evidence/2026-12-07-p1-353-static-weight-load-model.json

INKLING_UPSTREAM_SOURCE ?= build/p1-165-upstream
INKLING_UPSTREAM_BUILD ?= build/p1-165-upstream-build
INKLING_K_CAPTURE ?= docs/history/evidence/2026-12-07-p1-335-layer0-k-projection.tsv.gz
INKLING_K_WEIGHT_PAYLOAD ?= build/p1-336-attn-k-weight.bin
INKLING_K_PROJECTION_OUT ?= docs/history/evidence/2026-12-07-p1-336-validation.json

capture-inkling-layer0-k-projection:
	@test -n "$(INKLING_MODEL)" || { echo 'set INKLING_MODEL to the pinned IQ3_S GGUF path' >&2; exit 2; }
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -I$(INKLING_UPSTREAM_SOURCE)/include -I$(INKLING_UPSTREAM_SOURCE)/ggml/include scripts/reference/inkling_layer0_k_projection_capture.cpp -L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(CURDIR)/$(INKLING_UPSTREAM_BUILD)/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_layer0_k_projection_capture_p1_335
	CUDA_VISIBLE_DEVICES= build/inkling_layer0_k_projection_capture_p1_335 "$(INKLING_MODEL)" build/p1-335-layer0-k-projection.tsv
	gzip -n -c build/p1-335-layer0-k-projection.tsv > "$(INKLING_K_CAPTURE)"
	python3 scripts/verify_inkling_layer0_k_projection_capture.py --capture "$(INKLING_K_CAPTURE)" --out docs/history/evidence/2026-12-07-p1-335-validation.json

test-inkling-layer0-k-projection: $(Q5K_KERNEL_TEST)
	@test -f "$(INKLING_K_WEIGHT_PAYLOAD)" || { echo 'set INKLING_K_WEIGHT_PAYLOAD to exact blk.0.attn_k.weight payload bytes' >&2; exit 2; }
	python3 scripts/verify_inkling_layer0_k_projection_runtime.py --weight-payload "$(INKLING_K_WEIGHT_PAYLOAD)" --capture "$(INKLING_K_CAPTURE)" --runtime $(Q5K_KERNEL_TEST) --quantizer $(Q5K_KERNEL_TEST) --out "$(INKLING_K_PROJECTION_OUT)"

INKLING_V_CAPTURE ?= docs/history/evidence/2026-12-07-p1-338-layer0-v-projection.tsv.gz
INKLING_V_WEIGHT_PAYLOAD ?= build/p1-339-attn-v-weight.bin
INKLING_V_PROJECTION_OUT ?= docs/history/evidence/2026-12-07-p1-339-validation.json

capture-inkling-layer0-v-projection:
	@test -n "$(INKLING_MODEL)" || { echo 'set INKLING_MODEL to the pinned IQ3_S GGUF path' >&2; exit 2; }
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -I$(INKLING_UPSTREAM_SOURCE)/include -I$(INKLING_UPSTREAM_SOURCE)/ggml/include scripts/reference/inkling_layer0_v_projection_capture.cpp -L$(INKLING_UPSTREAM_BUILD)/bin -Wl,-rpath,$(CURDIR)/$(INKLING_UPSTREAM_BUILD)/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_layer0_v_projection_capture_p1_338
	CUDA_VISIBLE_DEVICES= build/inkling_layer0_v_projection_capture_p1_338 "$(INKLING_MODEL)" build/p1-338-layer0-v-projection.tsv
	gzip -n -c build/p1-338-layer0-v-projection.tsv > "$(INKLING_V_CAPTURE)"
	python3 scripts/verify_inkling_layer0_v_projection_capture.py --capture "$(INKLING_V_CAPTURE)" --out docs/history/evidence/2026-12-07-p1-338-validation.json

test-inkling-layer0-v-projection: $(Q5K_KERNEL_TEST)
	@test -f "$(INKLING_V_WEIGHT_PAYLOAD)" || { echo 'set INKLING_V_WEIGHT_PAYLOAD to exact blk.0.attn_v.weight payload bytes' >&2; exit 2; }
	python3 scripts/verify_inkling_layer0_v_projection_runtime.py --weight-payload "$(INKLING_V_WEIGHT_PAYLOAD)" --capture "$(INKLING_V_CAPTURE)" --runtime $(Q5K_KERNEL_TEST) --quantizer $(Q5K_KERNEL_TEST) --out "$(INKLING_V_PROJECTION_OUT)"

capture-inkling-ffn-layer5-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_314
	build/inkling_ffn_control_capture_p1_314 "$(INKLING_MODEL)" build/p1-314-control.tsv build/p1-314-projection.tsv build/p1-314-message.tsv build/p1-314-raw-message.tsv build/p1-314-raw-main-mix.tsv build/p1-314-layer5-operands.tsv
	gzip -n -c build/p1-314-layer5-operands.tsv > docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-314-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-314-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-314-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-314-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-314-raw-main-mix.tsv

test-inkling-ffn-layer5-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer5_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-314-validation.json

capture-inkling-ffn-layer4-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_317
	build/inkling_ffn_control_capture_p1_317 "$(INKLING_MODEL)" build/p1-317-control.tsv build/p1-317-projection.tsv build/p1-317-message.tsv build/p1-317-raw-message.tsv build/p1-317-raw-main-mix.tsv build/p1-317-layer5-operands.tsv build/p1-317-layer4-operands.tsv
	gzip -n -c build/p1-317-layer4-operands.tsv > docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz
	gzip -n -c build/p1-317-layer5-operands.tsv > build/p1-317-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-317-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-317-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-317-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-317-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-317-raw-main-mix.tsv
	cmp docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz build/p1-317-layer5-operands.tsv.gz

test-inkling-ffn-layer4-operands:
	@test -f docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz || (echo "run capture-inkling-ffn-layer4-operands first" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer4_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz --oracle docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-317-validation.json

capture-inkling-ffn-layer3-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_320
	build/inkling_ffn_control_capture_p1_320 "$(INKLING_MODEL)" build/p1-320-control.tsv build/p1-320-projection.tsv build/p1-320-message.tsv build/p1-320-raw-message.tsv build/p1-320-raw-main-mix.tsv build/p1-320-layer5-operands.tsv build/p1-320-layer4-operands.tsv build/p1-320-layer3-operands.tsv
	gzip -n -c build/p1-320-layer3-operands.tsv > docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz
	gzip -n -c build/p1-320-layer4-operands.tsv > build/p1-320-layer4-operands.tsv.gz
	gzip -n -c build/p1-320-layer5-operands.tsv > build/p1-320-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-320-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-320-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-320-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-320-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-320-raw-main-mix.tsv
	cmp docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz build/p1-320-layer5-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz build/p1-320-layer4-operands.tsv.gz

test-inkling-ffn-layer3-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	@test -f docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz || (echo "run capture-inkling-ffn-layer3-operands first" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer3_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz --oracle docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-320-validation.json

capture-inkling-ffn-layer2-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_323
	build/inkling_ffn_control_capture_p1_323 "$(INKLING_MODEL)" build/p1-323-control.tsv build/p1-323-projection.tsv build/p1-323-message.tsv build/p1-323-raw-message.tsv build/p1-323-raw-main-mix.tsv build/p1-323-layer5-operands.tsv build/p1-323-layer4-operands.tsv build/p1-323-layer3-operands.tsv build/p1-323-layer2-operands.tsv
	gzip -n -c build/p1-323-layer2-operands.tsv > docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz
	gzip -n -c build/p1-323-layer3-operands.tsv > build/p1-323-layer3-operands.tsv.gz
	gzip -n -c build/p1-323-layer4-operands.tsv > build/p1-323-layer4-operands.tsv.gz
	gzip -n -c build/p1-323-layer5-operands.tsv > build/p1-323-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-323-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-323-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-323-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-323-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-323-raw-main-mix.tsv
	cmp docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz build/p1-323-layer5-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz build/p1-323-layer4-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz build/p1-323-layer3-operands.tsv.gz

test-inkling-ffn-layer2-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	@test -f docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz || (echo "run capture-inkling-ffn-layer2-operands first" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer2_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz --oracle docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-323-validation.json


capture-inkling-ffn-layer1-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_326
	build/inkling_ffn_control_capture_p1_326 "$(INKLING_MODEL)" build/p1-326-control.tsv build/p1-326-projection.tsv build/p1-326-message.tsv build/p1-326-raw-message.tsv build/p1-326-raw-main-mix.tsv build/p1-326-layer5-operands.tsv build/p1-326-layer4-operands.tsv build/p1-326-layer3-operands.tsv build/p1-326-layer2-operands.tsv build/p1-326-layer1-operands.tsv
	gzip -n -c build/p1-326-layer1-operands.tsv > docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz
	gzip -n -c build/p1-326-layer2-operands.tsv > build/p1-326-layer2-operands.tsv.gz
	gzip -n -c build/p1-326-layer3-operands.tsv > build/p1-326-layer3-operands.tsv.gz
	gzip -n -c build/p1-326-layer4-operands.tsv > build/p1-326-layer4-operands.tsv.gz
	gzip -n -c build/p1-326-layer5-operands.tsv > build/p1-326-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-326-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-326-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-326-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-326-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-326-raw-main-mix.tsv
	cmp docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz build/p1-326-layer5-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz build/p1-326-layer4-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz build/p1-326-layer3-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz build/p1-326-layer2-operands.tsv.gz

test-inkling-ffn-layer1-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	@test -f docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz || (echo "run capture-inkling-ffn-layer1-operands first" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer1_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz --oracle docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-326-validation.json


capture-inkling-ffn-layer0-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_329
	build/inkling_ffn_control_capture_p1_329 "$(INKLING_MODEL)" build/p1-329-control.tsv build/p1-329-projection.tsv build/p1-329-message.tsv build/p1-329-raw-message.tsv build/p1-329-raw-main-mix.tsv build/p1-329-layer5-operands.tsv build/p1-329-layer4-operands.tsv build/p1-329-layer3-operands.tsv build/p1-329-layer2-operands.tsv build/p1-329-layer1-operands.tsv build/p1-329-layer0-operands.tsv
	gzip -n -c build/p1-329-layer0-operands.tsv > docs/history/evidence/2026-12-06-p1-329-layer0-operands.tsv.gz
	gzip -n -c build/p1-329-layer1-operands.tsv > build/p1-329-layer1-operands.tsv.gz
	gzip -n -c build/p1-329-layer2-operands.tsv > build/p1-329-layer2-operands.tsv.gz
	gzip -n -c build/p1-329-layer3-operands.tsv > build/p1-329-layer3-operands.tsv.gz
	gzip -n -c build/p1-329-layer4-operands.tsv > build/p1-329-layer4-operands.tsv.gz
	gzip -n -c build/p1-329-layer5-operands.tsv > build/p1-329-layer5-operands.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-329-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-329-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-329-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-329-raw-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz | cmp - build/p1-329-raw-main-mix.tsv
	cmp docs/history/evidence/2026-12-06-p1-314-layer5-operands.tsv.gz build/p1-329-layer5-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-317-layer4-operands.tsv.gz build/p1-329-layer4-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-320-layer3-operands.tsv.gz build/p1-329-layer3-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-323-layer2-operands.tsv.gz build/p1-329-layer2-operands.tsv.gz
	cmp docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz build/p1-329-layer1-operands.tsv.gz

test-inkling-ffn-layer0-operands:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	@test -f docs/history/evidence/2026-12-06-p1-329-layer0-operands.tsv.gz || (echo "run capture-inkling-ffn-layer0-operands first" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_layer0_operands.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-06-p1-329-layer0-operands.tsv.gz --oracle docs/history/evidence/2026-12-06-p1-326-layer1-operands.tsv.gz --out docs/history/evidence/2026-12-06-p1-329-validation.json

test-inkling-bf16-gather:
	python3 scripts/test_inkling_bf16_gather.py -v

verify-inkling-token-embedding:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to the pinned IQ3_S GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_token_embedding.py --model "$(INKLING_MODEL)" --out docs/history/evidence/2026-12-06-p1-311-validation.json

test-inkling-computed-router-ffn:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_control_norm_ffn_branch.py --model "$(INKLING_MODEL)" --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --controller-projection-trace docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz --loop-message-raw-trace docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --main-ffn-mix-raw-trace docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --rms-trace docs/history/evidence/2026-12-05-p1-225-norm.tsv.gz --weight-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --convolution-library build/libinkling_conv.so --normalized-trace docs/history/evidence/2026-12-05-p1-226-norm-weight.tsv.gz --gate-trace docs/history/evidence/2026-12-06-p1-244-gate-up-input.tsv.gz --situ-trace docs/history/evidence/2026-12-06-p1-240-situ.tsv.gz --down-trace build/p1-185-alltoken-projection-routes.tsv.gz --aggregate-trace docs/history/evidence/2026-12-06-p1-237-aggregate.tsv.gz --topk-trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --convolution-traces docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass0.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass1.tsv.gz docs/history/evidence/2026-12-05-p1-202-layer11-ffn-pass2.tsv.gz --compute-router-logits --compute-router-probabilities --compute-router-bias --compute-router-topk --out docs/history/evidence/2026-12-06-p1-302-validation.json

test-inkling-sigmoid:
	python3 scripts/test_inkling_sigmoid.py -v

test-inkling-router-bias-kernel:
	python3 scripts/test_inkling_router_bias.py -v

audit-inkling-router-weight-normalization:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/audit_inkling_router_weight_normalization.py --model "$(INKLING_MODEL)" --out docs/history/evidence/2026-12-06-p1-304-validation.json

audit-inkling-ffn-raw-state-sources:
	python3 scripts/audit_inkling_ffn_raw_state_sources.py --out docs/history/evidence/2026-12-06-p1-307-audit.json

test-inkling-residual-add-kernel:
	python3 scripts/test_inkling_residual_add.py -v

test-inkling-residual-add:
	python3 scripts/verify_inkling_ffn_residual_operator.py --out docs/history/evidence/2026-12-06-p1-308-validation.json

audit-inkling-loop-message-sources:
	python3 scripts/audit_inkling_loop_message_sources.py --message-sidecar docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz --out docs/history/evidence/2026-12-06-p1-289-audit.json

audit-inkling-ffn-mix-sources:
	python3 scripts/audit_inkling_ffn_mix_sources.py --trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-292-audit.json

capture-inkling-ffn-mix-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_293
	build/inkling_ffn_control_capture_p1_293 "$(INKLING_MODEL)" build/p1-293-control.tsv build/p1-293-projection.tsv build/p1-293-message.tsv build/p1-293-raw-message.tsv build/p1-293-raw-main-mix.tsv
	gzip -n -c build/p1-293-raw-main-mix.tsv > docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-293-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-293-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-293-message.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz | cmp - build/p1-293-raw-message.tsv

test-inkling-ffn-mix-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_ffn_mix_raw.py --model "$(INKLING_MODEL)" --raw-sidecar docs/history/evidence/2026-12-06-p1-293-main-ffn-mix-raw.tsv.gz --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-293-validation.json

capture-inkling-loop-message-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations -Ibuild/p1-165-upstream/include -Ibuild/p1-165-upstream/ggml/include scripts/reference/inkling_ffn_control_capture.cpp -Lbuild/p1-165-upstream-build/bin -Wl,-rpath,$(CURDIR)/build/p1-165-upstream-build/bin -lllama -lggml -lggml-cpu -lggml-base -o build/inkling_ffn_control_capture_p1_290
	build/inkling_ffn_control_capture_p1_290 "$(INKLING_MODEL)" build/p1-290-control.tsv build/p1-290-projection.tsv build/p1-290-message.tsv build/p1-290-raw-message.tsv
	gzip -n -c build/p1-290-raw-message.tsv > docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz
	gzip -cd docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz | cmp - build/p1-290-control.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-281-controller-projection.tsv.gz | cmp - build/p1-290-projection.tsv
	gzip -cd docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz | cmp - build/p1-290-message.tsv

test-inkling-loop-message-raw:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/verify_inkling_loop_message_raw.py --model "$(INKLING_MODEL)" --raw-sidecar docs/history/evidence/2026-12-06-p1-290-loop-message-raw.tsv.gz --normalized-sidecar docs/history/evidence/2026-12-06-p1-287-loop-message.tsv.gz --out docs/history/evidence/2026-12-06-p1-290-validation.json

audit-inkling-controller-message:
	python3 scripts/audit_inkling_controller_message.py --trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-286-audit.json

audit-inkling-control-connector:
	python3 scripts/audit_inkling_control_connector.py --catalog-map docs/history/evidence/2026-12-06-p1-272-tensor-map.json --control-trace docs/history/evidence/2026-12-06-p1-263-multivisit.tsv.gz --out docs/history/evidence/2026-12-06-p1-280-audit.json

audit-inkling-remaining-router-inputs:
	python3 scripts/audit_inkling_remaining_router_inputs.py --trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --out docs/history/evidence/2026-12-06-p1-295-audit.json

audit-inkling-router-score-sources:
	@test -n "$(INKLING_MODEL)" || (echo "set INKLING_MODEL to a local Inkling GGUF path" >&2; exit 2)
	python3 scripts/audit_inkling_router_score_sources.py --model "$(INKLING_MODEL)" --trace docs/history/evidence/2026-12-05-p1-228-router.tsv.gz --out docs/history/evidence/2026-12-06-p1-298-audit.json

test-audit-inkling-remaining-router-inputs:
	python3 scripts/test_audit_inkling_remaining_router_inputs.py -v

test-inkling-topk:
	python3 scripts/test_inkling_topk.py --trace docs/history/evidence/2026-12-06-p1-231-topk.tsv.gz --out docs/history/evidence/2026-12-06-p1-296-validation.json

test-inkling-conv-trace:
	python3 scripts/test_verify_inkling_conv_trace.py -v

test-inkling-dynamic-conv-trace:
	python3 scripts/test_verify_inkling_dynamic_conv_trace.py -v

$(IQ4NL_DISPATCH_TEST): 01-qwen3-inference/test_inkling_iq4_nl_dispatch.c shared/inkling_iq4_nl_dispatch.c shared/inkling_iq4_nl_dispatch.h shared/inkling_moe_dispatch.c shared/inkling_moe_dispatch.h shared/inkling_iq4_nl_runtime.c shared/inkling_iq4_nl_runtime.h $(BUILD)/iq4_nl_matmul.o $(BUILD)/math_scalar.o scripts/reference/iq4_nl_q8_0_oracle.c
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c 01-qwen3-inference/test_inkling_iq4_nl_dispatch.c shared/inkling_iq4_nl_dispatch.c shared/inkling_moe_dispatch.c shared/inkling_iq4_nl_runtime.c $(BUILD)/iq4_nl_matmul.o $(BUILD)/math_scalar.o scripts/reference/iq4_nl_q8_0_oracle.c -lm -o $@

test-iq4-nl-dispatch: $(IQ4NL_DISPATCH_TEST)
	python3 scripts/audit_isa.py --no-avx $(IQ4NL_DISPATCH_TEST)
	$(IQ4NL_DISPATCH_TEST)

$(IQ4NL_DISPATCH_LIB): shared/inkling_iq4_nl_dispatch.c shared/inkling_iq4_nl_dispatch.h shared/inkling_moe_dispatch.c shared/inkling_moe_dispatch.h shared/inkling_iq4_nl_runtime.c shared/inkling_iq4_nl_runtime.h scripts/reference/iq4_nl_q8_0_oracle.c $(BUILD)/iq4_nl_matmul.o $(BUILD)/math_scalar.o
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -fPIC -shared -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c shared/inkling_iq4_nl_dispatch.c shared/inkling_moe_dispatch.c shared/inkling_iq4_nl_runtime.c scripts/reference/iq4_nl_q8_0_oracle.c $(BUILD)/iq4_nl_matmul.o $(BUILD)/math_scalar.o -lm -o $@

test-iq4-nl-model-projection: $(IQ4NL_DISPATCH_LIB)
	@test -n "$(IQ4NL_TRACE)" -a -n "$(IQ4NL_FINAL_TRACE)" -a -n "$(IQ4NL_MODEL)" || { echo 'set IQ4NL_TRACE, IQ4NL_FINAL_TRACE, and IQ4NL_MODEL' >&2; exit 2; }
	python3 scripts/audit_isa.py --no-avx $(IQ4NL_DISPATCH_LIB)
	python3 scripts/verify_inkling_iq4_nl_moe_multitoken_projection.py --trace "$(IQ4NL_TRACE)" --final-token-reference "$(IQ4NL_FINAL_TRACE)" --model "$(IQ4NL_MODEL)" --runtime $(IQ4NL_DISPATCH_LIB) --out $(BUILD)/iq4-nl-model-projection.json

$(Q4_KERNEL_TEST): 01-qwen3-inference/test_q4_0.c $(BUILD)/matmul.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-fma -mno-f16c $^ -o $@

test-q4-kernel: $(Q4_KERNEL_TEST)
	python3 scripts/test_q4_0_kernel.py --bin $(Q4_KERNEL_TEST)

$(BUILD)/q4_k_matmul.o: shared/q4_k_matmul.asm | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

$(Q4K_KERNEL_TEST): 01-qwen3-inference/test_q4_k_q8_k.c $(BUILD)/q4_k_matmul.o $(BUILD)/math_scalar.o scripts/reference/q4_k_projection_oracle.c
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-q4-k-q8-k: $(Q4K_KERNEL_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q4_k_matmul.o
	python3 scripts/audit_isa.py --no-avx $(Q4K_KERNEL_TEST)
	python3 scripts/test_q4_k_q8_k_assembly.py --bin $(Q4K_KERNEL_TEST)

$(Q4K_RUNTIME_TEST): 01-qwen3-inference/test_q4_k_runtime.c shared/inkling_q4_k_runtime.c shared/inkling_q4_k_runtime.h $(BUILD)/q4_k_matmul.o $(BUILD)/math_scalar.o scripts/reference/q4_k_projection_oracle.c
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-q4-k-runtime: $(Q4K_RUNTIME_TEST)
	python3 scripts/audit_isa.py --no-avx $(Q4K_RUNTIME_TEST)
	$(Q4K_RUNTIME_TEST) --invalid

$(Q5K_KERNEL_TEST): 01-qwen3-inference/test_q5_k_q8_k.c shared/inkling_q5_k_runtime.c shared/inkling_q5_k_runtime.h $(BUILD)/q5_k_matmul.o $(BUILD)/math_scalar.o scripts/reference/q5_k_projection_oracle.c
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-q5-kernel: $(Q5K_KERNEL_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q5_k_matmul.o
	python3 scripts/audit_isa.py --no-avx $(Q5K_KERNEL_TEST)
	python3 scripts/test_q5_k_q8_k_assembly.py --bin $(Q5K_KERNEL_TEST)

test-q5-matvec: $(Q5K_KERNEL_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q5_k_matmul.o
	python3 scripts/audit_isa.py --no-avx $(Q5K_KERNEL_TEST)
	python3 scripts/test_q5_k_q8_k_matvec.py --bin $(Q5K_KERNEL_TEST)

test-q8-k-quantizer: $(Q5K_KERNEL_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q5_k_matmul.o
	python3 scripts/audit_isa.py --no-avx $(Q5K_KERNEL_TEST)
	python3 scripts/test_q8_k_quantize_assembly.py --bin $(Q5K_KERNEL_TEST)

$(BUILD)/q6_k_matmul.o: shared/q6_k_matmul.asm | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

$(Q6K_KERNEL_TEST): 01-qwen3-inference/test_q6_k_q8_k.c $(BUILD)/q6_k_matmul.o $(BUILD)/math_scalar.o scripts/reference/q6_k_projection_oracle.c
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-q6-kernel: $(Q6K_KERNEL_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/q6_k_matmul.o
	python3 scripts/audit_isa.py --no-avx $(Q6K_KERNEL_TEST)
	python3 scripts/test_q6_k_q8_k_assembly.py --bin $(Q6K_KERNEL_TEST)

$(Q6K_RUNTIME_TEST): 01-qwen3-inference/test_q6_k_runtime.c shared/inkling_q6_k_runtime.c shared/inkling_q6_k_runtime.h $(BUILD)/q6_k_matmul.o $(BUILD)/math_scalar.o scripts/reference/q6_k_projection_oracle.c
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -o $@

test-q6-runtime: $(Q6K_RUNTIME_TEST)
	python3 scripts/audit_isa.py --no-avx $(Q6K_RUNTIME_TEST)
	$(Q6K_RUNTIME_TEST) --invalid

$(BUILD)/iq4_nl_matmul.o: shared/iq4_nl_matmul.asm | $(BUILD)
	$(NASM) -f elf64 -Ishared/ $< -o $@

.PHONY: p1-439-bench-runner
p1-439-bench-runner: $(INKLING_MOE_PROJECT_BENCH)
	python3 scripts/audit_isa.py --no-avx $(INKLING_MOE_PROJECT_BENCH)

$(IQ4NL_RUNTIME_TEST): 01-qwen3-inference/test_iq4_nl_runtime.c shared/inkling_iq4_nl_runtime.c shared/inkling_iq4_nl_runtime.h $(BUILD)/iq4_nl_matmul.o $(BUILD)/math_scalar.o scripts/reference/iq4_nl_q8_0_oracle.c
	$(CC) -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-tree-vectorize -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c $^ -lm -o $@

test-iq4-nl-runtime: $(IQ4NL_RUNTIME_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/iq4_nl_matmul.o
	python3 scripts/audit_isa.py --no-avx $(IQ4NL_RUNTIME_TEST)
	$(IQ4NL_RUNTIME_TEST) --invalid
	python3 scripts/test_iq4_nl_q8_0_quantizer.py
	python3 scripts/test_iq4_nl_q8_0_assembly.py --bin $(IQ4NL_RUNTIME_TEST)

$(SAFE_Q4_TEST): 01-qwen3-inference/test_q4_0.c $(BUILD)/math_scalar.o
	$(CC) -DSAFE_Q4 -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -o $@

test-safe-q4-kernel: $(SAFE_Q4_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/math_scalar.o
	python3 scripts/audit_isa.py --no-avx $(SAFE_Q4_TEST)
	python3 scripts/test_q4_0_kernel.py --bin $(SAFE_Q4_TEST) --label scalar-safe

$(BUILD)/threads_q4_test.o: shared/threads.asm | $(BUILD)
	$(NASM) -f elf64 -DFAST_Q8=0 -Ishared/ $< -o $@

$(BUILD)/safe/threads_q4_test.o: shared/threads.asm | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -DFAST_Q8=0 -Ishared/ $< -o $@

$(TP_Q4_TEST): 01-qwen3-inference/test_tp_q4_0.c $(BUILD)/cpu_features.o $(BUILD)/syscalls.o $(BUILD)/matmul.o $(BUILD)/threads_q4_test.o $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-fma -mno-f16c $^ -o $@

test-tp-q4: $(TP_Q4_TEST)
	python3 scripts/test_q4_0_kernel.py --bin $(TP_Q4_TEST) --threads 1
	python3 scripts/test_q4_0_kernel.py --bin $(TP_Q4_TEST) --threads 3

$(SAFE_TP_Q4_TEST): 01-qwen3-inference/test_tp_q4_0.c $(BUILD)/safe/cpu_features.o $(BUILD)/syscalls.o $(BUILD)/safe/threads_q4_test.o $(BUILD)/math_scalar.o
	$(CC) -DSAFE_TP_Q4 -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -o $@

test-safe-tp-q4: $(SAFE_TP_Q4_TEST)
	python3 scripts/audit_isa.py --no-avx $(SAFE_TP_Q4_TEST)
	python3 scripts/test_q4_0_kernel.py --bin $(SAFE_TP_Q4_TEST) --label scalar-safe-threadpool --threads 1
	python3 scripts/test_q4_0_kernel.py --bin $(SAFE_TP_Q4_TEST) --label scalar-safe-threadpool --threads 3

$(TENSOR_METADATA_TEST): 01-qwen3-inference/test_tensor_metadata.c $(BUILD)/tensor_metadata.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-fma -mno-f16c $^ -o $@

test-tensor-metadata: $(TENSOR_METADATA_TEST)
	$(TENSOR_METADATA_TEST)

$(Q4_DEQUANT_TEST): 01-qwen3-inference/test_q4_0_dequant.c $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -o $@

test-q4-dequant: $(Q4_DEQUANT_TEST)
	python3 scripts/audit_isa.py --no-avx $(Q4_DEQUANT_TEST)
	python3 scripts/test_q4_0_dequant.py --bin $(Q4_DEQUANT_TEST)

test-inference-q4: $(TARGET) $(SAFE_TARGET) $(Q4_DEQUANT_TEST)
	python3 scripts/test_q4_export_vectorized.py
	python3 scripts/audit_isa.py --no-avx $(SAFE_TARGET)
	ASM_BIN=$(TARGET) python3 scripts/test_asmbin_export_metadata.py
	ASM_BIN=$(SAFE_TARGET) python3 scripts/test_asmbin_export_metadata.py
	python3 scripts/audit_isa.py --no-avx $(Q4_DEQUANT_TEST)
	python3 scripts/test_q4_0_dequant.py --bin $(Q4_DEQUANT_TEST)

$(BUILD)/math_scalar.o: shared/math_scalar.asm | $(BUILD)
	$(NASM) -f elf64 $< -o $@

$(BUILD)/test_safe_math_shim.o: 01-qwen3-inference/test_safe_math_shim.asm | $(BUILD)
	$(NASM) -f elf64 $< -o $@

$(SAFE_MATH_TEST): 01-qwen3-inference/test_safe_math.c $(BUILD)/math_scalar.o $(BUILD)/test_safe_math_shim.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -lm -o $@

$(SAFE_SAMPLER_COMPARE): 01-qwen3-inference/test_safe_sampler_compare.c $(BUILD)/math_scalar.o $(BUILD)/math.o $(BUILD)/matmul.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -lm -o $@

test-safe-math: $(SAFE_MATH_TEST) $(SAFE_SAMPLER_COMPARE)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/math_scalar.o
	python3 scripts/audit_isa.py --no-avx $(SAFE_MATH_TEST)
	$(SAFE_MATH_TEST)
	$(SAFE_SAMPLER_COMPARE)

$(SAFE_Q8_TEST): 01-qwen3-inference/test_safe_q8.c $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $^ -lm -o $@

test-safe-q8: $(SAFE_Q8_TEST)
	python3 scripts/audit_isa.py --no-avx $(BUILD)/math_scalar.o
	python3 scripts/audit_isa.py --no-avx $(SAFE_Q8_TEST)
	$(SAFE_Q8_TEST)

$(SAFE_TP_Q8_TEST): 01-qwen3-inference/test_safe_tp_q8.c $(P1_SHARED_OBJS) $(BUILD)/math_scalar.o
	$(CC) -O2 -Wall -Wextra -Werror -march=x86-64 -mno-avx -mno-avx2 -mno-fma -mno-f16c -fno-tree-vectorize $< $(P1_SHARED_OBJS) $(BUILD)/math_scalar.o -lm -o $@

test-safe-tp-q8: $(SAFE_TP_Q8_TEST)
	$(SAFE_TP_Q8_TEST)

$(BUILD)/safe:
	mkdir -p $@

$(BUILD)/safe/cpu_features.o: shared/cpu_features.asm shared/cpu_features.inc | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -Ishared/ $< -o $@

$(BUILD)/safe/threads.o: shared/threads.asm | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -DFAST_Q8=1 -Ishared/ $< -o $@

$(BUILD)/safe/transformer.o: shared/transformer.asm | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -DFAST_Q8=1 -Ishared/ $< -o $@

$(BUILD)/safe/main.o: 01-qwen3-inference/main.asm | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -DFAST_Q8=1 -Ishared/ $< -o $@

$(BUILD)/safe/serve.o: 01-qwen3-inference/serve.asm | $(BUILD)/safe
	$(NASM) -f elf64 -DSAFE_CPU=1 -DFAST_Q8=1 -Ishared/ $< -o $@

$(SAFE_TARGET): $(SAFE_CPU_OBJS)
	$(LD) --gc-sections -s -z noexecstack -z noseparate-code $(SAFE_CPU_OBJS) -o $@

$(SAFE_CPU_GATE_TEST): 01-qwen3-inference/test_cpu_safe_gate.asm $(BUILD)/safe/cpu_features.o $(BUILD)/syscalls.o
	$(NASM) -f elf64 -DSAFE_CPU=1 -Ishared/ 01-qwen3-inference/test_cpu_safe_gate.asm -o $(BUILD)/test_cpu_safe_gate.o
	$(LD) --gc-sections -s -z noexecstack -z noseparate-code $(BUILD)/test_cpu_safe_gate.o $(BUILD)/safe/cpu_features.o $(BUILD)/syscalls.o -o $@

test-safe-dispatch: $(SAFE_CPU_GATE_TEST)
	$(SAFE_CPU_GATE_TEST)

docs-check:
	python3 scripts/check_docs.py
	python3 scripts/test_check_docs.py

.PHONY: make-target-inventory
make-target-inventory:
	python3 scripts/inventory_make_targets.py
	python3 scripts/test_inventory_make_targets.py
	python3 scripts/inventory_make_targets.py --check

.PHONY: validation-manifest
validation-manifest:
	python3 scripts/test_run_validation.py

# P8.6: demonstrate the common runner emitting a schema-valid manifest for a
# representative hardware-free test (cpu-regression). Writes build/validation/.
.PHONY: validation-manifest-demo
validation-manifest-demo:
	mkdir -p build/validation
	python3 scripts/run_validation.py \
		--command "make cpu-regression" \
		--artifact build/ci-logs/cpu-regression.log \
		--limit threads=6 \
		--out build/validation/cpu-regression-manifest.json

.PHONY: test-mmlu-pro-cpu-pilot
test-mmlu-pro-cpu-pilot:
	python3 scripts/test_mmlu_pro_cpu_pilot.py -v
	python3 scripts/test_audit_mmlu_pro_cpu_pilot.py -v

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/cpu_features.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cpu_features.o: $(SHARED_DIR)/cpu_features.inc

$(BUILD)/serve.o: $(P1_DIR)/serve.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_cpu_features.o: $(P1_DIR)/test_cpu_features.asm $(SHARED_DIR)/cpu_features.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_cpu_gate.o: $(P1_DIR)/test_cpu_gate.asm $(SHARED_DIR)/cpu_features.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(CPU_FEATURES_TEST): $(BUILD)/test_cpu_features.o $(BUILD)/cpu_features.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) $^ -o $@

$(CPU_GATE_TEST): $(BUILD)/test_cpu_gate.o $(BUILD)/cpu_features.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) $^ -o $@

$(BUILD)/test_cpu_reject.o: $(P1_DIR)/test_cpu_reject.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(CPU_REJECT_TEST): $(BUILD)/test_cpu_reject.o $(BUILD)/cpu_features.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) $^ -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math_scalar.o: $(SHARED_DIR)/math_scalar.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul.asm $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tensor_metadata.o: $(SHARED_DIR)/tensor_metadata.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

.PHONY: test-runtime-config
test-runtime-config:
	python3 scripts/test_runtime_config.py
	python3 scripts/test_runtime_config_cli.py
	python3 scripts/test_runtime_config_runner.py
	python3 scripts/test_runtime_config_live.py
	python3 scripts/test_runtime_config_expert.py
	python3 scripts/test_runtime_profile_bundle.py

.PHONY: test-first-run-calibration
test-first-run-calibration:
	python3 scripts/test_first_run_calibration.py
	python3 scripts/test_runtime_config_live.py

.PHONY: test-bounded-search
test-bounded-search:
	python3 scripts/test_bounded_search.py
	python3 scripts/test_bounded_search_runner.py
	python3 scripts/test_bounded_cpu_calibration.py
	python3 scripts/test_bounded_gpu_calibration.py
	python3 scripts/test_bounded_search_artifacts.py
	python3 scripts/test_bounded_search_invalidation.py

# P8.3: one deterministic, hardware-free CPU regression target.
# Runs without model downloads, GPU context, SSH or privileged host changes.
# Emits nonzero status on any failure (make stops at the first failing recipe).
# Composes: safe-dispatch gate, quantization kernels/oracles, operator/math
# oracles, CPU feature/gate checks, tensor metadata, bounded-search bounds,
# and documentation checks. Hardware-only targets are deliberately excluded.
.PHONY: cpu-regression
cpu-regression:
	@echo "== cpu-regression: deterministic hardware-free CPU checks =="
	python3 scripts/inventory_make_targets.py --check
	make test-safe-dispatch
	make test-cpu-features
	make test-cpu-gate
	make test-math
	make test-safe-math
	make test-safe-q4-kernel
	make test-safe-tp-q4
	make test-safe-q8
	make test-safe-tp-q8
	make test-q4-dequant
	make test-tensor-metadata
	make test-bounded-search
	make docs-check
	@echo "== cpu-regression: all checks passed =="

.PHONY: test-runtime-profile-safety
test-runtime-profile-safety:
	python3 scripts/test_runtime_profile_safety.py
	python3 scripts/test_runtime_config_runner.py

.PHONY: test-pareto-profiles
test-pareto-profiles:
	python3 scripts/test_pareto_profiles.py

.PHONY: test-automatic-runtime
test-automatic-runtime:
	python3 scripts/test_automatic_runtime.py
	python3 scripts/test_automatic_runtime_evidence.py

.PHONY: test-p5-7b-workload-evidence
test-p5-7b-workload-evidence:
	python3 scripts/test_p5_7b_workload_evidence.py

.PHONY: test-p4-5c-qwen4-cpu-thread-sweep
test-p4-5c-qwen4-cpu-thread-sweep:
	python3 scripts/verify_qwen4_cpu_thread_sweep.py --evidence docs/history/evidence/2026-12-09-p4-5c-qwen4-cpu-thread-sweep

.PHONY: test-p4-5d-qwen4-cpu-representative
test-p4-5d-qwen4-cpu-representative:
	python3 scripts/verify_qwen4_cpu_representative_sweep.py --evidence docs/history/evidence/2026-12-09-p4-5d-qwen4-cpu-representative

clean:
	rm -rf $(BUILD)
