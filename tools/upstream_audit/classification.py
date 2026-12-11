"""Path classification taxonomy for upstream drift analysis.

Maps repository paths to stable subsystem categories.
"""

# Classification rules: (path_pattern, category)
# Patterns are matched against the full path from repository root.
# More specific patterns should come first.

CLASSIFICATION_RULES = [
    # CPU engine and ISA
    (r"^01-qwen3-inference/.*\.asm$", "cpu_engine"),
    (r"^01-qwen3-inference/.*\.inc$", "cpu_engine"),
    (r"^shared/.*\.asm$", "cpu_engine"),
    (r"^shared/.*\.inc$", "cpu_engine"),
    (r"^01-qwen3-inference/.*avx", "cpu_isa"),
    (r"^01-qwen3-inference/.*sse", "cpu_isa"),
    (r"^01-qwen3-inference/.*ssse3", "cpu_isa"),
    
    # PTX backend
    (r"^01-qwen3-inference/.*\.ptx$", "ptx_kernels"),
    (r"^01-qwen3-inference/gpu\.asm$", "ptx_host"),
    (r"^01-qwen3-inference/cuda_", "ptx_host"),
    (r"^scripts/gen_t2_ptx\.py$", "ptx_kernels"),
    (r"^shared/kernels_t2\.ptx\.inc$", "ptx_kernels"),
    
    # SASS toolchain and kernels (upstream 00-engine)
    (r"^00-engine/.*sass", "sass_toolchain"),
    (r"^00-engine/.*\.cubin$", "sass_kernels"),
    (r"^00-engine/tools/sass-toolchain/", "sass_toolchain"),
    (r"^07-spec-sass/", "sass_toolchain"),
    
    # NVRM/Linux driver
    (r"^00-engine/.*nvrm", "nvrm_linux_driver"),
    (r"^00-engine/.*linux", "nvrm_linux_driver"),
    (r"^00-engine/.*driver", "nvrm_linux_driver"),
    
    # UEFI/bare-metal
    (r"^02-baremetal-os/", "uefi_baremetal"),
    (r"^00-engine/.*uefi", "uefi_baremetal"),
    (r"^00-engine/.*baremetal", "uefi_baremetal"),
    
    # Model/container format
    (r".*\.gguf$", "model_container_format"),
    (r".*\.asmbin$", "model_container_format"),
    (r"^scripts/.*gguf", "model_container_format"),
    (r"^scripts/.*convert", "model_container_format"),
    
    # Quantization
    (r".*quant", "quantization"),
    (r".*q4_", "quantization"),
    (r".*q8_", "quantization"),
    (r".*fp4", "quantization"),
    (r".*fp8", "quantization"),
    
    # Tokenizer
    (r".*tokenizer", "tokenizer"),
    (r".*template", "tokenizer"),
    
    # Server/API
    (r"^scripts/server\.py$", "server_api"),
    (r"^01-qwen3-inference/server", "server_api"),
    (r".*openai", "server_api"),
    
    # Scheduler/cache
    (r".*scheduler", "scheduler_cache"),
    (r".*cache", "scheduler_cache"),
    (r".*kv_", "scheduler_cache"),
    (r".*expert.*resid", "scheduler_cache"),
    
    # Accelerator backend (mobile/NPU)
    (r".*npu", "accelerator_backend"),
    (r".*qnn", "accelerator_backend"),
    (r".*litert", "accelerator_backend"),
    (r".*adreno", "accelerator_backend"),
    
    # Tests
    (r"^tests/", "tests"),
    (r".*_test\.py$", "tests"),
    (r".*test_.*\.py$", "tests"),
    (r"^scripts/test_", "tests"),
    
    # Build/docs
    (r"^Makefile$", "build_docs"),
    (r"^.*\.md$", "build_docs"),
    (r"^docs/", "build_docs"),
    (r"^\.github/", "build_docs"),
    (r"^AGENTS\.md$", "build_docs"),
    
    # Other subsystems (not in scope for this fork)
    (r"^03-minigpt-train/", "other"),
    (r"^04-ring1-kernel-surgeon/", "other"),
    (r"^05-ebpf-jev/", "other"),
]


def classify_path(path: str) -> str:
    """Classify a repository path into a subsystem category.
    
    Args:
        path: Repository-relative path (e.g., "01-qwen3-inference/gpu.asm")
        
    Returns:
        Category string from the classification enum.
        Returns "other" if no rule matches.
    """
    import re
    
    for pattern, category in CLASSIFICATION_RULES:
        if re.match(pattern, path, re.IGNORECASE):
            return category
    
    return "other"


def get_all_categories() -> list[str]:
    """Return all defined categories in deterministic order."""
    return [
        "cpu_engine",
        "cpu_isa",
        "ptx_host",
        "ptx_kernels",
        "sass_toolchain",
        "sass_kernels",
        "nvrm_linux_driver",
        "uefi_baremetal",
        "model_container_format",
        "quantization",
        "tokenizer",
        "server_api",
        "scheduler_cache",
        "accelerator_backend",
        "tests",
        "build_docs",
        "other",
    ]