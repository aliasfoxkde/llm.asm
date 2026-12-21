# P0-03: Inventory all current model formats and converters

**Completed:** 2026-12-21
**Task:** P0-03 from Phase P0 (Source, hardware, model and baseline inventory)
**Prerequisite:** P0-01

## Objective

Inventory all current model formats and converters to create a supported/unsupported format table.

## Supported formats

### GGUF (GPT-Generated Unified Format)

**Status:** Supported
**Converters:** Multiple scripts in `scripts/`
**Quantization types:** IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q8_0, and others

**Converter scripts:**
- `scripts/gguf_iq1_s.py`: IQ1_S quantization
- `scripts/gguf_iq2_s.py`: IQ2_S quantization
- `scripts/gguf_iq2_xs.py`: IQ2_XS quantization
- `scripts/gguf_iq2_xxs.py`: IQ2_XXS quantization
- `scripts/gguf_iq3_s.py`: IQ3_S quantization
- `scripts/gguf_iq3_xxs.py`: IQ3_XXS quantization
- `scripts/gguf_iq4_nl.py`: IQ4_NL quantization
- `scripts/gguf_iq4_xs.py`: IQ4_XS quantization
- `scripts/gguf_q2_to_asmbin.py`: GGUF Q2 to assembly binary conversion
- `scripts/check_gguf_crosscheck.py`: GGUF cross-check validation
- `scripts/check_gguf_q8_layout.py`: GGUF Q8 layout validation

**Validation scripts:**
- `scripts/check_gguf_crosscheck.py`: Cross-check GGUF format
- `scripts/check_gguf_q8_layout.py`: Validate Q8 layout

### Safetensors

**Status:** Supported (via GGUF conversion)
**Converters:** External tools (HuggingFace transformers, etc.)
**Notes:** Safetensors models must be converted to GGUF format for llm.asm inference

### Assembly binary (asmbin)

**Status:** Supported
**Converters:** `scripts/gguf_q2_to_asmbin.py`
**Notes:** Native assembly binary format for direct execution

## Unsupported formats

### PyTorch (.pt, .pth)

**Status:** Unsupported
**Notes:** Must be converted to GGUF or Safetensors first

### TensorFlow/Keras (.h5, .pb)

**Status:** Unsupported
**Notes:** Must be converted to GGUF or Safetensors first

### ONNX (.onnx)

**Status:** Unsupported
**Notes:** Must be converted to GGUF or Safetensors first

### TensorRT (.engine, .plan)

**Status:** Unsupported
**Notes:** Must be converted to GGUF or Safetensors first

### LiteRT (.litertlm)

**Status:** Unsupported
**Notes:** Different runtime and model format; see LT-01 for integration model

## Format conversion pipeline

```
Original model (PyTorch/TensorFlow/etc.)
  ↓
HuggingFace transformers / external converter
  ↓
Safetensors
  ↓
scripts/gguf_*.py
  ↓
GGUF (with quantization)
  ↓
scripts/gguf_q2_to_asmbin.py (optional)
  ↓
Assembly binary (asmbin)
```

## Evidence

- Converter scripts: `scripts/gguf_*.py` (10+ scripts)
- Validation scripts: `scripts/check_gguf_*.py` (2 scripts)
- Assembly binary converter: `scripts/gguf_q2_to_asmbin.py`
- Model formats: GGUF, Safetensors, assembly binary

## Limitations

- **No quantization kernel mapping:** This task inventories formats, not quantization kernel dispatch
- **No test coverage mapping:** This task inventories formats, not test coverage
- **No hardware requirements mapping:** This task inventories formats, not hardware requirements

## Next task

P0-04: Inventory current tensor quant types and kernel dispatch (requires P0-03)
