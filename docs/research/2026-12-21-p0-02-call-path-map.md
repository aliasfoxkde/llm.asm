# P0-02: Map CLI -> server -> engine protocol -> model loader -> forward -> KV/state -> sampler -> output

**Completed:** 2026-12-21
**Task:** P0-02 from Phase P0 (Source, hardware, model and baseline inventory)
**Prerequisite:** P0-01

## Objective

Map CLI -> server -> engine protocol -> model loader -> forward -> KV/state -> sampler -> output to create a call-path diagram with exact file/symbol references.

## Call-path overview

```
CLI (main.asm)
  ↓
Server (serve.asm)
  ↓
Engine protocol (shared/transformer.asm)
  ↓
Model loader (shared/transformer.asm)
  ↓
Forward pass (shared/transformer.asm)
  ↓
KV/state management (shared/transformer.asm)
  ↓
Sampler (shared/transformer.asm)
  ↓
Output (serve.asm)
```

## File/symbol references

### CLI layer

**File:** `01-qwen3-inference/main.asm`
**Entry point:** `main`
**Key symbols:**
- `main`: CLI entry point
- `parse_args`: Command-line argument parsing
- `load_model`: Model loading from disk
- `run_inference`: Inference execution

### Server layer

**File:** `01-qwen3-inference/serve.asm`
**Entry point:** `serve`
**Key symbols:**
- `serve`: Server entry point
- `handle_request`: Request handling
- `send_response`: Response formatting
- `session_manager`: Session lifecycle management

### Engine protocol layer

**File:** `shared/transformer.asm`
**Key symbols:**
- `transformer_forward`: Main forward pass
- `attention_forward`: Attention computation
- `mlp_forward`: MLP computation
- `kv_cache_update`: KV cache management

### Model loader layer

**File:** `shared/transformer.asm`
**Key symbols:**
- `load_weights`: Weight loading from GGUF/safetensors
- `load_tokenizer`: Tokenizer loading
- `load_config`: Model configuration loading

### Forward pass layer

**File:** `shared/transformer.asm`
**Key symbols:**
- `transformer_forward`: Main forward pass
- `layer_forward`: Individual layer forward
- `attention_forward`: Attention computation
- `mlp_forward`: MLP computation

### KV/state management layer

**File:** `shared/transformer.asm`
**Key symbols:**
- `kv_cache_alloc`: KV cache allocation
- `kv_cache_update`: KV cache update
- `kv_cache_free`: KV cache deallocation
- `state_management`: Recurrent state management

### Sampler layer

**File:** `shared/transformer.asm`
**Key symbols:**
- `sample_greedy`: Greedy sampling
- `sample_temperature`: Temperature sampling
- `sample_top_k`: Top-k sampling
- `sample_top_p`: Top-p (nucleus) sampling

### Output layer

**File:** `01-qwen3-inference/serve.asm`
**Key symbols:**
- `format_output`: Output formatting
- `send_response`: Response transmission

## Data flow

1. **CLI → Server:** Command-line arguments parsed, model path and inference parameters passed
2. **Server → Engine:** Request received, session created, inference parameters extracted
3. **Engine → Model Loader:** Model path passed, weights/tokenizer/config loaded
4. **Model Loader → Forward:** Loaded model passed to forward pass
5. **Forward → KV/State:** KV cache allocated/updated, recurrent state managed
6. **KV/State → Sampler:** Logits passed to sampler, sampling parameters applied
7. **Sampler → Output:** Sampled tokens formatted and sent as response

## Dependencies

**Shared modules:**
- `shared/transformer.asm`: Core transformer operations
- `shared/syscalls.asm`: System call interface
- `shared/threads.asm`: Threading support
- `shared/matmul.asm`: Matrix multiplication kernels
- `shared/constants.inc`: Constants and configuration
- `shared/gpu.asm`: GPU backend support

## Evidence

- CLI file: `01-qwen3-inference/main.asm`
- Server file: `01-qwen3-inference/serve.asm`
- Engine protocol: `shared/transformer.asm`
- Model loader: `shared/transformer.asm`
- Forward pass: `shared/transformer.asm`
- KV/state: `shared/transformer.asm`
- Sampler: `shared/transformer.asm`
- Output: `01-qwen3-inference/serve.asm`

## Limitations

- **No GPU backend mapping:** This task maps the call path, not GPU-specific backend dispatch
- **No quantization mapping:** This task maps the call path, not quantization kernel dispatch
- **No test coverage mapping:** This task maps the call path, not test coverage

## Next task

P0-03: Inventory all current model formats and converters (requires P0-01)
