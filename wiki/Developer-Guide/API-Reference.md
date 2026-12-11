# API Reference

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Command-Line Interface

### Main Inference Engine

```bash
./build/asm-llm [OPTIONS]
```

#### Required Options

```bash
--model PATH              # Path to model file (.asmbin)
--tokenizer PATH          # Path to tokenizer file (.json)
```

#### Optional Options

```bash
--prompt TEXT             # Input prompt (single-shot mode)
--interactive             # Interactive mode
--config PATH             # Configuration file (JSON)
```

#### Sampling Options

```bash
--temperature FLOAT       # Sampling temperature (0.0-2.0, default: 0.7)
--top-p FLOAT             # Top-p nucleus sampling (0.0-1.0, default: 0.9)
--top-k INT               # Top-k sampling (default: 40)
--max-tokens INT          # Maximum tokens to generate (default: 512)
--seed INT                # Random seed for reproducibility
```

#### Performance Options

```bash
--threads INT             # Number of CPU threads (default: auto-detect)
--batch-size INT          # Batch size for server mode (default: 1)
--context-length INT      # Maximum context length (default: 2048)
```

#### GPU Options

```bash
--use-gpu                 # Enable GPU acceleration
--gpu-devices LIST        # GPU devices to use (e.g., "0,1")
--use-flash-attention     # Enable flash attention
--kv-cache-type TYPE      # KV cache type (fp16, q8_0, q4_0)
```

#### Server Options

```bash
--server                  # Run in server mode
--port INT                # Server port (default: 8080)
--host ADDRESS            # Server host (default: 0.0.0.0)
--api-key KEY             # API key for authentication
```

### Server Mode

```bash
./build/asm-llm-server [OPTIONS]
```

Same options as main engine, plus:

```bash
--stream                  # Enable streaming responses
--workers INT             # Number of worker processes
--max-requests INT        # Maximum concurrent requests
```

## Python API

### Installation

```bash
pip install llm-asm
```

### Basic Usage

```python
from llm_asm import Model, Config

# Configure model
config = Config(
    model_path="models/qwen3-0.6b.asmbin",
    tokenizer_path="models/tokenizer.json",
    context_length=2048,
    temperature=0.7,
    top_p=0.9,
    top_k=40,
    max_tokens=512
)

# Load model
model = Model(config)

# Generate text
response = model.generate(
    prompt="Hello, how are you?",
    max_tokens=100,
    temperature=0.7
)

print(response.text)
```

### Configuration Class

```python
class Config:
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        context_length: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        max_tokens: int = 512,
        threads: int = None,
        batch_size: int = 1,
        use_gpu: bool = False,
        gpu_devices: List[int] = None,
        kv_cache_type: str = "fp16"
    ):
        """Initialize configuration."""
        pass
```

### Model Class

```python
class Model:
    def __init__(self, config: Config):
        """Initialize model with configuration."""
        pass
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        stream: bool = False
    ) -> Response:
        """Generate text from prompt."""
        pass
    
    def generate_batch(
        self,
        prompts: List[str],
        max_tokens: int = 512,
        **kwargs
    ) -> List[Response]:
        """Generate text for multiple prompts."""
        pass
    
    def tokenize(self, text: str) -> List[int]:
        """Tokenize text."""
        pass
    
    def detokenize(self, tokens: List[int]) -> str:
        """Detokenize tokens."""
        pass
```

### Response Class

```python
class Response:
    def __init__(self, text: str, tokens: List[int], finish_reason: str):
        """Initialize response."""
        self.text = text
        self.tokens = tokens
        self.finish_reason = finish_reason
```

## HTTP API

### Base URL

```
http://localhost:8080
```

### Endpoints

#### POST /v1/chat/completions

Generate chat completion.

**Request:**

```json
{
  "model": "qwen3",
  "messages": [
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 100,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": false
}
```

**Response:**

```json
{
  "id": "chatcmpl-123",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "qwen3",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I assist you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 8,
    "total_tokens": 18
  }
}
```

#### POST /v1/completions

Generate text completion.

**Request:**

```json
{
  "model": "qwen3",
  "prompt": "Once upon a time",
  "max_tokens": 100,
  "temperature": 0.7
}
```

**Response:**

```json
{
  "id": "cmpl-123",
  "object": "text_completion",
  "created": 1234567890,
  "model": "qwen3",
  "choices": [
    {
      "text": " in a faraway land...",
      "index": 0,
      "finish_reason": "stop"
    }
  ]
}
```

#### GET /v1/models

List available models.

**Response:**

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen3",
      "object": "model",
      "created": 1234567890,
      "owned_by": "llm.asm"
    }
  ]
}
```

#### GET /health

Health check endpoint.

**Response:**

```json
{
  "status": "healthy",
  "version": "0.1.1",
  "uptime": 3600
}
```

## Assembly API

### Model Loading

```asm
; Load model from ASMBIN file
model_loader_load:
    ; Parameters:
    ;   rdi = path to model file
    ;   rsi = path to tokenizer file
    ; Returns:
    ;   rax = model handle (0 on error)
```

### Inference

```asm
; Run inference
inference_run:
    ; Parameters:
    ;   rdi = model handle
    ;   rsi = input tokens
    ;   rdx = number of input tokens
    ;   rcx = max tokens to generate
    ; Returns:
    ;   rax = output tokens
```

### Sampling

```asm
; Sample next token
sampler_sample:
    ; Parameters:
    ;   rdi = logits
    ;   rsi = temperature
    ;   rdx = top_p
    ;   rcx = top_k
    ; Returns:
    ;   eax = sampled token ID
```

## Environment Variables

### Model Configuration

```bash
LLMASM_MODEL              # Path to model file
LLMASM_TOKENIZER          # Path to tokenizer file
LLMASM_CONFIG             # Path to configuration file
```

### Performance

```bash
LLMASM_THREADS            # Number of CPU threads
LLMASM_BATCH_SIZE         # Batch size
LLMASM_CONTEXT_LENGTH     # Context length
```

### GPU

```bash
LLMASM_USE_GPU            # Enable GPU (0 or 1)
LLMASM_GPU_DEVICES        # GPU devices (comma-separated)
LLMASM_GPU_MEMORY_FRACTION # GPU memory fraction (0.0-1.0)
CUDA_VISIBLE_DEVICES      # CUDA device visibility
CUDA_LIBDIR               # CUDA library path
```

### Server

```bash
LLMASM_PORT               # Server port
LLMASM_HOST               # Server host
LLMASM_API_KEY            # API key
```

### Logging

```bash
LLMASM_LOG_LEVEL          # Log level (debug, info, warn, error)
LLMASM_LOG_FILE           # Log file path
```

## Error Codes

### Model Errors

- `E_MODEL_NOT_FOUND` (1): Model file not found
- `E_MODEL_INVALID` (2): Invalid model format
- `E_MODEL_CORRUPT` (3): Model file corrupted

### Memory Errors

- `E_OUT_OF_MEMORY` (10): Out of memory
- `E_ALLOCATION_FAILED` (11): Memory allocation failed

### Compute Errors

- `E_INVALID_OPERATION` (20): Invalid operation
- `E_NUMERICAL_ERROR` (21): Numerical error
- `E_INFERENCE_FAILED` (22): Inference failed

### Hardware Errors

- `E_GPU_NOT_AVAILABLE` (30): GPU not available
- `E_CUDA_ERROR` (31): CUDA error
- `E_DRIVER_ERROR` (32): Driver error

## Examples

### Basic Inference

```bash
./build/asm-llm \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --prompt "Hello, how are you?" \
  --max-tokens 100
```

### Server Mode

```bash
./build/asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --port 8080 \
  --api-key your-secret-key
```

### Python API

```python
from llm_asm import Model, Config

config = Config(
    model_path="models/qwen3-0.6b.asmbin",
    tokenizer_path="models/tokenizer.json"
)

model = Model(config)
response = model.generate("Hello, how are you?")
print(response.text)
```

### HTTP API

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "model": "qwen3",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

## References

- [Architecture](Architecture.md)
- [Testing](Testing.md)
- [Contributing](Contributing.md)
- [Code Style](Code-Style.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Architecture](Architecture.md)** | **[Next: Testing →](Testing.md)**
