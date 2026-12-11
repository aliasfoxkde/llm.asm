# Configuration

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers configuration options for deploying and operating llm.asm in production environments.

## Configuration Methods

### 1. Command-Line Arguments

```bash
./asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --tokenizer models/tokenizer.json \
  --port 8080 \
  --host 0.0.0.0 \
  --threads 8 \
  --batch-size 4
```

### 2. Environment Variables

```bash
export LLMASM_MODEL=models/qwen3-0.6b.asmbin
export LLMASM_TOKENIZER=models/tokenizer.json
export LLMASM_PORT=8080
export LLMASM_HOST=0.0.0.0
export LLMASM_THREADS=8
export LLMASM_BATCH_SIZE=4
```

### 3. Configuration File

```json
{
  "model": "models/qwen3-0.6b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "port": 8080,
  "host": "0.0.0.0",
  "threads": 8,
  "batch_size": 4,
  "context_length": 2048,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "max_tokens": 512
}
```

```bash
./asm-llm-server --config config.json
```

## Production Configuration

### Server Configuration

```json
{
  "model": "models/qwen3-0.6b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "port": 8080,
  "host": "0.0.0.0",
  "workers": 4,
  "max_requests": 100,
  "timeout": 300,
  "api_key": "your-secret-key"
}
```

### Performance Tuning

```json
{
  "threads": 8,
  "batch_size": 4,
  "context_length": 4096,
  "kv_cache_type": "q8_0",
  "kv_cache_size": 8192,
  "use_gpu": true,
  "gpu_devices": [0, 1]
}
```

### Memory Management

```json
{
  "context_length": 2048,
  "kv_cache_type": "q8_0",
  "kv_cache_size": 4096,
  "expert_cache_size": 8,
  "expert_eviction_policy": "lru"
}
```

## Environment-Specific Configuration

### Development

```json
{
  "model": "models/qwen3-0.6b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "port": 8080,
  "host": "localhost",
  "threads": 4,
  "batch_size": 1,
  "log_level": "debug"
}
```

### Staging

```json
{
  "model": "models/qwen3-1.7b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "port": 8080,
  "host": "0.0.0.0",
  "threads": 8,
  "batch_size": 2,
  "log_level": "info"
}
```

### Production

```json
{
  "model": "models/qwen3-4b.asmbin",
  "tokenizer": "models/tokenizer.json",
  "port": 8080,
  "host": "0.0.0.0",
  "threads": 16,
  "batch_size": 8,
  "workers": 4,
  "max_requests": 1000,
  "log_level": "warn",
  "api_key": "${API_KEY}"
}
```

## Docker Configuration

### Dockerfile

```dockerfile
FROM ubuntu:22.04

# Install dependencies
RUN apt-get update && apt-get install -y \
    nasm \
    build-essential \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Copy application
COPY build/asm-llm /usr/local/bin/
COPY build/asm-llm-server /usr/local/bin/
COPY models/ /models/

# Set environment
ENV LLMASM_MODEL=/models/qwen3-0.6b.asmbin
ENV LLMASM_TOKENIZER=/models/tokenizer.json
ENV LLMASM_PORT=8080

# Expose port
EXPOSE 8080

# Run server
CMD ["asm-llm-server", "--config", "/config.json"]
```

### Docker Compose

```yaml
version: '3.8'

services:
  llm-asm:
    image: llm-asm:0.1.1
    ports:
      - "8080:8080"
    volumes:
      - ./models:/models
      - ./config.json:/config.json
    environment:
      - LLMASM_LOG_LEVEL=info
      - LLMASM_THREADS=8
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

## Kubernetes Configuration

### ConfigMap

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: llm-asm-config
data:
  config.json: |
    {
      "model": "/models/qwen3-0.6b.asmbin",
      "tokenizer": "/models/tokenizer.json",
      "port": 8080,
      "host": "0.0.0.0",
      "threads": 8,
      "batch_size": 4
    }
```

### Secret

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: llm-asm-secrets
type: Opaque
data:
  api-key: <base64-encoded-key>
```

### Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-asm
spec:
  replicas: 3
  selector:
    matchLabels:
      app: llm-asm
  template:
    metadata:
      labels:
        app: llm-asm
    spec:
      containers:
      - name: llm-asm
        image: llm-asm:0.1.1
        ports:
        - containerPort: 8080
        volumeMounts:
        - name: config
          mountPath: /config
        - name: models
          mountPath: /models
        env:
        - name: LLMASM_API_KEY
          valueFrom:
            secretKeyRef:
              name: llm-asm-secrets
              key: api-key
        resources:
          limits:
            memory: "8Gi"
            cpu: "4"
          requests:
            memory: "4Gi"
            cpu: "2"
        livenessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 5
          periodSeconds: 5
      volumes:
      - name: config
        configMap:
          name: llm-asm-config
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
```

## Configuration Validation

### Validate Configuration

```bash
# Validate JSON syntax
python3 -m json.tool config.json

# Validate with schema
python3 scripts/validate_config.py config.json
```

### Test Configuration

```bash
# Test with dry-run
./asm-llm-server --config config.json --dry-run

# Test health endpoint
curl http://localhost:8080/health
```

## Configuration Management

### Version Control

```bash
# Store configuration in version control
git add config.json
git commit -m "config: update production configuration"
```

### Environment Variables

```bash
# Use environment variables for secrets
export LLMASM_API_KEY=$(aws secretsmanager get-secret-value \
  --secret-id llm-asm-api-key \
  --query SecretString \
  --output text)
```

### Configuration Templates

```bash
# Use templates with substitution
envsubst < config.json.template > config.json
```

## Monitoring Configuration

### Logging

```json
{
  "log_level": "info",
  "log_file": "/var/log/llm-asm/server.log",
  "log_format": "json"
}
```

### Metrics

```json
{
  "enable_metrics": true,
  "metrics_port": 9090
}
```

### Health Checks

```json
{
  "health_check_interval": 30,
  "health_check_timeout": 10
}
```

## Troubleshooting

### Configuration Not Applied

```bash
# Check configuration file
cat config.json

# Check environment variables
env | grep LLMASM

# Check command-line arguments
./asm-llm-server --help
```

### Port Already in Use

```bash
# Check port
lsof -i :8080

# Use different port
--port 8081
```

### Permission Denied

```bash
# Check file permissions
ls -l config.json

# Fix permissions
chmod 644 config.json
```

## Resources

- [Deployment](Deployment.md)
- [Monitoring](Monitoring.md)
- [Maintenance](Maintenance.md)
- [Security](Security.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Deployment](Deployment.md)** | **[Next: Monitoring →](Monitoring.md)**
