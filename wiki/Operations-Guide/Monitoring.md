# Monitoring

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers monitoring and observability for llm.asm deployments.

## Health Checks

### Basic Health Check

```bash
# Check server health
curl http://localhost:8080/health
```

Response:
```json
{
  "status": "healthy",
  "uptime": 3600,
  "model_loaded": true,
  "version": "0.1.1"
}
```

### Advanced Health Check

```bash
# Detailed health check
curl http://localhost:8080/health?detailed=true
```

Response:
```json
{
  "status": "healthy",
  "uptime": 3600,
  "model_loaded": true,
  "version": "0.1.1",
  "memory_usage": {
    "total": 8589934592,
    "used": 4294967296,
    "available": 4294967296
  },
  "gpu_status": {
    "available": true,
    "devices": [0, 1],
    "memory_used": 2147483648
  }
}
```

## Metrics

### Prometheus Metrics

```bash
# Fetch metrics
curl http://localhost:8080/metrics
```

Output:
```
# HELP llm_asm_requests_total Total number of requests
# TYPE llm_asm_requests_total counter
llm_asm_requests_total{method="POST",endpoint="/v1/chat/completions"} 1234

# HELP llm_asm_request_duration_seconds Request duration in seconds
# TYPE llm_asm_request_duration_seconds histogram
llm_asm_request_duration_seconds_bucket{le="0.1"} 100
llm_asm_request_duration_seconds_bucket{le="0.5"} 500
llm_asm_request_duration_seconds_bucket{le="1.0"} 800
llm_asm_request_duration_seconds_bucket{le="+Inf"} 1234

# HELP llm_asm_tokens_generated_total Total tokens generated
# TYPE llm_asm_tokens_generated_total counter
llm_asm_tokens_generated_total 45678

# HELP llm_asm_memory_usage_bytes Memory usage in bytes
# TYPE llm_asm_memory_usage_bytes gauge
llm_asm_memory_usage_bytes 4294967296
```

### Grafana Dashboard

```json
{
  "dashboard": {
    "title": "llm.asm Monitoring",
    "panels": [
      {
        "title": "Request Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "rate(llm_asm_requests_total[5m])"
          }
        ]
      },
      {
        "title": "Request Duration",
        "type": "graph",
        "targets": [
          {
            "expr": "histogram_quantile(0.95, llm_asm_request_duration_seconds_bucket)"
          }
        ]
      },
      {
        "title": "Memory Usage",
        "type": "graph",
        "targets": [
          {
            "expr": "llm_asm_memory_usage_bytes"
          }
        ]
      }
    ]
  }
}
```

## Logging

### Log Levels

```bash
# Set log level
export LLMASM_LOG_LEVEL=info  # debug, info, warn, error
```

### Log Format

```json
{
  "timestamp": "2026-12-10T14:30:00Z",
  "level": "info",
  "message": "Request processed",
  "request_id": "abc-123",
  "duration_ms": 150,
  "tokens_generated": 42
}
```

### Log Aggregation

#### ELK Stack

```yaml
# filebeat.yml
filebeat.inputs:
- type: log
  paths:
    - /var/log/llm-asm/*.log
  json.keys_under_root: true
  json.add_error_key: true

output.elasticsearch:
  hosts: ["elasticsearch:9200"]
  index: "llm-asm-%{+yyyy.MM.dd}"
```

#### Loki

```yaml
# promtail-config.yml
server:
  http_listen_port: 9080

positions:
  filename: /tmp/positions.yaml

clients:
  - url: http://loki:3100/loki/api/v1/push

scrape_configs:
  - job_name: llm-asm
    static_configs:
      - targets:
          - localhost
        labels:
          job: llm-asm
          __path__: /var/log/llm-asm/*.log
```

## Alerting

### Prometheus Alerts

```yaml
groups:
  - name: llm-asm
    interval: 30s
    rules:
      - alert: HighErrorRate
        expr: rate(llm_asm_errors_total[5m]) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High error rate"
          description: "Error rate is {{ $value }} errors/second"

      - alert: HighLatency
        expr: histogram_quantile(0.95, llm_asm_request_duration_seconds_bucket) > 1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High latency"
          description: "95th percentile latency is {{ $value }}s"

      - alert: HighMemoryUsage
        expr: llm_asm_memory_usage_bytes / 8589934592 > 0.9
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "High memory usage"
          description: "Memory usage is {{ $value }}% of total"
```

### AlertManager

```yaml
# alertmanager.yml
global:
  resolve_timeout: 5m

route:
  group_by: ['alertname']
  group_wait: 10s
  group_interval: 10s
  repeat_interval: 1h
  receiver: 'web.hook'

receivers:
  - name: 'web.hook'
    webhook_configs:
      - url: 'http://127.0.0.1:5001/'
```

## Distributed Tracing

### OpenTelemetry

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger.thrift import JaegerExporter

# Setup tracer
trace.set_tracer_provider(TracerProvider())
tracer = trace.get_tracer(__name__)

# Setup exporter
jaeger_exporter = JaegerExporter(
    agent_host_name="localhost",
    agent_port=6831,
)
trace.get_tracer_provider().add_span_processor(
    BatchSpanProcessor(jaeger_exporter)
)

# Use tracer
with tracer.start_as_current_span("inference"):
    # Inference code
    pass
```

## Performance Monitoring

### CPU Usage

```bash
# Monitor CPU
top -p $(pgrep asm-llm-server)

# Or use psutil
python3 -c "import psutil; print(psutil.cpu_percent())"
```

### Memory Usage

```bash
# Monitor memory
free -h

# Or use psutil
python3 -c "import psutil; print(psutil.virtual_memory())"
```

### GPU Usage

```bash
# Monitor GPU
nvidia-smi

# Or use pynvml
python3 -c "import pynvml; pynvml.nvmlInit(); print(pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(0)))"
```

## Uptime Monitoring

### Pingdom

```bash
# Configure Pingdom to check health endpoint
# URL: http://your-server:8080/health
# Interval: 1 minute
# Alert: if status != 200
```

### UptimeRobot

```bash
# Configure UptimeRobot
# URL: http://your-server:8080/health
# Interval: 5 minutes
# Alert: if status != 200
```

## Capacity Planning

### Request Rate

```bash
# Calculate requests per second
requests=$(curl -s http://localhost:8080/metrics | grep llm_asm_requests_total | awk '{print $2}')
echo "Requests: $requests"
```

### Token Throughput

```bash
# Calculate tokens per second
tokens=$(curl -s http://localhost:8080/metrics | grep llm_asm_tokens_generated_total | awk '{print $2}')
echo "Tokens: $tokens"
```

### Resource Utilization

```bash
# Check resource usage
curl -s http://localhost:8080/health?detailed=true | jq '.memory_usage, .gpu_status'
```

## Troubleshooting

### High Latency

```bash
# Check request duration
curl -s http://localhost:8080/metrics | grep llm_asm_request_duration_seconds

# Check system load
uptime

# Check GPU utilization
nvidia-smi
```

### High Error Rate

```bash
# Check error logs
tail -f /var/log/llm-asm/error.log

# Check health
curl http://localhost:8080/health
```

### Memory Leaks

```bash
# Monitor memory over time
watch -n 1 'curl -s http://localhost:8080/health?detailed=true | jq .memory_usage'

# Check for memory leaks
valgrind --leak-check=full ./asm-llm-server
```

## Resources

- [Deployment](Deployment.md)
- [Configuration](Configuration.md)
- [Maintenance](Maintenance.md)
- [Security](Security.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Configuration](Configuration.md)** | **[Next: Maintenance →](Maintenance.md)**
