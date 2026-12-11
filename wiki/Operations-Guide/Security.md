# Security

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers security best practices for deploying and operating llm.asm.

## Authentication

### API Key Authentication

```bash
# Start server with API key
./asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --api-key your-secret-key \
  --port 8080
```

### Client Authentication

```bash
# Use API key in requests
curl -H "Authorization: Bearer your-secret-key" \
  http://localhost:8080/v1/chat/completions \
  -d '{"model": "qwen3", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Environment Variables

```bash
# Use environment variable for API key
export LLMASM_API_KEY=your-secret-key
./asm-llm-server --api-key $LLMASM_API_KEY
```

## TLS/SSL

### Using Reverse Proxy (nginx)

```nginx
server {
    listen 443 ssl http2;
    server_name llm-asm.example.com;

    ssl_certificate /etc/ssl/certs/llm-asm.crt;
    ssl_certificate_key /etc/ssl/private/llm-asm.key;

    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    location / {
        proxy_pass http://localhost:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Using Caddy

```caddyfile
llm-asm.example.com {
    reverse_proxy localhost:8080
}
```

## Network Security

### Firewall Configuration

```bash
# Allow only necessary ports
sudo ufw allow 22/tcp   # SSH
sudo ufw allow 80/tcp   # HTTP
sudo ufw allow 443/tcp  # HTTPS
sudo ufw enable
```

### Docker Network Isolation

```bash
# Create isolated network
docker network create llm-asm-network

# Run container in isolated network
docker run -d \
  --network llm-asm-network \
  -p 8080:8080 \
  llm-asm:0.1.1
```

### Kubernetes Network Policies

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: llm-asm-network-policy
spec:
  podSelector:
    matchLabels:
      app: llm-asm
  policyTypes:
  - Ingress
  ingress:
  - from:
    - podSelector:
        matchLabels:
          app: frontend
    ports:
    - protocol: TCP
      port: 8080
```

## Input Validation

### Request Validation

```python
# Validate request size
MAX_REQUEST_SIZE = 10 * 1024 * 1024  # 10MB

def validate_request(request):
    if len(request) > MAX_REQUEST_SIZE:
        raise ValueError("Request too large")

    # Validate JSON schema
    schema = {
        "type": "object",
        "required": ["model", "messages"],
        "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array"},
            "temperature": {"type": "number", "minimum": 0, "maximum": 2},
            "max_tokens": {"type": "integer", "minimum": 1, "maximum": 4096}
        }
    }

    jsonschema.validate(request, schema)
```

### Rate Limiting

```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["100 per hour", "20 per minute"]
)

@app.route("/v1/chat/completions", methods=["POST"])
@limiter.limit("10 per minute")
def chat_completions():
    # Handle request
    pass
```

## Secrets Management

### Using Environment Variables

```bash
# Store secrets in environment variables
export LLMASM_API_KEY=your-secret-key
export LLMASM_DB_PASSWORD=your-db-password
```

### Using Secret Managers

#### AWS Secrets Manager

```bash
# Store secret
aws secretsmanager create-secret \
  --name llm-asm-api-key \
  --secret-string "your-secret-key"

# Retrieve secret
aws secretsmanager get-secret-value \
  --secret-id llm-asm-api-key \
  --query SecretString \
  --output text
```

#### HashiCorp Vault

```bash
# Store secret
vault kv put secret/llm-asm api-key=your-secret-key

# Retrieve secret
vault kv get secret/llm-asm
```

### Kubernetes Secrets

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: llm-asm-secrets
type: Opaque
data:
  api-key: <base64-encoded-key>
  db-password: <base64-encoded-password>
```

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-asm
spec:
  template:
    spec:
      containers:
      - name: llm-asm
        env:
        - name: LLMASM_API_KEY
          valueFrom:
            secretKeyRef:
              name: llm-asm-secrets
              key: api-key
```

## Security Scanning

### Dependency Scanning

```bash
# Check for vulnerabilities
safety check

# Or use pip-audit
pip-audit
```

### Code Scanning

```bash
# Run static analysis
bandit -r .

# Or use semgrep
semgrep --config=auto .
```

### Container Scanning

```bash
# Scan Docker image
docker scan llm-asm:0.1.1

# Or use trivy
trivy image llm-asm:0.1.1
```

## Audit Logging

### Enable Audit Logging

```bash
# Start server with audit logging
./asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --audit-log /var/log/llm-asm/audit.log \
  --port 8080
```

### Audit Log Format

```json
{
  "timestamp": "2026-12-10T14:30:00Z",
  "event": "request",
  "client_ip": "192.168.1.100",
  "user_agent": "curl/7.68.0",
  "endpoint": "/v1/chat/completions",
  "status": 200,
  "duration_ms": 150
}
```

## Security Best Practices

### 1. Always Use HTTPS in Production

```bash
# Use reverse proxy with TLS
nginx + TLS
```

### 2. Rotate API Keys Regularly

```bash
# Generate new key
openssl rand -hex 32

# Update configuration
export LLMASM_API_KEY=new-secret-key
```

### 3. Limit Network Access

```bash
# Use firewall rules
sudo ufw allow from 192.168.1.0/24 to any port 8080
```

### 4. Keep Dependencies Updated

```bash
# Update dependencies
pip install --upgrade -r requirements.txt
```

### 5. Monitor for Suspicious Activity

```bash
# Review audit logs
tail -f /var/log/llm-asm/audit.log

# Set up alerts
# See: Monitoring.md
```

## Incident Response

### Security Incident Checklist

1. **Identify** the incident
2. **Contain** the incident
3. **Eradicate** the threat
4. **Recover** from the incident
5. **Document** the incident
6. **Learn** from the incident

### Incident Response Plan

```bash
# 1. Stop server
sudo systemctl stop llm-asm

# 2. Preserve evidence
cp -r /var/log/llm-asm /var/log/llm-asm-incident-$(date +%Y%m%d)

# 3. Review logs
grep "suspicious" /var/log/llm-asm/audit.log

# 4. Rotate secrets
export LLMASM_API_KEY=new-secret-key

# 5. Update and restart
sudo systemctl start llm-asm
```

## Compliance

### GDPR Compliance

- Implement data retention policies
- Provide data export functionality
- Implement right to deletion
- Document data processing activities

### SOC 2 Compliance

- Implement access controls
- Enable audit logging
- Implement change management
- Document security policies

## Resources

- [Deployment](Deployment.md)
- [Configuration](Configuration.md)
- [Monitoring](Monitoring.md)
- [Maintenance](Maintenance.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Maintenance](Maintenance.md)**
