# Maintenance

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers maintenance procedures for llm.asm deployments.

## Regular Maintenance

### Daily Tasks

- Check health endpoint
- Review logs for errors
- Monitor resource usage
- Verify backup completion

### Weekly Tasks

- Review performance metrics
- Update dependencies
- Clean up old logs
- Test backup restoration

### Monthly Tasks

- Review capacity planning
- Update documentation
- Security audit
- Performance tuning

## Updates

### Update Binary

```bash
# Download new version
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.2/llm.asm-v0.1.2-binaries.tar.gz

# Extract
tar -xzf llm.asm-v0.1.2-binaries.tar.gz

# Verify checksums
sha256sum -c CHECKSUMS.txt

# Stop old server
sudo systemctl stop llm-asm

# Replace binary
sudo cp asm-llm /usr/local/bin/
sudo cp asm-llm-server /usr/local/bin/

# Start new server
sudo systemctl start llm-asm

# Verify
curl http://localhost:8080/health
```

### Update Container

```bash
# Pull new image
docker pull llm-asm:0.1.2

# Stop old container
docker stop llm-asm

# Remove old container
docker rm llm-asm

# Start new container
docker run -d \
  -p 8080:8080 \
  -v $(pwd)/models:/models \
  --name llm-asm \
  llm-asm:0.1.2
```

### Update Kubernetes Deployment

```bash
# Update image
kubectl set image deployment/llm-asm llm-asm=llm-asm:0.1.2

# Check rollout status
kubectl rollout status deployment/llm-asm

# Rollback if needed
kubectl rollout undo deployment/llm-asm
```

## Log Management

### Log Rotation

```bash
# Configure logrotate
sudo cat > /etc/logrotate.d/llm-asm << EOF
/var/log/llm-asm/*.log {
    daily
    rotate 30
    compress
    delaycompress
    notifempty
    create 0644 root root
    sharedscripts
    postrotate
        systemctl reload llm-asm > /dev/null 2>&1 || true
    endscript
}
EOF
```

### Log Cleanup

```bash
# Remove old logs
find /var/log/llm-asm -name "*.log" -mtime +30 -delete

# Compress old logs
find /var/log/llm-asm -name "*.log" -mtime +7 -exec gzip {} \;
```

## Database Maintenance

### Model Cache Cleanup

```bash
# Clear model cache
rm -rf ~/.cache/llm-asm/models/*

# Or use cleanup script
./scripts/cleanup_cache.sh
```

### KV Cache Cleanup

```bash
# Clear KV cache
rm -rf ~/.cache/llm-asm/kv_cache/*

# Or restart server
sudo systemctl restart llm-asm
```

## Performance Tuning

### Memory Optimization

```bash
# Reduce context length
--context-length 1024

# Use quantized KV cache
--kv-cache-type q8_0

# Reduce batch size
--batch-size 2
```

### CPU Optimization

```bash
# Set thread count
--threads 8

# Use CPU affinity
taskset -c 0-7 ./asm-llm-server
```

### GPU Optimization

```bash
# Use multiple GPUs
--gpu-devices 0,1

# Enable GPU acceleration
--use-gpu

# Set GPU memory limit
--gpu-memory-limit 8G
```

## Backup

### Model Backup

```bash
# Backup models
tar -czf models-backup-$(date +%Y%m%d).tar.gz models/

# Upload to S3
aws s3 cp models-backup-$(date +%Y%m%d).tar.gz s3://my-bucket/backups/
```

### Configuration Backup

```bash
# Backup configuration
tar -czf config-backup-$(date +%Y%m%d).tar.gz config.json

# Upload to S3
aws s3 cp config-backup-$(date +%Y%m%d).tar.gz s3://my-bucket/backups/
```

### Automated Backup

```bash
# Create backup script
cat > /usr/local/bin/backup-llm-asm.sh << EOF
#!/bin/bash
DATE=\$(date +%Y%m%d)
tar -czf /backups/models-backup-\$DATE.tar.gz /models
tar -czf /backups/config-backup-\$DATE.tar.gz /config.json
aws s3 sync /backups s3://my-bucket/backups/
EOF

# Make executable
chmod +x /usr/local/bin/backup-llm-asm.sh

# Add to crontab
crontab -e
# Add: 0 2 * * * /usr/local/bin/backup-llm-asm.sh
```

## Monitoring

### Health Checks

```bash
# Check health
curl http://localhost:8080/health

# Check metrics
curl http://localhost:8080/metrics
```

### Resource Monitoring

```bash
# Monitor CPU
top -p $(pgrep asm-llm-server)

# Monitor memory
free -h

# Monitor disk
df -h
```

## Troubleshooting

### Server Won't Start

```bash
# Check logs
journalctl -u llm-asm -n 50

# Check configuration
./asm-llm-server --config config.json --dry-run

# Check permissions
ls -l /usr/local/bin/asm-llm-server
```

### High Memory Usage

```bash
# Check memory usage
curl http://localhost:8080/health?detailed=true | jq .memory_usage

# Reduce context length
--context-length 1024

# Use quantized KV cache
--kv-cache-type q8_0
```

### Slow Performance

```bash
# Check CPU usage
top -p $(pgrep asm-llm-server)

# Check GPU usage
nvidia-smi

# Check logs for errors
tail -f /var/log/llm-asm/error.log
```

## Security Maintenance

### Update Dependencies

```bash
# Update system packages
sudo apt-get update
sudo apt-get upgrade

# Update Python dependencies
pip install --upgrade -r requirements.txt
```

### Security Audit

```bash
# Run security scan
bandit -r .

# Check for vulnerabilities
safety check
```

### Rotate API Keys

```bash
# Generate new API key
openssl rand -hex 32

# Update configuration
export LLMASM_API_KEY=new-secret-key

# Restart server
sudo systemctl restart llm-asm
```

## Disaster Recovery

### Restore from Backup

```bash
# Stop server
sudo systemctl stop llm-asm

# Restore models
tar -xzf models-backup-20261210.tar.gz

# Restore configuration
tar -xzf config-backup-20261210.tar.gz

# Start server
sudo systemctl start llm-asm

# Verify
curl http://localhost:8080/health
```

### Failover

```bash
# Switch to backup server
# Update DNS or load balancer to point to backup server

# Verify backup server
curl http://backup-server:8080/health
```

## Resources

- [Deployment](Deployment.md)
- [Configuration](Configuration.md)
- [Monitoring](Monitoring.md)
- [Security](Security.md)

---

**[← Back to Wiki Home](../Home.md)** | **[← Previous: Monitoring](Monitoring.md)** | **[Next: Security →](Security.md)**
