# Deployment

**Version:** 0.1.1 | **Last Updated:** 2026-12-10

## Overview

This guide covers deployment options for llm.asm, including binary distribution, container deployment, and cloud deployment.

## Binary Distribution

### Static Binaries

llm.asm provides statically linked binaries for easy deployment:

```bash
# Download release
wget https://github.com/aliasfoxkde/llm.asm/releases/download/v0.1.1/llm.asm-v0.1.1-binaries.tar.gz

# Extract
tar -xzf llm.asm-v0.1.1-binaries.tar.gz

# Verify checksums
sha256sum -c CHECKSUMS.txt

# Run
./asm-llm --model models/qwen3-0.6b.asmbin
```

### Build from Source

```bash
# Clone repository
git clone https://github.com/aliasfoxkde/llm.asm.git
cd llm.asm

# Build
make all

# Binaries in build/
ls build/asm-llm build/asm-llm-os.elf
```

## Container Deployment

### Docker

#### Build Image

```bash
# Build Docker image
docker build -t llm-asm:0.1.1 .

# Or use Dockerfile.release
docker build -f Dockerfile.release -t llm-asm:0.1.1 .
```

#### Run Container

```bash
# Run inference
docker run -it --rm \
  -v $(pwd)/models:/models \
  llm-asm:0.1.1 \
  ./asm-llm --model /models/qwen3-0.6b.asmbin

# Run server
docker run -d \
  -p 8080:8080 \
  -v $(pwd)/models:/models \
  llm-asm:0.1.1 \
  ./asm-llm-server --model /models/qwen3-0.6b.asmbin --port 8080
```

#### Docker Compose

```yaml
version: '3.8'

services:
  llm-asm:
    image: llm-asm:0.1.1
    ports:
      - "8080:8080"
    volumes:
      - ./models:/models
    command: >
      ./asm-llm-server
      --model /models/qwen3-0.6b.asmbin
      --tokenizer /models/tokenizer.json
      --port 8080
    environment:
      - LLMASM_LOG_LEVEL=info
```

### Kubernetes

#### Deployment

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
        - name: models
          mountPath: /models
        resources:
          limits:
            memory: "8Gi"
            cpu: "4"
          requests:
            memory: "4Gi"
            cpu: "2"
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
```

#### Service

```yaml
apiVersion: v1
kind: Service
metadata:
  name: llm-asm-service
spec:
  selector:
    app: llm-asm
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8080
  type: LoadBalancer
```

## Cloud Deployment

### AWS

#### EC2

```bash
# Launch EC2 instance
aws ec2 run-instances \
  --image-id ami-12345678 \
  --instance-type c5.4xlarge \
  --key-name my-key \
  --security-groups llm-asm-sg \
  --user-data file://user-data.sh
```

#### ECS

```bash
# Create task definition
aws ecs register-task-definition \
  --family llm-asm \
  --container-definitions file://task-definition.json

# Run service
aws ecs create-service \
  --cluster my-cluster \
  --service-name llm-asm \
  --task-definition llm-asm \
  --desired-count 3
```

### GCP

#### Compute Engine

```bash
# Create instance
gcloud compute instances create llm-asm \
  --zone us-central1-a \
  --machine-type n1-standard-8 \
  --image-family ubuntu-2204-lts \
  --image-project ubuntu-os-cloud
```

#### Cloud Run

```bash
# Deploy to Cloud Run
gcloud run deploy llm-asm \
  --image gcr.io/my-project/llm-asm:0.1.1 \
  --platform managed \
  --region us-central1 \
  --memory 8Gi \
  --cpu 4
```

### Azure

#### AKS

```bash
# Create AKS cluster
az aks create \
  --resource-group myResourceGroup \
  --name myAKSCluster \
  --node-count 3

# Deploy
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
```

## GPU Deployment

### NVIDIA GPU Support

```bash
# Install NVIDIA container toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Run with GPU
docker run --gpus all -it --rm llm-asm:0.1.1 \
  ./asm-llm --model /models/qwen3-0.6b.asmbin --use-gpu
```

### Multi-GPU

```bash
# Use multiple GPUs
docker run --gpus all -e NVIDIA_VISIBLE_DEVICES=0,1 \
  -it --rm llm-asm:0.1.1 \
  ./asm-llm --model /models/qwen3-8b.asmbin --gpu-devices 0,1
```

## Monitoring

### Health Checks

```bash
# Check server health
curl http://localhost:8080/health
```

### Metrics

```bash
# Prometheus metrics (if enabled)
curl http://localhost:8080/metrics
```

### Logs

```bash
# View logs
docker logs llm-asm

# Follow logs
docker logs -f llm-asm

# Kubernetes logs
kubectl logs -f deployment/llm-asm
```

## Scaling

### Horizontal Scaling

```bash
# Scale Kubernetes deployment
kubectl scale deployment llm-asm --replicas=5

# Or use HPA
kubectl autoscale deployment llm-asm \
  --cpu-percent=70 \
  --min=3 \
  --max=10
```

### Load Balancing

```yaml
apiVersion: v1
kind: Service
metadata:
  name: llm-asm-service
spec:
  selector:
    app: llm-asm
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8080
  type: LoadBalancer
```

## Security

### API Key Authentication

```bash
# Start server with API key
./asm-llm-server \
  --model models/qwen3-0.6b.asmbin \
  --api-key your-secret-key \
  --port 8080
```

### TLS/SSL

```bash
# Use reverse proxy (nginx)
# See: https://nginx.org/en/docs/http/configuring_https_servers.html
```

### Network Security

```bash
# Use firewall rules
sudo ufw allow 8080/tcp
sudo ufw enable
```

## Backup and Recovery

### Model Backup

```bash
# Backup models
tar -czf models-backup.tar.gz models/

# Restore models
tar -xzf models-backup.tar.gz
```

### Configuration Backup

```bash
# Backup configuration
cp config.json config.json.backup

# Restore configuration
cp config.json.backup config.json
```

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs llm-asm

# Check image
docker images | grep llm-asm

# Check volumes
docker volume ls
```

### Out of Memory

```bash
# Increase memory limit
docker run --memory=16g ...

# Or use smaller model
--model models/qwen3-0.6b.asmbin
```

### GPU Not Detected

```bash
# Check GPU
nvidia-smi

# Check container toolkit
docker run --rm --gpus all nvidia/cuda:11.8-base nvidia-smi
```

## Resources

- [Configuration](Configuration.md)
- [Monitoring](Monitoring.md)
- [Maintenance](Maintenance.md)
- [Security](Security.md)

---

**[← Back to Wiki Home](../Home.md)** | **[Next: Configuration →](Configuration.md)**
