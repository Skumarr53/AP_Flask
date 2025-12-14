# High-End AI Research & LLM Inference System Setup Guide

**Target User Profile:** Advanced ML Engineer (9+ years), Arch Linux power user, Python-focused, GPU-heavy workloads, production + local development

**Hardware Configuration:**
- 256GB SSD: OS and applications (isolated for easy OS switching)
- 2TB SSD: Data, models, datasets, and project files
- High-end GPU(s) for AI inference
- Multi-GPU expansion capability

---

## 1. Linux Distribution Recommendation

### **Primary Recommendation: Arch Linux** ⭐

**Why Arch Linux for Your Use Case:**

1. **Cutting-Edge Packages**: Latest kernel, CUDA drivers, and AI libraries without waiting for distro releases
2. **Minimal Overhead**: No unnecessary services, maximum performance for GPU workloads
3. **AUR (Arch User Repository)**: Access to bleeding-edge AI tools, CUDA packages, and experimental software
4. **Full Control**: Perfect for kernel tuning, GPU driver optimization, and system-level performance tweaks
5. **Rolling Release**: Continuous updates keep you on the latest AI frameworks and GPU drivers
6. **Community-Driven**: Strong ML/AI community support, especially for NVIDIA GPUs

**Installation Strategy:**
- Install Arch on the **256GB SSD** (`/dev/nvme0n1` or similar)
- Mount the **2TB SSD** at `/data` or `/home/data` for models and datasets
- Use separate partitions: `/` (root), `/home` (if desired), `/data` (2TB drive)

### **Alternative Considerations:**

#### **NixOS** (Strong Alternative)
**Pros:**
- **Reproducible builds**: Declarative system configuration, perfect for ML reproducibility
- **Isolated environments**: No dependency conflicts, ideal for multiple Python/ML projects
- **Rollback capability**: Instant system rollbacks if updates break things
- **Multi-user friendly**: Excellent for freelance work with client-specific environments

**Cons:**
- Steeper learning curve (Nix language)
- Less mainstream GPU driver support (though functional)
- Smaller community for AI-specific issues

**Verdict:** Consider if you value reproducibility and isolation over raw performance and simplicity.

#### **Fedora Silverblue** (Immutable Option)
**Pros:**
- Immutable root filesystem (atomic updates)
- Flatpak + Toolbox for development
- Good NVIDIA support
- Modern kernel and packages

**Cons:**
- Less flexible for low-level tuning
- Overhead from immutable layer system
- Not ideal for kernel-level GPU optimizations

**Verdict:** Not recommended for your use case - too restrictive for power user needs.

#### **Ubuntu 24.04 LTS** (Stability Option)
**Pros:**
- Best NVIDIA driver support (official repositories)
- Largest ML/AI community
- Excellent Docker/Podman support
- Long-term support (5 years)

**Cons:**
- Older packages (even on 24.04)
- More bloat than Arch
- Less cutting-edge

**Verdict:** Only if you prioritize stability over cutting-edge features.

### **Final Recommendation: Arch Linux**

Given your experience level, preference for cutting-edge tech, and need for performance optimization, **Arch Linux is the clear winner**. The AUR provides access to the latest AI tools, and you'll have full control over kernel parameters and GPU drivers.

---

## 2. AI/ML Software Stack

### **2.1 Python Environment Management**

#### **Primary: uv + pyenv** (Modern, Fast)

**uv** (by Astral, makers of Ruff):
- **10-100x faster** than pip/conda
- Drop-in replacement for pip, pip-tools, virtualenv, and more
- Written in Rust, extremely fast dependency resolution
- Perfect for production workloads

**Installation:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**pyenv** (for Python version management):
- Manage multiple Python versions (3.11, 3.12, 3.13)
- Isolated per-project Python versions
- Essential for testing across Python versions

**Alternative: conda/mamba** (if you need binary packages)
- Use only if you need pre-compiled scientific packages
- mamba is faster than conda, but uv is faster than both
- Consider for packages with complex C/C++ dependencies

**Recommendation:** Use **uv** as primary, keep **mamba** as backup for problematic packages.

### **2.2 LLM Inference Stack**

#### **For Beginners (Your Current State):**

**Phase 1: Start with GGUF + llama.cpp**
- **GGUF format**: Quantized models (4-bit, 5-bit, 8-bit) for efficient inference
- **llama.cpp**: C++ implementation, fastest CPU/GPU inference
- **llama-cpp-python**: Python bindings for llama.cpp
- **Benefits**: Low memory usage, fast inference, easy to use

**Installation:**
```bash
# Install llama-cpp-python with CUDA support
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

**Phase 2: Graduate to Full Precision (fp16/bf16)**
- **vLLM**: Industry-standard for production LLM serving
- **Text Generation Inference (TGI)**: Hugging Face's production server
- **Transformers + Flash Attention**: For experimentation

**Installation:**
```bash
# vLLM (best for production)
uv pip install vllm

# TGI (alternative production server)
# Install via Docker or build from source
```

#### **Recommended Inference Engines:**

1. **vLLM** ⭐ (Production)
   - **Best for**: Production REST APIs, high throughput
   - **Features**: PagedAttention, continuous batching, tensor parallelism (multi-GPU)
   - **Performance**: 2-10x faster than transformers
   - **API**: OpenAI-compatible REST API

2. **llama.cpp** (Development/Experimentation)
   - **Best for**: Local testing, quantized models, CPU fallback
   - **Features**: GGUF support, Metal/CUDA/OpenCL backends
   - **Performance**: Fastest for quantized inference

3. **Transformers + Flash Attention** (Research)
   - **Best for**: Experimentation, fine-tuning, research
   - **Features**: Full model access, easy modifications
   - **Performance**: Slower but most flexible

**Recommendation:** Start with **llama.cpp + GGUF** for learning, then move to **vLLM** for production.

### **2.3 Model Management**

**Hugging Face Hub**:
```bash
uv pip install huggingface-hub
```

**Model Download Script** (save to `~/bin/download_model`):
```bash
#!/bin/bash
# Download models to /data/models/
huggingface-cli download $1 --local-dir /data/models/$1
```

**Recommended Model Formats:**
- **GGUF**: For llama.cpp (quantized, efficient)
- **Safetensors**: For transformers/vLLM (full precision)
- **Avoid**: Pickle files (security risk)

### **2.4 API Framework: FastAPI + LangGraph**

#### **FastAPI Setup:**
```bash
uv pip install fastapi uvicorn[standard] pydantic pydantic-settings
```

**Production-Ready FastAPI Template:**
```python
# app/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load models
    yield
    # Shutdown: Cleanup

app = FastAPI(
    title="LLM Inference API",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "healthy"}
```

#### **LangGraph Integration:**
```bash
uv pip install langgraph langchain langchain-community
```

**LangGraph Benefits:**
- Stateful agent workflows
- Built-in streaming support
- Tool calling and function execution
- Perfect for complex AI applications

**Example LangGraph + FastAPI:**
```python
from langgraph.graph import StateGraph, END
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

# Define your LangGraph workflow
workflow = StateGraph(...)

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        async for chunk in workflow.astream(...):
            yield f"data: {chunk}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")
```

### **2.5 Additional AI Libraries**

**Core Stack:**
```bash
uv pip install \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 \
    transformers accelerate \
    sentencepiece protobuf \
    numpy pandas scipy scikit-learn \
    jupyter ipython \
    httpx aiohttp \
    python-dotenv
```

**Monitoring & Observability:**
```bash
uv pip install prometheus-client \
    opentelemetry-api opentelemetry-sdk \
    wandb  # or mlflow for experiment tracking
```

**MCP (Model Context Protocol) Tools:**
```bash
# MCP server framework
uv pip install mcp

# Example MCP servers
# Install from: https://github.com/modelcontextprotocol/servers
```

---

## 3. System-Level Tools & Workflows

### **3.1 Containerization: Docker + Podman**

#### **Docker** (Primary)
- Industry standard, best ecosystem support
- Excellent for production deployments
- GPU support via `nvidia-container-toolkit`

**Installation:**
```bash
# Install Docker
sudo pacman -S docker docker-compose

# Install NVIDIA Container Toolkit
sudo pacman -S nvidia-container-toolkit

# Configure Docker for NVIDIA
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
```

**Docker Compose for LLM Services:**
```yaml
# docker-compose.yml
version: '3.8'
services:
  vllm:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=0
    ports:
      - "8000:8000"
    volumes:
      - /data/models:/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

#### **Podman** (Alternative - Rootless)
- Rootless containers (more secure)
- Docker-compatible CLI
- Better for multi-user systems

**Installation:**
```bash
sudo pacman -S podman podman-compose
```

**Recommendation:** Use **Docker** for now (better ecosystem), consider **Podman** for production multi-user scenarios.

### **3.2 GPU Drivers & CUDA**

#### **NVIDIA Drivers (Arch Linux):**

**Option 1: nvidia-dkms** (Recommended)
```bash
sudo pacman -S nvidia-dkms nvidia-utils nvidia-settings
```

**Option 2: nvidia** (Pre-built, faster install)
```bash
sudo pacman -S nvidia nvidia-utils nvidia-settings
```

**CUDA Toolkit:**
```bash
# Install CUDA from AUR (latest version)
yay -S cuda cudnn

# Or use conda/mamba for CUDA (isolated)
mamba install cudatoolkit cudnn -c conda-forge
```

**Verify Installation:**
```bash
nvidia-smi
nvcc --version
```

#### **GPU Monitoring:**
```bash
# Install GPU monitoring tools
sudo pacman -S nvidia-utils nvidia-settings

# Real-time monitoring
watch -n 1 nvidia-smi

# Or use gpustat (Python)
uv pip install gpustat
gpustat -i 1
```

### **3.3 Kernel Tuning for AI Workloads**

**Edit `/etc/sysctl.d/99-ai-tuning.conf`:**
```conf
# Increase shared memory for large models
kernel.shmmax = 68719476736
kernel.shmall = 16777216

# Network tuning for API serving
net.core.rmem_max = 134217728
net.core.wmem_max = 134217728
net.ipv4.tcp_rmem = 4096 87380 134217728
net.ipv4.tcp_wmem = 4096 65536 134217728

# File descriptor limits
fs.file-max = 2097152

# Swappiness (reduce if you have enough RAM)
vm.swappiness = 10
```

**Edit `/etc/security/limits.conf`:**
```
* soft nofile 65536
* hard nofile 65536
* soft nproc 32768
* hard nproc 32768
```

**Apply changes:**
```bash
sudo sysctl --system
```

### **3.4 Filesystem Optimization**

**For 256GB OS SSD:**
- Use **ext4** or **btrfs** (if you want snapshots)
- Mount with `noatime` option for performance
- Consider **XFS** for maximum performance (less features)

**For 2TB Data SSD:**
- Use **ext4** (simple, reliable)
- Mount at `/data` with `noatime`
- Consider **btrfs** if you want compression (saves space for models)

**Example `/etc/fstab`:**
```
# OS SSD
UUID=<os-ssd-uuid> / ext4 defaults,noatime 0 1

# Data SSD
UUID=<data-ssd-uuid> /data ext4 defaults,noatime,user 0 2
```

**Btrfs Compression (Optional):**
```bash
# If using btrfs on data drive
sudo mount -o compress=zstd:3 /dev/sdX /data
```

### **3.5 Package Management**

#### **Arch Linux:**
- **pacman**: System packages
- **yay** or **paru**: AUR helpers (recommended: **paru** - faster, Rust-based)

**Installation:**
```bash
sudo pacman -S base-devel git rust
git clone https://aur.archlinux.org/paru.git
cd paru && makepkg -si
```

#### **Python Packages:**
- **uv**: Primary package manager (fastest)
- **pip**: Fallback
- **mamba**: For binary packages with complex dependencies

### **3.6 Monitoring & Observability**

#### **System Monitoring:**
```bash
# Install monitoring tools
sudo pacman -S htop btop nvtop neofetch

# btop: Modern system monitor (better than htop)
# nvtop: GPU monitoring (better than nvidia-smi)
```

#### **Application Monitoring:**
- **Prometheus + Grafana**: Metrics collection and visualization
- **OpenTelemetry**: Distributed tracing
- **W&B or MLflow**: Experiment tracking

**Quick Setup:**
```bash
# Prometheus
docker run -d -p 9090:9090 prom/prometheus

# Grafana
docker run -d -p 3000:3000 grafana/grafana
```

### **3.7 Development Tools**

**Essential CLI Tools:**
```bash
sudo pacman -S \
    git git-lfs \
    zsh oh-my-zsh \
    tmux \
    ripgrep fd bat exa \
    jq yq \
    curl wget \
    neovim  # or your preferred editor
```

**Python Development:**
```bash
uv pip install \
    ruff  # Fast linter/formatter (replaces black, isort, flake8)
    mypy  # Type checking
    pytest pytest-asyncio  # Testing
    ipython  # Enhanced REPL
```

**Git Configuration:**
```bash
git config --global init.defaultBranch main
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

---

## 4. Future Scalability

### **4.1 Multi-GPU Setup**

**Hardware Considerations:**
- Ensure motherboard supports multiple GPUs (PCIe slots)
- Use PCIe 4.0/5.0 slots for maximum bandwidth
- Consider NVLink if using NVIDIA GPUs (faster GPU-to-GPU communication)

**Software Configuration:**

**vLLM Tensor Parallelism:**
```python
# Run vLLM with multiple GPUs
python -m vllm.entrypoints.openai.api_server \
    --model /data/models/llama-2-70b \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.9
```

**CUDA_VISIBLE_DEVICES:**
```bash
# Use specific GPUs
export CUDA_VISIBLE_DEVICES=0,1
python your_script.py
```

**NVIDIA MIG (Multi-Instance GPU):**
- For A100/H100: Partition GPU into multiple instances
- Useful for serving multiple models simultaneously

### **4.2 Production Deployment**

#### **API Gateway:**
- **Traefik** or **Caddy**: Reverse proxy with automatic HTTPS
- **Nginx**: Traditional, highly configurable

#### **Process Management:**
- **systemd**: For system services
- **supervisord**: For application processes
- **Docker Compose**: For containerized services

**Example systemd service (`/etc/systemd/system/vllm.service`):**
```ini
[Unit]
Description=vLLM Inference Server
After=network.target

[Service]
Type=simple
User=youruser
WorkingDirectory=/data/projects/vllm-server
Environment="CUDA_VISIBLE_DEVICES=0"
ExecStart=/home/youruser/.local/bin/uvicorn main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

#### **Load Balancing:**
- **HAProxy**: For multiple API instances
- **Kubernetes**: If scaling to multiple machines (overkill for single PC)

### **4.3 Freelance/Contract Work Considerations**

**Isolation Strategies:**
1. **Docker containers** per client/project
2. **Separate user accounts** with resource limits
3. **Virtual machines** (QEMU/KVM) for complete isolation
4. **NixOS environments** (if you switch to NixOS)

**Resource Management:**
```bash
# Use cgroups for resource limits
sudo systemd-run --slice=client-project.slice --property=MemoryLimit=32G python app.py
```

**Backup Strategy:**
- **BorgBackup**: Deduplicated backups to external drive/cloud
- **rsync**: Simple file synchronization
- **Git LFS**: For versioning large models (if using Git)

---

## 5. Installation Checklist

### **Phase 1: Base System (Day 1)**
- [ ] Install Arch Linux on 256GB SSD
- [ ] Partition 2TB SSD and mount at `/data`
- [ ] Install base packages: `sudo pacman -Syu base base-devel git`
- [ ] Install GPU drivers: `sudo pacman -S nvidia-dkms nvidia-utils`
- [ ] Install AUR helper: `paru` or `yay`
- [ ] Install CUDA toolkit: `paru -S cuda cudnn`
- [ ] Verify GPU: `nvidia-smi`

### **Phase 2: Development Environment (Day 1-2)**
- [ ] Install `uv`: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- [ ] Install `pyenv`: `paru -S pyenv`
- [ ] Install Python 3.12: `pyenv install 3.12`
- [ ] Install Docker: `sudo pacman -S docker docker-compose nvidia-container-toolkit`
- [ ] Configure Docker: `sudo systemctl enable --now docker`
- [ ] Install development tools: `sudo pacman -S neovim git zsh tmux`

### **Phase 3: AI Stack (Day 2-3)**
- [ ] Install PyTorch with CUDA: `uv pip install torch --index-url https://download.pytorch.org/whl/cu121`
- [ ] Install transformers: `uv pip install transformers accelerate`
- [ ] Install llama-cpp-python: `uv pip install llama-cpp-python`
- [ ] Install vLLM: `uv pip install vllm`
- [ ] Install FastAPI: `uv pip install fastapi uvicorn`
- [ ] Install LangGraph: `uv pip install langgraph langchain`

### **Phase 4: System Optimization (Day 3)**
- [ ] Apply kernel tuning: Edit `/etc/sysctl.d/99-ai-tuning.conf`
- [ ] Configure filesystem: Edit `/etc/fstab` with `noatime`
- [ ] Set up monitoring: Install `btop`, `nvtop`, `gpustat`
- [ ] Configure limits: Edit `/etc/security/limits.conf`

### **Phase 5: Testing (Day 4)**
- [ ] Download test model (e.g., Llama 2 7B GGUF)
- [ ] Test llama.cpp inference
- [ ] Test vLLM server
- [ ] Create FastAPI test endpoint
- [ ] Benchmark GPU performance

---

## 6. Recommended Directory Structure

```
/
├── / (256GB SSD - OS)
│   ├── /home/youruser/
│   │   ├── projects/          # Your code projects
│   │   ├── .local/bin/         # Local binaries (uv, etc.)
│   │   └── .config/            # App configs
│   └── /opt/                   # Optional software
│
└── /data (2TB SSD - Data)
    ├── models/                 # LLM models (GGUF, safetensors)
    │   ├── llama-2-7b/
    │   ├── mistral-7b/
    │   └── ...
    ├── datasets/               # Training/eval datasets
    ├── checkpoints/            # Model checkpoints
    ├── cache/                  # Hugging Face cache, etc.
    │   └── huggingface/
    └── backups/                # Backups
```

**Environment Variables:**
```bash
# Add to ~/.bashrc or ~/.zshrc
export HF_HOME=/data/cache/huggingface
export TRANSFORMERS_CACHE=/data/cache/huggingface
export MODEL_DIR=/data/models
export DATA_DIR=/data/datasets
```

---

## 7. Performance Benchmarks & Expectations

### **Expected Performance (RTX 4090 / Similar High-End GPU):**

**GGUF Quantized Models (llama.cpp):**
- Llama 2 7B Q4_K_M: ~50-100 tokens/sec
- Llama 2 13B Q4_K_M: ~30-60 tokens/sec
- Llama 2 70B Q4_K_M: ~10-20 tokens/sec

**Full Precision Models (vLLM):**
- Llama 2 7B fp16: ~100-200 tokens/sec
- Llama 2 13B fp16: ~50-100 tokens/sec
- Llama 2 70B fp16: ~10-30 tokens/sec (may require quantization)

**Memory Usage:**
- 7B model (fp16): ~14GB VRAM
- 13B model (fp16): ~26GB VRAM
- 70B model (fp16): ~140GB VRAM (needs multi-GPU or quantization)

---

## 8. Troubleshooting Common Issues

### **GPU Not Detected:**
```bash
# Check kernel modules
lsmod | grep nvidia

# Rebuild kernel modules (if using nvidia-dkms)
sudo mkinitcpio -P
```

### **CUDA Out of Memory:**
- Use quantization (GGUF Q4/Q5)
- Reduce batch size
- Use gradient checkpointing
- Enable CPU offloading (for some frameworks)

### **Slow Inference:**
- Ensure CUDA is being used (check `nvidia-smi`)
- Use Flash Attention (if supported)
- Enable tensor parallelism (multi-GPU)
- Check for CPU bottlenecks

### **Docker GPU Access:**
```bash
# Test NVIDIA Docker
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

---

## 9. Additional Resources

**Documentation:**
- Arch Linux Wiki: https://wiki.archlinux.org/
- vLLM Docs: https://docs.vllm.ai/
- FastAPI Docs: https://fastapi.tiangolo.com/
- LangGraph Docs: https://langchain-ai.github.io/langgraph/

**Communities:**
- r/LocalLLaMA (Reddit)
- Hugging Face Discord
- Arch Linux Forums

**Model Repositories:**
- Hugging Face: https://huggingface.co/
- TheBloke (GGUF models): https://huggingface.co/TheBloke

---

## 10. Final Recommendations Summary

1. **OS**: Arch Linux (best fit for your profile)
2. **Python**: uv + pyenv (fastest, most modern)
3. **Inference**: Start with llama.cpp + GGUF, graduate to vLLM
4. **API**: FastAPI + LangGraph (as you prefer)
5. **Containers**: Docker (primary), Podman (consider for production)
6. **Monitoring**: btop, nvtop, Prometheus + Grafana
7. **Storage**: 256GB SSD (OS), 2TB SSD (`/data` for models)

**Next Steps:**
1. Install Arch Linux following the official installation guide
2. Follow Phase 1-5 checklist above
3. Start with a small model (Llama 2 7B) to learn the stack
4. Gradually move to larger models and production serving

---

**Good luck with your AI research setup!** 🚀
