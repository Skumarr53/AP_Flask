# AI System Architecture Guide
## High-End PC for AI Research, LLM Inference & Production Workloads

**Author**: AI Systems Architect  
**Target User**: Advanced ML Engineer & AIOps Professional  
**Date**: December 2024  
**Hardware Build Date**: December 2024

---

## Table of Contents

1. [Hardware Analysis](#1-hardware-analysis)
2. [Linux OS Recommendations](#2-linux-os-recommendations)
3. [Storage Architecture & Partitioning](#3-storage-architecture--partitioning)
4. [AI/ML Software Stack](#4-aiml-software-stack)
5. [System-Level Tools & Workflows](#5-system-level-tools--workflows)
6. [GPU Optimization & ROCm Setup](#6-gpu-optimization--rocm-setup)
7. [Containerization Strategy](#7-containerization-strategy)
8. [LLM Inference Stack](#8-llm-inference-stack)
9. [Production Serving Architecture](#9-production-serving-architecture)
10. [Monitoring & Observability](#10-monitoring--observability)
11. [Future Scalability & Multi-GPU](#11-future-scalability--multi-gpu)
12. [Quick Start Installation Guide](#12-quick-start-installation-guide)

---

## 1. Hardware Analysis

### Your Build Specifications

| Component | Specification | AI Workload Assessment |
|-----------|--------------|----------------------|
| **CPU** | AMD Ryzen 9 9900X (12C/24T) | ⭐⭐⭐⭐⭐ Excellent - Zen 5 architecture, AVX-512 support |
| **Motherboard** | MSI X870 MAG TOMAHAWK WIFI | ⭐⭐⭐⭐⭐ PCIe 5.0 x16, excellent for multi-GPU |
| **RAM** | 64GB DDR5 6000MHz CL36 (2x32GB) | ⭐⭐⭐⭐⭐ Ideal for LLM inference, model loading |
| **GPU** | AMD Radeon AI PRO R9700 32GB | ⭐⭐⭐⭐⭐ Professional AI GPU, massive VRAM |
| **Cooling** | Deepcool LT720 360mm AIO | ⭐⭐⭐⭐⭐ Adequate for sustained workloads |
| **PSU** | Deepcool PX1000P 1000W Platinum | ⭐⭐⭐⭐ Room for 1 additional GPU |
| **Case** | Lian Li Lancool 217 Infinity | ⭐⭐⭐⭐⭐ Excellent airflow for multi-GPU |
| **Storage (OS)** | 256GB NVMe SSD | ⭐⭐⭐⭐ Dedicated OS drive - smart choice |
| **Storage (Data)** | 2TB NVMe SSD | ⭐⭐⭐⭐⭐ Ample for models and datasets |

### Key Strengths for AI Workloads

1. **32GB VRAM** - Can run 70B parameter models quantized (Q4/Q5), or 13B-34B at higher precision
2. **64GB System RAM** - Excellent for CPU offloading and hybrid inference
3. **PCIe 5.0** - Future-proof for next-gen GPUs and NVMe
4. **Zen 5 CPU** - AVX-512 accelerates CPU-based quantized inference (llama.cpp)
5. **X870 Platform** - Supports future multi-GPU configurations

### AMD Radeon AI PRO R9700 Deep Dive

This is a **professional-grade AI accelerator** based on RDNA 3 architecture:

- **VRAM**: 32GB GDDR6 (crucial for large models)
- **Memory Bandwidth**: ~640 GB/s
- **Compute Units**: 60 CUs with AI accelerators
- **ROCm Support**: Full ROCm 6.x compatibility
- **Key Advantage**: Native support for `bfloat16` and structured sparsity

**Important**: This GPU requires **ROCm** (AMD's GPU compute platform), not CUDA. Your software stack must be ROCm-compatible.

---

## 2. Linux OS Recommendations

### Comparative Analysis

| Distribution | AI Ecosystem | Stability | GPU Support | Rolling | Recommendation |
|-------------|-------------|-----------|-------------|---------|----------------|
| **Arch Linux** | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Yes | **Best for you** |
| **NixOS** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Yes | Alternative |
| **Fedora 41** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | No | Runner-up |
| **Ubuntu 24.04** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | No | Production fallback |
| **openSUSE TW** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Yes | Enterprise alternative |

### Primary Recommendation: **Arch Linux**

Given your background as an Arch power user, this remains the optimal choice for several reasons:

#### Pros
1. **Bleeding-edge ROCm packages** - AUR has latest ROCm versions within days of release
2. **Latest kernel** - Critical for new AMD hardware support (RDNA 3)
3. **No bloat** - Minimal base for maximum GPU resources
4. **AUR ecosystem** - All AI tools available: `ollama`, `llama-cpp-rocm`, `vllm`, etc.
5. **Full control** - Fine-tune every aspect of your system
6. **Community** - Excellent Arch Wiki documentation for AMD GPUs

#### Cons
1. **Maintenance overhead** - Rolling updates require attention
2. **Potential breakage** - Rare but possible with major updates
3. **No LTS kernel by default** - Must manually maintain if needed

#### Arch Linux + Production Mitigation Strategy

```bash
# Use linux-lts as fallback kernel
pacman -S linux-lts linux-lts-headers

# Enable BTRFS snapshots before updates
# (covered in storage section)

# Use pacman hooks for automatic snapshots
```

### Alternative: **Fedora 41 (Workstation or Silverblue)**

If you want slightly more stability with excellent AMD support:

#### Fedora Workstation 41
- **ROCm**: Official AMD packages available
- **Kernel**: Very recent (6.11+), excellent hardware support
- **DNF5**: Fast package management
- **SELinux**: Enhanced security for production

#### Fedora Silverblue (Immutable)
- **Atomic updates** - Rollback on failure
- **Toolbox/Distrobox** - Containerized development
- **OSTree** - Production-grade reliability
- **Best for**: Freelance/contract work where stability is critical

### Final Verdict

| Use Case | Recommended OS |
|----------|---------------|
| **Personal AI research + gaming** | Arch Linux |
| **Freelance/production work** | Fedora Silverblue or Arch + Distrobox |
| **Maximum stability** | Ubuntu 24.04 LTS |
| **Reproducible environments** | NixOS (steep learning curve) |

**My recommendation**: **Arch Linux** with containerized production workloads (Distrobox/Podman). This gives you the best of both worlds.

---

## 3. Storage Architecture & Partitioning

### Drive Layout Strategy

Your dual-SSD setup is smart. Here's the optimal partition scheme:

#### 256GB OS Drive (NVMe Slot 1 - Closest to CPU)

| Partition | Size | Filesystem | Mount Point | Purpose |
|-----------|------|------------|-------------|---------|
| EFI | 1GB | FAT32 | `/boot/efi` | UEFI bootloader |
| Boot | 2GB | ext4 | `/boot` | Kernels, initramfs |
| Root | 100GB | BTRFS | `/` | OS and applications |
| Swap | 72GB | swap | `[SWAP]` | Hibernation + OOM safety |
| Home | 81GB | BTRFS | `/home` | User configs, dotfiles |

**Why these sizes**:
- **Swap = 72GB**: Enables hibernation (RAM + buffer) and prevents OOM during large model loading
- **BTRFS**: Snapshots before updates, compression for space efficiency
- **Separate /boot**: Avoids BTRFS boot issues on some systems

#### 2TB Data Drive (NVMe Slot 2)

| Partition | Size | Filesystem | Mount Point | Purpose |
|-----------|------|------------|-------------|---------|
| AI Data | 2TB | XFS or BTRFS | `/data` | Models, datasets, containers |

**Subvolume layout for BTRFS** (recommended):

```
/data
├── @models      → /data/models      # LLM weights, HuggingFace cache
├── @datasets    → /data/datasets    # Training data, benchmarks
├── @containers  → /data/containers  # Podman/Docker storage
├── @projects    → /data/projects    # Your code repositories
└── @scratch     → /data/scratch     # Temporary processing (no snapshots)
```

### BTRFS Configuration

```bash
# /etc/fstab entries for optimal performance

# OS Drive - Root
UUID=xxx /           btrfs   defaults,noatime,compress=zstd:1,ssd,space_cache=v2,subvol=@ 0 1

# OS Drive - Home  
UUID=xxx /home       btrfs   defaults,noatime,compress=zstd:1,ssd,space_cache=v2,subvol=@home 0 2

# Data Drive - Models (no compression - already compressed)
UUID=yyy /data/models    btrfs   defaults,noatime,compress=no,ssd,space_cache=v2,subvol=@models 0 2

# Data Drive - Datasets (compression helps)
UUID=yyy /data/datasets  btrfs   defaults,noatime,compress=zstd:3,ssd,space_cache=v2,subvol=@datasets 0 2
```

### Automatic Snapshots with Snapper

```bash
# Install snapper
pacman -S snapper snap-pac grub-btrfs

# Create config for root
snapper -c root create-config /

# Configure automatic snapshots
# /etc/snapper/configs/root
TIMELINE_CREATE="yes"
TIMELINE_CLEANUP="yes"
TIMELINE_MIN_AGE="1800"
TIMELINE_LIMIT_HOURLY="5"
TIMELINE_LIMIT_DAILY="7"
TIMELINE_LIMIT_WEEKLY="2"
TIMELINE_LIMIT_MONTHLY="1"
```

---

## 4. AI/ML Software Stack

### Core Python Environment Strategy

**DO NOT use system Python for AI work.** Use isolated environments:

#### Option 1: uv (Recommended - Fastest)

```bash
# Install uv - Rust-based, extremely fast
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create project environment
cd /data/projects/my-llm-project
uv init
uv add torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/rocm6.2
uv add transformers accelerate bitsandbytes
uv add fastapi uvicorn langchain langgraph
```

#### Option 2: Conda/Mamba (For complex dependencies)

```bash
# Install miniforge (community conda)
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
bash Miniforge3-Linux-x86_64.sh -b -p /data/miniforge3

# Create AI environment
mamba create -n ai-prod python=3.11
mamba activate ai-prod
```

### Recommended Python Package Stack

#### Core ML/AI Libraries

```bash
# requirements-ai.txt

# Core ML
torch>=2.5.0  # With ROCm support
transformers>=4.46.0
accelerate>=1.1.0
safetensors>=0.4.0
datasets>=3.0.0

# Quantization & Optimization
bitsandbytes>=0.44.0  # ROCm support improving
auto-gptq>=0.7.0
optimum>=1.23.0

# LLM Inference
vllm>=0.6.4  # ROCm support
llama-cpp-python>=0.3.0  # Compile with ROCm
exllamav2>=0.2.0  # Excellent for quantized models

# API & Serving
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
pydantic>=2.10.0
httpx>=0.28.0

# LangChain Ecosystem
langchain>=0.3.0
langgraph>=0.2.0
langchain-community>=0.3.0
langsmith>=0.1.0

# Utilities
huggingface-hub>=0.26.0
tiktoken>=0.8.0
sentencepiece>=0.2.0
```

#### Development Tools

```bash
# requirements-dev.txt

# Code Quality
ruff>=0.8.0           # Fastest linter/formatter
mypy>=1.13.0          # Type checking
pytest>=8.3.0         # Testing
pytest-asyncio>=0.24.0

# Notebooks & Experimentation
jupyterlab>=4.3.0
ipywidgets>=8.1.0
nbstripout>=0.8.0     # Clean notebooks for git

# Profiling & Debugging
py-spy>=0.3.0         # Sampling profiler
memray>=1.14.0        # Memory profiler
scalene>=1.5.0        # CPU/GPU/memory profiler
```

### Python Version Management

```bash
# Install pyenv for multiple Python versions
curl https://pyenv.run | bash

# Add to ~/.bashrc or ~/.zshrc
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"

# Install Python versions
pyenv install 3.11.10  # Recommended for AI
pyenv install 3.12.7   # For newer projects
pyenv global 3.11.10
```

---

## 5. System-Level Tools & Workflows

### Essential Arch Packages

```bash
# Base development
pacman -S base-devel git git-lfs cmake ninja meson

# GPU & Compute
pacman -S rocm-hip-sdk rocm-opencl-sdk rocm-ml-sdk
pacman -S vulkan-radeon lib32-vulkan-radeon  # For gaming

# Container & Virtualization
pacman -S podman podman-compose buildah skopeo
pacman -S qemu-full libvirt virt-manager

# Terminal & Shell
pacman -S zsh starship tmux zellij
pacman -S fzf ripgrep fd bat eza zoxide

# System Monitoring
pacman -S htop btop nvtop radeontop
pacman -S iotop nethogs bandwhich

# Networking
pacman -S curl wget aria2 rsync
```

### AUR Packages (via paru or yay)

```bash
# Install paru (AUR helper)
git clone https://aur.archlinux.org/paru.git
cd paru && makepkg -si

# AI Tools
paru -S ollama-rocm        # Local LLM serving
paru -S llama-cpp-rocm     # llama.cpp with ROCm
paru -S text-generation-webui-rocm

# Development
paru -S visual-studio-code-bin
paru -S cursor-bin         # AI-powered editor
paru -S github-cli

# Utilities
paru -S tailscale          # VPN for remote access
paru -S syncthing          # File sync
```

### Shell Configuration (Zsh + Starship)

```bash
# ~/.zshrc

# History
HISTSIZE=100000
SAVEHIST=100000
HISTFILE=~/.zsh_history
setopt SHARE_HISTORY
setopt HIST_IGNORE_DUPS

# Aliases
alias ls='eza --icons'
alias ll='eza -la --icons --git'
alias cat='bat'
alias find='fd'
alias grep='rg'

# AI Shortcuts
alias ollama-start='systemctl --user start ollama'
alias gpu-mon='watch -n1 radeontop'
alias gpu-temp='sensors | grep -A5 amdgpu'

# Environment
export HF_HOME="/data/models/huggingface"
export TRANSFORMERS_CACHE="/data/models/huggingface/hub"
export TORCH_HOME="/data/models/torch"

# ROCm
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # May need adjustment
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH

# uv
eval "$(uv generate-shell-completion zsh)"

# Starship prompt
eval "$(starship init zsh)"

# Zoxide
eval "$(zoxide init zsh)"
```

### Kernel Parameters for AI Workloads

```bash
# /etc/sysctl.d/99-ai-workloads.conf

# Memory management
vm.swappiness=10                    # Prefer RAM over swap
vm.dirty_ratio=20                   # Percentage of RAM for dirty pages
vm.dirty_background_ratio=5         # Background writeback threshold
vm.vfs_cache_pressure=50            # Keep filesystem cache longer

# Network (for serving)
net.core.somaxconn=65535            # Max socket connections
net.core.netdev_max_backlog=65535   # Network queue length
net.ipv4.tcp_max_syn_backlog=65535  # SYN queue length

# Shared memory (for large models)
kernel.shmmax=68719476736           # 64GB max shared memory
kernel.shmall=4294967296            # 16GB pages

# File descriptors
fs.file-max=2097152                 # Max open files
fs.inotify.max_user_watches=524288  # For file watchers
```

### Kernel Boot Parameters

```bash
# /etc/default/grub - Add to GRUB_CMDLINE_LINUX_DEFAULT

# AMD GPU optimization
amdgpu.ppfeaturemask=0xffffffff     # Enable all power features
amdgpu.gpu_recovery=1               # Enable GPU recovery

# Memory
transparent_hugepage=madvise        # THP for applications that request it
hugepagesz=1G hugepages=8           # Pre-allocate 8GB hugepages for ML

# Performance
mitigations=off                     # Disable CPU mitigations (security tradeoff)
nowatchdog                          # Disable watchdog
```

```bash
# Apply GRUB changes
grub-mkconfig -o /boot/grub/grub.cfg
```

### Systemd Service Optimization

```bash
# /etc/systemd/system/user@.service.d/override.conf
[Service]
# Increase user service limits
LimitNOFILE=1048576
LimitNPROC=65535
LimitMEMLOCK=infinity
```

---

## 6. GPU Optimization & ROCm Setup

### ROCm Installation (Arch Linux)

```bash
# Install ROCm stack
pacman -S rocm-hip-sdk rocm-ml-sdk rocm-opencl-sdk

# Install PyTorch with ROCm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# Verify installation
python -c "import torch; print(torch.cuda.is_available())"  # Should print True
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### Environment Configuration

```bash
# ~/.bashrc or ~/.zshrc additions for ROCm

# ROCm path
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH

# HIP configuration
export HIP_VISIBLE_DEVICES=0  # GPU index

# For Radeon AI PRO R9700 (gfx1100 series)
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# PyTorch ROCm optimizations
export PYTORCH_ROCM_ARCH=gfx1100
export TORCH_BLAS_PREFER_HIPBLASLT=1

# Memory optimization
export GPU_MAX_HEAP_SIZE=100        # Percentage of VRAM
export GPU_MAX_ALLOC_PERCENT=100    # Allow full VRAM allocation
export HSA_ENABLE_SDMA=0            # Disable SDMA for better stability
```

### GPU Monitoring Tools

```bash
# Real-time GPU monitoring
radeontop                    # Simple GPU usage
rocm-smi                     # Detailed ROCm stats
nvtop                        # Multi-GPU monitoring (supports AMD)

# Useful rocm-smi commands
rocm-smi --showmeminfo vram  # VRAM usage
rocm-smi --showtemp          # Temperature
rocm-smi --showpower         # Power consumption
rocm-smi --showclocks        # Clock speeds

# Create monitoring alias
alias gpu-watch='watch -n1 "rocm-smi --showmeminfo vram && rocm-smi --showtemp"'
```

### GPU Performance Tuning

```bash
# Set performance mode (run as root)
rocm-smi --setperflevel high

# Set power limit (if needed for thermal management)
rocm-smi --setpoweroverdrive 250  # Watts

# Fan control (manual if needed)
rocm-smi --setfan 80  # 80% fan speed
```

### Verify GPU Functionality

```python
#!/usr/bin/env python3
# gpu_test.py - Save to /data/projects/scripts/

import torch

def test_gpu():
    print(f"PyTorch version: {torch.__version__}")
    print(f"ROCm available: {torch.cuda.is_available()}")
    print(f"Device count: {torch.cuda.device_count()}")
    
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Device name: {torch.cuda.get_device_name(0)}")
        print(f"Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Test computation
        x = torch.randn(10000, 10000, device=device)
        y = torch.matmul(x, x)
        print(f"Matrix multiplication test: PASSED")
        
        # Test memory allocation
        large_tensor = torch.randn(8000, 8000, 8, device=device)
        print(f"Large tensor allocation ({large_tensor.element_size() * large_tensor.nelement() / 1e9:.2f} GB): PASSED")
        
        del x, y, large_tensor
        torch.cuda.empty_cache()

if __name__ == "__main__":
    test_gpu()
```

---

## 7. Containerization Strategy

### Podman (Recommended over Docker)

**Why Podman over Docker**:
1. **Rootless by default** - Better security
2. **Daemonless** - No background service
3. **Docker-compatible** - Use existing Dockerfiles
4. **Systemd integration** - Better service management
5. **Native in Arch** - First-class support

### Podman Setup

```bash
# Install
pacman -S podman podman-compose buildah skopeo

# Configure rootless
sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $USER

# Storage configuration
mkdir -p /data/containers
cat > ~/.config/containers/storage.conf << 'EOF'
[storage]
driver = "overlay"
graphroot = "/data/containers/storage"
runroot = "/run/user/1000/containers"

[storage.options.overlay]
mount_program = "/usr/bin/fuse-overlayfs"
EOF

# Registry configuration (add docker.io as default)
cat > ~/.config/containers/registries.conf << 'EOF'
unqualified-search-registries = ["docker.io", "ghcr.io", "quay.io"]
EOF
```

### GPU Access in Containers

```bash
# Run container with GPU access
podman run --rm -it \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add video \
    --security-opt seccomp=unconfined \
    -v /data/models:/models:ro \
    rocm/pytorch:latest \
    python -c "import torch; print(torch.cuda.is_available())"
```

### Distrobox for Development Environments

```bash
# Install distrobox
pacman -S distrobox

# Create Ubuntu-based AI development box
distrobox create --name ai-ubuntu --image ubuntu:24.04

# Enter the box
distrobox enter ai-ubuntu

# Inside: Install AI tools in isolated Ubuntu environment
sudo apt update
sudo apt install python3-pip python3-venv
# ... rest of setup
```

### Container Images for AI

```bash
# Pre-built ROCm images
podman pull rocm/pytorch:latest
podman pull rocm/tensorflow:latest

# Ollama (for local LLM)
podman pull ollama/ollama:rocm

# vLLM (high-performance inference)
podman pull vllm/vllm-openai:latest  # Check ROCm support
```

### Compose File for AI Stack

```yaml
# /data/projects/ai-stack/compose.yaml

services:
  ollama:
    image: ollama/ollama:rocm
    container_name: ollama
    restart: unless-stopped
    ports:
      - "11434:11434"
    volumes:
      - /data/models/ollama:/root/.ollama
    devices:
      - /dev/kfd:/dev/kfd
      - /dev/dri:/dev/dri
    group_add:
      - video
    environment:
      - OLLAMA_NUM_PARALLEL=2
      - OLLAMA_MAX_LOADED_MODELS=2
    deploy:
      resources:
        limits:
          memory: 48G

  open-webui:
    image: ghcr.io/open-webui/open-webui:main
    container_name: open-webui
    restart: unless-stopped
    ports:
      - "3000:8080"
    volumes:
      - /data/containers/open-webui:/app/backend/data
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434
    depends_on:
      - ollama

  # Optional: API gateway
  litellm:
    image: ghcr.io/berriai/litellm:main-latest
    container_name: litellm
    restart: unless-stopped
    ports:
      - "4000:4000"
    volumes:
      - ./litellm-config.yaml:/app/config.yaml
    command: --config /app/config.yaml
```

---

## 8. LLM Inference Stack

### Recommended Inference Engines (Priority Order)

Given your **AMD Radeon AI PRO R9700 (32GB VRAM)**, here's the optimal stack:

#### 1. Ollama (Easiest - Start Here)

```bash
# Install via AUR
paru -S ollama-rocm

# Enable and start
systemctl --user enable --now ollama

# Pull models that fit in 32GB VRAM
ollama pull llama3.2:70b-instruct-q4_K_M  # ~40GB, uses RAM offload
ollama pull qwen2.5:32b                    # Fits entirely in VRAM
ollama pull codellama:34b                  # Great for coding
ollama pull deepseek-coder-v2:16b          # Excellent coding model

# Run inference
ollama run qwen2.5:32b "Explain transformers architecture"
```

**Ollama API** (REST - your preference):

```python
import httpx

response = httpx.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen2.5:32b",
        "prompt": "Write a FastAPI endpoint for user authentication",
        "stream": False
    }
)
print(response.json()["response"])
```

#### 2. llama.cpp (Best Performance for GGUF)

```bash
# Install ROCm version
paru -S llama-cpp-rocm

# Download GGUF models from HuggingFace
cd /data/models/gguf
aria2c -x16 "https://huggingface.co/TheBloke/Llama-2-70B-Chat-GGUF/resolve/main/llama-2-70b-chat.Q4_K_M.gguf"

# Run with full GPU offload
llama-cpp \
    --model /data/models/gguf/llama-2-70b-chat.Q4_K_M.gguf \
    --n-gpu-layers 99 \
    --ctx-size 4096 \
    --threads 12
```

**llama-cpp-python (For Python integration)**:

```bash
# Install with ROCm support
CMAKE_ARGS="-DGGML_HIPBLAS=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

```python
from llama_cpp import Llama

llm = Llama(
    model_path="/data/models/gguf/qwen2.5-32b-instruct-q5_k_m.gguf",
    n_gpu_layers=-1,  # All layers on GPU
    n_ctx=8192,
    n_threads=12,
)

output = llm("Write a Python async web scraper:", max_tokens=512)
print(output["choices"][0]["text"])
```

#### 3. vLLM (Best for Production Serving)

```bash
# Install vLLM with ROCm support
pip install vllm

# Start server
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-32B-Instruct \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.95 \
    --port 8000
```

**vLLM with Docker/Podman**:

```bash
podman run --rm -it \
    --device /dev/kfd \
    --device /dev/dri \
    --group-add video \
    -v /data/models:/models \
    -p 8000:8000 \
    vllm/vllm-openai:latest \
    --model /models/Qwen2.5-32B-Instruct \
    --dtype bfloat16
```

#### 4. ExLlamaV2 (Best Quality for Quantized)

```bash
# Install
pip install exllamav2

# Convert model to EXL2 format (one-time)
python -m exllamav2.convert \
    --in_dir /data/models/Qwen2.5-32B-Instruct \
    --out_dir /data/models/exl2/Qwen2.5-32B-Instruct-exl2-4.0bpw \
    --bits 4.0
```

### Model Recommendations for 32GB VRAM

| Model | Format | VRAM Usage | Use Case |
|-------|--------|-----------|----------|
| Qwen2.5-72B | Q4_K_M | 28-32GB | Best general purpose |
| Llama-3.1-70B | Q4_K_M | 28-32GB | Strong reasoning |
| DeepSeek-V2.5 | Q4_K_M | 24-28GB | Excellent coding |
| Codestral-22B | Q5_K_M | 16GB | Code generation |
| Qwen2.5-32B | BF16 | 32GB | Full precision, best quality |
| Llama-3.2-11B | BF16 | 22GB | Multimodal |

---

## 9. Production Serving Architecture

### FastAPI + LangGraph Stack

```
┌─────────────────────────────────────────────────────────────┐
│                     Your AI System                          │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Caddy     │───▶│   FastAPI   │───▶│  LangGraph  │     │
│  │  (Reverse   │    │   (REST)    │    │  (Agents)   │     │
│  │   Proxy)    │    │             │    │             │     │
│  └─────────────┘    └──────┬──────┘    └──────┬──────┘     │
│                            │                   │            │
│                            ▼                   ▼            │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              LLM Backend (choose one)                │   │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────────────────┐  │   │
│  │  │ Ollama  │  │  vLLM   │  │  llama-cpp-python   │  │   │
│  │  └─────────┘  └─────────┘  └─────────────────────┘  │   │
│  └─────────────────────────────────────────────────────┘   │
│                            │                                │
│                            ▼                                │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           AMD Radeon AI PRO R9700 (32GB)            │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### FastAPI Application Structure

```
/data/projects/ai-api/
├── pyproject.toml
├── src/
│   └── ai_api/
│       ├── __init__.py
│       ├── main.py           # FastAPI app
│       ├── config.py         # Settings
│       ├── routers/
│       │   ├── __init__.py
│       │   ├── chat.py       # Chat endpoints
│       │   ├── embeddings.py # Embedding endpoints
│       │   └── agents.py     # LangGraph agents
│       ├── services/
│       │   ├── __init__.py
│       │   ├── llm.py        # LLM client
│       │   └── memory.py     # Conversation memory
│       ├── agents/
│       │   ├── __init__.py
│       │   └── research.py   # LangGraph agents
│       └── models/
│           ├── __init__.py
│           └── schemas.py    # Pydantic models
├── tests/
│   └── ...
└── Dockerfile
```

### Example FastAPI + LangGraph Implementation

```python
# src/ai_api/main.py

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_api.config import settings
from ai_api.routers import chat, agents

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize LLM connections
    yield
    # Shutdown: Cleanup

app = FastAPI(
    title="AI API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api/v1/chat", tags=["chat"])
app.include_router(agents.router, prefix="/api/v1/agents", tags=["agents"])

@app.get("/health")
async def health():
    return {"status": "healthy"}
```

```python
# src/ai_api/routers/chat.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import httpx

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    model: str = "qwen2.5:32b"
    temperature: float = 0.7
    max_tokens: int = 2048

class ChatResponse(BaseModel):
    response: str
    model: str
    tokens_used: int

@router.post("/completions", response_model=ChatResponse)
async def chat_completion(request: ChatRequest):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:11434/api/generate",
            json={
                "model": request.model,
                "prompt": request.message,
                "stream": False,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens,
                }
            },
            timeout=120.0
        )
    
    if response.status_code != 200:
        raise HTTPException(status_code=500, detail="LLM inference failed")
    
    data = response.json()
    return ChatResponse(
        response=data["response"],
        model=request.model,
        tokens_used=data.get("eval_count", 0)
    )
```

```python
# src/ai_api/agents/research.py

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama

class ResearchState(TypedDict):
    query: str
    research: str
    answer: str

def research_node(state: ResearchState) -> ResearchState:
    llm = Ollama(model="qwen2.5:32b", base_url="http://localhost:11434")
    research = llm.invoke(f"Research this topic thoroughly: {state['query']}")
    return {"research": research}

def answer_node(state: ResearchState) -> ResearchState:
    llm = Ollama(model="qwen2.5:32b", base_url="http://localhost:11434")
    answer = llm.invoke(
        f"Based on this research:\n{state['research']}\n\n"
        f"Provide a comprehensive answer to: {state['query']}"
    )
    return {"answer": answer}

def create_research_agent():
    workflow = StateGraph(ResearchState)
    workflow.add_node("research", research_node)
    workflow.add_node("answer", answer_node)
    workflow.set_entry_point("research")
    workflow.add_edge("research", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()

research_agent = create_research_agent()
```

### Systemd Service for Production

```ini
# ~/.config/systemd/user/ai-api.service

[Unit]
Description=AI API Service
After=network.target ollama.service

[Service]
Type=simple
WorkingDirectory=/data/projects/ai-api
ExecStart=/data/projects/ai-api/.venv/bin/uvicorn src.ai_api.main:app --host 0.0.0.0 --port 8080 --workers 4
Restart=always
RestartSec=5
Environment="PYTHONUNBUFFERED=1"
Environment="HF_HOME=/data/models/huggingface"

[Install]
WantedBy=default.target
```

```bash
# Enable and start
systemctl --user enable --now ai-api
```

---

## 10. Monitoring & Observability

### GPU Monitoring Stack

```yaml
# /data/projects/monitoring/compose.yaml

services:
  prometheus:
    image: prom/prometheus:latest
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.retention.time=30d'

  grafana:
    image: grafana/grafana:latest
    container_name: grafana
    ports:
      - "3001:3000"
    volumes:
      - grafana_data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin

  amdgpu-exporter:
    image: amdgpu-exporter:latest  # Build from source
    container_name: amdgpu-exporter
    ports:
      - "9835:9835"
    devices:
      - /dev/kfd:/dev/kfd
      - /dev/dri:/dev/dri
    group_add:
      - video

volumes:
  prometheus_data:
  grafana_data:
```

### Terminal-Based Monitoring

```bash
# Create monitoring script
cat > ~/bin/ai-monitor << 'EOF'
#!/bin/bash
# AI System Monitor

watch -n2 "
echo '=== GPU Status ==='
rocm-smi --showmeminfo vram --showtemp --showpower

echo ''
echo '=== System Memory ==='
free -h

echo ''
echo '=== Ollama Models ==='
curl -s http://localhost:11434/api/tags | jq -r '.models[].name'

echo ''
echo '=== AI API Health ==='
curl -s http://localhost:8080/health | jq
"
EOF
chmod +x ~/bin/ai-monitor
```

### Application Logging

```python
# src/ai_api/config.py

import logging
from logging.handlers import RotatingFileHandler

def setup_logging():
    logger = logging.getLogger("ai_api")
    logger.setLevel(logging.INFO)
    
    # Console handler
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    
    # File handler with rotation
    file_handler = RotatingFileHandler(
        '/data/logs/ai-api.log',
        maxBytes=100_000_000,  # 100MB
        backupCount=5
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    
    logger.addHandler(console)
    logger.addHandler(file_handler)
    
    return logger
```

---

## 11. Future Scalability & Multi-GPU

### Multi-GPU Expansion Plan

Your **MSI X870 MAG TOMAHAWK WIFI** supports:
- **PCIe 5.0 x16** (primary) - Your current GPU
- **PCIe 4.0 x4** (secondary) - Limited for GPUs

**Recommended upgrade path**:

1. **Replace motherboard** if you need true multi-GPU (x8/x8 bifurcation)
2. **Consider external GPU enclosure** via Thunderbolt (if motherboard supports)
3. **Upgrade to workstation platform** (AMD WRX90 / Intel W790) for serious multi-GPU

### PSU Consideration

Your **1000W PSU** can handle:
- Current: R9700 (~250W) + 9900X (~170W) = ~420W
- Headroom: ~500W for second GPU
- **Safe addition**: Another R9700 or similar class GPU

### Software Scaling

```python
# Multi-GPU inference with PyTorch
import torch

# Automatic device mapping for large models
from accelerate import init_empty_weights, load_checkpoint_and_dispatch

with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config)

model = load_checkpoint_and_dispatch(
    model,
    checkpoint="/data/models/large-model",
    device_map="auto",  # Automatically distribute across GPUs
    max_memory={0: "30GB", 1: "30GB"},  # Per-GPU limits
)
```

### Freelance/Contract Considerations

1. **Tailscale** - Secure remote access to your AI infrastructure
2. **Caddy** - Easy HTTPS for client-facing APIs
3. **Backup strategy** - BTRFS send/receive to external storage
4. **Time tracking** - ActivityWatch (open-source)
5. **Invoicing** - Invoice Ninja (self-hosted)

---

## 12. Quick Start Installation Guide

### Phase 1: Arch Linux Installation

```bash
# 1. Boot from Arch ISO
# 2. Connect to network
iwctl station wlan0 connect YourNetwork  # If Wi-Fi

# 3. Partition 256GB OS drive (nvme0n1)
gdisk /dev/nvme0n1
# Create: EFI (1GB), Boot (2GB), Root (100GB), Swap (72GB), Home (remaining)

# 4. Partition 2TB data drive (nvme1n1)
gdisk /dev/nvme1n1
# Create: Single partition for BTRFS

# 5. Format partitions
mkfs.fat -F32 /dev/nvme0n1p1
mkfs.ext4 /dev/nvme0n1p2
mkfs.btrfs /dev/nvme0n1p3
mkswap /dev/nvme0n1p4
mkfs.btrfs /dev/nvme0n1p5
mkfs.btrfs /dev/nvme1n1p1

# 6. Create BTRFS subvolumes
mount /dev/nvme0n1p3 /mnt
btrfs subvolume create /mnt/@
btrfs subvolume create /mnt/@home
umount /mnt

mount /dev/nvme1n1p1 /mnt
btrfs subvolume create /mnt/@models
btrfs subvolume create /mnt/@datasets
btrfs subvolume create /mnt/@containers
btrfs subvolume create /mnt/@projects
umount /mnt

# 7. Mount filesystems
mount -o subvol=@,compress=zstd:1,noatime /dev/nvme0n1p3 /mnt
mkdir -p /mnt/{boot,boot/efi,home,data}
mount /dev/nvme0n1p2 /mnt/boot
mount /dev/nvme0n1p1 /mnt/boot/efi
mount -o subvol=@home,compress=zstd:1,noatime /dev/nvme0n1p5 /mnt/home
swapon /dev/nvme0n1p4

# Data drive
mkdir -p /mnt/data/{models,datasets,containers,projects}
mount -o subvol=@models,noatime /dev/nvme1n1p1 /mnt/data/models
mount -o subvol=@datasets,compress=zstd:3,noatime /dev/nvme1n1p1 /mnt/data/datasets
mount -o subvol=@containers,noatime /dev/nvme1n1p1 /mnt/data/containers
mount -o subvol=@projects,compress=zstd:1,noatime /dev/nvme1n1p1 /mnt/data/projects

# 8. Install base system
pacstrap -K /mnt base linux linux-firmware linux-lts linux-lts-headers \
    amd-ucode btrfs-progs base-devel git vim networkmanager sudo

# 9. Generate fstab
genfstab -U /mnt >> /mnt/etc/fstab

# 10. Chroot and configure
arch-chroot /mnt

# Set timezone, locale, hostname, etc.
ln -sf /usr/share/zoneinfo/Your/Timezone /etc/localtime
hwclock --systohc
echo "en_US.UTF-8 UTF-8" >> /etc/locale.gen
locale-gen
echo "LANG=en_US.UTF-8" > /etc/locale.conf
echo "ai-workstation" > /etc/hostname

# Create user
useradd -m -G wheel,video -s /bin/bash yourusername
passwd yourusername
EDITOR=vim visudo  # Uncomment %wheel ALL=(ALL:ALL) ALL

# Install bootloader
pacman -S grub efibootmgr
grub-install --target=x86_64-efi --efi-directory=/boot/efi --bootloader-id=GRUB
grub-mkconfig -o /boot/grub/grub.cfg

# Enable services
systemctl enable NetworkManager

# Exit and reboot
exit
umount -R /mnt
reboot
```

### Phase 2: Post-Install Setup

```bash
# Login as your user

# 1. Install paru (AUR helper)
git clone https://aur.archlinux.org/paru.git
cd paru && makepkg -si
cd .. && rm -rf paru

# 2. Install essential packages
sudo pacman -S --needed \
    zsh starship tmux \
    fzf ripgrep fd bat eza zoxide \
    htop btop nvtop \
    podman podman-compose buildah \
    git-lfs cmake ninja meson \
    vulkan-radeon lib32-vulkan-radeon \
    rocm-hip-sdk rocm-ml-sdk rocm-opencl-sdk \
    python python-pip

# 3. Install AUR packages
paru -S \
    ollama-rocm \
    visual-studio-code-bin \
    github-cli

# 4. Setup shell
chsh -s /bin/zsh
# Copy the shell config from Section 5

# 5. Setup Python environment
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.zshrc

# 6. Create project structure
mkdir -p /data/{models,datasets,containers,projects,logs}
mkdir -p /data/models/{huggingface,ollama,gguf}

# 7. Configure ROCm
# Add environment variables from Section 6 to ~/.zshrc

# 8. Start Ollama
systemctl --user enable --now ollama

# 9. Pull your first model
ollama pull qwen2.5:32b

# 10. Test GPU
python /data/projects/scripts/gpu_test.py
```

### Phase 3: First AI Project

```bash
# Create your first project
cd /data/projects
mkdir ai-api && cd ai-api

# Initialize with uv
uv init
uv add fastapi uvicorn httpx pydantic
uv add langchain langgraph langchain-community

# Create the FastAPI app (use examples from Section 9)

# Run the server
uv run uvicorn src.ai_api.main:app --reload

# Test
curl http://localhost:8000/health
```

---

## Summary

### Your Optimal Stack

| Layer | Technology | Reasoning |
|-------|-----------|-----------|
| **OS** | Arch Linux | Latest kernel, ROCm, full control |
| **Container** | Podman + Distrobox | Rootless, daemonless, isolated envs |
| **Python** | uv + pyenv | Fastest, modern tooling |
| **LLM Inference** | Ollama → vLLM | Easy start, production scale |
| **API Framework** | FastAPI | Async, fast, your preference |
| **Agents** | LangGraph | Stateful, production-ready |
| **Monitoring** | Prometheus + Grafana | Industry standard |
| **GPU Stack** | ROCm 6.x | AMD official, well-supported |

### Key Advantages of Your Build

1. **32GB VRAM** - Can run 70B models quantized, or 32B at full precision
2. **64GB RAM** - Excellent for hybrid CPU/GPU inference
3. **Zen 5 + AVX-512** - Accelerates CPU-based quantized inference
4. **PCIe 5.0** - Future-proof for next-gen hardware
5. **Separate OS drive** - Easy to experiment with different distros

### Next Steps

1. Install Arch Linux using the guide above
2. Set up ROCm and verify GPU functionality
3. Install Ollama and pull your first model
4. Build your FastAPI + LangGraph application
5. Set up monitoring and backups
6. Start taking on freelance AI projects!

---

*This guide is tailored to your specific hardware and requirements. Update as your needs evolve.*
