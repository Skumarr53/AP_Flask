# AI Workstation Setup Files

Configuration files and scripts for setting up your high-end AI workstation.

## 📁 Directory Structure

```
setup/
├── README.md                    # This file
├── arch-post-install.sh         # Automated post-installation script
├── requirements-ai-core.txt     # Core AI/ML Python packages
├── requirements-dev.txt         # Development tools
├── compose-ai-stack.yaml        # Podman/Docker compose for AI services
├── litellm-config.yaml          # LiteLLM API gateway config
├── prometheus.yml               # Prometheus monitoring config
├── sysctl-ai-workloads.conf     # Kernel parameters
├── starship.toml                # Shell prompt configuration
├── grub-cmdline.txt             # GRUB kernel parameters
├── scripts/
│   ├── gpu_test.py              # GPU verification script
│   └── ollama_test.py           # Ollama inference test
└── templates/
    └── fastapi-llm/             # FastAPI + LangGraph project template
        ├── pyproject.toml
        ├── .env.example
        ├── README.md
        └── src/ai_api/...
```

## 🚀 Quick Start

### 1. Install Arch Linux

Follow the installation guide in `AI_SYSTEM_ARCHITECTURE_GUIDE.md` or use the standard Arch installation process.

### 2. Run Post-Install Script

```bash
# After first login
chmod +x arch-post-install.sh
./arch-post-install.sh
```

This script will:
- Update system packages
- Install paru (AUR helper)
- Install ROCm and GPU packages
- Install container tools (Podman)
- Install terminal tools (zsh, starship, etc.)
- Install Ollama
- Configure shell environment
- Set up systemd services
- Configure kernel parameters

### 3. Reboot and Test GPU

```bash
# Reboot to apply group changes
sudo reboot

# After reboot, test GPU
python scripts/gpu_test.py
```

### 4. Start AI Services

```bash
# Start Ollama
systemctl --user start ollama

# Pull a model
ollama pull qwen2.5:32b

# Test inference
python scripts/ollama_test.py
```

### 5. Start Full AI Stack (Optional)

```bash
# Start all services with Podman
podman-compose -f compose-ai-stack.yaml up -d

# Access:
# - Ollama API: http://localhost:11434
# - Open WebUI: http://localhost:3000
# - LiteLLM: http://localhost:4000
# - Grafana: http://localhost:3001
```

## 📋 Configuration Files

### Kernel Parameters

```bash
# Install sysctl config
sudo cp sysctl-ai-workloads.conf /etc/sysctl.d/99-ai-workloads.conf
sudo sysctl -p /etc/sysctl.d/99-ai-workloads.conf
```

### GRUB Configuration

```bash
# Edit GRUB config
sudo vim /etc/default/grub

# Add parameters from grub-cmdline.txt to GRUB_CMDLINE_LINUX_DEFAULT

# Regenerate GRUB config
sudo grub-mkconfig -o /boot/grub/grub.cfg
```

### Shell Prompt (Starship)

```bash
# Install starship config
mkdir -p ~/.config
cp starship.toml ~/.config/starship.toml
```

## 🧪 Test Scripts

### GPU Test

```bash
# Basic test
python scripts/gpu_test.py

# With benchmarks
python scripts/gpu_test.py --benchmark

# Stress test (5 minutes)
python scripts/gpu_test.py --stress 5
```

### Ollama Test

```bash
# Basic test
python scripts/ollama_test.py

# With specific model
python scripts/ollama_test.py --model qwen2.5:32b

# With benchmarks
python scripts/ollama_test.py --benchmark
```

## 📦 Python Requirements

### Create Virtual Environment

```bash
# Using uv (recommended)
uv venv
source .venv/bin/activate

# Install AI packages
uv pip install -r requirements-ai-core.txt

# Install dev tools
uv pip install -r requirements-dev.txt
```

### Using pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ai-core.txt
```

## 🏗️ Project Templates

### FastAPI + LangGraph

```bash
# Copy template to your projects directory
cp -r templates/fastapi-llm /data/projects/my-ai-api
cd /data/projects/my-ai-api

# Setup
uv sync
cp .env.example .env

# Run
uv run uvicorn ai_api.main:app --reload
```

## 🔧 Troubleshooting

### GPU Not Detected

1. Check ROCm installation:
   ```bash
   rocm-smi
   rocminfo
   ```

2. Verify user is in video group:
   ```bash
   groups
   # Should include 'video'
   ```

3. Check HSA version override:
   ```bash
   echo $HSA_OVERRIDE_GFX_VERSION
   # Should be 11.0.0 for R9700
   ```

4. Reinstall PyTorch with ROCm:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/rocm6.2 --force-reinstall
   ```

### Ollama Connection Refused

1. Check if Ollama is running:
   ```bash
   systemctl --user status ollama
   ```

2. Start Ollama:
   ```bash
   systemctl --user start ollama
   ```

3. Check logs:
   ```bash
   journalctl --user -u ollama -f
   ```

### Out of Memory Errors

1. Check VRAM usage:
   ```bash
   rocm-smi --showmeminfo vram
   ```

2. Use a smaller model or quantized version:
   ```bash
   ollama pull qwen2.5:7b-instruct-q4_K_M
   ```

3. Increase swap:
   ```bash
   sudo swapon --show
   # Consider adding more swap if needed
   ```

## 📚 Documentation

- **Main Guide**: `../AI_SYSTEM_ARCHITECTURE_GUIDE.md`
- **Arch Wiki - ROCm**: https://wiki.archlinux.org/title/AMDGPU#ROCm
- **Ollama**: https://ollama.ai/
- **vLLM**: https://docs.vllm.ai/
- **LangGraph**: https://langchain-ai.github.io/langgraph/

## 🎯 Recommended Models for 32GB VRAM

| Model | Command | VRAM | Use Case |
|-------|---------|------|----------|
| Qwen 2.5 32B | `ollama pull qwen2.5:32b` | ~32GB | General purpose |
| Qwen 2.5 72B Q4 | `ollama pull qwen2.5:72b-instruct-q4_K_M` | ~40GB* | Best quality |
| DeepSeek Coder V2 | `ollama pull deepseek-coder-v2:16b` | ~16GB | Coding |
| Codestral | `ollama pull codestral:22b` | ~22GB | Coding |
| Llama 3.2 Vision | `ollama pull llama3.2:11b-vision` | ~22GB | Multimodal |

*Uses CPU offloading for layers that don't fit in VRAM

## 📝 License

MIT - Use freely for your AI workstation setup.
