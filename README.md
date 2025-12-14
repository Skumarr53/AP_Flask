# AI Research & LLM Inference System Setup

Complete setup guide and scripts for building a high-performance AI research workstation optimized for LLM inference, local development, and production deployment.

## 📋 What's Included

### Documentation
- **`AI_SYSTEM_SETUP_GUIDE.md`** - Comprehensive 10-section guide covering:
  - Linux distribution comparison (Arch vs alternatives)
  - Complete AI/ML software stack recommendations
  - System-level optimization and tuning
  - Multi-GPU scalability planning
  - Production deployment strategies

- **`QUICK_START.md`** - Step-by-step quick start guide for immediate setup

### Setup Scripts
- **`setup_scripts/01_initial_setup.sh`** - Initial Arch Linux system configuration
  - Installs GPU drivers, CUDA, Docker
  - Sets up development environment
  - Configures kernel parameters
  - Creates directory structure

- **`setup_scripts/02_install_ai_stack.sh`** - Python AI/ML stack installation
  - PyTorch with CUDA
  - LLM inference engines (vLLM, llama.cpp)
  - FastAPI, LangGraph
  - Development tools

### Example Applications
- **`examples/fastapi_vllm_server.py`** - Production-ready FastAPI server with vLLM backend
- **`examples/fastapi_langgraph_server.py`** - FastAPI + LangGraph agent example
- **`examples/docker-compose.yml`** - Complete Docker stack (vLLM, FastAPI, Prometheus, Grafana)
- **`examples/download_model.sh`** - Script to download Hugging Face models

### System Configuration
- **`examples/systemd/`** - Systemd service files for production deployment
- **`examples/prometheus.yml`** - Prometheus monitoring configuration

## 🚀 Quick Start

1. **Install Arch Linux** on your 256GB SSD
2. **Mount 2TB SSD** at `/data`
3. **Run setup scripts:**
   ```bash
   ./setup_scripts/01_initial_setup.sh
   # Reboot
   ./setup_scripts/02_install_ai_stack.sh
   ```
4. **Follow QUICK_START.md** for detailed steps

## 🎯 Key Recommendations Summary

### Operating System
**Arch Linux** - Best fit for your profile:
- Cutting-edge packages (latest CUDA, AI libraries)
- Minimal overhead, maximum performance
- AUR provides access to bleeding-edge tools
- Full control for kernel/GPU tuning

### Python Environment
**uv + pyenv** - Modern, fast:
- uv: 10-100x faster than pip/conda
- pyenv: Multiple Python versions
- mamba: Backup for complex dependencies

### LLM Inference Stack
**Learning Path:**
1. Start: **llama.cpp + GGUF** (quantized models, easy to use)
2. Graduate: **vLLM** (production serving, full precision)

### API Framework
**FastAPI + LangGraph** (as you prefer):
- FastAPI: Modern, fast, production-ready
- LangGraph: Stateful agent workflows
- REST APIs with streaming support

### Containerization
**Docker** (primary):
- Industry standard
- Best ecosystem support
- GPU support via nvidia-container-toolkit

**Podman** (consider for production):
- Rootless containers
- Better security for multi-user

## 📁 Directory Structure

After setup, your system will have:

```
/
├── / (256GB SSD)
│   └── /home/youruser/
│       ├── projects/          # Your code
│       └── .local/bin/        # uv, etc.
│
└── /data (2TB SSD)
    ├── models/                # LLM models
    ├── datasets/              # Training data
    ├── checkpoints/           # Model checkpoints
    └── cache/                 # Hugging Face cache
```

## 🔧 System Optimizations Included

- **Kernel tuning**: Shared memory, network buffers, file descriptors
- **GPU optimization**: Latest NVIDIA drivers, CUDA toolkit
- **Filesystem**: `noatime` mounts for performance
- **Resource limits**: Increased file descriptors and processes
- **Monitoring**: btop, nvtop, Prometheus, Grafana

## 📊 Expected Performance

**GGUF Quantized (llama.cpp):**
- Llama 2 7B Q4: ~50-100 tokens/sec
- Llama 2 13B Q4: ~30-60 tokens/sec

**Full Precision (vLLM):**
- Llama 2 7B fp16: ~100-200 tokens/sec
- Llama 2 13B fp16: ~50-100 tokens/sec

## 🔄 Future Scalability

- **Multi-GPU**: vLLM tensor parallelism ready
- **Production**: Docker Compose, systemd services included
- **Monitoring**: Prometheus + Grafana stack
- **Isolation**: Docker containers per project/client

## 📚 Learning Path

1. **Week 1**: Get familiar with llama.cpp and GGUF models
2. **Week 2**: Learn vLLM and production serving
3. **Week 3**: Build FastAPI applications with LangGraph
4. **Week 4**: Optimize performance and set up monitoring

## 🛠️ Customization

All scripts and configurations are designed to be:
- **Modifiable**: Edit paths, versions, settings as needed
- **Modular**: Use only what you need
- **Documented**: Comments explain each step

## 📖 Documentation Files

- **AI_SYSTEM_SETUP_GUIDE.md** - Complete technical guide
- **QUICK_START.md** - Step-by-step setup instructions
- **This README.md** - Overview and quick reference

## ⚠️ Important Notes

1. **Backup**: Always backup before major changes
2. **Hardware**: Ensure GPU drivers are installed before running AI workloads
3. **Models**: Large models require significant disk space (plan accordingly)
4. **Testing**: Test with small models first before downloading large ones

## 🆘 Troubleshooting

Common issues and solutions are documented in:
- `QUICK_START.md` - Common Issues & Solutions section
- `AI_SYSTEM_SETUP_GUIDE.md` - Troubleshooting section

## 📞 Next Steps

1. Read `AI_SYSTEM_SETUP_GUIDE.md` for complete understanding
2. Follow `QUICK_START.md` for installation
3. Customize configurations for your specific needs
4. Start experimenting with models and APIs

---

**Built for:** Advanced ML Engineers | Arch Linux Power Users | AI Research & Production

**Optimized for:** GPU-heavy workloads | LLM inference | Multi-GPU expansion | Production deployment
