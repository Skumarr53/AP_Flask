# Quick Start Guide

This guide provides step-by-step instructions to get your AI research system up and running.

## Prerequisites

- Fresh Arch Linux installation on 256GB SSD
- 2TB SSD mounted at `/data`
- NVIDIA GPU with drivers installed
- Internet connection

## Step 1: Run Initial Setup Script

```bash
chmod +x setup_scripts/01_initial_setup.sh
./setup_scripts/01_initial_setup.sh
```

**This will:**
- Install all system packages
- Set up GPU drivers and CUDA
- Install Docker and NVIDIA Container Toolkit
- Install uv and pyenv
- Create directory structure
- Configure kernel parameters

**After completion:** Reboot your system

## Step 2: Verify GPU Installation

After reboot:

```bash
# Check GPU
nvidia-smi

# Check CUDA
nvcc --version

# Test Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

## Step 3: Install AI/ML Stack

```bash
chmod +x setup_scripts/02_install_ai_stack.sh
./setup_scripts/02_install_ai_stack.sh
```

**This will install:**
- PyTorch with CUDA
- Transformers, vLLM, llama-cpp-python
- FastAPI, LangGraph
- Development tools

## Step 4: Download Your First Model

### Option A: GGUF Quantized Model (Recommended for beginners)

```bash
# Install llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
make

# Download a quantized model (example: Llama 2 7B)
cd /data/models
# Use Hugging Face CLI or download manually from TheBloke's repository
huggingface-cli download TheBloke/Llama-2-7B-Chat-GGUF llama-2-7b-chat.Q4_K_M.gguf --local-dir .
```

### Option B: Full Precision Model (for vLLM)

```bash
chmod +x examples/download_model.sh
./examples/download_model.sh meta-llama/Llama-2-7b-chat-hf
```

**Note:** You may need to request access to Llama models on Hugging Face.

## Step 5: Test Inference

### Test with llama.cpp (GGUF)

```python
from llama_cpp import Llama

llm = Llama(
    model_path="/data/models/llama-2-7b-chat.Q4_K_M.gguf",
    n_gpu_layers=35,  # Use GPU
    n_ctx=2048,
)

response = llm("What is machine learning?", max_tokens=100)
print(response["choices"][0]["text"])
```

### Test with vLLM

```python
from vllm import LLM, SamplingParams

llm = LLM(model="/data/models/llama-2-7b-chat-hf")
sampling_params = SamplingParams(temperature=0.7, max_tokens=100)

outputs = llm.generate(["What is AI?"], sampling_params)
print(outputs[0].outputs[0].text)
```

## Step 6: Start FastAPI Server

### Using vLLM Backend

```bash
cd examples
export MODEL_PATH=/data/models/llama-2-7b-chat-hf
python fastapi_vllm_server.py
```

Server will be available at `http://localhost:8000`

### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Chat endpoint
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What is Python?"}
    ]
  }'
```

## Step 7: Use Docker Compose (Optional)

For production-like deployment:

```bash
cd examples

# Edit docker-compose.yml to set correct MODEL_PATH
# Then start services
docker-compose up -d

# Check logs
docker-compose logs -f vllm-server
```

## Step 8: Set Up Monitoring (Optional)

```bash
cd examples
docker-compose up -d prometheus grafana

# Access Grafana at http://localhost:3000
# Default credentials: admin/admin
```

## Common Issues & Solutions

### GPU Not Detected

```bash
# Rebuild kernel modules
sudo mkinitcpio -P

# Check kernel modules
lsmod | grep nvidia

# Reinstall drivers if needed
sudo pacman -S nvidia-dkms
```

### CUDA Out of Memory

- Use quantized models (GGUF Q4/Q5)
- Reduce `max_tokens`
- Lower `gpu_memory_utilization` in vLLM
- Use smaller models

### Docker GPU Access Fails

```bash
# Verify NVIDIA Container Toolkit
nvidia-container-cli --version

# Restart Docker
sudo systemctl restart docker

# Test again
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### Model Download Fails

```bash
# Install Git LFS (for large files)
sudo pacman -S git-lfs
git lfs install

# Use Hugging Face CLI with login
huggingface-cli login
```

## Next Steps

1. **Experiment with different models**: Try Mistral, Mixtral, or other open-source models
2. **Fine-tune models**: Set up training pipeline with your datasets
3. **Build applications**: Use FastAPI + LangGraph for complex AI applications
4. **Scale up**: Add more GPUs and configure tensor parallelism
5. **Production deployment**: Set up reverse proxy, monitoring, and logging

## Recommended Learning Path

1. **Week 1**: Get familiar with llama.cpp and GGUF models
2. **Week 2**: Learn vLLM and production serving
3. **Week 3**: Build FastAPI applications with LangGraph
4. **Week 4**: Optimize performance and set up monitoring

## Resources

- [vLLM Documentation](https://docs.vllm.ai/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Arch Linux Wiki](https://wiki.archlinux.org/)
- [Hugging Face Models](https://huggingface.co/models)

---

**Need help?** Check the main guide: `AI_SYSTEM_SETUP_GUIDE.md`
