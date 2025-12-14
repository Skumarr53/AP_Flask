#!/bin/bash
# Initial Arch Linux Setup Script for AI/ML Workstation
# Run this after base Arch installation

set -e

echo "=== Arch Linux AI/ML Setup Script ==="
echo "This script will install essential packages and configure your system"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if running as root
if [ "$EUID" -eq 0 ]; then 
   echo -e "${RED}Please do not run as root. Run as your user account.${NC}"
   exit 1
fi

echo -e "${GREEN}Step 1: Updating system...${NC}"
sudo pacman -Syu --noconfirm

echo -e "${GREEN}Step 2: Installing base development packages...${NC}"
sudo pacman -S --noconfirm \
    base-devel \
    git \
    rust \
    python \
    python-pip \
    go \
    nodejs npm \
    neovim \
    zsh \
    tmux \
    curl \
    wget \
    jq \
    yq \
    ripgrep \
    fd \
    bat \
    exa \
    htop \
    btop \
    tree

echo -e "${GREEN}Step 3: Installing GPU drivers...${NC}"
echo "Installing NVIDIA drivers (nvidia-dkms for custom kernels)"
sudo pacman -S --noconfirm \
    nvidia-dkms \
    nvidia-utils \
    nvidia-settings \
    nvidia-prime

echo -e "${GREEN}Step 4: Installing AUR helper (paru)...${NC}"
if ! command -v paru &> /dev/null; then
    cd /tmp
    git clone https://aur.archlinux.org/paru.git
    cd paru
    makepkg -si --noconfirm
    cd ~
else
    echo "paru already installed"
fi

echo -e "${GREEN}Step 5: Installing CUDA toolkit from AUR...${NC}"
paru -S --noconfirm cuda cudnn

echo -e "${GREEN}Step 6: Installing Docker...${NC}"
sudo pacman -S --noconfirm docker docker-compose
sudo systemctl enable --now docker
sudo usermod -aG docker $USER

echo -e "${GREEN}Step 7: Installing NVIDIA Container Toolkit...${NC}"
paru -S --noconfirm nvidia-container-toolkit
sudo systemctl restart docker

echo -e "${GREEN}Step 8: Installing uv (fast Python package manager)...${NC}"
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
else
    echo "uv already installed"
fi

echo -e "${GREEN}Step 9: Installing pyenv...${NC}"
paru -S --noconfirm pyenv
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.zshrc
echo 'command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.zshrc
echo 'eval "$(pyenv init -)"' >> ~/.zshrc

echo -e "${GREEN}Step 10: Creating directory structure...${NC}"
sudo mkdir -p /data/{models,datasets,checkpoints,cache/huggingface,backups}
sudo chown -R $USER:$USER /data

echo -e "${GREEN}Step 11: Setting up environment variables...${NC}"
cat >> ~/.zshrc << 'EOF'

# AI/ML Environment Variables
export HF_HOME=/data/cache/huggingface
export TRANSFORMERS_CACHE=/data/cache/huggingface
export MODEL_DIR=/data/models
export DATA_DIR=/data/datasets
export CHECKPOINT_DIR=/data/checkpoints

# Add local binaries to PATH
export PATH="$HOME/.local/bin:$PATH"
export PATH="$HOME/.cargo/bin:$PATH"
EOF

echo -e "${GREEN}Step 12: Installing GPU monitoring tools...${NC}"
paru -S --noconfirm nvtop
uv pip install --user gpustat

echo -e "${GREEN}Step 13: Configuring kernel parameters...${NC}"
sudo tee /etc/sysctl.d/99-ai-tuning.conf > /dev/null << 'EOF'
# Shared memory for large models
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
EOF

sudo sysctl --system

echo -e "${GREEN}Step 14: Configuring user limits...${NC}"
sudo tee -a /etc/security/limits.conf > /dev/null << 'EOF'

# AI/ML workload limits
* soft nofile 65536
* hard nofile 65536
* soft nproc 32768
* hard nproc 32768
EOF

echo -e "${GREEN}Step 15: Installing Python 3.12 with pyenv...${NC}"
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
pyenv install 3.12
pyenv global 3.12

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "Next steps:"
echo "1. Reboot your system: sudo reboot"
echo "2. Verify GPU: nvidia-smi"
echo "3. Install Python packages: uv pip install torch transformers fastapi"
echo "4. Test Docker GPU: docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi"
echo ""
echo "Important: Log out and log back in (or reboot) for group changes to take effect."
