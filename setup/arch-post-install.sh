#!/bin/bash
# Arch Linux Post-Installation Script for AI Workstation
# Run as regular user (not root), sudo will be used where needed
#
# Usage: chmod +x arch-post-install.sh && ./arch-post-install.sh

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    log_error "Please run as regular user, not root"
    exit 1
fi

# ============================================================================
# PHASE 1: System Update & Essential Packages
# ============================================================================
log_info "Phase 1: System update and essential packages..."

sudo pacman -Syu --noconfirm

# Base development
sudo pacman -S --needed --noconfirm \
    base-devel git git-lfs cmake ninja meson \
    python python-pip python-setuptools \
    curl wget aria2 rsync \
    unzip p7zip \
    man-db man-pages

log_success "Base packages installed"

# ============================================================================
# PHASE 2: Install AUR Helper (paru)
# ============================================================================
log_info "Phase 2: Installing paru (AUR helper)..."

if ! command -v paru &> /dev/null; then
    cd /tmp
    git clone https://aur.archlinux.org/paru.git
    cd paru
    makepkg -si --noconfirm
    cd ~
    rm -rf /tmp/paru
    log_success "paru installed"
else
    log_info "paru already installed"
fi

# ============================================================================
# PHASE 3: ROCm & GPU Packages
# ============================================================================
log_info "Phase 3: Installing ROCm and GPU packages..."

sudo pacman -S --needed --noconfirm \
    rocm-hip-sdk \
    rocm-ml-sdk \
    rocm-opencl-sdk \
    vulkan-radeon \
    lib32-vulkan-radeon \
    mesa \
    lib32-mesa

# Add user to video group
sudo usermod -aG video $USER
sudo usermod -aG render $USER 2>/dev/null || true

log_success "ROCm packages installed"

# ============================================================================
# PHASE 4: Container & Virtualization
# ============================================================================
log_info "Phase 4: Installing container tools..."

sudo pacman -S --needed --noconfirm \
    podman \
    podman-compose \
    buildah \
    skopeo \
    fuse-overlayfs

# Setup rootless containers
mkdir -p ~/.config/containers

cat > ~/.config/containers/storage.conf << 'EOF'
[storage]
driver = "overlay"
graphroot = "/data/containers/storage"
runroot = "/run/user/1000/containers"

[storage.options.overlay]
mount_program = "/usr/bin/fuse-overlayfs"
EOF

cat > ~/.config/containers/registries.conf << 'EOF'
unqualified-search-registries = ["docker.io", "ghcr.io", "quay.io"]
EOF

log_success "Container tools installed"

# ============================================================================
# PHASE 5: Terminal & Shell Tools
# ============================================================================
log_info "Phase 5: Installing terminal tools..."

sudo pacman -S --needed --noconfirm \
    zsh \
    starship \
    tmux \
    fzf \
    ripgrep \
    fd \
    bat \
    eza \
    zoxide \
    htop \
    btop \
    nvtop \
    jq \
    yq

log_success "Terminal tools installed"

# ============================================================================
# PHASE 6: AUR Packages
# ============================================================================
log_info "Phase 6: Installing AUR packages..."

paru -S --needed --noconfirm \
    ollama-rocm \
    github-cli \
    visual-studio-code-bin

log_success "AUR packages installed"

# ============================================================================
# PHASE 7: Python Environment Setup
# ============================================================================
log_info "Phase 7: Setting up Python environment..."

# Install uv
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    log_success "uv installed"
else
    log_info "uv already installed"
fi

# Install pyenv
if [ ! -d "$HOME/.pyenv" ]; then
    curl https://pyenv.run | bash
    log_success "pyenv installed"
else
    log_info "pyenv already installed"
fi

# ============================================================================
# PHASE 8: Directory Structure
# ============================================================================
log_info "Phase 8: Creating directory structure..."

mkdir -p /data/{models,datasets,containers,projects,logs,scratch}
mkdir -p /data/models/{huggingface,ollama,gguf,torch}
mkdir -p ~/.config/systemd/user

log_success "Directory structure created"

# ============================================================================
# PHASE 9: Shell Configuration
# ============================================================================
log_info "Phase 9: Configuring shell..."

# Backup existing configs
[ -f ~/.zshrc ] && cp ~/.zshrc ~/.zshrc.backup.$(date +%Y%m%d)

cat > ~/.zshrc << 'ZSHRC'
# AI Workstation ZSH Configuration

# History
HISTSIZE=100000
SAVEHIST=100000
HISTFILE=~/.zsh_history
setopt SHARE_HISTORY
setopt HIST_IGNORE_DUPS
setopt HIST_IGNORE_SPACE

# Key bindings
bindkey -e
bindkey '^[[A' history-search-backward
bindkey '^[[B' history-search-forward

# Aliases
alias ls='eza --icons'
alias ll='eza -la --icons --git'
alias la='eza -a --icons'
alias lt='eza --tree --icons'
alias cat='bat'
alias grep='rg'
alias find='fd'

# Git aliases
alias gs='git status'
alias ga='git add'
alias gc='git commit'
alias gp='git push'
alias gl='git log --oneline -20'
alias gd='git diff'

# AI/ML aliases
alias ollama-start='systemctl --user start ollama'
alias ollama-stop='systemctl --user stop ollama'
alias ollama-status='systemctl --user status ollama'
alias gpu-mon='watch -n1 "rocm-smi --showmeminfo vram --showtemp"'
alias gpu-info='rocm-smi'

# Environment Variables
export EDITOR=vim
export VISUAL=code

# Python/ML Environment
export HF_HOME="/data/models/huggingface"
export TRANSFORMERS_CACHE="/data/models/huggingface/hub"
export TORCH_HOME="/data/models/torch"
export UV_CACHE_DIR="/data/containers/uv-cache"

# ROCm Configuration
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100
export GPU_MAX_HEAP_SIZE=100
export GPU_MAX_ALLOC_PERCENT=100

# pyenv
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
if command -v pyenv &> /dev/null; then
    eval "$(pyenv init -)"
fi

# uv
if [ -f "$HOME/.cargo/env" ]; then
    source "$HOME/.cargo/env"
fi

# Local bin
export PATH="$HOME/.local/bin:$PATH"

# Initialize tools
eval "$(starship init zsh)"
eval "$(zoxide init zsh)"

# FZF
source /usr/share/fzf/key-bindings.zsh 2>/dev/null
source /usr/share/fzf/completion.zsh 2>/dev/null

# Welcome message
echo "🚀 AI Workstation Ready"
echo "GPU: $(rocm-smi --showproductname 2>/dev/null | grep 'Card' | head -1 || echo 'Not detected')"
ZSHRC

log_success "Shell configured"

# ============================================================================
# PHASE 10: Systemd Services
# ============================================================================
log_info "Phase 10: Setting up systemd services..."

# Ollama user service
mkdir -p ~/.config/systemd/user

cat > ~/.config/systemd/user/ollama.service << 'EOF'
[Unit]
Description=Ollama LLM Server
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/ollama serve
Restart=always
RestartSec=5
Environment="OLLAMA_MODELS=/data/models/ollama"
Environment="HSA_OVERRIDE_GFX_VERSION=11.0.0"
Environment="OLLAMA_NUM_PARALLEL=2"
Environment="OLLAMA_MAX_LOADED_MODELS=2"

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable ollama

log_success "Systemd services configured"

# ============================================================================
# PHASE 11: Kernel Parameters
# ============================================================================
log_info "Phase 11: Configuring kernel parameters..."

sudo tee /etc/sysctl.d/99-ai-workloads.conf > /dev/null << 'EOF'
# AI Workstation Kernel Parameters

# Memory management
vm.swappiness=10
vm.dirty_ratio=20
vm.dirty_background_ratio=5
vm.vfs_cache_pressure=50

# Network
net.core.somaxconn=65535
net.core.netdev_max_backlog=65535

# Shared memory
kernel.shmmax=68719476736
kernel.shmall=4294967296

# File descriptors
fs.file-max=2097152
fs.inotify.max_user_watches=524288
EOF

sudo sysctl -p /etc/sysctl.d/99-ai-workloads.conf

log_success "Kernel parameters configured"

# ============================================================================
# PHASE 12: Final Setup
# ============================================================================
log_info "Phase 12: Final setup..."

# Set zsh as default shell
if [ "$SHELL" != "/bin/zsh" ]; then
    chsh -s /bin/zsh
    log_success "Default shell changed to zsh"
fi

# Enable user lingering for systemd user services
sudo loginctl enable-linger $USER

log_success "Setup complete!"

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "=========================================="
echo "       AI Workstation Setup Complete     "
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Log out and log back in (for group changes)"
echo "2. Start Ollama: systemctl --user start ollama"
echo "3. Pull models: ollama pull qwen2.5:32b"
echo "4. Test GPU: python -c \"import torch; print(torch.cuda.is_available())\""
echo ""
echo "Important locations:"
echo "- Models: /data/models"
echo "- Projects: /data/projects"
echo "- Containers: /data/containers"
echo ""
echo "ROCm verification:"
echo "  rocm-smi"
echo "  rocminfo"
echo ""
