#!/bin/bash
# Download Hugging Face models to /data/models/
# Usage: ./download_model.sh <model_name> [revision]

set -e

MODEL_NAME=${1:-""}
REVISION=${2:-"main"}

if [ -z "$MODEL_NAME" ]; then
    echo "Usage: $0 <model_name> [revision]"
    echo "Example: $0 meta-llama/Llama-2-7b-chat-hf"
    exit 1
fi

MODEL_DIR="/data/models/$(basename $MODEL_NAME)"

echo "Downloading model: $MODEL_NAME"
echo "Target directory: $MODEL_DIR"
echo "Revision: $REVISION"

# Install huggingface-hub if not available
if ! command -v huggingface-cli &> /dev/null; then
    echo "Installing huggingface-hub..."
    uv pip install huggingface-hub
fi

# Download model
huggingface-cli download \
    $MODEL_NAME \
    --local-dir $MODEL_DIR \
    --local-dir-use-symlinks False \
    --revision $REVISION

echo "Model downloaded successfully to $MODEL_DIR"

# For GGUF models, use different approach
if [[ "$MODEL_NAME" == *"gguf"* ]] || [[ "$MODEL_NAME" == *"GGUF"* ]]; then
    echo "Note: GGUF models should be downloaded from Hugging Face or converted using llama.cpp"
fi
