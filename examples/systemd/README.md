# Systemd Service Files

These service files allow you to run your AI services as system services, ensuring they start on boot and restart automatically on failure.

## Installation

1. Copy the service file to `/etc/systemd/system/`:

```bash
sudo cp vllm-api.service /etc/systemd/system/vllm-api@yourusername.service
```

2. Edit the service file to match your setup:
   - Replace `%i` with your username (or use `@yourusername` in filename)
   - Update `MODEL_PATH` to your actual model path
   - Update `CUDA_VISIBLE_DEVICES` if using different GPU
   - Update paths to match your installation

3. Reload systemd and enable the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable vllm-api@yourusername.service
sudo systemctl start vllm-api@yourusername.service
```

## Usage

```bash
# Start service
sudo systemctl start vllm-api@yourusername

# Stop service
sudo systemctl stop vllm-api@yourusername

# Check status
sudo systemctl status vllm-api@yourusername

# View logs
sudo journalctl -u vllm-api@yourusername -f

# Restart service
sudo systemctl restart vllm-api@yourusername
```

## Customization

Edit the service file to:
- Change environment variables
- Adjust resource limits
- Modify restart behavior
- Add pre/post scripts
