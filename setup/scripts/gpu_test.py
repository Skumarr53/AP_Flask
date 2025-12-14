#!/usr/bin/env python3
"""
GPU Test Script for AMD Radeon AI PRO R9700
Tests ROCm, PyTorch, and basic compute functionality

Usage:
    python gpu_test.py
    python gpu_test.py --benchmark
    python gpu_test.py --stress
"""

import argparse
import time
import sys
from typing import Optional


def check_rocm_installation() -> bool:
    """Check if ROCm is properly installed."""
    print("\n" + "=" * 60)
    print("🔍 Checking ROCm Installation")
    print("=" * 60)
    
    import subprocess
    
    # Check rocm-smi
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            print("✅ rocm-smi: Available")
            for line in result.stdout.strip().split('\n'):
                if 'Card' in line or 'GPU' in line:
                    print(f"   {line.strip()}")
        else:
            print("❌ rocm-smi: Error")
            return False
    except FileNotFoundError:
        print("❌ rocm-smi: Not found")
        return False
    except subprocess.TimeoutExpired:
        print("⚠️  rocm-smi: Timeout")
    
    # Check rocminfo
    try:
        result = subprocess.run(
            ["rocminfo"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            print("✅ rocminfo: Available")
            # Extract GPU info
            for line in result.stdout.split('\n'):
                if 'Marketing Name' in line or 'Device Type' in line:
                    print(f"   {line.strip()}")
        else:
            print("❌ rocminfo: Error")
    except FileNotFoundError:
        print("❌ rocminfo: Not found")
    except subprocess.TimeoutExpired:
        print("⚠️  rocminfo: Timeout")
    
    return True


def check_pytorch() -> bool:
    """Check PyTorch installation and GPU availability."""
    print("\n" + "=" * 60)
    print("🔥 Checking PyTorch")
    print("=" * 60)
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        
        # Check CUDA (ROCm presents as CUDA)
        cuda_available = torch.cuda.is_available()
        print(f"{'✅' if cuda_available else '❌'} CUDA/ROCm available: {cuda_available}")
        
        if not cuda_available:
            print("\n⚠️  GPU not detected. Possible causes:")
            print("   - ROCm not properly installed")
            print("   - PyTorch not compiled with ROCm support")
            print("   - HSA_OVERRIDE_GFX_VERSION not set correctly")
            print("   - User not in 'video' group")
            return False
        
        # Device info
        device_count = torch.cuda.device_count()
        print(f"✅ Number of GPUs: {device_count}")
        
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            print(f"\n   GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"   - Total Memory: {props.total_memory / 1024**3:.2f} GB")
            print(f"   - Multiprocessors: {props.multi_processor_count}")
            print(f"   - Compute Capability: {props.major}.{props.minor}")
        
        return True
        
    except ImportError:
        print("❌ PyTorch not installed")
        print("   Install with: pip install torch --index-url https://download.pytorch.org/whl/rocm6.2")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_basic_compute_test() -> bool:
    """Run basic GPU compute tests."""
    print("\n" + "=" * 60)
    print("🧮 Running Basic Compute Tests")
    print("=" * 60)
    
    try:
        import torch
        device = torch.device("cuda:0")
        
        # Test 1: Tensor creation
        print("\n1️⃣ Tensor Creation Test")
        x = torch.randn(1000, 1000, device=device)
        print(f"   ✅ Created 1000x1000 tensor on GPU")
        print(f"   - dtype: {x.dtype}")
        print(f"   - device: {x.device}")
        
        # Test 2: Matrix multiplication
        print("\n2️⃣ Matrix Multiplication Test")
        start = time.time()
        for _ in range(100):
            y = torch.matmul(x, x)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        print(f"   ✅ 100x matmul (1000x1000): {elapsed:.3f}s")
        
        # Test 3: Memory allocation
        print("\n3️⃣ Memory Allocation Test")
        sizes = [1, 2, 4, 8, 16, 24, 30]  # GB
        max_allocated = 0
        for size in sizes:
            try:
                # Allocate tensor (size GB)
                elements = (size * 1024**3) // 4  # float32 = 4 bytes
                tensor = torch.empty(elements, dtype=torch.float32, device=device)
                max_allocated = size
                del tensor
                torch.cuda.empty_cache()
                print(f"   ✅ Allocated {size} GB successfully")
            except RuntimeError as e:
                print(f"   ⚠️  Failed to allocate {size} GB")
                break
        
        print(f"\n   Maximum allocated: {max_allocated} GB")
        
        # Test 4: Mixed precision
        print("\n4️⃣ Mixed Precision Test")
        x_fp16 = torch.randn(4096, 4096, device=device, dtype=torch.float16)
        x_bf16 = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
        
        start = time.time()
        y_fp16 = torch.matmul(x_fp16, x_fp16)
        torch.cuda.synchronize()
        fp16_time = time.time() - start
        
        start = time.time()
        y_bf16 = torch.matmul(x_bf16, x_bf16)
        torch.cuda.synchronize()
        bf16_time = time.time() - start
        
        print(f"   ✅ FP16 matmul (4096x4096): {fp16_time*1000:.2f}ms")
        print(f"   ✅ BF16 matmul (4096x4096): {bf16_time*1000:.2f}ms")
        
        # Cleanup
        del x, y, x_fp16, x_bf16, y_fp16, y_bf16
        torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_benchmark() -> None:
    """Run performance benchmarks."""
    print("\n" + "=" * 60)
    print("⚡ Running Performance Benchmarks")
    print("=" * 60)
    
    try:
        import torch
        device = torch.device("cuda:0")
        
        # Benchmark configurations
        configs = [
            ("Small", 1024, 1024, torch.float32),
            ("Medium", 4096, 4096, torch.float32),
            ("Large", 8192, 8192, torch.float32),
            ("XLarge", 16384, 16384, torch.float32),
            ("Medium FP16", 4096, 4096, torch.float16),
            ("Large FP16", 8192, 8192, torch.float16),
            ("Medium BF16", 4096, 4096, torch.bfloat16),
            ("Large BF16", 8192, 8192, torch.bfloat16),
        ]
        
        print(f"\n{'Config':<15} {'Size':<12} {'Time (ms)':<12} {'TFLOPS':<10}")
        print("-" * 50)
        
        for name, m, n, dtype in configs:
            try:
                a = torch.randn(m, n, device=device, dtype=dtype)
                b = torch.randn(n, m, device=device, dtype=dtype)
                
                # Warmup
                for _ in range(5):
                    c = torch.matmul(a, b)
                torch.cuda.synchronize()
                
                # Benchmark
                iterations = 20
                start = time.time()
                for _ in range(iterations):
                    c = torch.matmul(a, b)
                torch.cuda.synchronize()
                elapsed = (time.time() - start) / iterations
                
                # Calculate TFLOPS (2 * M * N * K for matmul)
                flops = 2 * m * n * m
                tflops = flops / elapsed / 1e12
                
                print(f"{name:<15} {m}x{n:<6} {elapsed*1000:<12.2f} {tflops:<10.2f}")
                
                del a, b, c
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                print(f"{name:<15} {'FAILED - OOM':<30}")
        
    except Exception as e:
        print(f"❌ Benchmark error: {e}")


def run_stress_test(duration_minutes: int = 5) -> None:
    """Run GPU stress test for thermal/stability testing."""
    print("\n" + "=" * 60)
    print(f"🔥 Running Stress Test ({duration_minutes} minutes)")
    print("=" * 60)
    print("⚠️  Monitor GPU temperature with: rocm-smi --showtemp")
    print("   Press Ctrl+C to stop early\n")
    
    try:
        import torch
        device = torch.device("cuda:0")
        
        # Create large tensors
        size = 8192
        a = torch.randn(size, size, device=device, dtype=torch.float16)
        b = torch.randn(size, size, device=device, dtype=torch.float16)
        
        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)
        iteration = 0
        
        while time.time() < end_time:
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
            iteration += 1
            
            if iteration % 100 == 0:
                elapsed = time.time() - start_time
                remaining = end_time - time.time()
                mem_allocated = torch.cuda.memory_allocated() / 1024**3
                print(f"   Iteration {iteration}, "
                      f"Elapsed: {elapsed:.0f}s, "
                      f"Remaining: {remaining:.0f}s, "
                      f"GPU Memory: {mem_allocated:.2f} GB")
        
        print(f"\n✅ Stress test completed: {iteration} iterations")
        
    except KeyboardInterrupt:
        print("\n⚠️  Stress test interrupted by user")
    except Exception as e:
        print(f"❌ Stress test error: {e}")


def print_summary(results: dict) -> None:
    """Print test summary."""
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    
    for test, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"   {test}: {status}")
    
    all_passed = all(results.values())
    print("\n" + ("🎉 All tests passed!" if all_passed else "⚠️  Some tests failed"))
    
    if all_passed:
        print("\nYour GPU is ready for AI workloads! 🚀")
        print("\nNext steps:")
        print("  1. Install Ollama: systemctl --user start ollama")
        print("  2. Pull a model: ollama pull qwen2.5:32b")
        print("  3. Start inferencing!")


def main():
    parser = argparse.ArgumentParser(description="GPU Test Script for AI Workstation")
    parser.add_argument("--benchmark", action="store_true", help="Run performance benchmarks")
    parser.add_argument("--stress", type=int, nargs="?", const=5, metavar="MINUTES",
                        help="Run stress test (default: 5 minutes)")
    parser.add_argument("--skip-rocm", action="store_true", help="Skip ROCm installation check")
    args = parser.parse_args()
    
    print("🖥️  AI Workstation GPU Test")
    print("=" * 60)
    
    results = {}
    
    # ROCm check
    if not args.skip_rocm:
        results["ROCm Installation"] = check_rocm_installation()
    
    # PyTorch check
    results["PyTorch"] = check_pytorch()
    
    # Basic compute test
    if results.get("PyTorch", False):
        results["Basic Compute"] = run_basic_compute_test()
        
        # Optional benchmarks
        if args.benchmark:
            run_benchmark()
        
        # Optional stress test
        if args.stress:
            run_stress_test(args.stress)
    
    # Summary
    print_summary(results)
    
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
