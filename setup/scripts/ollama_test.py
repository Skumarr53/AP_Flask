#!/usr/bin/env python3
"""
Ollama Test Script
Tests Ollama installation and inference capabilities

Usage:
    python ollama_test.py
    python ollama_test.py --model qwen2.5:32b
    python ollama_test.py --benchmark
"""

import argparse
import time
import sys
import json
from typing import Optional, Generator


def check_ollama_server(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama server is running."""
    print("\n" + "=" * 60)
    print("🦙 Checking Ollama Server")
    print("=" * 60)
    
    try:
        import httpx
        
        response = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        if response.status_code == 200:
            data = response.json()
            models = data.get("models", [])
            print(f"✅ Ollama server is running at {base_url}")
            print(f"✅ Installed models: {len(models)}")
            
            if models:
                print("\n   Available models:")
                for model in models:
                    name = model.get("name", "unknown")
                    size = model.get("size", 0) / 1e9
                    print(f"   - {name} ({size:.2f} GB)")
            else:
                print("\n   ⚠️  No models installed. Pull one with:")
                print("      ollama pull qwen2.5:32b")
            
            return len(models) > 0
        else:
            print(f"❌ Server returned status {response.status_code}")
            return False
            
    except ImportError:
        print("❌ httpx not installed. Install with: pip install httpx")
        return False
    except Exception as e:
        print(f"❌ Cannot connect to Ollama: {e}")
        print("\n   Start Ollama with:")
        print("   systemctl --user start ollama")
        print("   # or")
        print("   ollama serve")
        return False


def test_inference(
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434"
) -> bool:
    """Test basic inference."""
    print("\n" + "=" * 60)
    print(f"🧪 Testing Inference with {model}")
    print("=" * 60)
    
    try:
        import httpx
        
        prompt = "Write a haiku about machine learning."
        print(f"\n📝 Prompt: {prompt}")
        print("\n🤖 Response:")
        
        start_time = time.time()
        
        response = httpx.post(
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 100,
                }
            },
            timeout=120.0
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            text = data.get("response", "")
            eval_count = data.get("eval_count", 0)
            eval_duration = data.get("eval_duration", 0) / 1e9  # nanoseconds to seconds
            
            print(f"   {text.strip()}")
            print(f"\n📊 Statistics:")
            print(f"   - Total time: {elapsed:.2f}s")
            print(f"   - Tokens generated: {eval_count}")
            if eval_duration > 0:
                print(f"   - Tokens/second: {eval_count/eval_duration:.2f}")
            
            return True
        else:
            print(f"❌ Inference failed: {response.status_code}")
            print(f"   {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_streaming(
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434"
) -> bool:
    """Test streaming inference."""
    print("\n" + "=" * 60)
    print(f"🌊 Testing Streaming Inference with {model}")
    print("=" * 60)
    
    try:
        import httpx
        
        prompt = "Explain what a transformer neural network is in simple terms."
        print(f"\n📝 Prompt: {prompt}")
        print("\n🤖 Response (streaming):")
        
        start_time = time.time()
        tokens = 0
        
        with httpx.stream(
            "POST",
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 200,
                }
            },
            timeout=120.0
        ) as response:
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    text = data.get("response", "")
                    print(text, end="", flush=True)
                    if text:
                        tokens += 1
        
        elapsed = time.time() - start_time
        print(f"\n\n📊 Statistics:")
        print(f"   - Total time: {elapsed:.2f}s")
        print(f"   - Approximate tokens: {tokens}")
        print(f"   - Tokens/second: {tokens/elapsed:.2f}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def run_benchmark(
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434"
) -> None:
    """Run inference benchmarks."""
    print("\n" + "=" * 60)
    print(f"⚡ Running Benchmarks with {model}")
    print("=" * 60)
    
    try:
        import httpx
        
        # Benchmark prompts
        prompts = [
            ("Short", "What is 2+2?"),
            ("Medium", "Explain the concept of recursion in programming."),
            ("Long", "Write a detailed explanation of how large language models work, including the transformer architecture, attention mechanisms, and training process."),
            ("Code", "Write a Python function to find all prime numbers up to n using the Sieve of Eratosthenes."),
        ]
        
        print(f"\n{'Prompt Type':<12} {'Input Len':<12} {'Output Len':<12} {'Time (s)':<12} {'Tok/s':<10}")
        print("-" * 60)
        
        for name, prompt in prompts:
            try:
                start = time.time()
                
                response = httpx.post(
                    f"{base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "num_predict": 256,
                        }
                    },
                    timeout=120.0
                )
                
                elapsed = time.time() - start
                
                if response.status_code == 200:
                    data = response.json()
                    output_tokens = data.get("eval_count", 0)
                    eval_duration = data.get("eval_duration", 1) / 1e9
                    tps = output_tokens / eval_duration if eval_duration > 0 else 0
                    
                    print(f"{name:<12} {len(prompt):<12} {output_tokens:<12} {elapsed:<12.2f} {tps:<10.1f}")
                else:
                    print(f"{name:<12} {'FAILED':<40}")
                    
            except Exception as e:
                print(f"{name:<12} {'ERROR':<40}")
        
    except Exception as e:
        print(f"❌ Benchmark error: {e}")


def test_embeddings(
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434"
) -> bool:
    """Test embedding generation (if supported)."""
    print("\n" + "=" * 60)
    print(f"🔢 Testing Embeddings")
    print("=" * 60)
    
    try:
        import httpx
        
        text = "Machine learning is a subset of artificial intelligence."
        
        response = httpx.post(
            f"{base_url}/api/embeddings",
            json={
                "model": model,
                "prompt": text,
            },
            timeout=30.0
        )
        
        if response.status_code == 200:
            data = response.json()
            embedding = data.get("embedding", [])
            print(f"✅ Generated embedding with {len(embedding)} dimensions")
            print(f"   First 5 values: {embedding[:5]}")
            return True
        else:
            print(f"⚠️  Embeddings not supported or failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"⚠️  Embeddings test skipped: {e}")
        return False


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


def main():
    parser = argparse.ArgumentParser(description="Ollama Test Script")
    parser.add_argument("--model", default="qwen2.5:7b", help="Model to test")
    parser.add_argument("--url", default="http://localhost:11434", help="Ollama API URL")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmarks")
    parser.add_argument("--no-streaming", action="store_true", help="Skip streaming test")
    args = parser.parse_args()
    
    print("🦙 Ollama Test Script")
    print("=" * 60)
    
    results = {}
    
    # Check server
    has_models = check_ollama_server(args.url)
    results["Server Running"] = has_models
    
    if not has_models:
        print("\n⚠️  No models available. Skipping inference tests.")
        print("   Pull a model with: ollama pull qwen2.5:7b")
        print_summary(results)
        return 1
    
    # Inference test
    results["Basic Inference"] = test_inference(args.model, args.url)
    
    # Streaming test
    if not args.no_streaming and results["Basic Inference"]:
        results["Streaming"] = test_streaming(args.model, args.url)
    
    # Embeddings test
    test_embeddings(args.model, args.url)
    
    # Benchmarks
    if args.benchmark and results.get("Basic Inference", False):
        run_benchmark(args.model, args.url)
    
    # Summary
    print_summary(results)
    
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
