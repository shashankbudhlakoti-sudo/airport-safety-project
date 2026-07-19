"""
GPU/CUDA setup diagnostic — backend machine pe run karo.
python gpu_check.py
"""

import subprocess
import sys

print("=" * 60)
print("1. NVIDIA GPU Info (nvidia-smi)")
print("=" * 60)
try:
    result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
    print(result.stdout if result.stdout else result.stderr)
except FileNotFoundError:
    print("nvidia-smi not found - NVIDIA driver may not be installed.")
except Exception as e:
    print(f"Error running nvidia-smi: {e}")

print("\n" + "=" * 60)
print("2. onnxruntime-gpu version + available providers")
print("=" * 60)
try:
    import onnxruntime as ort
    print(f"onnxruntime version: {ort.__version__}")
    print(f"Available providers: {ort.get_available_providers()}")
except ImportError:
    print("onnxruntime not installed!")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 60)
print("3. Python / pip package versions")
print("=" * 60)
print(f"Python: {sys.version}")
try:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "show", "onnxruntime-gpu"],
        capture_output=True, text=True
    )
    print(result.stdout if result.stdout else "onnxruntime-gpu not found via pip")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 60)
print("4. CUDA toolkit version (nvcc)")
print("=" * 60)
try:
    result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10)
    print(result.stdout if result.stdout else result.stderr)
except FileNotFoundError:
    print("nvcc not found - CUDA toolkit may not be installed / not in PATH.")
except Exception as e:
    print(f"Error: {e}")