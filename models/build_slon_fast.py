"""Compile models/slon_fast.cpp into models/libslon_fast.so (pure C++, <1s build)."""
import os
import subprocess

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(MODELS_DIR, "slon_fast.cpp")
OUT = os.path.join(MODELS_DIR, "libslon_fast.so")

cmd = [
    "g++", "-O3", "-march=x86-64-v3", "-fno-math-errno", "-std=c++17",
    "-shared", "-fPIC", SRC, "-o", OUT,
]
print("Running:", " ".join(cmd), flush=True)
subprocess.check_call(cmd)
print("Built successfully:", OUT, flush=True)
