#!/usr/bin/env python3
"""Debug script to check import using importlib."""
import importlib.util
import os

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"Code dir: {_CODE_DIR}")

retriever_path = os.path.join(_CODE_DIR, "Retriever.py")
print(f"Retriever.py exists: {os.path.exists(retriever_path)}")

# Try importing via spec
spec = importlib.util.spec_from_file_location("retriever", retriever_path)
print(f"Spec: {spec}")

if spec and spec.loader:
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"Loaded module: {module}")
    print("SUCCESS!")
else:
    print("Could not create spec/loader")
