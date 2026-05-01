#!/usr/bin/env python3
"""Debug script to check import using exact case."""
import importlib.util
import os

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"Code dir: {_CODE_DIR}")

# Try with exact case 'Retriver.py' (capital R)
retriever_path = os.path.join(_CODE_DIR, "Retriever.py")
print(f"Retriever.py exists: {os.path.exists(retriever_path)}")

# Try importing via spec with exact case name
spec = importlib.util.spec_from_file_location("Retriever", retriever_path)
print(f"Spec name: {spec.name}")

if spec and spec.loader:
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"Loaded module name: {module.__name__}")
    print(f"load_documents: {module.load_documents}")
    print("SUCCESS!")
else:
    print("Could not create spec/loader")
