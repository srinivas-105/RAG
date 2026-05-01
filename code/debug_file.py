#!/usr/bin/env python3
"""Debug script to check file existence."""
import os

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"Debug script dir: {_CODE_DIR}")

print(f"\n=== Checking file directly ===")
test_path = os.path.join(_CODE_DIR, "Retriever.py")
print(f"os.path.exists({test_path}): {os.path.exists(test_path)}")

print(f"\n=== List all files in dir ===")
for f in os.listdir(_CODE_DIR):
    full_path = os.path.join(_CODE_DIR, f)
    print(f"  {f}: exists={os.path.exists(full_path)}")

print(f"\n=== Trying lowercase ===")
test_lower = os.path.join(_CODE_DIR, "retriever.py")
print(f"os.path.exists(retriever.py): {os.path.exists(test_lower)}")

print(f"\n=== Realpath check ===")
print(f"os.path.realpath: {os.path.realpath(test_path)}")
