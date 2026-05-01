#!/usr/bin/env python3
"""Debug script to check Python path resolution."""
import sys
import os

print("=== Python sys.path ===")
for p in sys.path:
    print(f"  {p}")

print(f"\n=== CWD ===")
print(f"  {os.getcwd()}")

print("\n=== Trying to import retriever ===")
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"  Inserting into sys.path: {_CODE_DIR}")

if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
    
print("\n=== sys.path after modification ===")
for p in sys.path:
    print(f"  {p}")

print("\n=== Files in _CODE_DIR ===")
for f in os.listdir(_CODE_DIR):
    print(f"  {f}")

print("\n=== Import attempt ===")
try:
    import retriever
    print("Success!")
except Exception as e:
    print(f"Failed: {e}")
