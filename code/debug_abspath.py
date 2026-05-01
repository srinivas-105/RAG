#!/usr/bin/env python3
"""Debug script to check __file__ resolution."""
import os

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"__file__: {__file__}")
print(f"Abspath: {CODE_DIR}")

# List files with exact case
files = os.listdir(CODE_DIR)
print("\n=== All files ===")
for f in files:
    print(f"  '{f}'")

# Check Retriever.py vs retriever.py
import glob
py_files = glob.glob(os.path.join(CODE_DIR, "*.py"))
print("\n=== Glob *.py ===")
for f in py_files:
    print(f"  {f}")
