#!/usr/bin/env python3
"""
run.py — Entry-point wrapper.

Run from the project root:
    python run.py

Adds code/ to sys.path so all imports resolve correctly on
any OS (case-sensitive Linux or case-insensitive Windows/macOS).
"""
import sys
import os

# Ensure code/ directory is on sys.path BEFORE importing main
_ROOT     = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.join(_ROOT, "code")

if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

# Also seed numpy here for full reproducibility
import numpy as np
np.random.seed(42)

import main
main.main()