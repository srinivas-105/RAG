#!/usr/bin/env python3
"""Wrapper — ensures code/ directory is on sys.path before running main."""
import sys, os
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
import main
main.main()