#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pipeline.py  |  Root entrypoint for running the Hybrid DBN-Transformer pipeline
"""

import sys
import os
from pathlib import Path

# Ensure root directory is on Python path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from models.pipeline import main

if __name__ == "__main__":
    main()
