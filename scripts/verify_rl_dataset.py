#!/usr/bin/env python3
"""Run the dataset CLI from a source checkout."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqa4vla.training.verify_rl_dataset import main

if __name__ == "__main__":
    main()
