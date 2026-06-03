"""
Credit Scoring Project — Main Entry Point
Run this file to execute the full pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from models.train_evaluate import main

if __name__ == "__main__":
    main()
