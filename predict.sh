#!/bin/bash
set -e

# Optional: any preparation on /data → right now preprocessing.py is a no-op stub
python3 /code/preprocessing.py

# Run main inference and write /result/submission.json
python3 /code/predict.py
