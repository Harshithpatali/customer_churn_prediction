#!/bin/bash

export PYTHONPATH=$(pwd)
VENV_PYTHON="venv/Scripts/python.exe"

echo "Running preprocessing..."
$VENV_PYTHON preprocess.py

echo "Running EDA..."
$VENV_PYTHON src/eda/eda.py

echo "Generating synthetic data..."
$VENV_PYTHON src/genai/augment_data.py

echo "Training model..."
$VENV_PYTHON src/models/train.py

echo "Starting API..."
$VENV_PYTHON src/api/app.py &