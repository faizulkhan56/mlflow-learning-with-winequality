#!/usr/bin/env bash
# Update and install dependencies
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv python3-full

# Create and activate virtual environment
mkdir wine_quality_experiment
cd wine_quality_experiment
python3 -m venv mlflow_tracking_env
source mlflow_tracking_env/bin/activate

# Install Python packages
pip install --upgrade pip setuptools wheel
pip install mlflow scikit-learn pandas matplotlib seaborn numpy
echo "✅ Environment ready. Activate with: source mlflow_tracking_env/bin/activate"