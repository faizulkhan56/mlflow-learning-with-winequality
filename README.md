# 🧠 MLflow Learning & Wine Quality Experiment

This project is a **complete guide** for learning **MLflow**, covering from basic experiment creation to a real ML model comparison using the **Wine Quality dataset**.

---

## 🧩 Overview

You’ll learn:

- What are **experiments** and **runs** in MLflow
- How to **log parameters**, **metrics**, and **artifacts**
- How to create **nested runs**
- How to **delete and restore experiments**
- How to run a full **ML model tracking project**

---

## 📋 Prerequisites

### System Requirements
- **Python 3.7+** (recommended: Python 3.8+)
- **Operating System**: Linux/Ubuntu (Windows/macOS users see notes below)
- **Memory**: At least 2GB RAM
- **Storage**: 1GB free space for dependencies and data
- **Internet**: Required for downloading datasets and dependencies

### Software Dependencies
- **Git**: For cloning the repository
- **pip**: Python package manager
- **virtualenv**: For Python environment isolation
- **Kaggle Account**: For dataset download (optional, manual download available)

### Platform-Specific Setup

#### 🪟 Windows Users
- Use WSL2 or Git Bash for Linux commands
- Install Python from [python.org](https://python.org)
- Use `python` instead of `python3` in commands
- Install Git for Windows: [git-scm.com](https://git-scm.com/download/win)

#### 🍎 macOS Users
- Install Homebrew: `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`
- Install Python: `brew install python3`
- Install Git: `brew install git`

#### 🐧 Linux Users
- Most commands work as-is
- Ensure `sudo` access for package installation

---

## ⚙️ Setup the Environment

### 🚀 Quick Setup (Automated)

Use the provided setup script:

```bash
chmod +x setup.sh
./setup.sh
```

This will automatically:
- Update system packages
- Create virtual environment
- Install all dependencies
- Set up the environment

### 📝 Manual Setup

#### 1️⃣ Update System

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv python3-full
```

#### 2️⃣ Create Virtual Environment

```bash
mkdir wine_quality_experiment
cd wine_quality_experiment
python3 -m venv mlflow_tracking_env
source mlflow_tracking_env/bin/activate
```

#### 3️⃣ Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install mlflow scikit-learn pandas matplotlib seaborn numpy
```

### ✅ Verify Installation

```bash
python -c "import mlflow; print('MLflow version:', mlflow.__version__)"
python -c "import sklearn; print('Scikit-learn version:', sklearn.__version__)"
```

---

## 📁 Project Structure

```
mlflow-learning-with-winequality/
├── experiments/                    # Basic MLflow experiments
│   ├── 01_create_experiment.py    # Create and view experiments
│   ├── 02_update_delete_restore.py # Manage experiment lifecycle
│   ├── 03_create_run_log.py       # Log parameters and metrics
│   ├── 04_nested_runs.py          # Hierarchical run tracking
│   └── 05_delete_run.py           # Delete and verify runs
├── model_experiments/              # Real ML model tracking
│   └── wine_quality_tracking.py   # Wine quality classification
├── setup.sh                       # Automated environment setup
├── README.md                      # This comprehensive guide
└── .gitignore                     # Git ignore patterns
```

### 📂 File Descriptions

| File | Purpose | Key Learning |
|------|---------|--------------|
| `01_create_experiment.py` | Basic experiment creation | MLflow client API |
| `02_update_delete_restore.py` | Experiment lifecycle management | Tag management, deletion/restoration |
| `03_create_run_log.py` | Parameter and metric logging | `log_param()`, `log_metric()` |
| `04_nested_runs.py` | Hierarchical run structure | Parent-child relationships |
| `05_delete_run.py` | Run deletion and verification | Lifecycle stage management |
| `wine_quality_tracking.py` | Complete ML pipeline | End-to-end model tracking |

---

## 🚀 Start MLflow Tracking Server

Start MLflow UI to view all experiments and runs.

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Then open your browser: [http://127.0.0.1:5000](http://127.0.0.1:5000)

### 🖥️ MLflow UI Navigation Guide

Once MLflow UI is running, you can:

1. **View Experiments**: See all experiments in the main dashboard
2. **Compare Runs**: Click on experiment names to compare different runs
3. **View Metrics**: Check accuracy, loss, and other logged metrics
4. **Download Artifacts**: Access confusion matrices, model files, and logs
5. **Filter Runs**: Use the search bar to find specific runs by name or tags

#### Key UI Features:
- **📊 Metrics Tab**: View all logged metrics in tables and charts
- **📝 Parameters Tab**: See all hyperparameters and configuration
- **📁 Artifacts Tab**: Download model files, plots, and other outputs
- **🔍 Search**: Filter runs by name, tags, or date range
- **📈 Compare**: Side-by-side comparison of multiple runs

---

## ⚡ Quick Start (For Experienced Users)

If you're familiar with MLflow and want to jump straight in:

```bash
# 1. Setup (automated)
chmod +x setup.sh && ./setup.sh

# 2. Start MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# 3. Download wine dataset
pip install kaggle
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
kaggle datasets download -d uciml/red-wine-quality-cortez-et-al-2009
unzip red-wine-quality-cortez-et-al-2009.zip

# 4. Run the complete experiment
python model_experiments/wine_quality_tracking.py
```

Then visit [http://127.0.0.1:5000](http://127.0.0.1:5000) to view results.

---

## 🧪 Run Experiments Step-by-Step

### ✅ 1. Create and View Experiment

```bash
python experiments/01_create_experiment.py
```

Creates an experiment and displays metadata.

---

### ✅ 2. Update, Delete, and Restore Experiment

```bash
python experiments/02_update_delete_restore.py
```

- Adds tags
- Deletes the experiment
- Restores it from backend

---

### ✅ 3. Log Parameters & Metrics

```bash
python experiments/03_create_run_log.py
```

Logs sample numeric values using `mlflow.log_param()` and `mlflow.log_metric()`.

---

### ✅ 4. Nested Runs

```bash
python experiments/04_nested_runs.py
```

Shows hierarchical tracking — parent → child → grandchild runs.

---

### ✅ 5. Delete Runs

```bash
python experiments/05_delete_run.py
```

Deletes a specific run and checks its lifecycle stage.

---

## 🍷 Full Model Tracking Experiment

### Download the Wine Quality Dataset

Visit Kaggle and download winequality-red.csv.

Alternatively, use the Kaggle API:

```bash
pip install kaggle
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
kaggle datasets download -d uciml/red-wine-quality-cortez-et-al-2009
unzip red-wine-quality-cortez-et-al-2009.zip
```

Place winequality-red.csv in the wine_quality_experiment directory.

### File: `model_experiments/wine_quality_tracking.py`

Tracks two ML models on the **Wine Quality dataset**:

- **Random Forest Classifier**
- **Logistic Regression**

Both models log:

- Parameters (`n_estimators`, `max_depth`, `C`, `max_iter`)
- Accuracy metric
- Confusion matrix (artifact)
- Model object

Run it:

```bash
python model_experiments/wine_quality_tracking.py
```

Then open **MLflow UI** and check both runs under *Wine_Quality_Classification*.

---

## 📊 Compare Models

| Model | Parameters | Accuracy | Notes |
|--------|-------------|-----------|-------|
| Random Forest | `n_estimators=100`, `max_depth=5` | ~0.86 | Handles non-linear relationships |
| Logistic Regression | `C=1.0`, `max_iter=200` | ~0.83 | Simpler but faster |

---

## ⚗️ Theory: Hyperparameters & Impact

| Parameter | Meaning | Effect on Metric |
|------------|----------|------------------|
| `n_estimators` | Number of trees in Random Forest | Higher → better accuracy but slower |
| `max_depth` | Maximum depth of a tree | Higher → may overfit |
| `C` | Regularization parameter in Logistic Regression | Lower → stronger regularization (less overfit) |
| `max_iter` | Maximum iterations | Ensures convergence |

---

## 🧮 Metrics Overview

| Metric | Meaning | Goal |
|---------|----------|------|
| **Accuracy** | Percentage of correctly predicted labels | Higher is better |
| **Confusion Matrix** | Visual representation of predictions vs truth | Analyze false positives/negatives |

---

## 📁 Artifacts

Artifacts are outputs saved per run, such as:

- Confusion matrix plots (`.png`)
- Model files (`.pkl`)
- Logs, text files, and data snapshots

These help in model debugging and reproducibility.

---

## 🧠 MLflow Concepts Recap

| Concept | Definition |
|----------|-------------|
| **Experiment** | A collection of runs |
| **Run** | A single execution with parameters and metrics |
| **Metric** | Numeric measure of model performance |
| **Parameter** | Input values or hyperparameters |
| **Artifact** | Output files from runs |
| **Nested Run** | Hierarchical child run inside parent |

---

## 🧾 Commands Reference

| Task | Command |
|------|----------|
| List experiments | `mlflow experiments search` |
| List runs | `mlflow runs list --experiment-id <id>` |
| Describe run | `mlflow runs describe --run-id <run_id>` |
| Delete run | `mlflow.delete_run(<run_id>)` |
| Restore experiment | `client.restore_experiment(experiment_id)` |

---

## 🎓 Learning Outcome

After completing this, you’ll know how to:

- Create and manage MLflow experiments
- Track metrics, params, and artifacts
- Use nested runs effectively
- Compare multiple models visually in MLflow UI

---

## 🔧 Troubleshooting

### Common Issues

#### 1. **MLflow UI Connection Issues**
```bash
# Check if MLflow is running
ps aux | grep mlflow

# Restart MLflow UI
pkill -f mlflow
mlflow ui --host 0.0.0.0 --port 5000
```

#### 2. **Dataset Not Found Error**
```bash
# Ensure winequality-red.csv is in the correct location
ls -la winequality-red.csv
# Should be in the project root directory
```

#### 3. **Permission Denied on setup.sh**
```bash
chmod +x setup.sh
./setup.sh
```

#### 4. **Python Import Errors**
```bash
# Verify virtual environment is activated
which python
# Should show path to your virtual environment

# Reinstall dependencies
pip install --upgrade mlflow scikit-learn pandas matplotlib seaborn numpy
```

#### 5. **Kaggle API Issues**
```bash
# Verify Kaggle credentials
kaggle datasets list
# Should list available datasets without errors
```

### 🐛 Debug Mode

Run experiments with verbose output:
```bash
python -v experiments/01_create_experiment.py
```

### 📊 Check MLflow Status
```bash
# List all experiments
mlflow experiments search

# Check MLflow version
mlflow --version
```

---

## 🌍 Environment Variables

### MLflow Configuration
```bash
# Set MLflow tracking URI (optional)
export MLFLOW_TRACKING_URI="http://localhost:5000"

# Set experiment name (optional)
export MLFLOW_EXPERIMENT_NAME="Wine_Quality_Classification"
```

### Kaggle API Setup
```bash
# Required for dataset download
export KAGGLE_USERNAME="your_kaggle_username"
export KAGGLE_KEY="your_kaggle_api_key"
```

### Python Environment
```bash
# Activate virtual environment
source mlflow_tracking_env/bin/activate

# Deactivate when done
deactivate
```

---

## ✅ Validation Checklist

After completing the setup, verify everything works:

### 1. **Environment Check**
```bash
# Check Python version
python --version  # Should be 3.7+

# Check virtual environment
which python  # Should point to your venv

# Check MLflow installation
python -c "import mlflow; print('✅ MLflow installed:', mlflow.__version__)"
```

### 2. **MLflow Server Check**
```bash
# Start MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# In another terminal, test connection
curl http://localhost:5000/health
```

### 3. **Dataset Check**
```bash
# Verify dataset exists
ls -la winequality-red.csv

# Check dataset structure
python -c "import pandas as pd; df=pd.read_csv('winequality-red.csv'); print('✅ Dataset loaded:', df.shape)"
```

### 4. **Experiment Check**
```bash
# Run a test experiment
python experiments/01_create_experiment.py

# Verify in MLflow UI
# Visit http://127.0.0.1:5000 and check for new experiment
```

### 5. **Complete Pipeline Check**
```bash
# Run the full wine quality experiment
python model_experiments/wine_quality_tracking.py

# Check MLflow UI for:
# - Two runs (Random Forest & Logistic Regression)
# - Metrics logged (accuracy)
# - Artifacts (confusion matrices)
# - Models saved
```

---

## 💡 Next Steps

- Integrate MLflow with Airflow or Docker
- Use MLflow Model Registry for versioning and deployment
- Add automatic hyperparameter tuning

---

**Author:** *Faizul Khan*  
**Goal:** A foundational hands-on MLflow project for learning end-to-end experiment tracking.

