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

## ⚙️ Setup the Environment

### 1️⃣ Update System

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-pip python3-venv python3-full
```

### 2️⃣ Create Virtual Environment

```bash
mkdir wine_quality_experiment
cd wine_quality_experiment
python3 -m venv mlflow_tracking_env
source mlflow_tracking_env/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install --upgrade pip setuptools wheel
pip install mlflow scikit-learn pandas matplotlib seaborn numpy
```

---

## 🚀 Start MLflow Tracking Server

Start MLflow UI to view all experiments and runs.

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Then open your browser: [http://127.0.0.1:5000](http://127.0.0.1:5000)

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

## 💡 Next Steps

- Integrate MLflow with Airflow or Docker
- Use MLflow Model Registry for versioning and deployment
- Add automatic hyperparameter tuning

---

**Author:** *Faizul Khan*  
**Goal:** A foundational hands-on MLflow project for learning end-to-end experiment tracking.

