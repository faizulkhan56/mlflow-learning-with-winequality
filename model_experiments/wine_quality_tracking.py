import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# (Optional) point to remote server
# mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("Wine_Quality_Classification")

# Load dataset
data = pd.read_csv("winequality-red.csv")
X = data.drop("quality", axis=1)
y = (data["quality"] >= 7).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----- Model 1: Random Forest -----
with mlflow.start_run(run_name="RandomForest_Trial"):
    rf_params = {"n_estimators": 100, "max_depth": 5, "random_state": 42}
    model = RandomForestClassifier(**rf_params)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    mlflow.log_params(rf_params)
    mlflow.log_metric("accuracy", acc)

    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig("rf_confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("rf_confusion_matrix.png")

    mlflow.sklearn.log_model(model, "random_forest_model")
    print(f"Random Forest Accuracy: {acc:.4f}")

# ----- Model 2: Logistic Regression -----
with mlflow.start_run(run_name="LogisticRegression_Trial"):
    lr_params = {"C": 1.0, "max_iter": 200, "solver": "liblinear", "random_state": 42}
    model = LogisticRegression(**lr_params)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    mlflow.log_params(lr_params)
    mlflow.log_metric("accuracy", acc)

    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    plt.savefig("lr_confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("lr_confusion_matrix.png")

    mlflow.sklearn.log_model(model, "logistic_regression_model")
    print(f"Logistic Regression Accuracy: {acc:.4f}")
