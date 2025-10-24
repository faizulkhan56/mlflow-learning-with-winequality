import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("testing_mlflow2")

with mlflow.start_run(run_name="basic_run") as run:
    print(f"Active run_id: {run.info.run_id}")

    # Log parameters
    mlflow.log_param("param1", 5)
    mlflow.log_param("param2", 9)
    mlflow.log_param("param3", 5)

    # Log metrics
    mlflow.log_metric("metric1", 14)
    mlflow.log_metric("metric2", 20)
    mlflow.log_metric("metric3", 12)

    print("✅ Parameters and metrics logged.")
