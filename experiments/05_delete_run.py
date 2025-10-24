import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("testing_mlflow2")

with mlflow.start_run(run_name="delete_me") as run:
    mlflow.log_param("a", 1)
    run_id = run.info.run_id
    print("Created run:", run_id)

# Delete run
mlflow.delete_run(run_id)
print("🗑️ Deleted run:", run_id)

# Verify deletion
lifecycle_stage = mlflow.get_run(run_id).info.lifecycle_stage
print(f"run_id: {run_id}; lifecycle_stage: {lifecycle_stage}")
