import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

# Create experiments
mlflow.set_experiment("testing-mlflow3")
mlflow.set_experiment("testing-mlflow4")

# Get experiment by name
exp = client.get_experiment_by_name("testing-mlflow3")
print("Name:", exp.name, "ID:", exp.experiment_id, "Stage:", exp.lifecycle_stage)

# Set a new tag
client.set_experiment_tag(exp.experiment_id, "owner", "poridhian")
print("✅ Tag added.")

# Delete experiment
client.delete_experiment(exp.experiment_id)
print("🗑️ Deleted experiment:", exp.name)

# Restore experiment
client.restore_experiment(exp.experiment_id)
print("♻️ Restored:", exp.name)

# Verify
exp = client.get_experiment_by_name("testing-mlflow3")
print("Lifecycle Stage:", exp.lifecycle_stage)
