import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# Create a new experiment with tags
experiment_id = mlflow.create_experiment(
    name="testing_mlflow2",
    tags={"topic": "experiment-number2", "version": "v1"},
)
print(f"✅ Created experiment with ID: {experiment_id}")

# Retrieve and display experiment details
exp = mlflow.get_experiment(experiment_id)
print("Experiment Name:", exp.name)
print("Lifecycle Stage:", exp.lifecycle_stage)
print("Tags:", exp.tags)
