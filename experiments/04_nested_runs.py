import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("testing_mlflow2")

# Correct usage with nested=True
with mlflow.start_run(run_name="parent") as parent_run:
    print("Parent run_id:", parent_run.info.run_id)
    mlflow.log_param("parent_param1", 2)

    with mlflow.start_run(run_name="child", nested=True) as child_run:
        print("Child run_id:", child_run.info.run_id)
        mlflow.log_param("param1", 1)
        mlflow.log_metric("metric1", 2.0)

        with mlflow.start_run(run_name="grandchild", nested=True) as grandchild_run:
            print("Grandchild run_id:", grandchild_run.info.run_id)
            mlflow.log_param("param1", 3)
            mlflow.log_metric("metric1", 4.0)
