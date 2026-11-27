import logging
from pathlib import Path

import mlflow
import mlflow.sklearn

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mlflow_tracking.db"

# Configure MLflow tracking
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EXPERIMENT_NAME = "Smart_city_Traffic_Prediction"

mlflow.set_experiment(EXPERIMENT_NAME)


def log_sklearn_experiment(
    model,
    model_name,
    task,
    metrics,
    parameters=None,
    artifact_paths=None
):

    logger.info("Starting MLflow experiment: %s", model_name)

    with mlflow.start_run(run_name=model_name):

        # Log model information
        mlflow.set_tag("task", task)
        mlflow.set_tag("model_name", model_name)
        version_mapping = {
            "Linear Regression": "v1-baseline",
            "Random Forest Regressor": "v2-candidate",
            "Logistic Regression": "v1-baseline",
            "Random Forest Classifier": "v2-candidate"
        }
        version = version_mapping.get(model_name, "v1")
        mlflow.set_tag("model_version", version)
        
        # Log hyperparameters
        if parameters:
            mlflow.log_params(parameters)

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="cloudpickle"
        )

        # Log additional artifacts
        if artifact_paths:
            for path in artifact_paths:
                path = Path(path)

                if path.is_file():
                    mlflow.log_artifact(str(path))

        logger.info(
            "MLflow experiment saved: %s",
            model_name
        )