"""Task 1: predict traffic volume and save the Random Forest model."""
import logging
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from data_preparation import prepare_data, BASE_DIR, OUTPUT_DIR
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PART3_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PART3_DIR / "mlflow"))

from Experiment_tracking import log_sklearn_experiment

def main():
    train, test, feature_columns = prepare_data()
    X_train, X_test = train[feature_columns], test[feature_columns]
    y_train, y_test = train['traffic_volume'], test['traffic_volume']
    regressors = {
        'Linear Regression': make_pipeline(StandardScaler(), LinearRegression()),
        'Random Forest Regressor': RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1)
    }
    results = []
    for name, model in regressors.items():
        logger.info('Training regression model: %s', name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append({'Model': name,
                        'MAE': mean_absolute_error(y_test, y_pred),
                        'R-Squared': r2_score(y_test, y_pred)})
        #integrate with  mlflow
        log_sklearn_experiment(
            model=model,
            model_name=name,
            task="regression",
            metrics={
                "mae": results[-1]["MAE"],
                "r2": results[-1]["R-Squared"]
            },
            parameters={
                **model.get_params(deep=True),
                "split_method": "chronological",
                "train_records": len(X_train),
                "test_records": len(X_test)
            }
        )
        if name == 'Random Forest Regressor':
            model_path = BASE_DIR / 'traffic_rf_model.joblib'
            features_path = BASE_DIR / 'traffic_rf_features.joblib'
            joblib.dump(model, model_path, compress=3)
            joblib.dump(feature_columns, features_path)
            logger.info('Saved model: %s', model_path)
            logger.info('Saved feature list: %s', features_path)
    comparison = pd.DataFrame(results)
    print('\n===== REGRESSION COMPARISON =====')
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(OUTPUT_DIR / 'regression_results.csv', index=False)
    logger.info('Regression evaluation completed')


if __name__ == '__main__':
    main()
