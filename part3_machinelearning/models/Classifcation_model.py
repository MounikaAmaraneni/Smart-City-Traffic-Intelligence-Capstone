"""Task 1: classify the proxy risk label, not actual accidents."""
import logging
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from data_preparation import prepare_data, OUTPUT_DIR
import sys
from pathlib import Path

PART3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PART3_DIR / "mlflow"))

from Experiment_tracking import log_sklearn_experiment

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)





def main():
    train, test, feature_columns = prepare_data()
    X_train, X_test = train[feature_columns], test[feature_columns]
    y_train, y_test = train['high_risk'], test['high_risk']
    if y_train.nunique() != 2 or not set(y_train.unique()).issubset({0, 1}):
        logger.error('Training data must contain both binary risk classes')
        raise SystemExit(1)

    classifiers = {
        'Logistic Regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=100,
                class_weight='balanced', random_state=42)),
        'Random Forest Classifier': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    }
    results = []
    for name, model in classifiers.items():
        logger.info('Training classification model: %s', name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1': f1_score(y_test, y_pred, zero_division=0),
            'ROC AUC': roc_auc_score(y_test, y_prob) if y_test.nunique() == 2
                       else float('nan')
        })
        #integrate with mlflow
        log_sklearn_experiment(
        model=model,
        model_name=name,
        task="classification",
        metrics={
            key: value
            for key, value in results[-1].items()
            if key != "Model" and pd.notna(value)
        },
        parameters={
            **model.get_params(deep=True),
            "split_method": "chronological",
            "train_records": len(X_train),
            "test_records": len(X_test)
          }
      )     
    comparison = pd.DataFrame(results)
    print('\n===== CLASSIFICATION COMPARISON =====')
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(OUTPUT_DIR / 'classification_results.csv', index=False)
    logger.info('Classification evaluation completed')


if __name__ == '__main__':
    main()
