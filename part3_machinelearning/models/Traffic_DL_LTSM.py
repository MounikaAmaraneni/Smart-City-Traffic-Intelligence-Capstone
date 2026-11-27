#Task 3: Deep Learning with Explainability
#Smart City Traffic Intelligence Systems

#LSTM: Predict next-hour traffic volume from previous 24 hours.
#SHAP: Explain a comparable Random Forest forecasting model.

#Input:
#    data/cleaned_traffic.csv

#Outputs:
#    models/traffic_lstm.keras
#    models/traffic_lstm_scaler.pkl
#    outputs/lstm_training_loss.png
#    outputs/lstm_predictions.png
#    outputs/shap_summary.png
#    outputs/shap_bar.png
#    outputs/lstm_predictions.csv
#"""

import logging
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf


from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout 


# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent
ROOT_DIR = PART3_DIR.parent
DATA_PATH = ROOT_DIR / "part2_python" / "data" / "cleaned_traffic.csv"
MODEL_DIR = BASE_DIR 
OUTPUT_DIR = PART3_DIR / "outputs"

#MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(parents= True,exist_ok=True)

SEQUENCE_LENGTH = 24
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

EPOCHS = 30
BATCH_SIZE = 32
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


#2. Load and prepare the data 
def load_and_prepare_data():

    logger.info("Loading traffic dataset")

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "date_time",
        "traffic_volume"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    df["traffic_volume"] = pd.to_numeric(
        df["traffic_volume"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date_time", "traffic_volume"]
    )

    df = df.sort_values("date_time")

    # Multiple weather observations may share the same hour.
    # Aggregate duplicate timestamps into one traffic reading.
    df = (
        df.groupby("date_time", as_index=False)
        .agg(traffic_volume=("traffic_volume", "mean"))
    )

    # Create a complete hourly timeline.
    df = (
        df.set_index("date_time")
        .asfreq("h")
    )

    # Mark which hours have an actual recorded value.
    df["observed"] = df["traffic_volume"].notna()


    df = df.reset_index()

    # Calendar features known in advance.
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Cyclical day-of-week encoding
    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    logger.info(
        "Prepared %d hourly timestamps; %d observed hours",
        len(df),
        int(df["observed"].sum())
    )

    return df 


# 3. CREATE LSTM SEQUENCES


def create_sequences(df, sequence_length=24):

    # Historical traffic volume and calendar features.
    # All values in each input window are from BEFORE
    # the hour being predicted.
    feature_columns = [
        "traffic_volume",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "is_weekend"
    ]

    X = []
    y = []
    timestamps = []

    for i in range(sequence_length, len(df)):

        window = df.iloc[
            i-sequence_length:i
        ]

        target = df.iloc[i]

        # Only accept complete 24-hour historical windows.
        if not window["observed"].all():
            continue

        # Target must be a genuinely observed traffic value.
        if not target["observed"]:
            continue

        X.append(
            window[feature_columns].to_numpy(
                dtype=np.float32
            )
        )

        y.append(
            float(target["traffic_volume"])
        )

        timestamps.append(
            target["date_time"]
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    timestamps = pd.to_datetime(timestamps)

    if len(X) == 0:
        raise ValueError(
            "No valid 24-hour sequences found. "
            "Inspect timestamp gaps in your dataset."
        )

    logger.info(
        "Created %d valid LSTM sequences",
        len(X)
    )

    return X, y, timestamps, feature_columns 

#4.  CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def split_data(X, y, timestamps):

    n = len(X)

    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    X_train = X[:train_end]
    X_val = X[train_end:val_end]
    X_test = X[val_end:]

    y_train = y[:train_end]
    y_val = y[train_end:val_end]
    y_test = y[val_end:]

    test_dates = timestamps[val_end:]

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError(
            "Not enough valid sequences for train/val/test split."
        )

    logger.info(
        "Train: %d | Validation: %d | Test: %d",
        len(X_train),
        len(X_val),
        len(X_test)
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        test_dates
    )


# ============================================================
# 5. SCALE INPUT FEATURES
# ============================================================

def scale_sequences(X_train, X_val, X_test):

    n_features = X_train.shape[2]

    scaler = StandardScaler()

    # Fit only on training data.
    X_train_2d = X_train.reshape(
        -1, n_features
    )

    scaler.fit(X_train_2d)

    def transform(X):
        original_shape = X.shape

        scaled = scaler.transform(
            X.reshape(-1, n_features)
        )

        return scaled.reshape(
            original_shape
        ).astype(np.float32)

    X_train_scaled = transform(X_train)
    X_val_scaled = transform(X_val)
    X_test_scaled = transform(X_test)

    with open(
        MODEL_DIR / "traffic_lstm_scaler.pkl",
        "wb"
    ) as f:
        pickle.dump(scaler, f)

    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled
    )


# ============================================================
# 6. BUILD LSTM MODEL
# ============================================================

def build_lstm(sequence_length, n_features):

    model = Sequential([
        Input(
            shape=(sequence_length, n_features)
        ),

        LSTM(64),

        Dropout(0.2),

        Dense(32, activation="relu"),

        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]
    )

    model.summary()

    return model


# ============================================================
# 7. TRAIN LSTM
# ============================================================

def train_lstm(
    model,
    X_train,
    y_train,
    X_val,
    y_val
):

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1
    )

    model.save(
        MODEL_DIR / "traffic_lstm.keras"
    )

    logger.info("LSTM model saved")

    return history


# ============================================================
# 8. EVALUATE LSTM
# ============================================================

def evaluate_lstm(
    model,
    X_test,
    y_test,
    test_dates
):

    predictions = model.predict(
        X_test,
        verbose=0
    ).flatten()

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    logger.info("LSTM MAE: %.4f", mae)
    logger.info("LSTM R2: %.4f", r2)

    results = pd.DataFrame({
        "date_time": test_dates,
        "actual_traffic": y_test,
        "predicted_traffic": predictions
    })

    results.to_csv(
        OUTPUT_DIR / "lstm_predictions.csv",
        index=False
    )

    return predictions, mae, r2

# ============================================================
# 9. VISUALISE TRAINING LOSS
# ============================================================

def plot_training_loss(history):

    plt.figure(figsize=(10, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("LSTM Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "lstm_training_loss.png",
        dpi=150
    )

    plt.close()


# ============================================================
# 10. ACTUAL VS PREDICTED TRAFFIC
# ============================================================

def plot_predictions(
    y_test,
    predictions,
    test_dates
):

    # Display the first 200 test observations.
    n = min(200, len(y_test))

    plt.figure(figsize=(13, 5))

    plt.plot(
        test_dates[:n],
        y_test[:n],
        label="Actual Traffic",
        linewidth=1.5
    )

    plt.plot(
        test_dates[:n],
        predictions[:n],
        label="Predicted Traffic",
        linewidth=1.5
    )

    plt.title(
        "LSTM: Actual vs Predicted Traffic Volume"
    )

    plt.xlabel("Date and Time")
    plt.ylabel("Traffic Volume")
    plt.legend()
    plt.xticks(rotation=30)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "lstm_predictions.png",
        dpi=150
    )

    plt.close()


# ============================================================
# 11. RANDOM FOREST + SHAP EXPLAINABILITY
# ============================================================

def explain_with_shap(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_columns
):

    logger.info(
        "Training comparable Random Forest forecast model"
    )

    # Flatten each 24-hour sequence into tabular features.
    # This preserves the same historical input information
    # and next-hour target used by the LSTM.

    X_train_flat = X_train.reshape(
        len(X_train), -1
    )

    X_test_flat = X_test.reshape(
        len(X_test), -1
    )

    # Use a moderate tree count to limit runtime.
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf.fit(
        X_train_flat,
        y_train
    )

    rf_predictions = rf.predict(
        X_test_flat
    )

    rf_mae = mean_absolute_error(
        y_test,
        rf_predictions
    )

    rf_r2 = r2_score(
        y_test,
        rf_predictions
    )

    logger.info(
        "Comparable RF MAE: %.4f | R2: %.4f",
        rf_mae,
        rf_r2
    )

    # Names for each feature at each historical hour.
    # lag_1 = most recent hour; lag_24 = oldest hour.
    flat_feature_names = []

    for lag in range(SEQUENCE_LENGTH, 0, -1):
        for feature in feature_columns:
            flat_feature_names.append(
                f"{feature}_lag_{lag}"
            )

    X_explain = pd.DataFrame(
        X_test_flat[:100],
        columns=flat_feature_names
    )

    logger.info("Computing SHAP values")

    explainer = shap.TreeExplainer(rf)

    shap_values = explainer(
        X_explain,
        check_additivity=False
    )

    shap_importance = pd.DataFrame({
    "Feature": flat_feature_names,
    "Mean_Absolute_SHAP": np.abs(
        shap_values.values
    ).mean(axis=0)
})

    shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

    shap_importance.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)
    # SHAP beeswarm plot
    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP global importance bar chart
    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_bar.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    return rf_mae, rf_r2



# ============================================================
# 12. MAIN PIPELINE


def main():

    logger.info(
        "Starting Task 3: Deep Learning with Explainability"
    )

    df = load_and_prepare_data()

    X, y, timestamps, feature_columns = (
        create_sequences(
            df,
            sequence_length=SEQUENCE_LENGTH
        )
    )

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        test_dates
    ) = split_data(
        X, y, timestamps
    )

    (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled
    ) = scale_sequences(
        X_train,
        X_val,
        X_test
    )

    model = build_lstm(
        sequence_length=SEQUENCE_LENGTH,
        n_features=X_train_scaled.shape[2]
    )

    history = train_lstm(
        model,
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val
    )

    predictions, lstm_mae, lstm_r2 = (
        evaluate_lstm(
            model,
            X_test_scaled,
            y_test,
            test_dates
        )
    )

    plot_training_loss(history)

    plot_predictions(
        y_test,
        predictions,
        test_dates
    )

    rf_mae, rf_r2 = explain_with_shap(
        X_train,
        y_train,
        X_test,
        y_test,
        feature_columns
    )

    comparison = pd.DataFrame({
        "Model": [
            "LSTM",
            "Random Forest (24-hour lag features)"
        ],
        "MAE": [
            lstm_mae,
            rf_mae
        ],
        "R-Squared": [
            lstm_r2,
            rf_r2
        ]
    })

    print("\n========== MODEL COMPARISON ==========")
    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    comparison.to_csv(
        OUTPUT_DIR / "deep_learning_comparison.csv",
        index=False
    )

    logger.info(
        "Task 3 completed successfully"
    )

if __name__ == "__main__":
    main()






