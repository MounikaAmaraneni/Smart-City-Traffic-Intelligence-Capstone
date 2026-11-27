"""Shared data preparation for Task 1 supervised learning."""
import logging
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PART3_DIR = BASE_DIR.parent
ROOT_DIR = PART3_DIR.parent
DATA_PATH = ROOT_DIR / 'part2_python' / 'data' / 'traffic_features.csv'
OUTPUT_DIR = PART3_DIR / 'outputs'
logger = logging.getLogger(__name__)


def prepare_data():
    try:
        df = pd.read_csv(DATA_PATH, parse_dates=['date_time'])
        logger.info('Loaded %d traffic records', len(df))
    except (OSError, ValueError, pd.errors.ParserError):
        logger.exception('Unable to load dataset: %s', DATA_PATH)
        raise SystemExit(1)

    time_features = ['hour', 'day_of_week', 'is_weekend', 'hour_sin',
                     'hour_cos', 'day_sin', 'day_cos', 'is_holiday']
    weather_features = [col for col in df.columns if col.startswith('weather_')]
    numeric_features = ['temp', 'rain_1h', 'snow_1h', 'clouds_all']
    feature_columns = time_features + weather_features + numeric_features
    required = feature_columns + ['date_time', 'high_risk', 'traffic_volume']
    missing = [col for col in required if col not in df.columns]
    if missing or not weather_features:
        logger.error('Missing required columns: %s; weather encodings: %d',
                     missing, len(weather_features))
        raise SystemExit(1)

    df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
    if df[required].isna().any().any() or len(df) < 2:
        logger.error('Missing values or insufficient records')
        raise SystemExit(1)
    df = df.sort_values('date_time').reset_index(drop=True)
    # Keep all records from the same timestamp on one side of the split.
    cutoff = df['date_time'].iloc[int(len(df) * 0.8)]
    train = df[df['date_time'] < cutoff]
    test = df[df['date_time'] >= cutoff]
    if train.empty or test.empty:
        logger.error('Empty training or test set')
        raise SystemExit(1)
    logger.info('Features: %d; training: %d; test: %d; cutoff: %s',
                len(feature_columns), len(train), len(test), cutoff)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return train, test, feature_columns
