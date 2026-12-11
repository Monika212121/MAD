"""Load, validate, audit and split the AI4I 2020 data."""

import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import logging
from src.exception import CustomException

TARGET = "Machine failure"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS = ["UDI", "Product ID"]
SENSORS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


@dataclass
class DataIngestionConfig:
    source_path: str = os.path.join("datasets", "predictive_maintainence.csv")
    raw_data_path: str = os.path.join("artifacts", "raw.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    val_data_path: str = os.path.join("artifacts", "val.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")


def validate(df):
    required = ID_COLS + ["Type", TARGET] + SENSORS + MODES
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    
    if df[required].isna().any().any():
        raise ValueError("Dataset contains missing values")
    
    if not df["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Type must be L, M or H")
    
    for col in [TARGET] + MODES:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1")


def audit(df):
    any_mode = df[MODES].any(axis=1)

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "failures": int(df[TARGET].sum()),
        "failure_rate": float(df[TARGET].mean()),
        "mode_counts": {m: int(df[m].sum()) for m in MODES},
        "rows_with_multiple_modes": int((df[MODES].sum(axis=1) > 1).sum()),
        "failure_without_mode": int(((df[TARGET] == 1) & ~any_mode).sum()),
        "mode_without_failure": int(((df[TARGET] == 0) & any_mode).sum()),
        "excluded_as_leakage_or_id": MODES + ID_COLS,
    }


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Data ingestion starts")

        try:
            df = pd.read_csv(self.config.source_path, encoding="utf-8-sig")
            validate(df)
            report = audit(df)
            logging.info(f"Data audit: {report}")

            # Stratified 60/20/20, done before anything is fitted
            rest, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)
            train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=42)

            os.makedirs("artifacts", exist_ok=True)

            df.to_csv(self.config.raw_data_path, index=False)
            train.to_csv(self.config.train_data_path, index=False)
            val.to_csv(self.config.val_data_path, index=False)
            test.to_csv(self.config.test_data_path, index=False)

            logging.info("Data ingestion completed")

            return (self.config.train_data_path, self.config.val_data_path, self.config.test_data_path, report)

        
        except Exception as e:
            logging.error(f"Error occured in DataIngestion -> initiate_data_ingestion(), error: {e}")
            raise CustomException(e, sys)