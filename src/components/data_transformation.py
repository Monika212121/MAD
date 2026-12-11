"""Feature engineering, scaling, interaction terms and encoding (from scratch)."""
import sys
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import SENSORS, TARGET



NUMERIC = SENSORS + ["temp_diff_k", "power_w", "wear_torque"]
TYPES = ["H", "L", "M"]


def add_features(df):
    out = df.copy()
    out["temp_diff_k"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_w"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    out["wear_torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


class Preprocessor:
    """degree=1: scaled features. degree=2: adds squares and pairwise products."""

    def __init__(self, degree=1):
        self.degree = degree

    def fit(self, df):
        self.mean = df[NUMERIC].mean().to_numpy()

        self.std = df[NUMERIC].std(ddof=0).to_numpy()
        self.std[self.std == 0] = 1.0                       # protect against Zero deviation

        self.terms = [list(c) for d in range(1, self.degree + 1) for c in combinations_with_replacement(range(len(NUMERIC)), d)]
        return self

    def transform(self, df):
        scaled = (df[NUMERIC].to_numpy() - self.mean) / self.std
        numeric = np.column_stack([scaled[:, t].prod(axis=1) for t in self.terms])
        onehot = np.column_stack([(df["Type"] == t).to_numpy(float) for t in TYPES])
        return np.column_stack([numeric, onehot])

    def feature_names(self):
        names = [" x ".join(NUMERIC[i] for i in t) for t in self.terms]
        return names + [f"Type_{t}" for t in TYPES]


class DataTransformation:
    def initiate_data_transformation(self, train_path, val_path, test_path):
        logging.info("Data transformation starts")

        try:
            frames = [add_features(pd.read_csv(p)) for p in (train_path, val_path, test_path)]

            # Fitted on training data only
            preprocessors = {"base": Preprocessor(1).fit(frames[0]), "interaction": Preprocessor(2).fit(frames[0])}

            X = {name: [pre.transform(f) for f in frames] for name, pre in preprocessors.items()}
            y = [f[TARGET].to_numpy() for f in frames]

            logging.info("Data transformation completed")
            
            return X, y, frames, preprocessors

        
        except Exception as e:
            logging.error(f"Error occured in DataTransformation -> initiate_data_transformation(), error: {e}")
            raise CustomException(e, sys)