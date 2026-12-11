import os
import sys

import joblib
import pandas as pd

from src.logger import logging
from src.exception import CustomException
from src.components.risk_analysis import investigate
from src.components.data_transformation import add_features


class PredictionPipeline:
    def __init__(self, model_path=os.path.join("artifacts", "model.pkl")):
        self.model_path = model_path

    def predict(self, reading):
        """reading: dict with Type and the five sensor columns."""
        try:
            bundle = joblib.load(self.model_path)
            row = add_features(pd.DataFrame([reading]))
            X = bundle["preprocessor"].transform(row)
            score = bundle["model"].predict_proba(X)[0, 1]
            explainer_pre = bundle["explainer_preprocessor"]
            values = bundle["explainer"].weights * explainer_pre.transform(row)[0]
            contributions = list(zip(explainer_pre.feature_names(), values))
            return investigate(row.iloc[0], score, bundle["threshold"], contributions)

        
        except Exception as e:
            logging.error(f"Error occured in PredictionPipeline -> predict(), error: {e}")
            raise CustomException(e, sys)