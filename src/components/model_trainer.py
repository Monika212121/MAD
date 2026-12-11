"""Train, compare, select and save models."""
import json
import os
import sys
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from src.components.data_ingestion import MODES, SENSORS, TARGET
from src.components.logistic_regression_numpy import LogisticRegressionNumpy
from src.components.risk_analysis import rule_predict
from src.exception import CustomException
from src.logger import logging


@dataclass
class ModelTrainerConfig:
    model_path: str = os.path.join("artifacts", "model.pkl")
    metrics_path: str = os.path.join("artifacts", "metrics.json")
    errors_path: str = os.path.join("artifacts", "errors.csv")


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


def metrics(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"precision": float(precision_score(y, pred, zero_division=0)),
           "recall": float(recall_score(y, pred, zero_division=0)),
           "f1": float(f1_score(y, pred, zero_division=0)),
           "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
    if score is not None:
        out["average_precision"] = float(average_precision_score(y, score))
    return out


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def initiate_model_training(self, X, y, frames, preprocessors, data_audit):
        try:
            y_train, y_val, y_test = y
            _, val, test = frames

            models = {
                "numpy_logreg": LogisticRegressionNumpy(),
                "sklearn_logreg": LogisticRegression(class_weight="balanced",
                                                     max_iter=100000, tol=1e-10),
                "random_forest": RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=2,
                    class_weight="balanced", random_state=42),
            }

            # Logistic models get interaction terms; the forest learns interactions itself
            feature_set = {"numpy_logreg": "interaction", "sklearn_logreg": "interaction", "random_forest": "base"}
            results = {"rule_based": {"test": metrics(y_test, rule_predict(test))}}
            thresholds, val_ap, test_preds = {}, {}, {}

            for name, model in models.items():
                logging.info(f"Training {name}")

                X_train, X_val, X_test = X[feature_set[name]]
                model.fit(X_train, y_train)
                p_val = model.predict_proba(X_val)[:, 1]
                p_test = model.predict_proba(X_test)[:, 1]
                thresholds[name] = best_threshold(y_val, p_val)  # validation only
                val_ap[name] = average_precision_score(y_val, p_val)
                test_preds[name] = (p_test >= thresholds[name]).astype(int)
                results[name] = {"threshold": thresholds[name], "test": metrics(y_test, test_preds[name], p_test)}

            best = max(val_ap, key=val_ap.get)
            system = np.maximum(test_preds[best], rule_predict(test))
            results["high_alert_system"] = {"test": metrics(y_test, system)}

            mine, ref = models["numpy_logreg"], models["sklearn_logreg"]
            X_check = X["interaction"][2]
            difference = float(np.max(np.abs(mine.predict_proba(X_check)[:, 1] - ref.predict_proba(X_check)[:, 1])))
            by_mode = {}

            for mode in MODES:
                mask = ((test[mode] == 1) & (test[TARGET] == 1)).to_numpy()
                by_mode[mode] = f"{int(test_preds[best][mask].sum())}/{int(mask.sum())}"

            summary = {"audit": data_audit, "selected_model": best, "results": results,
                       "numpy_vs_sklearn_max_probability_difference": difference,
                       "selected_recall_by_mode": by_mode}
            
            with open(self.config.metrics_path, "w") as f:
                json.dump(summary, f, indent=2)

            errors = test[["UDI", "Type", *SENSORS, TARGET, *MODES]].copy()
            errors["predicted"] = test_preds[best]
            errors[errors["predicted"] != errors[TARGET]].to_csv(self.config.errors_path, index=False)

            joblib.dump({"preprocessor": preprocessors[feature_set[best]],
                         "explainer_preprocessor": preprocessors["interaction"],
                         "model": models[best], "model_name": best,
                         "threshold": thresholds[best], "explainer": mine},
                        self.config.model_path)
            
            return summary

        
        except Exception as e:
            logging.error(f"Error occured in ModelTrainer -> initiate_model_training(), error: {e}")
            raise CustomException(e, sys)