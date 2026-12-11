# M.A.D. — Startup and Model Recovery Launcher
"""
Run the complete M.A.D. application:

    python run_mad.py

Startup sequence:
1. Check whether the trained model artifact exists.
2. Validate the artifact and prediction pipeline.
3. Train the model if the artifact is missing or invalid.
4. Verify the newly generated artifact.
5. Start the Flask application only after successful verification.
"""

import os
import sys
import joblib
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "artifacts" / "model.pkl"


def validate_model_artifact():
    """Check artifact structure and execute a real prediction smoke test."""

    if not ARTIFACT_PATH.is_file():
        return False, "Model artifact does not exist."

    try:
        bundle = joblib.load(ARTIFACT_PATH)

        required_keys = {
            "preprocessor",
            "explainer_preprocessor",
            "model",
            "model_name",
            "threshold",
            "explainer",
        }

        missing = required_keys - set(bundle.keys())

        if missing:
            return False, f"Missing artifact components: {missing}"

        model = bundle["model"]
        preprocessor = bundle["preprocessor"]

        if not hasattr(model, "predict_proba"):
            return False, "Selected model does not support predict_proba()."

        if not hasattr(preprocessor, "transform"):
            return False, "Invalid preprocessor."

        threshold = float(bundle["threshold"])

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            return False, "Invalid decision threshold."

        # Run the actual prediction pipeline, not just a file check.
        from src.pipelines.prediction_pipeline import PredictionPipeline

        test_reading = {
            "Type": "L",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 120,
        }

        result = PredictionPipeline(
            model_path=str(ARTIFACT_PATH)
        ).predict(test_reading)

        expected_result_keys = {
            "risk_level",
            "risk_score",
            "decision_summary",
            "likely_reasons",
            "top_risk_factors",
            "next_steps",
        }

        if not isinstance(result, dict):
            return False, "Prediction pipeline returned an invalid result."

        if not expected_result_keys.issubset(result):
            return False, "Prediction result is missing required fields."

        if result["risk_level"] not in {"LOW", "MEDIUM", "HIGH"}:
            return False, "Invalid risk level returned by prediction pipeline."

        if not np.isfinite(float(result["risk_score"])):
            return False, "Prediction returned a non-finite risk score."

        print(f"[OK] Model artifact: {ARTIFACT_PATH}")
        print(f"[OK] Selected model: {bundle['model_name']}")
        print(f"[OK] Threshold: {threshold:.4f}")
        print("[OK] Prediction pipeline smoke test passed.")

        return True, "Model artifact is valid."

    except Exception as exc:
        return False, f"Artifact validation failed: {exc}"


def train_model():
    """Execute the existing training pipeline."""

    print("\n[M.A.D.] Starting model training...")

    from src.pipelines.training_pipeline import run

    run()

    print("[M.A.D.] Training pipeline completed.")


def ensure_model():
    """Train automatically when the artifact is missing or invalid."""

    valid, message = validate_model_artifact()

    if valid:
        print(f"\n[M.A.D.] {message}")
        return

    print(f"\n[M.A.D.] {message}")
    print("[M.A.D.] Training or rebuilding model artifact...")

    train_model()

    # Training is not considered successful until the new artifact
    # passes the same validation and prediction test.
    valid, message = validate_model_artifact()

    if not valid:
        raise RuntimeError(
            "M.A.D. could not produce a valid model artifact. "
            f"Reason: {message}"
        )

    print(f"\n[M.A.D.] {message}")


def start_application():
    """Start Flask only after the model is ready."""

    print("\n" + "=" * 55)
    print(" M.A.D. — MACHINE ANOMALY DETECTIVE")
    print("=" * 55)

    print("\n[M.A.D.] Starting web application...")

    # Import Flask only after model verification.
    from application import app

    print("\n[M.A.D.] Application ready!")
    print("[M.A.D.] Open: http://127.0.0.1:5000\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )


if __name__ == "__main__":
    try:
        os.chdir(BASE_DIR)

        ensure_model()
        start_application()

    except KeyboardInterrupt:
        print("\n[M.A.D.] Application stopped.")

    except Exception as exc:
        print(f"\n[M.A.D.] STARTUP FAILED: {exc}")
        sys.exit(1)
