
import math
from pathlib import Path

from flask import Flask, render_template, request

from src.logger import logging
from src.pipelines.prediction_pipeline import PredictionPipeline


# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "model.pkl"

app = Flask(__name__)

# Use the same prediction pipeline as the rest of the project.
prediction_pipeline = PredictionPipeline(model_path=str(MODEL_PATH))


# ---------------------------------------------------------
# Input configuration
# ---------------------------------------------------------

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FORM_FIELD_MAPPING = {
    "air_temperature": "Air temperature [K]",
    "process_temperature": "Process temperature [K]",
    "rotational_speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
}


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

def validate_form_input(form_data):
    """Validate HTML form values and return the model input dictionary."""

    product_type = form_data.get("type", "").strip().upper()

    if product_type not in {"L", "M", "H"}:
        return None, "Invalid product type. Select L, M or H."

    input_data = {"Type": product_type}

    for form_key, feature_name in FORM_FIELD_MAPPING.items():

        raw_value = form_data.get(form_key, "").strip()

        if not raw_value:
            return None, f"Missing value for {feature_name}."

        try:
            value = float(raw_value)
        except (ValueError, TypeError):
            return None, f"{feature_name} must be a valid number."

        if not math.isfinite(value):
            return None, f"{feature_name} must be a finite number."

        if value < 0:
            return None, f"{feature_name} cannot be negative."

        input_data[feature_name] = value

    if (
        input_data["Process temperature [K]"]
        <= input_data["Air temperature [K]"]
    ):
        return None, (
            "Process temperature should be greater than "
            "air temperature for this dataset's operating conditions."
        )

    logging.info("Input data validated successfully.")

    return input_data, None


# ---------------------------------------------------------
# Prediction and investigation report
# ---------------------------------------------------------

def predict_failure(input_data):
    """
    Run the complete MAD prediction pipeline.

    PredictionPipeline handles:
      1. Loading the trained model bundle.
      2. Feature engineering.
      3. Preprocessing.
      4. Failure probability prediction.
      5. Risk investigation and evidence generation.
    """

    result = prediction_pipeline.predict(input_data)

    # The prediction pipeline returns risk_score as a fraction
    # between 0 and 1. Convert it to a percentage for the UI.
    probability = float(result["risk_score"])
    result["risk_score"] = round(probability * 100, 2)

    result["analysis_summary"] = (
        f"The model estimated a machine failure probability of "
        f"{result['risk_score']:.2f}%. "
        "This assessment combines the trained model's prediction "
        "with the documented operating-condition checks. "
        "It is an experimental result based on the AI4I 2020 dataset."
    )

    return result


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        result=None,
        error=None
    )


@app.route("/predict", methods=["GET", "POST"])
def predict_datapoint():

    if request.method == "GET":
        return render_template(
            "form.html",
            final_result=None
        )

    input_data, validation_error = validate_form_input(request.form)

    if validation_error:
        return render_template(
            "form.html",
            final_result=validation_error
        )

    try:
        result = predict_failure(input_data)

        logging.info(
            "Prediction completed. Risk level: %s, risk score: %s%%",
            result["risk_level"],
            result["risk_score"]
        )

        return render_template(
            "index.html",
            result=result,
            error=None
        )

    except FileNotFoundError:
        app.logger.exception("Model artifact not found.")

        return render_template(
            "form.html",
            final_result=(
                "The trained model is not available. "
                "Please run the MAD training pipeline first."
            )
        )

    except Exception:
        # Keep the detailed traceback in the terminal.
        # Show a user-friendly message in the browser.
        app.logger.exception("MAD prediction failed.")

        return render_template(
            "form.html",
            final_result=(
                "An error occurred while analyzing the machine data. "
                "Check the application terminal for the detailed error."
            )
        )


# ---------------------------------------------------------
# Application entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )