"""Run:  python -m src.pipelines.training_pipeline"""
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


def run():
    train_path, val_path, test_path, report = DataIngestion().initiate_data_ingestion()

    X, y, frames, preprocessors = DataTransformation().initiate_data_transformation(train_path, val_path, test_path)

    summary = ModelTrainer().initiate_model_training(X, y, frames, preprocessors, report)

    for name, r in summary["results"].items():
        t = r["test"]
        print(f"{name:18s} precision={t['precision']:.3f} recall={t['recall']:.3f} f1={t['f1']:.3f}")

    print("Selected model:", summary["selected_model"])
    print("Recall by failure mode:", summary["selected_recall_by_mode"])
    print("NumPy vs sklearn max difference:", summary["numpy_vs_sklearn_max_probability_difference"])


if __name__ == "__main__":
    run()