# Script to train machine learning model.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data

# Add the necessary imports for the starter code.
from starter.ml.model import (
    train_model,
    inference,
    compute_model_metrics,
    save_model,
    compute_slice_metrics,
)

# Load the data from the project root.
data_path = Path(__file__).resolve().parents[1] / "data" / "census.csv"
data = pd.read_csv(data_path, skipinitialspace=True)

# Optional: use K-fold cross validation instead of a train-test split.
train, test = train_test_split(data, test_size=0.20, random_state=42)

cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
X_train, y_train, encoder, lb = process_data(
    train, categorical_features=cat_features, label="salary", training=True
)

# Process the test data with the process_data function.
X_test, y_test, encoder, lb = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb
)


# Train and save a model.
model = train_model(X_train, y_train)

model_dir = Path(__file__).resolve().parents[1] / "model"
save_model(model, model_dir / "model.joblib")
save_model(encoder, model_dir / "encoder.joblib")
save_model(lb, model_dir / "lb.joblib")

preds = inference(model, X_test)
precision, recall, fbeta = compute_model_metrics(y_test, preds)
print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {fbeta:.4f}")


output_path = Path(__file__).resolve().parents[1] / "slice_output.txt"
with open(output_path, "w") as f:
    for feature in cat_features:
        slices = compute_slice_metrics(
            test, feature, model, encoder, lb, cat_features
        )
        for category, m in slices.items():
            f.write(
                f"{feature} = {category}: "
                f"precision={m['precision']:.4f}, "
                f"recall={m['recall']:.4f}, "
                f"fbeta={m['fbeta']:.4f}\n"
            )
