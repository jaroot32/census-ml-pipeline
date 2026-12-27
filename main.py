from pathlib import Path

from fastapi import FastAPI

from pydantic import BaseModel, Field

import pandas as pd

from starter.ml.data import process_data
from starter.ml.model import inference, load_model


class Item(BaseModel):
    age: int = Field(..., description="Age")
    workclass: str = Field(..., description="Workclass")
    fnlgt: int = Field(..., description="Final Weight")
    education: str = Field(..., description="Education")
    education_num: int = Field(alias="education-num")
    marital_status: str = Field(alias="marital-status")
    occupation: str = Field(..., description="Occupation")
    relationship: str = Field(..., description="Relationship")
    race: str = Field(..., description="Race")
    sex: str = Field(..., description="Sex")
    capital_gain: int = Field(alias="capital-gain")
    capital_loss: int = Field(alias="capital-loss")
    hours_per_week: int = Field(alias="hours-per-week")
    native_country: str = Field(alias="native-country")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "age": 39,
                    "workclass": "State-gov",
                    "fnlgt": 77516,
                    "education": "Bachelors",
                    "education-num": 13,
                    "marital-status": "Never-married",
                    "occupation": "Adm-clerical",
                    "relationship": "Not-in-family",
                    "race": "White",
                    "sex": "Male",
                    "capital-gain": 2174,
                    "capital-loss": 0,
                    "hours-per-week": 40,
                    "native-country": "United-States"
                }
            ]
        }
    }


app = FastAPI()

model_dir = Path(__file__).resolve().parent / "model"
model = load_model(model_dir / "model.joblib")
encoder = load_model(model_dir / "encoder.joblib")
lb = load_model(model_dir / "lb.joblib")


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


@app.get("/")
def read_root() -> dict:
    return {"message": "Hello, World!"}


@app.post("/predict")
def predict(item: Item) -> dict:
    """
    Predict the income category for a given input item.

    Parameters
    ----------
    item : Item
        Input data for prediction.

    Returns
    -------
    dict
        A dictionary containing the predicted income category.
    """
    # Convert the input item to a DataFrame
    input_data = item.model_dump(by_alias=True)
    input_df = pd.DataFrame([input_data])

    # Process the input data
    X, _, _, _ = process_data(
        input_df,
        categorical_features=cat_features,
        label=None,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    # Make prediction
    preds = inference(model, X)

    # Convert prediction to readable format
    pred_label = lb.inverse_transform(preds)[0]

    return {"prediction": pred_label}
