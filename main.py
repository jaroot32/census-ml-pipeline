from pathlib import Path

from fastapi import FastAPI

from starter.ml.model import load_model

from pydantic import BaseModel, Field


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


@app.get("/")
def read_root() -> dict:
    return {"message": "Hello, World!"}
