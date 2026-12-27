from pathlib import Path

from fastapi import FastAPI

from starter.ml.model import load_model

app = FastAPI()

model_dir = Path(__file__).resolve().parent / "model"
model = load_model(model_dir / "model.joblib")
encoder = load_model(model_dir / "encoder.joblib")
lb = load_model(model_dir / "lb.joblib")


@app.get("/")
def read_root() -> dict:
    return {"message": "Hello, World!"}
