# Put the code for your API here.
"""FastAPI application for Census income prediction."""

import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import process_data
from starter.ml.model import inference


# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"

MODEL_PATH = MODEL_DIR / "model.pkl"
ENCODER_PATH = MODEL_DIR / "encoder.pkl"
LB_PATH = MODEL_DIR / "lb.pkl"


# -------------------------------------------------------------------
# Load trained model and encoders
# -------------------------------------------------------------------

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

with open(ENCODER_PATH, "rb") as file:
    encoder = pickle.load(file)

with open(LB_PATH, "rb") as file:
    lb = pickle.load(file)


# -------------------------------------------------------------------
# FastAPI application
# -------------------------------------------------------------------

app = FastAPI(
    title="Census Income Prediction API",
    description=(
        "API that predicts whether a person's annual income "
        "is <=50K or >50K."
    ),
    version="1.0.0",
)


# -------------------------------------------------------------------
# Input schema
# -------------------------------------------------------------------

class CensusData(BaseModel):
    """Input data for Census income prediction."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "age": 37,
                "workclass": "Private",
                "fnlgt": 284582,
                "education": "Masters",
                "education-num": 14,
                "marital-status": "Married-civ-spouse",
                "occupation": "Exec-managerial",
                "relationship": "Husband",
                "race": "White",
                "sex": "Male",
                "capital-gain": 0,
                "capital-loss": 0,
                "hours-per-week": 50,
                "native-country": "United-States",
            }
        },
    )

    age: int = Field(..., examples=[37])
    workclass: str = Field(..., examples=["Private"])
    fnlgt: int = Field(..., examples=[284582])
    education: str = Field(..., examples=["Masters"])

    education_num: int = Field(
        ...,
        alias="education-num",
        examples=[14],
    )

    marital_status: str = Field(
        ...,
        alias="marital-status",
        examples=["Married-civ-spouse"],
    )

    occupation: str = Field(
        ...,
        examples=["Exec-managerial"],
    )

    relationship: str = Field(
        ...,
        examples=["Husband"],
    )

    race: str = Field(
        ...,
        examples=["White"],
    )

    sex: str = Field(
        ...,
        examples=["Male"],
    )

    capital_gain: int = Field(
        ...,
        alias="capital-gain",
        examples=[0],
    )

    capital_loss: int = Field(
        ...,
        alias="capital-loss",
        examples=[0],
    )

    hours_per_week: int = Field(
        ...,
        alias="hours-per-week",
        examples=[50],
    )

    native_country: str = Field(
        ...,
        alias="native-country",
        examples=["United-States"],
    )


CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


# -------------------------------------------------------------------
# GET endpoint
# -------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, str]:
    """Return a welcome message."""
    return {
        "message": "Welcome to the Census Income Prediction API"
    }


# -------------------------------------------------------------------
# POST endpoint
# -------------------------------------------------------------------

@app.post("/predict")
def predict(data: CensusData) -> dict[str, str]:
    """Predict the income category for one Census record."""

    input_dict = data.model_dump(by_alias=True)

    input_df = pd.DataFrame(
        [input_dict]
    )

    X, _, _, _ = process_data(
        input_df,
        categorical_features=CATEGORICAL_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    prediction = inference(
        model,
        X,
    )

    prediction_label = lb.inverse_transform(
        prediction
    )[0]

    return {
        "prediction": str(prediction_label)
    }
