"""Pydantic validation for 30 numerical input fields."""
from typing import Dict
from pydantic import BaseModel, Field, field_validator, ConfigDict

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: Dict[str, float] = Field(min_length=30, max_length=30)

    @field_validator("features")
    @classmethod
    def check_values(cls, values):
        if any(v < 0 or v > 1e7 for v in values.values()):
            raise ValueError("Features must be between 0 and 10000000")
        return values

class PredictionResponse(BaseModel):
    predicted_label: str
    malignant_probability: float
    threshold: float
    model_version: str
