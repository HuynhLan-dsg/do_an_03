"""
API du doan benh tim
Su dung Decision Tree tu viet bang NumPy
"""

import numpy as np
import pandas as pd

from fastapi import APIRouter
from pydantic import BaseModel

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree


router = APIRouter()


# 1. Lay du lieu va bo tien xu ly
X_train, X_test, y_train, y_test, scaler, feature_names = (
    prepare_data(return_preprocessor=True)
)


# 2. Huan luyen Decision Tree
tree = DecisionTree(max_depth=5)

tree.fit(
    X_train,
    y_train.values
)


# 3. Schema du lieu dau vao
class HeartInput(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


# 4. API du doan
@router.post("/predict")
def predict(data: HeartInput):

    # Chuyen du lieu nhan duoc thanh DataFrame
    df = pd.DataFrame([data.model_dump()])

    # One-Hot Encoding
    df = pd.get_dummies(
        df,
        columns=[
            "cp",
            "restecg",
            "slope",
            "thal"
        ],
        dtype=int
    )

    # Dua ve dung 22 cot va dung thu tu
    df = df.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Chuan hoa bang scaler da huan luyen
    X_new = scaler.transform(df)

    # Du doan
    result = tree.predict(X_new)

    prediction = int(result[0])
    explanation = tree.explain_prediction(
    X_new[0],
    feature_names
    )
    message = (
    "Khong co benh tim theo nhan du lieu"
    if prediction == 0
    else f"Co benh tim theo mo hinh (nhan {prediction})"
    )

    return {
        "prediction": prediction,
        "message": message,
        "rules": explanation["rules"]
    }