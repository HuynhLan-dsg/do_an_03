"""
Nguoi phu trach:
Pham Luong Minh Tien

Endpoint:
- Chan doan benh tim
"""

from fastapi import APIRouter
from pydantic import BaseModel

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree


router = APIRouter()


# ======================
# Train model khi khoi dong
# ======================

X_train, X_test, y_train, y_test = prepare_data()

tree = DecisionTree(
    max_depth=5
)

tree.fit(
    X_train,
    y_train.values
)


# ======================
# Schema nhan du lieu
# ======================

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


# ======================
# API Predict
# ======================

@router.post("/predict")
def predict(data: HeartInput):

    sample = [[

        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal

    ]]

    result = tree.predict(sample)

    prediction = int(result[0])

    return {
        "prediction": prediction,
        "message":
            "Khong mac benh tim"
            if prediction == 0
            else f"Muc do benh tim: {prediction}"
    }