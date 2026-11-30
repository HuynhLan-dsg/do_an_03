"""
Nguoi phu trach:
Pham Luong Minh Tien

Endpoint:
- Huan luyen Decision Tree
"""

from fastapi import APIRouter

from data.tien_xu_ly import prepare_data

from models.decision_tree import DecisionTree

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

router = APIRouter()
@router.get("/train")
def train_model():

    X_train, X_test, y_train, y_test = (
        prepare_data()
    )

    tree = DecisionTree(
        max_depth=5
    )

    tree.fit(
        X_train,
        y_train.values
    )

    pred = tree.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )

    f1 = f1_score(
        y_test,
        pred,
        average="weighted"
    )

    return {

        "message":
            "Model da duoc huan luyen",

        "accuracy":
            round(
                accuracy,
                4
            ),

        "f1_score":
            round(
                f1,
                4
            )
    }