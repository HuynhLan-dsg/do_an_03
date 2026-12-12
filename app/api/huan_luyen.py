"""
Nguoi phu trach:
Huynh Van Lan

Chuc nang:
- Huan luyen Decision Tree
- Dieu chinh sieu tham so
- Huan luyen voi PCA hoac khong PCA
- Danh gia Accuracy, F1 Score, Confusion Matrix
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from data.tien_xu_ly import prepare_data
from models.decision_tree import DecisionTree
from models.giam_chieu import PCA

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)


router = APIRouter()


# ==========================================
# 1. SCHEMA NHAN THAM SO HUAN LUYEN
# ==========================================

class TrainInput(BaseModel):

    max_depth: int = Field(
        default=5,
        ge=1,
        le=20
    )

    min_samples_split: int = Field(
        default=2,
        ge=2,
        le=100
    )

    use_pca: bool = False

    n_components: int = Field(
        default=16,
        ge=1,
        le=22
    )


# ==========================================
# 2. HAM HUAN LUYEN DUNG CHUNG
# ==========================================

def run_training(config: TrainInput):

    # Lay du lieu da tien xu ly
    X_train, X_test, y_train, y_test = prepare_data()

    # Luu so dac trung ban dau
    original_features = X_train.shape[1]

    # Neu nguoi dung chon PCA
    if config.use_pca:

        pca = PCA(
            n_components=config.n_components
        )

        # Fit PCA tren tap train
        X_train = pca.fit_transform(X_train)

        # Chi transform tap test
        X_test = pca.transform(X_test)

    # Tao Decision Tree
    tree = DecisionTree(
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split
    )

    # Huan luyen
    tree.fit(
        X_train,
        y_train.to_numpy()
    )

    # Du doan
    predictions = tree.predict(X_test)

    # Tinh Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Tinh F1 Score
    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    # Tinh Confusion Matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2, 3, 4]
    )

    # Tra ve ket qua
    return {
        "message": "Huan luyen thanh cong",

        "config": {
            "max_depth": config.max_depth,
            "min_samples_split": config.min_samples_split,
            "use_pca": config.use_pca,
            "n_components": (
                config.n_components
                if config.use_pca
                else None
            )
        },

        "original_features": original_features,

        "features_after_pca": X_train.shape[1],

        "accuracy": round(float(accuracy), 4),

        "f1_score": round(float(f1), 4),

        "confusion_matrix": cm.tolist()
    }


# ==========================================
# 3. API HUAN LUYEN CU
# ==========================================

@router.get("/train")
def train_model():

    config = TrainInput(
        max_depth=5,
        min_samples_split=2,
        use_pca=False
    )

    return run_training(config)


# ==========================================
# 4. API HUAN LUYEN CO THAM SO
# ==========================================

@router.post("/train-config")
def train_with_config(config: TrainInput):

    return run_training(config)