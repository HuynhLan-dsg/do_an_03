"""
Nguoi phu trach:
Huynh Van Lan

Endpoint:
- Chay PCA
- Lay variance ratio
- Lay cumulative variance
"""

from fastapi import APIRouter

from data.tien_xu_ly import prepare_data
from models.giam_chieu import PCA

router = APIRouter()

X_train, X_test, y_train, y_test = prepare_data()

# so thuoc tinh sau One-Hot
NUM_FEATURES = X_train.shape[1]


# API 1: Best K
@router.get("/best-k")
def best_k():

    variances = []

    for k in range(2, NUM_FEATURES + 1):

        pca = PCA(k)

        pca.fit(X_train)

        variances.append(
            pca.cumulative_variance()[-1]
        )

    best_k_value = None

    for k, v in zip(
        range(2, NUM_FEATURES + 1),
        variances
    ):

        if v >= 0.95:

            best_k_value = k
            break

    if best_k_value is None:

        return {
            "message": "Khong tim thay k dat 95% variance"
        }

    return {
        "best_k": best_k_value,
        "variance": round(
            variances[best_k_value - 2] * 100,
            2
        )
    }


# API 2: Slider PCA
@router.get("/k/{k}")
def test_k(k: int):

    if k < 2 or k > NUM_FEATURES:

        return {
            "error":
            f"k phai nam trong khoang 2 den {NUM_FEATURES}"
        }

    pca = PCA(k)

    pca.fit(X_train)

    variance = (
        pca.cumulative_variance()[-1]
    )

    return {
        "k": k,
        "variance": round(
            variance * 100,
            2
        )
    }