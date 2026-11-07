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


#API 1: Best_k
@router.get("/best-k")
def best_k():

    variances = []

    for k in range(2, 14):

        pca = PCA(k)

        pca.fit(X_train)

        variances.append(
            pca.cumulative_variance()[-1]
        )

    best_k = None

    for k, v in zip(range(2, 14), variances):

        if v >= 0.95:
            best_k = k
            break

    return {
        "best_k": best_k,
        "variance": round(
            variances[best_k - 2] * 100,
            2
        )
    }

#API 2: Slider PCA
@router.get("/k/{k}")
def test_k(k: int):

    if k < 2 or k > 13:

        return {
            "error": "k phai nam trong khoang 2 den 13"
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