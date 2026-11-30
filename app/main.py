from fastapi import FastAPI

from app.api.du_lieu import router as du_lieu_router
from app.api.giam_chieu import (
    router as pca_router
)
from app.api.du_doan import (
    router as predict_router
)
from app.api.huan_luyen import (
    router as train_router
)

app = FastAPI()

@app.get("/")
def home():
    return {
        "message": "Heart Disease API"
    }

app.include_router(
    du_lieu_router,
    prefix="/du-lieu"
)
app.include_router(
    pca_router,
    prefix="/pca"
)
app.include_router(
    predict_router,
    prefix="/predict"
)
app.include_router(
    train_router,
    prefix="/train"
)