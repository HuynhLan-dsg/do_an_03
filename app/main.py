from fastapi import FastAPI

from app.api.du_lieu import router as du_lieu_router
from app.api.giam_chieu import (
    router as pca_router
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