from fastapi import APIRouter

from backend.app.config import APP_NAME

router = APIRouter()


@router.get("/")
def root():
    return {"status": "ok", "application": APP_NAME}


@router.get("/health")
def health():
    return {"status": "healthy"}