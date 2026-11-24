"""Dashboard (home) page."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.dependencies import get_db, require_user
from app.models import User
from app.services.dataset_service import count_datasets, list_datasets, total_rows
from app.web import render

router = APIRouter()

RECENT_DATASETS_LIMIT = 5


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, user: User = Depends(require_user), db: Session = Depends(get_db)) -> HTMLResponse:
    context = {
        "user": user,
        "dataset_count": count_datasets(db, user),
        "total_rows": total_rows(db, user),
        "recent_datasets": list_datasets(db, user, limit=RECENT_DATASETS_LIMIT),
    }
    return render(request, "dashboard.html", context)
