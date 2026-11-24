"""Dashboard (home) page."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from app.dependencies import require_user
from app.models import User
from app.web import render

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, user: User = Depends(require_user)) -> HTMLResponse:
    return render(request, "dashboard.html", {"user": user})
