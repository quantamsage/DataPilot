"""AI analysis page: ask questions about a dataset and review earlier answers."""

from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import HTMLResponse
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.dependencies import get_ai_provider, get_datasets_engine, get_db, get_settings, require_user
from app.models import Dataset, User
from app.routers.datasets import get_owned_dataset
from app.services.ai_provider import AIProvider
from app.services.analysis_service import QuestionError, ask_question, list_history
from app.services.chart_builder import load_chart_spec
from app.services.profile_service import get_or_create_profile
from app.web import redirect, render

router = APIRouter(prefix="/datasets")

EXAMPLE_QUESTIONS = (
    "Which five rows have the highest values?",
    "What is the average per month?",
    "How many records are there per category?",
)


def _page(
    request: Request,
    *,
    user: User,
    dataset: Dataset,
    db: Session,
    datasets_engine: Engine,
    settings: Settings,
    provider: AIProvider | None,
    errors: list[str] | None = None,
    question: str = "",
    status_code: int = 200,
) -> HTMLResponse:
    history = list_history(db, user, dataset)
    # Stored specs are re-validated before rendering; anything invalid renders no chart.
    charts = {item.id: spec for item in history if (spec := load_chart_spec(item.chart_spec)) is not None}
    context = {
        "user": user,
        "dataset": dataset,
        "profile": get_or_create_profile(db, datasets_engine, dataset),
        "history": history,
        "charts": charts,
        "ai_configured": provider is not None,
        "max_question_length": settings.max_question_length,
        "examples": EXAMPLE_QUESTIONS,
        "errors": errors or [],
        "question": question,
        "active_tab": "analyze",
    }
    return render(request, "datasets/analyze.html", context, status_code=status_code)


@router.get("/{dataset_id}/analyze", response_class=HTMLResponse)
def analyze_page(
    request: Request,
    user: User = Depends(require_user),
    dataset: Dataset = Depends(get_owned_dataset),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
    settings: Settings = Depends(get_settings),
    provider: AIProvider | None = Depends(get_ai_provider),
) -> Response:
    return _page(request, user=user, dataset=dataset, db=db, datasets_engine=datasets_engine, settings=settings, provider=provider)


@router.post("/{dataset_id}/analyze", response_class=HTMLResponse)
def analyze_submit(
    request: Request,
    question: str = Form(""),
    user: User = Depends(require_user),
    dataset: Dataset = Depends(get_owned_dataset),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
    settings: Settings = Depends(get_settings),
    provider: AIProvider | None = Depends(get_ai_provider),
) -> Response:
    page_args = dict(user=user, dataset=dataset, db=db, datasets_engine=datasets_engine, settings=settings, provider=provider)
    if provider is None:
        errors = ["AI analysis is not configured on this server. Set ANTHROPIC_API_KEY and restart DataPilot."]
        return _page(request, **page_args, errors=errors, question=question, status_code=503)
    try:
        entry = ask_question(db, datasets_engine, settings, provider, user, dataset, question)
    except QuestionError as exc:
        return _page(request, **page_args, errors=[str(exc)], question=question, status_code=400)
    return redirect(f"/datasets/{dataset.id}/analyze#analysis-{entry.id}")
