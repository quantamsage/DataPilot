"""Run questions against a user's dataset and keep their analysis history."""

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import AnalysisHistory, Dataset, User
from app.schemas import ColumnInfo
from app.services.ai_provider import AIProvider
from app.services.analysis_pipeline import AnalysisOutcome, PipelineConfig, build_schema_context, run_analysis
from app.services.profile_service import dataset_columns, get_or_create_profile

HISTORY_LIMIT = 20


class QuestionError(Exception):
    """The question itself is not acceptable (empty, too long). Message is user-facing."""


def clean_question(question: str, max_length: int) -> str:
    question = " ".join(question.split())
    if not question:
        raise QuestionError("Please type a question about this dataset.")
    if len(question) > max_length:
        raise QuestionError(f"Questions can be at most {max_length} characters long.")
    return question


def pipeline_config(settings: Settings) -> PipelineConfig:
    return PipelineConfig(
        max_corrections=settings.ai_max_corrections,
        max_rows=settings.query_max_rows,
        timeout_seconds=settings.query_timeout_seconds,
        explanation_rows=settings.ai_explanation_rows,
    )


def _attempts_made(outcome: AnalysisOutcome) -> int:
    # Every failed attempt is recorded; a final answer/refusal/provider error adds one more request.
    return len(outcome.attempts) + (0 if outcome.status == "failed" else 1)


def restricted_columns(columns: list[ColumnInfo]) -> dict[str, str]:
    """Columns the SQL validator must protect: name -> "strict" | "identifier".

    A text column with no interpretation record (an older upload that could not
    be classified) is treated as strict: refusing is safer than a wrong number.
    """
    restricted: dict[str, str] = {}
    for column in columns:
        if column.restriction:
            restricted[column.column_name] = column.restriction
        elif column.interpretation is None and column.detected_type == "text":
            restricted[column.column_name] = "strict"
    return restricted


def ask_question(
    db: Session,
    datasets_engine: Engine,
    settings: Settings,
    provider: AIProvider,
    user: User,
    dataset: Dataset,
    question: str,
) -> AnalysisHistory:
    """Answer ``question`` about ``dataset`` (already checked to belong to ``user``) and store it."""
    if dataset.user_id != user.id:  # defence in depth; routes already enforce ownership
        raise PermissionError("Dataset does not belong to this user.")
    question = clean_question(question, settings.max_question_length)

    profile = get_or_create_profile(db, datasets_engine, dataset)
    columns = dataset_columns(dataset)
    schema_context = build_schema_context(dataset.row_count, columns, profile)
    outcome = run_analysis(
        question,
        provider=provider,
        schema_context=schema_context,
        db_path=settings.datasets_database_path,
        table_name=dataset.table_name,
        config=pipeline_config(settings),
        restricted_columns=restricted_columns(columns),
    )

    entry = AnalysisHistory(
        dataset_id=dataset.id,
        user_id=user.id,
        question=question,
        status=outcome.status,
        generated_sql=outcome.sql,
        query_results=outcome.result.to_json() if outcome.result is not None else None,
        ai_explanation=outcome.explanation,
        error_message=outcome.error,
        attempt_count=_attempts_made(outcome),
        chart_spec=outcome.chart.model_dump() if outcome.chart is not None else None,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def list_history(db: Session, user: User, dataset: Dataset, limit: int = HISTORY_LIMIT) -> list[AnalysisHistory]:
    """Most recent analyses of ``dataset`` by ``user`` (never another user's)."""
    return list(
        db.scalars(
            select(AnalysisHistory)
            .where(AnalysisHistory.dataset_id == dataset.id, AnalysisHistory.user_id == user.id)
            .order_by(AnalysisHistory.created_at.desc(), AnalysisHistory.id.desc())
            .limit(limit)
        )
    )
