"""Dataset pages: list, upload, overview/preview and deletion."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.config import Settings
from app.dependencies import get_datasets_engine, get_db, get_settings, require_user
from app.models import Dataset, User
from app.services.dataset_service import (
    DatasetUploadError,
    create_dataset,
    delete_dataset,
    get_dataset_for_user,
    get_preview,
    list_datasets,
)
from app.services.file_parser import SUPPORTED_EXTENSIONS
from app.services.interpretation import DATE_ORDERS, NUMBER_FORMATS
from app.services.profile_service import get_or_create_profile
from app.web import flash, redirect, render

router = APIRouter(prefix="/datasets")


def get_owned_dataset(
    dataset_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
) -> Dataset:
    """Load a dataset owned by the current user, or 404 (never reveal other users' datasets)."""
    dataset = get_dataset_for_user(db, user, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404)
    return dataset


@router.get("", response_class=HTMLResponse)
def dataset_list(request: Request, user: User = Depends(require_user), db: Session = Depends(get_db)) -> Response:
    return render(request, "datasets/list.html", {"user": user, "datasets": list_datasets(db, user)})


def _upload_page(request: Request, user: User, settings: Settings, **extra: object) -> dict[str, object]:
    return {
        "user": user,
        "accept": ",".join(SUPPORTED_EXTENSIONS),
        "max_size_mb": settings.max_upload_size_mb,
        "number_format": "auto",
        "date_order": "auto",
        **extra,
    }


@router.get("/upload", response_class=HTMLResponse)
def upload_page(
    request: Request,
    user: User = Depends(require_user),
    settings: Settings = Depends(get_settings),
) -> Response:
    return render(request, "datasets/upload.html", _upload_page(request, user, settings))


@router.post("/upload", response_class=HTMLResponse)
def upload_submit(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(""),
    number_format: str = Form("auto"),
    date_order: str = Form("auto"),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
    settings: Settings = Depends(get_settings),
) -> Response:
    limit = settings.max_upload_size_bytes
    content = file.file.read(limit + 1)
    try:
        if number_format not in NUMBER_FORMATS or date_order not in DATE_ORDERS:
            raise DatasetUploadError("Please choose a number format and date order from the lists.")
        if len(content) > limit:
            raise DatasetUploadError(f"The file is larger than the {settings.max_upload_size_mb} MB limit.")
        dataset = create_dataset(
            db, datasets_engine, user, file.filename, content,
            display_name=name, number_format=number_format, date_order=date_order,
        )
    except DatasetUploadError as exc:
        context = _upload_page(
            request, user, settings, errors=[str(exc)], name=name,
            number_format=number_format if number_format in NUMBER_FORMATS else "auto",
            date_order=date_order if date_order in DATE_ORDERS else "auto",
        )
        return render(request, "datasets/upload.html", context, status_code=400)

    flash(request, f"Uploaded “{dataset.name}”: {dataset.row_count:,} rows, {dataset.column_count} columns.", "success")
    return redirect(f"/datasets/{dataset.id}")


@router.get("/{dataset_id}", response_class=HTMLResponse)
def dataset_detail(
    request: Request,
    page: int = Query(1),
    user: User = Depends(require_user),
    dataset: Dataset = Depends(get_owned_dataset),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
    settings: Settings = Depends(get_settings),
) -> Response:
    # Profile first: it also records how older uploads' columns can be used.
    profile = get_or_create_profile(db, datasets_engine, dataset)
    preview = get_preview(datasets_engine, dataset, page=page, page_size=settings.preview_page_size)
    context = {"user": user, "dataset": dataset, "preview": preview, "profile": profile, "active_tab": "overview"}
    return render(request, "datasets/detail.html", context)


@router.get("/{dataset_id}/quality", response_class=HTMLResponse)
def dataset_quality(
    request: Request,
    user: User = Depends(require_user),
    dataset: Dataset = Depends(get_owned_dataset),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
) -> Response:
    profile = get_or_create_profile(db, datasets_engine, dataset)
    context = {"user": user, "dataset": dataset, "profile": profile, "active_tab": "quality"}
    return render(request, "datasets/quality.html", context)


@router.post("/{dataset_id}/delete")
def dataset_delete(
    request: Request,
    dataset: Dataset = Depends(get_owned_dataset),
    db: Session = Depends(get_db),
    datasets_engine: Engine = Depends(get_datasets_engine),
) -> Response:
    name = dataset.name
    delete_dataset(db, datasets_engine, dataset)
    flash(request, f"Deleted “{name}”.", "info")
    return redirect("/datasets")
