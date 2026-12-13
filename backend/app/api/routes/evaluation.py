"""Evaluation benchmark execution, history, and run comparison endpoints."""

import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.security import verify_api_key
from app.database.session import get_db
from app.evaluation.service import EvaluationService, _to_run_out
from app.schemas.evaluation import (
    EvaluationCompareResponse,
    EvaluationRunOut,
    EvaluationRunRequest,
)

router = APIRouter(
    prefix="/evaluation",
    tags=["Evaluation & Benchmarks"],
    dependencies=[Depends(verify_api_key)],
)

_REPO_ROOT = Path(__file__).resolve().parents[4]


@router.post("/run", response_model=EvaluationRunOut, status_code=status.HTTP_202_ACCEPTED)
async def trigger_evaluation(
    body: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    sync: bool = Query(default=False, description="Run synchronously when true (useful in tests)"),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EvaluationRunOut:
    service = EvaluationService(settings)
    run = await service.create_and_start_run(db, body, run_inline=sync)
    if not sync:
        background_tasks.add_task(service.execute_run, run.id, body)
    return _to_run_out(run)


@router.get("/runs", response_model=list[EvaluationRunOut])
async def list_evaluation_runs(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[EvaluationRunOut]:
    service = EvaluationService(settings)
    runs = await service.list_runs(db)
    return [_to_run_out(r) for r in runs]


@router.get("/runs/{run_id}", response_model=EvaluationRunOut)
async def get_evaluation_run(
    run_id: str,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EvaluationRunOut:
    service = EvaluationService(settings)
    run = await service.get_run(db, run_id)
    return _to_run_out(run)


@router.get("/compare", response_model=EvaluationCompareResponse)
async def compare_evaluation_runs(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EvaluationCompareResponse:
    service = EvaluationService(settings)
    return await service.compare_runs(db)


@router.get("/published-reports")
async def list_published_reports(settings: Settings = Depends(get_settings)) -> dict:
    """Expose offline CLI benchmark reports stored under evaluation/reports/."""
    reports_dir = Path(settings.eval_reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = _REPO_ROOT / reports_dir
    summary_file = reports_dir / "benchmark_summary.json"
    if not summary_file.exists():
        return {"available": False, "experiments": [], "failure_analysis": []}
    return {"available": True, **json.loads(summary_file.read_text(encoding="utf-8"))}
