from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, Depends, HTTPException, APIRouter, Request
from backend.services.auth import verify_task_ownership
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.research import ResearchTask
from backend.schemas.research import (
    ResearchTaskCreate,
    ResearchTaskResponse,
    DatasetApprovalRequest
)
from backend.integrations.dataset_sources import download_approved_dataset
from backend.agents.dataset_discovery import discover_and_rank_datasets
from backend.agents.orchestrator import build_workflow


app = FastAPI(
    title="Finch",
    description="Autonomous AI Research & Experimentation Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Welcome to Finch!", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


protected_router = APIRouter(
    dependencies=[Depends(verify_task_ownership)]
)


@protected_router.post("/research-tasks", response_model=ResearchTaskResponse, status_code=201)
def create_research_task(request: Request, task: ResearchTaskCreate, db: Session = Depends(get_db)):
    new_task = ResearchTask(
        user_id=request.state.user_id,
        title=task.title,
        problem_description=task.problem_description
    )

    db.add(new_task)
    db.commit()
    db.refresh(new_task)

    return new_task


@protected_router.get("/research-tasks", response_model=list[ResearchTaskResponse])
def get_research_tasks(request: Request, db: Session = Depends(get_db)):
    return db.query(ResearchTask).filter(
        ResearchTask.user_id == request.state.user_id
    ).order_by(
        ResearchTask.created_at.desc()
    ).all()


@protected_router.get("/research-tasks/{task_id}", response_model=ResearchTaskResponse)
def get_research_task(task_id: int, db: Session = Depends(get_db)):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="Research task not found")

    return task


@protected_router.post("/research-tasks/{task_id}/discover-datasets")
def discover_task_datasets(task_id: int, db: Session = Depends(get_db)):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="Research task not found")

    try:
        candidates = discover_and_rank_datasets(
            task.problem_description,
            limit=5
        )

        if not candidates:
            raise HTTPException(status_code=404, detail="No relevant datasets found")

        task.status = "awaiting_dataset_approval"
        db.commit()

        return {
            "task_id": task.id,
            "status": task.status,
            "dataset_candidates": candidates
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@protected_router.post("/research-tasks/{task_id}/approve-dataset")
def approve_dataset(
    task_id: int,
    request: DatasetApprovalRequest,
    db: Session = Depends(get_db)
):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="Research task not found")

    if not request.approved:
        raise HTTPException(status_code=400, detail="Dataset approval is required")

    task.selected_dataset = request.selected_dataset
    task.dataset_approved = True
    task.dataset_path = None
    task.status = "dataset_approved"

    db.commit()

    return {
        "message": "Dataset approved successfully",
        "task_id": task.id,
        "selected_dataset": task.selected_dataset
    }


@protected_router.post("/research-tasks/{task_id}/download-dataset")
def download_dataset(task_id: int, db: Session = Depends(get_db)):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="Research task not found")

    if not task.dataset_approved or not task.selected_dataset:
        raise HTTPException(
            status_code=400,
            detail="Dataset must be approved before downloading"
        )

    try:
        dataset_path = download_approved_dataset(task.selected_dataset)

        task.dataset_path = dataset_path
        task.status = "dataset_downloaded"
        db.commit()

        return {
            "message": "Dataset downloaded successfully",
            "task_id": task.id,
            "dataset_path": dataset_path
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(error))



def persist_research_result(db, task_id, result):
    import json
    from sqlalchemy import text

    def serialize(value):
        return json.dumps(
            value,
            default=lambda x: (
                x.item() if hasattr(x, "item")
                else str(x)
            ),
            allow_nan=False
        )

    row = db.execute(
        text("""
            INSERT INTO research_results (
                task_id,
                data_profile,
                experiment_results,
                best_model,
                optimization,
                reproducibility,
                data_quality,
                leakage_analysis,
                target_column,
                positive_label,
                report_content,
                structured_report,
                artifact_paths
            )
            VALUES (
                :task_id,
                CAST(:data_profile AS JSONB),
                CAST(:experiment_results AS JSONB),
                CAST(:best_model AS JSONB),
                CAST(:optimization AS JSONB),
                CAST(:reproducibility AS JSONB),
                CAST(:data_quality AS JSONB),
                CAST(:leakage_analysis AS JSONB),
                :target_column,
                :positive_label,
                :report_content,
                CAST(:structured_report AS JSONB),
                CAST(:artifact_paths AS JSONB)
            )
            RETURNING id
        """),
        {
            "task_id": task_id,
            "data_profile": serialize(result.get("data_profile")),
            "experiment_results": serialize(result.get("experiment_results")),
            "best_model": serialize(result.get("best_model")),
            "optimization": serialize(result.get("optimization")),
            "reproducibility": serialize(result.get("reproducibility")),
            "data_quality": serialize(result.get("data_quality")),
            "leakage_analysis": serialize(result.get("leakage_analysis")),
            "target_column": result.get("target_column"),
            "positive_label": result.get("positive_label"),
            "report_content": result.get("final_report"),
            "structured_report": serialize(result.get("structured_report")),
            "artifact_paths": serialize(result.get("artifact_paths") or {})
        }
    )

    return row.scalar_one()


@protected_router.post("/research-tasks/{task_id}/run")
def run_research(
    task_id: int,
    target_column: str | None = None,
    positive_label: str | None = None,
    db: Session = Depends(get_db)
):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="Research task not found")

    if not task.dataset_approved or not task.dataset_path:
        raise HTTPException(
            status_code=400,
            detail="Approve and download a dataset before running research"
        )

    if task.status in {
        "research_running",
        "dataset_discovery_running",
        "dataset_downloading",
        "data_analysis_running",
        "ml_experimentation_running",
        "research_reporting_running"
    }:
        raise HTTPException(
            status_code=409,
            detail="Research is already running for this task"
        )

    task.status = "research_running"
    task.started_at = datetime.now(timezone.utc)
    task.completed_at = None
    db.commit()

    initial_state = {
        "task_id": task.id,
        "title": task.title,
        "problem_description": task.problem_description,
        "dataset_candidates": [],
        "selected_dataset": task.selected_dataset,
        "dataset_approved": task.dataset_approved,
        "dataset_path": task.dataset_path,
    "dataset_fingerprint": None,
        "data_profile": None,
        "leakage_analysis": None,
        "data_quality": None,
        "target_column": target_column,
        "positive_label": positive_label,
        "experiment_results": [],
        "best_model": None,
        "optimization": {},
    "reproducibility": {},
        "evaluation_paths": {},
        "final_report": None,
        "artifact_paths": None,
        "status": "pending",
        "errors": []
    }

    try:
        workflow = build_workflow()
        result = initial_state.copy()

        task.status = "data_analysis_running"
        db.commit()

        stage_statuses = {
            "data_analysis": "ml_experimentation_running",
            "ml_experimentation": "research_reporting_running",
            "research_reporting": "research_reporting_running"
        }

        for update in workflow.stream(
            initial_state,
            stream_mode="updates"
        ):
            for node_name, node_result in update.items():

                if not isinstance(node_result, dict):
                    continue

                result.update(node_result)

                if result.get("status") == "failed":
                    task.status = "failed"
                    db.commit()
                    break

                task.status = stage_statuses.get(
                    node_name,
                    task.status
                )

                db.commit()

                print(f"Finch progress: {task.status}")

            if result.get("status") == "failed":
                break

        result_id = None

        if result["status"] == "research_completed":
            result_id = persist_research_result(
                db,
                task_id,
                result
            )

        task.status = result["status"]
        task.completed_at = datetime.now(timezone.utc)
        db.commit()

        if result["status"] == "failed":
            raise HTTPException(
                status_code=500,
                detail=result["errors"]
            )

        return {
            "task_id": task.id,
            "status": result["status"],
            "result_id": result_id,
            "data_profile": result["data_profile"],
            "best_model": result["best_model"],
            "experiment_results": result["experiment_results"],
            "report": result["final_report"],
            "artifacts": result["artifact_paths"]
        }

    except HTTPException:
        raise
    except Exception as error:
        db.rollback()
        task.status = "failed"
        task.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=500, detail=str(error))


def recover_stale_research_tasks():
    db = next(get_db())

    try:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=2)

        stale_tasks = db.query(ResearchTask).filter(
            ResearchTask.status == "research_running",
            ResearchTask.started_at < cutoff
        ).all()

        for task in stale_tasks:
            task.status = "failed"
            task.completed_at = datetime.now(timezone.utc)

        db.commit()

        return len(stale_tasks)

    finally:
        db.close()



@protected_router.post("/research-tasks/{task_id}/auto-run")
def auto_run_research(
    task_id: int,
    db: Session = Depends(get_db)
):
    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    if task.status in {
        "research_running",
        "dataset_discovery_running",
        "dataset_downloading",
        "data_analysis_running",
        "ml_experimentation_running",
        "research_reporting_running"
    }:
        raise HTTPException(
            status_code=409,
            detail="Research is already running"
        )

    from backend.activity import log_activity

    def emit(action, message, status="running", details=None):
        log_activity(
            task_id, "dataset_discovery",
            action, message, status, details
        )

    try:
        task.status = "dataset_discovery_running"
        task.started_at = datetime.now(timezone.utc)
        task.completed_at = None
        db.commit()

        from time import monotonic

        execution_started = monotonic()

        log_activity(
            task_id,
            "orchestrator",
            "research_started",
            "Autonomous research execution initiated",
            "running",
            {"title": task.title}
        )

        candidates = discover_and_rank_datasets(
            task.problem_description,
            limit=5,
            task_id=task_id
        )

        if not candidates:
            raise ValueError("No relevant datasets found")

        from backend.agents.data_analyst import infer_research_target

        errors = []
        selected = None

        for candidate in candidates[:3]:

            try:
                task.status = "dataset_downloading"
                db.commit()

                name = candidate.get("title") or candidate["id"]

                emit(
                    "dataset_downloading",
                    f"Downloading {name}",
                    details={
                        "dataset": name,
                        "source": candidate.get("source"),
                        "relevance_score": candidate.get("relevance_score")
                    }
                )

                dataset_path = download_approved_dataset(candidate)

                emit(
                    "dataset_downloaded",
                    f"Downloaded {name}",
                    "completed",
                    {"dataset": name}
                )

                emit(
                    "dataset_validation",
                    f"Validating {name} for binary classification"
                )

                infer_research_target(
                    dataset_path,
                    task.problem_description
                )

                selected = candidate

                emit(
                    "dataset_validated",
                    f"Validated {name}",
                    "completed",
                    {"dataset": name}
                )
                break

            except Exception as error:
                emit(
                    "candidate_rejected",
                    "Dataset download or validation failed",
                    "warning",
                    {"dataset": candidate.get("title") or candidate.get("id")}
                )

                errors.append(
                    f"{candidate['id']}: {error}"
                )

        if selected is None:
            raise ValueError(
                "No suitable dataset found: " + "; ".join(errors)
            )

        task.selected_dataset = selected
        task.dataset_approved = True
        task.dataset_path = dataset_path
        task.status = "dataset_downloaded"

        db.commit()

        emit(
            "dataset_selected",
            f"Selected {selected.get('title') or selected['id']}",
            "completed",
            {
                "dataset": selected.get("title") or selected["id"],
                "source": selected.get("source"),
                "relevance_score": selected.get("relevance_score")
            }
        )

        log_activity(
            task_id,
            "orchestrator",
            "workflow_started",
            "Delegating to analysis, experimentation and reporting agents"
        )

        result = run_research(
            task_id=task_id,
            target_column=None,
            positive_label=None,
            db=db
        )

        log_activity(
            task_id,
            "orchestrator",
            "research_completed",
            "Autonomous research completed successfully",
            "completed",
            {
                "duration_seconds": round(
                    monotonic() - execution_started, 2
                ),
                "best_model": (result.get("best_model") or {}).get("name")
            }
        )

        return result

    except HTTPException as error:
        log_activity(
            task_id,
            "orchestrator",
            "research_failed",
            "Research execution failed",
            "failed",
            {"status_code": error.status_code}
        )
        raise

    except Exception as error:
        db.rollback()
        task.status = "failed"
        task.completed_at = datetime.now(timezone.utc)
        db.commit()

        log_activity(
            task_id,
            "orchestrator",
            "research_failed",
            "Autonomous research execution failed",
            "failed",
            {"error_type": type(error).__name__}
        )

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@protected_router.get("/research-tasks/{task_id}/activity")
def get_research_activity(
    task_id: int,
    db: Session = Depends(get_db)
):
    from sqlalchemy import text

    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    rows = db.execute(
        text("""
            SELECT id, agent, action, message,
                   status, details, created_at
            FROM research_activity
            WHERE task_id = :task_id
            ORDER BY id ASC
        """),
        {"task_id": task_id}
    ).mappings().all()

    return {
        "task_id": task_id,
        "events": [dict(row) for row in rows]
    }


@protected_router.get("/research-tasks/{task_id}/results")
def get_research_results(
    task_id: int,
    result_id: int | None = None,
    db: Session = Depends(get_db)
):
    from sqlalchemy import text

    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id
    ).first()

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    query = """
        SELECT
            id AS result_id,
            task_id,
            data_profile,
            experiment_results,
            best_model,
            optimization,
            reproducibility,
            data_quality,
            leakage_analysis,
            target_column,
            positive_label,
            report_content AS report,
            structured_report,
            created_at
        FROM research_results
        WHERE task_id = :task_id
    """

    params = {"task_id": task_id}

    if result_id is not None:
        query += " AND id = :result_id"
        params["result_id"] = result_id

    query += " ORDER BY id DESC LIMIT 1"

    result = db.execute(
        text(query),
        params
    ).mappings().first()

    if not result:
        raise HTTPException(
            status_code=404,
            detail="No saved research results found"
        )

    return dict(result)


from backend.services.code_generator import register_exports
register_exports(protected_router)

from backend.services.research_chat import register_research_chat
register_research_chat(protected_router)

app.include_router(protected_router)
