import os
from uuid import UUID

import httpx
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.research import ResearchTask

load_dotenv()

security = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> UUID:

    if not credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required"
        )

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_ANON_KEY")

    if not url or not key:
        raise HTTPException(
            status_code=503,
            detail="Authentication service not configured"
        )

    try:
        response = httpx.get(
            f"{url.rstrip('/')}/auth/v1/user",
            headers={
                "apikey": key,
                "Authorization": f"Bearer {credentials.credentials}"
            },
            timeout=10
        )

    except httpx.HTTPError:
        raise HTTPException(
            status_code=503,
            detail="Authentication service unavailable"
        )

    if response.status_code in (401, 403):
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session"
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=503,
            detail="Authentication verification failed"
        )

    try:
        return UUID(response.json()["id"])

    except (KeyError, ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=401,
            detail="Invalid user identity"
        )


def verify_task_ownership(
    request: Request,
    user_id: UUID = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    request.state.user_id = user_id

    task_id = request.path_params.get("task_id")

    if task_id is None:
        if request.url.path.rstrip("/") == "/research-tasks":
            return user_id

        raise HTTPException(
            status_code=403,
            detail="Task ownership could not be verified"
        )

    try:
        task_id = int(task_id)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail="Invalid task ID"
        )

    task = db.query(ResearchTask).filter(
        ResearchTask.id == task_id,
        ResearchTask.user_id == user_id
    ).first()

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Research task not found"
        )

    return user_id
