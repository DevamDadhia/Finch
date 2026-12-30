import json
import logging

from sqlalchemy import text
from backend.database import get_db

logger = logging.getLogger(__name__)


def log_activity(
    task_id: int,
    agent: str,
    action: str,
    message: str,
    status: str = "running",
    details: dict | None = None
):
    session = get_db()
    db = next(session)

    try:
        db.execute(
            text("""
                INSERT INTO research_activity
                (task_id, agent, action, message, status, details)
                VALUES
                (:task_id, :agent, :action, :message,
                 :status, CAST(:details AS JSONB))
            """),
            {
                "task_id": task_id,
                "agent": agent,
                "action": action,
                "message": message,
                "status": status,
                "details": json.dumps(details or {}, default=str)
            }
        )

        db.commit()

    except Exception:
        db.rollback()
        logger.exception("Failed to record research activity")

    finally:
        session.close()
