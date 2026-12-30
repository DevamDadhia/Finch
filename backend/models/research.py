from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON
from sqlalchemy.sql import func

from backend.models.base import Base


class ResearchTask(Base):
    __tablename__ = "research_tasks"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(UUID(as_uuid=True), nullable=True)
    title = Column(String(255), nullable=False)
    problem_description = Column(Text, nullable=False)
    status = Column(String(50), default="pending", nullable=False)

    selected_dataset = Column(JSON, nullable=True)
    dataset_approved = Column(Boolean, default=False, nullable=False)
    dataset_path = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
