from datetime import datetime
from pydantic import BaseModel


class ResearchTaskCreate(BaseModel):
    title: str
    problem_description: str


class ResearchTaskResponse(BaseModel):
    id: int
    title: str
    problem_description: str
    status: str

    selected_dataset: dict | None = None
    dataset_approved: bool = False
    dataset_path: str | None = None

    created_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None

    class Config:
        from_attributes = True


class DatasetApprovalRequest(BaseModel):
    selected_dataset: dict
    approved: bool
