from typing import TypedDict, Optional


class WorkflowState(TypedDict):
    # Research task
    task_id: int
    title: str
    problem_description: str

    # Dataset discovery and approval
    dataset_candidates: list[dict]
    selected_dataset: Optional[dict]
    dataset_approved: bool
    dataset_path: Optional[str]
    dataset_fingerprint: Optional[dict]

    # Data analysis
    data_profile: Optional[dict]
    leakage_analysis: Optional[dict]
    data_quality: Optional[dict]
    target_column: Optional[str]
    positive_label: Optional[str]

    # ML experimentation
    experiment_results: list[dict]
    best_model: Optional[dict]
    optimization: Optional[dict]
    reproducibility: Optional[dict]
    evaluation_paths: Optional[dict]
    model_exports: Optional[dict]

    # Research reporting
    final_report: Optional[str]
    structured_report: Optional[dict]
    artifact_paths: Optional[dict]

    # Workflow tracking
    status: str
    errors: list[str]
