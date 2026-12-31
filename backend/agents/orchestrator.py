from backend.activity import log_activity
from langgraph.graph import StateGraph, START, END

from backend.schemas.workflow import WorkflowState
from backend.agents.data_analyst import analyze_dataset, prepare_dataset, detect_data_leakage, assess_data_quality, generate_dataset_fingerprint
from backend.agents.ml_experimentation import run_classification_experiments
from backend.agents.model_evaluation import generate_evaluation_plots

from backend.agents.research_reporting import (
    generate_research_report,
    format_research_report,
    save_research_artifacts
)


def data_analysis_node(state: WorkflowState):
    def emit(action, message, status="running", details=None):
        log_activity(
            state["task_id"], "data_analyst",
            action, message, status, details
        )

    try:
        emit("eda_started", "Starting exploratory data analysis")
        profile = analyze_dataset(state["dataset_path"])

        emit(
            "dataset_profiled",
            f"Dataset contains {profile['rows']} rows and {profile['columns']} columns",
            "completed",
            {
                "rows": profile["rows"],
                "columns": profile["columns"]
            }
        )

        from backend.agents.data_analyst import load_dataset

        df = load_dataset(state["dataset_path"])

        from backend.agents.data_analyst import infer_research_target

        emit(
            "target_detection",
            "Identifying target column and positive label"
        )

        target_info = infer_research_target(
            dataset_path=state["dataset_path"],
            problem_description=state["problem_description"]
        )

        target_column = target_info["target_column"]
        positive_label = target_info["positive_label"]

        profile["target_column"] = target_column
        profile["positive_label"] = positive_label
        profile["target_selection_reasoning"] = target_info["reasoning"]

        print(f"Detected target: {target_column}")
        print(f"Detected positive label: {positive_label}")

        emit(
            "target_detected",
            f"Target identified: {target_column}",
            "completed",
            {
                "target_column": target_column,
                "positive_label": positive_label
            }
        )

        emit("leakage_check", "Checking for potential data leakage")

        leakage_analysis = detect_data_leakage(
            df=df,
            target_column=target_column
        )

        emit(
            "leakage_checked",
            "Data leakage assessment completed",
            "completed",
            leakage_analysis
        )

        emit("quality_check", "Analyzing missing values and class imbalance")

        data_quality = assess_data_quality(
            df=df,
            target_column=target_column
        )

        emit(
            "quality_checked",
            "Data quality assessment completed",
            "completed",
            data_quality
        )

        emit(
            "fingerprint_generation",
            "Generating dataset fingerprint for reproducibility"
        )

        dataset_fingerprint = generate_dataset_fingerprint(
            state["dataset_path"]
        )

        emit(
            "eda_completed",
            "Exploratory data analysis completed",
            "completed",
            {
                "rows": profile["rows"],
                "columns": profile["columns"],
                "target_column": target_column,
                "positive_label": positive_label
            }
        )

        profile["leakage_analysis"] = leakage_analysis

        return {
            "data_profile": profile,
            "target_column": target_column,
            "positive_label": positive_label,
            "leakage_analysis": leakage_analysis,
            "data_quality": data_quality,
            "dataset_fingerprint": dataset_fingerprint,
            "status": "data_analyzed"
        }

    except Exception as error:
        import logging
        logging.getLogger(__name__).exception("EDA failed for task %s", state["task_id"])
        emit(
            "analysis_failed",
            f"Data analysis failed ({type(error).__name__})",
            "failed",
            {"error_type": type(error).__name__}
        )
        return {
            "status": "failed",
            "errors": [str(error)]
        }


def ml_experimentation_node(state: WorkflowState):
    def emit(action, message, status="running", details=None):
        log_activity(
            state["task_id"],
            "ml_experimentation",
            action,
            message,
            status,
            details
        )

    try:
        emit(
            "preprocessing_started",
            "Preparing features and splitting the dataset"
        )
        prepared_data = prepare_dataset(
            dataset_path=state["dataset_path"],
            target_column=state["target_column"]
        )

        emit(
            "dataset_split_completed",
            "Training and testing datasets prepared",
            "completed",
            {
                "training_rows": len(prepared_data["X_train"]),
                "testing_rows": len(prepared_data["X_test"]),
                "features": prepared_data["X_train"].shape[1]
            }
        )

        results = run_classification_experiments(
            prepared_data,
            task_id=state["task_id"],
            positive_label=state.get("positive_label", "Yes")
        )

        emit(
            "evaluation_plots_started",
            "Generating model evaluation visualizations"
        )

        from backend.services.code_generator import export_run
        model_exports = export_run(state, results)

        evaluation_paths = generate_evaluation_plots(
            model=results["best_model"],
            X_test=prepared_data["X_test"],
            y_test=prepared_data["y_test"],
            positive_label=state.get("positive_label", "Yes")
        )

        emit(
            "evaluation_plots_completed",
            "Evaluation plots generated successfully",
            "completed",
            {"plots": list(evaluation_paths.keys())}
        )

        emit(
            "experimentation_completed",
            "ML experimentation completed successfully",
            "completed",
            {
                "best_model": results["best_model_name"],
                "metrics": results["best_metrics"]
            }
        )

        return {
            "model_exports": model_exports,
            "experiment_results": results["results"],
            "best_model": {
                "name": results["best_model_name"],
                "metrics": results["best_metrics"]
            },
            "optimization": results.get("optimization", {}),
            "reproducibility": results.get("reproducibility", {}),
            "evaluation_paths": evaluation_paths,
            "status": "experiments_completed"
        }

    except Exception as error:
        emit(
            "experimentation_failed",
            "ML experimentation failed",
            "failed",
            {"error_type": type(error).__name__}
        )
        return {
            "status": "failed",
            "errors": [str(error)]
        }


def research_reporting_node(state: WorkflowState):
    def emit(action, message, status="running", details=None):
        log_activity(
            state["task_id"],
            "research_reporting",
            action,
            message,
            status,
            details
        )

    try:
        emit(
            "report_generation_started",
            "Preparing research findings and evaluation metrics"
        )
        experiment_results = {
            "results": state["experiment_results"],
            "best_model_name": state["best_model"]["name"],
            "best_metrics": state["best_model"]["metrics"],
            "optimization": state.get("optimization", {}),
            "reproducibility": {
                **state.get("reproducibility", {}),
                "dataset_fingerprint": state.get("dataset_fingerprint", {})
            },
            "evaluation_paths": state.get("evaluation_paths", {}),
            "leakage_analysis": state.get("leakage_analysis", {}),
            "data_quality": state.get("data_quality", {}),
            "dataset_fingerprint": state.get("dataset_fingerprint", {})
        }

        emit(
            "research_summary",
            "Generating research summary and model recommendations",
            details={
                "best_model": state["best_model"]["name"],
                "models_compared": len(state["experiment_results"]),
                "dataset_rows": state["data_profile"]["rows"]
            }
        )

        report = generate_research_report(
            experiment_results,
            dataset_rows=state["data_profile"]["rows"]
        )

        emit(
            "report_generated",
            "Research report generated successfully",
            "completed"
        )

        emit(
            "saving_artifacts",
            "Saving research report and experiment results"
        )

        paths = save_research_artifacts(
            experiment_results,
            report
        )

        paths["evaluation_plots"] = state.get(
            "evaluation_paths", {}
        )

        from pathlib import Path
        from backend.services.pdf_report import render_pdf

        exports = dict(state["model_exports"])
        pdf_path = Path(exports["research_pipeline.py"]).with_name("research_report.pdf")
        try:
            exports["research_report.pdf"] = render_pdf(state, report, pdf_path)
        except Exception as pdf_error:
            emit("pdf_failed", "PDF export failed. Other results remain available.",
                 "warning", {"error_type": type(pdf_error).__name__})
        else:
            emit("pdf_saved", "PDF research report generated", "completed",
                 {"filename": "research_report.pdf"})
        paths["exports"] = exports
        formatted_report = format_research_report(report)

        emit(
            "artifacts_saved",
            "Research artifacts saved successfully",
            "completed",
            {
                "artifacts": list(paths.keys()),
                "plots": list(state.get("evaluation_paths", {}).keys())
            }
        )

        emit(
            "reporting_completed",
            "Research reporting completed successfully",
            "completed",
            {
                "best_model": state["best_model"]["name"],
                "metrics": state["best_model"]["metrics"]
            }
        )

        return {
            "final_report": formatted_report,
            "structured_report": report,
            "artifact_paths": paths,
            "status": "research_completed"
        }

    except Exception as error:
        emit(
            "reporting_failed",
            "Research report generation failed",
            "failed",
            {"error_type": type(error).__name__}
        )
        return {
            "status": "failed",
            "errors": [str(error)]
        }


def route_after_analysis(state: WorkflowState):
    return "continue" if state.get("status") == "data_analyzed" else "end"


def route_after_experiments(state: WorkflowState):
    return "continue" if state.get("status") == "experiments_completed" else "end"


def build_workflow():
    workflow = StateGraph(WorkflowState)

    workflow.add_node("data_analysis", data_analysis_node)
    workflow.add_node("ml_experimentation", ml_experimentation_node)
    workflow.add_node("research_reporting", research_reporting_node)

    workflow.add_edge(START, "data_analysis")

    workflow.add_conditional_edges(
        "data_analysis",
        route_after_analysis,
        {"continue": "ml_experimentation", "end": END}
    )

    workflow.add_conditional_edges(
        "ml_experimentation",
        route_after_experiments,
        {"continue": "research_reporting", "end": END}
    )

    workflow.add_edge("research_reporting", END)

    return workflow.compile()
