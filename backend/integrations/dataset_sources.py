
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import kaggle
from huggingface_hub import snapshot_download


DATASET_DIR = Path("datasets")
DATASET_DIR.mkdir(exist_ok=True)


def search_kaggle(query: str, limit: int = 15):
    if not os.getenv("KAGGLE_API_TOKEN"):
        raise ValueError("KAGGLE_API_TOKEN missing in .env")

    datasets = kaggle.api.dataset_list(search=query)

    results = []

    for dataset in datasets[:limit]:
        results.append({
            "source": "kaggle",
            "id": dataset.ref,
            "title": dataset.title,
            "description": getattr(dataset, "subtitle", "") or "",
            "downloads": dataset.download_count or 0,
            "url": f"https://www.kaggle.com/datasets/{dataset.ref}"
        })

    return results


def search_huggingface(query: str, limit: int = 15):
    from huggingface_hub import list_datasets

    datasets = list_datasets(
        search=query,
        limit=limit
    )

    results = []

    for dataset in datasets:
        results.append({
            "source": "huggingface",
            "id": dataset.id,
            "title": dataset.id.split("/")[-1],
            "description": getattr(dataset, "description", "") or "",
            "tags": getattr(dataset, "tags", []) or [],
            "downloads": dataset.downloads or 0,
            "url": f"https://huggingface.co/datasets/{dataset.id}"
        })

    return results


def discover_datasets(query: str, limit: int = 15):
    results = []
    errors = []

    for search_function in (search_kaggle, search_huggingface):
        try:
            results.extend(search_function(query, limit))
        except Exception as error:
            errors.append(str(error))
            print(f"Dataset source error: {error}")

    if len(errors) == 2:
        raise RuntimeError("; ".join(errors))

    return results


def download_kaggle_dataset(dataset_id: str):
    if not os.getenv("KAGGLE_API_TOKEN"):
        raise ValueError("KAGGLE_API_TOKEN missing in .env")

    download_path = DATASET_DIR / "kaggle" / dataset_id.replace("/", "_")
    download_path.mkdir(parents=True, exist_ok=True)

    kaggle.api.dataset_download_files(
        dataset_id,
        path=str(download_path),
        unzip=True
    )

    return str(download_path.resolve())


def download_huggingface_dataset(dataset_id: str):
    download_path = DATASET_DIR / "huggingface" / dataset_id.replace("/", "_")

    path = snapshot_download(
        repo_id=dataset_id,
        repo_type="dataset",
        local_dir=str(download_path)
    )

    return str(Path(path).resolve())


def download_approved_dataset(dataset: dict):
    source = dataset.get("source")
    dataset_id = dataset.get("id")

    if not dataset_id:
        raise ValueError("Dataset ID is missing")

    if source == "kaggle":
        return download_kaggle_dataset(dataset_id)

    if source == "huggingface":
        return download_huggingface_dataset(dataset_id)

    raise ValueError(f"Unsupported dataset source: {source}")
