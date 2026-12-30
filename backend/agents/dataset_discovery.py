from backend.activity import log_activity
import os
import re
import json
import math

from dotenv import load_dotenv
from groq import Groq
from backend.integrations.dataset_sources import discover_datasets

load_dotenv()

STOP_WORDS = {
    "a", "an", "the", "and", "or", "for", "of",
    "to", "in", "on", "with", "based", "from",
    "using", "by", "is", "are", "build", "create",
    "model", "dataset", "data", "machine", "learning",
    "want", "need", "research", "develop", "system"
}


def tokenize(text):
    return {
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP_WORDS and len(word) > 2
    }


def generate_search_queries(problem_description):

    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate exactly three concise dataset search queries. "
                        "Query 1: canonical dataset or domain name, 1-3 words. "
                        "Query 2: domain and prediction target, 2-4 words. "
                        "Query 3: alternative relevant dataset name, 2-4 words. "
                        "Never include feature lists or unnecessary words. "
                        "Avoid words like dataset, prediction, machine learning, "
                        "classification, Kaggle, and Hugging Face. "
                        "Preserve the specific research domain in every query. "
                        "For Titanic survival use Titanic, Titanic survival, "
                        "Titanic passengers. "
                        "For phishing detection use phishing URLs, "
                        "malicious URLs, phishing websites. "
                        "Return only a JSON object with a queries array."
                    )
                },
                {
                    "role": "user",
                    "content": problem_description
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        queries = result.get("queries", [])

        queries = [
            q.strip() for q in queries
            if isinstance(q, str) and q.strip()
        ]

        if queries:
            return list(dict.fromkeys(queries))[:3]

    except Exception as error:
        print(f"Query generation fallback: {error}")

    return [" ".join(sorted(tokenize(problem_description)))]



def search_terms(problem, queries):
    topic = re.split(
        r"\b(?:based on|using|given|from|with)\b",
        problem, 1, flags=re.I
    )[0]

    skip = STOP_WORDS | {
        "predict", "whether", "classify", "detect",
        "detection", "prediction", "classification",
        "binary", "kaggle", "hugging", "face",
        "their", "will", "would", "could", "please"
    }

    def words(text):
        return list(dict.fromkeys(
            w for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) > 2 and w not in skip
        ))

    core = words(topic) or words(problem)
    short = []

    for query in queries:
        terms = words(query)

        if 1 <= len(terms) <= 4 and set(terms).intersection(core):
            short.append(" ".join(terms))

    if core and not short:
        short.append(" ".join(core[:4]))

    return list(dict.fromkeys(short))[:3]


def calculate_relevance(dataset, queries):
    title = tokenize(str(dataset.get("title") or "").split("/")[-1])
    title |= tokenize(str(dataset.get("id") or "").split("/")[-1])

    metadata = tokenize(
        str(dataset.get("description") or "") + " " +
        str(dataset.get("tags") or "")
    )

    best = 0.0

    for query in queries:
        terms = tokenize(query)
        hits = terms & title

        if not hits:
            continue

        coverage = len(hits) / len(terms)
        context = len(terms & (title | metadata)) / len(terms)
        precision = len(hits) / len(title)

        if len(hits) == 1 and len(terms) > 1 and context < 1:
            generic = {
                "passenger", "survival", "class", "age",
                "gender", "transactions", "customer",
                "credit", "card", "url", "urls"
            }

            if title == hits and not hits.intersection(generic):
                best = max(best, 0.61)

            continue

        score = (
            0.65 * coverage
            + 0.20 * context
            + 0.15 * precision
        )

        best = max(best, score)

    return best


def discover_and_rank_datasets(
    problem_description: str,
    limit: int = 5,
    task_id: int | None = None
):

    def emit(action, message, status="running", details=None):
        if task_id is not None:
            log_activity(
                task_id, "dataset_discovery",
                action, message, status, details
            )

    emit("query_generation", "Generating dataset search queries")

    queries = search_terms(problem_description, generate_search_queries(problem_description))

    emit(
        "queries_generated",
        "Dataset search queries generated",
        "completed",
        {"queries": queries}
    )

    print("Search queries:", queries)

    unique_datasets = {}

    for query in queries:

        if not query:
            continue

        emit(
            "dataset_search",
            f"Searching Kaggle and Hugging Face: {query}",
            details={"query": query}
        )

        datasets = discover_datasets(
            query=query,
            limit=max(limit, 15)
        )

        emit(
            "search_completed",
            f"Found {len(datasets)} datasets",
            "completed",
            {"query": query, "count": len(datasets)}
        )

        for dataset in datasets:

            key = f"{dataset['source']}:{dataset['id']}"

            unique_datasets[key] = dataset

    emit(
        "dataset_ranking",
        f"Ranking {len(unique_datasets)} unique datasets"
    )

    ranked_datasets = []

    for dataset in unique_datasets.values():

        relevance = calculate_relevance(dataset, queries)

        if relevance < 0.60:
            continue

        popularity = min(
            math.log10(max(dataset.get("downloads") or 0, 0) + 1) / 7,
            1.0
        )

        dataset["relevance_score"] = round(relevance, 4)

        dataset["ranking_score"] = round(
            0.95 * relevance + 0.05 * popularity,
            4
        )

        ranked_datasets.append(dataset)

    ranked_datasets.sort(
        key=lambda item: item["ranking_score"],
        reverse=True
    )

    candidates = ranked_datasets[:3]

    emit(
        "ranking_completed",
        f"Shortlisted {len(candidates)} relevant datasets",
        "completed",
        {
            "candidates": [
                {
                    "title": d.get("title"),
                    "id": d.get("id"),
                    "source": d.get("source"),
                    "relevance_score": d.get("relevance_score")
                }
                for d in candidates
            ]
        }
    )

    return candidates
