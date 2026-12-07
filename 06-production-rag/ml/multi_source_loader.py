from pathlib import Path
from typing import Any
import kagglehub
import pandas as pd


def normalize_kaggle_source(
    dataset_slug: str,
    tenant_id: str,
    code_prefix: str,
    title_col: str,
    body_col: str,
    lake_zone: str = "semantic",
    trust_tier: str = "authoritative",
    effective_from: str = "2026-01-01",
    effective_to: str | None = None,
    concepts: list[str] | None = None,
    max_rows: int = 15,
) -> list[dict[str, Any]]:
    """
    Download a Kaggle dataset and normalize a small slice into the shared
    corpus + governance schema used by 06-production-rag.
    """
    ds_dir = Path(kagglehub.dataset_download(dataset_slug))
    csv_files = sorted(ds_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {ds_dir}")

    df = pd.read_csv(csv_files[0]).dropna(subset=[title_col, body_col]).head(max_rows)
    records: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        code = f"{code_prefix}-{idx:02d}"
        chunk_id = f"{code}#0"
        topic = str(row[title_col]).strip()
        content = str(row[body_col]).strip()
        header = f"[Tenant: {tenant_id} | Doc: {code} | Topic: {topic}]"
        records.append({
            "chunk_id": chunk_id,
            "tenant_id": tenant_id,
            "policy_code": code,
            "intent": topic.lower().replace(" ", "_")[:60],
            "header": header,
            "content": content,
            "indexed_text": f"{header}\n{content}",
            "lake_zone": lake_zone,
            "trust_tier": trust_tier,
            "data_classification": "internal",
            "effective_from": effective_from,
            "effective_to": effective_to,
            "concepts": concepts or [tenant_id.lower()],
            "slots": [],
            "lineage_ref": {
                "source_dataset": dataset_slug,
                "record_index": idx - 1,
                "policy_code": code,
            },
        })

    return records
