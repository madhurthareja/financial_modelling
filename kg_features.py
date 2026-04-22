"""Knowledge graph feature extraction utilities backed by Neo4j."""

from __future__ import annotations

from collections import Counter
import os
import re
from typing import Any
from urllib.parse import urlsplit
import warnings

import pandas as pd


def _safe_rel_name(name: str) -> str:
    text = (name or "unknown").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "unknown"


def _resolve_auth(user: str | None, password: str | None) -> tuple[str, str]:
    resolved_user = user or os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME")
    resolved_password = password or os.getenv("NEO4J_PASSWORD")
    if not resolved_user or not resolved_password:
        raise ValueError(
            "Neo4j credentials are required. Provide kg_user/kg_password or set "
            "NEO4J_USER and NEO4J_PASSWORD environment variables."
        )
    return resolved_user, resolved_password


def _fetch_kg_rows(
    companies: list[str],
    *,
    kg_uri: str,
    kg_user: str | None,
    kg_password: str | None,
    kg_database: str,
    kg_timeout_s: float,
) -> list[dict[str, Any]]:
    try:
        from neo4j import GraphDatabase
        from neo4j.exceptions import ServiceUnavailable
    except Exception as exc:
        raise ImportError(
            "Neo4j driver is not installed. Install it with: pip install neo4j"
        ) from exc

    user, password = _resolve_auth(kg_user, kg_password)

    query = """
    UNWIND $companies AS symbol
    OPTIONAL MATCH (c:Company {symbol: symbol})
    WITH symbol, c
    OPTIONAL MATCH (c)-[rout:RELATION]->(nout:Company)
    WITH symbol, c,
         collect(DISTINCT nout.symbol) AS out_neighbors,
         collect(coalesce(rout.type, 'UNKNOWN')) AS out_rel_types
    OPTIONAL MATCH (nin:Company)-[rin:RELATION]->(c)
    WITH symbol, c, out_neighbors, out_rel_types,
         collect(DISTINCT nin.symbol) AS in_neighbors,
         collect(coalesce(rin.type, 'UNKNOWN')) AS in_rel_types
    OPTIONAL MATCH (c)-[:RELATION]->(:Company)-[:RELATION]->(twohop:Company)
    RETURN symbol,
           c IS NOT NULL AS company_present,
           out_neighbors,
           in_neighbors,
           out_rel_types,
           in_rel_types,
           count(DISTINCT twohop) AS two_hop_out_degree
    """

    schema_query = """
    CALL db.labels() YIELD label
    WITH collect(label) AS labels
    CALL db.relationshipTypes() YIELD relationshipType
    RETURN labels, collect(relationshipType) AS rel_types
    """

    candidate_uris = [kg_uri]
    if kg_uri.startswith("neo4j://"):
        parsed = urlsplit(kg_uri)
        host = parsed.netloc
        path = parsed.path or ""
        query_str = f"?{parsed.query}" if parsed.query else ""
        candidate_uris.append(f"bolt://{host}{path}{query_str}")

    last_error: Exception | None = None
    for candidate_uri in candidate_uris:
        driver = GraphDatabase.driver(
            candidate_uri,
            auth=(user, password),
            connection_timeout=kg_timeout_s,
        )
        try:
            with driver.session(database=kg_database) as session:
                schema = session.run(schema_query).single()
                labels = set(schema.get("labels", []) or []) if schema else set()
                rel_types = set(schema.get("rel_types", []) or []) if schema else set()
                if "Company" not in labels or "RELATION" not in rel_types:
                    warnings.warn(
                        "Neo4j graph schema not found (expected label 'Company' and relationship "
                        "type 'RELATION'). Returning empty KG snapshot features. "
                        "Load your KG CSV first.",
                        RuntimeWarning,
                    )
                    return []
                return session.run(query, companies=companies).data()
        except ServiceUnavailable as exc:
            last_error = exc
            # Common local setup: neo4j:// requires routing; bolt:// does direct connect.
            continue
        finally:
            driver.close()

    if last_error is not None:
        tried = ", ".join(candidate_uris)
        raise RuntimeError(
            "Could not connect to Neo4j with the configured URI(s): "
            f"{tried}. If you're using a single local instance, prefer bolt://127.0.0.1:7687. "
            f"Original error: {last_error}"
        ) from last_error

    raise RuntimeError("Could not connect to Neo4j for an unknown reason.")


def build_kg_snapshot_features(
    companies: list[str],
    *,
    kg_uri: str,
    kg_user: str | None = None,
    kg_password: str | None = None,
    kg_database: str = "neo4j",
    kg_timeout_s: float = 30.0,
) -> pd.DataFrame:
    """Build graph-structural features for each company symbol.

    These are static snapshot features from the current graph state. They are safe
    to broadcast across dates when the graph does not contain relation timestamps.
    """
    symbols = sorted({str(s).strip() for s in companies if pd.notna(s) and str(s).strip()})
    if not symbols:
        return pd.DataFrame(columns=["company"]) 

    rows = _fetch_kg_rows(
        symbols,
        kg_uri=kg_uri,
        kg_user=kg_user,
        kg_password=kg_password,
        kg_database=kg_database,
        kg_timeout_s=kg_timeout_s,
    )

    out_rows: list[dict[str, Any]] = []
    for row in rows:
        company = str(row.get("symbol", "")).strip()
        out_neighbors = [x for x in (row.get("out_neighbors") or []) if x]
        in_neighbors = [x for x in (row.get("in_neighbors") or []) if x]
        out_types = [_safe_rel_name(x) for x in (row.get("out_rel_types") or []) if x]
        in_types = [_safe_rel_name(x) for x in (row.get("in_rel_types") or []) if x]

        merged_neighbors = set(out_neighbors)
        merged_neighbors.update(in_neighbors)

        payload: dict[str, Any] = {
            "company": company,
            "kg_company_present": int(bool(row.get("company_present", False))),
            "kg_out_degree": float(len(set(out_neighbors))),
            "kg_in_degree": float(len(set(in_neighbors))),
            "kg_total_degree": float(len(merged_neighbors)),
            "kg_two_hop_out_degree": float(row.get("two_hop_out_degree", 0) or 0),
            "kg_out_edge_count": float(len(out_types)),
            "kg_in_edge_count": float(len(in_types)),
        }

        for rel_name, rel_count in Counter(out_types).items():
            payload[f"kg_out_rel_{rel_name}"] = float(rel_count)
        for rel_name, rel_count in Counter(in_types).items():
            payload[f"kg_in_rel_{rel_name}"] = float(rel_count)

        out_rows.append(payload)

    out = pd.DataFrame(out_rows)
    if out.empty:
        return pd.DataFrame(columns=["company"])

    numeric_cols = [c for c in out.columns if c.startswith("kg_")]
    out[numeric_cols] = out[numeric_cols].fillna(0.0)
    return out


def attach_kg_snapshot_features(
    df: pd.DataFrame,
    *,
    company_col: str = "company",
    kg_uri: str,
    kg_user: str | None = None,
    kg_password: str | None = None,
    kg_database: str = "neo4j",
    kg_timeout_s: float = 30.0,
    kg_fill_value: float = 0.0,
) -> pd.DataFrame:
    """Left-join snapshot KG features by company symbol."""
    out = df.copy()
    companies = out[company_col].dropna().astype(str).unique().tolist()
    kg_df = build_kg_snapshot_features(
        companies,
        kg_uri=kg_uri,
        kg_user=kg_user,
        kg_password=kg_password,
        kg_database=kg_database,
        kg_timeout_s=kg_timeout_s,
    )

    merged = out.merge(kg_df, how="left", left_on=company_col, right_on="company")
    if "company_y" in merged.columns:
        merged = merged.drop(columns=["company_y"])
    if "company_x" in merged.columns:
        merged = merged.rename(columns={"company_x": company_col})

    kg_cols = [c for c in merged.columns if c.startswith("kg_")]
    if kg_cols:
        merged[kg_cols] = merged[kg_cols].fillna(float(kg_fill_value))
    return merged
