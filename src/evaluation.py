"""Persistent evaluation logging for the shopping assistant."""
from __future__ import annotations

import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src import config

EVALUATION_DB = config.PROCESSED_DIR / "evaluation.db"


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else EVALUATION_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _database(db_path: str | Path | None = None):
    db = _connect(db_path)
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db(db_path: str | Path | None = None) -> None:
    with _database(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS query_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                operation TEXT NOT NULL DEFAULT 'qa',
                query TEXT NOT NULL,
                provider TEXT,
                model TEXT,
                success INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                api_cost_usd REAL,
                evidence_count INTEGER,
                answer_quality INTEGER CHECK (
                    answer_quality IS NULL OR answer_quality BETWEEN 1 AND 5
                ),
                total_claims INTEGER,
                grounded_claims INTEGER,
                failure_reason TEXT,
                failure_cause TEXT,
                improvement TEXT,
                judge_score INTEGER,
                judge_groundedness_pct REAL,
                judge_relevance_score INTEGER,
                judge_completeness_score INTEGER,
                judge_verdict TEXT,
                judge_feedback TEXT,
                CHECK (
                    total_claims IS NULL OR total_claims >= 0
                ),
                CHECK (
                    grounded_claims IS NULL OR grounded_claims >= 0
                ),
                CHECK (
                    total_claims IS NULL OR grounded_claims IS NULL
                    OR grounded_claims <= total_claims
                )
            )
            """
        )
        existing = {
            row["name"] for row in db.execute("PRAGMA table_info(query_evaluations)")
        }
        migrations = {
            "failure_cause": "TEXT",
            "improvement": "TEXT",
            "judge_score": "INTEGER",
            "judge_groundedness_pct": "REAL",
            "judge_relevance_score": "INTEGER",
            "judge_completeness_score": "INTEGER",
            "judge_verdict": "TEXT",
            "judge_feedback": "TEXT",
        }
        for column, sql_type in migrations.items():
            if column not in existing:
                db.execute(
                    f"ALTER TABLE query_evaluations ADD COLUMN {column} {sql_type}"
                )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_query_evaluations_created "
            "ON query_evaluations(created_at)"
        )


def log_query(
    query: str,
    *,
    operation: str = "qa",
    provider: str | None = None,
    model: str | None = None,
    success: bool = True,
    latency_ms: float = 0.0,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    api_cost_usd: float | None = None,
    evidence_count: int | None = None,
    failure_reason: str | None = None,
    judge_result: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> int:
    init_db(db_path)
    with _database(db_path) as db:
        cursor = db.execute(
            """
            INSERT INTO query_evaluations (
                operation, query, provider, model, success, latency_ms,
                input_tokens, output_tokens, api_cost_usd, evidence_count,
                failure_reason, judge_score, judge_groundedness_pct,
                judge_relevance_score, judge_completeness_score,
                judge_verdict, judge_feedback
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                operation, str(query), provider, model, int(bool(success)),
                max(0.0, float(latency_ms)), input_tokens, output_tokens,
                api_cost_usd, evidence_count, failure_reason,
                judge_result.get("overall_score") if judge_result else None,
                judge_result.get("groundedness_pct") if judge_result else None,
                judge_result.get("relevance_score") if judge_result else None,
                judge_result.get("completeness_score") if judge_result else None,
                judge_result.get("verdict") if judge_result else None,
                (
                    judge_result.get("feedback")
                    or judge_result.get("error")
                ) if judge_result else None,
            ),
        )
        return int(cursor.lastrowid)


def save_human_evaluation(
    query_id: int,
    *,
    answer_quality: int | None,
    total_claims: int | None,
    grounded_claims: int | None,
    db_path: str | Path | None = None,
) -> None:
    if answer_quality is not None and not 1 <= int(answer_quality) <= 5:
        raise ValueError("Answer quality must be between 1 and 5.")
    if total_claims is None or int(total_claims) == 0:
        total_claims = None
        grounded_claims = None
    else:
        total_claims = int(total_claims)
        grounded_claims = int(grounded_claims or 0)
        if total_claims < 0 or grounded_claims < 0 or grounded_claims > total_claims:
            raise ValueError("Grounded claims must be between 0 and total claims.")
    with _database(db_path) as db:
        db.execute(
            """
            UPDATE query_evaluations
            SET answer_quality = ?, total_claims = ?, grounded_claims = ?
            WHERE id = ?
            """,
            (answer_quality, total_claims, grounded_claims, int(query_id)),
        )


def get_evaluations(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with _database(db_path) as db:
        rows = db.execute(
            "SELECT * FROM query_evaluations ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_summary(db_path: str | Path | None = None) -> dict[str, Any]:
    rows = get_evaluations(db_path)
    if not rows:
        return {
            "total_queries": 0, "failed_queries": 0, "success_rate_pct": None,
            "average_latency_ms": None, "p95_latency_ms": None,
            "average_answer_quality": None, "grounded_claim_ratio": None,
            "input_tokens": None, "output_tokens": None, "api_cost_usd": None,
            "average_judge_score": None, "average_judge_groundedness_pct": None,
        }

    latencies = sorted(float(row["latency_ms"] or 0) for row in rows)
    p95_index = max(0, min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1))
    rated = [int(row["answer_quality"]) for row in rows if row["answer_quality"] is not None]
    total_claims = sum(int(row["total_claims"] or 0) for row in rows)
    grounded_claims = sum(int(row["grounded_claims"] or 0) for row in rows)
    known_input = [row["input_tokens"] for row in rows if row["input_tokens"] is not None]
    known_output = [row["output_tokens"] for row in rows if row["output_tokens"] is not None]
    known_cost = [row["api_cost_usd"] for row in rows if row["api_cost_usd"] is not None]
    failed = sum(not bool(row["success"]) for row in rows)
    judge_scores = [
        float(row["judge_score"]) for row in rows
        if row["judge_score"] is not None
    ]
    judge_groundedness = [
        float(row["judge_groundedness_pct"]) for row in rows
        if row["judge_groundedness_pct"] is not None
    ]

    return {
        "total_queries": len(rows),
        "failed_queries": failed,
        "success_rate_pct": 100.0 * (len(rows) - failed) / len(rows),
        "average_latency_ms": sum(latencies) / len(latencies),
        "p95_latency_ms": latencies[p95_index],
        "average_answer_quality": sum(rated) / len(rated) if rated else None,
        "grounded_claim_ratio": grounded_claims / total_claims if total_claims else None,
        "input_tokens": sum(known_input) if known_input else None,
        "output_tokens": sum(known_output) if known_output else None,
        "api_cost_usd": sum(known_cost) if known_cost else None,
        "average_judge_score": (
            sum(judge_scores) / len(judge_scores) if judge_scores else None
        ),
        "average_judge_groundedness_pct": (
            sum(judge_groundedness) / len(judge_groundedness)
            if judge_groundedness else None
        ),
    }


def save_failure_analysis(
    query_id: int,
    *,
    cause: str,
    improvement: str,
    db_path: str | Path | None = None,
) -> None:
    with _database(db_path) as db:
        db.execute(
            """
            UPDATE query_evaluations
            SET failure_cause = ?, improvement = ?
            WHERE id = ?
            """,
            (cause.strip() or None, improvement.strip() or None, int(query_id)),
        )

def clear_evaluations(db_path: str | Path | None = None) -> None:
    with _database(db_path) as db:
        db.execute("DELETE FROM query_evaluations")
