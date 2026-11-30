from src import evaluation


def test_evaluation_metrics_and_annotations(tmp_path):
    db_path = tmp_path / "evaluation.db"
    query_id = evaluation.log_query(
        "آیا این محصول دوام خوبی دارد؟",
        provider="Cloud (QBC13 API)",
        model="test-model",
        success=True,
        latency_ms=250,
        input_tokens=120,
        output_tokens=80,
        api_cost_usd=0.0005,
        evidence_count=4,
        judge_result={
            "overall_score": 4,
            "groundedness_pct": 90,
            "relevance_score": 5,
            "completeness_score": 3,
            "verdict": "pass",
            "feedback": "یک ادعا نیاز به شواهد بیشتر دارد.",
        },
        db_path=db_path,
    )
    evaluation.save_human_evaluation(
        query_id,
        answer_quality=4,
        total_claims=5,
        grounded_claims=4,
        db_path=db_path,
    )
    rows = evaluation.get_evaluations(db_path)
    assert rows[0]["answer_quality"] == 4
    assert rows[0]["grounded_claims"] == 4
    assert rows[0]["judge_score"] == 4
    assert rows[0]["judge_groundedness_pct"] == 90
    assert rows[0]["judge_verdict"] == "pass"

    summary = evaluation.get_summary(db_path)
    assert summary["total_queries"] == 1
    assert summary["average_answer_quality"] == 4
    assert summary["grounded_claim_ratio"] == 0.8
    assert summary["average_latency_ms"] == 250
    assert summary["p95_latency_ms"] == 250
    assert summary["input_tokens"] == 120
    assert summary["output_tokens"] == 80
    assert summary["api_cost_usd"] == 0.0005
    assert summary["average_judge_score"] == 4
    assert summary["average_judge_groundedness_pct"] == 90


def test_failure_analysis_is_saved(tmp_path):
    db_path = tmp_path / "evaluation.db"
    query_id = evaluation.log_query(
        "پرسش ناموفق",
        success=False,
        latency_ms=100,
        failure_reason="No supporting evidence retrieved",
        db_path=db_path,
    )
    evaluation.save_failure_analysis(
        query_id,
        cause="Query did not match indexed review terms",
        improvement="Improve query expansion",
        db_path=db_path,
    )
    row = evaluation.get_evaluations(db_path)[0]
    assert row["success"] == 0
    assert row["failure_cause"] == "Query did not match indexed review terms"
    assert row["improvement"] == "Improve query expansion"
    assert evaluation.get_summary(db_path)["failed_queries"] == 1
