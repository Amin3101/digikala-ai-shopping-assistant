import json

from src.llm_judge import evaluate_answer


def test_judge_scores_answer_against_retrieved_review_text():
    captured = {}

    def fake_chat(system_prompt, user_prompt, max_tokens):
        captured["system"] = system_prompt
        captured["prompt"] = json.loads(user_prompt.split("\n\n", 1)[1])
        captured["max_tokens"] = max_tokens
        return json.dumps(
            {
                "overall_score": 4,
                "groundedness_pct": 90,
                "relevance_score": 5,
                "completeness_score": 3,
                "verdict": "pass",
                "supported_claims": ["کیفیت ساخت مناسب گزارش شده است."],
                "unsupported_claims": ["همه خریداران از قیمت راضی هستند."],
                "feedback": "یک ادعای مربوط به قیمت پشتوانه کافی ندارد.",
            },
            ensure_ascii=False,
        )

    result = evaluate_answer(
        "کیفیت این محصول چطور است؟",
        "برخی خریداران کیفیت را مناسب دانسته‌اند.",
        {
            "پاسخ": "ignored by evidence extraction",
            "شواهد": [
                {
                    "review_id": "r1",
                    "quote": "بسیار با کیفیت",
                    "status": "recommended",
                    "similarity": 0.91,
                }
            ],
        },
        fake_chat,
        model="test-model",
        provider="Local (Ollama)",
    )

    assert result["overall_score"] == 4
    assert result["groundedness_pct"] == 90
    assert result["verdict"] == "pass"
    assert result["unsupported_claims"] == ["همه خریداران از قیمت راضی هستند."]
    assert captured["prompt"]["retrieved_review_evidence"] == [
        {"review_id": "r1", "quote": "بسیار با کیفیت", "status": "recommended"}
    ]
    assert captured["max_tokens"] == 650


def test_judge_handles_no_evidence_in_context():
    captured = {}

    def fake_chat(system_prompt, user_prompt, max_tokens):
        captured["prompt"] = json.loads(user_prompt.split("\n\n", 1)[1])
        return json.dumps(
            {
                "overall_score": 1,
                "groundedness_pct": 0,
                "relevance_score": 2,
                "completeness_score": 1,
                "verdict": "fail",
                "supported_claims": [],
                "unsupported_claims": ["این محصول ضدآب است."],
                "feedback": "هیچ نظری برای بررسی ارائه نشده است.",
            },
            ensure_ascii=False,
        )

    result = evaluate_answer("ضدآب است؟", "بله.", {"شواهد": []}, fake_chat)
    assert result["evidence_count"] == 0
    assert result["groundedness_pct"] == 0
    assert captured["prompt"]["retrieved_review_evidence"] == []
