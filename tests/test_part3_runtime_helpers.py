import numpy as np

from src.part3_runtime import Part3Runtime, discover_rag_dir


def test_cache_normalization_preserves_question_intent():
    assert Part3Runtime._normalize_cache_text("خوبه؟") != Part3Runtime._normalize_cache_text("خوبه")
    assert Part3Runtime._normalize_cache_text("عالیه!!!") == Part3Runtime._normalize_cache_text("عالیه")


def test_negation_signature_distinguishes_negated_review():
    positive = Part3Runtime._negation_signature("کیفیت محصول خوبه")
    negative = Part3Runtime._negation_signature("کیفیت محصول خوب نیست")
    assert positive != negative


def test_vote_tie_break_follows_first_neighbor_label():
    runtime = Part3Runtime.__new__(Part3Runtime)
    votes = np.array([1.0, 1.0, 0.0])
    labels = np.array(["not_recommended", "recommended"])
    assert runtime._resolve_votes(votes, labels) == "not_recommended"


def test_discover_rag_dir_accepts_explicit_artifact_folder(tmp_path):
    (tmp_path / "rag_reference_bank.parquet").touch()
    (tmp_path / "rag_faiss_e5.index").touch()
    assert discover_rag_dir(tmp_path) == tmp_path.resolve()
