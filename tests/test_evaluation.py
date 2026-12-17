import pytest
from src.evaluation.metrics import exact_match, google_bleu, result_prf
from src.data.dataset_loader import DatasetLoader


def test_exact_match():
    # True positives
    assert exact_match("MATCH (n) RETURN n", "match (n) return n;") == True
    assert exact_match("  MATCH   (n) RETURN n; ", "MATCH (n) RETURN n") == True

    # True negatives
    assert exact_match("MATCH (n) RETURN n", "MATCH (m) RETURN m") == False


def test_google_bleu():
    score1 = google_bleu("MATCH (n) RETURN n", "MATCH (n) RETURN n")
    assert score1 == 1.0

    score2 = google_bleu("MATCH (n:User) RETURN n", "MATCH (m:Admin) RETURN m")
    assert score2 < 1.0


def test_result_prf():
    true = [{"name": "a", "index": 1}, {"name": "b", "index": 2}, {"name": "c", "index": 3}]
    # Khác alias/index vẫn khớp; đúng 2/3 dòng, thêm 1 dòng sai
    pred = [{"x": "A"}, {"x": "b"}, {"x": "z"}]
    r = result_prf(pred, true)
    assert abs(r["precision"] - 2 / 3) < 1e-9
    assert abs(r["recall"] - 2 / 3) < 1e-9
    assert abs(r["f1"] - 2 / 3) < 1e-9
    assert result_prf([], [])["f1"] == 1.0
    assert result_prf([], true)["f1"] == 0.0
    assert result_prf([{"n": "a"}], [])["precision"] == 0.0


def test_load_python_real_dataset():
    data = DatasetLoader("data/evaluation_samples.py").load_python()
    assert len(data) == 69 and all("nodes" in d for d in data)
