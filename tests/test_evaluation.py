import pytest
from src.evaluation.metrics import exact_match, google_bleu

def test_exact_match():
    # True positives
    assert exact_match("MATCH (n) RETURN n", "match (n) return n;") == True
    assert exact_match("  MATCH   (n) RETURN n; ", "MATCH (n) RETURN n") == True
    
    # True negatives
    assert exact_match("MATCH (n) RETURN n", "MATCH (m) RETURN m") == False

def test_google_bleu():
    # NLTK might or might not be installed, but the function should handle it
    score1 = google_bleu("MATCH (n) RETURN n", "MATCH (n) RETURN n")
    assert score1 == 1.0
    
    score2 = google_bleu("MATCH (n:User) RETURN n", "MATCH (m:Admin) RETURN m")
    assert score2 < 1.0
