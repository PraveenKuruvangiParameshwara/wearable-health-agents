from nlp.ner import HealthEntityRecognizer
from nlp.semantic_search import SemanticSearchIndex
from nlp.text_classification import JournalTextClassifier
from nlp.topic_modeling import lda_topics


def test_journal_classifier_fallback_label():
    clf = JournalTextClassifier()
    result = clf.classify("My chest felt fluttery and I was lightheaded this morning.")
    assert result.label in {"cardiac_concern", "normal_routine"}


def test_ner_extracts_symptom_entities():
    recognizer = HealthEntityRecognizer()
    entities = recognizer.extract("I had a headache and felt dizziness this morning.")
    labels = {e.label for e in entities}
    assert "SYMPTOM" in labels


def test_semantic_search_returns_ranked_results():
    index = SemanticSearchIndex().build(["sleep is important", "heart rate variability tracking", "walking speed and mobility"])
    results = index.search("HRV and recovery", top_k=2)
    assert len(results) == 2


def test_lda_topics_runs():
    texts = ["sleep issue insomnia tonight", "heart racing chest pain today", "great workout run personal best", "trouble sleeping again last night"]
    out = lda_topics(texts, n_topics=2)
    assert "topics" in out
