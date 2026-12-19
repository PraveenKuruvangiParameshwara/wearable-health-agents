"""Named entity recognition over journal text: extracts symptom,
body-part, and temporal mentions. Uses a HuggingFace token-classification
pipeline when available, else a curated regex/gazetteer fallback — still
useful for a small, well-known health vocabulary.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SYMPTOM_GAZETTEER = [
    "lightheaded", "fluttery", "chest pain", "shortness of breath", "headache",
    "fatigue", "insomnia", "palpitations", "dizziness", "racing heart",
    "breathless", "low mood", "anxious", "cough",
]
BODY_PARTS = ["chest", "head", "wrist", "legs", "stomach"]
TEMPORAL_PATTERNS = [r"this morning", r"last night", r"this week", r"today", r"yesterday", r"a few seconds", r"all day"]


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int


class HealthEntityRecognizer:
    def __init__(self, model_name: str = "dslim/bert-base-NER"):
        self.model_name = model_name
        self._pipeline = None
        self.backend = "bert_ner"
        try:
            from transformers import pipeline

            self._pipeline = pipeline("ner", model=model_name, aggregation_strategy="simple")
        except Exception:
            self.backend = "gazetteer_fallback"

    def extract(self, text: str) -> list[Entity]:
        entities = self._gazetteer_entities(text)
        if self._pipeline is not None:
            try:
                for ent in self._pipeline(text):
                    entities.append(Entity(text=ent["word"], label=ent["entity_group"], start=int(ent["start"]), end=int(ent["end"])))
            except Exception:
                pass
        return sorted(entities, key=lambda e: e.start)

    @staticmethod
    def _gazetteer_entities(text: str) -> list[Entity]:
        lowered = text.lower()
        found = []
        for term in SYMPTOM_GAZETTEER:
            for m in re.finditer(re.escape(term), lowered):
                found.append(Entity(text=text[m.start() : m.end()], label="SYMPTOM", start=m.start(), end=m.end()))
        for term in BODY_PARTS:
            for m in re.finditer(re.escape(term), lowered):
                found.append(Entity(text=text[m.start() : m.end()], label="BODY_PART", start=m.start(), end=m.end()))
        for pattern in TEMPORAL_PATTERNS:
            for m in re.finditer(pattern, lowered):
                found.append(Entity(text=text[m.start() : m.end()], label="TEMPORAL", start=m.start(), end=m.end()))
        return found
