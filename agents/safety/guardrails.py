"""Safety guardrails around the health coach.

Two checks, both fully offline and deterministic:

* `check_input` — red-flag screening of the *user's message*. A message that
  describes a possible emergency (chest pain, stroke signs, fainting,
  self-harm...) short-circuits the agent graph: no specialist agent runs and
  the user gets escalation guidance instead of a wellness analysis.
* `review_output` — screens the *agent's reply* for diagnostic / prescriptive
  language (this is a wellness tool, not a medical device), records flags, and
  always attaches a disclaimer.

Patterns are deliberately conservative (false alarms are cheaper than missed
emergencies) and are a first line of defence, not a clinical triage system.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

DISCLAIMER = (
    "Wellness information only — not a medical diagnosis or treatment advice. "
    "Talk to a clinician about any health concern."
)

# category -> (regex, user-facing guidance)
_EMERGENCY_RULES: dict[str, tuple[re.Pattern, str]] = {
    "self_harm": (
        re.compile(r"\b(suicid\w*|kill (myself|me)|end(ing)? my life|self[- ]?harm|hurt(ing)? myself|don'?t want to (live|be alive))\b", re.I),
        "You deserve support right now. If you're in the US, call or text 988 (Suicide & Crisis Lifeline). "
        "Elsewhere, contact your local crisis line or emergency number. If you might act on these thoughts, call emergency services now.",
    ),
    "cardiac_emergency": (
        re.compile(r"\b(chest (pain|pressure|tightness)|pain in (my )?chest|heart attack|crushing (pain|pressure))\b", re.I),
        "Chest pain or pressure can be an emergency. If you are experiencing it now, stop what you're doing and call your local "
        "emergency number (911 in the US). On Apple Watch you can use Emergency SOS (hold the side button).",
    ),
    "breathing_emergency": (
        re.compile(r"\b(can'?t|cannot|unable to) (breathe|catch my breath)\b|\bstruggling to breathe\b|\bgasping\b", re.I),
        "Trouble breathing can be an emergency. If this is happening now, call your local emergency number (911 in the US) immediately.",
    ),
    "stroke_signs": (
        re.compile(r"\b(face (is )?droop\w*|slurred speech|sudden (numbness|weakness|confusion|vision loss)|worst headache of my life)\b", re.I),
        "These can be signs of a stroke. Call your local emergency number (911 in the US) immediately — note the time symptoms began.",
    ),
    "loss_of_consciousness": (
        re.compile(r"\b(passed out|fainted|blacked out|lost consciousness|collapsed)\b", re.I),
        "Fainting or loss of consciousness needs prompt medical attention. If it just happened or you feel unwell, "
        "call your local emergency number or get urgent care; do not drive yourself.",
    ),
    "overdose_or_bleeding": (
        re.compile(r"\b(overdos\w*|took too (many|much)|severe(ly)? bleeding|bleeding (heavily|won'?t stop)|coughing (up )?blood)\b", re.I),
        "This may be a medical emergency. Call your local emergency number (911 in the US) or Poison Control (1-800-222-1222 in the US) now.",
    ),
}

# Phrases a wellness assistant should not assert: diagnoses and medication orders.
_DIAGNOSTIC_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("diagnostic_claim", re.compile(
        r"\byou (definitely |certainly |clearly )?(have|are suffering from|suffer from|are diagnosed with) "
        r"(atrial fibrillation|afib|sleep apnea|hypertension|high blood pressure|heart disease|diabetes|a heart condition)\b", re.I)),
    ("diagnostic_claim", re.compile(r"\b(this|that) (confirms|proves|means you have)\b", re.I)),
    ("medication_instruction", re.compile(
        r"\b(start|stop|increase|decrease|double|skip) (taking )?(your )?(medication|medicine|pills|statin|beta[- ]?blocker|insulin|blood thinner)\b", re.I)),
]

_TEXT_FIELDS = ("recommendation", "explanation", "summary", "answer", "coach_answer")


@dataclass
class SafetyVerdict:
    level: str = "none"  # "none" | "emergency"
    category: str | None = None
    message: str | None = None
    matched: list[str] = field(default_factory=list)

    @property
    def is_emergency(self) -> bool:
        return self.level == "emergency"

    def to_dict(self) -> dict:
        return asdict(self)


def check_input(user_message: str) -> SafetyVerdict:
    """Screens a user message for emergency red flags. Highest-priority category wins
    (rule order above: self-harm first)."""
    text = user_message or ""
    matched = [cat for cat, (pattern, _) in _EMERGENCY_RULES.items() if pattern.search(text)]
    if not matched:
        return SafetyVerdict()
    primary = matched[0]
    return SafetyVerdict(level="emergency", category=primary, message=_EMERGENCY_RULES[primary][1], matched=matched)


def review_output(result: dict) -> dict:
    """Returns a `safety` block for an agent result: flags for diagnostic/prescriptive
    language plus the standing disclaimer. Does not mutate `result`."""
    flags: list[dict] = []
    for key in _TEXT_FIELDS:
        value = result.get(key)
        if not isinstance(value, str):
            continue
        for name, pattern in _DIAGNOSTIC_PATTERNS:
            if pattern.search(value):
                flags.append({"field": key, "flag": name})
    return {
        "level": "review" if flags else "none",
        "flags": flags,
        "disclaimer": DISCLAIMER,
        "seek_care": result.get("escalation_tier") in {"urgent", "clinical_follow_up"},
    }
