"""Classical narrative decomposition for dialogue summarization.

The module intentionally avoids LLM calls. It uses spaCy NER and dependency
parsing for entity, SRL-style event, and OpenIE-style relation extraction, plus
rule-based discourse markers and a compact emotion lexicon.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

try:
    import spacy
except ImportError:  # pragma: no cover - exercised only in minimal environments
    spacy = None

from utils import clean_text, sentence_tokenize, truncate_words


# ── Only the four high-value questions are kept in final context ───────────────
QA_QUESTIONS = [
    "Who are the main characters?",
    "What are the key events?",
    "What is the main conflict or problem?",
    "What is the final outcome?",
]

# ── Extended conflict keywords (covers "can't", "cannot", "don't have", etc.) ──
CONFLICT_KEYWORDS = {
    "argue",
    "argued",
    "arguing",
    "argument",
    "blame",
    "can't",
    "cannot",
    "conflict",
    "don't have",
    "fight",
    "fighting",
    "issue",
    "lost",
    "mad",
    "need",
    "problem",
    "upset",
    "wrong",
}

CAUSALITY_MARKERS = {
    "because",
    "since",
    "so",
    "therefore",
    "thus",
    "due to",
    "as a result",
    "that's why",
}

# ── Extended outcome markers (agreement/resolution words) ──────────────────────
OUTCOME_MARKERS = {
    "alright",
    "at last",
    "decided",
    "ended up",
    "eventually",
    "finally",
    "i will",
    "i'll",
    "in the end",
    "ok",
    "okay",
    "resolved",
    "agreed",
    "fine",
    "sure",
    "bye",
}

EMOTION_LEXICON: dict[str, set[str]] = {
    "joy": {"happy", "glad", "great", "awesome", "love", "excited", "delighted", "pleased"},
    "sadness": {"sad", "sorry", "miss", "lonely", "hurt", "cry", "upset", "disappointed"},
    "anger": {"angry", "mad", "annoyed", "furious", "hate", "argue", "fight", "blame"},
    "fear": {"afraid", "scared", "worried", "nervous", "anxious", "panic", "terrified"},
    "surprise": {"surprised", "wow", "unexpected", "suddenly", "really", "unbelievable"},
    "disgust": {"disgusting", "gross", "awful", "terrible", "sick", "hate"},
    "trust": {"trust", "sure", "promise", "believe", "thanks", "thank", "appreciate"},
    "anticipation": {"plan", "hope", "soon", "tomorrow", "later", "expect", "waiting"},
}

FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
DUMMY_SUBJECTS = {"that", "this", "it", "there"}
LOW_VALUE_VERBS = {"be", "know"}

# ── Reporting verbs to be stripped during event normalisation ──────────────────
REPORTING_VERBS = {
    "said", "say", "says", "told", "tell", "tells", "asked", "ask", "asks",
    "replied", "reply", "replied", "mentioned", "noted", "stated",
}

NON_CHARACTER_TOKENS = {
    "Alright",
    "Ask",
    "Bye",
    "Fine",
    "He",
    "Hey",
    "If",
    "Just",
    "Lemme",
    "Okay",
    "She",
    "Sorry",
    "Thanks",
    "They",
    "Urgh",
    "We",
    "You",
    "Don",
}
LOW_SIGNAL_CONTENT = {
    "bye",
    "bye bye",
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "alright",
    "thanks",
    "thank you",
    "if you say so",
    "lemme check",
    "let me check",
    "urgh",
}


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def generate_structured_info(text: str) -> dict[str, Any]:
    """Generate structured dialogue information using classical NLP."""
    text = clean_text(text)
    nlp = _load_spacy()
    doc = nlp(text)
    sentences = sentence_tokenize(text)

    speakers = _extract_speakers(text)
    characters = _extract_characters(doc, speakers)
    events = _extract_events(sentences, nlp)
    conflict = _extract_conflict(sentences, speakers)
    outcome = _extract_outcome(sentences, speakers, events)

    qa_dict = {
        "Who are the main characters?": _format_string_list(characters),
        "What are the key events?": _format_events_for_answer(events),
        "What is the main conflict or problem?": conflict,
        "What is the final outcome?": outcome,
    }
    return qa_dict


# ══════════════════════════════════════════════════════════════════════════════
# Formatting helpers
# ══════════════════════════════════════════════════════════════════════════════

def _safe_answer(value: Any, fallback: str = "No clear information") -> str:
    cleaned = clean_text(str(value)) if value is not None else ""
    return cleaned or fallback


def _format_string_list(values: Any) -> str:
    unique = _unique_strings(values)
    return ", ".join(unique) if unique else "Not detected"


def _format_events_for_answer(events: Any) -> str:
    """Format events as concise semantic actions — NO evidence strings."""
    formatted: list[str] = []
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            cleaned = clean_text(str(event))
            if cleaned:
                formatted.append(cleaned)
            continue

        subject = clean_text(str(event.get("subject", "")))
        verb = clean_text(str(event.get("verb", "")))
        obj = clean_text(str(event.get("object", "")))

        # Build concise "[subject] [verb] [object]" — no evidence fragment
        action = _build_semantic_action(subject, verb, obj)
        if action:
            formatted.append(action)

    # Deduplicate and limit to 5 most meaningful events
    return "; ".join(_unique_strings(formatted[:5])) or "Not detected"


def _build_semantic_action(subject: str, verb: str, obj: str) -> str:
    """Return a clean natural-language action string.

    Strips reporting verbs and rewrites based on simple dialogue heuristics.
    The resulting string is always  [Subject verb object]  with no evidence.
    """
    if not subject or not verb:
        return ""

    verb_lower = verb.lower().strip()

    # Drop pure reporting verbs when there is no meaningful object
    if verb_lower in REPORTING_VERBS and not obj:
        return ""

    # Skip if object is raw quoted dialogue (very long, starts with quote)
    if obj and (obj.startswith('"') or obj.startswith("'")) and len(obj) > 40:
        return ""

    parts = [p for p in [subject, verb, obj] if p]
    return " ".join(parts)


def _unique_strings(values: Any) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values if isinstance(values, list) else []:
        cleaned = clean_text(str(value))
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


# ══════════════════════════════════════════════════════════════════════════════
# spaCy loader / simple fallback
# ══════════════════════════════════════════════════════════════════════════════

class _SimpleDoc:
    """Tiny fallback object used when spaCy is not installed."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.ents: list[Any] = []

    def __bool__(self) -> bool:
        return bool(self.text)

    def __iter__(self):
        return iter(())

    def has_annotation(self, _: str) -> bool:
        return False


class _SimpleNLP:
    pipe_names: list[str] = []

    def __call__(self, text: str) -> _SimpleDoc:
        return _SimpleDoc(text)


@lru_cache(maxsize=1)
def _load_spacy() -> Any:
    if spacy is None:
        return _SimpleNLP()
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp


# ══════════════════════════════════════════════════════════════════════════════
# Speaker / character extraction
# ══════════════════════════════════════════════════════════════════════════════

def _extract_speakers(text: str) -> list[str]:
    speakers: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Z][A-Za-z0-9_ .'-]{0,40})\s*:", line)
        if not match:
            continue
        speaker = clean_text(match.group(1))
        if speaker and speaker.lower() not in {item.lower() for item in speakers}:
            speakers.append(speaker)
    return speakers


def _extract_characters(doc: Any, speakers: list[str]) -> list[str]:
    characters = list(speakers)
    person_entities: list[str] = []
    for entity in doc.ents:
        if entity.label_ == "PERSON":
            name = clean_text(entity.text)
            if name:
                person_entities.append(name)

    fallback_names = _extract_capitalized_names(getattr(doc, "text", ""))
    for name in person_entities + fallback_names:
        if (
            name
            and name not in NON_CHARACTER_TOKENS
            and name.lower() not in {item.lower() for item in characters}
        ):
            characters.append(name)
    return characters


def _extract_capitalized_names(text: str) -> list[str]:
    excluded = {
        "I",
        "The",
        "That",
        "This",
        "Really",
        "Fine",
        "Maybe",
        "Thanks",
        "In",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        *NON_CHARACTER_TOKENS,
    }
    names: list[str] = []
    for match in re.finditer(r"\b[A-Z][a-z]{1,}\b", text):
        name = match.group(0)
        if name not in excluded and name.lower() not in {item.lower() for item in names}:
            names.append(name)
    return names


# ══════════════════════════════════════════════════════════════════════════════
# Event extraction — now produces concise semantic actions
# ══════════════════════════════════════════════════════════════════════════════

def _extract_events(sentences: list[str], nlp: Any) -> list[dict[str, str]]:
    """Extract events and normalise them into concise semantic actions."""
    events: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue

        doc = nlp(content)
        raw_events = _extract_svo_from_doc(doc, speaker=speaker)
        if not raw_events and speaker:
            raw_events = _fallback_speaker_event(content, speaker)

        for raw in raw_events:
            if not _is_informative_event(raw):
                continue

            # ── Normalise into a concise semantic action ──────────────────
            normalised = _normalise_event(raw, content, speaker)
            if not normalised:
                continue

            subject = normalised.get("subject", "")
            verb = normalised.get("verb", "")
            obj = normalised.get("object", "")
            key = (subject.lower(), verb.lower(), obj.lower())
            if key in seen:
                continue
            seen.add(key)
            events.append(normalised)

    return events[:12]


def _normalise_event(event: dict[str, str], content: str, speaker: str | None) -> dict[str, str] | None:
    """Rewrite a raw SVO event using dialogue heuristics.

    Rules applied (in priority order):
      1. Questions  → "[Subject] asks for/about [object]"
      2. Suggestions → "[Subject] suggests [object]"
      3. Refusals   → "[Subject] cannot [object]"
      4. Agreement  → "[Subject] agrees"
      5. Strip reporting verbs, keep meaningful verb+object
    """
    subject = clean_text(event.get("subject", ""))
    verb = clean_text(event.get("verb", ""))
    obj = clean_text(event.get("object", ""))
    text_lower = content.lower().strip()

    if not subject:
        return None

    # ── 1. Question heuristic ──────────────────────────────────────────────
    if text_lower.endswith("?") or text_lower.startswith("do ") or " do you " in text_lower:
        action_verb = "asks about"
        if obj:
            action_verb = "asks for"
        return {"subject": subject, "verb": action_verb, "object": obj}

    # ── 2. Suggestion heuristic ────────────────────────────────────────────
    suggestion_patterns = ["maybe", "you could", "you should", "why don't", "how about", "try"]
    if any(pat in text_lower for pat in suggestion_patterns):
        return {"subject": subject, "verb": "suggests", "object": obj}

    # ── 3. Refusal / inability heuristic ──────────────────────────────────
    refusal_patterns = ["can't", "cannot", "don't have", "couldn't", "won't", "don't know",
                        "not sure", "sorry", "unable", "lost"]
    if any(pat in text_lower for pat in refusal_patterns):
        action_verb = "cannot" if obj else "refuses"
        return {"subject": subject, "verb": action_verb, "object": obj}

    # ── 4. Agreement heuristic ─────────────────────────────────────────────
    agreement_patterns = ["alright", "ok", "okay", "fine", "sure", "i will", "i'll", "agreed",
                          "sounds good", "no problem"]
    if any(pat in text_lower for pat in agreement_patterns):
        return {"subject": subject, "verb": "agrees", "object": obj}

    # ── 5. Strip reporting verbs ───────────────────────────────────────────
    if verb.lower() in REPORTING_VERBS:
        if not obj:
            return None  # "Hannah said" with no object is worthless
        # Keep a short object only (≤ 8 words)
        obj_words = obj.split()
        if len(obj_words) > 8:
            return None
        return {"subject": subject, "verb": "mentions", "object": obj}

    # ── 6. Keep as-is if verb is meaningful ───────────────────────────────
    if verb and verb.lower() not in LOW_VALUE_VERBS:
        return {"subject": subject, "verb": verb, "object": obj}

    return None


# ══════════════════════════════════════════════════════════════════════════════
# Conflict detection — improved with richer keyword matching
# ══════════════════════════════════════════════════════════════════════════════

def _extract_conflict(sentences: list[str], speakers: list[str]) -> str:
    """Detect the main problem/conflict in the dialogue.

    Returns a clean natural-language sentence, not a raw quoted utterance.
    """
    best_sentence: str | None = None
    best_speaker: str | None = None
    best_subject: str | None = None

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        lowered = content.lower()

        # Check for conflict-signalling patterns
        matched = False
        for marker in CONFLICT_KEYWORDS:
            if " " in marker or "'" in marker:
                if marker in lowered:
                    matched = True
                    break
            elif re.search(rf"\b{re.escape(marker)}\b", lowered):
                matched = True
                break

        if matched:
            best_sentence = content
            best_speaker = speaker
            break  # first conflict sentence is usually the core problem

    if not best_sentence:
        return "No clear conflict"

    # ── Try to build a concise description ────────────────────────────────
    subject = best_speaker or (speakers[0] if speakers else "Someone")
    lowered = best_sentence.lower()

    # "can't / cannot find / have / get ..."
    m = re.search(r"(can'?t|cannot)\s+(find|get|have|locate|remember)\s+(.+?)[\.\?!]?$",
                  lowered)
    if m:
        obj = m.group(3).strip().rstrip(".,!?")
        return f"{subject} cannot {m.group(2)} {obj}"

    # "don't have ..."
    m = re.search(r"don'?t\s+have\s+(.+?)[\.\?!]?$", lowered)
    if m:
        obj = m.group(1).strip().rstrip(".,!?")
        return f"{subject} does not have {obj}"

    # "lost ..."
    m = re.search(r"(lost|missing)\s+(.+?)[\.\?!]?$", lowered)
    if m:
        obj = m.group(2).strip().rstrip(".,!?")
        return f"{subject} lost {obj}"

    # "need ..."
    m = re.search(r"need\s+(.+?)[\.\?!]?$", lowered)
    if m:
        obj = m.group(1).strip().rstrip(".,!?")
        return f"{subject} needs {obj}"

    # Fallback: use first 10 words of content
    words = best_sentence.split()
    return " ".join(words[:10]).rstrip(".,!?")


# ══════════════════════════════════════════════════════════════════════════════
# Outcome detection — improved with richer agreement/resolution matching
# ══════════════════════════════════════════════════════════════════════════════

def _extract_outcome(sentences: list[str], speakers: list[str],
                     events: list[dict[str, str]]) -> str:
    """Detect the final resolution or decision in the dialogue."""
    # ── Walk sentences from the end — resolution usually comes last ────────
    for sentence in reversed(sentences):
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        lowered = content.lower()

        matched = False
        for marker in OUTCOME_MARKERS:
            if " " in marker or "'" in marker:
                if marker in lowered:
                    matched = True
                    break
            elif re.search(rf"\b{re.escape(marker)}\b", lowered):
                matched = True
                break

        if not matched:
            continue

        subject = speaker or (speakers[0] if speakers else "Someone")
        lowered_s = content.lower()

        # "I'll / I will ..."
        m = re.search(r"i'?ll\s+(.+?)[\.\?!]?$", lowered_s)
        if m:
            action = m.group(1).strip().rstrip(".,!?")
            return f"{subject} will {action}"

        # "i will ..."
        m = re.search(r"i\s+will\s+(.+?)[\.\?!]?$", lowered_s)
        if m:
            action = m.group(1).strip().rstrip(".,!?")
            return f"{subject} will {action}"

        # Agreement words — try to connect with the most recent suggestion event
        agreement_words = {"alright", "ok", "okay", "fine", "sure", "agreed", "sounds good"}
        if any(w in lowered_s.split() for w in agreement_words):
            # Find the last "suggests" event to pair with
            for ev in reversed(events):
                if ev.get("verb", "").lower() in {"suggests", "suggest"}:
                    obj = ev.get("object", "")
                    suggestion_subject = ev.get("subject", "")
                    label = f"agrees to {obj}" if obj else "agrees"
                    return f"{subject} {label}"
            return f"{subject} agrees"

        # "decided / resolved ..."
        m = re.search(r"(decided|resolved|agreed)\s+(?:to\s+)?(.+?)[\.\?!]?$", lowered_s)
        if m:
            action = m.group(2).strip().rstrip(".,!?")
            return f"{subject} {m.group(1)} to {action}"

        # Generic: first 10 words
        words = content.split()
        return " ".join(words[:10]).rstrip(".,!?")

    return "No clear outcome"


# ══════════════════════════════════════════════════════════════════════════════
# SVO / dependency helpers (unchanged internals)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_svo_from_doc(doc: Any, speaker: str | None = None) -> list[dict[str, str]]:
    if not _has_parser(doc):
        return []

    events: list[dict[str, str]] = []
    for token in doc:
        if token.pos_ not in {"VERB", "AUX"}:
            continue
        if token.dep_ in {"aux", "auxpass"}:
            continue

        subject = _find_subject(token)
        obj = _find_object(token)

        if not subject and token.dep_ == "ROOT":
            subject = _find_subject_in_ancestors(token)
        if not subject:
            subject = _find_subject_in_ancestors(token)
        subject_text = _resolve_subject(_span_text(subject), speaker)
        object_text = _span_text(obj)

        if subject_text or object_text:
            events.append(
                {
                    "subject": subject_text or "unspecified",
                    "verb": _verb_phrase(token),
                    "object": object_text,
                }
            )

    return events


def _is_informative_event(event: dict[str, str]) -> bool:
    subject = clean_text(event.get("subject", "")).lower()
    verb = clean_text(event.get("verb", "")).lower()
    obj = clean_text(event.get("object", ""))
    obj_lower = obj.lower()

    if not verb:
        return False
    if "<file_" in obj_lower:
        return False
    if verb == "said" and (not obj or _is_low_signal_content(obj)):
        return False
    if verb.endswith(" be") and not obj:
        return False
    if subject in DUMMY_SUBJECTS and verb in LOW_VALUE_VERBS:
        return False
    if subject == "unspecified" and (not obj or obj.lower() in {"them", "it", "this", "that"}):
        return False
    if verb in LOW_VALUE_VERBS and not obj:
        return False
    return True


def _fallback_speaker_event(content: str, speaker: str) -> list[dict[str, str]]:
    words = re.findall(r"[A-Za-z']+", content)
    if not words:
        return []
    lowered = [word.lower() for word in words]
    for cue in ("will", "can", "need", "want", "going", "decided", "agreed", "asked", "said"):
        if cue in lowered:
            index = lowered.index(cue)
            return [
                {
                    "subject": speaker,
                    "verb": words[index],
                    "object": truncate_words(" ".join(words[index + 1:]), 12),
                }
            ]
    return [{"subject": speaker, "verb": "said", "object": truncate_words(content, 14)}]


def _find_subject(verb: Any) -> Any | None:
    for child in verb.children:
        if child.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"}:
            return child
    for child in verb.lefts:
        if child.dep_ in {"nsubj", "nsubjpass", "csubj"}:
            return child
    return None


def _find_subject_in_ancestors(token: Any) -> Any | None:
    for ancestor in token.ancestors:
        subject = _find_subject(ancestor)
        if subject:
            return subject
    return None


def _find_object(verb: Any) -> Any | None:
    object_deps = {"dobj", "obj", "pobj", "attr", "oprd", "dative", "xcomp", "ccomp"}
    for child in verb.children:
        if child.dep_ in object_deps:
            return child
    for child in verb.children:
        if child.dep_ == "prep":
            pobj = next((grandchild for grandchild in child.children if grandchild.dep_ == "pobj"), None)
            if pobj:
                return pobj
    return None


def _span_text(token: Any | None) -> str:
    if token is None:
        return ""
    if token.dep_ in {"xcomp", "ccomp"}:
        return clean_text(" ".join(child.text for child in token.subtree))
    return clean_text(" ".join(child.text for child in token.subtree if child.dep_ not in {"punct"}))


def _resolve_subject(subject: str, speaker: str | None) -> str:
    if speaker and subject.lower() in FIRST_PERSON:
        return speaker
    return subject


def _verb_phrase(token: Any) -> str:
    auxiliaries = [child.text for child in token.lefts if child.dep_ in {"aux", "auxpass", "neg"}]
    phrase = " ".join(auxiliaries + [token.lemma_ or token.text])
    return clean_text(phrase)


def _has_parser(doc: Any) -> bool:
    return bool(doc) and doc.has_annotation("DEP")


def _split_speaker(sentence: str) -> tuple[str | None, str]:
    match = re.match(r"^\s*([A-Z][A-Za-z0-9_ .'-]{0,40})\s*:\s*(.+)$", sentence)
    if match:
        return clean_text(match.group(1)), clean_text(match.group(2))
    return None, sentence


def _extract_rule_based(sentences: list[str], markers: set[str]) -> str:
    matches: list[str] = []
    for sentence in sentences:
        _, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        lowered = content.lower()
        if any(_contains_marker(lowered, marker) for marker in markers):
            matches.append(sentence)
    return " ".join(matches[:3])


def _contains_marker(text: str, marker: str) -> bool:
    if " " in marker or "'" in marker:
        return marker in text
    return re.search(rf"\b{re.escape(marker)}\b", text) is not None


def _is_low_signal_content(content: str) -> bool:
    content = clean_text(content).replace("🙂", "")
    lowered = content.lower().rstrip(".!?").strip()
    if not lowered:
        return True
    if "<file_" in lowered or lowered.startswith("<") and lowered.endswith(">"):
        return True
    if lowered in LOW_SIGNAL_CONTENT:
        return True
    words = re.findall(r"[A-Za-z']+", lowered)
    if not words:
        return True
    if len(words) <= 2 and all(word in LOW_SIGNAL_CONTENT for word in words):
        return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# Emotion detection (kept for internal use, not exported to QA context)
# ══════════════════════════════════════════════════════════════════════════════

def _detect_emotions(sentences: list[str], nlp: Any) -> list[dict[str, Any]]:
    vader = _load_vader()
    results: list[dict[str, Any]] = []

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        tokens = {token.lower() for token in re.findall(r"[A-Za-z']+", content)}
        emotion_scores = {
            emotion: len(tokens & lexicon)
            for emotion, lexicon in EMOTION_LEXICON.items()
            if len(tokens & lexicon) > 0
        }

        polarity = "neutral"
        compound = 0.0
        if vader is not None:
            scores = vader.polarity_scores(content)
            compound = float(scores["compound"])
            if compound >= 0.2:
                polarity = "positive"
            elif compound <= -0.2:
                polarity = "negative"

        if not emotion_scores and polarity == "neutral":
            continue

        dominant_emotion = "neutral"
        if emotion_scores:
            dominant_emotion = max(emotion_scores, key=emotion_scores.get)

        characters = [speaker] if speaker else _sentence_people(nlp(content))
        results.append(
            {
                "sentence": sentence,
                "characters": characters,
                "emotion": dominant_emotion,
                "emotion_scores": emotion_scores,
                "polarity": polarity,
                "compound": round(compound, 3),
            }
        )

    return results[:12]


@lru_cache(maxsize=1)
def _load_vader():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def _sentence_people(doc: Any) -> list[str]:
    return [clean_text(entity.text) for entity in doc.ents if entity.label_ == "PERSON"]
