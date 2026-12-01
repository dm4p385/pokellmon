"""Strict grounding for objective text (A2/D). Refusal only, no hidden names."""

from __future__ import annotations

import re
import unicodedata

ALLOWLIST = {"GYM", "POKEMON", "POKÉMON", "CENTER", "MART", "PROFESSOR",
             "PROF", "MR", "MRS", "MS", "NURSE", "OFFICER", "TRAINER",
             "BADGE", "LEAGUE", "CITY", "TOWN", "ISLAND", "FOREST", "CAVE",
             "MOUNTAIN", "SEA"}
SENTENCE_VERBS = {"Find", "Go", "Talk", "Explore", "Head", "Reach", "Enter",
                  "Leave", "Get", "Read", "Meet", "Travel", "Receive", "Use",
                  "Check", "Return", "Walk", "Move", "Look", "Ask", "Buy",
                  "Heal", "Catch", "Train", "Defeat", "Cross", "Follow",
                  "Visit", "Search", "Investigate", "Try", "Make", "Start",
                  "Begin", "Continue", "Open", "Deliver", "Give", "Take",
                  "Bring", "Speak", "Interact", "Approach"}
WORD = re.compile(r"[A-Za-zÀ-ÿ0-9'’\-]+")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.split()).upper()


def validate_objective(text: str, *, clues, texts, visited_maps,
                       current_map: str) -> str | None:
    """Return an error string, or None when every name is grounded."""
    corpus_parts = list(clues) + list(texts) + list(visited_maps)
    if current_map:
        corpus_parts.append(current_map)
    corpus = _norm(" ".join(corpus_parts))
    tokens = WORD.findall(text)
    phrases: list[list[str]] = []
    current: list[str] = []
    for index, token in enumerate(tokens):
        capital = token[:1].isupper() or token.isupper()
        if not capital:
            if current:
                phrases.append(current)
                current = []
            continue
        if token in SENTENCE_VERBS or token.upper() in ALLOWLIST:
            if current:
                phrases.append(current)
                current = []
            continue
        current.append(token)
    if current:
        phrases.append(current)
    for phrase in phrases:
        joined = " ".join(phrase)
        if _norm(joined) in corpus:
            continue
        for token in phrase:
            if token.upper() in ALLOWLIST:
                continue
            if _norm(token) not in corpus:
                return (f'error: "{joined}" has not appeared in anything '
                        "you have read or visited")
    return None
