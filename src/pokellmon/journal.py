"""H2 journal: text read, with deterministic retrieval.

The journal stores the visible page only. Entries are added when the current
page text is new; identical text is deduplicated across the run. Only a
message box is stored: menu text and pages containing undecodable characters
are rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Frozen instruction vocabulary. Do not add event-specific words here.
INSTRUCTION = re.compile(
    r"\b(need|must|have to|deliver|take (this|it)|bring|can't)\b", re.IGNORECASE)
# Situations whose visible text is a message box, not a menu.
MESSAGE_BOX_SITUATIONS = {"dialogue", "choice", "battle"}
PINNED_INSTRUCTIONS = 2


@dataclass
class JournalEntry:
    step: int
    map: str
    x: int
    y: int
    source: str
    page: int | None
    text: str


class Journal:
    def __init__(self) -> None:
        self.entries: list[JournalEntry] = []
        self.seen: set[str] = set()

    def add(self, state: dict, step: int) -> JournalEntry | None:
        text = state.get("text")
        if not text or not state.get("text_active"):
            return None
        if not state.get("text_valid"):
            return None
        if state.get("situation") not in MESSAGE_BOX_SITUATIONS:
            return None
        if text in self.seen:
            return None
        source = state.get("text_source") or "field"
        page = state.get("text_page")
        if self.entries:
            last = self.entries[-1]
            if (last.map == state["map_name"] and (last.x, last.y) == (state["x"], state["y"])
                    and last.source == source and last.page == page
                    and text.startswith(last.text)):
                # The same page is still printing; update it in place.
                self.seen.discard(last.text)
                self.seen.add(text)
                last.text = text
                return None
        self.seen.add(text)
        entry = JournalEntry(
            step=step,
            map=state["map_name"],
            x=state["x"],
            y=state["y"],
            source=source,
            page=page,
            text=text,
        )
        self.entries.append(entry)
        return entry

    @staticmethod
    def _instruction(text: str) -> bool:
        return bool(INSTRUCTION.search(text))

    # -- serialisation (setup only) --------------------------------------

    def to_dict(self) -> dict:
        return {
            "entries": [
                {"step": entry.step, "map": entry.map, "x": entry.x,
                 "y": entry.y, "source": entry.source, "page": entry.page,
                 "text": entry.text}
                for entry in self.entries
            ],
            "seen": sorted(self.seen),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Journal":
        journal = cls()
        journal.entries = [JournalEntry(**entry) for entry in data.get("entries", [])]
        journal.seen = set(data.get("seen", []))
        return journal

    def instruction_indices(self, limit: int = PINNED_INSTRUCTIONS,
                            max_step: int | None = None,
                            field_only: bool = False) -> list[int]:
        """Most recent instruction entries, newest first, from any map."""
        matches = [index for index, entry in enumerate(self.entries)
                   if (max_step is None or entry.step <= max_step)
                   and not (field_only and entry.source == "battle")
                   and self._instruction(entry.text)]
        return list(reversed(matches[-limit:]))

    def retrieve(self, state: dict, step: int, field_only: bool = True,
                 limit: int = 5, token_cap: int = 300) -> list[tuple[float, JournalEntry]]:
        scored = []
        for index, entry in enumerate(self.entries):
            if entry.step > step:
                continue
            if field_only and entry.source == "battle":
                continue
            score = 0.0
            if entry.map == state["map_name"]:
                score += 3.0
            if self._instruction(entry.text):
                score += 2.0
            age = max(0, step - entry.step)
            score += 1.0 / (1.0 + age / 10.0)  # +1 decaying with age
            scored.append((score, index, entry))
        scored.sort(key=lambda item: (-item[0], -item[2].step, -item[1]))

        score_by_index = {index: score for score, index, _entry in scored}
        selected: list[tuple[float, JournalEntry]] = []
        selected_indices: set[int] = set()
        tokens = 0

        def take(index: int, score: float) -> None:
            nonlocal tokens
            entry = self.entries[index]
            estimate = max(1, len(entry.text) // 4)
            if selected and tokens + estimate > token_cap:
                return
            selected.append((score, entry))
            selected_indices.add(index)
            tokens += estimate

        # Pin the two most recent instructions from any map. They stay until
        # newer instructions replace them; there is no completion detection.
        for index in self.instruction_indices(max_step=step,
                                              field_only=field_only):
            if len(selected) >= limit:
                break
            take(index, score_by_index.get(index, 0.0))

        for score, index, _entry in scored:
            if len(selected) >= limit:
                break
            if index in selected_indices:
                continue
            take(index, score)
        return selected
