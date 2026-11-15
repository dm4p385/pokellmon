"""H2 journal: text read, with deterministic retrieval.

The journal stores the visible page only. Entries are added when the current
page text is new; identical text is deduplicated across the run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INSTRUCTION = re.compile(
    r"\b(need|must|have to|deliver|take (this|it)|bring|can't)\b", re.IGNORECASE)
COMPLETION = ("received", "got", "delivered", "done", "took", "put the",
              "obtained")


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

    def _unresolved(self, index: int) -> bool:
        """An instruction is unresolved until a later same-map entry has a
        completion word (received/got/delivered/done/took/put the/obtained)."""
        entry = self.entries[index]
        for later in self.entries[index + 1:]:
            if later.map != entry.map:
                continue
            if any(word in later.text.lower() for word in COMPLETION):
                return False
        return True

    def retrieve(self, state: dict, step: int, field_only: bool = True,
                 limit: int = 5, token_cap: int = 300) -> list[tuple[float, JournalEntry]]:
        scored = []
        for index, entry in enumerate(self.entries):
            if field_only and entry.source == "battle":
                continue
            score = 0.0
            if entry.map == state["map_name"]:
                score += 3.0
            if self._instruction(entry.text) and self._unresolved(index):
                score += 2.0
            age = max(0, step - entry.step)
            score += 1.0 / (1.0 + age / 10.0)  # +1 decaying with age
            scored.append((score, index, entry))
        scored.sort(key=lambda item: (-item[0], -item[2].step, -item[1]))

        selected: list[tuple[float, JournalEntry]] = []
        tokens = 0
        for score, _index, entry in scored:
            estimate = max(1, len(entry.text) // 4)
            if selected and tokens + estimate > token_cap:
                break
            selected.append((score, entry))
            tokens += estimate
            if len(selected) >= limit:
                break
        return selected
