"""H2 journal: text read, with deterministic retrieval.

The journal stores the visible page only. Entries are added when the current
page text is new; identical text is deduplicated across the run. Only a
message box is stored: menu text and pages containing undecodable characters
are rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .names import named_clue_source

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
        self.clues: list[dict] = []
        self.conversation: list[str] = []
        self.conversation_map = ""
        self.conversation_key: tuple[int, int] | None = None
        self.conversation_speaker = "no speaker"
        self.conversation_declined = False
        # Conversations finished since the runner last took them: the one
        # source for talk and read memory.
        self.finished: list[dict] = []

    def add(self, state: dict, step: int) -> JournalEntry | None:
        # A yes/no box is the end of the talk's last page, not its end: the
        # talk is not done until it is answered (qwen35_9b_v030 step 308).
        talking = state.get("situation") in ("dialogue", "choice")
        if not talking and self.conversation:
            self._finish_conversation(state.get("situation", ""))
        text = state.get("text")
        if (talking and text
                and state.get("text_valid")
                and state.get("text_ready", True)):
            if not self.conversation:
                self.conversation_map = state.get("map_name", "")
                self.conversation_key = (state.get("map_group"),
                                         state.get("map_num"))
            if self.conversation and text.startswith(self.conversation[-1]):
                self.conversation[-1] = text
            elif text not in self.conversation:
                self.conversation.append(text)
        if not text or not state.get("text_active"):
            return None
        if not state.get("text_ready", True):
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

    def declined(self) -> None:
        """The open talk's yes/no box was answered no: its offer is still
        open, so the talk must not count as done."""
        self.conversation_declined = True

    def _finish_conversation(self, ended_in: str = "") -> None:
        pages = [page for page in self.conversation if page.strip()]
        declined = self.conversation_declined
        self.conversation = []
        self.conversation_declined = False
        if not pages:
            return
        text = " ".join(pages).strip()
        record = {"key": self.conversation_key,
                  "speaker": self.conversation_speaker, "text": text,
                  "pages": list(pages),
                  "declined": declined, "new": True}
        self.finished.append(record)
        if ended_in == "menu":
            # A prompt that opens a menu (a PC, a shop counter) is the game's
            # UI, not something a person or sign said: counted as read, not
            # filed as a clue, and not a scene.
            record["new"] = False
            return
        norm = " ".join(text.split()).lower()
        for clue in self.clues:
            known = " ".join(clue["text"].split()).lower()
            if norm in known or known in norm:
                # The same words again, whole or in part: count it, keep the ID
                # and keep the longer text.
                record["new"] = False
                clue["seen"] = int(clue.get("seen", 1)) + 1
                if len(norm) > len(known):
                    clue["text"] = text
                # A second source saying the same words must still show it
                # was read, or the model re-reads it to find its text.
                source = self.conversation_speaker
                if self.conversation_map != clue.get("map"):
                    source += f" in {self.conversation_map}"
                if source not in clue.get("source", "").split(", "):
                    clue["source"] = f'{clue.get("source", "no speaker")}, {source}'
                return
        self.clues.append({"id": f"C{len(self.clues) + 1}",
                           "map": self.conversation_map,
                           "source": self.conversation_speaker,
                           "text": text, "seen": 1})

    def clue_lines(self, world=None) -> list[str]:
        lines = []
        for clue in self.clues:
            seen = int(clue.get("seen", 1))
            mark = f" (seen {seen}x)" if seen > 1 else ""
            source = named_clue_source(
                clue.get("source", "no speaker"), clue.get("map", ""), world)
            lines.append(f'{clue["id"]} [{clue.get("map", "")}] '
                         f'{source}: "{clue["text"]}"{mark}')
        return lines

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
            "clues": list(self.clues),
            "conversation": list(self.conversation),
            "conversation_map": self.conversation_map,
            "conversation_key": (list(self.conversation_key)
                                 if self.conversation_key else None),
            "conversation_speaker": self.conversation_speaker,
            "conversation_declined": self.conversation_declined,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Journal":
        journal = cls()
        journal.entries = [JournalEntry(**entry) for entry in data.get("entries", [])]
        journal.seen = set(data.get("seen", []))
        journal.clues = list(data.get("clues", []))
        journal.conversation = list(data.get("conversation", []))
        journal.conversation_map = str(data.get("conversation_map", ""))
        key = data.get("conversation_key")
        journal.conversation_key = tuple(key) if key else None
        journal.conversation_speaker = str(
            data.get("conversation_speaker", "no speaker"))
        journal.conversation_declined = bool(
            data.get("conversation_declined", False))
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
