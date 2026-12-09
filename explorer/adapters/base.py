"""The adapter interface: one adapter per source (eval or dataset).

An adapter turns the files under states/ into the JSON of the data contract
(explorer/web/src/types.ts). It never writes under states/ except through
explorer.cache, and never regenerates data: it reads and replays.
"""
from __future__ import annotations

from typing import Any

Json = dict[str, Any]


class NotFound(Exception):
    """Unknown case or arm (HTTP 404)."""


class Adapter:
    sid: str = ""
    title: str = ""
    group: str = "eval"          # eval | dataset | audit
    kind: str = "battle"         # battle | battle_point | world | executor_point
    question: str = ""
    public: bool = True          # False for FireRed-derived sources

    def summary(self) -> Json:
        """SourceSummary. Must be cheap (served on the home page)."""
        raise NotImplementedError

    def page(self) -> Json:
        """SourcePage: explain, comparisons, breakdowns, case rows."""
        raise NotImplementedError

    def case(self, case_id: str) -> Json:
        """CaseDetail."""
        raise NotImplementedError

    def timeline(self, case_id: str, arm: str) -> Json:
        """Timeline, verified against the recorded run."""
        raise NotImplementedError

    def world(self, version: int, seed: int) -> Json:
        """WorldData (world adapters only)."""
        raise NotFound("no world data for this source")
