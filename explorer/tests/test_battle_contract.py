"""The battle adapters' JSON must match explorer/web/src/types.ts exactly.

Run: .venv/bin/python -m unittest explorer.tests.test_battle_contract -v

types.ts is parsed (interfaces, unions, literals, tuples, Record, inline object
types), and every payload is validated against it: all required fields present,
no field the contract does not name, every value of the declared type.
"""
from __future__ import annotations

import re
import unittest

from explorer import paths
from explorer.server import ADAPTERS, route
from explorer.adapters import load

TYPES_TS = paths.ROOT / "explorer" / "web" / "src" / "types.ts"


# -- a small TypeScript type parser ---------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return re.findall(r'"[^"]*"|[A-Za-z_][A-Za-z_0-9]*|[0-9]+|\[\]|[{}<>()\[\]:;,?|=]', text)


class Parser:
    def __init__(self, tokens: list[str]):
        self.t, self.i = tokens, 0
        self.types: dict[str, tuple] = {}

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self) -> str:
        tok = self.t[self.i]
        self.i += 1
        return tok

    def expect(self, tok: str) -> None:
        got = self.next()
        assert got == tok, f"types.ts parse: expected {tok!r}, got {got!r} at token {self.i}"

    def file(self) -> dict[str, tuple]:
        while self.peek() is not None:
            if self.peek() == "export":
                self.next()
            kind = self.next()
            name = self.next()
            if kind == "interface":
                self.types[name] = self.obj()
            elif kind == "type":
                self.expect("=")
                self.types[name] = self.union()
                if self.peek() == ";":
                    self.next()
            else:
                raise AssertionError(f"types.ts parse: unexpected {kind!r}")
        return self.types

    def obj(self) -> tuple:
        self.expect("{")
        fields = {}
        while self.peek() != "}":
            name = self.next()
            optional = self.peek() == "?"
            if optional:
                self.next()
            self.expect(":")
            fields[name] = (optional, self.union())
            if self.peek() in (";", ","):
                self.next()
        self.expect("}")
        return ("obj", fields)

    def union(self) -> tuple:
        alts = [self.postfix()]
        while self.peek() == "|":
            self.next()
            alts.append(self.postfix())
        return alts[0] if len(alts) == 1 else ("union", alts)

    def postfix(self) -> tuple:
        base = self.primary()
        while self.peek() == "[]":
            self.next()
            base = ("array", base)
        return base

    def primary(self) -> tuple:
        tok = self.peek()
        if tok == "{":
            return self.obj()
        if tok == "[":
            self.next()
            items = [self.union()]
            while self.peek() == ",":
                self.next()
                items.append(self.union())
            self.expect("]")
            return ("tuple", items)
        if tok == "(":
            self.next()
            inner = self.union()
            self.expect(")")
            return inner
        self.next()
        if tok.startswith('"'):
            return ("lit", tok[1:-1])
        if tok == "Record":
            self.expect("<")
            self.union()
            self.expect(",")
            value = self.union()
            self.expect(">")
            return ("record", value)
        return ("ref", tok)


TYPES = Parser(tokenize(TYPES_TS.read_text())).file()
PRIMITIVES = {"string": str, "boolean": bool, "null": type(None)}


def check(value, ty: tuple, path: str, errors: list[str]) -> None:
    kind = ty[0]
    if kind == "ref":
        name = ty[1]
        if name in PRIMITIVES:
            ok = isinstance(value, PRIMITIVES[name]) and not (name == "string" and isinstance(value, bool))
            if not ok:
                errors.append(f"{path}: expected {name}, got {type(value).__name__} {str(value)[:40]!r}")
        elif name == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"{path}: expected number, got {type(value).__name__} {str(value)[:40]!r}")
        elif name in TYPES:
            check(value, TYPES[name], path, errors)
        else:
            errors.append(f"{path}: unknown type {name}")
    elif kind == "lit":
        if value != ty[1]:
            errors.append(f"{path}: expected {ty[1]!r}, got {value!r}")
    elif kind == "array":
        if not isinstance(value, list):
            errors.append(f"{path}: expected array, got {type(value).__name__}")
            return
        for k, item in enumerate(value):
            check(item, ty[1], f"{path}[{k}]", errors)
    elif kind == "tuple":
        if not isinstance(value, list) or len(value) != len(ty[1]):
            errors.append(f"{path}: expected a {len(ty[1])}-tuple, got {str(value)[:40]!r}")
            return
        for k, (item, sub) in enumerate(zip(value, ty[1])):
            check(item, sub, f"{path}[{k}]", errors)
    elif kind == "record":
        if not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
            return
        for key, item in value.items():
            check(item, ty[1], f"{path}.{key}", errors)
    elif kind == "union":
        attempts = []
        for alt in ty[1]:
            sub: list[str] = []
            check(value, alt, path, sub)
            if not sub:
                return
            attempts.append(sub)
        errors.append(f"{path}: matches no alternative: " + " | ".join(a[0] for a in attempts))
    elif kind == "obj":
        if not isinstance(value, dict):
            errors.append(f"{path}: expected object, got {type(value).__name__}")
            return
        fields = ty[1]
        for name, (optional, sub) in fields.items():
            if name not in value:
                if not optional:
                    errors.append(f"{path}.{name}: missing")
            else:
                check(value[name], sub, f"{path}.{name}", errors)
        for name in value:
            if name not in fields:
                errors.append(f"{path}.{name}: not in the contract")


def validate(value, type_name: str) -> list[str]:
    errors: list[str] = []
    check(value, ("ref", type_name), type_name, errors)
    return errors


# -- the tests -------------------------------------------------------------------------------------

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ADAPTERS.update(load())

    def assert_valid(self, value, type_name):
        errors = validate(value, type_name)
        self.assertEqual([], errors[:8], f"{len(errors)} contract violations")

    def test_parser_knows_the_contract(self):
        self.assertTrue({"Timeline", "SourcePage", "CaseDetail", "SolverJudgement"} <= set(TYPES))

    def test_validator_catches_a_wrong_field(self):
        self.assertTrue(validate({"kind": "battle", "turn": "1"}, "BattleState"))

    def test_overview(self):
        self.assert_valid(route("/api/overview.json"), "Overview")

    def test_source_pages(self):
        for sid in ("e5", "e5h", "sft_battle_solver", "sft_battle_solver_hard", "solver_audit"):
            with self.subTest(sid=sid):
                self.assert_valid(route(f"/api/source/{sid}.json"), "SourcePage")

    def test_case_details(self):
        for sid, case in (("e5", "910001"), ("e5h", "920000"), ("sft_battle_solver", "20000"),
                          ("sft_battle_solver_hard", "21000")):
            with self.subTest(sid=sid):
                case = route(f"/api/source/{sid}.json")["cases"][0]["case_id"] if sid.startswith("sft") else case
                self.assert_valid(route(f"/api/case/{sid}/{case}.json"), "CaseDetail")

    def test_e5_timelines(self):
        for arm in ("qwen", "rule", "heal", "random", "solver"):
            with self.subTest(arm=arm):
                self.assert_valid(route(f"/api/timeline/e5/910001/{arm}.json"), "Timeline")

    def test_sft_timeline_has_judgement_and_honest(self):
        page = route("/api/source/sft_battle_solver.json")
        first = page["cases"][0]["case_id"]
        timeline = route(f"/api/timeline/sft_battle_solver/{first}/label.json")
        self.assert_valid(timeline, "Timeline")
        judged = [s for s in timeline["steps"] if s.get("judgement")]
        self.assertTrue(judged)

    def test_hard_timeline_and_audit_case(self):
        page = route("/api/source/sft_battle_solver_hard.json")
        first = page["cases"][0]["case_id"]
        self.assert_valid(route(f"/api/timeline/sft_battle_solver_hard/{first}/label.json"), "Timeline")
        audit = route("/api/source/solver_audit.json")["cases"][0]["case_id"]
        self.assert_valid(route(f"/api/case/solver_audit/{audit}.json"), "CaseDetail")

    def test_compare(self):
        self.assert_valid(route("/api/compare/e5/910001/qwen/rule.json"), "CompareResult")


if __name__ == "__main__":
    unittest.main()
