"""A small hand-written checker: validate JSON against the interfaces in
explorer/web/src/types.ts (field names, optionality and simple types).

Supports what types.ts uses: string/number/boolean/null, string literals,
unions, arrays, tuples, Record<string, T>, inline objects, named interfaces and
type aliases. Extra keys are errors unless listed in ``extras`` (documented
additions the contract does not name).
"""
from __future__ import annotations

import re
from pathlib import Path

TYPES = Path(__file__).resolve().parents[1] / "web" / "src" / "types.ts"


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def split_top(text: str, seps: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch in "{[(<":
            depth += 1
        elif ch in "}])>":
            depth -= 1
        if depth == 0 and ch in seps:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def parse_fields(body: str) -> dict[str, tuple[bool, str]]:
    fields = {}
    for decl in split_top(body, ";\n"):
        decl = decl.strip().rstrip(",")
        if not decl:
            continue
        # "a: T" or "a?: T" or "a: number; b: number" on one line handled above
        m = re.match(r'^(?:"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))(\??)\s*:\s*(.+)$', decl, re.S)
        if not m:
            # a line like `a: string; b: string;` was split already; skip junk
            raise ValueError(f"cannot parse field: {decl!r}")
        fields[m.group(1) or m.group(2)] = (m.group(3) == "?", m.group(4).strip())
    return fields


def load_decls(path: Path = TYPES) -> tuple[dict, dict]:
    text = strip_comments(path.read_text())
    interfaces, aliases = {}, {}
    for m in re.finditer(r"export interface (\w+)\s*\{", text):
        start = m.end()
        depth, i = 1, start
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        interfaces[m.group(1)] = parse_fields(text[start:i - 1])
    for m in re.finditer(r"export type (\w+)\s*=\s*([^;]+);", text):
        aliases[m.group(1)] = m.group(2).strip()
    return interfaces, aliases


INTERFACES, ALIASES = load_decls()


class Checker:
    def __init__(self, extras: dict[str, set[str]] | None = None) -> None:
        self.extras = extras or {}
        self.errors: list[str] = []

    def check(self, value, type_text: str, where: str) -> bool:
        errors_before = len(self.errors)
        self._check(value, type_text.strip(), where)
        return len(self.errors) == errors_before

    def _err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def _check(self, value, t: str, where: str) -> None:
        t = t.strip()
        if t.startswith("(") and t.endswith(")") and len(split_top(t[1:-1], "|")) >= 1 \
                and t[1:-1].count("(") == t[1:-1].count(")"):
            inner = t[1:-1]
            if not t.endswith(")[]"):
                return self._check(value, inner, where)
        alts = split_top(t, "|")
        if len(alts) > 1:
            return self._union(value, alts, where)
        if t.endswith("[]"):
            if not isinstance(value, list):
                return self._err(where, f"expected array, got {type(value).__name__}")
            for i, item in enumerate(value):
                self._check(item, t[:-2], f"{where}[{i}]")
            return
        if t.startswith("[") and t.endswith("]"):
            parts = split_top(t[1:-1], ",")
            if not isinstance(value, list) or len(value) != len(parts):
                return self._err(where, f"expected tuple of {len(parts)}")
            for i, (item, p) in enumerate(zip(value, parts)):
                self._check(item, p, f"{where}[{i}]")
            return
        if t.startswith("Record<"):
            inner = t[len("Record<"):-1]
            _, vt = split_top(inner, ",")
            if not isinstance(value, dict):
                return self._err(where, "expected object (record)")
            for k, v in value.items():
                self._check(v, vt, f"{where}.{k}")
            return
        if t.startswith("{") and t.endswith("}"):
            return self._object(value, parse_fields(t[1:-1]), where, "")
        if t in ("string", "number", "boolean", "null"):
            return self._prim(value, t, where)
        if t.startswith('"') and t.endswith('"'):
            if value != t[1:-1]:
                self._err(where, f"expected {t}, got {value!r}")
            return
        if t in ALIASES:
            return self._check(value, ALIASES[t], where)
        if t in INTERFACES:
            return self._object(value, INTERFACES[t], where, t)
        self._err(where, f"unknown type {t}")

    def _prim(self, value, t: str, where: str) -> None:
        ok = {"string": isinstance(value, str),
              "number": isinstance(value, (int, float)) and not isinstance(value, bool),
              "boolean": isinstance(value, bool), "null": value is None}[t]
        if not ok:
            self._err(where, f"expected {t}, got {type(value).__name__} {str(value)[:40]!r}")

    def _union(self, value, alts: list[str], where: str) -> None:
        # discriminated union of interfaces by "kind"
        if isinstance(value, dict) and "kind" in value:
            for alt in alts:
                fields = INTERFACES.get(alt)
                if fields and "kind" in fields and fields["kind"][1].strip('"') == value["kind"]:
                    return self._object(value, fields, where, alt)
        for alt in alts:
            sub = Checker(self.extras)
            sub._check(value, alt, where)
            if not sub.errors:
                return
        # report the closest (first non-null) alternative's errors
        best = next((a for a in alts if a != "null"), alts[0])
        sub = Checker(self.extras)
        sub._check(value, best, where)
        self.errors += sub.errors or [f"{where}: matches none of {alts}"]

    def _object(self, value, fields: dict, where: str, name: str) -> None:
        if not isinstance(value, dict):
            return self._err(where, f"expected object {name}, got {type(value).__name__}")
        for key, (optional, ftype) in fields.items():
            if key not in value:
                if not optional:
                    self._err(where, f"missing required field {key}")
                continue
            if optional and value[key] is None:
                self._err(f"{where}.{key}", "optional field present as null (omit it instead)")
                continue
            self._check(value[key], ftype, f"{where}.{key}")
        allowed = set(fields) | self.extras.get(name, set())
        for key in value:
            if key not in allowed:
                self._err(where, f"unexpected field {key} (not in {name or 'inline type'})")
