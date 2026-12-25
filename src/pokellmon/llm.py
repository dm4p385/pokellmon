"""H8 LLMPolicy: an OpenAI-compatible chat client with retry-free validation.

One request per decision. A reply that fails the Step 2 validator is not
retried: the policy returns a sentinel ``invalid()`` call and exposes the
``error: ...`` string on ``rejected``; the runner logs it as the step result, so
the model sees the rejection in the next observation. Transport and HTTP errors
are not retried either; they raise and stop the run with the evidence in place.

The prompt is the rendered ``Observation`` text, sent as one user message. With
``thinking`` off, vLLM receives ``chat_template_kwargs={"enable_thinking": false}``
when the served model's template supports it. The prompt text itself is
unchanged from ``prompt_version``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from . import loop
from .maps import MAPS, resolve
from .observation import Observation
from .output import (ToolCall, validate_planner_output,
                     validate_planner_reply, validate_set_target,
                     validate_tool_call)
from .plan import Plan
from .policy import Policy

MAP_NAMES = tuple({data["name"] for data in MAPS.values()})


class ModelRequestError(RuntimeError):
    """A transport or HTTP failure. The run stops; nothing is retried."""


def named_map(obs: Observation, name: str) -> tuple[bool, str]:
    """Whether the observation has surfaced this destination name.

    ``walk_to_map`` must not resolve a hidden map name from pretraining: the
    exits line hides unvisited destinations as ``unvisited exit``. Visited
    maps, the current location and places named in TEXT READ are allowed.
    """
    key = resolve(name)
    if key is None:
        return False, f"unknown map {name!r}"
    canonical = MAPS.get(key, {}).get("name", "")
    allowed = {item.upper() for item in named_places(obs)}
    if canonical.upper() not in allowed:
        return False, (f"walk_to_map target {name!r} has not been named; "
                       "walk to the exit tile instead, or visit it first")
    return True, ""


def named_places(obs: Observation) -> set[str]:
    """Place names an in-game source has surfaced plus maps already visited."""
    names: set[str] = set()
    for line in obs.known:
        if line.startswith("Visited: "):
            names.update(part.strip() for part in
                         line[len("Visited: "):].split(",") if part.strip())
    if obs.location and obs.location != "unknown":
        names.add(obs.location)
    text = " ".join(obs.journal).lower()
    for name in MAP_NAMES:
        if name.lower() in text:
            names.add(name)
    return names


class LLMPolicy(Policy):
    """Ask an OpenAI-compatible endpoint for one tool call per step."""

    name = "llm"
    is_model = True

    def __init__(self, base_url: str, api_key: str, model: str, *,
                 temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int | None = None, min_p: float | None = None,
                 presence_penalty: float | None = None,
                 repetition_penalty: float | None = None,
                 seed: int | None = None,
                 max_new_tokens: int = 64, planner_max_new_tokens: int = 400,
                 think_max_new_tokens: int = 12000,
                 timeout: float = 120.0, thinking: bool = False,
                 chat_template_kwargs: dict | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.planner_max_new_tokens = planner_max_new_tokens
        # RunConfig.own_plan: whether this planner turn may think (set by the
        # runner), whether it did, and what it thought.
        self.own_plan = False
        self.think = False
        self.thought = ""
        # How the last turn went ("quick", "forced", "asked" or
        # "new plan": a quick turn that rewrote it gets time to think) and the plan
        # it wrote, kept even when its target was refused.
        self.turn = ""
        self.plan_lines: list[str] = []
        self.current_plan: list[str] = []
        self.think_max_new_tokens = think_max_new_tokens
        self.timeout = timeout
        if chat_template_kwargs is None:
            chat_template_kwargs = {} if thinking else {"enable_thinking": False}
        self.chat_template_kwargs = chat_template_kwargs
        self.rejected = ""
        self.last_raw = ""
        self.last_tokens_in = 0
        self.last_tokens_out = 0
        self.last_usage: dict = {}
        self.requests_made = 0
        self.planner_prompt = ""

    # -- transport -------------------------------------------------------

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}",
                     # ngrok's free static domain shows an interstitial page
                     # to browsers; this header keeps the API JSON response.
                     "ngrok-skip-browser-warning": "true"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise ModelRequestError(
                f"HTTP {exc.code} from {self.base_url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ModelRequestError(
                f"request to {self.base_url} failed: {exc}") from exc
        except ValueError as exc:
            raise ModelRequestError(
                f"reply from {self.base_url} is not JSON: {exc}") from exc

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_new_tokens or self.max_new_tokens,
            "stream": False,
        }
        for name in ("top_k", "min_p", "presence_penalty",
                     "repetition_penalty", "seed"):
            value = getattr(self, name)
            if value is not None:
                body[name] = value
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        if self.think:
            body["chat_template_kwargs"] = {**self.chat_template_kwargs,
                                            "enable_thinking": True}
            body["max_tokens"] = self.think_max_new_tokens
            body.update(loop.THINK_SAMPLING)
        self.requests_made += 1
        payload = self._post(body)
        try:
            choice = payload["choices"][0]
            text = choice["message"].get("content") or ""
            if self.think:
                self.thought, text = loop.split_thought(text)
                self.thought = (self.thought
                                or choice["message"].get("reasoning_content")
                                or choice["message"].get("reasoning") or "")
                if choice.get("finish_reason") == "length":
                    # Stopped inside the thought: there is no answer.
                    self.thought, text = self.thought or text, ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelRequestError(
                f"reply from {self.base_url} has no choices[0].message: "
                f"{str(payload)[:300]}") from exc
        usage = payload.get("usage") or {}
        self.last_usage = usage
        self.last_tokens_in = int(usage.get("prompt_tokens") or 0)
        self.last_tokens_out = int(usage.get("completion_tokens") or 0)
        return text

    # -- policy interface -------------------------------------------------

    def act(self, obs: Observation) -> ToolCall:
        self.rejected = ""
        self.last_raw = ""
        self.last_tokens_in = 0
        self.last_tokens_out = 0
        text = self._chat(obs.render().text)
        self.last_raw = text
        call, error = validate_tool_call(text, situation=obs.situation,
                                         offered=obs.tools)
        if error is not None:
            self.rejected = error
            return ToolCall("invalid", [])
        if call.name == "walk_to_map":
            allowed, reason = named_map(obs, call.args[0])
            if not allowed:
                self.rejected = f"error: {reason}"
                return ToolCall("invalid", [])
        return call

    def plan(self, obs: Observation):
        self.rejected = ""
        self.last_raw = ""
        self.last_repaired = False
        self.first_raw = ""
        self.first_rejected = ""
        self.last_tokens_in = 0
        self.last_tokens_out = 0
        prompt = self.planner_prompt or obs.render_planner("start").text
        self.thought = ""
        self.plan_lines = []
        self.turn = "forced" if self.think else "quick"
        text = self._chat(prompt, max_new_tokens=self.planner_max_new_tokens)
        asked_in = asked_out = 0
        if self.own_plan and not self.think and (
                loop.wants_to_think(text)
                or (loop.split_plan(text)[0] or self.current_plan)
                != self.current_plan):
            asked_in, asked_out = self.last_tokens_in, self.last_tokens_out
            prompt = prompt.replace(loop.QUICK_TURN, loop.THINK_TURN)
            self.turn = ("asked" if loop.wants_to_think(text)
                         else "new plan")
            self.think = True
            text = self._chat(prompt)
        self.last_raw = text
        points = list(getattr(obs, "point_items", None) or [])
        context = dict(getattr(self, "objective_context", {}) or {})
        named = set(getattr(obs, "named", None) or [])

        def parse(reply: str):
            if self.own_plan:
                goals, reply = loop.split_plan(reply)
                self.plan_lines = goals or self.plan_lines
                reply = loop.tidy_calls(reply)
            return check(reply)

        def check(reply: str):
            return validate_planner_reply(
                reply, points=points, named=named,
                failed=getattr(self, "failed_targets", set()),
                done=getattr(self, "done_labels", {}),
                exhausted=getattr(self, "exhausted_targets", {}),
                call_line_hint=getattr(self, "call_line_hint", False),
                field_items=getattr(self, "field_items", False),
                travel=getattr(self, "travel_places", None),
                tiles=getattr(self, "walk_tiles", None),
                **context)

        result, error = parse(text)
        if error is not None:
            self.first_raw, self.first_rejected = text, error
            first_in, first_out = self.last_tokens_in, self.last_tokens_out
            self.think = False  # the thinking is done; only the form is off
            said = f"YOUR REPLY\n{text}\n\n" if self.own_plan else ""
            repair = (f"{prompt}\n\n{said}== REJECTED ==\n{error}\n"
                      "Reply again in the reply format above. Fix only what "
                      "the error names.")
            reply = self._chat(repair,
                               max_new_tokens=self.planner_max_new_tokens)
            self.last_tokens_in += first_in
            self.last_tokens_out += first_out
            self.last_repaired = True
            self.last_raw = reply
            result, error = parse(reply)
        self.think = False
        self.last_tokens_in += asked_in
        self.last_tokens_out += asked_out
        if error is not None:
            self.rejected = error
            return None
        return result
