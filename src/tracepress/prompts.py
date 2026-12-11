"""Prompts you can change while a pipeline runs: `tp.prompt(name, text)`.

Pass one as an LM step's `instructions=`. The step reads the prompt's current text before each
call, so `prompt.update(new_text)` takes effect on the next call: state the step has built up
(a fold's notes) and rows already sent are kept, and nothing reruns. On a server, a pipeline
follows the server's copy of the prompt, which `client.update_prompt(name, text)` changes.
"""

from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_registry: dict[str, list[Any]] = {}  # name -> [text, version]


class Prompt:
    """A named prompt whose text can change while pipelines that use it run."""

    def __init__(self, name: str):
        self.name = name

    @property
    def text(self) -> str:
        return _registry[self.name][0]

    @property
    def version(self) -> int:
        """1 for the first text, one more with each change."""
        return _registry[self.name][1]

    def update(self, text: str) -> Prompt:
        """Use `text` from the next LM call on, in every step that uses this prompt."""
        _set(self.name, text)
        return self

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"tp.prompt({self.name!r}) v{self.version}: {self.text[:60]!r}"

    def __reduce__(self):
        # Unpickled elsewhere (a server), it follows that process's copy, created from this text if new.
        return _restore, (self.name, self.text)


def prompt(name: str, text: str) -> Prompt:
    """The prompt called `name`, with `text`; an existing prompt of that name changes to `text`."""
    _set(name, text)
    return Prompt(name)


def prompts() -> list[dict[str, Any]]:
    """Every prompt in this process: name, version and text."""
    with _lock:
        return [{"name": n, "version": v, "text": t} for n, (t, v) in sorted(_registry.items())]


def _set(name: str, text: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"a prompt's text is a string, not {type(text).__name__}")
    with _lock:
        entry = _registry.get(name)
        if entry is None:
            _registry[name] = [text, 1]
        elif entry[0] != text:
            entry[0], entry[1] = text, entry[1] + 1


def _restore(name: str, text: str) -> Prompt:
    with _lock:
        _registry.setdefault(name, [text, 1])
    return Prompt(name)


def text_of(instructions: str | Prompt | None) -> str | None:
    """An LM step's instructions as text, for building its signature."""
    return instructions.text if isinstance(instructions, Prompt) else instructions


def live(instructions: str | Prompt | None) -> Prompt | None:
    return instructions if isinstance(instructions, Prompt) else None
