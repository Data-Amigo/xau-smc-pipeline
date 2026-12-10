"""Save everything a research command prints to a UTF-8 text file as well as the screen.

Long reports got cut off when copied from the terminal, and PowerShell's own Tee-Object writes in
the console code page (so "·" turned into "╖"). Each research command now writes
data_out/<folder>/report_<name>_<period>.txt itself; colours stay on screen and are stripped in the file.
"""

from __future__ import annotations

import functools
import io
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class _Tee(io.TextIOBase):
    def __init__(self, screen, buffer: list[str]):
        self._screen, self._buffer = screen, buffer

    def write(self, s: str) -> int:
        self._screen.write(s)
        self._buffer.append(s)
        return len(s)

    def flush(self) -> None:
        try:
            self._screen.flush()
        except ValueError:                         # screen stream already closed (e.g. test runners)
            pass

    def close(self) -> None:                       # never close the real screen stream
        pass

    def isatty(self) -> bool:                      # keep colours on screen when it is a terminal
        return bool(getattr(self._screen, "isatty", lambda: False)())

    @property
    def encoding(self) -> str:
        return getattr(self._screen, "encoding", "utf-8") or "utf-8"


@contextmanager
def saved_report(path: Path) -> Iterator[None]:
    buffer: list[str] = []
    screen = sys.stdout
    sys.stdout = _Tee(screen, buffer)
    try:
        yield
    finally:
        sys.stdout = screen
        text = ANSI.sub("", "".join(buffer))
        if text.strip():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


def reported(folder: str, root: Callable[[], Path], name_param: str | None = None):
    """Decorator for a Typer command: tee its output to data_out/<folder>/report_[<name>_]<period>.txt.
    `root` returns the repo root at call time (so tests can point it elsewhere)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            period = kwargs.get("period", "build")
            tag = str(kwargs.get(name_param, "")).lower() if name_param else ""
            name = f"report_{tag}_{period}.txt" if tag else f"report_{period}.txt"
            with saved_report(root() / "data_out" / folder / name):
                return fn(*args, **kwargs)
        return wrapper
    return deco
