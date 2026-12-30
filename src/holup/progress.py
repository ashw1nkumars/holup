"""Progress and throughput on stderr for long hashing runs."""

import sys
import time

from holup.remote import human_size
from holup.textutil import printable


class Meter:
    """Progress and throughput on stderr while a file is hashed or read; silent when disabled."""

    def __init__(self, enabled: bool, stream=None) -> None:
        self.enabled = enabled
        self.stream = stream or sys.stderr
        self._total = 0
        self._started = 0.0
        self._shown = 0.0
        self._inline = False

    def begin(self, display: str, total: int, verb: str = "hashing") -> None:
        if not self.enabled:
            return
        self._total = total
        self._started = self._shown = time.monotonic()
        self._inline = self.stream.isatty()
        print(f"holup: {verb} {printable(display, 200)} ({human_size(total)})", file=self.stream)

    def update(self, done: int) -> None:
        if not (self.enabled and self._inline):
            return
        now = time.monotonic()
        if now - self._shown < 0.25 and done < self._total:
            return
        self._shown = now
        rate = done / max(now - self._started, 1e-9)
        pct = 100 * done // self._total if self._total else 100
        self.stream.write(f"\r  {pct:3d}%  {human_size(done)}  {human_size(int(rate))}/s ")
        self.stream.flush()

    def end(self) -> None:
        if not self.enabled:
            return
        elapsed = max(time.monotonic() - self._started, 1e-9)
        rate = human_size(int(self._total / elapsed))
        prefix = "\r" if self._inline else ""
        print(f"{prefix}  done in {elapsed:.1f} s ({rate}/s)", file=self.stream)
