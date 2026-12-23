"""Undo / redo for settings: Ctrl+Z, Ctrl+Shift+Z, Ctrl+Y. The same file in every Actorsmith Studio program that has it.

It keeps whole snapshots of the settings, {name: value}. The program calls touch() after a setting changed; read() gives
the settings as they are now and write() puts a snapshot back. Results and files are never part of it.
"""
import time
from contextlib import contextmanager

STEPS = 200
QUICK = 0.6  # s: changes of one number this close together (typing, the wheel, an arrow held down) are one step


class History:
    def __init__(self, read, write, held=lambda: False):
        """held(): is the mouse button down? A drag is one step, however long it takes."""
        self.read, self.write, self.held = read, write, held
        self.reset()

    def reset(self) -> None:
        """Forgets everything; the settings as they are now are where it starts."""
        self.now = self.read()
        self.done, self.undone = [], []  # [(what was changed, snapshot before / after it)]
        self.last = None  # (what, time, was the button down) of a change that may go on
        self.quiet = 0

    def touch(self, what: str, number: bool = False) -> None:
        """`what` was changed by the user. number: it can be dragged or typed, so it may change many times in a row."""
        if self.quiet:
            return
        new = self.read()
        if new == self.now:
            return
        held, at = self.held(), time.monotonic()
        goes_on = (number and self.last is not None and self.last[0] == what and self.done
                   and (at - self.last[1] < QUICK or (held and self.last[2])))
        if not goes_on:
            self.done.append((what, self.now))
            del self.done[:-STEPS]
        self.now = new
        self.undone.clear()
        self.last = (what, at, held) if number else None
        if self.done[-1][1] == new:  # dragged away and back again: nothing to undo
            self.done.pop()
            self.last = None

    @contextmanager
    def group(self, what: str):
        """Everything changed inside is one step."""
        self.quiet += 1
        try:
            yield
        finally:
            self.quiet -= 1
        self.touch(what)

    def _go(self, src: list, dst: list) -> str | None:
        if not src:
            return None
        what, snapshot = src.pop()
        dst.append((what, self.now))
        self.last = None
        self.quiet += 1
        try:
            self.write(snapshot)
        finally:
            self.quiet -= 1
        self.now = self.read()
        return what

    def undo(self) -> str | None:
        """Takes the last change back. Returns what it was, None when there is nothing."""
        return self._go(self.done, self.undone)

    def redo(self) -> str | None:
        return self._go(self.undone, self.done)

    def sync(self) -> None:
        """The program itself changed something: that is no step of its own."""
        self.now = self.read()
        self.last = None

    def rebase(self, *names: str) -> None:
        """These settings start afresh (they belong to a file that was just opened): older steps no longer change them."""
        self.now = self.read()
        self.last = None
        fresh = {n: self.now[n] for n in names}
        for steps in (self.done, self.undone):
            after = self.now
            for i in range(len(steps) - 1, -1, -1):
                what, snapshot = steps[i]
                snapshot = {**snapshot, **fresh}
                if snapshot == after:
                    del steps[i]
                else:
                    steps[i] = (what, snapshot)
                    after = snapshot
