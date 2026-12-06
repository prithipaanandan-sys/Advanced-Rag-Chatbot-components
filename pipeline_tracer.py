"""Pipeline tracer: one console line per step, one short id per request.

    [11a50d] +    1ms | ip_guardrails      | ok flags=[]

"+Nms" is the time since the request started, so the gap between two lines
shows exactly which step was slow.

Usage:
    from pipeline_tracer import start_trace, step, banner, footer
    start_trace()            # once, at the top of the /chat handler
    banner(query)            # prints INPUT
    step("decompose", "...") # anywhere below it (same thread)
    footer(answer, mode)     # prints OUTPUT + total time (call LAST)

Printing is crash-proof: emoji / Tamil text on a Windows console (cp1252)
can never raise an error and break the request.
"""
import contextvars
import sys
import time
import uuid
from typing import Optional

# make the console UTF-8 when possible (Python 3.7+)
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_current: contextvars.ContextVar = contextvars.ContextVar("pipeline_trace", default=None)


def _p(text: str) -> None:
    """print() that never raises."""
    try:
        print(text, flush=True)
    except Exception:
        try:
            print(text.encode("ascii", "replace").decode("ascii"), flush=True)
        except Exception:
            pass


class _Trace:
    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:6]
        self.t0 = time.perf_counter()
        self.steps = []

    def step(self, name: str, detail: str = "") -> None:
        ms = int((time.perf_counter() - self.t0) * 1000)
        self.steps.append({"step": name, "detail": str(detail), "ms": ms})
        _p(f"[{self.id}] +{ms:>5}ms | {name:<18} | {detail}")


def start_trace() -> _Trace:
    t = _Trace()
    _current.set(t)
    return t


def current() -> Optional[_Trace]:
    return _current.get()


def step(name: str, detail: str = "") -> None:
    t = _current.get()
    if t is not None:          # silent outside a request (e.g. warm-up thread)
        t.step(name, detail)


def get_trace() -> list:
    t = _current.get()
    return list(t.steps) if t is not None else []


def banner(query: str) -> None:
    t = _current.get()
    if t is not None:
        _p(f"\n{'=' * 70}\n[{t.id}] INPUT  : {query}\n{'-' * 70}")


def footer(answer: str, mode: str) -> None:
    t = _current.get()
    if t is not None:
        ms = int((time.perf_counter() - t.t0) * 1000)
        short = (answer or "").replace("\n", " ")[:150]
        _p(f"{'-' * 70}\n[{t.id}] OUTPUT : {short}\n"
           f"[{t.id}] MODE={mode}  TOTAL={ms}ms\n{'=' * 70}\n")