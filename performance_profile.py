"""Opt-in PDF timing and provider-reported usage, scoped to the current run."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter


_profile = ContextVar("pdf_performance_profile", default=None)
_stage = ContextVar("pdf_performance_stage", default="other")
_figure = ContextVar("pdf_performance_figure", default=None)


@contextmanager
def pdf_profile(path, *, pipeline=None):
    if path is None:
        yield
        return

    report = {"schema_version": 1, "status": "failed", "stage_seconds": {}, "calls": []}
    if pipeline is not None:
        report["pipeline"] = pipeline
    started = perf_counter()
    token = _profile.set((report, started))
    try:
        yield
        report["status"] = "returned"
    finally:
        _profile.reset(token)
        report["wall_seconds"] = perf_counter() - started
        Path(path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@contextmanager
def pdf_stage(name):
    profile = _profile.get()
    if profile is None:
        yield
        return
    report, _ = profile

    token = _stage.set(name)
    started = perf_counter()
    try:
        yield
    finally:
        _stage.reset(token)
        timings = report["stage_seconds"]
        timings[name] = timings.get(name, 0) + (perf_counter() - started)


def profiling_pdf():
    return _profile.get() is not None


@contextmanager
def pdf_figure(figure):
    if not profiling_pdf():
        yield
        return
    context = {key: figure[key] for key in ("figure_id", "doc", "page", "kind", "detector_label") if key in figure}
    if role := (figure.get("role") or {}).get("role"):
        context["role"] = role
    token = _figure.set(context)
    try:
        yield
    finally:
        _figure.reset(token)


def begin_hosted_attempt(queued_at):
    """Record dispatcher wait and HTTP lifetime for the current profile."""
    profile = _profile.get()
    if profile is None:
        return None
    report, profile_started = profile
    entered = perf_counter()
    stage = _stage.get()
    figure = _figure.get()

    def finish(status_code):
        report.setdefault("hosted_attempts", []).append({
            "stage": stage,
            **({"figure": figure} if figure is not None else {}),
            "started_after_seconds": entered - profile_started,
            "gate_wait_seconds": entered - queued_at,
            "transport_seconds": perf_counter() - entered,
            "status_code": status_code,
        })

    return finish


def measure_completion(model, call):
    profile = _profile.get()
    if profile is None:
        return call()
    report, profile_started = profile

    started = perf_counter()
    figure = _figure.get()
    response = None
    try:
        response = call()
        return response
    finally:
        usage = getattr(response, "usage", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        report["calls"].append({
            "stage": _stage.get(),
            **({"figure": figure} if figure is not None else {}),
            "model": model,
            "status": "returned" if response is not None else "failed",
            "started_after_seconds": started - profile_started,
            "seconds": perf_counter() - started,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "cached_prompt_tokens": getattr(prompt_details, "cached_tokens", None),
            "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None),
        })
