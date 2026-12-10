from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from typing import Any, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

logger = logging.getLogger(__name__)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(authorization|api[_-]?key|password|passwd|secret|access[_-]?token|"
    r"refresh[_-]?token|session[_-]?token)",
    re.IGNORECASE,
)
_TOKEN_METRIC_KEYS = {
    "token_usage",
    "input_tokens",
    "output_tokens",
    "total_tokens",
}


@dataclass(frozen=True)
class _TraceRequestContext:
    session_id: str = ""
    request_kind: str = "agent"
    task_id: str = ""


_request_context: ContextVar[_TraceRequestContext] = ContextVar(
    "agent_trace_request_context",
    default=_TraceRequestContext(),
)
_configure_lock = threading.Lock()
_configured = False
_tracer: trace.Tracer | None = None
_provider: TracerProvider | None = None
_live_run_id: ContextVar[str] = ContextVar("agent_live_run_id", default="")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _capture_content() -> bool:
    return _env_bool("OTEL_CAPTURE_CONTENT", False)


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            key_text = str(key)
            if (
                key_text not in _TOKEN_METRIC_KEYS
                and _SENSITIVE_KEY_PATTERN.search(key_text)
            ):
                result[key_text] = "[REDACTED]"
            else:
                result[key_text] = _redact(child)
        return result

    if isinstance(value, (list, tuple)):
        return [_redact(child) for child in value]

    return value


def _json_safe(value: Any, *, max_chars: int = 1_200) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(
                _redact(value),
                ensure_ascii=False,
                default=str,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            text = repr(value)

    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _content_summary(value: Any, *, max_chars: int = 1_200) -> str:
    if value is None:
        return ""

    if _capture_content():
        return _json_safe(value, max_chars=max_chars)

    raw = _json_safe(value, max_chars=20_000)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"[content capture disabled; sha256={digest}]"


def _set_span_content(
    span: Span,
    name: str,
    value: Any,
    *,
    max_chars: int = 1_200,
) -> None:
    if value is None or not span.is_recording():
        return
    summary = _content_summary(value, max_chars=max_chars)
    if summary:
        span.set_attribute(name, summary)


def _format_trace_id(trace_id: int) -> str:
    return format(trace_id, "032x") if trace_id else ""


def _format_span_id(span_id: int) -> str:
    return format(span_id, "016x") if span_id else ""


def _iso_timestamp(value_ns: int | None) -> str | None:
    if not value_ns:
        return None
    return datetime.fromtimestamp(value_ns / 1_000_000_000, tz=UTC).isoformat()


def configure_tracing() -> TracerProvider:
    global _configured, _provider, _tracer

    if _configured and _provider is not None:
        return _provider

    with _configure_lock:
        if _configured and _provider is not None:
            return _provider

        service_name = os.getenv(
            "OTEL_SERVICE_NAME",
            "enterprise-agent-api",
        )
        service_version = os.getenv("OTEL_SERVICE_VERSION", "0.1.0")
        environment = os.getenv("APP_ENV", "development")

        sample_ratio = float(os.getenv("OTEL_TRACE_SAMPLE_RATIO", "1.0"))
        sample_ratio = min(1.0, max(0.0, sample_ratio))

        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name,
                    "service.version": service_version,
                    "deployment.environment.name": environment,
                }
            ),
            sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
        )

        provider.add_span_processor(_trace_store.processor())
        provider.add_span_processor(_live_trace_processor)

        if _env_bool("OTEL_ENABLED", False):
            endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
            if endpoint:
                if not endpoint.rstrip("/").endswith("/v1/traces"):
                    endpoint = endpoint.rstrip("/") + "/v1/traces"

                try:
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    exporter = OTLPSpanExporter(
                        endpoint=endpoint,
                        timeout=float(
                            os.getenv("OTEL_EXPORT_TIMEOUT_SECONDS", "5")
                        ),
                    )
                    provider.add_span_processor(
                        BatchSpanProcessor(exporter)
                    )
                except Exception:
                    logger.exception("Failed to configure OTLP trace exporter")

        trace.set_tracer_provider(provider)
        _provider = provider
        _tracer = provider.get_tracer(
            "enterprise-agent",
            service_version,
        )
        _configured = True
        return provider


def _get_tracer() -> trace.Tracer:
    configure_tracing()
    assert _tracer is not None
    return _tracer


@contextmanager
def trace_request_context(
    *,
    session_id: Any = None,
    request_kind: str = "agent",
    task_id: Any = None,
) -> Iterator[None]:
    context = _TraceRequestContext(
        session_id=str(session_id) if session_id else "",
        request_kind=request_kind,
        task_id=str(task_id) if task_id else "",
    )
    token = _request_context.set(context)
    try:
        yield
    finally:
        _request_context.reset(token)


@contextmanager
def live_trace_context(run_id: str) -> Iterator[None]:
    token = _live_run_id.set(str(run_id))
    try:
        yield
    finally:
        _live_run_id.reset(token)


def subscribe_live_trace(
    run_id: str,
) -> queue.Queue[dict[str, Any]]:
    return _live_trace_broker.subscribe(str(run_id))


def unsubscribe_live_trace(
    run_id: str,
    subscriber: queue.Queue[dict[str, Any]],
) -> None:
    _live_trace_broker.unsubscribe(str(run_id), subscriber)


def _classify_span_type(
    name: str,
    *,
    node_name: str = "",
    tool_name: str = "",
) -> str:
    if name.startswith("tool.") or tool_name:
        return "Tool"
    if name.startswith("llm."):
        return "LLM"
    if name.startswith("agent.node."):
        return "Node"
    if name == "agent.complex_task":
        return "Node"
    if name.startswith("agent."):
        return "Agent"
    return "HTTP"


@contextmanager
def agent_span(
    name: str,
    *,
    node_name: str | None = None,
    tool_name: str | None = None,
    input_data: Any = None,
    attributes: Mapping[str, Any] | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
    publish_live: bool = True,
    input_max_chars: int = 1_200,
) -> Iterator[Span]:
    request_context = _request_context.get()
    started = time.perf_counter()
    parent_context = trace.get_current_span().get_span_context()

    with _get_tracer().start_as_current_span(
        name,
        kind=kind,
        record_exception=True,
        set_status_on_exception=True,
    ) as span:
        if request_context.session_id:
            span.set_attribute("session.id", request_context.session_id)
        if request_context.request_kind:
            span.set_attribute(
                "agent.request.kind",
                request_context.request_kind,
            )
        if request_context.task_id:
            span.set_attribute("agent.task.id", request_context.task_id)
        if node_name:
            span.set_attribute("agent.node.name", node_name)
            span.set_attribute("node_name", node_name)
        if tool_name:
            span.set_attribute("agent.tool.name", tool_name)
            span.set_attribute("tool_name", tool_name)

        current_context = span.get_span_context()
        if current_context.is_valid:
            span.set_attribute(
                "trace_id",
                _format_trace_id(current_context.trace_id),
            )
            span.set_attribute(
                "span_id",
                _format_span_id(current_context.span_id),
            )
        if parent_context.is_valid:
            span.set_attribute(
                "parent_span_id",
                _format_span_id(parent_context.span_id),
            )
        if not publish_live:
            span.set_attribute("agent.live.publish", "false")

        for key, value in (attributes or {}).items():
            if value is not None:
                span.set_attribute(key, value)

        _set_span_content(
            span,
            "agent.input",
            input_data,
            max_chars=input_max_chars,
        )

        try:
            yield span
        except Exception as exc:
            span.set_attribute("agent.status", "failed")
            span.set_attribute("error", str(exc))
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        finally:
            latency_ms = round((time.perf_counter() - started) * 1_000, 3)
            span.set_attribute("agent.latency_ms", latency_ms)
            span.set_attribute("latency_ms", latency_ms)

            if not span.attributes or "agent.status" not in span.attributes:
                span.set_attribute("agent.status", "success")
                span.set_status(Status(StatusCode.OK))


def mark_span_status(
    span: Span,
    *,
    success: bool,
    output: Any = None,
    error: str | None = None,
    error_type: str | None = None,
) -> None:
    if output is not None:
        _set_span_content(span, "agent.output", output)

    status = "success" if success else "failed"
    span.set_attribute("agent.status", status)
    span.set_attribute("status", status)

    if success:
        span.set_status(Status(StatusCode.OK))
        return

    message = error or "execution failed"
    span.set_attribute("error", message)
    if error_type:
        span.set_attribute("error.type", error_type)
    span.set_status(Status(StatusCode.ERROR, message))


def record_token_usage(
    span: Span,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int | None = None,
) -> None:
    total = (
        input_tokens + output_tokens
        if total_tokens is None
        else total_tokens
    )
    usage = {
        "input": int(input_tokens),
        "output": int(output_tokens),
        "total": int(total),
    }

    span.set_attribute("gen_ai.usage.input_tokens", usage["input"])
    span.set_attribute("gen_ai.usage.output_tokens", usage["output"])
    span.set_attribute("gen_ai.usage.total_tokens", usage["total"])
    span.set_attribute("token_usage", _json_safe(usage))


def get_current_trace_id() -> str:
    trace_id = trace.get_current_span().get_span_context().trace_id
    return _format_trace_id(trace_id)


StateT = TypeVar("StateT", bound=Mapping[str, Any])
NodeT = TypeVar("NodeT", bound=Callable[[StateT], dict[str, Any]])


def observe_node(node_name: str, node: NodeT) -> NodeT:
    @wraps(node)
    def wrapped(state: StateT) -> dict[str, Any]:
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        input_data = {
            "last_message": last_message,
            "intent": state.get("intent"),
            "normalized_query": state.get("normalized_query"),
            "llm_rounds": state.get("llm_rounds"),
            "tool_rounds": state.get("tool_rounds"),
            "task_id": state.get("task_id"),
            "current_step_id": state.get("current_step_id"),
        }

        with agent_span(
            f"agent.node.{node_name}",
            node_name=node_name,
            input_data=input_data,
        ) as span:
            result = node(state)
            error = str(result.get("termination_reason") or "")
            mark_span_status(
                span,
                success=not bool(error),
                output=result,
                error=error or None,
                error_type="TerminationReason" if error else None,
            )
            return result

    return wrapped  # type: ignore[return-value]


def _span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    context = span.get_span_context()
    attributes = dict(span.attributes or {})
    latency_ms = attributes.get("agent.latency_ms")

    if latency_ms is None and span.start_time and span.end_time:
        latency_ms = round((span.end_time - span.start_time) / 1_000_000, 3)

    token_usage = None
    input_tokens = attributes.get("gen_ai.usage.input_tokens")
    output_tokens = attributes.get("gen_ai.usage.output_tokens")
    if input_tokens is not None or output_tokens is not None:
        token_usage = {
            "input": int(input_tokens or 0),
            "output": int(output_tokens or 0),
            "total": int(input_tokens or 0) + int(output_tokens or 0),
        }

    status = str(attributes.get("agent.status", ""))
    if not status:
        status = (
            "failed"
            if span.status.status_code == StatusCode.ERROR
            else "success"
        )

    return {
        "trace_id": _format_trace_id(context.trace_id),
        "span_id": _format_span_id(context.span_id),
        "parent_span_id": (
            _format_span_id(span.parent.span_id)
            if span.parent is not None
            else ""
        ),
        "session_id": str(attributes.get("session.id", "")),
        "node_name": str(attributes.get("agent.node.name", "")),
        "tool_name": str(attributes.get("agent.tool.name", "")),
        "name": span.name,
        "input": str(attributes.get("agent.input", "")),
        "output": str(attributes.get("agent.output", "")),
        "latency_ms": float(latency_ms or 0.0),
        "token_usage": token_usage,
        "status": status,
        "error": str(attributes.get("error", "")),
        "start_time": _iso_timestamp(span.start_time),
        "end_time": _iso_timestamp(span.end_time),
        "attributes": {
            key: value
            for key, value in attributes.items()
            if key
            not in {
                "agent.input",
                "agent.output",
            }
        },
    }


class _InMemoryTraceStore:
    def __init__(self, capacity: int) -> None:
        self._spans: deque[ReadableSpan] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._processor = _BufferSpanProcessor(self)

    def processor(self) -> SpanProcessor:
        return self._processor

    def add(self, span: ReadableSpan) -> None:
        if not span.context or not span.context.is_valid:
            return
        with self._lock:
            self._spans.append(span)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        normalized = trace_id.lower()
        with self._lock:
            spans = [
                span
                for span in self._spans
                if _format_trace_id(span.context.trace_id) == normalized
            ]

        if not spans:
            return None

        serialized = sorted(
            (_span_to_dict(span) for span in spans),
            key=lambda item: item["start_time"] or "",
        )
        root = next(
            (span for span in serialized if not span["parent_span_id"]),
            serialized[0],
        )

        return {
            "trace_id": normalized,
            "session_id": next(
                (
                    span["session_id"]
                    for span in serialized
                    if span["session_id"]
                ),
                "",
            ),
            "status": (
                "failed"
                if any(span["status"] == "failed" for span in serialized)
                else "success"
            ),
            "root_name": root["name"],
            "start_time": root["start_time"],
            "end_time": max(
                (
                    span["end_time"]
                    for span in serialized
                    if span["end_time"]
                ),
                default=root["end_time"],
            ),
            "latency_ms": round(
                max(
                    (
                        (
                            datetime.fromisoformat(span["end_time"])
                            - datetime.fromisoformat(span["start_time"])
                        ).total_seconds()
                        * 1_000
                        for span in serialized
                        if span["start_time"] and span["end_time"]
                    ),
                    default=0.0,
                ),
                3,
            ),
            "total_tokens": sum(
                (span["token_usage"] or {}).get("total", 0)
                for span in serialized
                if span["token_usage"]
            ),
            "spans": serialized,
        }

    def list_traces(
        self,
        *,
        session_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        with self._lock:
            spans = list(self._spans)

        grouped: dict[str, list[ReadableSpan]] = defaultdict(list)
        for span in spans:
            attributes = dict(span.attributes or {})
            if session_id and attributes.get("session.id") != session_id:
                continue
            grouped[_format_trace_id(span.context.trace_id)].append(span)

        results: list[dict[str, Any]] = []
        for trace_id in grouped:
            detail = self.get_trace(trace_id)
            if detail is None:
                continue
            results.append(
                {
                    key: detail[key]
                    for key in (
                        "trace_id",
                        "session_id",
                        "status",
                        "root_name",
                        "start_time",
                        "end_time",
                        "latency_ms",
                        "total_tokens",
                    )
                }
                | {
                    "span_count": len(detail["spans"]),
                }
            )

        results.sort(
            key=lambda item: item["start_time"] or "",
            reverse=True,
        )
        return results[: max(1, min(limit, 100))]


class _BufferSpanProcessor(SpanProcessor):
    def __init__(self, store: _InMemoryTraceStore) -> None:
        self._store = store

    def on_start(self, span, parent_context=None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        self._store.add(span)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


class _LiveTraceBroker:
    def __init__(self) -> None:
        self._subscribers: dict[
            str,
            set[queue.Queue[dict[str, Any]]],
        ] = {}
        self._lock = threading.Lock()

    def subscribe(
        self,
        run_id: str,
    ) -> queue.Queue[dict[str, Any]]:
        subscriber: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(run_id, set()).add(subscriber)
        return subscriber

    def unsubscribe(
        self,
        run_id: str,
        subscriber: queue.Queue[dict[str, Any]],
    ) -> None:
        with self._lock:
            subscribers = self._subscribers.get(run_id)
            if subscribers is None:
                return
            subscribers.discard(subscriber)
            if not subscribers:
                self._subscribers.pop(run_id, None)

    def publish(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subscribers = tuple(self._subscribers.get(run_id, ()))
        for subscriber in subscribers:
            subscriber.put(event)


class _LiveSpanProcessor(SpanProcessor):
    def on_start(self, span, parent_context=None) -> None:
        run_id = _live_run_id.get()
        if not run_id:
            return

        context = span.get_span_context()
        parent = getattr(span, "parent", None)
        parent_span_id = (
            _format_span_id(parent.span_id)
            if parent is not None
            else ""
        )
        attributes = dict(getattr(span, "attributes", {}) or {})

        _live_trace_broker.publish(
            run_id,
            {
                "type": "span_started",
                "span": {
                    "trace_id": _format_trace_id(context.trace_id),
                    "span_id": _format_span_id(context.span_id),
                    "parent_span_id": parent_span_id,
                    "session_id": str(
                        attributes.get("session.id", "")
                    ),
                    "node_name": str(
                        attributes.get("agent.node.name", "")
                    ),
                    "tool_name": str(
                        attributes.get("agent.tool.name", "")
                    ),
                    "name": span.name,
                    "type": _classify_span_type(
                        span.name,
                        node_name=str(
                            attributes.get("agent.node.name", "")
                        ),
                        tool_name=str(
                            attributes.get("agent.tool.name", "")
                        ),
                    ),
                    "input": "",
                    "output": "",
                    "latency_ms": 0.0,
                    "token_usage": None,
                    "status": "running",
                    "error": "",
                    "start_time": _iso_timestamp(span.start_time),
                    "end_time": None,
                    "attributes": {},
                },
            },
        )

    def on_end(self, span: ReadableSpan) -> None:
        run_id = _live_run_id.get()
        if not run_id:
            return
        attributes = dict(span.attributes or {})
        if attributes.get("agent.live.publish") == "false":
            return

        serialized = _span_to_dict(span)
        serialized["type"] = _classify_span_type(
            span.name,
            node_name=str(serialized.get("node_name", "")),
            tool_name=str(serialized.get("tool_name", "")),
        )
        _live_trace_broker.publish(
            run_id,
            {
                "type": "span_finished",
                "span": serialized,
            },
        )

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


_trace_store = _InMemoryTraceStore(
    capacity=max(
        100,
        int(os.getenv("OTEL_TRACE_BUFFER_SIZE", "5000")),
    )
)
_live_trace_broker = _LiveTraceBroker()
_live_trace_processor = _LiveSpanProcessor()


def get_trace_detail(trace_id: str) -> dict[str, Any] | None:
    return _trace_store.get_trace(trace_id)


def list_traces(
    *,
    session_id: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    return _trace_store.list_traces(
        session_id=session_id,
        limit=limit,
    )


def clear_trace_store() -> None:
    _trace_store.clear()
