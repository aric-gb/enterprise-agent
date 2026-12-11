from __future__ import annotations

import html
import json
import os
from copy import deepcopy
from uuid import uuid4

import httpx
import streamlit as st

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
STATIC_ACCESS_TOKEN = os.getenv("ACCESS_TOKEN", "").strip()


st.set_page_config(
    page_title="企业智能服务台",
    page_icon="🛠️",
    layout="wide",
)


if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_ticket" not in st.session_state:
    st.session_state.last_ticket = None

if "last_tool_trace" not in st.session_state:
    st.session_state.last_tool_trace = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "last_termination_reason" not in st.session_state:
    st.session_state.last_termination_reason = None

if "last_task" not in st.session_state:
    st.session_state.last_task = None

if "task_restore_error" not in st.session_state:
    st.session_state.task_restore_error = None

if "last_trace_id" not in st.session_state:
    st.session_state.last_trace_id = None

if "live_trace_nodes" not in st.session_state:
    st.session_state.live_trace_nodes = []

if "live_trace_summary" not in st.session_state:
    st.session_state.live_trace_summary = {}

if "trace_streaming" not in st.session_state:
    st.session_state.trace_streaming = False


@st.cache_data(ttl=60)
def load_employees() -> list[dict]:
    with httpx.Client(timeout=10) as client:
        response = client.get(f"{API_BASE_URL}/api/employees")
        response.raise_for_status()
        return response.json()


@st.cache_data(ttl=3_000, show_spinner=False)
def get_auth_headers(employee_id: int) -> dict[str, str]:
    if STATIC_ACCESS_TOKEN:
        return {"Authorization": f"Bearer {STATIC_ACCESS_TOKEN}"}

    try:
        with httpx.Client(timeout=10) as client:
            response = client.post(
                f"{API_BASE_URL}/api/auth/dev-token",
                json={"employee_id": employee_id},
            )
            if response.status_code in {403, 404}:
                return {}
            response.raise_for_status()
            token = response.json()["access_token"]
            return {"Authorization": f"Bearer {token}"}
    except (httpx.HTTPError, KeyError, ValueError):
        return {}


def build_agent_message(
    message: str,
    employee: dict,
) -> str:
    return (
        f"当前登录员工：{employee['name']}，"
        f"员工编号：{employee['employee_id']}，"
        f"部门：{employee['department']}。\n"
        f"用户请求：{message}"
    )


def stream_chat_message(
    message: str,
    employee: dict,
    session_id: str | None,
):
    agent_message = build_agent_message(message, employee)
    payload = {"message": agent_message}

    if session_id:
        payload["session_id"] = session_id

    payload["actor_employee_id"] = employee["employee_id"]

    timeout = httpx.Timeout(
        connect=10.0,
        read=180.0,
        write=30.0,
        pool=10.0,
    )

    with httpx.Client(timeout=timeout) as client:
        with client.stream(
            "POST",
            f"{API_BASE_URL}/api/chat/stream",
            params={"stream_id": str(uuid4())},
            json=payload,
            headers=get_auth_headers(employee["employee_id"]),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.strip():
                    yield json.loads(line)


def load_task(task_id: str, employee_id: int) -> dict:
    with httpx.Client(timeout=30) as client:
        response = client.get(
            f"{API_BASE_URL}/api/tasks/{task_id}",
            params={"actor_employee_id": employee_id},
            headers=get_auth_headers(employee_id),
        )
        response.raise_for_status()
        return response.json()


def get_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        return data.get("detail", "接口调用失败")
    except ValueError:
        return f"接口调用失败，状态码：{response.status_code}"


ROLE_LABELS = {
    "employee": "普通员工",
    "manager": "部门主管",
    "admin": "管理员",
}

STATUS_LABELS = {
    "pending": "待处理",
    "in_progress": "处理中",
    "resolved": "已解决",
    "rejected": "已拒绝",
    "closed": "已关闭",
}

PRIORITY_LABELS = {
    "low": "低",
    "medium": "中",
    "high": "高",
    "critical": "紧急",
}

TRACE_PANEL_CSS = """
<style>
.trace-shell {
    border: 1px solid rgba(125, 135, 155, 0.24);
    border-radius: 16px;
    padding: 14px 14px 12px;
    background:
        linear-gradient(145deg, rgba(248, 250, 255, 0.96),
                        rgba(242, 245, 250, 0.96));
    box-shadow: 0 10px 30px rgba(39, 52, 78, 0.08);
    margin-bottom: 12px;
}
.trace-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 9px;
}
.trace-title {
    color: #20283a;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.01em;
}
.trace-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #536078;
    font-size: 11px;
    font-weight: 600;
}
.trace-summary {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 10px;
    align-items: center;
    padding: 9px 10px;
    border: 1px solid rgba(111, 124, 148, 0.18);
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.82);
    margin-bottom: 8px;
}
.trace-id {
    color: #34405a;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 11px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.trace-summary-meta {
    color: #69758b;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 11px;
    white-space: nowrap;
}
.trace-tree {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.trace-row {
    display: grid;
    grid-template-columns: 16px minmax(0, 1fr) 82px 68px;
    gap: 6px;
    align-items: center;
    min-height: 25px;
    padding: 3px 6px;
    border-radius: 7px;
    color: #2c3548;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 12px;
}
.trace-row:hover {
    background: rgba(93, 111, 145, 0.07);
}
.trace-row.active {
    background: rgba(90, 111, 255, 0.08);
}
.trace-row.failed {
    background: rgba(218, 67, 82, 0.07);
}
.trace-state {
    width: 16px;
    height: 16px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
}
.trace-spinner {
    width: 11px;
    height: 11px;
    border: 2px solid rgba(91, 108, 184, 0.22);
    border-top-color: #5b6cb8;
    border-radius: 50%;
    animation: trace-spin 0.8s linear infinite;
}
@keyframes trace-spin {
    to { transform: rotate(360deg); }
}
.trace-main {
    min-width: 0;
    display: flex;
    align-items: center;
    white-space: nowrap;
}
.trace-prefix {
    color: #a3acbc;
    white-space: pre;
}
.trace-badge {
    display: inline-flex;
    align-items: center;
    height: 18px;
    padding: 0 6px;
    margin-right: 7px;
    border-radius: 5px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.trace-badge-http { color: #3e5d9b; background: #eaf1ff; }
.trace-badge-agent { color: #6a4b9c; background: #f1ebff; }
.trace-badge-node { color: #58657a; background: #edf0f4; }
.trace-badge-llm { color: #9a5a16; background: #fff1db; }
.trace-badge-tool { color: #23745a; background: #e7f7f0; }
.trace-name {
    overflow: hidden;
    text-overflow: ellipsis;
}
.trace-metric {
    color: #6c778c;
    font-size: 10px;
    text-align: right;
    white-space: nowrap;
}
.trace-token {
    color: #8b6732;
    font-size: 10px;
    text-align: right;
    white-space: nowrap;
}
.trace-error {
    margin: -1px 0 4px 49px;
    color: #b43f4c;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 10px;
    line-height: 1.45;
}
.trace-empty {
    padding: 24px 12px;
    text-align: center;
    color: #8791a3;
    font-size: 12px;
}
@media (prefers-color-scheme: dark) {
    .trace-shell {
        background: linear-gradient(145deg, #1d222b, #181c23);
        border-color: rgba(159, 172, 196, 0.18);
    }
    .trace-title, .trace-row { color: #dce2ed; }
    .trace-summary { background: rgba(33, 39, 49, 0.9); }
    .trace-id, .trace-summary-meta, .trace-metric {
        color: #aeb7c7;
    }
}
</style>
"""

CODEX_TRACE_CSS = """
<style>
.cx-panel {
    --cx-bg: #202124;
    --cx-bg-soft: #25262a;
    --cx-line: #3a3b40;
    --cx-text: #d8d9dd;
    --cx-muted: #858992;
    --cx-dim: #676b73;
    --cx-green: #62c98b;
    --cx-red: #ef6b73;
    --cx-blue: #79a8ff;
    background: var(--cx-bg);
    color: var(--cx-text);
    border: 1px solid #36373b;
    border-radius: 12px;
    overflow: hidden;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                 "Segoe UI", sans-serif;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.18);
}
.cx-panel details > summary {
    list-style: none;
    cursor: pointer;
    user-select: none;
}
.cx-panel details > summary::-webkit-details-marker {
    display: none;
}
.cx-worked {
    position: sticky;
    top: 0;
    z-index: 8;
    background: var(--cx-bg);
    border-bottom: 1px solid var(--cx-line);
}
.cx-worked > summary {
    display: grid;
    grid-template-columns: 18px auto minmax(0, 1fr);
    gap: 8px;
    align-items: center;
    min-height: 38px;
    padding: 8px 11px;
}
.cx-worked-title {
    color: #ececee;
    font-size: 14px;
    font-weight: 650;
    letter-spacing: -0.01em;
}
.cx-worked-meta {
    min-width: 0;
    color: var(--cx-muted);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 10px;
    text-align: right;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.cx-chevron {
    color: var(--cx-muted);
    font-size: 16px;
    line-height: 1;
    transition: transform 0.16s ease;
}
details[open] > summary .cx-chevron {
    transform: rotate(90deg);
}
.cx-tree-body {
    padding: 5px 7px 8px;
}
.cx-group {
    border: 1px solid transparent;
    border-radius: 8px;
}
.cx-group + .cx-group {
    margin-top: 3px;
}
.cx-group > summary {
    display: grid;
    grid-template-columns: 18px 18px minmax(0, 1fr) auto;
    gap: 7px;
    align-items: center;
    min-height: 30px;
    padding: 5px 7px;
    border-radius: 7px;
}
.cx-group > summary:hover {
    background: rgba(255, 255, 255, 0.035);
}
.cx-group-icon {
    color: #aeb2bb;
    font-size: 13px;
    line-height: 1;
}
.cx-group-title {
    color: #cfd1d6;
    font-size: 12px;
    font-weight: 600;
}
.cx-group-meta {
    color: var(--cx-dim);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 10px;
    white-space: nowrap;
}
.cx-group-body {
    margin: 1px 0 5px 15px;
    border-left: 1px solid var(--cx-line);
    padding-left: 5px;
}
.cx-row {
    display: grid;
    grid-template-columns: 17px minmax(0, 1fr) 57px;
    gap: 7px;
    align-items: start;
    min-height: 28px;
    padding: 4px 6px;
    border-radius: 6px;
    color: var(--cx-text);
}
.cx-row:hover {
    background: rgba(255, 255, 255, 0.04);
}
.cx-call {
    margin: 0;
}
.cx-call > summary {
    list-style: none;
    cursor: pointer;
}
.cx-call > summary::-webkit-details-marker {
    display: none;
}
.cx-row.cx-failed {
    background: rgba(239, 107, 115, 0.08);
}
.cx-status {
    width: 17px;
    height: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
}
.cx-spinner {
    width: 11px;
    height: 11px;
    border: 2px solid rgba(174, 180, 194, 0.28);
    border-top-color: #d6d9df;
    border-radius: 50%;
    animation: cx-spin 0.72s linear infinite;
}
@keyframes cx-spin {
    to { transform: rotate(360deg); }
}
.cx-row-main {
    min-width: 0;
}
.cx-row-title {
    display: flex;
    align-items: baseline;
    min-width: 0;
    white-space: nowrap;
    line-height: 1.45;
}
.cx-prefix {
    color: #5e626b;
    white-space: pre;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 11px;
}
.cx-name {
    color: #d4d6db;
    font-size: 11.5px;
    overflow: hidden;
    text-overflow: ellipsis;
}
.cx-type {
    flex: 0 0 auto;
    margin-right: 6px;
    padding: 0 4px;
    border-radius: 4px;
    color: #878c96;
    background: #2b2d32;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 8.5px;
    line-height: 15px;
}
.cx-type-llm { color: #d7b06d; }
.cx-type-tool { color: #70c89a; }
.cx-type-agent { color: #b7a1e8; }
.cx-expand {
    margin-left: auto;
    padding-left: 8px;
    color: #686d76;
    font-size: 10px;
}
.cx-call[open] .cx-expand {
    color: #b9bdc5;
}
.cx-detail {
    margin: 1px 7px 5px 24px;
    padding: 7px 8px;
    border-left: 1px solid #3a3b40;
    background: #1b1c1f;
    border-radius: 0 6px 6px 0;
}
.cx-detail-label {
    margin-bottom: 4px;
    color: #777c86;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.cx-detail pre {
    max-height: 220px;
    margin: 0;
    overflow: auto;
    color: #c6c9d0;
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 10px;
    line-height: 1.5;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}
.cx-note {
    margin-top: 1px;
    color: var(--cx-dim);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 9.5px;
    line-height: 1.4;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.cx-duration {
    color: var(--cx-muted);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 9.5px;
    line-height: 1.7;
    text-align: right;
    white-space: nowrap;
}
.cx-error {
    margin: 0 0 3px 24px;
    color: var(--cx-red);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 9.5px;
    line-height: 1.4;
}
.cx-empty {
    padding: 24px 12px;
    color: var(--cx-dim);
    text-align: center;
    font-size: 11px;
}
</style>
"""


TRACE_GROUP_MAP = {
    "Agent": ("Agent Nodes", "◇"),
    "Node": ("Agent Nodes", "◇"),
    "LLM": ("LLM Calls", "⌁"),
    "Tool": ("Tool Calls", "⌘"),
    "HTTP": ("HTTP", "▣"),
}


def reset_live_trace() -> None:
    st.session_state.live_trace_nodes = []
    st.session_state.live_trace_summary = {
        "trace_id": "等待 Trace…",
        "status": "running",
        "latency_ms": None,
        "token_usage": None,
    }
    st.session_state.trace_streaming = True


def upsert_trace_span(span: dict) -> None:
    nodes = st.session_state.live_trace_nodes
    for index, node in enumerate(nodes):
        if node.get("span_id") == span.get("span_id"):
            nodes[index] = {**node, **span}
            return
    nodes.append(span)


def apply_trace_event(event: dict) -> None:
    event_type = event.get("type")

    if event_type == "heartbeat":
        summary = dict(st.session_state.live_trace_summary)
        summary["latency_ms"] = event.get("latency_ms")
        if st.session_state.trace_streaming:
            summary["status"] = "running"
        st.session_state.live_trace_summary = summary
        return

    if event_type == "trace_started":
        trace = dict(event.get("trace") or {})
        trace["status"] = "running"
        st.session_state.live_trace_nodes = [trace]
        st.session_state.live_trace_summary = trace
        st.session_state.trace_streaming = True
        return

    if event_type in {"span_started", "span_finished"}:
        span = dict(event.get("span") or {})
        upsert_trace_span(span)
        if span.get("span_id"):
            st.session_state.last_trace_id = span.get("trace_id")
        return

    if event_type == "completed":
        trace = dict(event.get("trace") or {})
        upsert_trace_span(trace)
        st.session_state.live_trace_summary = trace
        st.session_state.last_trace_id = trace.get("trace_id")
        st.session_state.trace_streaming = False
        return

    if event_type == "failed":
        summary = dict(st.session_state.live_trace_summary)
        summary["status"] = "failed"
        summary["error"] = event.get("error", "执行失败")
        st.session_state.live_trace_summary = summary
        for node in st.session_state.live_trace_nodes:
            if (
                node.get("status") == "running"
                and not node.get("parent_span_id")
            ):
                node["status"] = "failed"
                node["error"] = summary["error"]
        st.session_state.trace_streaming = False


def format_trace_duration(value: float | None) -> str:
    if value is None or value < 10:
        return ""
    seconds = value / 1_000
    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60
    return f"{minutes:02d}m {remaining:05.2f}s"


def trace_span_depth(
    span: dict,
    spans_by_id: dict[str, dict],
) -> int:
    depth = 0
    parent_id = span.get("parent_span_id") or ""
    visited: set[str] = set()

    while parent_id and parent_id not in visited:
        visited.add(parent_id)
        parent = spans_by_id.get(parent_id)
        if parent is None:
            break
        depth += 1
        parent_id = parent.get("parent_span_id") or ""

    return depth


def trace_prefix(depth: int) -> str:
    if depth <= 0:
        return ""
    return "│  " * max(0, depth - 1) + "├─ "


def trace_display_name(span: dict) -> str:
    name = str(span.get("name", ""))
    if name.startswith("agent.node."):
        return str(span.get("node_name") or name.removeprefix("agent.node."))
    if name.startswith("tool."):
        return str(span.get("tool_name") or name.removeprefix("tool."))
    return name


def trace_badge(span_type: str) -> str:
    normalized = span_type.lower()
    if normalized not in {"http", "agent", "node", "llm", "tool"}:
        normalized = "node"
    return (
        f'<span class="trace-badge trace-badge-{normalized}">'
        f"{html.escape(span_type)}</span>"
    )


def format_worked_time(value: float | None) -> str:
    total_seconds = max(0, int((value or 0) / 1_000))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}分{seconds}秒"


def format_codex_duration(value: float | None) -> str:
    if value is None or value < 10:
        return ""
    seconds = value / 1_000
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    return f"{minutes}m {seconds - minutes * 60:.1f}s"


def group_relative_depth(
    node: dict,
    spans_by_id: dict[str, dict],
    group_span_ids: set[str],
) -> int:
    depth = 0
    parent_id = str(node.get("parent_span_id") or "")
    visited: set[str] = set()

    while parent_id and parent_id not in visited:
        visited.add(parent_id)
        parent = spans_by_id.get(parent_id)
        if parent is None:
            break
        if parent_id in group_span_ids:
            depth += 1
        parent_id = str(parent.get("parent_span_id") or "")

    return depth


def trace_node_note(node: dict) -> str:
    token_usage = node.get("token_usage")
    if isinstance(token_usage, dict) and token_usage.get("total"):
        return f"{int(token_usage['total']):,} tokens"

    if node.get("status") == "failed" and node.get("error"):
        return str(node["error"])

    if node.get("type") != "Tool":
        return ""

    try:
        payload = json.loads(str(node.get("input") or "{}"))
    except (TypeError, ValueError):
        return ""

    arguments = payload.get("raw_arguments") or payload.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return str(arguments)[:64]

    if not isinstance(arguments, dict):
        return ""

    pairs = [
        f"{key}={value!r}"
        for key, value in arguments.items()
        if value is not None
    ]
    summary = ", ".join(pairs)
    return summary[:72] + ("…" if len(summary) > 72 else "")


def trace_tool_detail(node: dict) -> str:
    sections: list[str] = []

    try:
        payload = json.loads(str(node.get("input") or "{}"))
    except (TypeError, ValueError):
        payload = {}

    arguments = payload.get("raw_arguments") or payload.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass

    if arguments not in (None, "", {}, []):
        sections.append(
            "ARGUMENTS\n"
            + (
                json.dumps(
                    arguments,
                    ensure_ascii=False,
                    indent=2,
                )
                if not isinstance(arguments, str)
                else arguments
            )
        )

    output = node.get("output")
    if output:
        try:
            parsed_output = json.loads(str(output))
            output_text = json.dumps(
                parsed_output,
                ensure_ascii=False,
                indent=2,
            )
        except (TypeError, ValueError):
            output_text = str(output)
        sections.append("RESULT\n" + output_text)

    if node.get("error"):
        sections.append("ERROR\n" + str(node["error"]))

    return "\n\n".join(sections)


def render_trace_group(
    title: str,
    icon: str,
    group_nodes: list[dict],
    spans_by_id: dict[str, dict],
) -> str:
    group_span_ids = {
        str(node.get("span_id"))
        for node in group_nodes
        if node.get("span_id")
    }
    rows: list[str] = []

    for node in group_nodes:
        status = str(node.get("status") or "running")
        is_failed = status == "failed"
        depth = group_relative_depth(node, spans_by_id, group_span_ids)
        prefix = "│  " * max(0, depth - 1) + ("├─ " if depth else "")
        name = trace_display_name(node)
        duration = format_codex_duration(node.get("latency_ms"))
        note = trace_node_note(node)
        detail = (
            trace_tool_detail(node)
            if node.get("type") == "Tool"
            else ""
        )

        if status == "running":
            status_html = '<span class="cx-spinner"></span>'
        elif is_failed:
            status_html = "❌"
        else:
            status_html = "✅"

        row_class = "cx-row cx-failed" if is_failed else "cx-row"
        row_html = (
            f'<div class="{row_class}">'
            f'<div class="cx-status">{status_html}</div>'
            f'<div class="cx-row-main">'
            f'<div class="cx-row-title">'
            f'<span class="cx-prefix">{html.escape(prefix)}</span>'
            f'<span class="cx-name">{html.escape(name)}</span>'
            + (
                '<span class="cx-expand">›</span>'
                if detail
                else ""
            )
            +
            f"</div>"
            + (
                f'<div class="cx-note">{html.escape(note)}</div>'
                if note
                else ""
            )
            + f"</div>"
            f'<div class="cx-duration">{duration}</div>'
            f"</div>"
        )

        if detail:
            sections = detail.split("\n\n")
            detail_html = "".join(
                '<div class="cx-detail-label">'
                + html.escape(section.splitlines()[0])
                + "</div><pre>"
                + html.escape(
                    "\n".join(section.splitlines()[1:]).strip()
                )
                + "</pre>"
                for section in sections
                if section.strip()
            )
            rows.append(
                '<details class="cx-call">'
                f"<summary>{row_html}</summary>"
                f'<div class="cx-detail">{detail_html}</div>'
                "</details>"
            )
        else:
            rows.append(row_html)

        if is_failed and node.get("error") and node.get("error") != note:
            rows.append(
                f'<div class="cx-error">'
                f"{html.escape(str(node['error']))}"
                f"</div>"
            )

    return (
        '<details class="cx-group" open>'
        "<summary>"
        '<span class="cx-chevron">›</span>'
        f'<span class="cx-group-icon">{html.escape(icon)}</span>'
        f'<span class="cx-group-title">{html.escape(title)}</span>'
        f'<span class="cx-group-meta">{len(group_nodes)} items</span>'
        "</summary>"
        f'<div class="cx-group-body">{"".join(rows)}</div>'
        "</details>"
    )


def render_trace_timeline(
    nodes: list[dict],
    spans_by_id: dict[str, dict],
) -> str:
    visible_nodes = [
        node for node in nodes if node.get("type") != "HTTP"
    ]
    if not visible_nodes:
        return ""

    base_depth = min(
        trace_span_depth(node, spans_by_id)
        for node in visible_nodes
    )
    rows: list[str] = []

    for node in visible_nodes:
        status = str(node.get("status") or "running")
        is_failed = status == "failed"
        depth = max(
            0,
            trace_span_depth(node, spans_by_id) - base_depth,
        )
        prefix = "│  " * max(0, depth - 1) + ("├─ " if depth else "")
        name = trace_display_name(node)
        duration = format_codex_duration(node.get("latency_ms"))
        note = trace_node_note(node)
        span_type = str(node.get("type") or "Node")
        detail = (
            trace_tool_detail(node)
            if span_type == "Tool"
            else ""
        )

        if status == "running":
            status_html = '<span class="cx-spinner"></span>'
        elif is_failed:
            status_html = "❌"
        else:
            status_html = "✅"

        row_class = "cx-row cx-failed" if is_failed else "cx-row"
        row_html = (
            f'<div class="{row_class}">'
            f'<div class="cx-status">{status_html}</div>'
            f'<div class="cx-row-main">'
            f'<div class="cx-row-title">'
            f'<span class="cx-prefix">{html.escape(prefix)}</span>'
            f'<span class="cx-type cx-type-{span_type.lower()}">'
            f"{html.escape(span_type)}</span>"
            f'<span class="cx-name">{html.escape(name)}</span>'
            + (
                '<span class="cx-expand">›</span>'
                if detail
                else ""
            )
            + "</div>"
            + (
                f'<div class="cx-note">{html.escape(note)}</div>'
                if note
                else ""
            )
            + "</div>"
            f'<div class="cx-duration">{duration}</div>'
            "</div>"
        )

        if detail:
            sections = detail.split("\n\n")
            detail_html = "".join(
                '<div class="cx-detail-label">'
                + html.escape(section.splitlines()[0])
                + "</div><pre>"
                + html.escape(
                    "\n".join(section.splitlines()[1:]).strip()
                )
                + "</pre>"
                for section in sections
                if section.strip()
            )
            rows.append(
                '<details class="cx-call">'
                f"<summary>{row_html}</summary>"
                f'<div class="cx-detail">{detail_html}</div>'
                "</details>"
            )
        else:
            rows.append(row_html)

        if is_failed and node.get("error") and node.get("error") != note:
            rows.append(
                f'<div class="cx-error">'
                f"{html.escape(str(node['error']))}"
                f"</div>"
            )

    return "".join(rows)


def render_live_trace(
    placeholder,
    *,
    compact: bool = False,
    nodes: list[dict] | None = None,
    summary: dict | None = None,
    streaming: bool | None = None,
) -> None:
    nodes = (
        st.session_state.live_trace_nodes
        if nodes is None
        else nodes
    )
    summary = (
        st.session_state.live_trace_summary
        if summary is None
        else summary
    )
    streaming = (
        st.session_state.trace_streaming
        if streaming is None
        else streaming
    )
    status = str(summary.get("status") or "idle")
    latency_ms = summary.get("latency_ms")
    trace_id = str(summary.get("trace_id") or "等待 Trace")
    total_tokens = (
        (summary.get("token_usage") or {}).get("total")
        if isinstance(summary.get("token_usage"), dict)
        else None
    )

    if streaming:
        worked_status = '<span class="cx-spinner"></span>'
    elif status == "failed":
        worked_status = "❌"
    elif nodes:
        worked_status = "✅"
    else:
        worked_status = "◌"

    meta_parts = [trace_id]
    if total_tokens:
        meta_parts.append(f"{int(total_tokens):,} tokens")
    summary_meta = " · ".join(meta_parts)

    spans_by_id = {
        str(node.get("span_id")): node
        for node in nodes
        if node.get("span_id")
    }
    timeline_html = render_trace_timeline(nodes, spans_by_id)
    if not timeline_html:
        timeline_html = (
            '<div class="cx-empty">'
            "等待 Agent 开始调用…"
            "</div>"
        )

    viewport_height = "220px" if compact else "470px"
    placeholder.html(
        CODEX_TRACE_CSS
        + f"""
        <div class="cx-panel">
          <details class="cx-worked" open>
            <summary>
              <span class="cx-chevron">›</span>
              <span class="cx-worked-title">
                {worked_status}&nbsp; Worked for
                {format_worked_time(latency_ms)}
              </span>
              <span class="cx-worked-meta">
                {html.escape(summary_meta)}
              </span>
            </summary>
            <div class="cx-tree-body" style="max-height:{viewport_height};
                 overflow-y:auto; overscroll-behavior:contain;">
              {timeline_html}
            </div>
          </details>
        </div>
        """
    )


def render_message_result(message: dict, message_index: int) -> None:
    result = message.get("result")
    if not result:
        return

    trace_nodes = message.get("trace_nodes") or []
    if trace_nodes:
        st.markdown("##### 执行过程")
        trace_placeholder = st.empty()
        render_live_trace(
            trace_placeholder,
            compact=True,
            nodes=trace_nodes,
            summary=message.get("trace_summary") or {},
            streaming=False,
        )

    ticket = result.get("ticket")
    if ticket:
        st.markdown("##### 工单结果")
        with st.container(border=True):
            st.code(ticket["ticket_no"], language=None)
            st.markdown(f"**{ticket['title']}**")
            st.caption(
                f"{ticket['employee_name']} · {ticket['department']} · "
                f"{STATUS_LABELS.get(ticket['status'], ticket['status'])}"
            )
            st.caption(
                "优先级："
                f"{PRIORITY_LABELS.get(ticket['priority'], ticket['priority'])}"
            )
            st.write(ticket["description"])

    task = message.get("task") or {}
    task_plan = result.get("task_plan") or {}
    objective = task.get("objective") or task_plan.get("objective") or ""
    report = (
        task.get("report_markdown")
        or result.get("report_markdown")
    )
    report_requested = any(
        term in objective.lower()
        for term in ("报告", "导出", "文档", "markdown")
    )
    if report and report_requested:
        st.download_button(
            "下载 Markdown 报告",
            data=report,
            file_name=(
                f"IT故障分析报告-"
                f"{task.get('task_id', message_index)}.md"
            ),
            mime="text/markdown",
            key=f"report-{message_index}",
        )

    sources = result.get("sources") or []
    if sources:
        with st.expander(f"知识来源 · {len(sources)}"):
            for source in sources:
                st.markdown(
                    f"**{source['title']}** · v{source['version']}"
                )
                st.caption(
                    f"{source['section_path']} · "
                    f"相似度 {source['similarity']:.4f}"
                )

    if result.get("termination_reason"):
        st.warning(f"Agent 已停止：{result['termination_reason']}")


st.title("🛠️ 企业智能服务台")
st.caption("通过自然语言查询制度、员工、创建工单和查询工单状态")


try:
    employees = load_employees()
    employee_error = None
except httpx.HTTPError as exc:
    employees = []
    employee_error = str(exc)
except Exception:
    employees = []
    employee_error = "无法加载员工列表"


left_column, center_column = st.columns(
    [0.78, 4.22],
    gap="large",
)

with left_column:
    st.subheader("员工身份")

    selected_employee = None

    if employee_error:
        st.error(f"无法连接 FastAPI：{employee_error}\n\n请先启动后端服务。")
    elif not employees:
        st.warning("数据库中没有员工数据。")
    else:
        employee_labels = {
            (
                f"{employee['name']}｜"
                f"{employee['department']}｜"
                f"{ROLE_LABELS.get(employee['role'], employee['role'])}"
            ): employee
            for employee in employees
        }

        selected_label = st.selectbox(
            "当前员工",
            options=list(employee_labels),
            key="selected_employee_label",
        )
        selected_employee = employee_labels[selected_label]

        st.write(f"**员工编号：** {selected_employee['employee_id']}")
        st.write(f"**姓名：** {selected_employee['name']}")
        st.write(f"**部门：** {selected_employee['department']}")
        st.write(
            f"**角色：** "
            f"{ROLE_LABELS.get(selected_employee['role'], selected_employee['role'])}"
        )

    st.divider()

    if st.button("清空会话", type="secondary"):
        st.session_state.messages = []
        st.session_state.last_ticket = None
        st.session_state.last_tool_trace = []
        st.session_state.last_sources = []
        st.session_state.session_id = None
        st.session_state.last_termination_reason = None
        st.session_state.last_task = None
        st.session_state.task_restore_error = None
        st.session_state.last_trace_id = None
        st.session_state.live_trace_nodes = []
        st.session_state.live_trace_summary = {}
        st.session_state.trace_streaming = False
        st.query_params.clear()
        st.rerun()

    st.caption("前端只调用 FastAPI，不直接访问 PostgreSQL。")

    restore_task_id = st.query_params.get("task_id")

    if restore_task_id and selected_employee and st.session_state.last_task is None:
        try:
            st.session_state.last_task = load_task(
                restore_task_id,
                selected_employee["employee_id"],
            )
        except Exception:
            st.session_state.task_restore_error = (
                "无法恢复该任务，可能任务不属于当前员工或已被删除。"
            )

    if st.session_state.task_restore_error:
        st.warning(st.session_state.task_restore_error)


with center_column:
    st.subheader("智能服务台")

    chat_container = st.container(height=720)

    with chat_container:
        if not st.session_state.messages:
            st.info(
                "可以尝试：\n\n"
                "- VPN 动态验证码失败应该怎么排查？\n"
                "- 离职后多久冻结账号？\n"
                "- 查询张三的部门和角色\n"
                "- 给张三创建高优先级数据库连接故障工单\n"
                "- 查询工单 TKT-202611-001"
            )

        for message_index, message in enumerate(
            st.session_state.messages
        ):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_message_result(message, message_index)

        live_turn_placeholder = st.empty()

    prompt = st.chat_input("请输入你的服务台需求")

    if prompt:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        if selected_employee is None:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "请先启动后端并选择员工身份。",
                }
            )
            st.rerun()

        with live_turn_placeholder.container():
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                st.caption("正在执行任务…")
                trace_panel_placeholder = st.empty()

        result = None
        error_message = None
        reset_live_trace()
        render_live_trace(trace_panel_placeholder, compact=True)

        try:
            with st.spinner("Agent 正在执行，调用路径会实时显示在右侧…"):
                for event in stream_chat_message(
                    prompt,
                    selected_employee,
                    st.session_state.session_id,
                ):
                    apply_trace_event(event)
                    render_live_trace(
                        trace_panel_placeholder,
                        compact=True,
                    )

                    if event.get("type") == "completed":
                        result = event.get("response")
                    elif event.get("type") == "failed":
                        error_message = event.get(
                            "error",
                            "Agent 执行失败",
                        )
                        break
        except httpx.TimeoutException:
            error_message = "Agent 请求超时，请稍后重试。"
        except httpx.HTTPStatusError as exc:
            error_message = get_error_detail(exc.response)
        except httpx.HTTPError:
            error_message = "无法连接 FastAPI，请检查后端是否已经启动。"
        except Exception:
            error_message = "前端处理请求时发生未知错误。"

        if result is None and not error_message:
            error_message = "流式连接提前结束，请重试。"

        if error_message and not result:
            summary = dict(st.session_state.live_trace_summary)
            summary["status"] = "failed"
            summary["error"] = error_message
            st.session_state.live_trace_summary = summary
            st.session_state.trace_streaming = False
            render_live_trace(trace_panel_placeholder, compact=True)

        if error_message:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"处理失败：{error_message}",
                }
            )
        else:
            assistant_message = {
                "role": "assistant",
                "content": result["reply"],
                "result": result,
            }

            st.session_state.last_ticket = result.get("ticket")
            st.session_state.last_tool_trace = result.get(
                "tool_trace",
                [],
            )
            st.session_state.last_sources = result.get(
                "sources",
                [],
            )
            st.session_state.session_id = result.get("session_id")
            st.session_state.last_termination_reason = result.get(
                "termination_reason"
            )
            st.session_state.last_trace_id = result.get("trace_id")
            assistant_message["trace_nodes"] = deepcopy(
                st.session_state.live_trace_nodes
            )
            assistant_message["trace_summary"] = deepcopy(
                st.session_state.live_trace_summary
            )

            task_id = result.get("task_id")
            if task_id:
                st.query_params["task_id"] = task_id
                try:
                    st.session_state.last_task = load_task(
                        task_id,
                        selected_employee["employee_id"],
                    )
                    assistant_message["task"] = st.session_state.last_task
                except Exception:
                    st.session_state.task_restore_error = (
                        "任务已创建，但暂时无法加载执行计划。"
                    )

            st.session_state.messages.append(assistant_message)

        st.rerun()
