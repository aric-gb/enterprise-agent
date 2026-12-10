import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_trace_panel_renders_dynamic_groups_and_expandable_tool() -> None:
    tool_input = json.dumps(
        {
            "raw_arguments": json.dumps(
                {
                    "days": 30,
                    "employee_ids": [1, 2, 3, 4],
                    "sort_by": "created_at",
                    "sort_order": "desc",
                }
            ),
            "actor_employee_id": 1,
        },
        ensure_ascii=False,
    )
    app = AppTest.from_file(
        Path(__file__).parents[1] / "frontend/streamlit_app.py",
        default_timeout=20,
    )
    trace_nodes = [
        {
            "span_id": "root",
            "parent_span_id": "",
            "name": "POST /api/chat",
            "type": "HTTP",
            "status": "success",
            "latency_ms": 1_500,
            "token_usage": {"total": 120},
        },
        {
            "span_id": "agent",
            "parent_span_id": "root",
            "name": "agent.chat",
            "type": "Agent",
            "status": "success",
            "latency_ms": 1_300,
        },
        {
            "span_id": "llm",
            "parent_span_id": "agent",
            "name": "llm.chat.completion",
            "type": "LLM",
            "status": "success",
            "latency_ms": 900,
            "token_usage": {"total": 120},
        },
        {
            "span_id": "tool",
            "parent_span_id": "agent",
            "name": "tool.list_tickets",
            "type": "Tool",
            "tool_name": "list_tickets",
            "status": "success",
            "latency_ms": 20,
            "input": tool_input,
            "output": '{"ticket_count": 4}',
        },
    ]
    trace_summary = {
        "trace_id": "test-trace",
        "status": "success",
        "latency_ms": 1_500,
        "token_usage": {"total": 120},
    }
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "任务已完成。",
            "result": {
                "sources": [],
                "tool_trace": [],
            },
            "trace_nodes": trace_nodes,
            "trace_summary": trace_summary,
        }
    ]

    app = app.run()
    assert not app.exception

    rendered = "\n".join(
        str(getattr(element, "value", ""))
        for element in app.get("html")
    )
    assert "Worked for" in rendered
    assert "0\u52061\u79d2" in rendered
    ordered_names = (
        "agent.chat",
        "llm.chat.completion",
        "list_tickets",
    )
    assert [
        rendered.index(name) for name in ordered_names
    ] == sorted(rendered.index(name) for name in ordered_names)
    assert "cx-type-agent" in rendered
    assert "cx-type-llm" in rendered
    assert "cx-type-tool" in rendered
    assert '<details class="cx-call">' in rendered
    assert "sort_order" in rendered
    assert "desc" in rendered


def test_assistant_results_render_inside_chat_messages() -> None:
    app = AppTest.from_file(
        Path(__file__).parents[1] / "frontend/streamlit_app.py",
        default_timeout=20,
    )
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "任务和工单均已生成。",
            "result": {
                "ticket": {
                    "ticket_no": "TKT-202612-001",
                    "title": "数据库连接故障",
                    "employee_name": "张三",
                    "department": "研发部",
                    "priority": "high",
                    "status": "pending",
                    "description": "测试工单",
                },
                "task_plan": {
                    "steps": [
                        {
                            "step_id": "S1",
                            "description": "查询工单",
                            "tool_name": "list_tickets",
                        }
                    ]
                },
                "report_markdown": "# IT 故障分析报告\n内容",
                "sources": [],
                "tool_trace": [],
                "termination_reason": None,
            },
        }
    ]

    app = app.run()
    assert not app.exception
    body = "\n".join(item.value for item in app.markdown)
    assert "工单结果" in body
    assert "任务和工单均已生成。" in body
