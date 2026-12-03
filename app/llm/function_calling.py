from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from sqlalchemy.orm import Session

from app.llm.client import LLMClient, LLMServiceError
from app.tools.registry import (
    TOOL_SCHEMAS,
    ToolExecutionError,
    execute_tool,
)


@dataclass(frozen=True)
class FunctionCallingResult:
    final_reply: str
    messages: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]


def _assistant_message_to_dict(message) -> dict[str, Any]:
    result: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }

    tool_calls = message.tool_calls or []

    if tool_calls:
        result["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in tool_calls
        ]

    return result


def run_function_calling(
    client: LLMClient,
    db: Session,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_rounds: int = 5,
) -> FunctionCallingResult:
    if max_rounds <= 0:
        raise ValueError("max_rounds 必须大于 0")

    working_messages = [dict(message) for message in messages]
    tool_trace: list[dict[str, Any]] = []

    for _ in range(max_rounds):
        response = client.complete(
            working_messages,
            tools=TOOL_SCHEMAS,
        )
        message = response.choices[0].message
        working_messages.append(_assistant_message_to_dict(message))

        tool_calls = message.tool_calls or []

        if not tool_calls:
            return FunctionCallingResult(
                final_reply=message.content or "",
                messages=working_messages,
                tool_trace=tool_trace,
            )

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments

            try:
                tool_result = execute_tool(
                    db,
                    tool_name,
                    raw_arguments,
                )
            except ToolExecutionError as exc:
                tool_result = {
                    "success": False,
                    "error": exc.code,
                    "message": str(exc),
                }

            tool_trace.append(
                {
                    "tool_name": tool_name,
                    "arguments": raw_arguments,
                    "result": tool_result,
                }
            )

            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                    ),
                }
            )

    raise LLMServiceError(f"模型工具调用超过最大轮次 {max_rounds}")
