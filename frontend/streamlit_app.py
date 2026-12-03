from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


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


@st.cache_data(ttl=60)
def load_employees() -> list[dict]:
    with httpx.Client(timeout=10) as client:
        response = client.get(f"{API_BASE_URL}/api/employees")
        response.raise_for_status()
        return response.json()


def send_chat_message(
    message: str,
    employee: dict,
    session_id: str | None,
) -> dict:
    agent_message = (
        f"当前登录员工：{employee['name']}，"
        f"员工编号：{employee['employee_id']}，"
        f"部门：{employee['department']}。\n"
        f"用户请求：{message}"
    )

    payload = {"message": agent_message}

    if session_id:
        payload["session_id"] = session_id

    payload["actor_employee_id"] = employee["employee_id"]

    with httpx.Client(timeout=120) as client:
        response = client.post(
            f"{API_BASE_URL}/api/chat",
            json=payload,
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


left_column, center_column, right_column = st.columns(
    [1.0, 2.2, 1.4],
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
        st.rerun()

    st.caption("前端只调用 FastAPI，不直接访问 PostgreSQL。")


with center_column:
    st.subheader("智能服务台")

    chat_container = st.container(height=470)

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

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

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

        with st.spinner("Agent 正在处理..."):
            try:
                result = send_chat_message(
                    prompt,
                    selected_employee,
                    st.session_state.session_id,
                )
            except httpx.TimeoutException:
                error_message = "Agent 请求超时，请稍后重试。"
            except httpx.HTTPStatusError as exc:
                error_message = get_error_detail(exc.response)
            except httpx.HTTPError:
                error_message = "无法连接 FastAPI，请检查后端是否已经启动。"
            except Exception:
                error_message = "前端处理请求时发生未知错误。"
            else:
                error_message = None

        if error_message:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"处理失败：{error_message}",
                }
            )
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["reply"],
                }
            )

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

        st.rerun()


with right_column:
    st.subheader("工单结果")

    ticket = st.session_state.last_ticket

    if ticket is None:
        st.info("创建或查询工单后，真实工单编号、优先级和状态会显示在这里。")
    else:
        st.code(ticket["ticket_no"], language=None)
        st.write(f"**标题：** {ticket['title']}")
        st.write(f"**提交员工：** {ticket['employee_name']}")
        st.write(f"**部门：** {ticket['department']}")
        st.write(
            f"**优先级：** "
            f"{PRIORITY_LABELS.get(ticket['priority'], ticket['priority'])}"
        )
        st.write(f"**状态：** {STATUS_LABELS.get(ticket['status'], ticket['status'])}")
        st.write(f"**描述：** {ticket['description']}")

    st.divider()
    if st.session_state.last_termination_reason:
        st.warning(
            "Agent 保护机制已触发："
            f"{st.session_state.last_termination_reason}"
        )

    st.subheader("知识来源")

    sources = st.session_state.last_sources

    if not sources:
        st.caption("本次回答未命中知识库文档")
    else:
        for source in sources:
            st.markdown(
                f"**{source['title']}** · v{source['version']}"
            )
            st.caption(
                f"{source['section_path']} · "
                f"相似度 {source['similarity']:.4f}"
            )

    st.divider()
    st.subheader("工具执行状态")

    if not st.session_state.last_tool_trace:
        st.caption("尚未执行工具")
    else:
        for trace_item in st.session_state.last_tool_trace:
            tool_name = trace_item["tool_name"]
            result = trace_item.get("result", {})

            if result.get("success"):
                st.success(f"已执行：{tool_name}")
            else:
                st.error(f"{tool_name} 执行失败：{result.get('message', '未知错误')}")
