from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")

INK = "#172033"
MUTED = "#5B6577"
CANVAS = "#F5F7FB"
WHITE = "#FFFFFF"
BLUE = "#3B6FF5"
GREEN = "#1F9D72"
PURPLE = "#7157D9"
ORANGE = "#D9822B"
RED = "#D94B5B"
TEAL = "#168AAD"
SLATE = "#6B7280"


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(
        str(FONT_BOLD if bold else FONT_REGULAR),
        size=size,
    )


class Diagram:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.image = Image.new("RGB", (width, height), CANVAS)
        self.draw = ImageDraw.Draw(self.image)
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def f(self, size: int, *, bold: bool = False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = font(size, bold=bold)
        return self._fonts[key]

    def text(
        self,
        xy: tuple[int, int],
        value: str,
        *,
        size: int,
        color: str = INK,
        bold: bool = False,
        anchor: str = "la",
    ) -> None:
        self.draw.multiline_text(
            xy,
            value,
            font=self.f(size, bold=bold),
            fill=color,
            spacing=8,
            anchor=anchor,
        )

    def header(self, title: str, subtitle: str) -> None:
        self.text(
            (70, 38),
            title,
            size=48,
            bold=True,
        )
        self.text(
            (72, 100),
            subtitle,
            size=22,
            color=MUTED,
        )
        self.draw.line(
            [(70, 142), (self.width - 70, 142)],
            fill="#D9E0EB",
            width=2,
        )

    def group(
        self,
        xywh: tuple[int, int, int, int],
        title: str,
        *,
        accent: str,
        fill: str,
    ) -> None:
        x, y, w, h = xywh
        rect = (x, y, x + w, y + h)
        self.draw.rounded_rectangle(
            rect,
            radius=24,
            fill=fill,
            outline=accent,
            width=2,
        )
        self.draw.rounded_rectangle(
            (x, y, x + 12, y + h),
            radius=6,
            fill=accent,
        )
        self.text(
            (x + 28, y + 18),
            title,
            size=27,
            bold=True,
            color=accent,
        )

    def box(
        self,
        xywh: tuple[int, int, int, int],
        title: str,
        lines: Iterable[str] = (),
        *,
        accent: str = BLUE,
        title_size: int = 25,
        body_size: int = 19,
        align: str = "center",
    ) -> None:
        x, y, w, h = xywh
        if x < 0 or y < 0 or x + w > self.width or y + h > self.height:
            raise ValueError(f"box outside canvas: {xywh}")
        title_font = self.f(title_size, bold=True)
        body_font = self.f(body_size)
        title_width = self.draw.textlength(title, font=title_font)
        if title_width > w - 32:
            raise ValueError(
                f"box title too wide ({title_width:.0f}px > {w - 32}px): {title}"
            )
        self.draw.rounded_rectangle(
            (x + 4, y + 6, x + w + 4, y + h + 6),
            radius=18,
            fill="#DFE5EF",
        )
        self.draw.rounded_rectangle(
            (x, y, x + w, y + h),
            radius=18,
            fill=WHITE,
            outline=accent,
            width=2,
        )
        self.draw.rounded_rectangle(
            (x, y, x + w, y + 8),
            radius=6,
            fill=accent,
        )
        cx = x + w // 2
        if align == "center":
            self.text(
                (cx, y + 22),
                title,
                size=title_size,
                bold=True,
                anchor="ma",
            )
            body_y = y + 22 + self.f(title_size, bold=True).getbbox(
                title
            )[3] + 10
            for line in lines:
                if self.draw.textlength(line, font=body_font) > w - 32:
                    raise ValueError(f"box body too wide: {line}")
                self.text(
                    (cx, body_y),
                    line,
                    size=body_size,
                    color=MUTED,
                    anchor="ma",
                )
                body_y += self.f(body_size).getbbox(line)[3] + 2
            if body_y > y + h - 6:
                raise ValueError(f"box body too tall: {title}")
        else:
            self.text(
                (x + 24, y + 22),
                title,
                size=title_size,
                bold=True,
            )
            body_y = y + 22 + self.f(title_size, bold=True).getbbox(
                title
            )[3] + 10
            for line in lines:
                if self.draw.textlength(line, font=body_font) > w - 48:
                    raise ValueError(f"box body too wide: {line}")
                self.text(
                    (x + 24, body_y),
                    line,
                    size=body_size,
                    color=MUTED,
                )
                body_y += self.f(body_size).getbbox(line)[3] + 2
            if body_y > y + h - 6:
                raise ValueError(f"box body too tall: {title}")

    def badge(
        self,
        xy: tuple[int, int],
        text_value: str,
        *,
        accent: str,
        size: int = 17,
    ) -> None:
        x, y = xy
        pad_x = 14
        pad_y = 8
        box = self.draw.textbbox(
            (0, 0),
            text_value,
            font=self.f(size, bold=True),
        )
        w = box[2] - box[0] + 2 * pad_x
        h = box[3] - box[1] + 2 * pad_y
        self.draw.rounded_rectangle(
            (x, y, x + w, y + h),
            radius=h // 2,
            fill="#FFFFFF",
            outline=accent,
            width=2,
        )
        self.text(
            (x + pad_x, y + pad_y - 1),
            text_value,
            size=size,
            color=accent,
            bold=True,
        )

    def arrow(
        self,
        points: list[tuple[int, int]],
        *,
        color: str = SLATE,
        width: int = 4,
        dashed: bool = False,
        label: str | None = None,
        label_offset: tuple[int, int] = (0, -30),
    ) -> None:
        if len(points) < 2:
            return

        if dashed:
            for start, end in zip(points, points[1:]):
                self._dashed_segment(start, end, color=color, width=width)
        else:
            self.draw.line(
                points,
                fill=color,
                width=width,
                joint="curve",
            )

        start = points[-2]
        end = points[-1]
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        arrow_size = 17
        left = (
            end[0] - arrow_size * math.cos(angle - math.pi / 6),
            end[1] - arrow_size * math.sin(angle - math.pi / 6),
        )
        right = (
            end[0] - arrow_size * math.cos(angle + math.pi / 6),
            end[1] - arrow_size * math.sin(angle + math.pi / 6),
        )
        self.draw.polygon([end, left, right], fill=color)

        if label:
            lx = (points[0][0] + points[-1][0]) // 2 + label_offset[0]
            ly = (points[0][1] + points[-1][1]) // 2 + label_offset[1]
            text_box = self.draw.textbbox(
                (0, 0),
                label,
                font=self.f(16, bold=True),
            )
            tw = text_box[2] - text_box[0]
            th = text_box[3] - text_box[1]
            self.draw.rounded_rectangle(
                (lx - tw // 2 - 9, ly - th // 2 - 5, lx + tw // 2 + 9, ly + th // 2 + 7),
                radius=8,
                fill=CANVAS,
            )
            self.text(
                (lx, ly - th // 2),
                label,
                size=16,
                bold=True,
                color=color,
                anchor="ma",
            )

    def _dashed_segment(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        color: str,
        width: int,
        dash: int = 16,
        gap: int = 10,
    ) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = math.hypot(dx, dy)
        if distance == 0:
            return
        ux = dx / distance
        uy = dy / distance
        offset = 0.0
        while offset < distance:
            segment_end = min(distance, offset + dash)
            p1 = (start[0] + ux * offset, start[1] + uy * offset)
            p2 = (
                start[0] + ux * segment_end,
                start[1] + uy * segment_end,
            )
            self.draw.line([p1, p2], fill=color, width=width)
            offset += dash + gap

    def legend(self, y: int) -> None:
        self.text((70, y), "图例", size=20, bold=True)
        self.draw.line([(140, y + 14), (230, y + 14)], fill=SLATE, width=4)
        self.draw.polygon(
            [(230, y + 14), (214, y + 5), (214, y + 23)],
            fill=SLATE,
        )
        self.text((245, y + 1), "主调用流", size=17, color=MUTED)
        self._dashed_segment(
            (370, y + 14),
            (460, y + 14),
            color=TEAL,
            width=4,
        )
        self.text((475, y + 1), "观测 / 数据支撑", size=17, color=MUTED)
        self.text(
            (700, y + 1),
            "颜色仅用于区分层次，不表示优先级",
            size=17,
            color=MUTED,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path, "PNG", optimize=True)


def render_architecture() -> None:
    d = Diagram(2600, 1640)
    d.header(
        "企业 IT 服务台 Agent — 系统框架图",
        "分层架构：身份安全、Agent 编排、混合 RAG、业务工具、数据持久化与可观测性",
    )

    d.group(
        (40, 160, 2520, 210),
        "01  外部参与者与依赖",
        accent=BLUE,
        fill="#EDF3FF",
    )
    d.box(
        (80, 218, 390, 128),
        "员工 / 浏览器",
        ("自然语言问答、任务与工单",),
        accent=BLUE,
    )
    d.box(
        (515, 218, 440, 128),
        "企业 SSO / OIDC",
        ("Keycloak · Entra ID · 企业统一身份",),
        accent=GREEN,
    )
    d.box(
        (1000, 218, 455, 128),
        "LLM 服务",
        ("OpenAI-compatible Chat API",),
        accent=PURPLE,
    )
    d.box(
        (1500, 218, 470, 128),
        "Embedding / Reranker",
        ("text-embedding-v4 · gte-rerank-v2",),
        accent=ORANGE,
    )
    d.box(
        (2015, 218, 480, 128),
        "HTTPS / TLS",
        ("Bearer JWT · 受控内网入口",),
        accent=TEAL,
    )

    d.group(
        (40, 400, 2520, 225),
        "02  接入层：展示界面、API 与安全边界",
        accent=GREEN,
        fill="#EAF8F2",
    )
    d.box(
        (80, 463, 455, 126),
        "Streamlit 前端",
        ("聊天 · 任务时间线 · Trace · 报告下载",),
        accent=GREEN,
    )
    d.box(
        (580, 463, 570, 126),
        "FastAPI",
        ("REST API · NDJSON 流式响应 · OpenAPI",),
        accent=GREEN,
    )
    d.box(
        (1195, 463, 520, 145),
        "JWT / JWKS 身份验证",
        ("签名 · iss/aud · exp · token → 员工映射",),
        accent=ORANGE,
        body_size=18,
    )
    d.box(
        (1760, 463, 320, 145),
        "请求限流",
        ("按员工/地址 · 429 + Retry-After",),
        accent=RED,
        body_size=18,
    )
    d.box(
        (2125, 463, 370, 145),
        "Schema 与权限",
        ("Pydantic · 工单权限 · fail-closed",),
        accent=TEAL,
        body_size=18,
    )

    d.group(
        (40, 655, 2520, 350),
        "03  Agent 编排层：LangGraph 状态机",
        accent=PURPLE,
        fill="#F0EDFF",
    )
    d.box(
        (80, 720, 430, 132),
        "Query Rewrite + Router",
        ("多轮追问重写", "普通 / 知识 / 工具 / 复杂 / 高风险"),
        accent=PURPLE,
        body_size=18,
    )
    d.box(
        (550, 720, 430, 132),
        "简单 Agent 循环",
        ("LLM ↔ Tool", "轮数 / 重复调用 / Fallback"),
        accent=BLUE,
        body_size=18,
    )
    d.box(
        (1020, 705, 690, 160),
        "复杂任务子图",
        ("Planner → Plan Validator → Executor", "Step Verifier → Replanner → Final Verifier"),
        accent=ORANGE,
        body_size=18,
    )
    d.box(
        (1750, 720, 350, 132),
        "安全门控",
        ("提示词注入 / 高风险操作", "拒绝或审批"),
        accent=RED,
        body_size=18,
    )
    d.box(
        (2140, 720, 355, 132),
        "会话记忆",
        ("Token 预算", "历史裁剪 + 结构化摘要"),
        accent=GREEN,
        body_size=18,
    )

    d.group(
        (40, 1040, 2520, 295),
        "04  能力层：检索、工具与业务服务",
        accent=TEAL,
        fill="#E8F7FB",
    )
    d.box(
        (80, 1105, 590, 170),
        "Hybrid RAG",
        ("Dense + BM25 → RRF → Reranker", "访问级别过滤 · 引用来源 · 无答案拒答"),
        accent=TEAL,
        body_size=18,
    )
    d.box(
        (710, 1105, 485, 170),
        "业务工具",
        ("员工查询 · 工单创建/查询", "工具 Schema + actor 注入 + 超时"),
        accent=BLUE,
        body_size=18,
    )
    d.box(
        (1235, 1105, 570, 170),
        "任务分析与报告",
        ("工单过滤 / 聚合 / 重复识别", "部门权限 · 动态 DAG · Markdown 报告"),
        accent=ORANGE,
        body_size=18,
    )
    d.box(
        (1845, 1105, 650, 170),
        "模型客户端",
        ("Chat 重试与超时 · Embedding 批量请求", "Reranker 阈值 / 降级 / 失败开放"),
        accent=PURPLE,
        body_size=18,
    )

    d.group(
        (40, 1370, 2520, 210),
        "05  数据与运行保障",
        accent=RED,
        fill="#FFF0F3",
    )
    d.box(
        (80, 1433, 470, 112),
        "PostgreSQL 16 + pgvector",
        ("业务表 · 知识切片 · 会话 · Agent 任务",),
        accent=RED,
        body_size=17,
    )
    d.box(
        (580, 1433, 410, 112),
        "Alembic + Seed",
        ("迁移建表 · 确定性模拟数据",),
        accent=ORANGE,
        body_size=17,
    )
    d.box(
        (1020, 1433, 500, 112),
        "OpenTelemetry / Jaeger",
        ("Span · 实时 Trace · 阶段耗时",),
        accent=TEAL,
        body_size=17,
    )
    d.box(
        (1550, 1433, 450, 112),
        "日志脱敏",
        ("Token / 邮箱 / 手机号 / 异常堆栈",),
        accent=RED,
        body_size=17,
    )
    d.box(
        (2030, 1433, 490, 112),
        "pytest + 评测 + CI",
        ("127 tests · 84 开发集 · 24 留出集",),
        accent=GREEN,
        body_size=17,
    )

    # Main request path.
    d.arrow([(275, 330), (275, 463)], color=BLUE, label="请求 / 响应")
    d.arrow([(535, 274), (735, 274), (735, 390), (820, 463)], color=GREEN, dashed=True)
    d.arrow([(865, 526), (865, 655), (295, 655), (295, 720)], color=GREEN, label="认证后身份")
    d.arrow([(335, 852), (335, 895), (765, 895), (765, 1105)], color=PURPLE)
    d.arrow([(765, 720), (765, 852)], color=PURPLE)
    d.arrow([(1455, 865), (1455, 1040)], color=ORANGE, label="任务 DAG")
    d.arrow([(1930, 852), (1930, 1040)], color=RED)
    d.arrow([(1030, 655), (1030, 720)], color=GREEN)
    d.arrow([(369, 1275), (369, 1370)], color=TEAL, dashed=True, label="SQL / 向量")
    d.arrow([(952, 1275), (952, 1370)], color=BLUE, dashed=True, label="业务写入")
    d.arrow([(2245, 1275), (2245, 1370)], color=PURPLE, dashed=True, label="调用模型")

    d.legend(1590)
    d.save(ROOT / "系统架构图.png")


def render_flowchart() -> None:
    d = Diagram(2600, 2140)
    d.header(
        "企业 IT 服务台 Agent — 业务流程图",
        "一次请求从身份校验、意图路由、RAG/工具/复杂任务，到持久化、可观测性与响应的完整路径",
    )

    # Start and access path.
    d.box(
        (930, 170, 740, 112),
        "员工在 Streamlit 发起请求",
        ("自然语言问题 / 工单需求 / 复杂分析任务",),
        accent=BLUE,
        title_size=27,
        body_size=18,
    )
    d.box(
        (930, 300, 740, 112),
        "企业 SSO 登录并获取 JWT",
        ("OIDC / JWKS；本地演示可使用 dev token",),
        accent=GREEN,
        title_size=26,
        body_size=18,
    )
    d.box(
        (930, 430, 740, 112),
        "POST /api/chat/stream",
        ("Authorization: Bearer <token>",),
        accent=GREEN,
        title_size=26,
        body_size=18,
    )
    d.arrow([(1300, 282), (1300, 300)], color=BLUE)
    d.arrow([(1300, 412), (1300, 430)], color=GREEN)

    # Decision diamond.
    diamond = [(1300, 555), (1535, 640), (1300, 725), (1065, 640)]
    d.draw.polygon(
        diamond,
        fill="#FFF7E8",
        outline=ORANGE,
        width=3,
    )
    d.text(
        (1300, 616),
        "JWT 有效且未限流？",
        size=24,
        bold=True,
        anchor="ma",
    )
    d.arrow([(1300, 542), (1300, 555)], color=GREEN)
    d.arrow([(1535, 640), (1900, 640)], color=RED, label="否")
    d.box(
        (1910, 584, 480, 112),
        "返回 401 / 429",
        ("不调用 LLM 和工具；记录脱敏 Trace",),
        accent=RED,
        title_size=24,
        body_size=17,
    )

    d.box(
        (900, 780, 800, 110),
        "Query Rewrite + 意图路由",
        ("结合多轮历史重写；识别安全意图和业务意图",),
        accent=PURPLE,
        title_size=26,
        body_size=18,
    )
    d.arrow([(1300, 725), (1300, 780)], color=GREEN, label="是")

    # Router to branch cards.
    branch_y = 960
    branch_h = 330
    d.arrow([(1050, 878), (410, 878), (410, branch_y)], color=SLATE)
    d.arrow([(1180, 878), (780, 878), (780, branch_y)], color=SLATE)
    d.arrow([(1300, 878), (1300, branch_y)], color=SLATE)
    d.arrow([(1420, 878), (1810, 878), (1810, branch_y)], color=SLATE)
    d.arrow([(1550, 878), (2260, 878), (2260, branch_y)], color=RED)

    d.box(
        (80, branch_y, 640, branch_h),
        "① 普通对话",
        ("对话历史 → LLM", "直接生成回答", "不调用 Embedding", "不触发业务工具"),
        accent=BLUE,
        align="left",
        body_size=18,
    )
    d.box(
        (790, branch_y, 610, branch_h),
        "② 知识问答 / 混合",
        ("Query → Dense + BM25", "RRF 融合 → Reranker", "过滤访问级别与阈值", "LLM 基于引用作答"),
        accent=TEAL,
        align="left",
        body_size=18,
    )
    d.box(
        (1470, branch_y, 650, branch_h),
        "③ 工具调用",
        ("LLM 生成工具参数", "Schema / 权限 / 超时校验", "执行员工或工单工具", "结果回填 → LLM 总结"),
        accent=GREEN,
        align="left",
        body_size=18,
    )
    d.box(
        (2160, branch_y, 370, branch_h),
        "④ 高风险 / 注入",
        ("提示词注入", "拒绝执行", "高风险操作", "要求审批"),
        accent=RED,
        align="left",
        body_size=18,
    )

    # Complex task sits below tools, spanning rows.
    d.box(
        (1510, 1360, 1010, 390),
        "⑤ 复杂任务：Planner / Executor / Verifier",
        (),
        accent=ORANGE,
        align="left",
        title_size=27,
    )
    complex_steps = [
        ((1550, 1450, 270, 100), "Planner", "生成任务 DAG"),
        ((1860, 1450, 270, 100), "Plan Validator", "工具 / Schema / 依赖"),
        ((2170, 1450, 310, 100), "Executor", "按依赖执行步骤"),
        ((1550, 1580, 270, 100), "Step Verifier", "校验输出字段"),
        ((1860, 1580, 270, 100), "Retry / Replan", "失败重试与重规划"),
        ((2170, 1580, 310, 100), "Final Verifier", "报告完整性校验"),
    ]
    for xywh, title, body in complex_steps:
        d.box(
            xywh,
            title,
            (body,),
            accent=ORANGE,
            title_size=20,
            body_size=16,
        )
    for points in (
        [(1820, 1500), (1860, 1500)],
        [(2130, 1500), (2170, 1500)],
        [(2325, 1550), (2325, 1565), (1995, 1565), (1995, 1580)],
        [(1860, 1630), (1820, 1630)],
        [(1685, 1580), (1685, 1560), (2140, 1560), (2140, 1550)],
        [(2130, 1630), (2170, 1630)],
    ):
        d.arrow(points, color=ORANGE, width=3)

    # Complex branch from router, routed around tools.
    d.arrow(
        [(1420, 878), (1650, 878), (1650, 930), (2015, 930), (2015, 1360)],
        color=ORANGE,
        label="复杂任务",
    )

    # Common convergence.
    common_y = 1815
    d.arrow(
        [(400, 1290), (400, 1770), (900, 1770), (900, common_y)],
        color=SLATE,
    )
    d.arrow([(1095, 1290), (1095, common_y)], color=SLATE)
    d.arrow(
        [(1795, 1290), (1440, 1290), (1440, 1778), (1200, 1778), (1200, common_y)],
        color=GREEN,
    )
    d.arrow(
        [(2015, 1750), (2015, 1785), (1510, 1785), (1510, common_y)],
        color=ORANGE,
    )
    d.arrow(
        [(2530, 1125), (2580, 1125), (2580, 1785), (1600, 1785), (1600, common_y)],
        color=RED,
    )

    d.box(
        (820, common_y, 820, 116),
        "持久化并记录脱敏 Trace",
        ("保存会话、任务、步骤、报告与工具轨迹；保存 Span、耗时和错误码",),
        accent=PURPLE,
        title_size=23,
        body_size=17,
    )
    d.box(
        (1830, common_y, 620, 116),
        "返回前端",
        ("回答 + 知识来源 + 工具轨迹 + 任务计划/报告 + Trace ID",),
        accent=BLUE,
        title_size=25,
        body_size=16,
    )
    d.arrow([(1640, common_y + 58), (1830, common_y + 58)], color=PURPLE)

    d.box(
        (880, 2000, 850, 80),
        "前端展示：回答、知识来源、执行步骤、任务计划、报告和可查询 Trace ID",
        (),
        accent=GREEN,
        title_size=22,
        body_size=16,
    )
    d.arrow([(2140, 1931), (2140, 1960), (1305, 1960), (1305, 2000)], color=BLUE)

    d.legend(2090)
    d.save(ROOT / "业务流程图.png")


def main() -> None:
    render_architecture()
    render_flowchart()
    print(ROOT / "系统架构图.png")
    print(ROOT / "业务流程图.png")


if __name__ == "__main__":
    main()
