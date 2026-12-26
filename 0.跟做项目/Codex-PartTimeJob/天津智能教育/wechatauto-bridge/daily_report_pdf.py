"""Render a concise one-group daily report PDF with ReportLab (Chinese fonts)."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether,
)

BLUE = colors.HexColor("#0F4C81")
BLUE_DARK = colors.HexColor("#0B3B65")
LIGHT_BLUE = colors.HexColor("#EEF5FB")
BORDER = colors.HexColor("#DCE5EE")
MUTED = colors.HexColor("#64748B")
INK = colors.HexColor("#172033")
GREEN = colors.HexColor("#047857")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")

_FONT = "PhysFlowCN"
_FONT_BOLD = "PhysFlowCNBold"
_REGISTERED = False


def _register_fonts() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    candidates = [
        ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
        ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
        ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
    ]
    for regular, bold in candidates:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont(_FONT, regular, subfontIndex=0))
            pdfmetrics.registerFont(TTFont(_FONT_BOLD, bold, subfontIndex=0))
            _REGISTERED = True
            return
    raise RuntimeError("Chinese PDF font not found (expected C:/Windows/Fonts/msyh.ttc)")


def _clip(value, limit: int = 140) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _clean_list(value, limit: int = 4, clip: int = 120) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [_clip(x, clip) for x in value if str(x or "").strip()][:limit]


def _normalise_status(value: str) -> str:
    v = str(value or "").strip().lower()
    if any(k in v for k in ("未回", "未答", "未回复", "没有回", "无回复", "unanswered", "no")):
        return "未回复"
    if any(k in v for k in ("部分", "part", "partial", "不完整", "待确认")):
        return "部分回复"
    if any(k in v for k in ("已回", "已答", "answered", "replied", "完整")):
        return "已回复"
    return "待确认"


def parse_structured_report(content: str) -> dict:
    """Extract the small JSON contract from the model response."""
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("模型未返回 JSON 对象")
    raw = json.loads(m.group(0))
    if not isinstance(raw, dict):
        raise ValueError("模型返回的 JSON 不是对象")
    qa = []
    for item in (raw.get("qa") or [])[:8]:
        if not isinstance(item, dict):
            continue
        question = _clip(item.get("question"), 140)
        answer = _clip(item.get("answer"), 160)
        if not question and not answer:
            continue
        qa.append({
            "student": _clip(item.get("student") or "学生", 24),
            "question": question or "（未提取到问题）",
            "answer": answer or "暂无回复",
            "status": _normalise_status(item.get("status")),
        })
    return {
        "one_liner": _clip(raw.get("one_liner") or "今日群聊已整理", 80),
        "overview": _clean_list(raw.get("overview"), 4, 120),
        "qa": qa,
        "followups": _clean_list(raw.get("followups"), 4, 120),
        "risks": _clean_list(raw.get("risks"), 3, 120),
    }


def _styles():
    return {
        "kicker": ParagraphStyle("kicker", fontName=_FONT, fontSize=8.5, leading=11,
                                  textColor=MUTED, spaceAfter=2 * mm, wordWrap="CJK"),
        "title": ParagraphStyle("title", fontName=_FONT_BOLD, fontSize=21, leading=27,
                                textColor=BLUE, spaceAfter=1 * mm, wordWrap="CJK"),
        "date": ParagraphStyle("date", fontName=_FONT, fontSize=10.5, leading=15,
                               textColor=MUTED, spaceAfter=3 * mm, wordWrap="CJK"),
        "h2": ParagraphStyle("h2", fontName=_FONT_BOLD, fontSize=13.2, leading=18,
                             textColor=BLUE, spaceBefore=4 * mm, spaceAfter=2 * mm, wordWrap="CJK"),
        "body": ParagraphStyle("body", fontName=_FONT, fontSize=10.2, leading=16,
                               textColor=INK, wordWrap="CJK"),
        "body_small": ParagraphStyle("body_small", fontName=_FONT, fontSize=9.4, leading=14.5,
                                     textColor=INK, wordWrap="CJK"),
        "bullet": ParagraphStyle("bullet", fontName=_FONT, fontSize=10.2, leading=15.5,
                                 textColor=INK, leftIndent=4 * mm, firstLineIndent=0,
                                 bulletIndent=0, spaceAfter=1.3 * mm, wordWrap="CJK"),
        "one": ParagraphStyle("one", fontName=_FONT_BOLD, fontSize=13.2, leading=19,
                              textColor=BLUE_DARK, wordWrap="CJK"),
        "kpi_num": ParagraphStyle("kpi_num", fontName=_FONT_BOLD, fontSize=19, leading=22,
                                  textColor=BLUE, alignment=TA_CENTER, wordWrap="CJK"),
        "kpi_label": ParagraphStyle("kpi_label", fontName=_FONT, fontSize=8.2, leading=11,
                                    textColor=MUTED, alignment=TA_CENTER, wordWrap="CJK"),
        "th": ParagraphStyle("th", fontName=_FONT_BOLD, fontSize=9.2, leading=13,
                             textColor=colors.white, wordWrap="CJK"),
        "td": ParagraphStyle("td", fontName=_FONT, fontSize=8.8, leading=13,
                             textColor=INK, wordWrap="CJK"),
        "empty": ParagraphStyle("empty", fontName=_FONT_BOLD, fontSize=18, leading=28,
                                textColor=BLUE, alignment=TA_CENTER, wordWrap="CJK"),
        "empty_small": ParagraphStyle("empty_small", fontName=_FONT, fontSize=10, leading=17,
                                      textColor=MUTED, alignment=TA_CENTER, wordWrap="CJK"),
    }


def _p(text: str, style) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def _bullet(text: str, style) -> Paragraph:
    return Paragraph(escape(str(text)), style, bulletText="•")


def _build_pdf(target, *, group_name: str, date_str: str, meta: dict,
               data: dict | None = None, empty: bool = False):
    _register_fonts()
    st = _styles()
    output = target if hasattr(target, "write") else str(target)
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
                            topMargin=15 * mm, bottomMargin=16 * mm,
                            title=f"{group_name} 群聊日报 {date_str}", author="PhysFlow")
    story = []
    story.append(_p("PHYSFLOW  ·  群聊日报", st["kicker"]))
    story.append(_p(group_name, st["title"]))
    story.append(_p(f"{date_str}  ·  数据来源：本机微信群聊  ·  AI 整理", st["date"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceAfter=3 * mm))

    if empty or data is None:
        story.append(Spacer(1, 35 * mm))
        story.append(_p("今天群里没有需要汇总的消息", st["empty"]))
        story.append(Spacer(1, 4 * mm))
        story.append(_p("本日该群没有文本或非系统消息，未调用大模型。", st["empty_small"]))
        story.append(Spacer(1, 10 * mm))
        story.append(_p("AI 整理 · 仅供内部参考", st["kpi_label"]))
        doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
        return target

    # one-liner card
    one = Table([[_p(data.get("one_liner", ""), st["one"])]], colWidths=[doc.width])
    one.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CFE1EF")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 3 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 3 * mm),
    ]))
    story.append(one)
    story.append(Spacer(1, 3 * mm))

    qa = data.get("qa", [])
    replied = sum(1 for q in qa if q["status"] in ("已回复", "部分回复"))
    concerns = len(data.get("followups", [])) + len(data.get("risks", []))
    kpis = [("消息数", str(meta.get("message_count", 0))),
            ("学生问题", str(len(qa))),
            ("老师已回复", str(replied)),
            ("需关注", str(concerns))]
    kpi_cells = []
    for label, value in kpis:
        kpi_cells.append([_p(value, st["kpi_num"]), _p(label, st["kpi_label"])])
    kpi_table = Table([[c[0], c[1], c[2], c[3]] for c in []] or [[cell[0] for cell in kpi_cells],
                                                                [cell[1] for cell in kpi_cells]],
                      colWidths=[doc.width / 4.0] * 4)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5 * mm),
    ]))
    story.append(kpi_table)

    story.append(_p("今天聊了什么", st["h2"]))
    for item in data.get("overview") or ["无"]:
        story.append(_bullet(item, st["bullet"]))

    story.append(_p("学生提问 & 老师回复", st["h2"]))
    if qa:
        rows = [[_p("学生 / 问题", st["th"]), _p("老师回复", st["th"]), _p("状态", st["th"])]]
        for item in qa:
            status = item["status"]
            color = {"已回复": "#047857", "部分回复": "#B45309", "未回复": "#B91C1C"}.get(status, "#64748B")
            q_text = f"<b>{escape(item['student'])}</b><br/>{escape(item['question'])}"
            a_text = escape(item["answer"])
            rows.append([
                Paragraph(q_text, st["td"]),
                Paragraph(a_text, st["td"]),
                Paragraph(f'<font color="{color}"><b>{escape(status)}</b></font>', st["td"]),
            ])
        table = Table(rows, colWidths=[doc.width * 0.47, doc.width * 0.37, doc.width * 0.16], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 2.5 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5 * mm),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ]))
        story.append(table)
    else:
        story.append(_p("今天没有明确的学生提问记录。", st["body_small"]))

    if data.get("followups"):
        story.append(_p("需要跟进", st["h2"]))
        for item in data["followups"]:
            story.append(_bullet(item, st["bullet"]))
    if data.get("risks"):
        story.append(_p("需要留意", st["h2"]))
        for item in data["risks"]:
            story.append(_bullet(item, st["bullet"]))

    story.append(Spacer(1, 5 * mm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceBefore=2 * mm, spaceAfter=2 * mm))
    story.append(_p("AI 整理 · 仅供内部参考，请人工复核  ·  模型：" + str(meta.get("model", "")), st["kpi_label"]))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return target


def build_report_pdf(path: str | Path, *, group_name: str, date_str: str, meta: dict,
                     data: dict | None = None, empty: bool = False) -> Path:
    """Write a PDF copy to disk (used only when explicitly requested)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _build_pdf(path, group_name=group_name, date_str=date_str, meta=meta, data=data, empty=empty)
    return path


def build_report_pdf_bytes(*, group_name: str, date_str: str, meta: dict,
                           data: dict | None = None, empty: bool = False) -> bytes:
    """Render the boss-facing PDF in memory from saved Markdown/JSON data."""
    buf = io.BytesIO()
    _build_pdf(buf, group_name=group_name, date_str=date_str, meta=meta, data=data, empty=empty)
    return buf.getvalue()


def _footer(canvas, doc):
    _register_fonts()
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.4)
    canvas.line(16 * mm, 11 * mm, width - 16 * mm, 11 * mm)
    canvas.setFont(_FONT, 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(16 * mm, 7 * mm, "PhysFlow · 群聊日报")
    canvas.drawRightString(width - 16 * mm, 7 * mm, f"第 {doc.page} 页")
    canvas.restoreState()
