"""Compliance, PII masking, 3-tier churn risk evaluation, and 4-part feedback engine
aligned with the synced ai-edu-workflow-kb SOPs and governance rules.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

PROHIBITED_REDLINES = [
    "保过",
    "保分",
    "包过",
    "包退",
    "100%上岸",
    "百分百上岸",
    "内部泄题",
    "绝对能考上",
    "必过",
]

NEGATIVE_SENTIMENT_KEYWORDS = [
    "退费",
    "退款",
    "跟不上",
    "太难了",
    "想放弃",
    "放弃",
    "投诉",
    "没效果",
    "差评",
]

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
WX_RE = re.compile(r"(微信号|wxid)[:：]?\s*[A-Za-z0-9_-]{4,}", re.IGNORECASE)


def mask_name(name: str) -> str:
    if not name:
        return "学员"
    return f"学员_{name[0]}**"


def mask_pii(text: str, known_names: List[str] | None = None) -> str:
    """Redact phone numbers, WeChat IDs, and student names before sending to external LLMs."""
    if not text:
        return ""
    masked = PHONE_RE.sub(r"\1****\2", text)
    masked = WX_RE.sub(r"\1: [WX_MASKED]", masked)
    if known_names:
        for nm in sorted(set(known_names), key=len, reverse=True):
            if nm and len(nm) >= 2:
                masked = masked.replace(nm, mask_name(nm))
    return masked


def check_compliance_redlines(text: str) -> List[str]:
    """Detect unauthorized score/pass guarantees per docs/00-roadmap-and-governance.md."""
    if not text:
        return []
    normalized = re.sub(r"[\s\u200b-\u200f\u2060\ufeff]+", "", unicodedata.normalize("NFKC", text))
    hits = [kw for kw in PROHIBITED_REDLINES if kw in normalized]
    return hits


def evaluate_student_risk(
    student: Dict,
    group: Dict | None = None,
    messages: List[Dict] | None = None,
) -> Tuple[str, List[str]]:
    """Implement the 3-tier churn/refund risk matrix from 05-student-success-supervision.md."""
    reasons: List[str] = []
    missed_streak = int(student.get("missed_streak") or 0)
    hw_missing_days = int(student.get("homework_missing_days") or 0)
    completion = student.get("completion_rate")

    neg_hits: List[str] = []
    if messages:
        for m in messages:
            if m.get("sender") == "student":
                txt = m.get("text", "")
                for kw in NEGATIVE_SENTIMENT_KEYWORDS:
                    if kw in txt and kw not in neg_hits:
                        neg_hits.append(kw)

    is_high = False
    is_med = False

    if missed_streak >= 2:
        is_high = True
        reasons.append(f"连续缺勤 {missed_streak} 次")
    if hw_missing_days > 14:
        is_high = True
        reasons.append(f"作业停交 {hw_missing_days} 天")
    if neg_hits:
        is_high = True
        reasons.append(f"群聊触发负向情绪词（{', '.join(neg_hits)}）")

    if not is_high:
        if completion is not None and completion < 75:
            is_med = True
            reasons.append(f"完课率偏低（{completion}%）")
        if student.get("declining") or (student.get("silent_weeks") or 0) >= 2:
            is_med = True
            reasons.append("成绩下滑或连续两周未反馈")

    if is_high:
        return "high", reasons
    if is_med:
        return "medium", reasons
    if any(student.get(k) is None for k in ("completion_rate", "attendance_rate", "missed_streak",
                                            "homework_missing_days")):
        return "unknown", ["学情记录不全，待核"]
    if not reasons:
        reasons.append("出勤与作业稳定，互动正常")
    return "low", reasons


def generate_4part_feedback(student: Dict, raw_notes: str, style: str = "温暖鼓励为主") -> Dict:
    """Generate a structured 4-part 1v1 parent/student feedback draft per 04-teaching-delivery.md
    & 02-prompts-and-agents/prompts/parent-feedback-report.md, returning PII-masked preview & redline check.
    """
    name = student.get("name", "同学")
    school = student.get("targetSchool", "目标物理院校")
    notes = (raw_notes or "").strip() or "今天物理核心概念推导跟进较快，例题思路清晰，但计算细节与边界条件检验还需巩固。"

    # Keep total length concise (~200-260 Chinese chars) suitable for mobile WeChat reading
    draft_text = (
        f"{name}同学及家长好，同步一下今天「{school}」定向备考的课堂学习反馈：\n"
        f"1. 本节核心收获：结合近期口述记录（{notes[:68]}），已重点打通对应物理模型的构建与核心公式推演逻辑。\n"
        f"2. 专属课堂亮点：上课时主动跟进推导节奏，对物理图像与题设隐含条件的敏感度比上周提升明显。\n"
        f"3. 精准提升点：在多步骤积分和边界条件代换处容易跳步导致符号失误，需要把检验步骤显性化。\n"
        f"4. 课后微行动（10分钟）：今晚睡前用白纸独立重推课堂第 2 道母题的边界条件（{style}，完成后群内拍照打卡即可）。"
    )

    masked_preview = mask_pii(draft_text, [name])
    warnings = check_compliance_redlines(draft_text)
    return {
        "draft_text": draft_text,
        "masked_preview": masked_preview,
        "compliance_warnings": warnings,
    }


def summarize_chat_messages(student: Dict) -> Dict:
    """Generate structured AI summary for the WeChat dual-pane monitor."""
    consult = student.get("consult") or {}
    service = student.get("service") or {}
    onboarding = student.get("onboarding") or {}
    messages = service.get("chatMessages") or []
    qa_status = service.get("qaStatus") or "已闭环"
    wait_minutes = int(service.get("qaPendingMinutes") or service.get("waitMinutes") or 0)
    plan_stage = service.get("planStage") or "备考推进中"
    name = consult.get("name") or "学员"
    teacher = service.get("tutor") or service.get("planner") or "答疑老师"
    target_school = onboarding.get("targetSchool") or consult.get("school") or "目标院校"

    student_msgs = [m for m in messages if m.get("role") == "student"]
    last_student = student_msgs[-1].get("text", "") if student_msgs else ""
    neg_hits = [kw for kw in NEGATIVE_SENTIMENT_KEYWORDS for m in student_msgs if kw in (m.get("text") or "")]

    if last_student:
        masked_q = mask_pii(last_student, [name])
        question_highlight = masked_q if len(masked_q) <= 84 else (masked_q[:81] + "...")
    else:
        question_highlight = f"当前「{target_school}」服务群暂无未处理新提问，阶段：{plan_stage}。"

    if qa_status == "超时待回复" or (qa_status == "待回复" and wait_minutes >= 30):
        risk_signal = f"已等待 {wait_minutes} 分钟未回复（触发超时告警），需尽快企微催办。"
        advice = f"建议通过企业微信手动提醒「{teacher}」优先处理该群提问，并同步脱敏题目摘要。"
    elif qa_status == "待回复":
        risk_signal = f"学员提问等待中（已等待 {wait_minutes} 分钟），尚在 SLA 阈值内。"
        advice = f"可提醒「{teacher}」按既定教研节奏跟进解答，保持群内响应闭环。"
    elif neg_hits:
        risk_signal = f"近期群消息出现情绪关键词（{', '.join(dict.fromkeys(neg_hits))}），建议关注学习状态。"
        advice = f"建议「{teacher}」开展 1v1 情绪安抚与节奏微调。"
    else:
        risk_signal = f"群内答疑已闭环，当前规划阶段「{plan_stage}」，情绪与出勤正常。"
        advice = "保持周度学习复盘节奏，重点跟进真题演练与薄弱模块巩固。"

    return {
        "questionHighlight": question_highlight,
        "riskSignal": risk_signal,
        "advice": advice,
        "msgCount": len(messages),
    }
