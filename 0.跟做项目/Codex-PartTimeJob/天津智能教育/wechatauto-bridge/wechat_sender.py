"""Safe local WeChat sender for the boss bot.

Only the logged-in user's own chat ("文件传输助手" is deliberately NOT used)
is an allowed target. The target is resolved from WeChatDB self info and
opened via exact-nickname search. No arbitrary friend/group sending API.
"""
from __future__ import annotations

import time
from pathlib import Path

import win32clipboard
import win32gui
import win32process
import pyautogui

from wechatauto import sender


def find_main_window() -> int:
    found = []
    def cb(h, _):
        try:
            if (win32gui.IsWindowVisible(h) and win32gui.GetClassName(h) == "Qt51514QWindowIcon"
                    and win32gui.GetWindowText(h) == "微信"):
                found.append(h)
        except Exception:
            pass
    win32gui.EnumWindows(cb, None)
    if not found:
        raise RuntimeError("未找到微信主窗口（请确认微信已登录）")
    return max(found, key=lambda h: (lambda r: (r[2]-r[0])*(r[3]-r[1]))(win32gui.GetWindowRect(h)))


def _set_clipboard_text(text: str) -> None:
    win32clipboard.OpenClipboard()
    win32clipboard.EmptyClipboard()
    win32clipboard.SetClipboardText(text, win32clipboard.CF_UNICODETEXT)
    win32clipboard.CloseClipboard()


def _ctrl_v() -> None:
    u = sender._user32
    u.keybd_event(0x11, 0, 0, 0); time.sleep(0.15)
    u.keybd_event(0x56, 0, 0, 0); time.sleep(0.12)
    u.keybd_event(0x56, 0, 2, 0); time.sleep(0.12)
    u.keybd_event(0x11, 0, 2, 0)


def _bring_front(hwnd: int) -> None:
    import ctypes
    u = ctypes.windll.user32
    fg = u.GetForegroundWindow()
    tid_fg = u.GetWindowThreadProcessId(fg, None) if fg else 0
    tid_me = ctypes.windll.kernel32.GetCurrentThreadId()
    if tid_fg:
        u.AttachThreadInput(tid_fg, tid_me, True)
    u.ShowWindow(hwnd, 9)
    u.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x40)
    u.SetForegroundWindow(hwnd)
    u.SetActiveWindow(hwnd)
    u.BringWindowToTop(hwnd)
    if tid_fg:
        u.AttachThreadInput(tid_fg, tid_me, False)
    time.sleep(1)


def _self_nickname() -> str:
    from wechatauto import WeChatDB
    info = WeChatDB().get_self_info() or {}
    nick = str(info.get("nick_name") or "").strip()
    if not nick:
        raise RuntimeError("无法读取当前微信昵称，拒绝发送")
    return nick


def send_to_self(text: str) -> dict:
    """Open the logged-in user's own chat and send text there only."""
    nick = _self_nickname()
    hwnd = find_main_window()
    saved = win32gui.GetWindowPlacement(hwnd)
    ui = sender.WeChatUI(hwnd=hwnd)
    try:
        ui.activate()
        _bring_front(hwnd)
        r = win32gui.GetWindowRect(hwnd)
        # 1. exact self nickname search
        sx, sy = ui._pt(*ui.SEARCH_BOX)
        sender.click(sx, sy); time.sleep(0.8)
        _set_clipboard_text(nick); _ctrl_v(); time.sleep(2.0)
        # 2. click first contact row (self) in the search result
        sender.click(r[0] + 170, r[1] + 150); time.sleep(2.5)
        # 3. focus input, paste and click bottom-right send button
        ix, iy = ui._pt(*ui.INPUT_BOX)
        pyautogui.PAUSE = 0.2
        pyautogui.click(ix, iy); time.sleep(0.5)
        _set_clipboard_text(text); _ctrl_v(); time.sleep(1.2)
        r2 = win32gui.GetWindowRect(hwnd)
        # pyautogui's Enter is more reliable than raw mouse_event for this Qt UI;
        # also click the send button as a fallback.
        pyautogui.press("enter"); time.sleep(1.0)
        pyautogui.click(r2[2] - 58, r2[3] - 88); time.sleep(2.5)
        return {"sent": True, "target": "self", "nickname": nick, "chars": len(text)}
    finally:
        try:
            win32gui.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x1 | 0x2)
            win32gui.SetWindowPlacement(hwnd, saved)
            win32gui.ShowWindow(hwnd, 6)
        except Exception:
            pass


# Kept for compatibility with older callers, but only self-chat is allowed.
def send_text(keyword: str, text: str) -> dict:
    nick = _self_nickname()
    if keyword != nick:
        raise ValueError("仅允许发送到本人聊天框，禁止向好友或群聊发送")
    return send_to_self(text)


def send_to_filehelper(text: str) -> dict:
    raise ValueError("老板 Bot 已改为本人聊天框，不再使用文件传输助手")
