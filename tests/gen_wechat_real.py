# -*- coding: utf-8 -*-
"""高拟真微信聊天录屏生成器 / High-fidelity WeChat screen-recording generator.

为什么 / Why:
    旧合成器(蓝气泡 + 灰方块头像 + 自绘状态栏 + mpeg4 8Mbps + 16kHz 干净 TTS)与真实录屏
    差距过大, 既不像真实素材, 也无法暴露"OCR 内容错误 / 语音消息次序错误"。
    本生成器:
      * UI chrome(状态栏/标题栏/输入栏/头像/语音图标/播放控制胶囊)直接贴**真实录屏裁图**;
      * 消息气泡按真实录屏**逐像素实测**的配色与几何重绘(见 tests/harvest_real_ui.py);
      * 运动 = 手指拖动(缓动) + 停顿时长按真实节奏, 语音气泡点开播放时图标动画、
        未读红点消失、浮出"继续播放/倍速播放"胶囊;
      * 音轨 = edge-tts 人声 → 手机外放→麦克风链路(带通 + 混响) + 房间底噪, 48kHz AAC 单声道;
      * 编码 = libx264 / yuv420p / 30fps / ~900kbps(对齐真实 432x960 录屏的 400~1300kbps);
      * GT = 7 列 TSV(tools/eval_voice_gt.py 直接可读) + 富 GT JSON(逐条文档坐标/首见时刻/
        音频段/期望次序) + 逐帧文本行标签(可查 OCR 天花板)。

用法 / Usage:
    python tests/gen_wechat_real.py                 # 生成全部场景(v1~v9)
    python tests/gen_wechat_real.py --only v1
    python tests/gen_wechat_real.py --only v4       # 紫色气泡 App(主题 c)
    python tests/gen_wechat_real.py --only v9       # 第三方蓝气泡 IM(主题 d)
    python tests/gen_wechat_real.py --only v1 --preview 3,12.5,40   # 只出预览帧(不编码)
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wechat_scenarios import SCENARIOS  # noqa: E402

ASSETS = ROOT / "tests" / "assets" / "wechat_real"
OUT_DEFAULT = ROOT / "synthetic" / "wechat_real"

W, H = 432, 960
FPS = 30
SR = 48000
VOICE_A = "zh-CN-YunxiNeural"      # 手机①(发) 的说话人
VOICE_B = "zh-CN-XiaoxiaoNeural"   # 手机②(收) 的说话人
TAP_LEAD_S = 0.25                  # 点开气泡 → 出声延迟
TAP_HOLD_S = 0.40                  # 播放结束后的停顿
VIEW_PAD = 30                      # 滚动时给气泡上下留的余量

# 实测几何/配色(与 harvest_real_ui.py 的 assets.json 一致, 这里再读一份避免漂移)
GEO = json.loads((ASSETS / "assets.json").read_text(encoding="utf-8"))
# 手写主题(深色/群聊/无气泡/iMessage/Telegram/小红书/钉钉/照片壁纸/英文/横屏):
# 单独存一个文件, 避免 harvest 重跑 assets.json 时被覆盖
_EXTRA = ASSETS / "themes_extra.json"
if _EXTRA.exists():
    GEO.setdefault("themes", {}).update(
        json.loads(_EXTRA.read_text(encoding="utf-8")))
G = GEO["geometry"]
COL = GEO["colors"]
VIEW_TOP = G["view_top"]
VIEW_BOTTOM = G["view_bottom"]
VIEW_H = G["view_h"]
TOP_CHROME_H = G["top_chrome_h"]
BOTTOM_CHROME_Y = G["bottom_chrome_y"]
THEME: Dict = {}                      # 当前主题的附加配置(voice / wallpaper / voice_style)
VOICE_ANCHORS = GEO["voice_width_anchors"]


def apply_theme(theme: str) -> None:
    """把模块级几何/配色切到指定主题: assets.json 的 themes[theme] 覆盖顶层默认值。

    主题 a/b 没有 themes 条目 → 完全沿用顶层实测值(行为不变); 主题 c(紫色气泡 App)
    的几何/配色/语音样式/壁纸全部来自 assets.json, 不在这里硬编码。
    """
    global G, COL, VIEW_TOP, VIEW_BOTTOM, VIEW_H, TOP_CHROME_H, BOTTOM_CHROME_Y
    global THEME, VOICE_ANCHORS, W, H
    th = GEO.get("themes", {}).get(theme) or {}
    g = dict(GEO["geometry"])
    g.update(th.get("geometry", {}))
    c = dict(GEO["colors"])
    c.update(th.get("colors", {}))
    G, COL = g, c
    # 画布尺寸可按主题覆盖(横屏/平板主题), 缺省仍是 432x960
    W, H = int(g.get("width", 432)), int(g.get("height", 960))
    VIEW_TOP, VIEW_BOTTOM = g["view_top"], g["view_bottom"]
    VIEW_H = g["view_h"]
    TOP_CHROME_H, BOTTOM_CHROME_Y = g["top_chrome_h"], g["bottom_chrome_y"]
    THEME = th
    VOICE_ANCHORS = th.get("voice_width_anchors") or GEO["voice_width_anchors"]

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    str(ROOT / "tests" / "fonts" / "msyh.ttc"),
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
]
_FONTS: Dict[Tuple[int, int], ImageFont.FreeTypeFont] = {}


def load_font(size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    key = (size, weight)
    if key in _FONTS:
        return _FONTS[key]
    for path in FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        try:
            f = ImageFont.truetype(path, size)
            try:
                f.set_variation_by_axes([weight])
            except Exception:
                pass
            _FONTS[key] = f
            return f
        except Exception:
            continue
    f = ImageFont.load_default()
    _FONTS[key] = f
    return f


# ---------------------------------------------------------------------------
# 小组件: 语音图标 / 图片 / 表情包
# ---------------------------------------------------------------------------
def make_voice_icon(side: str, n_arcs: int = 2, color=(17, 17, 17),
                    w: int = 13, h: int = 17, ss: int = 8) -> Image.Image:
    """微信语音气泡图标: 收侧 = 圆点 + 向右开口的弧; 发侧 = 镜像。n_arcs 驱动播放动画。"""
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = 2.4 * ss, h * ss / 2.0
    rd = 1.7 * ss
    d.ellipse([cx - rd, cy - rd, cx + rd, cy + rd], fill=color + (255,))
    for r in (4.6, 7.6, 10.4)[:max(1, min(3, n_arcs))]:
        d.arc([cx - r * ss, cy - r * ss, cx + r * ss, cy + r * ss],
              start=-52, end=52, fill=color + (255,), width=max(1, int(1.7 * ss)))
    if side == "发":
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img.resize((w, h), Image.LANCZOS)


def make_photo(w: int, h: int, seed: int = 7) -> Image.Image:
    """程序生成的"照片"(无文字), 用于图片消息。"""
    rng = np.random.RandomState(seed)
    yy = np.linspace(0, 1, h)[:, None, None]
    top = np.array([70, 130, 200], dtype=np.float32)
    bot = np.array([250, 190, 120], dtype=np.float32)
    img = np.repeat(top * (1 - yy) + bot * yy, w, axis=1).astype(np.float32)  # (h, w, 3)
    yy_i, xx_i = np.mgrid[0:h, 0:w]
    cy, cx = int(h * 0.62), int(w * 0.68)
    sun = ((yy_i - cy) ** 2 + (xx_i - cx) ** 2) <= (h * 0.12) ** 2
    img[sun] = (255, 244, 200)
    xs = np.arange(w, dtype=np.float32)
    ridge = (h * 0.72 + h * 0.10 * np.sin(xs / w * 5.0 + seed)
             + h * 0.04 * np.sin(xs / w * 13.0)).astype(int)
    img[yy_i >= ridge[None, :]] = (60, 90, 70)
    img += rng.normal(0, 3.0, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    mask_im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask_im).rounded_rectangle((0, 0, w - 1, h - 1), radius=8, fill=255)
    # RGBA: 圆角外透明, 这样在"照片壁纸"主题里也不会带出一块纯色底
    out = Image.new("RGBA", (w, h), tuple(COL["bg"]) + (0,))
    out.paste(im, (0, 0), mask_im)
    return out


def make_sticker(size: int = 96) -> Image.Image:
    """无文字表情包(负样本): 黄色笑脸, 透明底。"""
    ss = 4
    img = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size * ss
    d.ellipse([s * 0.08, s * 0.08, s * 0.92, s * 0.92], fill=(255, 205, 60, 255))
    d.ellipse([s * 0.30, s * 0.32, s * 0.40, s * 0.44], fill=(40, 40, 40, 255))
    d.ellipse([s * 0.60, s * 0.32, s * 0.70, s * 0.44], fill=(40, 40, 40, 255))
    d.arc([s * 0.28, s * 0.38, s * 0.72, s * 0.74], start=20, end=160,
          fill=(40, 40, 40, 255), width=int(s * 0.045))
    return img.resize((size, size), Image.LANCZOS)


def gen_avatar(letter: str, color: Sequence[int], size: int,
               shape: str = "square", radius: int = 8) -> Image.Image:
    """程序生成的占位头像(彩色底 + 姓名首字), 不依赖真实裁图。"""
    ss = 4
    s = size * ss
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if shape == "circle":
        d.ellipse([0, 0, s - 1, s - 1], fill=tuple(color) + (255,))
    else:
        d.rounded_rectangle([0, 0, s - 1, s - 1], radius=radius * ss,
                            fill=tuple(color) + (255,))
    f = load_font(int(s * 0.50), 600)
    d.text((s / 2.0, s / 2.0 + 1), letter, font=f, fill=(255, 255, 255, 255),
           anchor="mm")
    return img.resize((size, size), Image.LANCZOS)


def make_wallpaper(w: int, h: int, seed: int = 5) -> Image.Image:
    """程序生成的"照片"壁纸: 大色块 + 强噪点 + 模糊, 用来压气泡分割与 OCR 对比度。"""
    rng = np.random.RandomState(seed)
    yy = np.linspace(0, 1, h)[:, None, None]
    top = np.array([38, 52, 78], dtype=np.float32)
    bot = np.array([196, 150, 110], dtype=np.float32)
    img = np.repeat(top * (1 - yy) + bot * yy, w, axis=1).astype(np.float32)
    for _ in range(9):
        x0, y0 = rng.randint(0, w), rng.randint(0, h)
        ww, hh = rng.randint(w // 8, w // 2), rng.randint(h // 10, h // 3)
        c = np.array([rng.randint(30, 225) for _ in range(3)], dtype=np.float32)
        patch = img[y0:y0 + hh, x0:x0 + ww]
        img[y0:y0 + hh, x0:x0 + ww] = patch * 0.35 + c * 0.65
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(6))
    arr = np.array(im, dtype=np.float32) + rng.normal(0, 10, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _chrome_ink(cfg: Dict) -> Tuple[int, int, int]:
    if cfg.get("style") in ("telegram", "whatsapp", "dingtalk"):
        return (255, 255, 255)
    return (232, 232, 232) if cfg.get("dark") else (20, 20, 20)


def build_flat_chrome(cfg: Dict, width: int, top_h: int,
                      height: int, bottom_y: int):
    """自绘状态栏/标题栏/输入栏: 供没有真实裁图素材的第三方主题使用。"""
    style = cfg.get("style", "wechat")
    dark = bool(cfg.get("dark"))
    ink = _chrome_ink(cfg)
    sub = (200, 200, 200) if ink[0] > 150 else (120, 120, 120)
    accent = tuple(cfg.get("accent", (120, 170, 255)))
    if style in ("telegram", "whatsapp", "dingtalk"):
        head = accent
    elif style == "imessage":
        head = (246, 246, 246)
    elif style == "sms":
        head = (247, 247, 247)
    elif style == "tablet":
        head = (250, 250, 251)
    else:
        head = (28, 28, 28) if dark else (237, 237, 237)

    top = Image.new("RGB", (width, top_h), head)
    d = ImageDraw.Draw(top)
    small = top_h < 70
    sb = 18 if small else 24
    d.text((14, sb / 2.0), "9:41", font=load_font(9 if small else 11, 600),
           fill=ink, anchor="lm")
    bx, by = width - 34, (5 if small else 8)
    d.rectangle([bx, by, bx + 17, by + 8], outline=ink, width=1)
    d.rectangle([bx + 2, by + 2, bx + 13, by + 7], fill=ink)
    d.rectangle([bx + 17, by + 2, bx + 19, by + 6], fill=ink)
    for k in range(4):
        d.rectangle([width - 76 + k * 5, by + 8 - k * 2,
                     width - 73 + k * 5, by + 8], fill=ink)
    ty = (sb + top_h) / 2.0
    tf = load_font(15 if small else 17, 600)
    left_title = style in ("sms", "tablet")
    if style != "sms":
        d.line([(16, ty - 7), (9, ty), (16, ty + 7)], fill=ink, width=2)
    tx = 56 if left_title else width / 2.0
    d.text((tx, ty), cfg.get("title", ""), font=tf, fill=ink,
           anchor="lm" if left_title else "mm")
    if cfg.get("subtitle") and not small:
        d.text((tx, ty + 18), cfg["subtitle"], font=load_font(10, 400),
               fill=sub, anchor="lm" if left_title else "mm")
    for k in range(3):
        d.ellipse([width - 30 + k * 6, ty - 2, width - 26 + k * 6, ty + 2], fill=ink)

    bh = height - bottom_y
    if dark:
        bbot, pill, hint = (28, 28, 28), (48, 48, 48), (150, 150, 150)
    elif style == "imessage":
        bbot, pill, hint = (248, 248, 248), (255, 255, 255), (150, 150, 150)
    elif style == "xhs":
        bbot, pill, hint = (255, 255, 255), (244, 244, 244), (160, 160, 160)
    else:
        bbot, pill, hint = (247, 247, 247), (255, 255, 255), (160, 160, 160)
    bot = Image.new("RGB", (width, bh), bbot)
    d2 = ImageDraw.Draw(bot)
    d2.line([(0, 0), (width, 0)], fill=(55, 55, 55) if dark else (210, 210, 210))
    y0 = max(4, (bh - 34) // 2)
    y1 = min(bh - 4, y0 + 34)
    cx = 18 if small else 22
    d2.ellipse([cx - 9, (y0 + y1) / 2 - 9, cx + 9, (y0 + y1) / 2 + 9],
               outline=(150, 150, 150), width=2)
    x0, x1 = cx + 18, width - 56
    d2.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=pill)
    if cfg.get("placeholder"):
        d2.text((x0 + 12, (y0 + y1) / 2.0), cfg["placeholder"],
                font=load_font(12, 400), fill=hint, anchor="lm")
    cy = (y0 + y1) / 2.0
    d2.ellipse([width - 46, cy - 15, width - 16, cy + 15],
               fill=accent if style in ("telegram", "whatsapp", "dingtalk")
               else (120, 170, 255))
    d2.line([(width - 31, cy - 6), (width - 31, cy + 6)], fill=(255, 255, 255), width=2)
    return top, bot



# ---------------------------------------------------------------------------
# 文档(整条聊天长图)预渲染
# ---------------------------------------------------------------------------
@dataclass
class Row:
    text: str
    kind: str                     # message | system | voice_label | quote | card
    bbox: Tuple[int, int, int, int]   # 文档坐标 x, y, w, h


@dataclass
class Block:
    idx: int
    y0: int
    h: int
    side: str = ""                # 发 / 收 / -
    bubble: Optional[Tuple[int, int, int, int]] = None
    icon: Optional[Tuple[int, int, int, int]] = None      # 语音图标框(文档坐标)
    dot: Optional[Tuple[int, int]] = None                 # 未读红点圆心
    label_bbox: Optional[Tuple[int, int, int, int]] = None


class Doc:
    """把消息序列排成一张 432 x doc_h 的长图, 并记录每个文本行的精确 bbox。"""

    def __init__(self, msgs: List[Dict], theme: str):
        self.msgs = msgs
        self.theme = theme
        self.rows: List[Row] = []
        self.blocks: List[Block] = []
        self.height = 0
        self.image: Optional[Image.Image] = None
        self._avatar_cache: Dict[Tuple, Image.Image] = {}
        self._assets = self._load_assets(theme)
        self._wave = THEME.get("voice_style") == "wave"
        self._bubble_ts = bool(G.get("bubble_ts"))
        self.clock = self._clock_labels()
        self._build()

    # -- 素材 ---------------------------------------------------------------
    def _load_assets(self, theme: str) -> Dict[str, Image.Image]:
        out = {}
        for name in ("chrome_top", "chrome_bottom", "avatar_recv", "avatar_sent",
                     "vicon_recv", "vicon_sent"):
            p = ASSETS / f"{name}_{theme}.png"
            if p.exists():
                out[name] = Image.open(p).convert("RGB")
        if "vicon_recv" not in out:
            out["vicon_recv"] = None
        if "vicon_sent" not in out:
            out["vicon_sent"] = None
        # 没有真实裁图的主题 → 自绘状态栏/标题栏/输入栏
        if "chrome_top" not in out and THEME.get("chrome"):
            out["chrome_top"], out["chrome_bottom"] = build_flat_chrome(
                THEME["chrome"], W, TOP_CHROME_H, H, BOTTOM_CHROME_Y)
        wp = THEME.get("wallpaper")
        if wp and (ASSETS / wp).exists():
            out["wallpaper"] = Image.open(ASSETS / wp).convert("RGB")
        elif THEME.get("wallpaper_gen") == "photo":
            out["wallpaper"] = make_wallpaper(W, VIEW_H)
        else:
            out["wallpaper"] = None
        out["chip_play"] = Image.open(ASSETS / "chip_play_a.png").convert("RGB")
        out["chip_speed"] = Image.open(ASSETS / "chip_speed_a.png").convert("RGB")
        return out

    # -- 排版 ---------------------------------------------------------------
    def _text_lines(self, text: str, font, max_w: int) -> List[str]:
        # 英文按词折行(逐字符折行会把单词切断); 中英混排仍按字符
        ascii_alpha = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        if ascii_alpha > len(text) * 0.5:
            lines, cur = [], ""
            for word in text.split(" "):
                cand = (cur + " " + word).strip()
                if font.getlength(cand) > max_w and cur:
                    lines.append(cur)
                    cur = word
                else:
                    cur = cand
            return lines + ([cur] if cur else [])
        lines, cur = [], ""
        for ch in text:
            if font.getlength(cur + ch) > max_w and cur:
                lines.append(cur)
                cur = ch
            else:
                cur = cur + ch
        if cur:
            lines.append(cur)
        return lines or [""]

    def _voice_width(self, dur: float) -> int:
        anchors = VOICE_ANCHORS
        if dur <= anchors[0][0]:
            return int(anchors[0][1])
        for (d0, w0), (d1, w1) in zip(anchors, anchors[1:]):
            if d0 <= dur <= d1:
                k = (dur - d0) / float(d1 - d0)
                return int(round(w0 + (w1 - w0) * k))
        return int(anchors[-1][1])

    def _min_h(self, side: str) -> int:
        """气泡最小高度(主题 c: 收 48 / 发 50; 主题 a/b: 无此约束)。"""
        return int(G.get("bubble_min_h_sent" if side == "发" else "bubble_min_h_recv", 0))

    def _block_min(self) -> int:
        return int(G.get("min_block_h", G["avatar"]))

    def _measure(self, m: Dict) -> Tuple[int, dict]:
        """返回 (块高, 布局信息); 群聊昵称行额外占高。"""
        h, info = self._measure_body(m)
        return h + self._nick_h(m), info

    def _nick_h(self, m: Dict) -> int:
        if not (THEME.get("nickname") and self._side(m) == "收" and m.get("name")):
            return 0
        return int(G.get("nick_h", 0))

    def _measure_body(self, m: Dict) -> Tuple[int, dict]:
        """返回 (块高, 布局信息)。"""
        kind = m["kind"]
        side = self._side(m)
        min_h = self._min_h(side)
        block_min = self._block_min()
        if kind == "system":
            return (G["sys_pad_top"] + 13 + G["sys_pad_bottom"], {"kind": "system"})
        if kind in ("text", "quote"):
            font = load_font(G["font_size"])
            lines = self._text_lines(m["text"], font, G["bubble_max_w"] - 2 * G["pad_x"])
            if G.get("bubble_style") == "none":
                # 短信风: 无气泡, 文本块直接按行高排版
                th = len(lines) * G["line_h"]
                return (max(th, block_min),
                        {"kind": kind, "lines": lines, "bw": G["bubble_max_w"],
                         "bh": th, "th": th})
            bw = int(max(font.getlength(l) for l in lines) + 2 * G["pad_x"])
            bw = min(bw, G["bubble_max_w"])
            th = 2 * G["pad_v"] + len(lines) * G["line_h"]
            if self._bubble_ts:
                th += int(G.get("ts_h", 26))      # 底部内嵌时间戳条
            bh = max(th, min_h)
            h = max(bh, block_min)
            info = {"kind": kind, "lines": lines, "bw": bw, "bh": bh, "th": th}
            if kind == "quote":
                qf = load_font(14)
                qlines = self._text_lines(m["quote"], qf, G["bubble_max_w"] - 20)
                qw = int(min(max(qf.getlength(l) for l in qlines) + 20, G["bubble_max_w"]))
                qh = 2 * 8 + len(qlines) * 20
                h = max(bh + 6 + qh, block_min)
                info.update({"qlines": qlines, "qw": qw, "qh": qh})
            return h, info
        if kind == "voice":
            bw = self._voice_width(m["dur"])
            bh = max(43, min_h)
            if self._bubble_ts:
                bh += int(G.get("ts_h", 26))
            h = max(bh, block_min)
            info = {"kind": kind, "bw": bw, "bh": bh}
            tr = m.get("transcript") or ""
            if tr:
                font = load_font(G["font_size"])
                lines = self._text_lines(tr, font, G["bubble_max_w"] - 2 * G["pad_x"])
                tw = int(min(max(font.getlength(l) for l in lines) + 2 * G["pad_x"],
                             G["bubble_max_w"]))
                th = 2 * G["pad_v"] + len(lines) * G["line_h"]
                tbh = max(th, min_h)
                h = max(bh + 6 + tbh, block_min)
                info.update({"tlines": lines, "tw": tw, "th": tbh, "tth": th})
            return h, info
        if kind == "image":
            return (max(105, block_min), {"kind": kind, "iw": 140, "ih": 105})
        if kind == "sticker":
            return (max(96, block_min), {"kind": kind, "iw": 96, "ih": 96})
        if kind in ("transfer", "redpacket"):
            return (max(74, block_min), {"kind": kind, "bw": 210, "bh": 74})
        if kind == "merged":
            # 合并转发"聊天记录"卡片: 标题 + n 行预览 + 分隔线 + 底部"聊天记录"
            bw = 268
            bh = 16 + 24 + 8 + len(m["lines"]) * 21 + 12 + 1 + 12 + 20 + 14
            return (max(bh, block_min), {"kind": kind, "bw": bw, "bh": bh})
        raise ValueError(f"unknown kind {kind}")

    def _build(self) -> None:
        y = 0
        plans = []
        for i, m in enumerate(self.msgs):
            h, info = self._measure(m)
            plans.append((i, m, y, h, info))
            y += h + (G["msg_gap"] if i < len(self.msgs) - 1 else 0)
        self.height = y
        # 有壁纸的主题 → 文档底色透明, 气泡浮在固定壁纸上(壁纸不随聊天滚动)
        mode = "RGBA" if self._assets.get("wallpaper") is not None else "RGB"
        img = Image.new(mode, (W, self.height),
                        (0, 0, 0, 0) if mode == "RGBA" else tuple(COL["bg"]))
        d = ImageDraw.Draw(img)
        for i, m, y0, h, info in plans:
            self._draw_block(img, d, i, m, y0, h, info)
        self.image = img

    # -- 绘制 ---------------------------------------------------------------
    def _side(self, m: Dict) -> str:
        """A(录屏者)=发; 其余非空发送者(含群聊 C/D)=收。"""
        s = m.get("sender", "")
        if s == "A":
            return "发"
        return "收" if s and s != "-" else ""

    def _add_row(self, text: str, kind: str, xy, font, anchor="lm") -> None:
        x0, y0, x1, y1 = font.getbbox(text, anchor=anchor)
        ax, ay = xy
        self.rows.append(Row(text, kind, (int(ax + x0), int(ay + y0),
                                          int(x1 - x0), int(y1 - y0))))

    def _draw_text(self, d, img, text, xy, font, fill, kind) -> None:
        d.text(xy, text, font=font, fill=fill, anchor="lm")
        self._add_row(text, kind, xy, font)

    def _bubble(self, img, d, x0, y0, x1, y1, color, side) -> None:
        if side == "发" and "sent_grad_left" in COL:
            # 主题 c: 发送气泡是"两端渐变 + 中间纯色"的九宫格底图, 无尾巴
            grad = self._sent_gradient(x1 - x0 + 1, y1 - y0 + 1)
            img.paste(grad, (x0, y0), grad)
            return
        d.rounded_rectangle((x0, y0, x1, y1), radius=G["bubble_radius"], fill=color)
        cy = (y0 + y1) // 2
        tw = G["tail_w"]
        if tw <= 0:
            return
        if side == "收":
            d.polygon([(x0, cy - 4), (x0 - tw, cy), (x0, cy + 4)], fill=color)
        elif side == "发":
            d.polygon([(x1, cy - 4), (x1 + tw, cy), (x1, cy + 4)], fill=color)

    def _sent_gradient(self, w: int, h: int) -> Image.Image:
        """发送气泡底图: 左/右固定像素宽的渐变端帽 + 中间纯色(实测 30px / 35px)。"""
        base, left, right = COL["sent"], COL["sent_grad_left"], COL["sent_grad_right"]
        lw, rw = int(COL["sent_grad_l_w"]), int(COL["sent_grad_r_w"])
        row = np.empty((w, 3), dtype=np.float32)
        for x in range(w):
            if x < lw:
                k = x / float(max(1, lw))
                row[x] = [left[i] + (base[i] - left[i]) * k for i in range(3)]
            elif x >= w - rw:
                k = (x - (w - rw)) / float(max(1, rw))
                row[x] = [base[i] + (right[i] - base[i]) * k for i in range(3)]
            else:
                row[x] = base
        arr = np.repeat(row[None, :, :], h, axis=0).astype(np.uint8)
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1),
                                               radius=G["bubble_radius"], fill=255)
        out = Image.new("RGBA", (w, h), tuple(base) + (0,))
        out.paste(Image.fromarray(arr, "RGB"), (0, 0), mask)
        return out

    def _avatar(self, img, side, y0, m: Optional[Dict] = None) -> None:
        mode = THEME.get("show_avatar", "both")
        if not side or mode == "none" or (mode == "recv" and side == "发"):
            return
        key = "avatar_recv" if side == "收" else "avatar_sent"
        av = self._assets.get(key)
        if av is None:
            # 新主题没有真实裁图 → 用彩色底 + 姓名首字生成
            sender = (m or {}).get("sender", "")
            item = (THEME.get("avatar_palette") or {}).get(sender)
            if not item:
                return
            ck = (sender, G["avatar"])
            if ck not in self._avatar_cache:
                self._avatar_cache[ck] = gen_avatar(
                    item[1], item[0], int(G["avatar"]),
                    THEME.get("avatar_shape", "square"),
                    int(G.get("avatar_radius", 8)))
            av = self._avatar_cache[ck]
        x = G["avatar_x_recv"] if side == "收" else G["avatar_x_sent"]
        y = y0 + int(G.get("avatar_y_off", 0))
        r = int(G.get("avatar_radius", 0))
        want = int(G.get("avatar", av.size[0]))
        if av.size != (want, want):
            av = av.resize((want, want), Image.LANCZOS)
        if r > 0:
            # 圆角/圆形头像: 裁图四角带的是真实壁纸, 贴到合成壁纸上要用蒙版抠掉
            mask = Image.new("L", av.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, av.width - 1, av.height - 1),
                                                   radius=r, fill=255)
            img.paste(av, (x, y), mask)
        else:
            img.paste(av, (x, y))

    # -- 主题 d: 气泡内嵌时间戳 + 已读双勾 -----------------------------------
    def _clock_labels(self) -> Dict[int, str]:
        """给每条非系统消息排一个墙上时钟(11:32 起, 每条 +2 分钟), 模拟第三方 IM。"""
        if not G.get("bubble_ts"):
            return {}
        total_min = 11 * 60 + 32
        out: Dict[int, str] = {}
        for i, m in enumerate(self.msgs):
            if m["kind"] == "system":
                continue
            hh, mm = divmod(total_min, 60)
            period = "上午" if hh < 12 else "下午"
            hh12 = hh if hh <= 12 else hh - 12
            out[i] = f"{period} {hh12}:{mm:02d}"
            total_min += 2
        return out

    def _draw_checks(self, d, x_right: int, cy: float, color) -> int:
        """已读双勾(两个小对勾), 返回双勾占用的宽度。"""
        s = 7
        for k in range(2):
            ox = x_right - (2 - k) * 9
            d.line([(ox, cy), (ox + 3, cy + 3)], fill=color, width=2)
            d.line([(ox + 3, cy + 3), (ox + s, cy - 3)], fill=color, width=2)
        return 16

    def _draw_bubble_ts(self, d, img, side: str, x0: int, x1: int,
                        y0: int, bh: int, label: str) -> None:
        """气泡右下角内嵌时间戳(发侧带绿色双勾)。时间戳是装饰, 不属于消息正文。"""
        tsf = load_font(int(G.get("ts_font", 15)), 400)
        ts_h = int(G.get("ts_h", 26))
        if side == "发":
            col = tuple(COL.get("ts_sent", (225, 232, 255)))
        else:
            col = tuple(COL.get("ts_recv", (168, 168, 168)))
        tw = tsf.getlength(label)
        rx = x1 - G["pad_x"]
        cy = y0 + bh - ts_h / 2.0
        if side == "发":
            self._draw_checks(d, int(rx - tw - 6), cy, tuple(COL.get("check", (119, 198, 77))))
        self._draw_text(d, img, label, (rx - tw, cy), tsf, col, "bubble_ts")

    def _draw_block(self, img, d, i, m, y0, h, info) -> None:
        kind = info["kind"]
        side = self._side(m)
        blk = Block(idx=i, y0=y0, h=h, side=side)
        if kind == "system":
            font = load_font(G["sys_font_size"], 400)
            tw = font.getlength(m["text"])
            self._draw_text(d, img, m["text"], ((W - tw) / 2.0, y0 + G["sys_pad_top"] + 6),
                            font, tuple(COL["sys"]), "system")
            self.blocks.append(blk)
            return

        self._avatar(img, side, y0, m)
        recv_x0 = G["recv_body_x0"]
        sent_x1 = G["sent_body_x1"]
        # 群聊: 收侧气泡上方先画昵称(昵称是 UI 元素, 不是消息, 不进 rows)
        nick = self._nick_h(m)
        if nick:
            nf = load_font(int(G.get("nick_font", 13)), 400)
            ncol = (THEME.get("nick_colors") or {}).get(
                m.get("sender", ""), [110, 110, 110])
            d.text((recv_x0, y0 + nick / 2.0), m.get("name", ""), font=nf,
                   fill=tuple(ncol), anchor="lm")
            y0 += nick
        fill = tuple(COL["recv"] if side == "收" else COL["sent"])
        ink = tuple(COL.get("sent_text", COL["text"]) if side == "发" else COL["text"])

        if kind in ("text", "quote"):
            if G.get("bubble_style") == "none":
                # 短信风: 无气泡, 收侧左对齐 / 发侧右对齐
                font = load_font(G["font_size"])
                for k, line in enumerate(info["lines"]):
                    cy = y0 + G["pad_v"] + k * G["line_h"] + G["line_h"] / 2.0
                    lx = (recv_x0 if side == "收"
                          else sent_x1 - font.getlength(line))
                    self._draw_text(d, img, line, (lx, cy), font, ink, "message")
                self.blocks.append(blk)
                return
            bw, bh = info["bw"], info["bh"]
            x0 = recv_x0 if side == "收" else sent_x1 - bw
            x1 = x0 + bw
            self._bubble(img, d, x0, y0, x1, y0 + bh, fill, side)
            font = load_font(G["font_size"])
            if self._bubble_ts:
                oy = 0.0          # 时间戳占了底部条, 正文顶部对齐
            else:
                oy = (bh - info["th"]) / 2.0   # 气泡被最小高度撑高时, 文本块垂直居中
            for k, line in enumerate(info["lines"]):
                cy = y0 + oy + G["pad_v"] + k * G["line_h"] + G["line_h"] / 2.0
                self._draw_text(d, img, line, (x0 + G["pad_x"], cy), font, ink, "message")
            blk.bubble = (x0, y0, x1, y0 + bh)
            if self._bubble_ts:
                self._draw_bubble_ts(d, img, side, x0, x1, y0, bh, self.clock[i])
            if kind == "quote":
                qy = y0 + bh + 6
                qx0 = x0 if side == "收" else x1 - info["qw"]
                d.rounded_rectangle((qx0, qy, qx0 + info["qw"], qy + info["qh"]),
                                    radius=6, fill=tuple(COL["quote_bg"]))
                qf = load_font(14, 400)
                for k, line in enumerate(info["qlines"]):
                    self._draw_text(d, img, line, (qx0 + 10, qy + 8 + k * 20 + 10), qf,
                                    tuple(COL["quote_text"]), "quote")
        elif kind == "voice":
            bw, bh = info["bw"], info["bh"]
            x0 = recv_x0 if side == "收" else sent_x1 - bw
            x1 = x0 + bw
            self._bubble(img, d, x0, y0, x1, y0 + bh, fill, side)
            label = f'{int(round(m["dur"]))}\u2033'
            dot_dy = G.get("dot_dy")
            if self._wave:
                # 主题 c: 波形条 + 时长(收侧波形在左/时长在右, 发侧相反);
                # 波形条在帧合成阶段画(播放时要做动画), 这里只落气泡底 + 时长标签
                v = THEME["voice"]
                lf = load_font(v["label_font"])
                if side == "收":
                    lx = x1 - v["label_pad_recv"] - lf.getlength(label)
                    wx = x0 + v["wave_dx_recv"]
                else:
                    lx = x0 + v["label_pad_sent"]
                    wx = x0 + v["wave_dx_sent"]
                self._draw_text(d, img, label, (lx, y0 + bh / 2.0), lf, ink, "voice_label")
                blk.bubble = (x0, y0, x1, y0 + bh)
                blk.icon = (wx, y0, wx + v["bar_dx"][-1] + v["bar_w"], y0 + bh)
            else:
                lf = load_font(17)
                iw, ih = G["voice_icon_w"], G["voice_icon_h"]
                ts_h = int(G.get("ts_h", 26)) if self._bubble_ts else 0
                iy = y0 + (bh - ts_h - ih) // 2
                if side == "收":
                    ix = x0 + G["voice_pad"]
                    lx = ix + iw + G["voice_text_gap"]
                else:
                    ix = x1 - G["voice_pad"] - iw
                    lx = ix - G["voice_text_gap"] - lf.getlength(label)
                # 图标在帧合成阶段按播放状态重绘, 这里先画静态版本
                icon_col = tuple(COL.get("sent_text", (17, 17, 17))) if (
                    self._bubble_ts and side == "发") else (17, 17, 17)
                icon = make_voice_icon(side, 2, color=icon_col)
                img.paste(icon, (ix, iy), icon)
                self._draw_text(d, img, label,
                                (lx, iy + ih / 2.0), lf, ink, "voice_label")
                blk.bubble = (x0, y0, x1, y0 + bh)
                blk.icon = (ix, iy, ix + iw, iy + ih)
            if self._bubble_ts:
                self._draw_bubble_ts(d, img, side, x0, x1, y0, bh, self.clock[i])
            # 未读红点是微信样式; 主题 d(第三方 IM)没有这个元素, 不画
            if side == "收" and "dot_dx" in G:
                blk.dot = (x1 + G.get("dot_dx", 12),
                           y0 + (dot_dy if dot_dy is not None else bh // 2))
            if info.get("tlines"):
                ty = y0 + bh + 6
                tw = info["tw"]
                tx0 = recv_x0 if side == "收" else sent_x1 - tw
                self._bubble(img, d, tx0, ty, tx0 + tw, ty + info["th"], fill, side)
                font = load_font(G["font_size"])
                oy = (info["th"] - info["tth"]) / 2.0
                for k, line in enumerate(info["tlines"]):
                    cy = ty + oy + G["pad_v"] + k * G["line_h"] + G["line_h"] / 2.0
                    self._draw_text(d, img, line, (tx0 + G["pad_x"], cy), font,
                                    ink, "message")
        elif kind in ("image", "sticker"):
            iw, ih = info["iw"], info["ih"]
            x0 = recv_x0 if side == "收" else sent_x1 - iw
            if kind == "image":
                ph = make_photo(iw, ih, seed=7 + i)
                img.paste(ph, (x0, y0), ph)
            else:
                st = make_sticker(ih)
                img.paste(st, (x0, y0), st)
            blk.bubble = (x0, y0, x0 + iw, y0 + ih)
        elif kind in ("transfer", "redpacket"):
            bw, bh = info["bw"], info["bh"]
            x0 = recv_x0 if side == "收" else sent_x1 - bw
            x1 = x0 + bw
            color = tuple(COL["transfer"] if kind == "transfer" else COL["redpacket"])
            self._bubble(img, d, x0, y0, x1, y0 + bh, color, side)
            white = tuple(COL["card_text"])
            if kind == "transfer":
                self._draw_text(d, img, f'¥{m["amount"]}', (x0 + 16, y0 + 26),
                                load_font(20), white, "card")
                self._draw_text(d, img, m.get("status", "已收款"), (x0 + 16, y0 + 52),
                                load_font(13, 400), white, "card")
                self._draw_text(d, img, "微信转账", (x1 - 16 - load_font(13, 400).getlength("微信转账"),
                                                 y0 + 52), load_font(13, 400), white, "card")
            else:
                self._draw_text(d, img, m.get("status", "恭喜发财，大吉大利"),
                                (x0 + 16, y0 + 26), load_font(14, 400), white, "card")
                self._draw_text(d, img, f'¥{m["amount"]}', (x0 + 16, y0 + 52),
                                load_font(18), white, "card")
            blk.bubble = (x0, y0, x1, y0 + bh)
        elif kind == "merged":
            # 微信"聊天记录"合并转发卡片: 整张卡片是一条消息, 内部预览行不是独立消息
            bw, bh = info["bw"], info["bh"]
            x0 = recv_x0 if side == "收" else sent_x1 - bw
            x1 = x0 + bw
            self._bubble(img, d, x0, y0, x1, y0 + bh, fill, side)
            tf = load_font(16, 600)
            lf = load_font(14, 400)
            ff = load_font(13, 400)
            yy = y0 + 16 + 12
            self._draw_text(d, img, m["title"], (x0 + 14, yy), tf,
                            tuple(COL["text"]), "merged")
            yy += 8 + 12
            for ln in m["lines"]:
                yy += 21
                self._draw_text(d, img, ln, (x0 + 14, yy - 10), lf,
                                tuple(COL.get("quote_text", (120, 120, 120))), "merged")
            yy += 12
            d.line([(x0 + 14, yy), (x1 - 14, yy)],
                   fill=tuple(COL.get("quote_bg", (240, 240, 240))), width=1)
            yy += 12 + 10
            ft = "聊天记录"
            self._draw_text(d, img, ft,
                            ((x0 + x1) / 2.0 - ff.getlength(ft) / 2.0, yy), ff,
                            tuple(COL.get("quote_text", (120, 120, 120))), "merged")
            blk.bubble = (x0, y0, x1, y0 + bh)
        self.blocks.append(blk)


# ---------------------------------------------------------------------------
# 时间轴: 滚动 + 语音点播
# ---------------------------------------------------------------------------
@dataclass
class Play:
    idx: int
    t: float          # 点开时刻
    dur: float        # 语音时长
    captured: bool


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# 输入法面板: 弹起时上沿所在的屏幕 y(面板遮住 KB_PANEL_TOP..H, 约 42% 屏高)。
# 真实微信键盘高度随机型变化, 432x960 上实测约 390~410px, 取 404。
KB_PANEL_TOP = H - 404


def _kb_top_now(kb_segs: Sequence[Tuple], t: float) -> float:
    """t 时刻键盘面板上沿(无动画段时取最近段终点; 初始完全藏在屏下)。"""
    top = float(H)
    for s in kb_segs:
        if t >= s[2]:
            top = float(s[4])
        elif t >= s[1]:
            _, t0, t1, y0, y1 = s
            k = clamp((t - t0) / max(1e-6, t1 - t0), 0.0, 1.0)
            k = k * k * (3 - 2 * k)
            return y0 + (y1 - y0) * k
    return top


def simulate_keyboard(kb_segs: Sequence[Tuple], n_frames: int) -> np.ndarray:
    """逐帧键盘上沿 y(=H 表示完全隐藏)。"""
    return np.array([_kb_top_now(kb_segs, f / float(FPS)) for f in range(n_frames)],
                    dtype=np.float64)


def plan_timeline(msgs: List[Dict], doc: Doc, script: Sequence, start_off: int):
    """把脚本展开成 (滚动段, 播放事件, 键盘段, 草稿事件, 总时长)。"""
    max_off = max(0, doc.height - VIEW_H)
    off = clamp(start_off, 0, max_off)
    t = 0.0
    segs: List[Tuple] = []
    plays: List[Play] = []
    kb_segs: List[Tuple] = []
    drafts: List[Tuple[float, str]] = []
    played = set()

    def add_drag(delta, dur):
        nonlocal t, off
        new = clamp(off + delta, 0, max_off)
        if abs(new - off) < 1:
            return
        segs.append(("drag", t, t + dur, float(off), float(new)))
        t += dur
        off = new

    def hold(dur):
        nonlocal t
        segs.append(("hold", t, t + dur, float(off)))
        t += dur

    def ensure_visible(idx):
        b = doc.blocks[idx]
        if b.y0 - VIEW_PAD < off or b.y0 + b.h + VIEW_PAD > off + VIEW_H:
            target = clamp(b.y0 - (VIEW_H - b.h) // 2, 0, max_off)
            delta = target - off
            if abs(delta) > 4:
                add_drag(delta, 0.45 + abs(delta) / 1400.0)
                hold(0.35)

    def do_play(idx):
        nonlocal t
        m = msgs[idx]
        ensure_visible(idx)
        plays.append(Play(idx, t, float(m["dur"]), bool(m.get("captured", True))))
        played.add(idx)
        hold(TAP_LEAD_S + float(m["dur"]) + TAP_HOLD_S)

    for a in script:
        if a[0] == "wait":
            hold(float(a[1]))
        elif a[0] in ("drag", "browse"):
            add_drag(float(a[1]), float(a[2]))
            hold(0.25)
        elif a[0] == "play":
            idx = int(a[1])
            if msgs[idx]["kind"] == "voice" and msgs[idx].get("play", True) and idx not in played:
                do_play(idx)
        elif a[0] == "play_visible":
            cands = [i for i, b in enumerate(doc.blocks)
                     if msgs[i]["kind"] == "voice" and msgs[i].get("play", True)
                     and i not in played
                     and b.y0 >= off + 10 and b.y0 + b.h <= off + VIEW_H - 10]
            if not cands:
                rest = [i for i in range(len(msgs))
                        if msgs[i]["kind"] == "voice" and msgs[i].get("play", True)
                        and i not in played]
                if rest:
                    mid = off + VIEW_H / 2.0
                    i = min(rest, key=lambda j: abs(
                        (doc.blocks[j].y0 + doc.blocks[j].h / 2.0) - mid))
                    ensure_visible(i)
                    cands = [i]
            for i in cands:
                do_play(i)
        elif a[0] == "kb":
            # 键盘滑入/滑出: top 从 H(完全藏在屏下) 动到 KB_PANEL_TOP
            target = KB_PANEL_TOP if int(a[1]) == 1 else H
            kb_segs.append(("kb", t, t + float(a[2]), float(_kb_top_now(kb_segs, t)),
                            float(target)))
            hold(float(a[2]))
        elif a[0] == "draft":
            drafts.append((t, str(a[1])))
        else:
            raise ValueError(f"unknown action {a[0]}")
    hold(2.5)
    return segs, plays, t, off, kb_segs, drafts


def simulate_scroll(segs: Sequence[Tuple], n_frames: int, max_off: int) -> np.ndarray:
    offs = np.zeros(n_frames, dtype=np.float64)
    off = float(segs[0][3]) if segs else 0.0
    seg_i = 0
    for f in range(n_frames):
        t = f / float(FPS)
        while seg_i < len(segs) and t >= segs[seg_i][2]:
            seg_i += 1
        if seg_i < len(segs) and segs[seg_i][0] == "drag" and t >= segs[seg_i][1]:
            _, t0, t1, o0, o1 = segs[seg_i]
            k = clamp((t - t0) / max(1e-6, t1 - t0), 0.0, 1.0)
            k = k * k * (3 - 2 * k)
            off = o0 + (o1 - o0) * k
        offs[f] = clamp(off, 0, max_off)
    return offs


# ---------------------------------------------------------------------------
# 帧合成
# ---------------------------------------------------------------------------
class Composer:
    def __init__(self, doc: Doc, theme: str, plays: List[Play],
                 kb_tops: Optional[np.ndarray] = None,
                 drafts: Optional[Sequence[Tuple[float, str]]] = None):
        self.doc = doc
        self.plays = plays
        self.chrome_top = doc._assets["chrome_top"]
        self.chrome_bottom = doc._assets["chrome_bottom"]
        self.wallpaper = doc._assets.get("wallpaper")
        self.wave = THEME.get("voice_style") == "wave"
        self.play_by_idx = {p.idx: p for p in plays}
        self._icon_cache: Dict[Tuple[str, int], Image.Image] = {}
        # 输入法(可选): 逐帧面板上沿 + 草稿切换事件
        self.kb_tops = kb_tops
        self.drafts = list(drafts or [])

    def _icon(self, side: str, n: int) -> Image.Image:
        key = (side, n)
        if key not in self._icon_cache:
            # 主题 d 的发送气泡是深蓝底, 播放动画图标必须用浅色(默认深色会看不见)
            col = tuple(COL.get("sent_text", (17, 17, 17))) if (
                G.get("bubble_ts") and side == "发") else (17, 17, 17)
            self._icon_cache[key] = make_voice_icon(side, n, color=col)
        return self._icon_cache[key]

    def _draw_wave(self, d, b: Block, o: int, playing: bool, t: float) -> None:
        """主题 c 的语音波形条: 静态时按实测高度画, 播放时做起伏动画。"""
        v = THEME["voice"]
        col = tuple(COL["wave_sent"] if b.side == "发" else COL["wave_recv"])
        wx0, wy0, _, wy1 = b.icon
        cy = (wy0 + wy1) / 2.0 - o + VIEW_TOP
        if cy < VIEW_TOP - 20 or cy > VIEW_BOTTOM + 20:
            return
        bw = int(v["bar_w"])
        for k, (dx, hh) in enumerate(zip(v["bar_dx"], v["bar_heights"])):
            if playing:
                hh = max(2, int(round(hh * (0.45 + 0.55 * abs(
                    math.sin(t * 9.0 + k * 0.8))))))
            x = wx0 + int(dx)
            d.rectangle([x, int(round(cy - hh / 2.0)),
                         x + bw - 1, int(round(cy + hh / 2.0))], fill=col)

    def _draw_sidebar(self, d, sw: int) -> None:
        """平板横屏左栏: 只有头像/文字占位块, 不放可读文字(避免污染 OCR 评测)。"""
        d.rectangle([0, VIEW_TOP, sw, VIEW_BOTTOM], fill=(247, 248, 250))
        d.line([(sw, VIEW_TOP), (sw, VIEW_BOTTOM)], fill=(220, 222, 226))
        row_h = 58
        k = 0
        while VIEW_TOP + 10 + k * row_h + 44 <= VIEW_BOTTOM:
            y = VIEW_TOP + 10 + k * row_h
            if k == 1:
                d.rectangle([6, y - 6, sw - 6, y + 46], fill=(232, 238, 250))
            d.ellipse([16, y + 4, 52, y + 40],
                      fill=(170 + (k * 37) % 60, 188, 210))
            d.rounded_rectangle([62, y + 9, sw - 26, y + 19], radius=4,
                                fill=(214, 217, 223))
            d.rounded_rectangle([62, y + 26, sw - 70, y + 34], radius=4,
                                fill=(228, 230, 235))
            k += 1

    def frame(self, off: float, t: float, scrolling: bool) -> np.ndarray:
        doc = self.doc
        o = int(round(off))
        canvas = Image.new("RGB", (W, H), tuple(COL["bg"]))
        crop = doc.image.crop((0, o, W, o + VIEW_H))
        if self.wallpaper is not None:
            # 壁纸固定在视口里, 不随聊天内容滚动(与真实录屏一致)
            canvas.paste(self.wallpaper, (0, VIEW_TOP))
            canvas.paste(crop, (0, VIEW_TOP), crop)
        else:
            canvas.paste(crop, (0, VIEW_TOP))
        d = ImageDraw.Draw(canvas)
        sw = int(G.get("sidebar_w", 0) or 0)
        if sw:
            self._draw_sidebar(d, sw)

        for b in doc.blocks:
            m = doc.msgs[b.idx]
            if m["kind"] != "voice":
                continue
            fy = b.y0 - o + VIEW_TOP
            if fy > H or fy + b.h < 0:
                continue
            p = self.play_by_idx.get(b.idx)
            playing = p is not None and p.t <= t < p.t + TAP_LEAD_S + p.dur
            # 未读红点: 收侧未播放(或刚开始播放前)显示
            if b.dot is not None and (p is None or t < p.t):
                cx, cy = b.dot[0], b.dot[1] - o + VIEW_TOP
                r = int(G.get("dot_r", 4))
                if VIEW_TOP <= cy <= VIEW_BOTTOM:
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(COL["unread_dot"]))
            if self.wave:
                self._draw_wave(d, b, o, playing, t)
                continue
            if playing and b.icon is not None:
                n = 1 + int((t - p.t) / 0.22) % 3
                ix, iy = b.icon[0], b.icon[1] - o + VIEW_TOP
                # 先用气泡底色盖掉静态图标, 再贴动画帧
                fill = tuple(COL["recv"] if b.side == "收" else COL["sent"])
                d.rectangle([ix - 1, iy - 1, b.icon[2] + 1, iy + (b.icon[3] - b.icon[1]) + 1],
                            fill=fill)
                ic = self._icon(b.side, n)
                canvas.paste(ic, (ix, iy), ic)
                # 播放控制胶囊(真实微信行为): 发侧在气泡左边, 收侧在气泡右边;
                # 主题 d 是第三方 IM, 没有这个胶囊
                if not G.get("bubble_ts"):
                    chip = doc._assets["chip_play"]
                    cw, ch = chip.size
                    bx0, _, bx1, _ = b.bubble
                    cx0 = (bx0 - cw - 10) if b.side == "发" else (bx1 + 10)
                    cy0 = fy + (43 - ch) // 2
                    if VIEW_TOP <= cy0 and cy0 + ch <= VIEW_BOTTOM and 0 <= cx0 <= W - cw:
                        canvas.paste(chip, (int(cx0), int(cy0)))

        if scrolling:
            # 右侧滚动指示条(真实录屏可见)
            d.rounded_rectangle([W - 8, VIEW_TOP + 40, W - 5, VIEW_TOP + 110],
                                radius=2, fill=(205, 205, 205))
        canvas.paste(self.chrome_top, (0, 0))
        canvas.paste(self.chrome_bottom, (0, BOTTOM_CHROME_Y))
        if self.kb_tops is not None:
            self._draw_keyboard(canvas, d, float(self.kb_tops[
                min(int(round(t * FPS)), len(self.kb_tops) - 1)]), t)
        return np.array(canvas)

    # -- 输入法面板 ----------------------------------------------------------
    _KB_ROWS = (
        list("qwertyuiop"),
        list("asdfghjkl"),
        list("zxcvbnm"),
    )

    def _draft_at(self, t: float) -> str:
        text = ""
        for td, tx in self.drafts:
            if td <= t:
                text = tx
            else:
                break
        return text

    def _draw_keyboard(self, canvas: Image.Image, d: ImageDraw.ImageDraw,
                       top: float, t: float) -> None:
        """输入法面板(含草稿输入条): 弹起时盖住底部 chrome 与下半屏消息。"""
        if top >= H - 1:
            return
        top_i = int(round(top))
        # 面板底 + 顶部发丝线
        d.rectangle([0, top_i, W, H], fill=(244, 245, 247))
        d.line([(0, top_i), (W, top_i)], fill=(214, 216, 220), width=1)
        # 草稿输入条(白底圆角, 草稿文字是输入栏内容, 不是聊天消息)
        d.rounded_rectangle([8, top_i + 8, W - 8, top_i + 46], radius=8,
                            fill=(255, 255, 255))
        draft = self._draft_at(t)
        df = load_font(17)
        if draft:
            d.text((18, top_i + 27), draft, font=df, fill=(32, 32, 32), anchor="lm")
        else:
            d.text((18, top_i + 27), "", font=df, fill=(170, 170, 170), anchor="lm")
        # 字母键: 3 行 qwerty, 第 4 行功能键; 键面文字是 OCR 噪声源(单字母/短词)
        kf = load_font(17)
        key_top = top_i + 56
        row_h, gap, side = 50, 8, 5
        for r, row in enumerate(self._KB_ROWS):
            n = len(row)
            kw = (W - 2 * side - (n - 1) * gap) / float(n)
            inset = 0 if r == 0 else (kw + gap) * (0.5 if r == 1 else 1.4)
            y0 = key_top + r * row_h
            for c, ch in enumerate(row):
                x0 = side + inset + c * (kw + gap)
                d.rounded_rectangle([x0, y0, x0 + kw, y0 + 42], radius=6,
                                    fill=(255, 255, 255))
                d.text((x0 + kw / 2.0, y0 + 21), ch, font=kf,
                       fill=(70, 72, 78), anchor="mm")
        # 底行: 符号切换 / 逗号 / 空格 / 句号 / 回车
        y0 = key_top + 3 * row_h
        bh = 42
        d.rounded_rectangle([side, y0, side + 52, y0 + bh], radius=6,
                            fill=(255, 255, 255))
        d.text((side + 26, y0 + bh / 2.0), "123", font=load_font(14),
               fill=(70, 72, 78), anchor="mm")
        x_sp0 = side + 60
        x_sp1 = W - side - 60
        d.rounded_rectangle([x_sp0, y0, x_sp1, y0 + bh], radius=6, fill=(255, 255, 255))
        d.rounded_rectangle([W - side - 52, y0, W - side, y0 + bh], radius=6,
                            fill=(120, 170, 255))
        d.text((W - side - 26, y0 + bh / 2.0), "发送", font=load_font(14),
               fill=(255, 255, 255), anchor="mm")


# ---------------------------------------------------------------------------
# 音轨
# ---------------------------------------------------------------------------
def tts_clip(text: str, voice: str, cache_dir: Path) -> Path:
    """edge-tts 合成(带缓存 + 重试)。真实录屏里语音是"手机外放→麦克风"录下来的,
    这里只负责拿到干净人声, 之后由 phone_chain() 加上带通/混响/底噪。"""
    import time

    import edge_tts
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{voice}|{text}".encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"{key}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return path

    async def _run() -> None:
        await edge_tts.Communicate(text, voice).save(str(path))

    last = None
    for attempt in range(4):
        try:
            asyncio.run(_run())
            if path.exists() and path.stat().st_size > 0:
                time.sleep(0.6)          # 轻微限速, 避免被服务端拒绝
                return path
        except Exception as e:            # NoAudioReceived / 网络抖动 → 退避重试
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"TTS 合成失败({voice}): {text[:24]} / {type(last).__name__}: {last}")


def decode_mono(path: Path, sr: int = SR) -> np.ndarray:
    c = av.open(str(path))
    a = c.streams.audio[0]
    rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
    out = []
    for f in c.decode(a):
        for rf in rs.resample(f):
            out.append(rf.to_ndarray().reshape(-1))
    for rf in rs.resample(None):
        out.append(rf.to_ndarray().reshape(-1))
    c.close()
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


def bandlimit(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    if len(x) < 16:
        return x
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(f)
    g[f < lo] = 0.0
    g[f > hi] = 0.0
    # 软边, 避免振铃
    for edge, width in ((lo, 60.0), (hi, 800.0)):
        m = (f > edge - width) & (f < edge + width)
        g[m] *= np.clip(1.0 - np.abs(f[m] - edge) / width, 0.0, 1.0)
    return np.fft.irfft(X * g, len(x))


def reverb(x: np.ndarray, rng: random.Random, rt: float = 0.22, wet: float = 0.16) -> np.ndarray:
    n = int(rt * SR)
    ir = np.exp(-np.linspace(0, 6.0, n)) * np.array(
        [rng.gauss(0, 1) for _ in range(n)])
    ir /= max(1e-9, np.sqrt(np.sum(ir ** 2)))
    y = np.convolve(x, ir)
    out = np.zeros(len(y))
    out[: len(x)] += x * (1 - wet)
    out += y * wet
    return out


def phone_chain(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """手机外放 → 另一台手机麦克风: 带通 + 混响 + 电平归一(实测真实语音 RMS≈-24dBFS)。"""
    x = bandlimit(x, 220.0, 5200.0)
    x = reverb(x, rng)
    act = np.abs(x) > 0.02 * (np.max(np.abs(x)) + 1e-9)
    rms = float(np.sqrt(np.mean(x[act] ** 2))) if act.any() else 1e-6
    target = 10 ** (-24.0 / 20.0)
    return x * (target / max(rms, 1e-9))


def pink_noise(n: int, rng: np.random.RandomState) -> np.ndarray:
    w = rng.normal(0, 1, n)
    X = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    f[0] = f[1] if n > 1 else 1.0
    X = X / np.sqrt(f)
    y = np.fft.irfft(X, n)
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def prepare_tts(msgs: List[Dict], tts_dir: Path) -> Dict[int, Path]:
    """先合成语音并**用真实音频时长回填气泡时长标签**。

    真实录屏里气泡上的 "5″" 与实际播放时长是一致的; 若标签与音频时长不符,
    既不真实, 也会让"OCR 时长标签 ↔ 音频段"的配对测试失去意义。
    返回 {msg 下标: 音频文件路径}。
    """
    clips: Dict[int, Path] = {}
    for i, m in enumerate(msgs):
        if m["kind"] != "voice" or not m.get("play", True) or not m.get("captured", True):
            continue
        voice = (THEME.get("voices") or {}).get(
            "A" if m.get("sender") == "A" else "B",
            VOICE_A if m.get("sender") == "A" else VOICE_B)
        path = tts_clip(m["spoken"], voice, tts_dir)
        clips[i] = path
        real = len(decode_mono(path)) / float(SR)
        label = int(clamp(round(real), 1, 60))
        if abs(label - int(m["dur"])) >= 1:
            print(f"   [tts] #{i + 1} 时长标签 {m['dur']}″ → {label}″ (实测 {real:.1f}s)")
            m["dur"] = label
    return clips


def build_audio(msgs: List[Dict], plays: List[Play], total_s: float,
                clips: Dict[int, Path], seed: int = 11) -> np.ndarray:
    rng = random.Random(seed)
    nrng = np.random.RandomState(seed)
    track = np.zeros(int(total_s * SR) + SR, dtype=np.float64)
    for p in plays:
        if not p.captured or p.idx not in clips:
            continue
        x = phone_chain(decode_mono(clips[p.idx]), rng)
        i0 = int((p.t + TAP_LEAD_S) * SR)
        i1 = min(len(track), i0 + len(x))
        if i1 > i0:
            track[i0:i1] += x[: i1 - i0]
    # 房间底噪(真实录屏静音段约 -55dBFS)
    track += pink_noise(len(track), nrng) * 10 ** (-55.0 / 20.0)
    peak = float(np.max(np.abs(track))) if len(track) else 0.0
    if peak > 0.89:
        track *= 0.89 / peak
    return track


# ---------------------------------------------------------------------------
# 编码
# ---------------------------------------------------------------------------
def write_mp4(path: Path, n_frames: int, frame_fn, pcm: np.ndarray,
              bitrate: int = 900_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), "w", format="mp4")
    vs = container.add_stream("libx264", rate=FPS)
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    vs.bit_rate = bitrate
    vs.codec_context.options = {"preset": "medium", "g": "60"}
    as_ = container.add_stream("aac", rate=SR)
    as_.layout = "mono"
    as_.bit_rate = 64_000
    for f in range(n_frames):
        vf = av.VideoFrame.from_ndarray(frame_fn(f), format="rgb24")
        vf.pts, vf.time_base = f, Fraction(1, FPS)
        for pkt in vs.encode(vf):
            container.mux(pkt)
    rs = av.AudioResampler(format="fltp", layout="mono", rate=SR)
    for i in range(0, len(pcm), SR):
        chunk = (pcm[i:i + SR] * 32767).astype(np.int16).reshape(1, -1)
        af = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
        af.sample_rate = SR
        af.pts, af.time_base = i, Fraction(1, SR)
        for rf in rs.resample(af):
            for pkt in as_.encode(rf):
                container.mux(pkt)
    for rf in rs.resample(None):
        for pkt in as_.encode(rf):
            container.mux(pkt)
    for pkt in vs.encode(None):
        container.mux(pkt)
    for pkt in as_.encode(None):
        container.mux(pkt)
    container.close()


# ---------------------------------------------------------------------------
# GT 落盘
# ---------------------------------------------------------------------------
def write_gt_md(path: Path, video_id: str, msgs: List[Dict], desc: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sent_name = "紫色气泡" if "sent_grad_left" in COL else "绿色气泡"
    lines = [f"# 高拟真微信合成录屏 GT — {video_id}", "", desc, "",
             f"A = 手机①(屏上靠右/{sent_name} → 发); B = 手机②(靠左/白色气泡 → 收); "
             "form=system 为居中系统行(不是聊天消息)。", "",
             "```tsv", "id\tsender\tform\tscreen_text\tspoken_text\tcaptured\tnote"]
    for i, m in enumerate(msgs, start=1):
        kind = m["kind"]
        if kind == "system":
            screen, spoken, form = m["text"], "-", "system"
        elif kind == "voice":
            screen = m.get("transcript") or "-"
            spoken = m.get("spoken") or "-"
            form = "voice"
        elif kind == "text":
            screen, spoken, form = m["text"], "-", "text"
        elif kind == "quote":
            screen, spoken, form = m["text"], "-", "text"
        elif kind == "sticker":
            screen, spoken, form = "-", "-", "sticker"
        elif kind == "image":
            screen, spoken, form = "-", "-", "image"
        elif kind == "transfer":
            screen = f'¥{m["amount"]} {m.get("status", "")} 微信转账'
            spoken, form = "-", "transfer"
        elif kind == "redpacket":
            screen = f'¥{m["amount"]} {m.get("status", "")}'
            spoken, form = "-", "redpacket"
        elif kind == "merged":
            screen = " / ".join([m.get("title", "")] + m.get("lines", []))
            spoken, form = "-", "merged"
        else:
            screen, spoken, form = "-", "-", kind
        lines.append("\t".join([
            str(i), m.get("sender", "-"), form, screen, spoken,
            "yes" if m.get("captured", False) else "no",
            m.get("note", "") or "常规",
        ]))
    lines += ["```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="v1 / v2 / v2b / v3 / v4, 逗号分隔")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--preview", default="", help="只渲染这些时刻(秒)的预览帧, 不编码")
    ap.add_argument("--bitrate", type=int, default=900_000)
    args = ap.parse_args()

    out = Path(args.out)
    keys = [k.strip() for k in args.only.split(",") if k.strip()] or list(SCENARIOS)
    for key in keys:
        meta, msgs, script = SCENARIOS[key]
        vid = meta["id"]
        theme = meta["theme"]
        apply_theme(theme)
        # 预览只要版式, 跳过 TTS(避免网络等待); 正片才回填真实时长
        clips = {} if args.preview else prepare_tts(msgs, out / "tts_cache")
        doc = Doc(msgs, theme)
        max_off = max(0, doc.height - VIEW_H)
        start_off = 0 if meta["start"] == "top" else max_off
        segs, plays, total_s, _, kb_segs, drafts = plan_timeline(
            msgs, doc, script, start_off)
        n_frames = int(round(total_s * FPS))
        offs = simulate_scroll(segs, n_frames, max_off)
        kb_tops = simulate_keyboard(kb_segs, n_frames)
        comp = Composer(doc, theme, plays, kb_tops=kb_tops, drafts=drafts)

        if args.preview:
            pdir = Path(args.out) / "preview"
            pdir.mkdir(parents=True, exist_ok=True)
            for ts in [float(x) for x in args.preview.split(",") if x.strip()]:
                f = min(n_frames - 1, max(0, int(ts * FPS)))
                arr = comp.frame(offs[f], f / FPS, False)
                p = pdir / f"{vid}_t{ts:06.1f}.png"
                Image.fromarray(arr).save(p)
                print("[preview]", p)
            continue

        # 逐帧标签(文档坐标 → 帧坐标, 只留视口内可见行)
        label_dir = out / "labels"
        label_dir.mkdir(parents=True, exist_ok=True)
        records: List[dict] = []
        for f in range(n_frames):
            t = f / FPS
            o = int(round(offs[f]))
            # 键盘弹起时可见下沿被抬高(被遮住的消息行不计标签)
            vis_bottom = min(VIEW_BOTTOM, float(kb_tops[f]) - 4)
            for r in doc.rows:
                x, y, w, h = r.bbox
                fy = y - o + VIEW_TOP
                cy = fy + h / 2.0
                if not (VIEW_TOP <= cy <= vis_bottom):
                    continue
                records.append({"text": r.text, "kind": r.kind,
                                "bbox": [int(x), int(fy), int(w), int(h)],
                                "frame_id": f, "timestamp": round(t, 4)})
        with open(label_dir / f"{vid}.labels.jsonl", "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        # 富 GT
        first_vis: Dict[int, float] = {}
        last_vis: Dict[int, float] = {}
        for f in range(n_frames):
            o = int(round(offs[f]))
            t = f / FPS
            vis_bottom = min(VIEW_BOTTOM, float(kb_tops[f]) - 4)
            for b in doc.blocks:
                if b.y0 + b.h <= o or b.y0 >= o + VIEW_H:
                    continue
                # 块中心被键盘遮住的帧不计可见
                if b.y0 - o + VIEW_TOP + b.h / 2.0 > vis_bottom:
                    continue
                if b.idx not in first_vis:
                    first_vis[b.idx] = t
                last_vis[b.idx] = t
        play_map = {p.idx: p for p in plays}
        gt_msgs = []
        for i, m in enumerate(msgs):
            b = doc.blocks[i]
            p = play_map.get(i)
            gt_msgs.append({
                "idx": i + 1, "sender": m.get("sender", "-"),
                "side": doc._side(m),
                "sender_name": m.get("name", ""),
                "kind": m["kind"],
                "screen_text": (m.get("text") or m.get("transcript")
                                or (f'¥{m["amount"]} {m.get("status", "")}'
                                    if m["kind"] in ("transfer", "redpacket") else "")
                                or (" / ".join([m.get("title", "")] + m.get("lines", []))
                                    if m["kind"] == "merged" else "")),
                "quote_text": m.get("quote", ""),
                "spoken_text": m.get("spoken", ""),
                "voice_label": f'{int(round(m["dur"]))}\u2033' if m["kind"] == "voice" else "",
                "voice_duration": m.get("dur", 0),
                "captured": bool(m.get("captured", False)),
                "played": p is not None,
                "doc_y": b.y0, "doc_h": b.h,
                "doc_bbox": list(b.bubble) if b.bubble else None,
                "first_visible_sec": round(first_vis.get(i, -1.0), 3),
                "last_visible_sec": round(last_vis.get(i, -1.0), 3),
                "audio": ({"start_sec": round(p.t + TAP_LEAD_S, 3),
                           "end_sec": round(p.t + TAP_LEAD_S + p.dur, 3),
                           "text": m.get("spoken", "")} if (p and p.captured) else None),
                "note": m.get("note", ""),
            })
        gt = {
            "video_id": vid, "desc": meta["desc"],
            "resolution": [W, H], "fps": FPS, "duration_sec": round(total_s, 2),
            "frame_count": n_frames,
            "viewport": {"top": VIEW_TOP, "bottom": VIEW_BOTTOM},
            "chrome": {"top_h": TOP_CHROME_H, "bottom_y": BOTTOM_CHROME_Y,
                       "note": "状态栏/标题栏/输入栏为真实录屏裁图, 属 UI chrome, 不是消息"},
            "doc_height": doc.height, "max_scroll": max_off,
            "expected_order": [i + 1 for i in range(len(msgs))],
            "messages": gt_msgs,
            "audio_segments": [
                {"msg_idx": p.idx + 1, "start_sec": round(p.t + TAP_LEAD_S, 3),
                 "end_sec": round(p.t + TAP_LEAD_S + p.dur, 3),
                 "text": msgs[p.idx].get("spoken", "")}
                for p in plays if p.captured],
            "scroll_segments": [
                {"kind": s[0], "t0": round(s[1], 3), "t1": round(s[2], 3),
                 "off0": round(s[3], 1),
                 "off1": round(s[4], 1) if len(s) > 4 else round(s[3], 1)}
                for s in segs],
            "keyboard_segments": [
                {"t0": round(s[1], 3), "t1": round(s[2], 3),
                 "top0": round(s[3], 1), "top1": round(s[4], 1)}
                for s in kb_segs],
            "drafts": [{"t": round(td, 3), "text": tx} for td, tx in drafts],
            "scroll_curve": [[round(f / FPS, 3), round(float(offs[f]), 1)]
                             for f in range(0, n_frames, max(1, FPS // 2))],
        }
        gt_dir = out / "gt"
        gt_dir.mkdir(parents=True, exist_ok=True)
        (gt_dir / f"{vid}.messages.json").write_text(
            json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
        write_gt_md(gt_dir / f"{vid}.md", vid, msgs, meta["desc"])

        # 音轨 + 编码
        pcm = build_audio(msgs, plays, total_s, clips)
        video_path = out / "videos" / f"{vid}.mp4"

        def frame_fn(f: int) -> np.ndarray:
            t = f / FPS
            scrolling = any(s[0] == "drag" and s[1] <= t < s[2] for s in segs)
            return comp.frame(offs[f], t, scrolling)

        write_mp4(video_path, n_frames, frame_fn, pcm, args.bitrate)

        meta_json = {
            "video_id": vid, "fps": FPS, "resolution": [W, H],
            "duration_sec": round(total_s, 2), "frame_count": n_frames,
            "title_height": VIEW_TOP, "nav_height": H - VIEW_BOTTOM,
            "bubble_palette": {"sent": COL["sent"], "recv": COL["recv"],
                               "sent_text": COL["text"]},
            "theme": theme,
            "messages": [
                {"idx": i + 1, "sender": m.get("sender", "-"), "kind": m["kind"],
                 "screen": m.get("text") or m.get("transcript") or "",
                 "spoken": m.get("spoken", ""),
                 "captured": bool(m.get("captured", False)),
                 "audio_sec": round(play_map[i].t + TAP_LEAD_S, 2) if i in play_map else -1.0,
                 "voice_duration": m.get("dur", 0)}
                for i, m in enumerate(msgs)],
        }
        (label_dir / f"{vid}.meta.json").write_text(
            json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8")

        n_voice = sum(1 for m in msgs if m["kind"] == "voice")
        print(f"[ok] {video_path}  时长 {total_s:.1f}s  帧 {n_frames}  "
              f"消息 {len(msgs)}  语音 {n_voice}  已播放 {len(plays)}  "
              f"文档高 {doc.height}px")


if __name__ == "__main__":
    main()
