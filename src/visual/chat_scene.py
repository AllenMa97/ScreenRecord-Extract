"""
聊天界面判定 / Chat-scene detection
===================================

用途 / Purpose
-------------
录屏视频里用户会在聊天界面与"非聊天界面"之间来回切换。非聊天界面包括两类:
  1. **全屏查看器**: 点开聊天里的转账回单/截图图片后全屏查看的那几帧;
  2. **独立页面**: 设置页(关于手机)、银行 App、小程序页等。
这些页面的文字可能混入聊天正文。背景统计用于记录页面候选；
查看器过滤依赖明确的页面标题与控件。

算法 / Algorithm (纯启发式, CPU-friendly, 确定性)
-----------------------------------------------
判据分两级, **无法判定时默认放行**(不误杀):

1. **聊天墙纸占比**(正面判据)。聊天界面(本数据集中为浅灰墙纸亮度约 237)的
   背景是 App 墙纸, 消息气泡(浅绿/纯白)悬在墙纸上:

       wallpaper_ratio = 中性色(max-min <= 8) 且亮度在 [230, 244] 的像素占比

   若 wallpaper_ratio >= 阈值(默认 0.35) → 聊天界面(墙纸可见)。

2. **纯平非聊天页**(反面判据, 仅在第 1 步不成立时启用)。观察到的非聊天页面
   都是**纯平的中性浅色页**: 小程序页(浅灰 ~222)、全屏回单/白页(~255)、
   设置/列表页(~242~246)。这些页面 = 中性色占比高 且 中性像素亮度集中在很窄的
   一带(亮度标准差小)。满足则判为非聊天界面。

   若第 1、2 步都不成立(背景是**图片/照片/纹理壁纸** —— 彩色或层次丰富的灰度),
   判据无法可靠区分 → **默认放行**(判为聊天界面), 避免把"图片壁纸上的聊天"误杀。

亮度带之所以收紧到 [230, 244](而非宽松的 [210, 250]), 是因为**"中性浅色"
本身不足以区分聊天与非聊天**: 观测到的非聊天页面同样是中性浅灰, 只是亮度
与聊天墙纸(237)不同(小程序页 ~222 / 回单白页 255 / 列表页 242~246), 会被
宽松带算成"墙纸"而漏判。实测(两个带音频视频, 432x780 ROI):
  - 聊天帧 wallpaper_ratio[230,244] 0.46 ~ 0.83;
  - 小程序页/回单/设置/白页 0.02 ~ 0.15;
  - 阈值 0.35 两侧留有余量。
  - 叠加在聊天上的界面(时间分隔条/长按菜单)墙纸仍可见(>=0.46), 仍判为聊天帧,
    交由下游截图折叠/界面元素过滤处理。
本判据只区分"墙纸/纯平页", 与气泡颜色无关。阈值可在 config.yaml 的
roi.chat_wall_ratio 调整; 若换设备后墙纸明显偏亮/偏暗, 可相应调整本模块的
WALL_MIN_VALUE / WALL_MAX_VALUE。

背景统计的返回值描述图像候选类型。调用方根据页面证据决定是否过滤 OCR 行。
"""

from __future__ import annotations

import re
from typing import Tuple

import numpy as np

try:  # 项目已依赖 opencv-python / opencv-python-headless
    import cv2
except Exception:  # pragma: no cover - 不可用时才退化
    cv2 = None

# 判定工作宽度: 与语音气泡检测器一致, 先降采样再统计(兼顾速度)
from src.visual.voice_bubble_detector import _downsample

TARGET_WIDTH = 320          # 判定工作宽度
WALL_NEUTRAL_TOL = 8        # "中性色"判定: 三通道极差 <= 此值(排除彩色内容)
WALL_MIN_VALUE = 230        # 墙纸亮度下限(排除小程序页浅灰 ~222 与深色页面)
WALL_MAX_VALUE = 244        # 墙纸亮度上限(排除近纯白 255 文档/回单底, 及 ~246 列表页)
WALL_MIN_RATIO = 0.35       # 墙纸像素占 ROI 比例 >= 此值 → 聊天界面

# "纯平非聊天页"判据(第 2 级): 中性色主导 + 亮度集中在一条窄带(纯平背景)
PLAIN_NEUTRAL_TOL = 8       # 中性色判定容差(与墙纸同口径) / neutral tolerance
PLAIN_NEUTRAL_MIN_RATIO = 0.65   # 中性色占比 >= 此值才考虑"纯平页" / neutral dominance
PLAIN_BG_BAND = 10          # 亮度窄带半宽(px) / brightness band half-width
PLAIN_FLAT_MIN_RATIO = 0.85 # 窄带内像素占比 >= 此值 → 纯平(非图片) / flatness

_VIEWER_TITLES = frozenset(("图片预览", "照片预览", "位置预览", "地图预览"))
_BACK_MARKS = frozenset(("<", "‹", "〈", "❮", "←", "返回"))
_COMPOSER_LABELS = frozenset(("输入消息", "发送消息", "typeamessage", "message"))
_STATUS_LINE = re.compile(r"(?:\d{1,2}:\d{2}|(?:[45]G)?\d{1,3}%|[45]G)", re.I)
_CHAT_DIVIDER = re.compile(r"(?:今天|昨天)?\d{1,2}:\d{2}")
_VIEWER_COUNTER = re.compile(r"[1-9]\d*/[1-9]\d*")
GALLERY_VIEWER = "相册查看器"


def viewer_page_title(lines, roi_width: int, *, plain_candidate: bool = False,
                      preceding_gallery_texts=()) -> str:
    """Recognize a viewer header corroborated by a control or empty page."""
    if roi_width <= 0:
        return ""
    visible = sorted(
        ((re.sub(r"\s+", "", line.text or ""), line.bbox) for line in lines if line.bbox),
        key=lambda row: (row[1][1], row[1][0]),
    )
    if any(text.casefold() in _COMPOSER_LABELS for text, _ in visible):
        return ""
    headings = [(text, box) for text, box in visible
                if text and text not in _BACK_MARKS and not _STATUS_LINE.fullmatch(text)]
    if not headings:
        return ""
    if any(_CHAT_DIVIDER.fullmatch(text)
           and box[0] <= roi_width / 2 <= box[2] for text, box in visible):
        return ""
    centered = [(text, box) for text, box in headings if box[0] <= roi_width / 2 <= box[2]]
    if centered:
        counter, counter_box = centered[0]
        if _VIEWER_COUNTER.fullmatch(counter) and any(box[1] >= counter_box[3] for _, box in headings):
            current, total = map(int, counter.split("/"))
            if current <= total:
                return GALLERY_VIEWER
    if preceding_gallery_texts:
        previous = {re.sub(r"\s+", "", value) for value in preceding_gallery_texts}
        shared = {text for text, _ in headings if text in previous and not _VIEWER_COUNTER.fullmatch(text)}
        # Keep the viewer on a nearby OCR frame when its controls disappear
        # and the centered page heading plus another document row persist.
        if any(any(text in shared and other != text for other in shared) for text, _ in centered):
            return GALLERY_VIEWER
    title, (left, top, right, bottom) = headings[0]
    if title not in _VIEWER_TITLES or not left <= roi_width / 2 <= right:
        return ""
    back = any(text in _BACK_MARKS and box[2] <= left and box[1] < bottom and box[3] > top
               for text, box in visible)
    image_counter = title in ("图片预览", "照片预览") and any(
        _VIEWER_COUNTER.fullmatch(text) and box[1] >= bottom for text, box in visible
    )
    title_only_page = plain_candidate and len(headings) == 1
    return title if back or image_counter or title_only_page else ""


def wallpaper_ratio(roi_bgr: np.ndarray) -> float:
    """中性浅色"墙纸"像素占 ROI 的比例。

    墙纸 = 三通道极差 <= WALL_NEUTRAL_TOL 且亮度落在 [WALL_MIN_VALUE,
    WALL_MAX_VALUE] 的像素。近纯白(文档/回单底)、小程序页浅灰与其他亮度/彩色
    页面均不计入。

    调用方需保证 roi_bgr 为可用彩色帧; 不可用时返回 0.0。
    """
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    flat = roi_bgr.reshape(-1, 3).astype(np.int16)
    mn = flat.min(axis=1)
    mx = flat.max(axis=1)
    hit = (mx - mn <= WALL_NEUTRAL_TOL) & (mn >= WALL_MIN_VALUE) & (mx <= WALL_MAX_VALUE)
    return float(np.mean(hit))


def is_plain_page(roi_bgr: np.ndarray) -> bool:
    """是否像"纯平的非聊天页"(文档/回单/设置/小程序浅灰页)。

    判据: 中性色像素占比高(PLAIN_NEUTRAL_MIN_RATIO) 且这些中性像素的亮度集中在
    一条窄带内 —— 即以"亮度中位数 ± PLAIN_BG_BAND"的像素占比 >= PLAIN_FLAT_MIN_RATIO
    表示背景纯平(少量文字/图标不足以拉低该占比)。图片/照片壁纸为彩色分布, 或虽是
    灰度但层次丰富(亮度分散), 均不满足。
    / True if the frame looks like a flat neutral page (non-chat document/settings).
    """
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return False
    flat = roi_bgr.reshape(-1, 3).astype(np.int16)
    mn = flat.min(axis=1)
    mx = flat.max(axis=1)
    neutral = (mx - mn <= PLAIN_NEUTRAL_TOL)
    if float(neutral.mean()) < PLAIN_NEUTRAL_MIN_RATIO:
        return False
    vals = flat[neutral].mean(axis=1)          # 中性像素亮度
    med = float(np.median(vals))
    flat_ratio = float(np.mean(np.abs(vals - med) <= PLAIN_BG_BAND))
    return flat_ratio >= PLAIN_FLAT_MIN_RATIO


def chat_scene_reason(roi_bgr: np.ndarray,
                      wall_min_ratio: float = WALL_MIN_RATIO
                      ) -> Tuple[bool, str]:
    """判定 ROI 帧是否为聊天界面, 返回 (是否聊天, 判据说明)。

    两级判据: 先看聊天墙纸占比, 再看是否为"纯平非聊天页"; 两者都不成立(图片/
    照片壁纸等无法可靠判定)时**默认放行**(判为聊天界面), 不误杀。
    未知/不可用输入同样保守判为聊天界面(不丢内容)。
    / Two-level decision; falls back to "allow" when undecidable (image wallpaper).
    """
    if cv2 is None or roi_bgr is None or roi_bgr.size == 0:
        return True, "unavailable"
    if roi_bgr.ndim != 3 or roi_bgr.shape[2] < 3:
        return True, "unavailable"
    small, _scale = _downsample(roi_bgr)
    ratio = wallpaper_ratio(small)
    if ratio >= wall_min_ratio:
        return True, "wallpaper"
    if is_plain_page(small):
        return False, "plain_page"     # 纯平非聊天页(文档/回单/设置/小程序浅灰)
    return True, "undecided_bg"        # 图片/照片壁纸等无法判定 → 默认放行


def is_chat_scene(roi_bgr: np.ndarray,
                  wall_min_ratio: float = WALL_MIN_RATIO) -> bool:
    """ROI 帧是否为聊天界面(chat_scene_reason 的布尔封装)。"""
    return chat_scene_reason(roi_bgr, wall_min_ratio)[0]
