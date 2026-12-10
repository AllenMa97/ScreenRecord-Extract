# -*- coding: utf-8 -*-
"""从真实录屏裁取微信 UI 素材 + 实测几何常量 / Harvest real WeChat UI assets.

为什么 / Why:
    旧合成视频(蓝气泡 + 灰方块头像 + 自绘状态栏)与真实录屏差距过大, 既不像真实素材,
    也无法暴露"OCR 内容错误 / 语音消息次序错误"这类只有真实界面才会触发的失败。
    本脚本把**真实录屏里不会变的 UI chrome**(状态栏、标题栏、输入栏、头像、语音图标、
    悬浮球、"继续播放/倍速播放"气泡)原样裁出来, 供 gen_wechat_real.py 贴图;
    消息气泡则按这里实测的配色与几何用代码重绘(气泡内容必须可参数化, 才能配 GT)。

来源 / Sources (432x960, 与用户 GT 同机型):
    A = D:\\聊天记录视频\\带音频记录1.mp4      @ t=20s  (标题栏"我是渣渣", 文本输入态底栏)
    B = D:\\聊天记录视频\\自行模拟对话记录2.mp4 @ t=40s  (标题栏"10000", 按住说话态底栏)
    C = D:\\聊天记录视频\\自行模拟对话记录3.mp4 @ t=20s  (紫色气泡 App: 顶部反诈横幅 + 底部 4 图标
        Tab 栏 + 模糊照片壁纸; 语音气泡是"波形条 + 时长", 气泡宽度与时长无关)

产出 / Output: tests/assets/wechat_real/*.png + assets.json
用法 / Usage:  python tests/harvest_real_ui.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "assets" / "wechat_real"

SOURCES = {
    "a": (r"D:\聊天记录视频\带音频记录1.mp4", 20.0),
    "b": (r"D:\聊天记录视频\自行模拟对话记录2.mp4", 40.0),
    "c": (r"D:\聊天记录视频\自行模拟对话记录3.mp4", 20.0),
    # 第三方 IM(蓝气泡 App), 576x1280 → 统一缩放 0.75 到 432x960
    "d": (r"D:\聊天记录视频\440517675665089E0F5DDAE4CE31F4BA.mp4", 8.0),
}

# 主题 d 源视频缩放比(576x1280 → 432x960, 整数比 3/4)
THEME_D_SCALE = 0.75

# ---- 实测常量 (432x960, 由 tools 侧逐像素测量, 见文件末尾 measure 注释) -------------
# 顶栏 0..98(第 98 行是导航栏下沿 1px 发丝线 235), 底栏 879..959(879 为发丝线 232)
TOP_CHROME_H = 99
BOTTOM_CHROME_Y = 879
VIEW_TOP = 99            # 聊天视口上沿
VIEW_BOTTOM = 879        # 聊天视口下沿
VIEW_H = VIEW_BOTTOM - VIEW_TOP      # 780

AVATAR = 44
AVATAR_X_RECV = 12
AVATAR_X_SENT = 375
RECV_BODY_X0 = 68        # 接收气泡本体左沿(尾巴尖在 63)
SENT_BODY_X1 = 365       # 发送气泡本体右沿(尾巴尖在 370)
TAIL_W = 5               # 尾巴伸出本体的宽度
BUBBLE_RADIUS = 8
BUBBLE_MAX_W = 297       # 实测最宽气泡(多行文本)
PAD_X = 14               # 文本气泡左右内边距
PAD_V = 10               # 气泡上下内边距
LINE_H = 23              # 多行文本行高(43/65/88/112 → 每行 +23)
FONT_SIZE = 18           # 正文字号(实测"马上退"3 字墨迹宽 53px/高 16px → 18px)
MSG_GAP = 13             # 相邻消息块间距
SYS_PAD_TOP = 22         # 系统行(时间戳)上方额外留白
SYS_PAD_BOTTOM = 15
SYS_FONT_SIZE = 12
VOICE_PAD = 10           # 语音气泡内边距
VOICE_ICON_W = 17        # 裁出的语音图标宽(含底色边)
VOICE_ICON_H = 22
VOICE_TEXT_GAP = 10      # 图标与时长文本间距

COLORS = {
    "bg": [237, 237, 237],          # 聊天背景 #EDEDED
    "sent": [149, 236, 105],        # 发送气泡 #95EC69 (实测中位数 148,235,104)
    "recv": [255, 255, 255],        # 接收气泡
    "text": [17, 17, 17],           # 正文墨色(实测最暗 23~25)
    "sys": [160, 160, 160],         # 时间戳/系统提示(实测最暗 167)
    "quote_bg": [240, 240, 240],    # 引用块底色
    "quote_text": [120, 120, 120],
    "transfer": [250, 157, 59],     # 转账卡片橙
    "redpacket": [250, 81, 81],     # 红包卡片红
    "card_text": [255, 255, 255],
    "unread_dot": [250, 81, 81],
}

# 语音气泡宽度(秒 → 本体宽度 px), 由真实录屏多点标定后分段线性插值
VOICE_WIDTH_ANCHORS = [
    (1, 80), (2, 88), (3, 94), (4, 101), (5, 111), (6, 121), (7, 129),
    (10, 145), (14, 159), (15, 159), (20, 169), (30, 185), (60, 210),
]

# ---- 主题 c(紫色气泡 App) 逐像素实测 ---------------------------------------------
# 顶栏 0..137 = 状态栏(0..40) + 标题栏(41..98) + 反诈横幅(99..137);
# 底栏 823..959 = 输入栏(823..878) + 4 图标 Tab 栏(879..940) + 系统手势条(941..959)。
C_TOP_CHROME_H = 138
C_BOTTOM_CHROME_Y = 823
C_VIEW_TOP = 138
C_VIEW_BOTTOM = 823
C_VIEW_H = C_VIEW_BOTTOM - C_VIEW_TOP          # 685

THEME_C_GEOMETRY = {
    "top_chrome_h": C_TOP_CHROME_H,
    "bottom_chrome_y": C_BOTTOM_CHROME_Y,
    "view_top": C_VIEW_TOP,
    "view_bottom": C_VIEW_BOTTOM,
    "view_h": C_VIEW_H,
    # 头像: 48x48 圆角方图, 位于气泡上沿下方 2px(实测 recv x18..65 / sent x365..412)
    "avatar": 48,
    "avatar_x_recv": 18,
    "avatar_x_sent": 365,
    "avatar_y_off": 2,
    "avatar_radius": 8,
    # 块高 = max(气泡高, 52); 实测相邻块 y 间距恒为 81 = 52 + 29
    "min_block_h": 52,
    "msg_gap": 29,
    # 气泡本体: recv 左沿 x=85, sent 右沿 x=347, 无尾巴
    "recv_body_x0": 85,
    "sent_body_x1": 347,
    "tail_w": 0,
    "bubble_radius": 14,          # 由左上角轮廓拟合圆弧 R≈14
    "bubble_max_w": 258,          # 实测最宽气泡(5 行文本) x90..347
    "bubble_min_h_recv": 48,      # 单行/语音气泡实测高 48
    "bubble_min_h_sent": 50,      # 发送侧多 2px(实测 50)
    "pad_x": 14,                  # 文本左内边距(实测 104-90)
    "pad_v": 10,                  # 5 行气泡高 150 = 2*10 + 5*26
    "line_h": 26,                 # 实测行距 598/624/650/676/702 → 26
    "font_size": 18,              # 12 字行墨迹宽 213px → 18px
    "sys_pad_top": 12,
    "sys_pad_bottom": 10,
    "sys_font_size": 13,          # "15:16" 墨迹高 10px / 宽 34px
    # 未读红点: 8x8, 圆心在气泡右上角外侧 (x1+8, y0+3)
    "dot_dx": 8,
    "dot_dy": 3,
    "dot_r": 4,
    "voice_pad": 22,
    "voice_icon_w": 60,
    "voice_icon_h": 17,
    "voice_text_gap": 17,
}

THEME_C_COLORS = {
    # 聊天背景 = 模糊照片壁纸(见 wallpaper_c.png), 这里只给个兜底平均色
    "bg": [150, 130, 122],
    # 发送气泡 = 横向"两端渐变 + 中间纯色"的九宫格底图:
    # 左 30px 由 (206,93,254) 线性过渡到 (180,76,255), 中间纯色, 右 35px 过渡到 (152,56,255)
    "sent": [180, 76, 255],
    "sent_grad_left": [206, 93, 254],
    "sent_grad_right": [152, 56, 255],
    "sent_grad_l_w": 30,
    "sent_grad_r_w": 35,
    "recv": [255, 255, 255],
    "text": [51, 51, 51],          # 白底上的墨色(实测最暗 47~50)
    "sent_text": [255, 255, 255],  # 紫底上的白字
    "sys": [255, 255, 255],        # 系统时间行是白字(实测 p90 255,249,246)
    "quote_bg": [240, 240, 240],
    "quote_text": [120, 120, 120],
    "transfer": [250, 157, 59],
    "redpacket": [250, 81, 81],
    "card_text": [255, 255, 255],
    "unread_dot": [253, 48, 85],   # 实测中位色
    "wave_recv": [51, 51, 51],     # 白底气泡上的波形条
    "wave_sent": [255, 255, 255],  # 紫底气泡上的波形条
}

# 语音气泡: 12 根波形条(实测高度/位置), 收侧波形在左/时长在右, 发侧时长在左/波形在右;
# 气泡宽度与时长无关(实测 3″/4″/5″/6″ 均为 138~140)。
THEME_C_VOICE = {
    "bar_heights": [5, 12, 17, 16, 12, 6, 8, 5, 12, 5, 3, 2],
    "bar_dx": [0, 6, 11, 16, 22, 27, 32, 38, 43, 48, 54, 59],
    "bar_w": 2,
    "wave_dx_recv": 23,
    "wave_dx_sent": 52,
    "label_pad_recv": 22,   # 时长标签右对齐, 距气泡右沿
    "label_pad_sent": 19,   # 时长标签左对齐, 距气泡左沿
    "label_font": 18,
}

# ---- 主题 d(第三方蓝气泡 IM) 逐像素实测(源 576x1280, 下列为 ×0.75 后的值) -------------
# 源帧测量: 顶栏 0..152; 输入栏上沿 1140(其下 1140..1212 输入栏 + 1212..1280 导航条);
# 蓝泡 x112..480(右沿 360), 白泡左沿 x96(→72); 圆头像 收(12,655,68px) 发(502,374,62px);
# 气泡无尾巴, 圆角 R≈8; 每个气泡右下角内嵌"上午 11:33", 发侧额外带绿色双勾。
def _d(v):
    return int(round(v * THEME_D_SCALE))


THEME_D_GEOMETRY = {
    "top_chrome_h": _d(140),
    "bottom_chrome_y": _d(1140),
    "view_top": _d(140),
    "view_bottom": _d(1140),
    "view_h": _d(1140 - 140),
    "avatar": _d(64),
    "avatar_x_recv": _d(12),
    "avatar_x_sent": _d(502),
    "avatar_y_off": 0,
    "avatar_radius": _d(32),                # 圆形头像
    "min_block_h": _d(72),
    "msg_gap": _d(40),
    "recv_body_x0": _d(96),
    "sent_body_x1": _d(480),
    "tail_w": 0,
    "bubble_radius": 10,
    "bubble_max_w": _d(370),
    "bubble_min_h_recv": 44,
    "bubble_min_h_sent": 44,
    "pad_x": 12,
    "pad_v": 12,
    "line_h": 30,
    "font_size": 24,
    "sys_pad_top": 14,
    "sys_pad_bottom": 12,
    "sys_font_size": 16,
    "voice_pad": 12,
    "voice_icon_w": 18,
    "voice_icon_h": 22,
    "voice_text_gap": 8,
    # 主题 d 专有: 气泡内嵌时间戳条
    "bubble_ts": 1,
    "ts_h": 26,
    "ts_font": 15,
}

THEME_D_COLORS = {
    "bg": [242, 242, 242],
    "sent": [2, 43, 227],                   # 实测蓝泡中位色
    "recv": [255, 255, 255],
    "text": [54, 54, 54],
    "sent_text": [255, 255, 255],
    "sys": [168, 168, 168],
    "quote_bg": [240, 240, 240],
    "quote_text": [150, 150, 150],
    "transfer": [250, 157, 59],
    "redpacket": [250, 81, 81],
    "card_text": [255, 255, 255],
    "unread_dot": [253, 48, 85],
    "ts_recv": [168, 168, 168],             # 白泡上的灰色时间戳
    "ts_sent": [225, 232, 255],             # 蓝泡上的浅色时间戳
    "check": [119, 198, 77],                # 已读双勾绿
}

# ---- 裁取框 (x0, y0, x1, y1) ----------------------------------------------------
CROPS = {
    "a": {
        "chrome_top": (0, 0, 432, TOP_CHROME_H),
        "chrome_bottom": (0, BOTTOM_CHROME_Y, 432, 960),
        "avatar_recv": (12, 162, 56, 206),
        "avatar_sent": (375, 334, 419, 378),
        "vicon_sent": (339, 344, 358, 367),
        # 真实录屏里点开语音后浮出的"继续播放 / 倍速播放"气泡(负样本: 属 UI chrome)
        # 逐像素定位: 胶囊 1 ≈ x130..198 / y752..776; 胶囊 2 ≈ x120..190 / y807..833
        "chip_play": (128, 750, 200, 778),
        "chip_speed": (118, 806, 192, 836),
    },
    "b": {
        "chrome_top": (0, 0, 432, TOP_CHROME_H),
        "chrome_bottom": (0, BOTTOM_CHROME_Y, 432, 960),
        "avatar_recv": (12, 156, 56, 200),
        "avatar_sent": (375, 281, 419, 325),
        "vicon_recv": (75, 167, 92, 189),
    },
    "c": {
        # 顶部 chrome 含反诈横幅(0..137); 底部 chrome 含输入栏 + 4 图标 Tab 栏 + 手势条(823..959)
        "chrome_top": (0, 0, 432, C_TOP_CHROME_H),
        "chrome_bottom": (0, C_BOTTOM_CHROME_Y, 432, 960),
        # t=20s 帧: recv 气泡 y257..304 → 头像 y259..306; sent 气泡 y176..225 → 头像 y178..225
        "avatar_recv": (18, 259, 66, 307),
        "avatar_sent": (365, 178, 413, 226),
    },
    "d": {
        # 源 576x1280 坐标, 保存时统一 ×0.75 缩放到 432x960; 上沿裁到 140 避开首条气泡残片
        "chrome_top": (0, 0, 576, 140),
        "chrome_bottom": (0, 1140, 576, 1280),
        "avatar_recv": (12, 655, 80, 723),
        "avatar_sent": (502, 374, 564, 436),
    },
}


def grab_frame(path: str, t: float) -> np.ndarray:
    c = av.open(path)
    v = c.streams.video[0]
    c.seek(int(t * 1e6), any_frame=False, backward=True, stream=v)
    for frame in c.decode(v):
        arr = frame.to_ndarray(format="rgb24")
        c.close()
        return arr
    c.close()
    raise RuntimeError(f"no frame at {t}s in {path}")


# ---- 主题 c 壁纸重建 -------------------------------------------------------------
def _fg_mask(a: np.ndarray) -> np.ndarray:
    """前景掩码: 白气泡 / 紫气泡 / 红点 / 高梯度(头像、文字、波形条、气泡边)。"""
    import cv2

    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = np.zeros(a.shape[:2], np.uint8)
    m |= (np.minimum(np.minimum(r, g), b) > 222)
    m |= ((b > 165) & (b - g > 40))
    m |= ((r > 190) & (g < 150) & (b < 150) & (r - g > 70))
    gray = a.mean(axis=2).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    m |= (np.sqrt(gx * gx + gy * gy) > 60)
    return cv2.dilate(m, np.ones((5, 5), np.uint8))


def build_wallpaper(path: str, y0: int, y1: int, n_frames: int = 95,
                    step: float = 1.5) -> np.ndarray:
    """壁纸是**固定不随聊天滚动**的模糊照片(实测不同滚动位置下逐像素差 <1)。

    做法: 沿时间轴抽 ~95 帧 → 逐帧算前景掩码 → 每个像素取"无前景"样本的中位数
    → 剩余空洞用大核均值扩散填补 → 中值 + 高斯去噪(照片本身已是重模糊, 不损失细节)。
    """
    import cv2

    stack, masks = [], []
    for i in range(n_frames):
        try:
            a = grab_frame(path, 1.0 + step * i)
        except Exception:
            continue
        if a.shape[:2] != (960, 432):
            continue
        stack.append(a.astype(np.int32))
        masks.append(_fg_mask(a))
    sub = np.stack(stack)[:, y0:y1]
    vsub = ~np.stack(masks).astype(bool)[:, y0:y1]
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(vsub[..., None], sub, np.nan), axis=0)
    hole = np.isnan(med[..., 0])
    filled = np.nan_to_num(med, nan=0).astype(np.float32)
    w = (~hole).astype(np.float32)
    for _ in range(6):
        if not hole.any():
            break
        num = cv2.blur(filled * w[..., None], (31, 31))
        den = cv2.blur(w, (31, 31))
        good = (den > 1e-3) & hole
        filled[good] = (num / np.maximum(den[..., None], 1e-6))[good]
        w[good] = 1.0
        hole = hole & ~good
    if hole.any():
        filled[hole] = filled[~hole].mean(axis=0)
    out = np.clip(filled, 0, 255).astype(np.uint8)
    out = cv2.medianBlur(out, 7)
    return cv2.GaussianBlur(out, (0, 0), 2.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "resolution": [432, 960],
        "sources": {k: {"path": p, "t": t} for k, (p, t) in SOURCES.items()},
        "geometry": {
            "top_chrome_h": TOP_CHROME_H, "bottom_chrome_y": BOTTOM_CHROME_Y,
            "view_top": VIEW_TOP, "view_bottom": VIEW_BOTTOM, "view_h": VIEW_H,
            "avatar": AVATAR, "avatar_x_recv": AVATAR_X_RECV,
            "avatar_x_sent": AVATAR_X_SENT,
            "recv_body_x0": RECV_BODY_X0, "sent_body_x1": SENT_BODY_X1,
            "tail_w": TAIL_W, "bubble_radius": BUBBLE_RADIUS,
            "bubble_max_w": BUBBLE_MAX_W, "pad_x": PAD_X, "pad_v": PAD_V,
            "line_h": LINE_H, "font_size": FONT_SIZE, "msg_gap": MSG_GAP,
            "sys_pad_top": SYS_PAD_TOP, "sys_pad_bottom": SYS_PAD_BOTTOM,
            "sys_font_size": SYS_FONT_SIZE, "voice_pad": VOICE_PAD,
            "voice_icon_w": VOICE_ICON_W, "voice_icon_h": VOICE_ICON_H,
            "voice_text_gap": VOICE_TEXT_GAP,
        },
        "colors": COLORS,
        "voice_width_anchors": VOICE_WIDTH_ANCHORS,
        "crops": CROPS,
        "assets": {},
        "themes": {
            "c": {
                "geometry": THEME_C_GEOMETRY,
                "colors": THEME_C_COLORS,
                "voice_style": "wave",
                "voice": THEME_C_VOICE,
                "voice_width_anchors": [[1, 139], [60, 139]],
                "wallpaper": "wallpaper_c.png",
                "note": "紫色气泡 App: 顶部反诈横幅 + 底部 4 图标 Tab 栏 + 固定模糊照片壁纸; "
                        "语音气泡=12 根波形条+时长, 气泡宽度与时长无关",
            },
            "d": {
                "geometry": THEME_D_GEOMETRY,
                "colors": THEME_D_COLORS,
                "voice_width_anchors": [[1, 110], [3, 132], [6, 158], [10, 182],
                                        [20, 205], [60, 232]],
                "note": "第三方蓝气泡 IM(源 576x1280 ×0.75): 圆形头像/无尾巴/气泡内嵌时间戳/"
                        "发侧绿色双勾/蓝色发送气泡",
            },
        },
    }
    for tag, (path, t) in SOURCES.items():
        if not os.path.exists(path):
            print(f"[skip] 源视频不存在 / missing source: {path}")
            continue
        frame = grab_frame(path, t)
        h, w, _ = frame.shape
        if tag != "d":
            assert (w, h) == (432, 960), f"unexpected resolution {w}x{h} for {path}"
        for name, (x0, y0, x1, y1) in CROPS[tag].items():
            crop = frame[y0:y1, x0:x1]
            if tag == "d":
                # 576x1280 → 432x960, 与 THEME_D_* 常量同一缩放比
                crop = np.array(Image.fromarray(crop).resize(
                    (_d(x1 - x0), _d(y1 - y0)), Image.LANCZOS))
                bw, bh = _d(x1 - x0), _d(y1 - y0)
                bx, by = _d(x0), _d(y0)
            else:
                bw, bh, bx, by = x1 - x0, y1 - y0, x0, y0
            fn = f"{name}_{tag}.png"
            Image.fromarray(crop).save(OUT / fn)
            manifest["assets"][f"{name}_{tag}"] = {
                "file": fn, "box": [bx, by, bx + bw, by + bh], "size": [bw, bh],
            }
            print(f"[ok] {fn}  {bw}x{bh}  from {tag}@{t}s")
        if tag == "c":
            try:
                wp = build_wallpaper(path, C_VIEW_TOP, C_VIEW_BOTTOM)
                Image.fromarray(wp).save(OUT / "wallpaper_c.png")
                manifest["assets"]["wallpaper_c"] = {
                    "file": "wallpaper_c.png",
                    "box": [0, C_VIEW_TOP, 432, C_VIEW_BOTTOM],
                    "size": [432, C_VIEW_H],
                }
                print(f"[ok] wallpaper_c.png  432x{C_VIEW_H}  (多帧中位数重建, 固定不随内容滚动)")
            except MemoryError as e:
                # 壁纸重建要叠 95 帧, 偶发内存不足; 保留旧壁纸不影响其它主题裁取
                old = OUT / "wallpaper_c.png"
                print(f"[warn] wallpaper_c 重建内存不足, 沿用旧文件({old.exists()}): {e}")
                if old.exists():
                    manifest["assets"]["wallpaper_c"] = {
                        "file": "wallpaper_c.png",
                        "box": [0, C_VIEW_TOP, 432, C_VIEW_BOTTOM],
                        "size": [432, C_VIEW_H],
                    }
    (OUT / "assets.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {OUT}")


if __name__ == "__main__":
    main()
