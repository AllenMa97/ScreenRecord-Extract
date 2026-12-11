"""
气泡内换行合并

纯几何(CV侧)方案, 不依赖LLM: 聊天界面中一条长消息会被自动换行显示成多行,
OCR 返回的也是多行(每行带独立bbox)。组装前必须先按"同一气泡"的几何关系把
这些换行碎片合并为一条完整消息, 否则一条完整消息会被拆成多条"语义不完整"
的结果, 且后续消息的合并/时间/收发归属全被带偏。

核心原则: 同一聊天气泡 = 同一条消息。气泡内所有 OCR 行合并为一条消息,
行与行之间以字面 "\\n" 连接(前端据此还原为气泡内换行)。

三步处理:
  1. 同视觉行水平碎片预合并: OCR 可能把同一视觉行切成左右两个 bbox
     (如 "3.您的支付宝芝麻信用分多少分" + "(请您打"), 先把它们拼回一行,
     收发方向以左侧段为准, 避免右半段被误判为另一条消息。
  2. 同气泡分组: 收发方向一致/任一边缘对齐 + 水平重叠 + 垂直间距在行距
     范围内。间距超过普通行距(_BUBBLE_GAP_MAX)但在段落空行范围内
     (_BUBBLE_GAP_RELAXED)时, 用视频帧的像素验证: 两条文本行之间的竖向
     间隙是否为同一气泡的白色底(而不是两个气泡之间的墙纸), 通过才并入。
  3. 组内整条合并: 一个组(一个气泡)的所有行合并为一条消息; 界面换行截断
     的满行直接粘接(消除拆词重叠), 短行/大间距处保留为消息内换行(字面\\n)。

判定依据(几何 + 轻文本 + 像素, 全部保守, 宁可不合也不错合):
  - 收发方向一致(或任一边缘对齐), 边缘锚点对齐(容差内), 水平有重叠
  - 换行证据: 前一行是"满行"(宽度>=气泡最大宽度的 _FULL_LINE_RATIO)且
    句子未完结 → 被界面换行截断, 与下一行粘接;
  - 拆词重叠消除: 换行处可能把一个词切开, 拼接时去掉跨行重复的最多
    _MAX_OVERLAP 个字符。
"""

import re
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from src.data_types import TrackedLine, TextLine

# 聊天时间戳行: "23:53"
# 时间戳行作为气泡分隔, 不参与合并
STAMP_RE = re.compile(r"\d{1,2}:\d{2}\s*√?\s*")

_TERMINAL_PUNCT_RE = re.compile(r"[。！？!?…~；;]$")
_BUBBLE_ALIGN_TOL = 40      # 同气泡边缘对齐容差(px)
_BUBBLE_GAP_MAX = 12.0      # 普通行距上限(px): 不超过则无需像素验证
_BUBBLE_GAP_RELAXED = 70.0  # 段内空行最大间距(px): 超过必为两个气泡
_BUBBLE_GAP_OVERLAP_MAX = -8.0   # 允许的bbox重叠(px, 负gap)
_FULL_LINE_RATIO = 0.75     # 满行宽度比例
_SIDE_CONFLICT_ALIGN_TOL = 6  # 方向冲突豁免: 居中折行块两行左右边缘的最大对齐差(px)
_MAX_OVERLAP = 4            # 换行拆词最大重叠字符数
_ROW_FRAGMENT_OVERLAP = 0.7  # 同视觉行垂直重叠比例
_ROW_FRAGMENT_GAP_MAX = 40.0  # 同视觉行左右碎片最大水平间隙(px)
_ROW_FRAGMENT_LEFT_MAX = 40.0  # 右碎片左缘最多侵入左碎片右缘左侧的宽度(px), 防止滚动回看中
                               # 两条不同消息的"最新bbox"垂直重叠被误判为同行左右碎片
# 换行尾片段归属判据(见 absorb_wrap_tail_leftovers) / wrap-tail leftover:
_TAIL_MIN_LEN = 2              # 片段最短字数(更短的当噪声, 不归属)
_TAIL_MIN_DIFF = 2             # 片段与父消息的最短长度差(等长=完全重复, 由其它层处理)
_WHITE_MIN = 225            # 气泡白底判定下限: 三通道最小值
_WALLPAPER_RUN = 2          # 连续非白(墙纸)行数下限, 证明两行间存在气泡间隙
# 自适应白底阈值: 固定下限对深色墙纸够用, 但浅色墙纸会把下限越过(本次真实录屏
# 墙纸约237 > 225), 于是墙纸也被当成气泡白底 → 相邻的两条不同消息被误并成一条
# (结果里凭空多出字面 \n)。这里用"气泡白底是文本行bbox内最亮的中性色"这一先验
# 就地定标: 取两条文本行bbox内 min通道 的高分位值(≈气泡白底, 字形只是少数暗像素)
# 减去余量, 与下限取较大者作为实际白底阈值。
_WHITE_ADAPT_MARGIN = 12    # 白底阈值相对本地白底亮度的下调余量(JPEG噪声)
_WHITE_ADAPT_PCT = 90       # 本地白底亮度取文本行bbox内min通道的高分位
# 非白色卡片/气泡填充色匹配容差(各通道差)。必须小于"纯白气泡(255) vs 浅色
# 墙纸(如237)"的色差(≈18), 才能既支持彩色卡片(绿卡间隔=卡片填充色)合并,
# 又不把浅色墙纸误当填充色而错并相邻两条消息。
_BG_TOL = 12

# 收发方向判定(帧内**自适应**气泡色): 固定气泡色在真实录屏里必然失配
# (实测: 墙纸≈(237,237,237)、发出气泡≈(148,234,109)、收到气泡为纯白, 而旧
# 常量写死的是浅绿(237,252,219)), 因此改为每帧就地标定, 不依赖任何绝对色值:
#   1) 墙纸色 = 画面左右各 _SIDE_EDGE 列的中位色(气泡左右都留边距, 边缘必是墙纸);
#   2) "彩色像素" = 与墙纸色差异够大 且 色度(chroma)够高 且 不太暗 → 气泡填充色
#      或头像色斑; "中性像素" = 无彩度 且 亮度超过帧内自适应白底下限(墙纸与本地
#      白底的中点) → 纯白气泡底。绝对阈值会被H.264/JPEG压缩噪声击穿, 必须自适应。
#   3) 定侧三级优先:
#      a. 自身行带(文字上下几px)彩色占比够 → 文字嵌在彩色气泡填充里, 按重心定侧;
#      b. 文本行正上方近距(_SIDE_BAR_MAX_GAP内)有彩色块 → 是本消息的语音条
#         (绿条在转文字块上方; 更远的彩色属于上一条消息的气泡, 会污染重心, 必
#         须排除), 按色块重心定侧;
#      c. 白泡: 自身行带±近邻列内的白块贴哪侧屏幕边 = 哪侧(左右边缘间隙对比)。
#   4) 三级判据都不足 → 返回""交几何回退。**不做**任何"帧级我方色反转"式弱推断:
#      合成视频的语音转写行直接画在墙纸上(无白泡无色块), 弱推断会抢在几何法
#      之前给出随机方向(实测其答案随压缩格式翻转)。
_SIDE_LOOKUP = 70           # 采样带: 文本行上方延伸高度(就近色块搜索上界)
_SIDE_DOWN = 4              # 采样带: 文本行下方延伸高度
_SIDE_EDGE = 8              # 墙纸估计: 画面左右各取多少列
_SIDE_WALL_TOL = 24         # 前景判据: 与墙纸色的合计通道差下限
_SIDE_CHROMA = 28           # 彩色判据: 通道极差(min~max)下限
_SIDE_DARK_MAX = 150        # 彩色判据: 通道最大值下限(排除暗色/字形像素)
_SIDE_NEUTRAL_MIN = 240     # 中性判据: 通道最小值下限(纯白气泡底)
_SIDE_OWN_PAD_Y = 6         # 自身行带: 文本行上下外扩(彩色气泡填充就贴着文字)
_SIDE_OWN_MIN_RATIO = 0.05  # 自身行带彩色占比下限: 达到即按重心定方向(最可信)
_SIDE_BAR_MAX_GAP = 20      # 语音条判据: 语音条底缘距文本行顶的最大间隙(再远就
                            # 是上一条消息的气泡, 会污染重心, 必须排除)
_SIDE_BAR_JOIN_GAP = 6      # 语音条判据: 块内行间彩色中断容忍(JPEG噪声)
_SIDE_BAR_MIN_PIX = 100     # 语音条判据: 色块彩色像素总数下限
_SIDE_MIN_NEUTRAL_RATIO = 0.02  # 中性像素占列窗面积下限: 达到才用白块定侧
_SIDE_NEUTRAL_SPAN = 40     # 白块统计: 文本行左右各取多少px(气泡白底紧贴文字)
_SIDE_NEUTRAL_EDGE_MARGIN = 0.08    # 白块左右边缘间隙差下限(占宽度比例):
                                    # 气泡白底总贴着自己那一侧的屏幕边, 对比
                                    # 白块到左右屏幕边的间隙即可定侧(比"白块
                                    # 重心 vs 帧中线"对满宽气泡稳健得多)。


def classify_side(bbox, roi_width: int, center_margin: int = 20,
                  chat_enabled: bool = True) -> str:
    """
    按气泡水平位置分类收发。

    微信/QQ等聊天界面中: 我方消息气泡靠右, 对方消息气泡靠左。
    依据"左右留白对比": 文本bbox距左边缘更近→左侧气泡→[收];
    距右边缘更近→右侧气泡→[发]; 居中(两侧留白接近)→不标记。

    返回: "发" / "收" / ""
    """
    if not chat_enabled or not bbox or len(bbox) < 4:
        return ""
    if roi_width <= 0:
        return ""
    x1, _, x2, _ = bbox
    left_gap = x1                       # 距左边缘距离
    right_gap = roi_width - x2          # 距右边缘距离
    m = center_margin
    if right_gap + m < left_gap:
        return "发"
    if left_gap + m < right_gap:
        return "收"
    return ""


def _wall_color(frame) -> np.ndarray:
    """估计画面墙纸色: 取左右各 _SIDE_EDGE 列的中位色(逐通道)。

    聊天气泡左右都留边距, 屏幕最左/最右几列在任何一行都落在墙纸上, 不会
    落在气泡或卡片上; 用中值抗JPEG噪声。
    """
    h, w = frame.shape[:2]
    e = max(1, min(_SIDE_EDGE, w // 2))
    band = np.concatenate([frame[:, :e].reshape(-1, 3),
                           frame[:, w - e:].reshape(-1, 3)], axis=0)
    return np.median(band.astype(np.int16), axis=0)


def _foreground_masks(region: np.ndarray, wall: np.ndarray,
                      white_min: float = _SIDE_NEUTRAL_MIN):
    """把区域像素分为"彩色前景"(气泡填充色/头像)与"中性前景"(纯白气泡底)。

    彩色 = 与墙纸差异够大 且 色度够高 且 不太暗; 中性 = 无彩度 且 足够亮。
    中性**不要求**与墙纸差异大: 白底下限(帧内自适应, 见 _pixel_side_on_frame
    的 c 判据)取墙纸与本地白底的中点, 本身已保证与墙纸分离; 若再要求与墙纸
    差异>=24, H.264把白泡压暗到240-243时(与墙纸差<24)白块证据会整个消失。

    white_min 可传帧内自适应的白底下限(见 _pixel_side_on_frame 的 c 判据):
    绝对阈值240恰卡在墙纸(237)与白泡(255)之间, H.264解码噪声会把白泡像素
    拉到240以下使白块证据消失(JPEG存档帧无此问题, 同一帧中性像素可差数百倍)。
    """
    reg = region.astype(np.int16)
    dw = (np.abs(reg[:, :, 0] - wall[0]) + np.abs(reg[:, :, 1] - wall[1])
          + np.abs(reg[:, :, 2] - wall[2]))
    mx = reg.max(axis=2)
    mn = reg.min(axis=2)
    colorful = ((dw >= _SIDE_WALL_TOL) & (mx >= _SIDE_DARK_MAX)
                & ((mx - mn) >= _SIDE_CHROMA))
    neutral = ((mx - mn) < _SIDE_CHROMA) & (mn >= white_min)
    return colorful, neutral


def pixel_classify_side(line: TrackedLine,
                        frame_provider: Callable[[int], Optional[object]]) -> str:
    """按**帧内自适应**气泡色判定收发(右=发 / 左=收)。

    适用场景:
      气泡几乎占据整行宽度、文字靠边放置的聊天界面, 此时文本bbox的左右留白
      无法反映气泡归属侧, 几何法(左右留白对比)失效, 必须看气泡填充色。

    做法(不依赖任何写死的绝对色值, 每帧就地标定):
      a. 自身行带彩色占比够 → 文字嵌在气泡填充色里(绿泡), 按重心定方向;
      b. 文本行正上方近距内有彩色块 → 本消息的语音条, 按色块重心定方向
         (更远的彩色是上一条消息的气泡, 不纳入);
      c. 白泡: 自身行带±近邻列内的白块贴哪侧屏幕边 = 哪侧(左右边缘间隙对比);
      判据不足 → 返回 ""(调用方回退几何法)。
      注意**不做**"帧级我方色反转"之类的弱推断: 合成视频的语音转写行直接画在
      墙纸上(无白泡无色块), 任何弱推断都会抢在几何法之前给出错误方向。

    帧坐标说明:
      bbox为ROI坐标, frame_provider返回的也是ROI裁剪帧, 两者直接对应。
    """
    if frame_provider is None or line is None:
        return ""
    bbox = _pos(line)
    if not bbox or len(bbox) < 4:
        return ""
    # 首次出现帧常常是"刚从ROI底边滚入"的残帧(行被裁半, 自身行带全是墙纸),
    # 像素证据不足。首帧判据不足时回退尝试后续观测帧(行完整可见后判定才可信),
    # 仍无证据才交回几何法。
    candidates = [(line.first_seen_frame, bbox)]
    if line.last_seen_frame != line.first_seen_frame:
        candidates.append((line.last_seen_frame, line.bbox))
    obs = list(getattr(line, "observations", None) or [])
    for o in reversed(obs):
        candidates.append((o.frame_id, o.bbox))
    seen_fids = set()
    for fid, bb in candidates[:8]:
        if fid in seen_fids or not bb or len(bb) < 4:
            continue
        seen_fids.add(fid)
        side = _pixel_side_on_frame(line, fid, bb, frame_provider)
        if side:
            return side
    return ""


def _pixel_side_on_frame(line: TrackedLine, fid: int, bbox,
                         frame_provider) -> str:
    """在指定帧上按自适应气泡色判定收发(单帧, 无回退), 无证据返回 ""。"""
    frame = frame_provider(fid)
    if frame is None or frame.size == 0:
        return ""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    wall = _wall_color(frame)

    def _decide(col) -> str:
        xs = np.nonzero(col)[1]
        if xs.size == 0:
            return ""
        return "发" if xs.mean() > w / 2 else "收"

    # a. 自身行带: 文字嵌在彩色气泡填充里(绿泡内的文本行) / 或嵌在白泡里(c用)
    oytop = max(0, y1 - _SIDE_OWN_PAD_Y)
    oybot = min(h, y2 + _SIDE_OWN_PAD_Y)
    if oybot > oytop:
        own, _ = _foreground_masks(frame[oytop:oybot], wall)
        if own.sum() >= _SIDE_OWN_MIN_RATIO * own.size:
            return _decide(own)
        # c. 白泡: 白块贴哪侧屏幕边 = 哪侧。对比白块左右边缘到屏幕边的间隙,
        #    间隙差够大才表态(2%/98%分位抗零散白点)。白底下限按帧自适应:
        #    取列窗内min通道的90分位≈本地白底亮度, 与墙纸亮度取中点 —— 绝对
        #    阈值240会被H.264解码噪声击穿(白泡像素跌到240以下), 中点阈值对
        #    JPEG/H.264两种压缩都稳。
        cx1 = max(0, x1 - _SIDE_NEUTRAL_SPAN)
        cx2 = min(w, x2 + _SIDE_NEUTRAL_SPAN)
        win = max(1, (cx2 - cx1) * (oybot - oytop))
        if cx2 > cx1:
            win_min = frame[oytop:oybot, cx1:cx2].min(axis=2).astype(np.int16)
            local_white = float(np.percentile(win_min, 90))
            wall_lvl = float(np.mean(wall))
            thr = wall_lvl + max(6.0, (local_white - wall_lvl) * 0.5)
            _, neutral_own = _foreground_masks(frame[oytop:oybot], wall,
                                               white_min=thr)
            if int(neutral_own.sum()) >= _SIDE_MIN_NEUTRAL_RATIO * win:
                nxs = np.nonzero(neutral_own[:, cx1:cx2])[1] + cx1
                if nxs.size:
                    gap_l = float(np.percentile(nxs, 2))
                    gap_r = w - float(np.percentile(nxs, 98))
                    if (abs(gap_l - gap_r) >= _SIDE_NEUTRAL_EDGE_MARGIN * w):
                        return "收" if gap_l < gap_r else "发"

    # b. 就近色块: 文本行正上方近距内的彩色块 = 本消息的语音条(转文字块上方);
    #    更远的彩色属于上一条消息的气泡, 会污染重心, 不纳入。
    ytop = max(0, y1 - _SIDE_LOOKUP)
    ybot = min(h, y2 + _SIDE_DOWN)
    if ybot > ytop:
        colorful, _ = _foreground_masks(frame[ytop:ybot], wall)
        counts = colorful.sum(axis=1)
        # 从文本行顶向上找第一段彩色行: 允许 _SIDE_BAR_MAX_GAP 的空隙起步
        # 索引必须钳在 counts 长度内, 因为 slice 实际高度 ybot-ytop 可能远
        # 小于 _SIDE_LOOKUP(当 y1 靠近画面上沿时); Agent 3 写此段时未钳位,
        # 在小 slice(如 smoke 合成视频 5/34px) 上直接 IndexError。
        # / Clamp i into slice bounds, since the actual slice height ybot-ytop
        # may be much smaller than _SIDE_LOOKUP (when y1 is near the frame top).
        start = None
        gap = 0
        # L238 循环起点原来直接 y1-ytop-1, 但这可能 >= counts.size
        lo = min(y1 - ytop - 1, counts.size - 1)
        if lo < 0:
            lo = 0
        for i in range(lo, -1, -1):
            if counts[i] > 0:
                start = i
                break
            gap += 1
            if gap > _SIDE_BAR_MAX_GAP:
                break
        if start is not None:
            total = 0
            miss = 0
            end = start
            # L249 正向遍历也可能越 count.size 上界(因为 start 是彩色带底,
            # 带顶可能超出 slice 起点), 同样钳到 counts.size。
            for i in range(start - 1, -1, -1):
                if counts[i] > 0:
                    total += int(counts[i])
                    miss = 0
                    end = i
                else:
                    miss += 1
                    if miss > _SIDE_BAR_JOIN_GAP:
                        break
            if total >= _SIDE_BAR_MIN_PIX:
                return _decide(colorful[end:start + 1])
    return ""


def classify_side_line(line: TrackedLine, roi_width: int,
                       center_margin: int = 20, chat_enabled: bool = True,
                       frame_provider: Callable[[int], Optional[object]] = None) -> str:
    """收发判定(像素优先, 几何回退)。

    1. 有帧提供器且能采到气泡填充色 → 按颜色判定(绿=发/白=收);
    2. 无像素证据(非全宽气泡布局/截图内容/无帧) → 回退 classify_side 的
       左右留白几何法。

    返回: "发" / "收" / ""
    """
    if not chat_enabled or line is None:
        return ""
    s = pixel_classify_side(line, frame_provider)
    if s:
        return s
    return classify_side(_pos(line), roi_width, center_margin, True)


# ---------------------------------------------------------------------------
# 居中系统提示过滤 / Centered system-prompt filtering
# ---------------------------------------------------------------------------
# 真实聊天录屏里消息之间不可避免会穿插**系统提示**: 居中、小号、灰色、无气泡,
# 文本形如 "10:23"、"对方撤回了一条消息"、"以下为新消息"、
# "你已添加对方为好友，现在可以开始聊天"。这类行不是聊天消息, 若被当作消息输出
# 会: (a) 污染收发方向判定(居中文本几何法返回空方向, 却仍占一个输出行);
# (b) 占用滚动去重的 seen 索引, 干扰后续正文; (c) 让输出行数虚高。
#
# 判据(保守, 宁可不滤也不错滤):
#   1. 聊天界面开启(否则无收发方向可言, 不做过滤);
#   2. 水平居中(左右留白接近)且几何法判不出方向(classify_side == "", 即不贴左/右);
#   3. 文本命中已知系统模式, 或"文本足够短(<= _SYS_MAX_LEN 字)且行足够窄
#      (< _SYS_MAX_WIDTH_RATIO × ROI 宽)"。窄行限定是必需的: 宽气泡的折行会铺满
#      ROI, 左右留白几乎相等 → 判不出方向且中心贴 ROI 中心, 会把正文当系统提示删掉。
# 正常聊天消息都在左/右气泡里(有明确方向), 因此不会被误杀; HH:MM 时间分隔条由
# STAMP_RE 单独处理(消息时间关联需要它们), 不在此丢弃。
# / Real recordings inevitably interleave centered system prompts (small, gray, no
# bubble). They are not chat messages: emitting them would pollute side detection
# and scroll de-duplication and inflate the output line count. Criteria are
# conservative: horizontally centered AND no side by classify_side AND (known
# system pattern OR short text). Normal messages sit in left/right bubbles and
# thus keep an explicit side, so they are never dropped; HH:MM dividers are
# handled by STAMP_RE (needed for message timestamps) and never dropped here.
_SYS_CENTER_TOL = 0.08      # 居中容差(ROI宽度比例, 与时间分隔条同口径)
_SYS_MAX_LEN = 20           # "无方向 + 居中"时的短文本上限(字符数)
_SYS_MAX_WIDTH_RATIO = 0.35  # 短文本捷径只认"窄行": 行宽占 ROI 宽度达到此比例
                            # 即判为气泡折行(见 is_centered_system_prompt 说明)
# 已知系统提示模式(保守列举, 只收录明确的系统提示措辞)
SYSTEM_PROMPT_RE = re.compile(
    r"撤回"                     # 对方撤回了一条消息 / 你撤回了一条消息
    r"|以下为新消息"            # 以下为新消息
    r"|你已添加"                # 你已添加对方为好友，现在可以开始聊天
    r"|已添加.*好友"
    r"|以上是打招呼"
    r"|开启了朋友验证"
    r"|通过了.*验证"            # 对方通过了你的朋友验证请求
    r"|朋友验证请求"            # 发送朋友验证请求，对方验证通过后，才能聊天
    r"|验证通过后"
    r"|对方正在输入"
)


def _is_horizontally_centered(bbox, roi_width: int,
                              tol_ratio: float = _SYS_CENTER_TOL) -> bool:
    """文本行是否水平居中(居中容差按 ROI 宽度比例)。roi_width<=0 无从判断 → False。"""
    if not bbox or len(bbox) < 4 or roi_width <= 0:
        return False
    x1, _, x2, _ = bbox
    cx = (x1 + x2) / 2.0
    return abs(cx - roi_width / 2.0) <= tol_ratio * roi_width


def is_centered_system_prompt(text: str, bbox, roi_width: int,
                              center_margin: int = 20,
                              chat_enabled: bool = True) -> bool:
    """该文本行是否为"居中的系统提示"(不应作为聊天消息输出)。

    判据(全部满足):
      1. 聊天界面开启;
      2. 水平居中且几何法判不出收发方向(classify_side=="", 即不贴左/右);
      3. 文本命中已知系统模式(含"撤回"/"以下为新消息"/"你已添加"等),
         或"足够短 **且** 足够窄"(短文本捷径)。
    HH:MM 时间分隔条由 STAMP_RE 处理, 这里一律返回 False(不得误丢时间条)。

    为什么短文本捷径还要看行宽: **宽气泡的折行会横向铺满 ROI**, 其左右留白差可
    小到几个像素 → classify_side 判不出方向, 水平中心又天然贴着 ROI 中心 → 前两条
    判据全部满足, 单靠"居中 + 短"就把正文折行当系统提示删掉了(实测 video4 GT#12:
    头/中折行宽占比 0.542/0.528, 左右留白 129/135, 13/15 字, 整条长消息只剩尾行
    幸存)。真居中系统提示是**窄**灰字(如"星期一"占比约 0.13), 不受影响; 措辞明确
    的长系统提示走 SYSTEM_PROMPT_RE, 也不受行宽守卫影响。
    / Wide bubbles wrap to lines that span most of the ROI, so their left/right
    gaps nearly match: side detection yields "" and the horizontal center lands on
    the ROI center. "Centered AND short" alone therefore deleted real message
    bodies. The short-text shortcut now additionally requires a narrow line;
    known system wordings still match via SYSTEM_PROMPT_RE regardless of width.
    """
    if not chat_enabled or roi_width <= 0:
        return False
    t = (text or "").strip()
    if not t or STAMP_RE.fullmatch(t):
        return False
    if classify_side(bbox, roi_width, center_margin, True):
        return False            # 有明确收发方向 → 正常消息, 不滤
    if not _is_horizontally_centered(bbox, roi_width):
        return False
    if SYSTEM_PROMPT_RE.search(t):
        return True             # 措辞明确的系统提示: 与行宽无关, 直接剔除
    x1, _, x2, _ = bbox
    if (x2 - x1) / float(roi_width) >= _SYS_MAX_WIDTH_RATIO:
        return False            # 宽行 = 气泡折行, 不是居中系统提示
    return len(t) <= _SYS_MAX_LEN


def drop_out_of_bubble_lines(lines: List[TrackedLine], frame_bubbles,
                             roi_width: int, center_margin: int = 20,
                             chat_enabled: bool = True,
                             frame_provider=None
                             ) -> Tuple[List[TrackedLine], int]:
    """剔除"帧内有气泡布局、但自身不在任何气泡内且判不出收发"的行。

    对应 AiServer 解析链路的原则: 消息必须挂在一个气泡框上, 框外的行不进入
    任何消息。居中的平台提示(防诈骗/亲密度等)没有气泡框, 若不按此规则过滤,
    关键词表没覆盖到的措辞会散成多条假消息。

    保守三条件, 只删高置信度的"框外居中行":
      1. 该行首帧的气泡数 >= 2(单框/零框不足以证明布局完整, YOLO 召回有限);
      2. 行中心不在任何气泡框内;
      3. 像素 + 几何都判不出收发(classify_side_line 返回 "")。
    时间分隔条一律保留(消息时间关联需要它们), 宽行(气泡折行)通常判得出方向
    或落在气泡内, 不受影响。

    返回 (保留行, 剔除数)。
    """
    if not lines or frame_bubbles is None or roi_width <= 0:
        return list(lines), 0
    kept: List[TrackedLine] = []
    dropped = 0
    for line in lines:
        text = (line.text or "").strip()
        if not text or STAMP_RE.fullmatch(text):
            kept.append(line)
            continue
        try:
            bubbles = frame_bubbles(int(line.first_seen_frame or 0)) or []
        except Exception:
            bubbles = []
        if len(bubbles) < 2:
            kept.append(line)
            continue
        x1, y1, x2, y2 = _pos(line)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        inside = any(bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]
                     for bb, *_ in bubbles if bb and len(bb) >= 4)
        if inside:
            kept.append(line)
            continue
        if classify_side_line(line, roi_width, center_margin,
                              chat_enabled, frame_provider):
            kept.append(line)
            continue
        dropped += 1
    return kept, dropped


def drop_system_prompts(lines: List[TrackedLine], roi_width: int,
                        center_margin: int = 20, chat_enabled: bool = True
                        ) -> Tuple[List[TrackedLine], int]:
    """从跟踪行中剔除居中的系统提示文本 / drop centered system prompts.

    返回: (保留的跟踪行, 被剔除数)。无系统提示时原样返回, 零副作用。
    """
    if not lines:
        return list(lines), 0
    kept: List[TrackedLine] = []
    dropped = 0
    for line in lines:
        if is_centered_system_prompt(line.text, _pos(line), roi_width,
                                     center_margin, chat_enabled):
            dropped += 1
            continue
        kept.append(line)
    return kept, dropped


# ---------------------------------------------------------------------------
# App 界面装饰行过滤 / App UI-chrome filtering (CV 卡片区域检测)
# ---------------------------------------------------------------------------
# 真实录屏的聊天区里, 除了消息气泡还固定贴着 **App 自身的界面元素**: 顶部防诈骗
# 横幅、运营卡片("上传真实头像即可获得5金币奖励"/"领取")、对方资料卡片("年龄：
# 26岁"/"你们相距1km")、亲密度提示条、底部输入框引导文案("真诚的回复, 更能感受到
# 你的真心~")。这些文字被 OCR 正常读出, 却既不是"收"也不是"发"的聊天内容 —— 一旦
# 输出就是纯假阳性(实测 video4: 22 行里占 8 行, 精确率被压到 0.619)。
#
# 为什么不用文本黑名单: 每个 App、每次运营活动的措辞都不同, 枚举不完, 且容易误杀
# 正文(用户完全可能在聊天里打出"领取""年龄：26岁")。因此改走 CV, 抓它们共同的
# **形态**: 一块横向几乎铺满 ROI 的平坦色面板; 而消息气泡宽度 <= 0.6 ROI 且贴在
# 左/右某一侧, 墙纸本身则不构成"贴出来的一块"(与外侧无台阶)。
#
# 判据(全部满足才滤, 保守取向 = 宁可漏滤也不错滤正文):
#   1. 由文本行带向上/下两遍扩展(相邻行中位色平滑 + 与面板色同色)得到面板矩形;
#      矩形不得铺满整帧(否则参考色就是墙纸本身), 高度也不得超过 _PANEL_MAX_H ×
#      ROI 高 → 拦住"照片墙纸上凑出来的高假面板";
#   2. 在**整块面板高度**上取列中位色, 与多数色同色的列占比 >= _PANEL_MIN_FLAT
#      → 拦住"宽发送气泡"(气泡只占 ROI 宽的一部分, 气泡外的列是墙纸);
#   3. **主判据**: 面板上/下边界外探 _PANEL_EDGE_PROBE 行的窗口里, 行中位色与面板
#      色的最大色差 >= _PANEL_EDGE_MIN → 面板是从背景里"贴出来的一块"。照片墙纸
#      上的真消息行也会因局部亮度渐变凑出一个"面板", 但它没有台阶(实测 video4:
#      卡片/横幅/输入条台阶 131~238, 真消息行 36~58);
#   4. 面板矩形内与面板色同色的像素占比 >= _PANEL_FLAT_RATIO
#      → 排除整屏照片/截图(列中位色可能平坦, 矩形内却布满细节)。
# 判据 1 与 2 各自拦一类实测假阳性, 缺一不可(标定见两常量的注释)。
# 时间分隔条(STAMP_RE)一律不滤: 消息时间关联需要它们。判定在"首帧+末帧"这对
# 位移最大的观测上取**全票一致**(装饰块静止, 真消息滚动), 任一帧否决即保留。
# / Fixed app furniture (anti-fraud banner, promo/profile cards, intimacy strip,
# input-box hint) is OCR'd exactly like chat text but is neither sent nor
# received, so emitting it is pure false positive. Text blacklists can't
# enumerate it (wording varies per app/campaign) and risk killing real bodies,
# so we detect the shared visual shape instead: a flat panel spanning nearly the
# whole ROI width. All four criteria must hold; #1 and #2 each rule out one
# measured false-positive class (tall wallpaper pseudo-panel / wide send bubble)
# that the edge step alone cannot. HH:MM/weekday dividers are never dropped.
_PANEL_BAND_PAD = 4       # 行带上下外扩(px): 取面板填充色的采样带
_PANEL_MIN_FLAT = 0.70    # 面板同色列占比下限(容忍卡内头像/按钮等非平坦元素)。
                          # 实测界面卡片/横幅/输入条 0.75~0.98, 而**白色发送气泡**
                          # 只有 0.61(气泡宽 / ROI 宽) —— 白气泡对白卡片时台阶、
                          # 矩形内平坦度、与墙纸的色差全部失效, 这是唯一可分维度。
                          # 阈值必须卡在两者之间, 定 0.60 会放行气泡。
_PANEL_FLAT_TOL = 14      # "同色"判据: 与面板参考色的最大通道差。必须小于
                          # "白气泡255 vs 浅墙纸237"的对比(18), 否则气泡与墙纸
                          # 会被并成同一块面板, 真消息整片被误滤。
_PANEL_SMOOTH = 10        # 面板垂直扩展(第一遍): 相邻行中位色突变超过此值即为面板
                          # 边界。用"相邻行平滑"而非只用"与单一参考色同色", 才能
                          # 吃掉**竖向渐变**的横幅(实测防诈骗横幅: 与参考色比只在
                          # 文本行带内成立, 面板被截成 27 行高, 列中位全被字形带偏)。
_PANEL_MAX_H = 0.25       # 面板高度上限(占 ROI 高度): 卡片/横幅/提示条都是矮块,
                          # 聊天区本身(墙纸)高度远超此值。实测真装饰块 0.03~0.22,
                          # 而照片墙纸上凑出的假面板 0.21~0.63。这类假面板若上边界
                          # 正好紧贴一张真卡片, 台阶量到的是"墙纸 vs 卡片"(实测
                          # video3 真消息「收到」ph=0.51 edge=130, 判据 3 拦不住),
                          # 只有高度上限能拦住。定 0.55 会放行。
_PANEL_SCAN = 260         # 面板垂直扩展的最大搜索距离(px, 上/下各一次)
_PANEL_EDGE_PROBE = 24    # 边界外探多少行取外侧背景色(窗口, 取窗口内最大色差)。
                          # 取窗口而非单行、且窗口要够宽, 因为界面块常是**叠层**
                          # 的: 实测底部输入条 = 灰色带(y1038-1049)+白色输入框
                          # (y1050+), 只探紧邻的 12 行会整段落在灰色带里(edge=29),
                          # 探到 24 行才够到上方的深色聊天区(edge=172)。
_PANEL_EDGE_MIN = 60      # 边界台阶最小色差: 这是**主判据**。实测界面卡片/横幅/
                          # 输入条与外侧背景的台阶为 131~238, 而照片墙纸上的真消息
                          # 行(局部亮度渐变造成的假面板)台阶只有 36~58。
_PANEL_FLAT_RATIO = 0.50  # 面板矩形内同色像素占比下限(排除照片/截图)


def _longest_run(mask) -> int:
    """布尔序列里最长连续 True 段的长度。"""
    best, cur = 0, 0
    for v in mask:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return best


def _panel_probe(frame, bbox) -> Optional[dict]:
    """量出该文本行所在"水平色块"(面板)的形态指标。判据与调试共用。

    两遍法(先定垂直范围, 再量横向跨度): 直接在文本行带里取"每列中位色"会被
    **字形**污染 —— 密集中文行的笔画能占到行带一半以上的行, 列中位落到字色上
    (实测 video4 防诈骗横幅首行: 平坦列占比只有 0.66, 最长连续跨度只剩 0.06)。
    改成先框出面板矩形(行中位抗字形污染; "相邻行平滑"+"与面板色同色"两遍扩展,
    分别吃掉**竖向渐变**与面板内部的跳变行), 再在**整块面板高度**上取列中位,
    字形占比被摊薄, 列背景色才干净。

    返回 None 表示帧太小、或 bbox 落在帧外(坐标系不匹配)而无从判定。
    """
    h, w = frame.shape[:2]
    if h < 16 or w < 16:
        return None
    _, y1, _, y2 = bbox
    # bbox 整体落在帧外 = 坐标系不匹配(自适应ROI在预热结束时挪原点/改高度, 旧帧
    # 的 bbox 是另一版 ROI 的局部坐标)。此时若照常 clamp, 会把"帧底最后一两行"
    # 当成该文本行的面板并给出**自信的错误判定**(实测: 输入框引导文案 y=1064 越界
    # 后被 clamp 到 808 高帧的底部, 连带把 y=967 的真消息一起判成卡片)。宁可放过。
    if int(y2) < 0 or int(y1) > h - 1:
        return None
    by1 = max(0, min(h - 2, int(y1) - _PANEL_BAND_PAD))
    by2 = max(by1 + 1, min(h, int(y2) + _PANEL_BAND_PAD))

    wy1 = max(0, by1 - _PANEL_SCAN)
    wy2 = min(h, by2 + _PANEL_SCAN)
    row_med = np.median(frame[wy1:wy2].astype(np.int16), axis=1)   # (n,3)
    jump = np.abs(np.diff(row_med, axis=0)).max(axis=1)            # (n-1,)
    pt = by1 - wy1
    while pt - 1 >= 0 and jump[pt - 1] <= _PANEL_SMOOTH:
        pt -= 1
    pb = by2 - 1 - wy1
    while pb < jump.size and jump[pb] <= _PANEL_SMOOTH:
        pb += 1

    # 第二遍(同色扩展): 平滑扩展可能停在面板**内部**的渐变/圆角行上 —— 实测
    # 底部输入条面板从 y=1038 起, 却在 1050 处因内部跳变停下, 外探窗口整段落在
    # 白条里量不到台阶(edge 只有 29)。再按"行中位色与面板色同色"补一次扩展。
    n_rows = row_med.shape[0]
    ref0 = np.median(np.median(frame[wy1 + pt:wy1 + pb + 1].astype(np.int16),
                               axis=0), axis=0)
    while pt - 1 >= 0 and np.abs(row_med[pt - 1] - ref0).max() <= _PANEL_FLAT_TOL:
        pt -= 1
    while pb + 1 < n_rows and \
            np.abs(row_med[pb + 1] - ref0).max() <= _PANEL_FLAT_TOL:
        pb += 1
    pt_abs, pb_abs = wy1 + pt, wy1 + pb

    rect = frame[pt_abs:pb_abs + 1].astype(np.int16)
    col_med = np.median(rect, axis=0)
    ref = np.median(col_med, axis=0)
    flat_col = np.abs(col_med - ref).max(axis=1) <= _PANEL_FLAT_TOL
    edge = 0.0
    for lo, hi in ((pt_abs - _PANEL_EDGE_PROBE, pt_abs - 1),
                   (pb_abs + 1, pb_abs + _PANEL_EDGE_PROBE)):
        lo, hi = max(0, lo), min(h - 1, hi)
        if lo > hi:
            continue                      # 面板贴到帧边, 该侧无外侧可比
        band = np.median(frame[lo:hi + 1].astype(np.int16), axis=1)   # (n,3)
        edge = max(edge, float(np.abs(band - ref).max()))
    run_len = _longest_run(flat_col)
    return {"h": h, "w": w, "pt": pt_abs, "pb": pb_abs,
            "ref": ref,
            "frac": float(flat_col.mean()),
            "run": run_len / float(w),
            "edge": edge,
            "ratio": float((np.abs(rect - ref).max(axis=2)
                            <= _PANEL_FLAT_TOL).mean())}


def _ui_chrome_on_frame(fid: int, bbox, frame_provider) -> bool:
    """单帧判定: 该文本行是否落在"整宽平坦面板"(= App 界面装饰块)上。

    帧坐标说明: bbox 为 ROI 坐标, frame_provider 返回的也是 ROI 裁剪帧。
    """
    frame = frame_provider(fid)
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    p = _panel_probe(frame, bbox)
    if p is None:
        return False
    h = p["h"]
    if p["pt"] <= 0 and p["pb"] >= h - 1:
        return False                # 铺满整帧 = 墙纸本身, 不是卡片
    if (p["pb"] - p["pt"] + 1) > _PANEL_MAX_H * h:
        return False                # 太高 = 整个聊天区, 不是卡片
    if p["frac"] < _PANEL_MIN_FLAT:
        return False                # 横向不够整宽平坦 = 气泡(只占一侧)
    if p["edge"] < _PANEL_EDGE_MIN:
        return False                # 与外侧背景无台阶 = 墙纸上的普通文字行
    return p["ratio"] >= _PANEL_FLAT_RATIO


def is_ui_chrome_line(line: TrackedLine, frame_provider,
                      chat_enabled: bool = True) -> bool:
    """该跟踪行是否为 App 界面装饰文案(横幅/运营卡片/资料卡片/输入框引导)。

    换帧复判取**全票一致**: 界面装饰块是静止的, 首帧与末帧(位移最大的一对观测)
    必然落在同一块面板上; 真消息会随滚动移动, 至多个别帧恰好滚进卡片区域。任一
    候选帧判"非面板"即返回 False —— 宁可漏滤也不错滤正文。只有一个观测帧时无从
    复判, 采信该帧。
    / Unanimous vote across the max-displacement frame pair: furniture is static,
    real messages scroll. Any non-panel frame vetoes the drop.
    """
    if not chat_enabled or frame_provider is None or line is None:
        return False
    t = (line.text or "").strip()
    if not t or STAMP_RE.fullmatch(t):
        return False                # 时间分隔条不滤(消息时间关联需要)
    bbox = _pos(line)
    if not bbox or len(bbox) < 4:
        return False
    candidates = [(line.first_seen_frame, bbox)]
    if line.last_seen_frame != line.first_seen_frame:
        candidates.append((line.last_seen_frame, line.bbox))
    for o in reversed(list(getattr(line, "observations", None) or [])):
        candidates.append((o.frame_id, o.bbox))

    seen = set()
    evaluated = 0
    for fid, bb in candidates:
        if fid in seen or not bb or len(bb) < 4:
            continue
        seen.add(fid)
        evaluated += 1
        if not _ui_chrome_on_frame(fid, bb, frame_provider):
            return False            # 有一帧不在面板上 → 不是静止装饰块
        if evaluated >= 2:
            return True             # 换帧复判仍成立 → 静止装饰块
    return evaluated > 0


_COMPOSER_PROMPT_RE = re.compile(r"真诚的回复[，,、]?更能感受到你的真心[~～。！!]*")


def _has_panel_role(text: str) -> bool:
    """Known UI copy may corroborate a panel-shaped region."""
    compact = re.sub(r"\s+", "", text)
    return bool(_COMPOSER_PROMPT_RE.fullmatch(compact) or (
        compact.startswith("一切以") and "均为诈骗" in compact and "举报" in compact
    ))


def drop_ui_chrome(lines: List[TrackedLine], frame_provider,
                   chat_enabled: bool = True,
                   bubble_frame_provider=None
                   ) -> Tuple[List[TrackedLine], List[str]]:
    """过滤有界面文案与面板形态双重证据的装饰行。

    返回: (保留的跟踪行, 被剔除行的文本列表)。无帧提供器/非聊天界面时原样返回。

    bubble_frame_provider: 可选, provider(fid) -> [(bbox, side)]。行中心落在
    YOLO 气泡框内 = 这是聊天消息, 直接保留。深色主题下气泡填充是浅色大色块、
    与墙纸台阶很大, 面板形态判据会把**整条长消息气泡**误判成界面卡片
    (实测一次性误删 25 条正文), YOLO 气泡框是比颜色/台阶更可靠的反证。
    """
    if not lines or frame_provider is None or not chat_enabled:
        return list(lines), []
    kept: List[TrackedLine] = []
    dropped: List[str] = []
    for line in lines:
        if not _has_panel_role(line.text or ""):
            kept.append(line)
            continue
        if bubble_frame_provider is not None and _inside_yolo_bubble(
                line, bubble_frame_provider):
            kept.append(line)
            continue
        if is_ui_chrome_line(line, frame_provider, chat_enabled):
            dropped.append((line.text or "").strip())
            continue
        kept.append(line)
    return kept, dropped


def _inside_yolo_bubble(line: TrackedLine, bubble_frame_provider) -> bool:
    """该行中心是否落在其首次出现帧的某个YOLO气泡框内 = 是聊天消息。"""
    fid = getattr(line, "first_seen_frame", None)
    if not fid:
        return False
    try:
        bubbles = bubble_frame_provider(fid)
    except Exception:
        return False
    return bool(bubbles) and _bubble_box_of(_pos(line), bubbles) is not None


def ends_sentence(text: str) -> bool:
    """以终止标点结尾 → 句子完结"""
    return bool(_TERMINAL_PUNCT_RE.search((text or "").strip()))


def _bubble_anchor(side: str, bbox) -> Tuple[str, int]:
    """气泡对齐锚点: 收(左气泡)锚左边缘x1, 发(右气泡)锚右边缘x2。"""
    x1, _, x2, _ = bbox
    if side == "收":
        return "left", x1
    if side == "发":
        return "right", x2
    return "", 0


def _pos(line: TrackedLine) -> Tuple[int, int, int, int]:
    """排序/几何用bbox: 优先首次出现位置(保持全屏捕获开场的顺序), 无则回退最新位置。"""
    return line.first_bbox or line.bbox


def _merged_line(buf: List[TrackedLine], text: str) -> TrackedLine:
    """用一组行构造合并后的 TrackedLine(bbox取并集)"""
    x1 = min(_pos(l)[0] for l in buf)
    y1 = min(_pos(l)[1] for l in buf)
    x2 = max(_pos(l)[2] for l in buf)
    y2 = max(_pos(l)[3] for l in buf)
    total_len = sum(len(l.text or "") for l in buf) or 1
    conf = sum((l.confidence or 0.0) * len(l.text or "") for l in buf) / total_len
    first, last = buf[0], buf[-1]
    merged_bbox = (x1, y1, x2, y2)
    return TrackedLine(
        line_id=f"merged:{first.line_id}",
        text=text,
        bbox=merged_bbox,
        first_bbox=merged_bbox,
        confidence=conf,
        first_seen_frame=first.first_seen_frame,
        last_seen_frame=last.last_seen_frame,
        first_timestamp=first.first_timestamp,
        last_timestamp=last.last_timestamp,
        observations=[TextLine(text=text, bbox=merged_bbox, confidence=conf,
                               frame_id=first.first_seen_frame,
                               timestamp=first.first_timestamp)],
        is_new=first.is_new,
    )


def _join_with_overlap(prev: str, nxt: str) -> str:
    """拼接两行, 消除换行处被拆词产生的重复字符。

    例: 换行处拆词, 上行末尾"意" + 下行开头"意向" → "意向"(去重一个"意")。
    """
    if not prev or not nxt:
        return prev + nxt
    best = 0
    limit = min(len(prev), len(nxt), _MAX_OVERLAP)
    for k in range(1, limit + 1):
        if prev[-k:] == nxt[:k]:
            best = k
    return prev + nxt[best:]


def _merge_row_fragments(lines: List[TrackedLine]) -> List[TrackedLine]:
    """预合并同一视觉行的左右水平碎片。

    OCR 可能把同一视觉行切成左右两个 bbox(如 "3.您的支付宝芝麻信用分多少分"
    与 "(请您打"), 右半段因靠右会被误判为[发]。这里按"垂直高度重叠比例高 +
    水平相邻且间隙小"把同一视觉行拼回一行, 方向以左侧段为准。
    """
    if len(lines) < 2:
        return list(lines)
    ordered = sorted(lines,
                     key=lambda l: (l.first_timestamp, _pos(l)[1], _pos(l)[0]))
    out: List[TrackedLine] = []
    i, n = 0, len(ordered)
    while i < n:
        cur = ordered[i]
        i += 1
        while i < n:
            nxt = ordered[i]
            if abs(cur.first_timestamp - nxt.first_timestamp) > 0.5:
                break
            # 时间戳行(如"20:15")是聊天时间标记, 不是消息内容的一部分, 绝不
            # 并入文本碎片(否则会拼出"你好呀哥哥20:15"这类污染内容)。
            if (STAMP_RE.fullmatch((nxt.text or "").strip())
                    or STAMP_RE.fullmatch((cur.text or "").strip())):
                break
            pa, pb = _pos(cur), _pos(nxt)
            x1a, y1a, x2a, y2a = pa
            x1b, y1b, x2b, y2b = pb
            h_a, h_b = y2a - y1a, y2b - y1b
            ov = min(y2a, y2b) - max(y1a, y1b)
            # 同一视觉行: 垂直高度重叠比例高
            if h_a <= 0 or h_b <= 0 or ov < _ROW_FRAGMENT_OVERLAP * min(h_a, h_b):
                break
            # nxt 需在 cur 右侧且水平间隙小
            # 右碎片左缘不得大幅侵入左碎片内部: 滚动回看帧中两条不同消息的
            # 跟踪bbox可能垂直重叠, 但其左缘都从气泡左边界开始, 会越过该
            # 上限而被拒绝; 真同行碎片(如 "…芝麻信用分多少分"+"(请您打")
            # 右碎片左缘紧贴左碎片右缘, 不受影响。
            if (x1b - x2a > _ROW_FRAGMENT_GAP_MAX or x2b <= x2a
                    or x2a - x1b > _ROW_FRAGMENT_LEFT_MAX):
                break
            cur = _merged_line(
                [cur, nxt],
                _join_with_overlap((cur.text or "").strip(),
                                   (nxt.text or "").strip()))
            i += 1
        out.append(cur)
    return out


def _local_fill(frame, bbox, w: int, h: int) -> Optional[Tuple[int, int, int]]:
    """估计一条文本行周围(气泡/卡片内边距)的**填充色** = 该行的局部背景色。

    转账/红包等**非白色**卡片(如绿色卡片)的背景是纯色块。旧口径"亮即气泡底"
    会把卡片两行之间的实心色间隔误当成墙纸, 使同一张卡片的多行被拆开。这里从
    bbox 外扩 2~4px 的细环上取众数色: 白泡得白、绿卡得绿, 即该行的填充色。
    """
    x1, y1, x2, y2 = bbox
    patches = []
    for off in (2, 3, 4):
        for y in (y1 - off, y2 + off):
            if 0 <= y < h:
                sx1, sx2 = max(0, x1), min(w - 1, x2)
                if sx2 > sx1:
                    patches.append(frame[y, sx1:sx2 + 1])
        for x in (x1 - off, x2 + off):
            if 0 <= x < w:
                sy1, sy2 = max(0, y1), min(h - 1, y2)
                if sy2 > sy1:
                    patches.append(frame[sy1:sy2 + 1, x])
    if not patches:
        return None
    band = np.concatenate([p.reshape(-1, 3) for p in patches], axis=0)
    q = band.astype(np.int32) >> 3              # 量化到32级, 抗JPEG噪声
    keys = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, cnt = np.unique(keys, return_counts=True)
    sel = band[keys == uniq[cnt.argmax()]]
    return tuple(int(v) for v in sel.mean(axis=0))


def _color_close(pixel, color: Tuple[int, int, int], tol: int) -> bool:
    """两个BGR像素是否接近(各通道差 <= tol)。"""
    return (abs(int(pixel[0]) - color[0]) <= tol
            and abs(int(pixel[1]) - color[1]) <= tol
            and abs(int(pixel[2]) - color[2]) <= tol)


def _edge_color(frame, y_lo: int, y_hi: int) -> Optional[Tuple[int, int, int]]:
    """取间隙所在行的**画面左右边缘**颜色 = 墙纸色估计。

    聊天气泡左右都留边距, 因此屏幕最左右几列在该行一定是墙纸, 不会落在气泡
    或卡片上。用逐通道中值抗噪。
    """
    h, w = frame.shape[:2]
    y_lo, y_hi = max(0, y_lo), min(h - 1, y_hi)
    if y_hi < y_lo:
        return None
    cols = []
    for x in (1, 2, 3, w - 4, w - 3, w - 2):
        if 0 <= x < w:
            cols.append(frame[y_lo:y_hi + 1, x])
    if not cols:
        return None
    band = np.concatenate([c.reshape(-1, 3) for c in cols], axis=0)
    return tuple(int(v) for v in np.median(band, axis=0))


def _pixel_same_bubble(a: TrackedLine, b: TrackedLine,
                       frame_provider: Callable[[int], Optional[object]]) -> bool:
    """像素验证两条文本行之间的竖向间隙是否为同一气泡/卡片的背景。

    旧实现用"整条间隙的白底占比>=阈值"判定, 但两个气泡之间的墙纸条带往往
    只有2-4px, 而间隙还包含上下两个气泡各约十几像素的白底padding, 占比被
    padding稀释(如36/39=0.92)导致误判为同一气泡。这里逐行扫描: 间隙内只要
    存在连续 _WALLPAPER_RUN 个背景(非气泡填充)像素行, 就证明两行分属两个气泡。

    背景判定(满足任一即视为"同一气泡背景", 不累计墙纸游程):
      1) 亮白: min通道 >= white_min(按两条文本行就地定标, 见 _WHITE_ADAPT_MARGIN);
         —— 覆盖白气泡/浅色背景里的普通换行与大间距段落。
      2) 与该行**填充色**一致, 且**不是墙纸色**: 覆盖转账/红包等**非白色卡片**
         的实心色间隔(如绿色卡片), 其间隔是卡片填充色而非墙纸, 故应并入同一
         条消息。要求"非墙纸"是为了不把"填充色恰好等于墙纸色"的场景(如测试里
         整屏同色)误并: 此时间隔实为墙纸, 两行分属不同气泡。
    """
    frame = frame_provider(b.first_seen_frame)
    if frame is None or frame.size == 0:
        return False
    h, w = frame.shape[:2]
    pa, pb = _pos(a), _pos(b)
    x1a, y1a, x2a, y2a = pa
    x1b, y1b, x2b, y2b = pb
    y_lo, y_hi = y2a + 1, y1b - 1
    if y_hi <= y_lo:
        return False
    lo_x = max(x1a, x1b)          # 两条文本行公共水平范围
    hi_x = min(x2a, x2b)
    if hi_x <= lo_x:
        return False
    white_min = _WHITE_MIN
    fills: List[Tuple[int, int, int]] = []
    for x1, y1, x2, y2 in (pa, pb):
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w - 1, x2), min(h - 1, y2)
        if sx2 <= sx1 or sy2 <= sy1:
            continue
        band = frame[sy1:sy2 + 1, sx1:sx2 + 1]
        lvl = float(np.percentile(band.min(axis=2), _WHITE_ADAPT_PCT))
        white_min = max(white_min, lvl - _WHITE_ADAPT_MARGIN)
        fill = _local_fill(frame, (x1, y1, x2, y2), w, h)
        if fill is not None:
            fills.append(fill)
    wallpaper = _edge_color(frame, y_lo, y_hi)
    # 采样列: 左内侧/中点/右内侧, 任一列见到墙纸条带即可判定分离(气泡小三角
    # 只影响单个边缘列, 多列采样避免被其遮挡)。
    xs: List[int] = []
    for c in (min(x1a, x1b) + 20, (lo_x + hi_x) // 2, max(x2a, x2b) - 20):
        if lo_x <= c <= hi_x:
            xs.append(c)
    if not xs:
        xs = [(lo_x + hi_x) // 2]
    for x in xs:
        if x < 0 or x >= w or y_lo < 0 or y_hi >= h:
            continue
        non_bg_run = 0
        for y in range(y_lo, y_hi + 1):
            px = frame[y, x]
            is_bg = int(px.min()) >= white_min
            if (not is_bg and fills
                    and any(_color_close(px, f, _BG_TOL) for f in fills)):
                # 卡片/气泡填充色, 且不同于墙纸 → 视为同一气泡背景
                is_bg = not (wallpaper is not None
                             and _color_close(px, wallpaper, _BG_TOL))
            if is_bg:
                non_bg_run = 0
            else:
                non_bg_run += 1
                if non_bg_run >= _WALLPAPER_RUN:
                    return False
    return True


_BUBBLE_HINT_PAD = 4    # YOLO气泡框对文本行中心点的包含容差(px)


def _bubble_box_of(bbox, bubbles) -> Optional[Tuple[int, int, int, int]]:
    """返回包住该文本行中心点的YOLO气泡框(多个候选取面积最小者); 无则None。"""
    if not bbox or not bubbles:
        return None
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    best, best_area = None, None
    for item in bubbles:
        bb = item[0] if isinstance(item, (list, tuple)) and item else None
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        try:
            bx1, by1, bx2, by2 = (int(v) for v in bb[:4])
        except (TypeError, ValueError):
            continue
        if not (bx1 - _BUBBLE_HINT_PAD <= cx <= bx2 + _BUBBLE_HINT_PAD
                and by1 - _BUBBLE_HINT_PAD <= cy <= by2 + _BUBBLE_HINT_PAD):
            continue
        area = max(1, (bx2 - bx1) * (by2 - by1))
        if best_area is None or area < best_area:
            best, best_area = (bx1, by1, bx2, by2), area
    return best


def _same_yolo_bubble(a: TrackedLine, b: TrackedLine,
                      bubble_frame_provider) -> bool:
    """两条OCR行是否落在同一帧的同一个YOLO气泡框内。

    只在"首次出现帧相同"时比较(跨帧气泡框随滚动位移, 不可直接比)。仅用于
    **放行合并**: 判不出或不同框时返回False, 继续走几何判据兜底, 避免YOLO
    漏检反而把原本能合并的行拆开。
    """
    fa, fb = a.first_seen_frame, b.first_seen_frame
    if not fa or fa != fb:
        return False
    try:
        bubbles = bubble_frame_provider(fa)
    except Exception:
        return False
    if not bubbles:
        return False
    ba = _bubble_box_of(_pos(a), bubbles)
    bb = _bubble_box_of(_pos(b), bubbles)
    return ba is not None and ba == bb


def _same_bubble(a: TrackedLine, b: TrackedLine,
                 classify_side: Callable[[TrackedLine], str],
                 frame_provider: Callable[[int], Optional[object]] = None,
                 roi_width: int = 0,
                 bubble_frame_provider=None) -> bool:
    """两行是否位于同一个聊天气泡"""
    a_side = classify_side(a)
    b_side = classify_side(b)
    pa, pb = _pos(a), _pos(b)
    x1a, y1a, x2a, y2a = pa
    x1b, y1b, x2b, y2b = pb
    gap = y1b - y2a
    if gap < _BUBBLE_GAP_OVERLAP_MAX:
        return False
    if gap > _BUBBLE_GAP_RELAXED:
        return False
    # 水平无重叠 → 不同气泡(如时间戳、居中系统提示)
    if min(x2a, x2b) - max(x1a, x1b) <= 0:
        return False
    # YOLO气泡框是"同一卡片"的最直接证据: 气泡内多行(含末行变短导致边缘锚点
    # 不齐)一律视为同一条消息。几何判据在"我方气泡文本左对齐、末行更短"时
    # 会因右边缘差过大而误拆, 这里直接放行。
    if (bubble_frame_provider is not None
            and _same_yolo_bubble(a, b, bubble_frame_provider)):
        return True
    # 收发方向均明确时要求一致。例外: 居中整宽卡片(如防诈骗提示卡)的像素
    # 定侧会随行宽逐行翻转(白底块边界/图标色块证据不均), 同一张卡片的两行
    # 可能被判成"发/收"两个方向而被拆散。判据: 两行都水平居中 + 左右边缘
    # 同时对齐 + 间距在普通行距内 → 同一条折行元素, 忽略方向冲突。
    # / Exception: centered full-width cards flip pixel side row by row; when both
    # rows are centered, both edges align and the gap is a normal line gap, keep
    # them in one group despite the side conflict.
    if a_side and b_side and a_side != b_side:
        both_centered = (roi_width > 0
                         and _is_horizontally_centered(pa, roi_width)
                         and _is_horizontally_centered(pb, roi_width))
        both_aligned = (abs(x1a - x1b) <= _SIDE_CONFLICT_ALIGN_TOL
                        and abs(x2a - x2b) <= _SIDE_CONFLICT_ALIGN_TOL)
        if not (both_centered and both_aligned
                and gap <= _BUBBLE_GAP_MAX):
            return False
    else:
        anchor_a, ax_a = _bubble_anchor(a_side, pa)
        anchor_b, ax_b = _bubble_anchor(b_side, pb)
        if anchor_a and anchor_b:
            if not (anchor_a == anchor_b
                    and abs(ax_a - ax_b) <= _BUBBLE_ALIGN_TOL):
                return False
        # 方向未知(居中/未配置ROI宽度): 任一边缘对齐即视为同气泡
        elif not (abs(x1a - x1b) <= _BUBBLE_ALIGN_TOL
                  or abs(x2a - x2b) <= _BUBBLE_ALIGN_TOL):
            return False
    # 大间距(段内空行)需要像素验证为同一气泡才合并
    if gap > _BUBBLE_GAP_MAX:
        if frame_provider is None or not _pixel_same_bubble(a, b, frame_provider):
            return False
    return True


def _join_lines(buf: List[TrackedLine], bubble_width: float) -> TrackedLine:
    """把一个气泡内的所有行合并为一条消息。

    满行且句子未完结 → 界面换行截断 → 直接粘接(消除拆词重叠);
    短行 / 大间距 → 发送方自己的换行 → 保留为消息内换行(字面 \\n)。
    """
    if len(buf) == 1:
        return buf[0]
    parts: List[str] = []
    for i, line in enumerate(buf):
        t = (line.text or "").strip()
        if i == 0:
            parts.append(t)
            continue
        prev = buf[i - 1]
        pa, pb = _pos(prev), _pos(line)
        gap = pb[1] - pa[3]
        prev_full = (pa[2] - pa[0]) >= _FULL_LINE_RATIO * bubble_width
        if gap <= _BUBBLE_GAP_MAX and prev_full and not ends_sentence(prev.text):
            parts[-1] = _join_with_overlap(parts[-1], t)
        else:
            parts.append(t)
    text = "\\n".join(parts)
    return _merged_line(buf, text)


def merge_wrapped_lines(tracked_lines: List[TrackedLine],
                        classify_side,
                        frame_provider: Callable[[int], Optional[object]] = None,
                        roi_width: int = 0,
                        bubble_frame_provider=None
                        ) -> Tuple[List[TrackedLine], int]:
    """合并同一聊天气泡内的换行碎片为完整消息。

    时间戳行原样保留(后续组装仍需要它们做消息时间关联)。

    参数:
        tracked_lines: 所有跟踪的文本行
        classify_side: 收发分类回调(TrackedLine) -> "发"/"收"/""。
                       像素判定(pixel_classify_side/classify_side_line)依赖
                       frame_provider, 回调需自行持有; 仅几何法时传
                       lambda line: classify_side(_pos(line), ...) 即可。
        frame_provider: 可选, 按帧序号(1基)取ROI帧的回调, 用于像素验证大间距
                        是否同一气泡; None 时大间距保守不合并。
        roi_width: ROI 宽度(px), 用于识别水平居中的整宽卡片并豁免方向冲突;
                    0 表示未知, 不启用豁免。
        bubble_frame_provider: 可选, provider(fid) -> [(bbox, side)], 该帧的
                    YOLO气泡框; 提供时"同一气泡框内的多行"直接视为同一消息。

    返回:
        (合并后的跟踪行列表, 合并处数)
    """
    if len(tracked_lines) < 2:
        return list(tracked_lines), 0
    lines = _merge_row_fragments(list(tracked_lines))
    ordered = sorted(lines, key=lambda l: (l.first_timestamp, _pos(l)[1]))

    # 按"同气泡"几何切分分组; 时间戳/空行作为分隔, 不参与合并
    # 分组链要求 first_timestamp 相同(同一帧完整可见): 不同时刻的行其首次位置
    # 来自不同画面, 几何比较无意义(滚动会撕裂同一气泡的行, 宁可不合也不错合)。
    chunks = []          # ("group", [lines]) | ("stamp", line)
    cur: List[TrackedLine] = []
    for line in ordered:
        text = (line.text or "").strip()
        if not text or STAMP_RE.fullmatch(text):
            if cur:
                chunks.append(("group", cur))
                cur = []
            chunks.append(("stamp", line))
            continue
        if (cur and abs(cur[-1].first_timestamp - line.first_timestamp) < 1e-6
                and _same_bubble(cur[-1], line, classify_side, frame_provider,
                                 roi_width, bubble_frame_provider)):
            cur.append(line)
        else:
            if cur:
                chunks.append(("group", cur))
            cur = [line]
    if cur:
        chunks.append(("group", cur))

    out: List[TrackedLine] = []
    merged_count = 0
    for kind, payload in chunks:
        if kind == "stamp":
            out.append(payload)
            continue
        group = payload
        if len(group) < 2:
            out.append(group[0])
            continue
        pos_list = [_pos(l) for l in group]
        x1s = [p[0] for p in pos_list]
        x2s = [p[2] for p in pos_list]
        bubble_width = max(x2s) - min(x1s)
        if bubble_width <= 0:
            out.extend(group)
            continue
        # 同一气泡 = 同一条消息: 整组合并(行间以字面\n连接)
        out.append(_join_lines(group, bubble_width))
        merged_count += len(group) - 1
    return out, merged_count


def _is_subrow_of(frag_text: str, parent_text: str) -> bool:
    """片段是否为"多行父消息"中某一子行的子串。

    仅对**多行**父消息(气泡内换行 / 转账卡片多行文字, 合并时以字面 \\n 连接)
    生效。这类元素在滚动/被 ROI 边缘遮挡时可能只露出一行, 被 OCR 单独读成一
    条文本行; 若该文本恰是父消息某子行的子串, 说明它就是同一元素的一部分
    (实测: 转账卡片 "¥200.00已收款\\n微信转账" 在卡片滚到 ROI 边缘时被单独读成
    一条 "¥200.00" 输出行)。

    单行父消息**不做**此判断: 此时"短消息恰好是长消息的子串"更可能是两条独立
    消息(如先发"好的，我提前把文档整理一下"、后发"好的")。

    / A fragment is a sub-row only for multi-row parents (joined by literal \\n):
    when such an element is partially occluded, OCR may read one of its rows as a
    standalone line. Single-row parents are excluded to avoid dropping a genuine
    short message that happens to be a substring of a longer one.
    """
    if "\\n" not in (parent_text or ""):
        return False
    return any(frag_text and frag_text in seg
               for seg in parent_text.split("\\n"))


def absorb_wrap_tail_leftovers(lines: List[TrackedLine], classify_side,
                               ) -> Tuple[List[TrackedLine], int]:
    """把"气泡换行尾片段/多行元素子行"归属回它的父消息(实现上是丢弃该片段)。

    场景(真实录屏常见):
      1) 长消息在气泡内被界面自动换行成多行, 之后滚动把整条消息上移, **父行滚出
         画面而只剩最后一行残留在顶部边缘**。该尾行会被 OCR 重新识别成一条独立的
         文本行; 若直接输出, 同一条消息的尾巴就被重复输出一次(实测: GT
         "行，我下午发，顺便把那两个小的兼容性问题也一起写上" 渲染为两行
         "…兼容性问题也一" / "起写上", 滚动后只剩 "起写上" 可见 → 输出多出
         一条 "+96s [发] ：起写上")。
      2) 多行**卡片**(如转账卡片的金额/状态/"微信转账"三行)滚到 ROI 边缘被遮挡,
         只露出一行时被 OCR 单独读成一条行(如孤立的 "¥200.00"), 与同卡片已在
         别处输出的完整行重复。

    判据(全部满足才吸收, 宁可不吸也不错吸):
      - 片段文本是另一条消息文本的**真后缀**(父消息以它结尾), 或(仅当父消息是
        多行元素时)是父消息某一子行的**子串**, 且明显更短
        (长度差 >= _TAIL_MIN_DIFF)、片段自身 >= _TAIL_MIN_LEN 字;
      - 片段首次出现**不早于**父消息。时间序是关键防误杀判据: 若短消息先出现、
        长消息后出现(先发"晚点说"、后发"行，那晚点说"), 后缀关系成立但时序相反
        → 不吸收;
      - 收发方向一致(任一侧方向未知则不吸收, 保守)。

    参数:
        lines: 已按气泡合并后的跟踪行
        classify_side: 收发分类回调(TrackedLine) -> "发"/"收"/""
    返回:
        (吸收后的跟踪行列表, 被吸收的片段数)
    """
    if len(lines) < 2:
        return list(lines), 0
    ordered = sorted(lines, key=lambda l: (l.first_timestamp, _pos(l)[1]))
    dropped_ids = set()
    for frag in ordered:
        t = (frag.text or "").strip()
        if len(t) < _TAIL_MIN_LEN or id(frag) in dropped_ids:
            continue
        frag_side = classify_side(frag)
        if not frag_side:
            continue
        for parent in ordered:
            if parent is frag or id(parent) in dropped_ids:
                continue
            pt = (parent.text or "").strip()
            if len(pt) - len(t) < _TAIL_MIN_DIFF:
                continue
            if not (pt.endswith(t) or _is_subrow_of(t, pt)):
                continue
            if frag.first_timestamp < parent.first_timestamp:
                continue
            if classify_side(parent) != frag_side:
                continue
            dropped_ids.add(id(frag))
            break
    if not dropped_ids:
        return list(lines), 0
    return [l for l in lines if id(l) not in dropped_ids], len(dropped_ids)


def drop_outside_content_area(lines: List[TrackedLine],
                              content_band: Optional[Sequence[int]],
                              roi_origin_provider,
                              ) -> Tuple[List[TrackedLine], int]:
    """剔除落在终版内容带之外的跟踪行(顶部导航/搜索栏/底部输入条)。

    预热期 ROI 尚未收敛时用的是初始 ROI(通常更高), 顶部"搜索""NEW"等页面 UI
    也会被 OCR 成文本行并进入跟踪, 之后 ROI 收紧到消息内容带却不会回头清理。
    这里按"首次出现帧的 ROI 原点"把行坐标换算成整屏坐标, 行中心落在内容带
    外的直接剔除。

    参数:
        lines: 跟踪行
        content_band: 终版 ROI (x, y, w, h), 为空时不做过滤
        roi_origin_provider: (frame_id) -> (x, y) 该帧 ROI 在整屏中的原点
    返回:
        (保留的跟踪行, 剔除条数)
    """
    if not lines or not content_band or roi_origin_provider is None:
        return list(lines), 0
    try:
        _, band_top, _, band_h = (int(v) for v in content_band)
    except (TypeError, ValueError):
        return list(lines), 0
    if band_h <= 0:
        return list(lines), 0
    band_bottom = band_top + band_h
    kept: List[TrackedLine] = []
    dropped = 0
    for line in lines:
        bbox = _pos(line)
        if not bbox or len(bbox) < 4:
            kept.append(line)
            continue
        try:
            origin = roi_origin_provider(int(line.first_seen_frame or 0)) or (0, 0)
            cy = int(origin[1]) + (int(bbox[1]) + int(bbox[3])) // 2
        except (TypeError, ValueError, IndexError):
            kept.append(line)
            continue
        if cy < band_top or cy > band_bottom:
            dropped += 1
            continue
        kept.append(line)
    return kept, dropped
