"""
气泡框检测(可插拔) + 系统消息过滤

用途:
1. 把 OCR 文本行绑定到聊天界面里的气泡框, 为收发方向(左=收/右=发)、
   跨行合并提供比"文本bbox留白/气泡填充色猜测"更直接的证据。
2. 过滤非聊天内容: 居中系统提示(如平台防诈骗提醒)、整宽卡片。

接口约定:
    detector.detect(frame, frame_id=None) -> List[Bubble]
    frame: ROI 裁剪帧(BGR), Bubble.bbox 与 frame 同一坐标系 (x1,y1,x2,y2)

内置实现:
    classic: 墙纸色建模 + 前景连通域(零依赖, 纯色气泡效果好)
    yolo:    调 AiServer 的 /api/v1/yolo/bubble (LeftBubble/RightBubble)

新增 YOLO/SAM 实现只需继承 BaseBubbleDetector 并注册 mode。
"""

import os
import tempfile
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import base64

import cv2
import numpy as np


@dataclass
class Bubble:
    """一个气泡框。bbox 为 (x1, y1, x2, y2), 与输入 ROI 帧同坐标系。"""
    bbox: Tuple[int, int, int, int]
    side: str              # "收" / "发" / ""(无左右归属)
    kind: str = "bubble"   # bubble / card
    confidence: float = 0.0


class BaseBubbleDetector:
    """检测器接口。自定义实现(YOLO/SAM)继承本类即可。"""

    enabled = True

    def detect(self, frame: np.ndarray,
               frame_id: Optional[int] = None) -> List[Bubble]:
        raise NotImplementedError


class ClassicBubbleDetector(BaseBubbleDetector):
    """传统 CV: 估计墙纸色 → 彩色/白色前景掩码 → 连通域 → 过滤圆角块。

    不依赖绝对色值, 对纯色气泡(绿泡/白泡)稳定; 渐变/图片背景会退化,
    此时检测结果少, 下游自动回退到原有的像素/几何判定。
    """

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self._min_area_ratio = float(cfg.get("min_area_ratio", 0.004))
        self._max_width_ratio = float(cfg.get("max_width_ratio", 0.92))

    def detect(self, frame: np.ndarray,
               frame_id: Optional[int] = None) -> List[Bubble]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        if h < 80 or w < 80:
            return []

        wall = self._wall_color(frame)
        reg = frame.astype(np.int16)
        diff = (np.abs(reg[:, :, 0] - wall[0])
                + np.abs(reg[:, :, 1] - wall[1])
                + np.abs(reg[:, :, 2] - wall[2]))
        mx = reg.max(axis=2)
        mn = reg.min(axis=2)
        chroma = mx - mn

        # 彩色气泡填充: 与墙纸差异大 + 色度高 + 不太暗(排除字形)
        colorful = (diff >= 24) & (mx >= 150) & (chroma >= 28)
        # 白色气泡: 低色度 + 亮于"墙纸与本地白底的中点", 且与墙纸有可见差
        wall_lvl = float(wall.mean())
        bright_neutral = (chroma < 28) & (mn > max(wall_lvl, 150.0))
        if bright_neutral.any():
            white_lvl = float(np.percentile(mn[bright_neutral], 90))
        else:
            white_lvl = wall_lvl
        neutral_thr = wall_lvl + max(6.0, (white_lvl - wall_lvl) * 0.5)
        neutral = (chroma < 28) & (mn >= neutral_thr) & (diff >= 10)

        mask = ((colorful | neutral).astype(np.uint8) * 255)
        # 闭合文字空洞/气泡内行间缝隙; 开运算去掉零散字形像素
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(600.0, h * w * self._min_area_ratio)
        bubbles: List[Bubble] = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 40 or bh < 22:
                continue
            area = float(cv2.contourArea(c))
            if area < min_area:
                continue
            fill = area / float(bw * bh)
            if fill < 0.45:
                continue
            # 全宽横幅/运营卡片: 没有左右归属, 不作为收发证据
            if bw >= w * self._max_width_ratio:
                bubbles.append(Bubble((x, y, x + bw, y + bh),
                                      "", "card", min(1.0, fill)))
                continue
            side = "发" if (x + bw / 2.0) > (w / 2.0) else "收"
            bubbles.append(Bubble((x, y, x + bw, y + bh),
                                  side, "bubble", min(1.0, fill)))
        return bubbles

    @staticmethod
    def _wall_color(frame: np.ndarray) -> np.ndarray:
        """左右边缘各取若干列的中位色作为墙纸色(气泡左右都留边, 边缘必是墙纸)。"""
        h, w = frame.shape[:2]
        e = max(1, min(8, w // 2))
        band = np.concatenate([frame[:, :e].reshape(-1, 3),
                               frame[:, w - e:].reshape(-1, 3)], axis=0)
        return np.median(band.astype(np.int16), axis=0)


class YoloBubbleDetector(BaseBubbleDetector):
    """调 AiServer 的气泡模型: POST /api/v1/yolo/bubble。

    响应契约见 D:\\侦勘通\\AntiFraudPro\\docs\\AiServer对接说明.md
    detections[].class = LeftBubble / RightBubble, bbox 为原图 xyxy 浮点。
    """

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        self._endpoint = str(cfg.get(
            "yolo_endpoint",
            "http://127.0.0.1:7424/api/v1/yolo/bubble"))
        self._conf = float(cfg.get("yolo_conf", 0.25))
        self._iou = float(cfg.get("yolo_iou", 0.5))
        self._timeout = float(cfg.get("yolo_timeout", 30))
        # 传输通道: mem=JPEG base64 直传(/api/v1/mem/yolo/bubble), 不落盘
        self._endpoint_mem = str(cfg.get("yolo_endpoint_mem", "") or "")
        self._use_mem = (str(cfg.get("transport", "legacy")).lower() == "mem"
                         and bool(self._endpoint_mem))
        # 文档 2.5: 长截图/纯文本气泡上 YOLO 召回有限; 零框或失败时回退 classic,
        # 避免因为模型漏检把正文一起丢掉。
        self._fallback = (ClassicBubbleDetector(cfg)
                          if cfg.get("yolo_fallback_classic", True)
                          else None)
        # 熔断: 服务不可用时不再每帧重试(否则每帧都要等连接超时)
        self._fail_until = 0.0
        self._cooldown = float(cfg.get("yolo_cooldown", 60))
        # 本次结果是否来自 classic 兜底: 非聊天页(银行/转账/红包)上 YOLO 正常
        # 返回零气泡, classic 却会把整块卡片误当气泡, 下游据此决定是否信任。
        self.last_used_fallback = False

    def detect(self, frame: np.ndarray,
               frame_id: Optional[int] = None) -> List[Bubble]:
        self.last_used_fallback = False
        if frame is None or frame.size == 0:
            return []
        bubbles: Optional[List[Bubble]] = None
        if time.time() >= self._fail_until:
            bubbles = self._detect_yolo(frame, frame_id)
            if bubbles is None:
                # 仅服务失败触发熔断; 成功但零检测是正常结果(非聊天页)
                bubbles = []
                self._fail_until = time.time() + self._cooldown
            else:
                self._fail_until = 0.0
        if bubbles:
            return bubbles
        if self._fallback is not None:
            self.last_used_fallback = True
            return self._fallback.detect(frame, frame_id)
        return []

    def _detect_yolo(self, frame: np.ndarray,
                     frame_id: Optional[int] = None
                     ) -> Optional[List[Bubble]]:
        """返回 None 表示调用失败(触发熔断); 返回 [] 表示成功但无气泡。"""
        if self._use_mem:
            return self._detect_mem(frame, frame_id)
        fd, path = tempfile.mkstemp(prefix="bubble_", suffix=".jpg")
        try:
            os.close(fd)
            ok, buf = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return None
            with open(path, "wb") as f:
                f.write(buf.tobytes())
            item = {"src": path}
            if frame_id is not None:
                item["id"] = str(frame_id)
            import requests
            resp = requests.post(
                self._endpoint,
                json={"items": [item], "conf": self._conf, "iou": self._iou},
                timeout=self._timeout)
            data = resp.json()
            # 新契约: 外层 code 恒为 0(仅表示请求被受理), 逐图成败看
            # results[].code。HTTP 非 200 或外层 code 非 0 是请求级失败
            # (如 conf/iou 越界), 按服务失败处理以触发熔断, 避免每帧重试。
            if resp.status_code != 200 or (
                    isinstance(data, dict) and data.get("code", 0) != 0):
                return None
            return self._parse_response(data, int(frame.shape[1]))
        except Exception:
            return None
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def _detect_mem(self, frame: np.ndarray,
                    frame_id: Optional[int] = None
                    ) -> Optional[List[Bubble]]:
        """内存通道: 帧 JPEG base64 直传 /api/v1/mem/yolo/bubble, 不落盘。"""
        try:
            ok, buf = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return None
            fid = str(frame_id) if frame_id is not None else "frame"
            item = {
                "id": fid,
                "filename": f"f{frame_id}.jpg" if frame_id is not None
                else "frame.jpg",
                "source": {
                    "type": "base64",
                    "encoding": "jpeg",
                    "data": base64.b64encode(buf.tobytes()).decode("ascii"),
                },
            }
            import requests
            resp = requests.post(
                self._endpoint_mem,
                json={"items": [item], "conf": self._conf, "iou": self._iou},
                timeout=self._timeout)
            data = resp.json()
            # 契约与新路径接口一致: 外层 code 恒为 0, 逐图成败看 results[].code
            if resp.status_code != 200 or (
                    isinstance(data, dict) and data.get("code", 0) != 0):
                return None
            return self._parse_response(data, int(frame.shape[1]))
        except Exception:
            return None

    def _parse_response(self, data: dict,
                        frame_width: int = 0) -> List[Bubble]:
        return parse_bubble_response(data, frame_width)


def parse_bubble_response(data: dict, frame_width: int = 0) -> List[Bubble]:
    """解析 AiServer 气泡响应(同步/任务式共用)。

    逐图成败看 results[].code; bbox 为原图像素 xyxy 浮点。
    """
    out: List[Bubble] = []
    if not isinstance(data, dict):
        return out
    for item in data.get("results") or []:
        if item.get("code", -1) != 0:
            continue
        for det in item.get("detections") or []:
            cls = str(det.get("class", ""))
            low = cls.lower()
            if low.startswith("left"):
                side = "收"
            elif low.startswith("right"):
                side = "发"
            else:
                continue
            bb = det.get("bbox") or []
            if len(bb) < 4:
                continue
            try:
                x1, y1, x2, y2 = (int(round(float(v))) for v in bb[:4])
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            out.append(Bubble(
                (x1, y1, x2, y2), side, "bubble",
                float(det.get("confidence") or 0.0)))
    return merge_conflicting_bubbles(out, frame_width)


def _bbox_iou(a, b) -> float:
    """两个 xyxy 框的 IoU。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1])
          + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def _median(vals: List[int]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def merge_conflicting_bubbles(bubbles: List[Bubble],
                              frame_width: int = 0,
                              iou_thr: float = 0.7) -> List[Bubble]:
    """合并同一物理气泡的重复检测, 解决跨类别 NMS 残留的方向冲突。

    YOLO 服务对同一气泡可能同时输出 LeftBubble/RightBubble 两个高度重叠的框
    (按类别各自 NMS, 跨类别不去重), 置信度还可能把错误类别排在前面。直接交给
    下游按"最小包含框"取第一个, 会随机拿到错误方向。

    处理: IoU>=iou_thr 的框归为一组; 组内方向唯一则保留; 方向冲突时用界面结构
    锚点裁决 —— 左侧气泡固定贴左边界(x1≈左锚点), 右侧气泡固定贴右边界
    (x2≈右锚点), 取更贴近自身锚点的一侧; 锚点缺失时回退到框中心与画面中线。
    """
    if not bubbles:
        return []
    # 界面锚点: 左侧气泡的 x1 中位数 / 右侧气泡的 x2 中位数
    left_anchor = _median([b.bbox[0] for b in bubbles if b.side == "收"])
    right_anchor = _median([b.bbox[2] for b in bubbles if b.side == "发"])
    mid = frame_width / 2.0 if frame_width > 0 else None

    ordered = sorted(bubbles, key=lambda b: b.confidence, reverse=True)
    used = [False] * len(ordered)
    out: List[Bubble] = []
    for i, b in enumerate(ordered):
        if used[i]:
            continue
        used[i] = True
        group = [b]
        for j in range(i + 1, len(ordered)):
            if not used[j] and _bbox_iou(b.bbox, ordered[j].bbox) >= iou_thr:
                used[j] = True
                group.append(ordered[j])
        sides = {g.side for g in group}
        side = group[0].side
        if len(sides) > 1:
            x1, _, x2, _ = b.bbox
            cand: List[Tuple[float, str]] = []
            if left_anchor is not None:
                cand.append((abs(x1 - left_anchor), "收"))
            if right_anchor is not None:
                cand.append((abs(x2 - right_anchor), "发"))
            if cand:
                side = min(cand)[1]
            elif mid is not None:
                side = "发" if (x1 + x2) / 2.0 > mid else "收"
            else:
                # 无任何结构证据: 置信度高者优先
                side = group[0].side
        out.append(Bubble(b.bbox, side, b.kind, b.confidence))
    return out


class NullBubbleDetector(BaseBubbleDetector):
    """关闭检测(mode=off)。"""

    enabled = False

    def detect(self, frame: np.ndarray,
               frame_id: Optional[int] = None) -> List[Bubble]:
        return []


def create_bubble_detector(cfg: Optional[dict] = None) -> BaseBubbleDetector:
    """按配置创建检测器。新增 YOLO/SAM 时在这里注册 mode 分支。"""
    cfg = cfg or {}
    if cfg.get("enabled", True) is False:
        return NullBubbleDetector()
    mode = str(cfg.get("mode", "classic")).lower()
    if mode in ("off", "none", "disabled"):
        return NullBubbleDetector()
    if mode in ("yolo", "yolo_http"):
        return YoloBubbleDetector(cfg)
    if mode == "classic":
        return ClassicBubbleDetector(cfg)
    # 未注册的 mode 不阻塞主流程
    return NullBubbleDetector()


# 平台系统提示/防诈骗提醒的高频词。命中则整行丢弃, 不进入聊天正文。
DEFAULT_SYSTEM_KEYWORDS = (
    "防诈骗", "防诈骗指南", "反诈骗",
    "亲密度达到", "提高亲密度",
    "加外部联系方式", "贸然加联系方式",
    "在平台聊天", "安全有保障",
    "系统提示", "温馨提示", "平台提醒", "安全提示", "风险提示",
    "账号安全", "谨防上当", "举报",
)


def is_system_text(text: str,
                   keywords: Optional[Iterable[str]] = None) -> bool:
    """按关键词判断一行是否是平台系统提示。"""
    if not text:
        return False
    keys = DEFAULT_SYSTEM_KEYWORDS if keywords is None else tuple(keywords)
    return any(k and k in text for k in keys)


def _center_inside(bbox, box) -> bool:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bx1, by1, bx2, by2 = box
    return bx1 <= cx <= bx2 and by1 <= cy <= by2


def filter_system_lines(lines, bubbles: Optional[List[Bubble]] = None,
                        keywords: Optional[Iterable[str]] = None):
    """过滤系统提示/整宽卡片内的文本行。

    返回 (保留的行, 丢弃的行)。判定:
    1. 行中心落在 kind=card 的框内(状态栏/横幅/运营卡片);
    2. 行文本命中系统提示关键词。
    """
    cards = [b.bbox for b in (bubbles or []) if b.kind == "card" and b.bbox]
    kept, dropped = [], []
    for ln in lines or []:
        bbox = getattr(ln, "bbox", None)
        text = getattr(ln, "text", "") or ""
        if bbox and any(_center_inside(bbox, c) for c in cards):
            dropped.append(ln)
            continue
        if is_system_text(text, keywords):
            dropped.append(ln)
            continue
        kept.append(ln)
    return kept, dropped
