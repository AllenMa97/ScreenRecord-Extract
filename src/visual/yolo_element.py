"""AiServer 元素模型客户端(/api/v1/yolo/element)。

元素模型输出页面元素(APK/BankCard/FundTransfer/RedPacket/URL/Voice), 不是
聊天气泡。本模块目前只把 Voice 作为语音气泡的强证据, 与视觉波形检测互补:
视觉检测覆盖各 App 皮肤, 元素模型对语音气泡的召回与置信度更高。

契约见 D:\\侦勘通\\AntiFraudPro\\docs\\AiServer对接说明.md:
  POST /api/v1/yolo/element
  {"items":[{"src":"<本机绝对路径>","id":"..."}],"conf":0.25,"iou":0.5}
  → results[].detections[] = {class, confidence, bbox:[x1,y1,x2,y2] 浮点}
"""

import os
import tempfile
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import cv2


@dataclass
class ElementDet:
    """一个页面元素检测框, bbox 为 (x1, y1, x2, y2), 与输入帧同坐标系。"""
    cls: str
    bbox: Tuple[int, int, int, int]
    confidence: float


class YoloElementDetector:
    """调 AiServer 元素模型; 失败熔断避免每帧等待连接超时。"""

    def __init__(self, cfg: Optional[dict] = None):
        cfg = cfg or {}
        # 页面元素(bubble_detector.element_*)与语音(bubble_detector 外的
        # audio.voice_yolo_*)共用同一客户端, 两套键名都接受。
        self._endpoint = str(
            cfg.get("element_endpoint")
            or cfg.get("voice_yolo_endpoint")
            or "http://127.0.0.1:7424/api/v1/yolo/element")
        self._conf = float(cfg.get("element_conf",
                                   cfg.get("voice_yolo_conf", 0.25)))
        self._iou = float(cfg.get("element_iou",
                                  cfg.get("voice_yolo_iou", 0.5)))
        self._timeout = float(cfg.get("element_timeout",
                                      cfg.get("voice_yolo_timeout", 30)))
        self._cooldown = float(cfg.get("element_cooldown",
                                       cfg.get("voice_yolo_cooldown", 60)))
        self._fail_until = 0.0

    def detect(self, frame, classes: Optional[Iterable[str]] = None
               ) -> List[ElementDet]:
        if frame is None or not getattr(frame, "size", 0):
            return []
        if time.time() < self._fail_until:
            return []
        try:
            import requests
            fd, path = tempfile.mkstemp(prefix="element_", suffix=".jpg")
            os.close(fd)
            try:
                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    return []
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
                resp = requests.post(
                    self._endpoint,
                    json={"items": [{"src": path}],
                          "conf": self._conf, "iou": self._iou},
                    timeout=self._timeout)
                data = resp.json()
                # 新契约: 外层 code 恒为 0; HTTP 非 200 / 外层 code 非 0 是
                # 请求级失败(如 conf/iou 越界), 抛出让外层触发熔断冷却。
                if resp.status_code != 200 or (
                        isinstance(data, dict) and data.get("code", 0) != 0):
                    raise RuntimeError(
                        f"yolo element HTTP {resp.status_code}")
                dets = self._parse(data, classes)
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
            self._fail_until = 0.0
            return dets
        except Exception:
            self._fail_until = time.time() + self._cooldown
            return []

    @staticmethod
    def _parse(data: dict, classes: Optional[Iterable[str]] = None
               ) -> List[ElementDet]:
        out: List[ElementDet] = []
        if not isinstance(data, dict):
            return out
        wanted = {c.lower() for c in classes} if classes else None
        for item in data.get("results") or []:
            if item.get("code", -1) != 0:
                continue
            for det in item.get("detections") or []:
                cls = str(det.get("class", ""))
                if wanted is not None and cls.lower() not in wanted:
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
                out.append(ElementDet(
                    cls, (x1, y1, x2, y2),
                    float(det.get("confidence") or 0.0)))
        return out
