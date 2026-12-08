"""AiServer 任务式 YOLO 批量预检测。

同步接口(``/api/v1/yolo/bubble|element``)适合几十张; 长视频抽帧后往往上百张,
逐张 HTTP 往返开销大、也更容易撞上单请求超时。任务式接口把整批图一次提交:

    POST   /api/v1/yolo/{bubble|element}/jobs    {"items":[{src,id}],conf,iou}
    GET    /api/v1/yolo/jobs/<job_id>            轮询 status/processed/total
    GET    /api/v1/yolo/jobs/<job_id>?items=1    取逐张 results
    DELETE /api/v1/yolo/jobs/<job_id>            取消

本模块做成"预取器": 采集线程抽到要 OCR 的帧时先 ``submit(fid, frame)``,
后台线程按批(数量或等待时间触发)提交任务并轮询; 消费线程用
``bubble_result(fid)`` / ``element_result(fid)`` 取结果, 未就绪或失败时由调用方
回退到原来的同步检测, 保证不改变既有兜底语义。
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

import base64

import cv2

from src.visual.bubble_detector import Bubble, parse_bubble_response
from src.visual.yolo_element import ElementDet, YoloElementDetector

logger = logging.getLogger(__name__)


class _JobError(Exception):
    """任务提交/轮询失败(触发调用方回退同步检测)。"""


def _api_base(endpoint: str) -> str:
    """从同步端点推导任务接口根: .../api/v1/yolo。"""
    ep = (endpoint or "").strip().rstrip("/")
    m = re.match(r"^(.*/api/v1/(?:mem/)?yolo)/(?:bubble|element)(?:/jobs)?$",
                 ep)
    if m:
        return m.group(1)
    return re.sub(r"/(?:bubble|element|jobs)$", "", ep)


def _submit_job(url: str, items: List[dict], conf: float, iou: float) -> str:
    """提交批量检测任务, 返回 job_id。"""
    import requests
    try:
        resp = requests.post(
            url, json={"items": items, "conf": conf, "iou": iou}, timeout=30)
        data = resp.json()
    except Exception as exc:            # 连接/超时/非 JSON
        raise _JobError(f"submit failed: {exc}") from exc
    if resp.status_code != 200 or not isinstance(data, dict) \
            or data.get("code", 0) != 0:
        raise _JobError(f"submit HTTP {resp.status_code}")
    jid = data.get("job_id")
    if not jid:
        raise _JobError("submit returned no job_id")
    return str(jid)


def _poll_job(base: str, job_id: str, timeout: float, poll_s: float,
              cancel: Optional[threading.Event]) -> List[dict]:
    """轮询到任务结束, 返回逐张 results(顺序与提交一致)。"""
    import requests
    url = f"{base}/jobs/{job_id}"
    deadline = time.time() + timeout
    while True:
        if cancel is not None and cancel.is_set():
            try:
                requests.delete(url, timeout=5)
            except Exception:
                pass
            raise _JobError("cancelled")
        try:
            resp = requests.get(url, params={"items": 1}, timeout=60)
            data = resp.json()
        except Exception as exc:
            raise _JobError(f"poll failed: {exc}") from exc
        if resp.status_code != 200 or not isinstance(data, dict):
            raise _JobError(f"poll HTTP {resp.status_code}")
        if data.get("code", 0) != 0:
            raise _JobError(f"poll code={data.get('code')} {data.get('msg', '')}")
        status = str(data.get("status") or "")
        if status in ("queued", "running"):
            if time.time() > deadline:
                try:
                    requests.delete(url, timeout=5)
                except Exception:
                    pass
                raise _JobError("job timeout")
            time.sleep(max(0.05, poll_s))
            continue
        if status == "failed":
            raise _JobError(f"job failed: {data.get('error')}")
        return list(data.get("results") or [])


class YoloJobPrefetcher:
    """后台批量提交 bubble/element 任务, 供消费线程按帧取结果。

    线程安全: ``submit`` 由采集线程调用, ``*_result`` 由消费线程调用。
    结果取走即弹出, 控制内存; 未提交/失败/超时返回 None, 调用方走同步兜底。
    """

    def __init__(self, cfg: Optional[dict] = None,
                 cancel_event: Optional[threading.Event] = None):
        cfg = cfg or {}
        bubble_ep = str(cfg.get(
            "yolo_endpoint", "http://127.0.0.1:7424/api/v1/yolo/bubble"))
        element_ep = str(
            cfg.get("element_endpoint")
            or cfg.get("voice_yolo_endpoint")
            or "http://127.0.0.1:7424/api/v1/yolo/element")
        self._bubble_base = _api_base(bubble_ep)
        self._element_base = _api_base(element_ep)
        # 传输通道: mem=后台线程按批走同步内存接口(不落盘, 无 job_id 轮询);
        # legacy=任务式 jobs 接口。取消语义在 mem 下为"当前批次跑完即止"。
        self._transport = str(cfg.get("transport", "legacy")).lower()
        self._bubble_mem = str(cfg.get("yolo_endpoint_mem", "") or "")
        self._element_mem = str(
            cfg.get("element_endpoint_mem")
            or cfg.get("voice_yolo_endpoint_mem")
            or "")
        self._use_mem = (self._transport == "mem"
                         and bool(self._bubble_mem or self._element_mem))
        self._bubble_on = bool(cfg.get("enabled", True))
        self._element_on = bool(cfg.get("element_enabled", True))
        self._conf = float(cfg.get("yolo_conf", 0.25))
        self._iou = float(cfg.get("yolo_iou", 0.5))
        self._econf = float(cfg.get("element_conf",
                                    cfg.get("voice_yolo_conf", 0.25)))
        self._eiou = float(cfg.get("element_iou",
                                   cfg.get("voice_yolo_iou", 0.5)))
        # 批次: 攒够 batch 张或等待 wait_s 后提交; 轮询间隔/整批超时可控。
        self._batch = max(1, int(cfg.get("job_batch_size", 8)))
        self._wait_s = max(0.0, float(cfg.get("job_wait_s", 0.5)))
        self._poll_s = max(0.05, float(cfg.get("job_poll_interval_s", 0.2)))
        self._job_timeout = max(5.0, float(cfg.get("job_timeout_s", 120)))
        # 消费线程等结果的时长: 超过则回退同步检测(避免拖慢整条流水线)
        self._consumer_wait = max(
            0.0, float(cfg.get("job_consumer_wait_s", 15)))
        self._cancel = cancel_event or threading.Event()

        self._cv = threading.Condition()
        self._queue: "queue.Queue" = queue.Queue()
        self._bubble: Dict[int, List[Bubble]] = {}
        self._element: Dict[int, List[ElementDet]] = {}
        self._failed_bubble = set()
        self._failed_element = set()
        self._submitted: Dict[int, None] = {}
        self._submitted_max = 4000
        self._closed = False
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="yolo-jobs")
        self._thread.start()

    # ------------------------------------------------------------------
    # 采集线程: 提交一帧
    # ------------------------------------------------------------------
    def submit(self, fid: int, frame, jpeg_bytes: Optional[bytes] = None) -> None:
        """提交一帧。

        jpeg_bytes: 调用方已编码好的 JPEG 字节(如 OCR 帧缓存), 传入则不再
        重复 imencode; None 时按 frame 现场编码。
        """
        if self._closed or frame is None or not getattr(frame, "size", 0):
            return
        data = jpeg_bytes
        if not data:
            try:
                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            except Exception:
                return
            if not ok:
                return
            data = buf.tobytes()
        with self._cv:
            self._submitted[fid] = None
            while len(self._submitted) > self._submitted_max:
                self._submitted.pop(next(iter(self._submitted)))
        self._queue.put((fid, data, int(frame.shape[1])))

    # ------------------------------------------------------------------
    # 消费线程: 取结果(None = 未就绪/失败, 调用方回退同步)
    # ------------------------------------------------------------------
    def bubble_result(self, fid: int,
                      timeout: Optional[float] = None
                      ) -> Optional[List[Bubble]]:
        return self._wait(self._bubble, self._failed_bubble, fid, timeout)

    def element_result(self, fid: int,
                       timeout: Optional[float] = None
                       ) -> Optional[List[ElementDet]]:
        return self._wait(self._element, self._failed_element, fid, timeout)

    def _wait(self, table, failed, fid: int, timeout: Optional[float]):
        deadline = time.time() + (
            self._consumer_wait if timeout is None else timeout)
        with self._cv:
            while True:
                if fid in table:
                    return table.pop(fid)
                if (fid in failed or fid not in self._submitted
                        or self._closed or self._cancel.is_set()):
                    return None
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cv.wait(min(remaining, 0.25))

    # ------------------------------------------------------------------
    # 后台批处理
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._closed and not self._cancel.is_set():
            try:
                first = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if first is None:               # 关闭哨兵
                return
            batch = [first]
            deadline = time.time() + self._wait_s
            while len(batch) < self._batch:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._closed = True
                    break
                batch.append(nxt)
            try:
                self._process(batch)
            except Exception as exc:
                logger.warning("YOLO任务批处理失败, 回退同步检测: %s", exc)
                self._fail([fid for fid, _, _ in batch])

    def _process(self, batch: List[Tuple[int, bytes, int]]) -> None:
        if self._use_mem:
            self._process_mem(batch)
            return
        tmpdir = tempfile.mkdtemp(prefix="yolojob_")
        items: List[dict] = []
        widths: Dict[int, int] = {}
        try:
            for fid, buf, width in batch:
                path = os.path.join(tmpdir, f"{fid}.jpg")
                with open(path, "wb") as f:
                    f.write(buf)
                items.append({"src": path, "id": fid})
                widths[fid] = width
            if self._bubble_on:
                self._run_kind("bubble", self._bubble_base, items, widths,
                               self._conf, self._iou)
            if self._element_on:
                self._run_kind("element", self._element_base, items, widths,
                               self._econf, self._eiou)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _process_mem(self, batch: List[Tuple[int, bytes, int]]) -> None:
        """内存通道: 整批 JPEG base64 一次同步请求, 不落盘、无 job_id。"""
        items: List[dict] = []
        widths: Dict[int, int] = {}
        for fid, buf, width in batch:
            items.append({
                "id": fid,
                "filename": f"{fid}.jpg",
                "source": {
                    "type": "base64",
                    "encoding": "jpeg",
                    "data": base64.b64encode(buf).decode("ascii"),
                },
            })
            widths[fid] = width
        if self._bubble_on and self._bubble_mem:
            self._run_kind_mem("bubble", self._bubble_mem, items, widths)
        if self._element_on and self._element_mem:
            self._run_kind_mem("element", self._element_mem, items, widths)

    def _run_kind_mem(self, kind: str, url: str, items: List[dict],
                      widths: Dict[int, int]) -> None:
        """同步内存批量检测; 失败则把整批标记为失败, 由消费端回退同步检测。"""
        import requests

        table = self._bubble if kind == "bubble" else self._element
        failed = (self._failed_bubble if kind == "bubble"
                  else self._failed_element)
        conf = self._conf if kind == "bubble" else self._econf
        iou = self._iou if kind == "bubble" else self._eiou
        try:
            resp = requests.post(
                url,
                json={"items": items, "conf": conf, "iou": iou},
                timeout=max(30.0, self._job_timeout))
            data = resp.json()
            if (resp.status_code != 200 or not isinstance(data, dict)
                    or data.get("code", 0) != 0):
                raise _JobError(f"mem {kind} HTTP {resp.status_code}")
            results = list(data.get("results") or [])
        except Exception as exc:
            logger.warning("YOLO %s 内存批量失败: %s", kind, exc)
            with self._cv:
                for it in items:
                    failed.add(int(it["id"]))
                self._cv.notify_all()
            return

        parsed: Dict[int, list] = {}
        for item in results:
            try:
                fid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if item.get("code", -1) != 0:
                parsed[fid] = []
                continue
            if kind == "bubble":
                parsed[fid] = parse_bubble_response(
                    {"results": [item]}, widths.get(fid, 0))
            else:
                parsed[fid] = YoloElementDetector._parse({"results": [item]})
        with self._cv:
            for it in items:
                fid = int(it["id"])
                table[fid] = parsed.get(fid, [])
            self._cv.notify_all()

    def _run_kind(self, kind: str, base: str, items: List[dict],
                  widths: Dict[int, int], conf: float, iou: float) -> None:
        table = self._bubble if kind == "bubble" else self._element
        failed = (self._failed_bubble if kind == "bubble"
                  else self._failed_element)
        try:
            job_id = _submit_job(f"{base}/{kind}/jobs", items, conf, iou)
            results = _poll_job(base, job_id, self._job_timeout,
                                self._poll_s, self._cancel)
        except _JobError as exc:
            logger.warning("YOLO %s 任务失败: %s", kind, exc)
            with self._cv:
                for it in items:
                    failed.add(int(it["id"]))
                self._cv.notify_all()
            return

        parsed: Dict[int, list] = {}
        for item in results:
            try:
                fid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if item.get("code", -1) != 0:
                parsed[fid] = []
                continue
            if kind == "bubble":
                parsed[fid] = parse_bubble_response(
                    {"results": [item]}, widths.get(fid, 0))
            else:
                parsed[fid] = YoloElementDetector._parse({"results": [item]})
        with self._cv:
            for it in items:
                fid = int(it["id"])
                table[fid] = parsed.get(fid, [])
            self._cv.notify_all()

    def _fail(self, fids: List[int]) -> None:
        with self._cv:
            for fid in fids:
                self._failed_bubble.add(fid)
                self._failed_element.add(fid)
            self._cv.notify_all()

    def close(self) -> None:
        """停止后台线程(流水线结束时调用)。"""
        self._closed = True
        self._queue.put(None)
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=3)
