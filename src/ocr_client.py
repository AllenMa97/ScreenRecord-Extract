"""
OCR客户端

支持三种模式:
  1. API模式: 调用PaddleOCR AI Studio异步任务API(需配置api_key=TOKEN)
  2. 本地模式: 调用本机paddleocr(需安装paddlepaddle+paddleocr)
  3. Mock模式: 生成模拟OCR结果(用于测试, 无需API)

AI Studio任务API流程:
  1. POST {api_endpoint} 上传图片创建任务, 返回jobId
  2. GET {api_endpoint}/{jobId} 轮询任务状态(pending/running/done/failed)
  3. done后下载resultUrl.jsonUrl对应的jsonl并解析文本

使用前请在config.yaml中配置:
"""

import json
import time
from typing import List, Optional

import numpy as np

from src.data_types import TextLine
from src.utils.image_utils import normalize_for_ocr
from src.utils.behavior_logger import BehaviorLogger


class OcrClient:
    """OCR识别客户端"""

    def __init__(self, config: dict, logger: BehaviorLogger):
        self._mode: str = config.get("mode", "api")
        self._api_endpoint: str = config.get("api_endpoint", "")
        self._api_key: str = config.get("api_key", "")
        self._model: str = config.get("model", "PP-OCRv6")
        self._poll_interval: float = config.get("poll_interval", 5)
        self._lang: str = config.get("lang", "ch")
        self._timeout: int = config.get("timeout", 30)
        # local_http: 服务端按本机路径读图, 需先落盘临时帧
        self._use_angle_cls: bool = bool(config.get("use_angle_cls", False))
        # 传输通道: mem 走内存接口(JPEG base64, 不落盘), legacy 走临时文件+路径接口
        self._transport: str = str(config.get("transport", "legacy")).lower()
        self._mem_endpoint: str = str(config.get("api_endpoint_mem", "") or "")
        self._use_mem: bool = (self._transport == "mem"
                               and bool(self._mem_endpoint))
        self._tmp_dir = None
        # 429限流/5xx/网络错误 → 指数退避重试
        self._max_retries: int = 3
        self._retry_base_delay: float = 1.0
        self._logger = logger
        self._local_ocr = None  # 延迟初始化

        # 检查配置
        if self._mode == "api" and (not self._api_key or not self._api_endpoint):
            self._logger.log("ocr_client", "warning",
                             "API模式但未配置api_key/api_endpoint, 将使用mock模式 / "
                             "API mode but no api_key/api_endpoint, falling back to mock")
            self._mode = "mock"
        if self._mode == "local_http" and not self._api_endpoint:
            self._logger.log("ocr_client", "warning",
                             "local_http模式但未配置api_endpoint, 将使用mock模式 / "
                             "local_http mode but no api_endpoint, falling back to mock")
            self._mode = "mock"

    def _ensure_local_ocr(self) -> None:
        """延迟初始化本地PaddleOCR"""
        if self._local_ocr is None:
            try:
                from paddleocr import PaddleOCR
                self._local_ocr = PaddleOCR(use_angle_cls=True, lang=self._lang,
                                            show_log=False)
                self._logger.log("ocr_client", "local_init",
                                 "本地PaddleOCR初始化成功 / Local PaddleOCR initialized")
            except ImportError:
                self._logger.log("ocr_client", "warning",
                                 "paddleocr包未安装, 使用mock模式 / "
                                 "paddleocr not installed, using mock")
                self._mode = "mock"

    def _submit_job(self, img_bytes: bytes, frame_id: int) -> str:
        """提交OCR任务, 返回jobId"""
        import json
        import requests

        headers = {"Authorization": f"bearer {self._api_key}"}
        data = {
            "model": self._model,
            "optionalPayload": json.dumps({
                "useDocOrientationClassify": False,
                "useDocUnwarping": False,
                "useTextlineOrientation": False,
            }),
        }
        files = {"file": (f"frame_{frame_id}.jpg", img_bytes, "image/jpeg")}
        resp = requests.post(self._api_endpoint, headers=headers, data=data,
                             files=files, timeout=self._timeout)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or "data" not in payload:
            raise RuntimeError(
                "OCR服务返回非job格式; 本地OCR请将ocr.mode设为local_http / "
                "non-job response; use local_http for local OCR service")
        return payload["data"]["jobId"]

    def _encode_jpg(self, roi_frame: np.ndarray) -> bytes:
        """编码ROI帧为JPEG字节"""
        import cv2
        _, encoded = cv2.imencode(".jpg", roi_frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 90])
        return encoded.tobytes()

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """是否为可重试错误(限流/服务端/网络/提交队列满)。

        AI Studio 在提交队列拥塞时返回 **HTTP 400 + code 10010**
        ("任务提交队列已满，请稍后重试")。语义上属于可重试的限流, 但状态码并非
        429, 只看状态码会把它当成不可重试错误直接抛出 → 整轮 OCR 被瞬时拥塞
        打成 0 行(静默产出空结果)。故对 400 需按响应体识别。

        / AI Studio returns HTTP 400 + code 10010 ("submission queue is full,
        retry later") under congestion. It is a retryable rate-limit despite not
        being 429; treat it as such, otherwise a transient hiccup silently
        yields a zero-line OCR result.
        """
        import requests

        if isinstance(exc, requests.HTTPError):
            resp = exc.response
            status = resp.status_code if resp is not None else 0
            if status in (429, 500, 502, 503, 504):
                return True
            if status == 400 and resp is not None:
                try:
                    body = resp.text or ""
                except Exception:
                    body = ""
                return "10010" in body or "队列已满" in body
            return False
        return isinstance(exc, (requests.ConnectionError, requests.Timeout))

    def _with_retry(self, fn, frame_id: int, what: str):
        """指数退避重试包装"""
        last_exc = None
        delay = self._retry_base_delay
        for attempt in range(self._max_retries + 1):
            try:
                return fn()
            except Exception as e:
                last_exc = e
                if not self._is_retryable(e):
                    raise
                if attempt >= self._max_retries:
                    break
                self._logger.log("ocr_client", "retry",
                                 f"{what}重试 {attempt + 1}/{self._max_retries} "
                                 f"(帧{frame_id}): {str(e)[:80]}")
                time.sleep(delay)
                delay *= 2
        raise last_exc

    def submit(self, roi_frame: np.ndarray, frame_id: int = 0,
               timestamp: float = 0.0,
               jpeg_bytes: Optional[bytes] = None) -> str:
        """
        提交OCR任务, 立即返回jobId(不等待结果)
        用于并行流水线: 提交后由轮询线程统一收集结果。
        非API模式返回None

        jpeg_bytes: 调用方已编码好的JPEG字节(与 roi_frame 同像素), 传入则
        免去一次重复 imencode。
        """
        if self._mode != "api":
            return None
        prepared = normalize_for_ocr(roi_frame)
        img_bytes = self._reuse_jpeg(roi_frame, jpeg_bytes)
        if img_bytes is None:
            img_bytes = self._encode_jpg(prepared)
        return self._with_retry(
            lambda: self._submit_job(img_bytes, frame_id),
            frame_id, "OCR提交"
        )

    def poll_once(self, job_id: str, frame_id: int = 0,
                  timestamp: float = 0.0):
        """
        单次轮询任务状态
        pending/running → None(未完成, 下次再查)
        done → 文本行列表
        failed → 抛RuntimeError
        非API模式返回None
        """
        import requests

        if self._mode != "api":
            return None

        def _poll():
            headers = {"Authorization": f"bearer {self._api_key}"}
            resp = requests.get(f"{self._api_endpoint}/{job_id}",
                                headers=headers, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json().get("data", {})
            state = data.get("state", "")
            if state in ("pending", "running"):
                return None
            if state == "done":
                jsonl_url = data["resultUrl"]["jsonUrl"]
                jsonl_resp = requests.get(jsonl_url, timeout=self._timeout)
                jsonl_resp.raise_for_status()
                return self._parse_job_result(jsonl_resp.text, frame_id,
                                              timestamp)
            if state == "failed":
                raise RuntimeError(data.get("errorMsg",
                                            "OCR任务失败 / OCR job failed"))
            raise RuntimeError(f"未知任务状态 / Unknown job state: {state}")

        return self._with_retry(_poll, frame_id, "OCR轮询")

    def recognize(self, roi_frame: np.ndarray, frame_id: int = 0,
                  timestamp: float = 0.0,
                  jpeg_bytes: Optional[bytes] = None) -> List[TextLine]:
        """
        识别ROI帧中的文本

        ROI = Region of Interest (感兴趣区域): 剔除状态栏/导航栏后真正有内容的屏幕区域。

        参数:
            roi_frame: ROI裁剪帧(原始分辨率)
            frame_id: 帧ID
            timestamp: 时间戳
            jpeg_bytes: 调用方已编码好的JPEG字节(与 roi_frame 同像素); 传入则
                免去重复 imencode(None 时按帧现场编码)
        返回:
            文本行列表
        """
        prepared = normalize_for_ocr(roi_frame)

        if self._mode == "mock":
            return self._mock_recognize(prepared, frame_id, timestamp)
        elif self._mode == "local":
            self._ensure_local_ocr()
            if self._local_ocr is not None:
                return self._local_recognize(prepared, frame_id, timestamp)
            return self._mock_recognize(prepared, frame_id, timestamp)
        elif self._mode == "local_http":
            return self._http_recognize(
                prepared, frame_id, timestamp,
                jpeg_bytes=self._reuse_jpeg(roi_frame, jpeg_bytes))
        else:
            return self._api_recognize(prepared, frame_id, timestamp)

    @staticmethod
    def _reuse_jpeg(roi_frame: np.ndarray,
                    jpeg_bytes: Optional[bytes]) -> Optional[bytes]:
        """判断外部JPEG字节能否直接复用。

        normalize_for_ocr 对宽度 ≤1280 的帧是恒等变换(不缩放不改通道), 此时
        字节与发送图完全一致; 超宽帧会被缩放, 复用字节会改变OCR输入, 故放弃。
        """
        if jpeg_bytes is None:
            return None
        try:
            return jpeg_bytes if roi_frame.shape[1] <= 1280 else None
        except (AttributeError, IndexError):
            return None

    def _http_recognize(self, frame: np.ndarray, frame_id: int,
                        timestamp: float,
                        jpeg_bytes: Optional[bytes] = None) -> List[TextLine]:
        """通过本地HTTP OCR服务识别。

        服务契约(7424):
          POST /api/v1/ocr/batch  Content-Type: application/json
          {"files": [{"src": "<本机绝对路径>"}], "use_angle_cls": false}
          → {"code": "0", "results": [{"code": "0",
                "result": [{"P1": "x,y", ... "score": 0.9, "text": "..."}]}]}
        图片需先落盘(服务端按路径读取), 识别完成即删除临时文件。
        """
        import os
        import tempfile

        import cv2
        import requests

        data_bytes = jpeg_bytes
        if data_bytes is None:
            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return []
            data_bytes = buf.tobytes()
        if self._use_mem:
            return self._mem_recognize(frame, frame_id, timestamp, data_bytes)
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.mkdtemp(prefix="screen_ocr_")
        path = os.path.join(self._tmp_dir, f"f{frame_id:06d}.jpg")
        data = None
        try:
            with open(path, "wb") as f:
                f.write(data_bytes)
            resp = requests.post(
                self._api_endpoint,
                json={"files": [{"id": f"f{frame_id}", "src": path}],
                      "use_angle_cls": self._use_angle_cls},
                timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._logger.log("ocr_client", "local_http_error",
                             f"本地OCR调用失败 / local OCR failed: {e}",
                             frame_id=frame_id)
            return []
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

        lines = self._parse_http_result(data, frame.shape, frame_id, timestamp)
        self._logger.log("ocr_client", "recognize",
                         f"本地OCR识别: {len(lines)}行 / {len(lines)} lines",
                         frame_id=frame_id,
                         extra={"line_count": len(lines)})
        return lines

    def _mem_recognize(self, frame: np.ndarray, frame_id: int,
                       timestamp: float, data_bytes: bytes) -> List[TextLine]:
        """内存通道单帧识别: JPEG base64 直传 /api/v1/mem/ocr/batch, 不落盘。

        契约:
          {"items":[{"id":"f1","filename":"f000001.jpg",
                     "source":{"type":"base64","encoding":"jpeg","data":"..."}}],
           "use_angle_cls": false}
          → {"code":"0","results":[{"id":"f1","code":"0","result":[...]}]}
        """
        import requests

        item = self._mem_item(f"f{frame_id}", f"f{frame_id:06d}.jpg", data_bytes)
        try:
            resp = requests.post(
                self._mem_endpoint,
                json={"items": [item], "use_angle_cls": self._use_angle_cls},
                timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._logger.log("ocr_client", "local_http_error",
                             f"内存OCR调用失败 / mem OCR failed: {e}",
                             frame_id=frame_id)
            return []

        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list) or not results:
            return []
        lines = self._parse_result_item(results[0], frame.shape, frame_id,
                                        timestamp)
        self._logger.log("ocr_client", "recognize",
                         f"内存OCR识别: {len(lines)}行 / {len(lines)} lines",
                         frame_id=frame_id,
                         extra={"line_count": len(lines)})
        return lines

    @staticmethod
    def _mem_item(mem_id: str, filename: str, data_bytes: bytes) -> dict:
        """构造内存通道的单张图片 item(JPEG base64)。"""
        import base64

        return {
            "id": mem_id,
            "filename": filename,
            "source": {
                "type": "base64",
                "encoding": "jpeg",
                "data": base64.b64encode(data_bytes).decode("ascii"),
            },
        }

    def _parse_http_result(self, data, shape, frame_id: int,
                           timestamp: float) -> List[TextLine]:
        """解析 /api/v1/ocr/batch 单个文件的响应; 兼容 code 为 "0"/0。"""
        if not isinstance(data, dict) or str(data.get("code", "0")) != "0":
            return []
        results = data.get("results")
        if not isinstance(results, list) or not results:
            return []
        return self._parse_result_item(results[0], shape, frame_id, timestamp)

    def _parse_result_item(self, item, shape, frame_id: int,
                           timestamp: float) -> List[TextLine]:
        """解析 results[] 中单张图片的结果, 兼容 PaddleOCR 2.x/3.x 结构。

        - 2.x: result = [[box, ("text", score)], ...]
               或 [(box, "text", score), ...]
        - 3.x: result = {"rec_texts": [...], "rec_scores": [...],
                         "rec_polys"/"rec_boxes": [...]}
        - 当前服务: result = [{"P1": "x,y", ..., "text": "...", "score": 0.9}]
        """
        if not isinstance(item, dict):
            return []
        code = str(item.get("code", "0"))
        raw = item.get("result")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return []
        if raw is None and "rec_texts" in item:
            raw = item
        # 失败码通常是 result 为空; 若仍带结果则照样解析(兼容宽松服务)
        if code not in ("0", "200") and not raw:
            return []
        if isinstance(raw, dict):
            return self._parse_block(raw, shape, frame_id, timestamp)
        if not isinstance(raw, (list, tuple)):
            return []

        lines: List[TextLine] = []
        for rec in raw:
            if (isinstance(rec, dict)
                    and ("rec_texts" in rec or "prunedResult" in rec)):
                lines.extend(self._parse_block(
                    rec, shape, frame_id, timestamp, offset=len(lines)))
                continue
            line = self._parse_rec(rec, shape, frame_id, timestamp,
                                   index=len(lines))
            if line is not None:
                lines.append(line)
        return lines

    def _parse_block(self, block: dict, shape, frame_id: int, timestamp: float,
                     offset: int = 0) -> List[TextLine]:
        """解析 PaddleOCR 3.x 整块结果(rec_texts / rec_scores / rec_polys)。"""
        if not isinstance(block, dict):
            return []
        if isinstance(block.get("prunedResult"), dict):
            return self._parse_block(block["prunedResult"], shape,
                                     frame_id, timestamp, offset)
        texts = block.get("rec_texts")
        if texts is None:
            texts = block.get("texts")
        if not isinstance(texts, (list, tuple)):
            line = self._parse_rec(block, shape, frame_id, timestamp, offset)
            return [line] if line is not None else []

        scores = block.get("rec_scores")
        if scores is None:
            scores = block.get("scores")
        boxes = (block.get("rec_polys") or block.get("dt_polys")
                 or block.get("rec_boxes") or block.get("boxes"))
        if not isinstance(scores, (list, tuple)):
            scores = []
        if not isinstance(boxes, (list, tuple)):
            boxes = []
        elif (len(boxes) == 4
              and all(isinstance(v, (int, float)) for v in boxes)):
            # 单行时 rec_boxes 可能直接是 [x1,y1,x2,y2]
            boxes = [boxes]

        lines: List[TextLine] = []
        for i, raw_text in enumerate(texts):
            text = str(raw_text or "").strip()
            if not text:
                continue
            bbox = self._bbox_from_value(boxes[i]) if i < len(boxes) else None
            if bbox is None:
                y = (offset + i) * 24
                bbox = (0, y, shape[1], y + 20)
            conf = 1.0
            if i < len(scores):
                try:
                    conf = float(scores[i])
                except (TypeError, ValueError):
                    pass
            lines.append(TextLine(text=text, bbox=bbox, confidence=conf,
                                  frame_id=frame_id, timestamp=timestamp))
        return lines

    def _parse_rec(self, rec, shape, frame_id: int, timestamp: float,
                   index: int = 0):
        """解析单行: dict 或 PaddleOCR 2.x 的 [box, (text, score)] 结构。"""
        text = None
        conf = 1.0
        bbox = None

        if isinstance(rec, dict):
            text = rec.get("text") or rec.get("rec_text") or rec.get("content")
            bbox = self._box_from_points(rec)
            if bbox is None:
                bbox = self._bbox_from_value(
                    rec.get("bbox") or rec.get("box") or rec.get("points")
                    or rec.get("text_region") or rec.get("poly"))
            try:
                conf = float(rec.get("score", rec.get(
                    "confidence", rec.get("rec_score", 1.0))))
            except (TypeError, ValueError):
                conf = 1.0
        elif isinstance(rec, (list, tuple)) and len(rec) >= 2:
            second = rec[1]
            if isinstance(second, str):
                # (box, "text", score)
                text = second
                if len(rec) >= 3:
                    try:
                        conf = float(rec[2])
                    except (TypeError, ValueError):
                        pass
            elif (isinstance(second, (list, tuple)) and second
                  and isinstance(second[0], str)):
                # (box, ("text", score)) — PaddleOCR 2.x 标准结构
                text = second[0]
                if len(second) >= 2:
                    try:
                        conf = float(second[1])
                    except (TypeError, ValueError):
                        pass
            elif isinstance(second, dict):
                text = second.get("text") or second.get("rec_text")
                try:
                    conf = float(second.get("score", second.get(
                        "confidence", 1.0)))
                except (TypeError, ValueError):
                    pass
            bbox = self._bbox_from_value(rec[0])

        if not isinstance(text, str) or not text.strip():
            return None
        if bbox is None:
            # 服务未返回坐标时按行序占位, 至少保证文本不丢
            y = index * 24
            bbox = (0, y, shape[1], y + 20)
        return TextLine(text=text.strip(), bbox=bbox, confidence=conf,
                        frame_id=frame_id, timestamp=timestamp)

    def _bbox_from_value(self, value):
        """把多种坐标表示统一成 (x1, y1, x2, y2)。

        下游气泡几何/收发判定按 (x1,y1,x2,y2) 使用(与云端 OCR 返回的
        rec_boxes 一致), 这里必须输出同一约定。
        支持: 四点多边形/两点矩形/扁平[x1,y1,x2,y2]/
        dict(bbox|box|points|x/y/width/height)。
        """
        if value is None:
            return None
        if hasattr(value, "tolist"):
            try:
                value = value.tolist()
            except Exception:
                pass
        if isinstance(value, dict):
            for key in ("bbox", "box", "points", "poly", "text_region"):
                if key in value:
                    got = self._bbox_from_value(value[key])
                    if got is not None:
                        return got
            nums = {}
            for k, aliases in (("x", ("x", "left")),
                               ("y", ("y", "top")),
                               ("w", ("w", "width")),
                               ("h", ("h", "height"))):
                for a in aliases:
                    if isinstance(value.get(a), (int, float)):
                        nums[k] = float(value[a])
                        break
            if len(nums) == 4 and nums["w"] > 0 and nums["h"] > 0:
                return (int(nums["x"]), int(nums["y"]),
                        int(nums["x"] + nums["w"]),
                        int(nums["y"] + nums["h"]))
            return None
        if not isinstance(value, (list, tuple)) or not value:
            return None
        # 扁平矩形 [x1, y1, x2, y2]
        if (len(value) >= 4
                and all(isinstance(v, (int, float)) for v in value[:4])):
            x1, y1, x2, y2 = (float(v) for v in value[:4])
            x0, y0 = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if w > 0 and h > 0:
                return (int(x0), int(y0), int(x0 + w), int(y0 + h))
            return None
        # 四点多边形 [[x,y], ...]
        pts = []
        for p in value:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    pts.append((float(p[0]), float(p[1])))
                except (TypeError, ValueError):
                    continue
        if len(pts) < 2:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = min(xs), min(ys)
        w, h = max(xs) - x0, max(ys) - y0
        if w <= 0 or h <= 0:
            return None
        return (int(x0), int(y0), int(x0 + w), int(y0 + h))

    def recognize_batch(self, items) -> dict:
        """批量识别: [(roi_frame, frame_id, timestamp[, jpeg_bytes])] → {id: lines}。

        一次请求发送多张图(服务端 /ocr/batch), 降低HTTP与临时文件开销;
        响应中的 src 用于回连帧号, 缺失时按入参顺序兜底。item 第4项为调用方
        已编码的JPEG字节(与像素完全一致), 传入则免去重复 imencode。
        """
        import os
        import tempfile

        import cv2
        import requests

        out = {it[1]: [] for it in items}
        if not items:
            return out
        if self._use_mem:
            return self._mem_recognize_batch(items)
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.mkdtemp(prefix="screen_ocr_")

        paths = {}
        files = []
        for item in items:
            frame, fid, ts = item[0], item[1], item[2]
            data_bytes = item[3] if len(item) > 3 else None
            if data_bytes is None:
                ok, buf = cv2.imencode(".jpg", frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    continue
                data_bytes = buf.tobytes()
            path = os.path.join(self._tmp_dir, f"f{fid:06d}.jpg")
            try:
                with open(path, "wb") as f:
                    f.write(data_bytes)
            except OSError:
                continue
            paths[path] = (fid, ts, frame.shape)
            files.append({"id": f"f{fid}", "src": path})
        if not files:
            return out

        data = None
        try:
            resp = requests.post(
                self._api_endpoint,
                json={"files": files,
                      "use_angle_cls": self._use_angle_cls},
                timeout=min(600.0, self._timeout * len(files)))
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._logger.log("ocr_client", "local_http_error",
                             f"本地OCR批量调用失败 / batch OCR failed: {e}")
            return out
        finally:
            for p in paths:
                try:
                    os.remove(p)
                except OSError:
                    pass

        if not isinstance(data, dict):
            return out
        results = data.get("results")
        if isinstance(results, list):
            pass
        elif isinstance(data.get("result"), list):
            results = data["result"]
        else:
            return out
        by_path = {os.path.normcase(p): v for p, v in paths.items()}
        by_id = {f"f{fid}": (fid, ts, shape)
                 for fid, ts, shape in paths.values()}
        total = 0
        for idx, item in enumerate(results):
            meta = None
            if isinstance(item, dict):
                meta = by_id.get(item.get("id"))
                if meta is None and isinstance(item.get("src"), str):
                    meta = by_path.get(os.path.normcase(item["src"]))
            if meta is None and idx < len(items):
                # 服务未回显id/src时按入参顺序兜底
                meta = (items[idx][1], items[idx][2], items[idx][0].shape)
            if meta is None:
                continue
            fid, ts, shape = meta
            lines = self._parse_result_item(item, shape, fid, ts)
            out[fid] = lines
            total += len(lines)
        self._logger.log("ocr_client", "recognize",
                         f"本地OCR批量: {len(files)}帧/{total}行",
                         extra={"frame_count": len(files),
                                "line_count": total})
        return out

    def _mem_recognize_batch(self, items) -> dict:
        """内存通道批量识别: 多帧 JPEG base64 一次请求, 不落盘。"""
        import cv2
        import requests

        out = {it[1]: [] for it in items}
        mem_items = []
        meta = {}
        for item in items:
            frame, fid, ts = item[0], item[1], item[2]
            data_bytes = item[3] if len(item) > 3 else None
            if data_bytes is None:
                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    continue
                data_bytes = buf.tobytes()
            key = f"f{fid}"
            mem_items.append(self._mem_item(key, f"f{fid:06d}.jpg", data_bytes))
            meta[key] = (fid, ts, frame.shape)
        if not mem_items:
            return out

        try:
            resp = requests.post(
                self._mem_endpoint,
                json={"items": mem_items,
                      "use_angle_cls": self._use_angle_cls},
                timeout=min(600.0, self._timeout * len(mem_items)))
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._logger.log("ocr_client", "local_http_error",
                             f"内存OCR批量调用失败 / mem batch OCR failed: {e}")
            return out

        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            return out

        total = 0
        for idx, result in enumerate(results):
            m = None
            if isinstance(result, dict):
                m = meta.get(result.get("id"))
            if m is None and idx < len(items):
                m = (items[idx][1], items[idx][2], items[idx][0].shape)
            if m is None:
                continue
            fid, ts, shape = m
            lines = self._parse_result_item(result, shape, fid, ts)
            out[fid] = lines
            total += len(lines)
        self._logger.log("ocr_client", "recognize",
                         f"内存OCR批量: {len(mem_items)}帧/{total}行",
                         extra={"frame_count": len(mem_items),
                                "line_count": total})
        return out

    @staticmethod
    def _box_from_points(rec: dict):
        """P1..P4("x,y" 字符串四点) → (x1, y1, x2, y2)。"""
        pts = []
        for key in ("P1", "P2", "P3", "P4"):
            val = rec.get(key)
            if not isinstance(val, str) or "," not in val:
                continue
            try:
                x, y = val.split(",", 1)
                pts.append((float(x), float(y)))
            except ValueError:
                continue
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = min(xs), min(ys)
        w, h = max(xs) - x0, max(ys) - y0
        if w <= 0 or h <= 0:
            return None
        return (int(x0), int(y0), int(x0 + w), int(y0 + h))

    def _api_recognize(self, frame: np.ndarray, frame_id: int,
                       timestamp: float) -> List[TextLine]:
        """通过AI Studio任务API识别(同步)"""
        try:
            job_id = self.submit(frame, frame_id, timestamp)
            if job_id is None:
                return []
            while True:
                lines = self.poll_once(job_id, frame_id, timestamp)
                if lines is not None:
                    break
                time.sleep(self._poll_interval)
        except Exception as e:
            self._logger.log("ocr_client", "api_error",
                             f"API调用失败 / API call failed: {e}",
                             frame_id=frame_id)
            return []

        self._logger.log("ocr_client", "recognize",
                         f"API识别: {len(lines)}行 / {len(lines)} lines",
                         frame_id=frame_id,
                         extra={"line_count": len(lines)})
        return lines

    def _local_recognize(self, frame: np.ndarray, frame_id: int,
                         timestamp: float) -> List[TextLine]:
        """通过本地PaddleOCR识别"""
        try:
            result = self._local_ocr.ocr(frame, cls=True)
        except Exception as e:
            self._logger.log("ocr_client", "local_error",
                             f"本地OCR失败 / Local OCR failed: {e}",
                             frame_id=frame_id)
            return []

        lines = []
        if result and result[0]:
            for item in result[0]:
                box_points = item[0]
                text = item[1][0]
                conf = float(item[1][1])

                xs = [p[0] for p in box_points]
                ys = [p[1] for p in box_points]
                x = int(min(xs))
                y = int(min(ys))
                w = int(max(xs) - min(xs))
                h = int(max(ys) - min(ys))

                if w > 0 and h > 0 and text.strip():
                    lines.append(TextLine(
                        text=text.strip(), bbox=(x, y, w, h),
                        confidence=conf, frame_id=frame_id, timestamp=timestamp
                    ))

        self._logger.log("ocr_client", "recognize",
                         f"本地识别: {len(lines)}行 / {len(lines)} lines",
                         frame_id=frame_id, extra={"line_count": len(lines)})
        return lines

    def _mock_recognize(self, frame: np.ndarray, frame_id: int,
                        timestamp: float) -> List[TextLine]:
        """
        生成模拟OCR结果(用于测试)

        基于图像的行投影生成模拟文本行, 模拟真实OCR的bbox分布。
        """
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        h, w = gray.shape[:2]

        # 用行投影检测文本行位置
        row_sum = gray.sum(axis=1)
        threshold = row_sum.mean() * 0.9

        lines: List[TextLine] = []
        in_line = False
        line_start = 0
        margin = int(w * 0.05)

        for y in range(h):
            is_text_row = row_sum[y] < threshold
            if is_text_row and not in_line:
                in_line = True
                line_start = y
            elif not is_text_row and in_line:
                in_line = False
                line_h = y - line_start
                if line_h > 8:
                    mock_text = f"mock_line_{frame_id}_{line_start}"
                    lines.append(TextLine(
                        text=mock_text,
                        bbox=(margin, line_start, w - 2 * margin, line_h),
                        confidence=0.95, frame_id=frame_id, timestamp=timestamp
                    ))

        self._logger.log("ocr_client", "mock_recognize",
                         f"Mock识别: {len(lines)}行 / {len(lines)} lines",
                         frame_id=frame_id, extra={"line_count": len(lines)})
        return lines

    def _parse_job_result(self, jsonl_text: str, frame_id: int,
                          timestamp: float) -> List[TextLine]:
        """解析任务结果jsonl"""
        import json

        lines: List[TextLine] = []
        for raw_line in jsonl_text.splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            result = obj.get("result", obj) if isinstance(obj, dict) else {}
            if not isinstance(result, dict):
                continue
            ocr_results = result.get("ocrResults", [])
            if not isinstance(ocr_results, list):
                ocr_results = [ocr_results]
            for res in ocr_results:
                if not isinstance(res, dict):
                    continue
                for text, box, conf in zip(*self._extract_res(res)):
                    text = text.strip()
                    bbox = self._normalize_box(box)
                    if not text or bbox is None:
                        continue
                    lines.append(TextLine(
                        text=text, bbox=bbox, confidence=conf,
                        frame_id=frame_id, timestamp=timestamp
                    ))
        return lines

    def _extract_res(self, res: dict):
        """从单个ocrResults项提取(文本, bbox, 置信度)列表"""
        texts, boxes, confs = [], [], []
        pruned = res.get("prunedResult")
        if isinstance(pruned, dict):
            rec_texts = pruned.get("rec_texts") or pruned.get("recTexts") or []
            rec_boxes = pruned.get("rec_boxes") or pruned.get("recBoxes") or []
            rec_scores = pruned.get("rec_scores") or pruned.get("recScores") or []
            for i, text in enumerate(rec_texts):
                box = rec_boxes[i] if i < len(rec_boxes) else None
                conf = rec_scores[i] if i < len(rec_scores) else 1.0
                texts.append(text)
                boxes.append(box)
                confs.append(float(conf))
        else:
            text = res.get("text") or res.get("words") or ""
            if text:
                box = (res.get("rec_boxes") or res.get("recBoxes") or
                       res.get("points") or res.get("bbox") or
                       res.get("location") or res.get("text_box_position"))
                conf = res.get("confidence", res.get("score", 1.0))
                texts.append(text)
                boxes.append(box)
                confs.append(float(conf))
        return texts, boxes, confs

    def _normalize_box(self, box):
        """
        归一化bbox为(x1, y1, x2, y2)(下游气泡几何使用该约定)

        兼容三种格式:
          [x1, y1, x2, y2]                 (rec_boxes)
          [x1, y1, x2, y2, x3, y3, x4, y4] (扁平四点
          [[x, y], [x, y], [x, y], [x, y]] (四点坐标
        """
        if not box:
            return None
        if isinstance(box, dict):
            if {"left", "top", "width", "height"}.issubset(box):
                try:
                    x, y = int(box["left"]), int(box["top"])
                    w, h = int(box["width"]), int(box["height"])
                    return (x, y, x + w, y + h) if w > 0 and h > 0 else None
                except (TypeError, ValueError):
                    return None
            return None
        if not isinstance(box, (list, tuple)):
            return None
        # 扁平矩形 [x1, y1, x2, y2]
        if len(box) == 4 and all(isinstance(p, (int, float)) for p in box):
            x1, y1, x2, y2 = (int(p) for p in box)
            return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None
        # 扁平四点坐标
        if len(box) == 8 and all(isinstance(p, (int, float)) for p in box):
            xs = box[0::2]
            ys = box[1::2]
            x1, y1 = int(min(xs)), int(min(ys))
            return (x1, y1, int(max(xs)), int(max(ys)))
        # 四点坐标列表
        pts = []
        for p in box:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    pts.append((float(p[0]), float(p[1])))
                except (TypeError, ValueError):
                    pass
        if len(pts) < 2:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, y1 = int(min(xs)), int(min(ys))
        return (x1, y1, int(max(xs)), int(max(ys)))

    @property
    def mode(self) -> str:
        return self._mode
