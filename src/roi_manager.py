"""
ROI管理器

负责检测和维护感兴趣区域(ROI), 剔除状态栏、导航栏等干扰区域。

设计原则:
  - ROI是屏幕上的固定视口区域(非内容区域)
  - 内容在ROI内部滚动, ROI边界固定
  - ROI裁剪后保留原始分辨率送入OCR
  - 仅在计算帧差/拉普拉斯时降采样

自适应内容区检测:
  ROI = 持续变化的行带。顶部的OS状态栏与底部的输入框/导航栏在时序上
  "近似静止"(时钟跳动/图标出现属低频事件, 活动率极低), 因此预热期内
  逐帧累计行级活动率, 预热结束时取最长连续高活动带作为内容区, 自然
  排除顶栏/底栏。数据不足或结果不可信时回退到配置margin。
"""

from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.image_utils import to_gray
from src.utils.behavior_logger import BehaviorLogger


class RoiManager:
    """ROI管理器"""

    def __init__(self, config: dict, logger: BehaviorLogger):
        self._margin_top: int = config.get("margin_top", 60)
        self._margin_bottom: int = config.get("margin_bottom", 120)
        self._margin_left: int = config.get("margin_left", 0)
        self._margin_right: int = config.get("margin_right", 0)
        self._recheck_interval: float = config.get("recheck_interval", 5.0)
        self._logger = logger
        self._roi_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._last_recheck_time: float = 0.0

        # 自适应内容区检测参数
        self._adaptive: bool = bool(config.get("adaptive", False))
        self._compute_width: int = int(config.get("compute_width", 160))
        self._noise_floor: float = float(config.get("noise_floor", 2.0))
        self._ratio_min: float = float(config.get("activity_ratio_min", 0.05))
        self._min_content_ratio: float = float(config.get("min_content_ratio", 0.3))
        self._pad_rows: int = int(config.get("pad_rows", 8))

        # 单帧结构法参数(时序法不可信时的兜底, 见 _structural_box)
        self._struct_tol: int = int(config.get("structural_tol", 16))
        self._struct_row_min: float = float(config.get("structural_row_min", 0.12))
        self._struct_panel_min: float = float(config.get("structural_panel_min", 0.90))
        self._struct_panel_rows: int = int(config.get("structural_panel_rows", 30))
        self._struct_max_ratio: float = float(config.get("structural_max_ratio", 0.92))
        self._ref_frame: Optional[np.ndarray] = None   # 首帧(结构法用)

        # 时序活动率缓冲
        self._activity: Optional[np.ndarray] = None   # 每行活跃帧计数
        self._pairs: int = 0                           # 累计帧对数
        self._motion_pairs: int = 0                    # 其中"整屏确实在动"的帧对
        self._prescan_min_pairs: int = int(config.get("prescan_min_pairs", 12))
        self._prescan_min_motion_pairs: int = int(
            config.get("prescan_min_motion_pairs", 5))
        self._prescan_stable_tol: int = int(config.get("prescan_stable_tol", 8))
        self._ref_gray: Optional[np.ndarray] = None    # 上一帧降采样灰度
        self._frame_size: Tuple[int, int] = (0, 0)     # (w, h) 帧尺寸
        self._finalized: bool = False

    def _margin_box(self) -> Tuple[int, int, int, int]:
        """按配置margin计算基准ROI框"""
        w, h = self._frame_size
        x = self._margin_left
        y = self._margin_top
        roi_w = w - self._margin_left - self._margin_right
        roi_h = h - self._margin_top - self._margin_bottom

        if roi_w <= 0 or roi_h <= 0:
            self._logger.log("roi_manager", "warning",
                             f"ROI尺寸异常 / Abnormal ROI size: w={roi_w}, h={roi_h}")
            roi_w = max(roi_w, 100)
            roi_h = max(roi_h, 100)
        return (x, y, roi_w, roi_h)

    # ---- 单帧结构法(时序法不可信时的兜底) ----------------------------------
    @staticmethod
    def _close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
        """把布尔行掩码里 <= max_gap 行的缺口补上(整行被宽气泡占满时会断带)。"""
        out = mask.copy()
        idx = np.flatnonzero(mask)
        if idx.size < 2:
            return out
        gaps = np.diff(idx)
        for (a, b), g in zip(zip(idx[:-1], idx[1:]), gaps):
            if 1 < g <= max_gap + 1:
                out[a + 1:b] = True
        return out

    @staticmethod
    def _longest_run(mask: np.ndarray) -> Tuple[int, int]:
        """返回布尔数组里最长连续 True 段的 (start, length)。"""
        best_start, best_len, cur = 0, 0, None
        for i, a in enumerate(mask):
            if a:
                if cur is None:
                    cur = i
            elif cur is not None:
                if i - cur > best_len:
                    best_start, best_len = cur, i - cur
                cur = None
        if cur is not None and len(mask) - cur > best_len:
            best_start, best_len = cur, len(mask) - cur
        return best_start, best_len

    def _structural_box(self) -> Optional[Tuple[int, int, int, int]]:
        """由**单帧的行级色彩结构**推断聊天视口(不依赖时序活动)。

        为什么 / Why:
          大量真实录屏**开头是静止的**(用户先看着屏幕, 之后才滚动/点语音),
          预热期内没有任何整屏变化 → 行活动率全 0, 时序法必然失败, 只能退回
          固定 margin; 而 margin 与真实 UI 不符时, 顶部标题栏会被 OCR 成正文、
          底部最后几条消息被切掉(实测 432x960 微信: 真实视口 99~879, margin
          给的是 60~840)。单帧结构在这种情况下仍然可用:

          ① 纯色底聊天(微信/QQ 等): 取画面中部的中位色作"聊天底色", 逐行统计
             与底色接近的像素占比, 底色占比高的最长连续行带即聊天视口; 标题栏/
             输入栏是另一种纯色(通常更白), 占比≈0, 自然被排除。
          ② 照片/渐变壁纸聊天: 底色法失效(壁纸不是纯色), 改用"上下纯色面板"
             判据 —— 顶部状态栏/标题栏/横幅与底部输入栏/Tab 栏是**整行同色**的
             面板, 从画面上下边缘向内扫描, 连续的高均匀度行即 chrome, 剩下的
             中段就是聊天视口。

        返回 (x, y, w, h); 两种判据都不可信时返回 None(调用方退回 margin)。
        """
        frame = self._ref_frame
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        if h < 160 or w < 60:
            return None
        arr = frame.astype(np.int16)
        x = self._margin_left
        roi_w = w - self._margin_left - self._margin_right
        if roi_w <= 0:
            return None

        # ① 纯色底法
        c0, c1 = int(h * 0.35), int(h * 0.65)
        if c1 - c0 >= 8:
            bg = np.median(arr[c0:c1].reshape(-1, 3), axis=0)
            dev = np.abs(arr - bg[None, None, :]).max(axis=2)
            row_bg = (dev <= self._struct_tol).mean(axis=1).astype(np.float32)
            k = 9
            row_bg = np.convolve(row_bg, np.ones(k, np.float32) / k, mode="same")
            mask = self._close_gaps(row_bg >= self._struct_row_min, 24)
            start, length = self._longest_run(mask)
            # 覆盖几乎整屏的"带"不是视口(说明 chrome 与聊天底色同色, 判据失效)
            if (self._min_content_ratio * h <= length
                    and length <= self._struct_max_ratio * h):
                return (x, int(start), roi_w, int(length))

        # ② 上下纯色面板法(照片/渐变壁纸)
        row_med = np.median(arr, axis=1)                       # (H, 3)
        row_uni = (np.abs(arr - row_med[:, None, :]).max(axis=2) <= 6).mean(axis=1)
        top = 0
        while top < h and row_uni[top] >= self._struct_panel_min:
            top += 1
        bottom = h
        while bottom > 0 and row_uni[bottom - 1] >= self._struct_panel_min:
            bottom -= 1
        if (top >= self._struct_panel_rows or
                h - bottom >= self._struct_panel_rows):
            top = max(top, 0)
            bottom = min(bottom, h)
            if bottom - top >= self._min_content_ratio * h:
                return (x, int(top), roi_w, int(bottom - top))
        return None

    def _fallback_box(self, margin_box: Tuple[int, int, int, int],
                      reason: str) -> Tuple[int, int, int, int]:
        """时序法不可信时的兜底: 先试单帧结构法, 仍不可信才退配置margin。"""
        box = self._structural_box()
        if box is not None:
            self._roi_box = box
            self._logger.log(
                "roi_manager", "structural",
                f"结构法ROI({reason}): {box}",
                extra={"roi": list(box), "reason": reason})
            return box
        self._logger.log(
            "roi_manager", "adaptive",
            f"{reason}且结构法不可用, 回退margin / fallback to margins",
            extra={"roi": list(margin_box), "reason": reason})
        return margin_box

    def detect_roi(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        """
        从帧中检测ROI

        使用配置的边距裁剪状态栏和导航栏(首帧基准, 预热结束后由
        自适应检测修正)。Uses configured margins to crop status bar and

        返回 (x, y, w, h) 格式的ROI框
        """
        h, w = frame.shape[:2]
        self._frame_size = (w, h)
        self._roi_box = self._margin_box()
        if self._ref_frame is None:
            # 结构法兜底用: 只留首帧(预热期内画面结构不会变)
            self._ref_frame = frame.copy()
        self._logger.log("roi_manager", "detect",
                         f"ROI: x={self._roi_box[0]}, y={self._roi_box[1]}, "
                         f"w={self._roi_box[2]}, h={self._roi_box[3]}, "
                         f"frame_size={w}x{h}")
        return self._roi_box

    @property
    def roi_box(self) -> Tuple[int, int, int, int]:
        return self._roi_box

    def feed_frame(self, frame: np.ndarray) -> None:
        """
        预热期逐帧累计行级活动率

        与上一帧比较: 行平均绝对像素差超过噪声地板且整帧平均差超过
        噪声地板(排除压缩噪声)时, 该行记为一次活跃。活动率 = 活跃帧数 / 帧对数。
        """
        if not self._adaptive or self._finalized:
            return
        h, w = frame.shape[:2]
        self._frame_size = (w, h)
        if self._ref_frame is None:
            self._ref_frame = frame.copy()
        if self._activity is None or self._activity.shape[0] != h:
            self._activity = np.zeros(h, dtype=np.int32)
            self._ref_gray = None
            self._pairs = 0
            self._motion_pairs = 0

        gray = to_gray(frame)
        gray = cv2.resize(gray, (self._compute_width, h),
                          interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._ref_gray is not None:
            diff = np.abs(gray - self._ref_gray).mean(axis=1)
            self._pairs += 1
            if float(diff.mean()) >= self._noise_floor:
                self._motion_pairs += 1
                self._activity += (diff >= self._noise_floor).astype(np.int32)
        self._ref_gray = gray

    def finalize(self) -> Tuple[int, int, int, int]:
        """
        预热结束: 由行活动率求解自适应内容区

        内容区 = 活动率平滑后超过阈值的最长连续行带, 顶边界≈状态栏下沿,
        底边界≈输入框/导航栏上沿。无足够数据或内容带过小(结果不可信)
        时回退到配置margin。Content = the longest contiguous band whose

        返回 (x, y, w, h) 格式的ROI框
        """
        self._finalized = True
        margin_box = self._margin_box()
        if not self._adaptive:
            # 显式关闭自适应: 结构法也不启用, 恒用配置margin
            self._roi_box = margin_box
            return margin_box
        if self._pairs < 10:
            return self._fallback_box(margin_box, "预热数据不足")
        box = self._solve_box()
        if box is None:
            h = self._activity.shape[0] if self._activity is not None else 0
            self._logger.log(
                "roi_manager", "adaptive",
                f"内容带过小, 改用结构法 / Band too small, try structural",
                extra={"frame_h": int(h), "pairs": self._pairs})
            return self._fallback_box(margin_box, "时序活动带过小")
        # Motion proves that pixels belong in the viewport. Stationary pixels
        # need independent boundary evidence before they can be excluded.
        structural_box = self._structural_box() or margin_box
        motion_box = box
        _, motion_top, _, motion_height = box
        _, structural_top, _, structural_height = structural_box
        structural_mid = structural_top + structural_height / 2
        if not motion_top <= structural_mid < motion_top + motion_height:
            top = min(motion_top, structural_top, margin_box[1])
            bottom = max(motion_top + motion_height, structural_top + structural_height)
            box = (box[0], top, box[2], bottom - top)
        self._roi_box = box
        ratio = self._activity.astype(np.float32) / self._pairs
        self._logger.log(
            "roi_manager", "adaptive",
            f"自适应ROI: {box} (pairs={self._pairs}, "
            f"ratio_p50={float(np.median(ratio)):.3f}, "
            f"ratio_max={float(ratio.max()):.3f})",
            extra={"roi": list(box),
                   "motion_roi": list(motion_box),
                   "structural_roi": list(structural_box),
                   "band_top": int(box[1]),
                   "band_bottom": int(box[1] + box[3]),
                   "pairs": self._pairs,
                   "ratio_p50": round(float(np.median(ratio)), 3),
                   "ratio_max": round(float(ratio.max()), 3)})
        return box

    def _solve_box(self) -> Optional[Tuple[int, int, int, int]]:
        """由当前累计活动率求解内容区(**纯函数**, 不改变 ROI/最终化状态)。

        预扫描需要反复"试算"以判断视口是否已收敛(见 `prescan_ready`), 故把
        求解逻辑从 `finalize` 中拆出来。返回 None 表示时序证据不可信。
        """
        if (not self._adaptive or self._pairs < 10
                or self._activity is None):
            return None
        h = self._activity.shape[0]
        ratio = self._activity.astype(np.float32) / self._pairs

        # 短窗口平滑: 消除单行噪声/时间跳动导致的孤立活跃行
        win = max(1, h // 64)
        kernel = np.ones(win, dtype=np.float32) / win
        smooth = np.convolve(ratio, kernel, mode="same")
        # 阈值: 绝对门限为主; 但**滚动很少的录屏**(全程只翻一两屏)里视口行的
        # 活动率可能只有 0.01~0.03, 绝对门限 0.05 会把整条视口判成"无活动"
        # (实测 v1/v3 整片预扫描仍得到 0 活跃行)。故当绝对门限高于"最活跃行的
        # 35%"时改用相对门限, 让"只要变化过就算内容行"成立。
        r_max = float(smooth.max())
        thr = self._ratio_min
        if r_max > 0 and thr > 0.35 * r_max:
            thr = max(0.35 * r_max, 0.004)
        # 桥接小缺口: 视口内个别行(整行被宽气泡占满/恰好无内容经过)可能不活跃
        active = self._close_gaps(smooth >= thr, 24)
        best_start, best_len = self._longest_run(active)
        # 内容带过小 → 时序法不可信(如开头长时间静止的录屏)
        if best_len < self._min_content_ratio * h:
            return None
        top = max(0, best_start - self._pad_rows)
        bottom = min(h, best_start + best_len + self._pad_rows)
        x, _, w, _ = self._margin_box()
        return (x, top, w, bottom - top)

    def probe_box(self) -> Optional[Tuple[int, int, int, int]]:
        """“若此刻定稿”的 ROI(供预扫描收敛判断), 不改变状态。"""
        return self._solve_box()

    def prescan_ready(self, prev_probe=None):
        """预扫描能否提前结束 / whether the ROI prescan can stop early.

        返回 (ready, reason, probe)。判据:
          * 已累计足够帧对, 且**真正有画面的帧对**也足够多(否则活动率还是噪声);
          * 时序解算出的 ROI 与上次探测一致(±容差) → 视口已收敛。
        注意不能"无运动就停": 录屏开头常常静止数十秒才开始滚动(实测 v1 首次
        滚动在 30s), 提前停会把 ROI 交给结构法/margin, 反而裁错。
        """
        if not self._adaptive or self._pairs < self._prescan_min_pairs:
            return False, "", None
        if self._motion_pairs < self._prescan_min_motion_pairs:
            return False, "", None
        box = self._solve_box()
        if box is None:
            return False, "", None
        if prev_probe is not None and all(
                abs(int(a) - int(b)) <= self._prescan_stable_tol
                for a, b in zip(box, prev_probe)):
            return True, f"ROI已收敛({self._pairs}对/{self._motion_pairs}动)", box
        return False, "", box

    def validate_roi(self, frame: np.ndarray, current_time: float) -> bool:
        """
        校验ROI边界是否仍然有效

        每隔recheck_interval秒执行一次, 检查ROI边缘是否有预期的文本结构。

        返回True表示ROI有效
        """
        if current_time - self._last_recheck_time < self._recheck_interval:
            return True
        self._last_recheck_time = current_time

        x, y, w, h = self._roi_box
        roi_gray = to_gray(frame[y:y + h, x:x + w])

        # 检查ROI区域是否有足够的边缘信息(文本存在)
        edges = cv2.Canny(roi_gray, 50, 150)
        edge_density = float(np.sum(edges > 0)) / (w * h)

        is_valid = edge_density > 0.01
        if not is_valid:
            self._logger.log("roi_manager", "validate",
                             f"ROI边缘密度低 / Low edge density: {edge_density:.4f}",
                             extra={"edge_density": round(edge_density, 4)})
        return is_valid

    def should_recheck(self, current_time: float) -> bool:
        """是否需要重新检测ROI"""
        return current_time - self._last_recheck_time >= self._recheck_interval
