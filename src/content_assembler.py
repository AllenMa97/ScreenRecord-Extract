"""
内容组装器

负责将文本跟踪器的输出组装为最终结构化结果。

流程:
  1. 收集所有跟踪行和新内容行
  2. 按时间顺序排列
  3. 标注内容缺口
  4. 可选: 调用LLM进行OCR纠错和结构化
  5. 输出最终JSON结果
"""

import json
import os
from collections import OrderedDict
from typing import List

from src.bubble_merger import (absorb_wrap_tail_leftovers, classify_side,
                               classify_side_line,
                               drop_out_of_bubble_lines, drop_outside_content_area,
                               drop_system_prompts,
                               drop_ui_chrome, merge_wrapped_lines)
from src.data_types import TrackedLine, TextLine
from src.llm_client import LlmClient
from src.screenshot_filter import (collapse_screenshot_clusters,
                                   detect_screenshot_clusters)
from src.utils.behavior_logger import BehaviorLogger
from src.visual.chat_layout import layout_tracks


class ContentAssembler:
    """内容组装器"""

    def __init__(self, config: dict, logger: BehaviorLogger,
                 output_dir: str = "output"):
        self._logger = logger
        self._output_dir = output_dir
        self._llm = LlmClient(config, logger)
        chat_cfg = (config or {}).get("chat_format", {})
        self._chat_enabled: bool = chat_cfg.get("enabled", True)
        self._center_margin: int = int(chat_cfg.get("center_margin", 20))
        self._all_new_lines: List[TextLine] = []
        self._all_tracked: List[TrackedLine] = []
        self._gaps: List[dict] = []
        self._roi_width: int = 0
        self._frame_provider = None   # 气泡像素验证用帧提供器
        self._bubble_provider = None  # 气泡框方向提示(None=未启用)
        self._bubble_frame_provider = None  # fid -> [(bbox, side)] 气泡布局
        self._content_band = None     # 终版内容带 ROI (x, y, w, h)
        self._roi_origin_provider = None  # fid -> 该帧ROI在整屏中的原点(x, y)

    def set_roi_width(self, width: int) -> None:
        """设置ROI宽度(聊天收发定位用)"""
        self._roi_width = int(width or 0)
        self._llm.set_roi_width(self._roi_width)

    def set_roi_height(self, height: int) -> None:
        """设置ROI高度(聊天时间戳行的顶部条带判定用)"""
        self._llm.set_roi_height(int(height or 0))

    def set_frame_provider(self, provider) -> None:
        """设置按帧序号(1基)取ROI帧的回调, 供气泡像素验证/颜色判定使用。

        同一屏的多行共享 first_seen_frame, 随机读帧(seek+decode)较慢, 这里
        套一层小容量LRU缓存, 避免每行重复解码同一帧。
        """
        self._frame_provider = self._cached_provider(provider)
        self._llm.set_frame_provider(self._frame_provider)

    def set_bubble_provider(self, provider) -> None:
        """设置气泡框方向提示回调: provider(line) -> "收"/"发"/""。

        仅在像素证据与几何留白都判不出方向时使用, 不会覆盖已有可靠证据。
        """
        self._bubble_provider = provider
        self._llm.set_bubble_provider(provider)

    def set_bubble_frame_provider(self, provider) -> None:
        """设置按帧号取该帧全部气泡框的回调: provider(fid) -> [(bbox, side)]。

        用于剔除"帧内有气泡布局、但自身不在任何气泡内"的居中系统提示。
        """
        self._bubble_frame_provider = provider
        self._llm.set_bubble_frame_provider(provider)

    def set_content_band(self, roi_box) -> None:
        """设置终版内容带 ROI(x, y, w, h), 用于剔除顶部/底部页面 UI 文本。"""
        self._content_band = (tuple(int(v) for v in roi_box)
                              if roi_box and len(roi_box) >= 4 else None)

    def set_roi_origin_provider(self, provider) -> None:
        """设置帧 ROI 原点回调: provider(fid) -> (x, y) 整屏坐标。

        跟踪行 bbox 是裁图当时的 ROI 局部坐标, 预热期 ROI 与终版不同, 需按
        每帧自己的原点换算后才能与终版内容带比较。
        """
        self._roi_origin_provider = provider

    def _side_for_line(self, line) -> str:
        # 气泡框(尤其YOLO)比填充色/留白更可靠, 有提示时优先采用
        if self._bubble_provider is not None:
            try:
                side = self._bubble_provider(line)
                if side:
                    return side
            except Exception:
                pass
        return classify_side_line(
            line, self._roi_width, self._center_margin,
            self._chat_enabled, self._frame_provider)

    def _cached_provider(self, provider):
        """给原始帧提供器加LRU缓存(小容量, 同屏帧复用即可)"""
        if provider is None:
            return None
        cache: OrderedDict = OrderedDict()
        max_size = 30

        def cached(frame_id: int):
            if frame_id in cache:
                cache.move_to_end(frame_id)
                return cache[frame_id]
            frame = provider(frame_id)
            if frame is not None and frame.size:
                cache[frame_id] = frame
                while len(cache) > max_size:
                    cache.popitem(last=False)
            return frame
        return cached

    def add_new_lines(self, lines: List[TextLine]) -> None:
        """添加新发现的文本行"""
        self._all_new_lines.extend(lines)

    def add_gap(self, timestamp: float, detail: str) -> None:
        """添加内容缺口记录"""
        self._gaps.append({"timestamp": timestamp, "detail": detail})

    def collect_tracked(self, tracker) -> None:
        """从文本跟踪器收集所有跟踪行"""
        self._all_tracked = tracker.get_all_tracked()

    def get_tracked_lines(self) -> List[TrackedLine]:
        """返回当前(已做气泡合并/系统提示过滤的)跟踪行, 供音频注入排序使用。"""
        return list(self._all_tracked)

    def assemble(self) -> dict:
        """
        组装最终结果。

        返回:
            结构化结果字典
        """
        self._logger.log("content_assembler", "start",
                         f"开始组装: {len(self._all_tracked)}跟踪行, "
                         f"{len(self._all_new_lines)}新行, {len(self._gaps)}缺口")
        if self._chat_enabled:
            self._all_tracked, nicknames, revisits = layout_tracks(self._all_tracked)
            if nicknames or revisits:
                self._logger.log("content_assembler", "layout_roles",
                                 f"识别昵称 {nicknames} 行，重挂回访 {revisits} 行",
                                 extra={"nicknames": nicknames, "revisits": revisits})

        # 内容带外过滤(最早入口): 预热期 ROI 尚未收敛, 顶部"搜索"/"NEW"等页面
        # UI 也会被 OCR 成行; 之后 ROI 收紧到消息内容带, 这些行仍留在跟踪结果里。
        # 按首次出现帧的 ROI 原点换算整屏坐标, 中心落在终版内容带外的直接剔除。
        # / Drop rows outside the final content band (top nav / bottom input bar).
        if self._content_band and self._roi_origin_provider is not None:
            self._all_tracked, band_dropped = drop_outside_content_area(
                self._all_tracked, self._content_band,
                self._roi_origin_provider)
            if band_dropped:
                self._logger.log("content_assembler", "content_band_filter",
                                 f"内容带外过滤: 剔除{band_dropped}条顶部/底部"
                                 f"页面UI文本", extra={"dropped": band_dropped})

        # 居中系统提示过滤(气泡合并前, 最早入口): 时间条/撤回提示/"以下为新消息"/
        # "你已添加好友"等居中系统提示不是聊天消息。提前剔除, 避免它们污染后续
        # 气泡合并的收发方向判定与滚动去重(LLM/降级两条组装路径共用本入口)。
        # HH:MM 时间分隔条由 STAMP_RE 另行处理, 不受影响。
        # / Drop centered system prompts first so they never pollute bubble merge,
        # side detection or de-duplication (shared entry of both assembly paths).
        self._all_tracked, sys_dropped = drop_system_prompts(
            self._all_tracked, self._roi_width, self._center_margin,
            self._chat_enabled)
        if sys_dropped:
            self._logger.log("content_assembler", "system_prompt_filter",
                             f"居中系统提示过滤: 剔除{sys_dropped}条非消息文本",
                             extra={"dropped": sys_dropped})

        # App界面装饰行过滤(CV, 气泡合并前): 顶部防诈骗横幅/运营卡片/对方资料
        # 卡片/底部输入框引导文案被OCR正常读出, 却既不是"收"也不是"发", 直接
        # 输出就是纯假阳性。按"整宽平坦色面板"形态识别, 见 drop_ui_chrome。
        # 同样提前到合并之前, 免得装饰文案参与方向判定/换行合并而带偏正文。
        # / Drop fixed app furniture (banner/promo/profile cards, input hint)
        # before merging, so it never pollutes side detection or wrap merging.
        self._all_tracked, chrome_dropped = drop_ui_chrome(
            self._all_tracked, self._frame_provider, self._chat_enabled,
            bubble_frame_provider=self._bubble_frame_provider)
        if chrome_dropped:
            self._logger.log("content_assembler", "ui_chrome_filter",
                             f"App界面装饰过滤: 剔除{len(chrome_dropped)}条"
                             f"横幅/卡片/输入框文案",
                             extra={"dropped": len(chrome_dropped),
                                    "reason": "panel_with_ui_copy",
                                    "texts": chrome_dropped})

        # 框外居中行过滤(气泡布局已知时): 平台提示没有气泡框, 关键词表覆盖
        # 不到的措辞会散成假消息; 只删"帧内>=2个气泡 + 中心不在框内 + 判不出
        # 收发"的行, 保守取向见 drop_out_of_bubble_lines。
        self._all_tracked, outside_dropped = drop_out_of_bubble_lines(
            self._all_tracked, self._bubble_frame_provider,
            self._roi_width, self._center_margin, self._chat_enabled,
            self._frame_provider)
        if outside_dropped:
            self._logger.log("content_assembler", "out_of_bubble_filter",
                             f"框外居中行过滤: 剔除{outside_dropped}条无气泡"
                             f"系统提示", extra={"dropped": outside_dropped})

        # 气泡内换行合并(CV侧几何方案, 先于LLM): 一条长消息被界面自动换行后,
        # OCR返回多行, 若不合并会被拆成多条语义不完整的结果并带偏后续消息的
        # 合并/时间/归属。几何合并独立于LLM, 两条组装路径统一受益。
        side_fn = self._side_for_line  # noqa: E731
        merged, merged_count = merge_wrapped_lines(
            self._all_tracked, side_fn, self._frame_provider, self._roi_width,
            bubble_frame_provider=self._bubble_frame_provider)
        if merged_count:
            self._logger.log("content_assembler", "wrapped_merge",
                             f"气泡内换行合并: {merged_count}处碎片合并为完整消息",
                             extra={"merged": merged_count})
        self._all_tracked = merged

        # 换行尾片段归属(合并之后): 滚动使长消息的父行滚出画面、只剩最后一行
        # 残留在顶部边缘时, 该尾行会被OCR重新识别成独立文本行, 直接输出就会把
        # 同一条消息的尾巴重复输出一次。此处按"真后缀 + 时序 + 同向"把这类尾
        # 片段归回父消息(即丢弃), 见 absorb_wrap_tail_leftovers。
        self._all_tracked, tail_dropped = absorb_wrap_tail_leftovers(
            self._all_tracked, side_fn)
        if tail_dropped:
            self._logger.log("content_assembler", "wrap_tail_absorb",
                             f"换行尾片段归属: {tail_dropped}条尾部残片归回父消息",
                             extra={"absorbed": tail_dropped})

        # 截图消息过滤(几何合并后、LLM增强前): 收发双方发送的 App 截图内部
        # 文字会被OCR识别成聊天行, 检测到截图簇后整簇折叠为 [图片消息] 占位,
        # 避免截图文字污染聊天正文; 占位行方向用纯几何位置(右=发, 左=收)。
        shot_clusters = detect_screenshot_clusters(self._all_tracked,
                                                   self._roi_width)
        if shot_clusters:
            shot_count = sum(len(c) for c in shot_clusters)
            self._all_tracked = collapse_screenshot_clusters(
                self._all_tracked, shot_clusters,
                lambda bbox: classify_side(bbox, self._roi_width,
                                           self._center_margin,
                                           self._chat_enabled))
            self._logger.log("content_assembler", "screenshot_filter",
                             f"截图过滤: {len(shot_clusters)}个截图簇, "
                             f"{shot_count}行截图文字折叠为[图片消息]",
                             extra={"clusters": len(shot_clusters),
                                    "rows": shot_count,
                                    "texts": [[(ln.text or "").strip()
                                               for ln in c]
                                              for c in shot_clusters]})

        # 使用LLM增强(如果启用)或基础组装
        # 诊断: 落盘跟踪行明细(文本/首末时间/观测次数), 供分析"同一消息被重复
        # 输出成多行"与"噪声行"的成因(行为日志而非黑盒LLM thinking)。
        self._logger.log(
            "content_assembler", "tracked_dump",
            f"跟踪行明细 {len(self._all_tracked)}条",
            extra={"lines": [
                {"text": ln.text,
                 "t0": round(float(ln.first_timestamp), 2),
                 "t1": round(float(ln.last_timestamp), 2),
                 "obs": ln.observation_count()}
                for ln in self._all_tracked]})
        result = self._llm.enhance_result(self._all_tracked, self._gaps)

        # 添加统计信息
        result["statistics"] = {
            "total_tracked_lines": len(self._all_tracked),
            "total_new_lines": len(self._all_new_lines),
            "total_gaps": len(self._gaps),
            "llm_enhanced": result.get("llm_enhanced", False),
        }

        self._logger.log("content_assembler", "complete",
                         f"组装完成: {result['statistics']}")
        return result

    def save(self, result: dict, video_name: str = "") -> str:
        """保存结果到文件。

        按视频名输出 extracted_content_<视频名>.json, 多视频结果互不覆盖;
        不再生成通用 extracted_content.json, 避免多视频下最后运行覆盖混淆。
        """
        os.makedirs(self._output_dir, exist_ok=True)
        filename = f"extracted_content_{video_name}.json" if video_name else "extracted_content.json"
        path = os.path.join(self._output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        return path
