import json
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from src.audio.data_types import VoiceEvent, VoiceUtterance
from src.audio.playback_evidence import _contrast
from src.audio.report_merge import pair_voice_events
from src.audio import transcriptor
from src.data_types import TextLine, TrackedLine
from src.llm_client import LlmClient
from src.message_bubble_tracker import MessageBubbleTracker
from src.ocr_client import OcrClient
from src.pipeline import ExtractionPipeline
from src.roi_manager import RoiManager
from src.utils.behavior_logger import BehaviorLogger
from src.visual.chat_layout import frame_text_roles, inline_clock_heights, layout_tracks


def line(text, box, frame=1):
    return TextLine(text=text, bbox=box, confidence=1.0, frame_id=frame)


def track(row):
    return TrackedLine(line_id=str(id(row)), text=row.text, bbox=row.bbox,
                       first_bbox=row.bbox, confidence=row.confidence, first_seen_frame=row.frame_id,
                       last_seen_frame=row.frame_id, observations=[row])


def test_viewport_keeps_stationary_region_when_activity_is_local(monkeypatch, tmp_path):
    manager = RoiManager({"adaptive": True, "margin_top": 60, "margin_bottom": 120},
                         BehaviorLogger(str(tmp_path)))
    manager.detect_roi(np.zeros((960, 432, 3), dtype=np.uint8))
    manager._pairs = 15
    manager._activity = np.zeros(960, dtype=np.int32)
    monkeypatch.setattr(manager, "_solve_box", lambda: (0, 555, 432, 335))
    monkeypatch.setattr(manager, "_structural_box", lambda: (0, 104, 432, 790))
    assert manager.finalize() == (0, 60, 432, 834)
    monkeypatch.setattr(manager, "_solve_box", lambda: (0, 165, 432, 680))
    assert manager.finalize() == (0, 165, 432, 680)


def test_sidebar_and_card_controls_have_local_scope():
    image = np.zeros((160, 360, 3), dtype=np.uint8)
    image[:, :120] = 80
    sidebar = line("会话一", (12, 35, 58, 55))
    title = line("我们明天见", (155, 65, 229, 85))
    footer = line("查看详情", (170, 88, 218, 107))
    roles = frame_text_roles([sidebar, title, footer], image, landscape=True)
    assert roles == {id(sidebar): "sidebar", id(footer): "card_action"}
    assert not frame_text_roles([footer], image)
    assert frame_text_roles([sidebar, title], None, landscape=True,
                            previous_sidebar=[sidebar]) == {id(sidebar): "sidebar"}
    assert not frame_text_roles([title], None, landscape=True, previous_sidebar=[sidebar])


def test_ordered_keyboard_rows_isolate_draft():
    rows = [line("聊天正文", (200, 80, 285, 101)),
            line("草稿", (65, 120, 127, 138)),
            line("收到", (15, 150, 59, 169)),
            line("好的", (84, 150, 125, 169)),
            line("QWERTY", (20, 180, 290, 199)),
            line("ASDFGH", (44, 200, 307, 219))]
    roles = frame_text_roles(rows, None)
    assert id(rows[0]) not in roles
    assert [roles[id(row)] for row in rows[1:]] == ["keyboard_or_composer"] * 5


def test_receipts_repeat_on_aligned_rows_and_leave_typed_time():
    first = line("09:12W", (351, 108, 405, 129))
    second = line("09:14V/", (350, 251, 407, 273))
    typed = line("ok 8:15", (285, 304, 351, 327))
    separate = line("8:50", (75, 362, 113, 382))
    assert frame_text_roles([first, typed, separate], None) == {}
    assert frame_text_roles([first, second, typed, separate], None) == {
        id(first): "bubble_footer", id(second): "bubble_footer"}


def test_trailing_clock_cleanup_uses_independent_visible_footer():
    pipe = ExtractionPipeline.__new__(ExtractionPipeline)
    pipe._ocr_min_conf = pipe._ocr_short_conf = 0.8
    body = line("收到消息", (35, 110, 134, 137))
    separate = line("20:17", (148, 126, 190, 143))
    fused = line("操作完成20:17", (36, 155, 190, 185))
    typed = line("ok 8:15", (285, 191, 351, 214))
    assert pipe._clean_ocr_lines([fused, typed]) == [fused, typed]
    clocks = inline_clock_heights([body, separate, fused, typed], {})
    cleaned = pipe._clean_ocr_lines([fused, typed], clock_heights=clocks)
    assert [row.text for row in cleaned] == ["操作完成", "ok 8:15"]


def test_scroll_votes_require_same_text_and_cannot_create_tracks(tmp_path):
    tracker = MessageBubbleTracker({}, BehaviorLogger(str(tmp_path)))
    tracker.set_roi_dimensions(960, 432)
    box = (70, 110, 115, 136)
    tracker.update(1, 0.0, [line("收到了", box)])
    assert tracker.update(2, 0.1, [line("收到", box, 2)], allow_new=False) == []
    assert tracker.update(3, 0.2, [line("收到了", box, 3)], allow_new=False) == []
    tracked, = tracker.get_all_tracked()
    assert [row.text for row in tracked.observations] == ["收到了", "收到了"]


@pytest.mark.parametrize("transport", ["mem", "legacy"])
def test_http_ocr_timeout_reaches_pipeline_failure_handler(monkeypatch, tmp_path, transport):
    client = OcrClient({"mode": "local_http", "transport": transport,
                        "api_endpoint": "http://localhost/ocr",
                        "api_endpoint_mem": "http://localhost/mem/ocr"},
                       BehaviorLogger(str(tmp_path)))
    client._tmp_dir = str(tmp_path)

    def fail(*args, **kwargs):
        raise requests.ReadTimeout()

    monkeypatch.setattr(requests, "post", fail)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(requests.ReadTimeout):
        client.recognize(frame, frame_id=1)
    with pytest.raises(requests.ReadTimeout):
        client.recognize_batch([(frame, 1, 0.0), (frame, 2, 0.1)])


def test_revisit_requires_neighbours_and_preserves_same_text_occurrences():
    first = [track(line(text, (18, y, 124, y + 20), 1))
             for y, text in zip((60, 105, 150), ("上面一条", "收到", "下面一条"))]
    revisit = [track(line(text, (18, y, 124, y + 20), 8))
               for y, text in zip((88, 133, 178), ("上面一条", "收到", "下面一条"))]
    other = track(line("收到", (260, 80, 320, 100), 12))
    kept, _, merges = layout_tracks(first + revisit + [other])
    assert kept == first + [other]
    assert merges == 3
    opposite = [track(line(row.text, (240, row.bbox[1], 370, row.bbox[3]), 18))
                for row in (entry.observations[0] for entry in first)]
    assert layout_tracks(first + opposite)[2] == 0


def test_revisit_pairs_repeated_text_under_aligned_anchors():
    def screen(offset, frame):
        return [track(line(text, (18, y + offset, 124, y + offset + 20), frame))
                for y, text in ((20, "收到"), (50, "第一条锚点"), (80, "第二条锚点"),
                                (110, "第三条锚点"), (150, "收到"))]

    first, revisit = screen(0, 1), screen(140, 2)
    kept, _, merged = layout_tracks(first + revisit)
    assert kept == first
    assert merged == len(first)


def test_standalone_clock_bubble_is_body_in_both_assembly_paths(tmp_path):
    client = LlmClient({"chat_format": {"roi_width": 432}}, BehaviorLogger(str(tmp_path)))
    client.set_roi_height(960)
    divider = track(line("09:12", (195, 94, 235, 109)))
    body = track(line("8:50", (76, 139, 119, 161)))
    footer = track(line("09:13", (173, 207, 217, 222)))
    status = track(line("9:41", (16, 7, 53, 24)))
    client.set_bubble_frame_provider(lambda _: [((188, 88, 242, 115), "收"),
                                                ((63, 130, 137, 171), "收"),
                                                ((63, 193, 228, 232), "收")])
    tracks = [status, divider, body, footer]
    assert "“8:50”" in client._build_prompt(tracks, [])
    assert "“09:13”" not in client._build_prompt(tracks, [])
    result = client._assemble_without_llm(tracks, [])
    assert [s["content"] for s in result["sections"]] == ["- 09:12 [收] ：8:50"]


def test_model_assembly_keeps_independent_equal_messages(tmp_path):
    client = LlmClient({"chat_format": {"roi_width": 432}}, BehaviorLogger(str(tmp_path)))
    tracks = [track(line("我也是", (68, 105, 119, 124))),
              track(line("我也是", (68, 165, 119, 184))),
              track(line("我也是", (68, 225, 119, 244), frame=2))]
    rendered = "- +0s [收] ：我也是"

    def assemble(count):
        data = {"sections": [{"content": "\n".join([rendered] * count)}]}
        return client._parse_response({"choices": [{"message": {"content": json.dumps(data)}}]},
                                      tracks, [])

    result = assemble(4)
    assert result["llm_enhanced"]
    assert len(result["sections"][0]["content"].splitlines()) == 3
    incomplete = assemble(1)
    assert not incomplete["llm_enhanced"]
    assert len(incomplete["sections"][0]["content"].splitlines()) == 3


def test_local_reversible_change_and_unresolved_playbacks():
    base = np.full((40, 40), 100, dtype=np.uint8)
    active = base.copy()
    active[5:15, 8:12] = 20
    assert _contrast([base, active, active, base], (0, 0, 40, 40)) is not None
    assert _contrast([base, active, active, active], (0, 0, 40, 40)) is None
    bubble = VoiceEvent(0, side="收", box=(10, 40, 80, 30))
    utterances = [VoiceUtterance(1, 3, "第一次"), VoiceUtterance(5, 8, "再次播放"),
                  VoiceUtterance(9, 11, "保留不确定的转写")]
    events = pair_voice_events([bubble], utterances, playback_evidence={0: bubble, 1: bubble})
    assert [event["side"] for event in events] == ["收", "收", None]
    assert events[0]["message_anchor"] == events[1]["message_anchor"]
    assert events[2]["text"] == utterances[2].text
    bubble.audio_duration = 4.0
    abstained = pair_voice_events([bubble], [], order_bubbles=[VoiceEvent(0)], playback_evidence={})
    assert abstained[0]["audio_duration"] == 4.0


def test_digital_silence_skips_asr_request(monkeypatch, tmp_path):
    path = tmp_path / "silent.wav"
    path.touch()
    decoded = SimpleNamespace(has_audio=True, samples=np.zeros(16000),
                              sample_rate=16000, duration=1.0)
    monkeypatch.setattr(transcriptor, "decode_audio", lambda *_: decoded)
    result = transcriptor.transcribe_media(str(path), object())
    assert result.has_audio and result.vad_utterances == 0
    assert result.segments == []
