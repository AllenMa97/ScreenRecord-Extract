import numpy as np

from src.data_types import TextLine
from src.pipeline import ExtractionPipeline
from src.visual.chat_scene import GALLERY_VIEWER, viewer_page_title


def line(text, box):
    return TextLine(text=text, bbox=box, confidence=1.0)


def test_flat_page_produces_only_a_candidate():
    pipeline = ExtractionPipeline.__new__(ExtractionPipeline)
    pipeline._chat_scene_filter = True
    pipeline._chat_wall_ratio = 0.35
    pipeline._frame_chat = {}
    pipeline._plain_page_candidates = set()
    events = []
    pipeline._logger = type("Log", (), {"log": lambda self, *args, **kw: events.append(args)})()
    pipeline._mark_chat_scene(1, 0.0, np.full((80, 160, 3), 25, dtype=np.uint8))
    assert not pipeline._frame_chat
    assert pipeline._plain_page_candidates == {1}
    assert events[0][1] == "scene_candidate"


def test_viewer_title_requires_a_control():
    title = line("图片预览", (170, 30, 250, 54))
    counter = line("1 / 3", (188, 840, 242, 863))
    assert viewer_page_title([title], 432) == ""
    assert viewer_page_title([title], 432, plain_candidate=True) == "图片预览"
    assert viewer_page_title([counter, title], 432) == "图片预览"


def test_viewer_title_with_composer_or_chat_divider_stays_in_chat():
    title = line("位置预览", (170, 30, 250, 54))
    back = line("‹", (17, 28, 29, 58))
    composer = line("输入消息", (60, 900, 143, 930))
    divider = line("09:12", (196, 110, 240, 130))
    assert viewer_page_title([title, back], 432) == "位置预览"
    assert viewer_page_title([title, back, composer], 432) == ""
    assert viewer_page_title([title, back, divider], 432) == ""


def test_gallery_page_counter_and_document_continuity():
    counter = line("18 / 23", (247, 76, 324, 98))
    title = line("示例文档", (185, 276, 390, 300))
    body = line("这里是同一文档的正文", (55, 350, 300, 370))
    previous = ["18/23", title.text, body.text]
    assert viewer_page_title([counter, title, body], 576) == GALLERY_VIEWER
    assert viewer_page_title([title, body], 576, preceding_gallery_texts=previous) == GALLERY_VIEWER
    assert viewer_page_title([title], 576, preceding_gallery_texts=previous) == ""
    reply = line("看到了，谢谢", (70, 120, 260, 143))
    assert viewer_page_title([reply], 576, preceding_gallery_texts=previous) == ""
    assert viewer_page_title([counter, title, body, line("输入消息", (60, 900, 144, 920))], 576) == ""
