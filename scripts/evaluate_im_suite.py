"""Verify rendered media against frame and audio GT and optionally score local extraction."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from difflib import SequenceMatcher

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "synthetic/im_suite"
sys.path.insert(0, str(ROOT))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pcm(path):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vn",
                                   "-f", "s16le", "-ar", "48000", "-ac", "1", "-"])
    return np.frombuffer(data, dtype="<i2")


def check(folder, scene):
    messages = scene["messages"]
    playback = scene["playback_events"]
    video = folder / f'{scene["id"]}.mp4'
    media = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]))
    image, sound = (next(s for s in media["streams"] if s["codec_type"] == kind)
                    for kind in ("video", "audio"))
    w, h = scene["style"]["width"], scene["style"]["height"]
    n = scene["frame_count"]
    assert (image["width"], image["height"], image["r_frame_rate"], int(image["nb_frames"])) == (w, h, "30/1", n)
    assert (sound["sample_rate"], sound["channels"]) == ("48000", 1)
    assert 25 <= n / 30 <= 240 and 10 <= len(messages) <= 35
    assert 3 <= sum(m["type"] == "voice" for m in messages) <= 25
    track = pcm(video)
    assert abs(len(track) - n * 1600) <= 1024
    matches = []
    mask = np.ones(len(track), dtype=bool)
    clips = {}
    for m in messages:
        if not m["tts_file"]:
            continue
        clip = pcm(OUT / m["tts_file"])
        assert len(clip) == m["audio_samples"]
        assert m["screen_text"] == f'{-(-len(clip)//48000)}″'
        assert bool(m.get("playbacks")) == m["played"]
        clips[m["id"]] = clip
    previous_end = 0
    for event in playback:
        clip = clips[event["message_id"]][event["source_start_sample"]:event["source_end_sample"]]
        assert len(clip) == event["source_end_sample"] - event["source_start_sample"] > 0
        if event["speed"] != 1:
            clip = np.frombuffer(subprocess.check_output(
                ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "-",
                 "-af", f'atempo={event["speed"]}', "-f", "s16le", "-"],
                input=clip.astype("<i2").tobytes()), dtype="<i2")
        start = event["start_sample"]
        end = start + len(clip)
        assert previous_end <= start < end <= n * 1600 and len(clip) == event["audio_samples"]
        assert abs(event["end_s"] - end/48000) < 1e-9
        previous_end = end
        reference = clip.astype(np.float64)
        decoded = track[start:end].astype(np.float64)
        reference -= reference.mean()
        decoded -= decoded.mean()
        matches.append(float((reference*decoded).sum() /
                             np.sqrt((reference**2).sum() * (decoded**2).sum())))
        mask[max(0, start - 1024):end + 1024] = False
    quiet_rms = np.sqrt(np.mean(track[mask].astype(np.float64) ** 2))
    assert (not matches or min(matches) > .97) and quiet_rms < 5
    ids = {m["id"] for m in messages}
    seen = set()
    dwell = Counter()
    playback_frames = Counter()
    actions = iter(scene["actions"])
    act = next(actions)
    assert act["start_frame"] == 0
    count = 0
    with (folder / "frames.jsonl").open(encoding="utf-8") as handle:
        for count, line in enumerate(handle, 1):
            row = json.loads(line)
            index = count - 1
            assert row["frame_idx"] == index
            assert abs(row["timestamp_s"] - index/30) < 1e-6
            shown = {m["id"] for m in row["visible_messages"]}
            seen.update(shown)
            assert shown <= ids
            assert all(int(m[1:]) <= row["message_count"] for m in shown)
            if row["action"] not in ("swipe", "jump_to_latest", "scroll", "scroll_back"):
                dwell.update(m["id"] for m in row["visible_messages"] if not m["clipped"])
            if index == act["end_frame_exclusive"]:
                act = next(actions)
                assert act["start_frame"] == index
            assert act["start_frame"] <= index < act["end_frame_exclusive"]
            assert (row["action"], row["playing_message_id"], row["keyboard"]) == (act["action"], act["message_id"], act["keyboard"])
            assert not act["message_id"] or act["message_id"] in shown
            assert row["overlay"] == act["overlay"] and row["playback_id"] == act.get("playback_id")
            if row["playback_id"]:
                playback_frames[row["playback_id"]] += 1
            for item in row["lines"] + row["visible_messages"]:
                x1, y1, x2, y2 = item["bbox"]
                assert 0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h, item
    assert count == act["end_frame_exclusive"] == n and seen == ids, ids - seen
    assert next(actions, None) is None and load(folder / "messages.json") == messages
    for event in playback:
        assert playback_frames[event["id"]] == -(-event["audio_samples"]//1600)
    return dict(id=scene["id"], width=w, height=h, seconds=n / 30, frames=n,
                messages=len(messages), voice=sum(bool(m["tts_file"]) for m in messages),
                played=len({e["message_id"] for e in playback}), playback_events=len(playback),
                min_audio_correlation=round(min(matches), 5) if matches else None,
                off_playback_rms=round(float(quiet_rms), 4),
                no_full_dwell_ids=sorted(ids - {m for m, frames in dwell.items() if frames >= 6}))


def normalize(s):
    return re.sub(r"[^\w]", "", s.casefold())


def score(result, scene):
    lines = (line for section in result.get("sections", []) for line in section.get("content","").splitlines())
    sections = "\n".join(
        re.sub(r"^\s*-\s*(?:\d{1,2}:\d{2}\s*)?(?:\[(?:发|收)\]\s*)?[:：]?\s*", "", line)
        for line in lines if not re.match(r"^\s*-\s*\+[\d:.]+s\s+\[语音\]", line)
    )
    extracted = normalize(sections)
    texts = [(m["id"], normalize(m.get("reply_body", m["screen_text"])))
             for m in scene["messages"] if m["type"] in ("text", "reply")]
    expected_counts = Counter(value for _, value in texts)
    remaining = Counter({value: extracted.count(value) for value in expected_counts})
    output_lines = Counter(normalize(line) for line in sections.splitlines())
    duplicates = [value for value, count in expected_counts.items() if output_lines[value] > count]
    missed = []
    for mid, value in texts:
        if remaining[value]:
            remaining[value] -= 1
        else:
            missed.append(mid)
    audio = result.get("audio", {})
    segments = audio.get("segments", [])
    played = [m for m in scene["messages"] if m["played"]]
    messages = {m["id"]: m for m in played}
    playback = scene["playback_events"]
    overlaps = [[j for j, s in enumerate(segments) if min(s["end"], e["end_s"]) -
                 max(s["start"], e["start_s"]) > .08] for e in playback]
    # The transcriber may submit the full clip to ASR when VAD reports zero utterances.
    vad_segments = segments if audio.get("vad_utterances") != 0 else []
    vad_overlaps = overlaps if vad_segments else [[] for _ in playback]
    covered_segments = {j for matches in vad_overlaps for j in matches}
    similarities = []
    playback_scores = []
    for event, matches in zip(playback, overlaps):
        m = messages[event["message_id"]]
        complete = event["source_start_sample"] == 0 and not event["interrupted"]
        transcript = normalize("".join(segments[j].get("text") or "" for j in matches))
        similarity = None
        if complete and transcript:
            similarity = round(SequenceMatcher(None, normalize(m["spoken_text"]), transcript, autojunk=False).ratio(), 4)
            similarities.append(similarity)
        playback_scores.append(dict(id=event["id"], segment_indices=matches, similarity=similarity))
    negative_hits = []
    for m in scene["messages"]:
        if m["negative_sample"] and m["type"] in ("system", "card", "voice"):
            needle = (m["screen_text"] if m["type"] != "voice" else m["spoken_text"]).split("\n")[0]
            if normalize(needle) and normalize(needle) in extracted:
                negative_hits.append(m["id"])
    chrome = [s for s in ("输入消息", "查看详情", "QWERTY", "09:12", "09:13", "09:14",
                          "小梅", "阿榆", "小林", "设计文件", "咖啡预订", "打印店",
                          "日程提醒", "缴费提醒", "位置预览", "以下是未读消息", "先跟店里说四位")
              if s in sections and all(normalize(s) not in value for _, value in texts)]
    events = result.get("voice_events", [])
    covered = []
    for m in played:
        needle = normalize(m["spoken_text"])
        candidates = [(SequenceMatcher(None, needle, normalize(event.get("text") or ""),
                                       autojunk=False).ratio(), event)
                      for event in events if event.get("matched")]
        quality, event = max(candidates, key=lambda item: item[0], default=(0, {}))
        covered.append(dict(id=m["id"], similarity=round(quality, 4), detected_side=event.get("side"),
                            expected_side="send" if m["role"] == "a" else "receive"))
    return dict(text_hits=len(texts)-len(missed), text_total=len(texts), missed_ids=missed,
                possible_duplicates=duplicates, negative_hits=negative_hits, possible_ui_leaks=chrome,
                asr_similarity=round(sum(similarities)/len(similarities), 4) if similarities else None,
                audio_reason=audio.get("reason"), asr_scored_events=len(similarities),
                asr_segments=len(segments), asr_text_segments=sum(bool(s.get("text")) for s in segments),
                vad_playbacks_hit=sum(bool(row) for row in vad_overlaps),
                vad_playbacks_total=len(playback), vad_unmatched_segments=len(vad_segments)-len(covered_segments),
                vad_split_playbacks=sum(len(row) > 1 for row in vad_overlaps),
                vad_merged_segments=sum(sum(j in row for row in vad_overlaps) > 1 for j in covered_segments),
                vad_fallback_asr_segments=len(segments)-len(vad_segments),
                playback_alignment=playback_scores, voice_events=len(events), voice_alignment=covered)


def extract(folder, scene):
    from src.config_loader import Config
    from src.pipeline import ExtractionPipeline

    output = folder / "extraction"
    output.mkdir(exist_ok=True)
    saved = output / f'extracted_content_{scene["id"]}.json'
    if saved.exists() and saved.stat().st_mtime >= (folder / f'{scene["id"]}.mp4').stat().st_mtime:
        return score(load(saved), scene)
    config = Config(str(ROOT / "config.yaml"), overrides={
        "llm": {"enabled": False}, "audio": {"timeout": 10, "max_retries": 0},
    })
    pipeline = ExtractionPipeline(config, output_dir=str(output))
    result = pipeline.run(str(folder / f'{scene["id"]}.mp4'))
    if result.get("error"):
        raise RuntimeError(result["error"])
    return score(result, scene)


def report(records):
    (OUT / "evaluation.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# IM 录屏评测", "",
          "用 FFprobe 核对编码规格，用逐帧标注核对可见消息和动作区间。对点播区间的解码音轨与 TTS 样本逐段计算相关系数，并测量点播区间外的 RMS（16 位 PCM，边缘各留 1024 样本给 AAC）。",
          "", "| 场景 | 画幅 | 秒 | 消息 | 语音 / 点开消息 / 播放事件 | 帧 | 最低语音相关系数 | 区间外 RMS |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        corr = row["min_audio_correlation"]
        md.append("| {id} | {width}×{height} | {seconds:.2f} | {messages} | {voice} / {played} / {playback_events} | {frames} | {corr} | {off_playback_rms:.4f} |".format(**row, corr=f"{corr:.5f}" if corr is not None else "—"))
    md += ["", "## 提取管线", "",
           "采用项目 OCR、VAD、ASR 和检测配置。评测关闭云端 LLM，ASR 请求使用 10 秒超时，每段发送一次。正文以去标点与空白后的完整消息子串计数。VAD 命中要求检测段和点播区间重叠超过 80 毫秒。ASR 相似度按有转写的完整播放事件计算，截断和续播使用时间对齐指标。明细里的界面泄漏与重复都是候选项。", "",
           "| 场景 | 正文命中 | VAD 命中 | VAD 多段 / 跨点播 | ASR 有文字 / 检测段 | ASR 相似度 | 视觉语音事件 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        if "pipeline" in row:
            result = row["pipeline"]
            score_value = result["asr_similarity"]
            similarity = f"{score_value:.3f}" if score_value is not None else "—"
            md.append(f'| {row["id"]} | {{text_hits}} / {{text_total}} | {{vad_playbacks_hit}} / {{vad_playbacks_total}} | {{vad_split_playbacks}} / {{vad_merged_segments}} | {{asr_text_segments}} / {{asr_segments}} | {similarity} | {{voice_events}} |'.format(**result))
        else:
            md.append(f'| {row["id"]} | {row.get("pipeline_error", "未运行")} | — | — | — | — | — |')
    completed = [r for r in records if "pipeline" in r]
    if completed:
        results = [r["pipeline"] for r in completed]
        hit = sum(r["text_hits"] for r in results)
        total = sum(r["text_total"] for r in results)
        vad_hit = sum(r["vad_playbacks_hit"] for r in results)
        vad_total = sum(r["vad_playbacks_total"] for r in results)
        outside = sum(r["vad_unmatched_segments"] for r in results)
        failures = [r["id"] for r in completed if "ASR" in (r["pipeline"]["audio_reason"] or "")]
        md += ["", f"累计正文命中 {hit}/{total}。VAD 覆盖 {vad_hit}/{vad_total} 次点播，另有 {outside} 段未对齐到任一点播。逐条漏检、负样本候选命中和播放时间对齐见 [evaluation.json](evaluation.json)。"]
        if failures:
            md += ["", "这些场景记录到 ASR 服务故障，具体错误见 JSON 的 audio_reason。",
                   "、".join(failures) + "。"]
        results_by_id = {r["id"]: r["pipeline"] for r in completed}
        md += ["", "### 典型场景", ""]
        tablet = results_by_id.get("tablet", {})
        sidebar = [label for label in tablet.get("possible_ui_leaks", []) if label in ("设计文件", "咖啡预订", "打印店")]
        if sidebar:
            md.append("- 横屏场景的提取正文出现侧栏会话名 " + "、".join(sidebar) + "。")
        mute = results_by_id.get("mute")
        if mute:
            md.append(f'- 静音场景保留 3 个未点播气泡，VAD 输出 {mute["asr_segments"]} 段。')
        queue = results_by_id.get("voice_queue")
        if queue:
            md.append(f'- 连播场景的 VAD 覆盖 {queue["vad_playbacks_hit"]}/{queue["vad_playbacks_total"]} 次点播，语音事件列表记录了 {queue["voice_events"]} 项。续播区间可按播放 ID 检查。')
    md += ["", "## 场景与负样本", ""]
    for row in records:
        scene = load(OUT / row["id"] / "scene.json")
        key = row["id"]
        names = {"card": "卡片", "decorative_ui": "装饰文字", "image": "图片", "sticker": "表情包",
                 "system": "系统行", "unplayed_voice": "未点播语音", "map": "地图预览",
                 "notification": "通知横幅", "menu": "长按菜单", "volume": "音量浮层",
                 "unsent_draft": "草稿与输入候选", "reply_quote": "回复引用"}
        negatives = "、".join(names.get(kind, kind) for kind in scene["negative_samples"])
        md.append(f'- **{scene["title"]}** {scene["purpose"]} 负样本包括 {negatives}。 '
                  f'[视频]({key}/{key}.mp4) · [场景]({key}/scene.json) · [消息真值]({key}/messages.md)')
    (OUT / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--extract", action="store_true")
    args.add_argument("--workers", type=int, default=1)
    options = args.parse_args()
    folders = sorted(path.parent for path in OUT.glob("*/scene.json"))
    assert len(folders) == 20
    def validate(folder):
        try:
            row = check(folder, load(folder / "scene.json"))
        except Exception:
            print(f"Media check failed for {folder.name}", flush=True)
            raise
        print(f"Media verified for {folder.name}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=max(2, options.workers)) as pool:
        records = list(pool.map(validate, folders))
    report(records)
    if options.extract:
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            pending = {pool.submit(extract, folder, load(folder / "scene.json")): row
                       for folder, row in zip(folders, records)}
            for job in as_completed(pending):
                row = pending[job]
                try:
                    row["pipeline"] = job.result()
                except Exception as error:
                    row["pipeline_error"] = repr(error)
                report(records)
                print(f'Extraction finished for {row["id"]}', flush=True)
