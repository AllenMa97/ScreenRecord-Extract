"""Build and verify the synthetic IM suite using Pillow, Edge TTS, FFmpeg and FFprobe."""
import argparse
import asyncio
import functools
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import re
import random
import subprocess

import av
import edge_tts
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "synthetic/im_suite"
FPS = 30
RATE = 48000
KINDS = {"+": "voice", "!": "voice", "@": "image", "*": "sticker", "#": "card", ">": "reply"}
PALETTES = {
    "dark": ("#161818", "#292c2b", "#28624c", "#fbfbfb"),
    "group": ("#eeeeea", "#ffffff", "#c6ed94", "#152214"),
    "sms": ("#fffdf7", "#fffdf7", "#fffdf7", "#28251c"),
    "blue": ("#ffffff", "#e9e9ed", "#1765dc", "#ffffff"),
    "inline": ("#dceadf", "#ffffff", "#dcf8cc", "#183629"),
    "red": ("#fff2f3", "#ffffff", "#c3193d", "#ffffff"),
    "photo": ("#463f36", "#fffaec", "#eae1be", "#2f2717"),
    "night": ("#151625", "#282a45", "#473982", "#ffffff"),
    "thread": ("#252730", "#252730", "#252730", "#f5f4ff"),
    "tablet": ("#f2f0fb", "#ffffff", "#dfd7ff", "#342759"),
    "find_address": ("#ece7f7", "#fffdfa", "#d6c5f1", "#2d2040"),
    "interrupted": ("#fffaf7", "#f0e6e3", "#ac4f3a", "#ffffff"),
    "draft": ("#e9f6ef", "#ffffff", "#8cddc2", "#103a32"),
    "jump_unread": ("#162337", "#253b54", "#31599e", "#ffffff"),
    "replies": ("#231d2e", "#231d2e", "#231d2e", "#f8f0ff"),
    "voice_queue": ("#42372c", "#fff8ec", "#efd4a3", "#44300d"),
    "mute": ("#fbf9ec", "#fbf9ec", "#fbf9ec", "#28271b"),
    "late_arrival": ("#17242a", "#2b393f", "#385d60", "#ffffff"),
    "english": ("#f8e7de", "#fffaf6", "#f4baa8", "#361c1c"),
    "long_listen": ("#241e17", "#3a3027", "#654424", "#fff7dd"),
}
PHOTO_SOURCES = {
    "photo": ("Daderot", "https://commons.wikimedia.org/wiki/File:Street_scene_-_Kuanzhai_Alleys_-_Chengdu,_China_-_DSC05311.jpg"),
    "voice_queue": ("Gary Todd", "https://commons.wikimedia.org/wiki/File:Street_Scene_Near_Shengjin_Ta_(31443298942).jpg"),
}


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare():
    scenes = []
    source = Path(__file__)
    definitions = [
        row for name in ("im_dialogues.json", "im_dialogues_extra.json")
        for row in json.loads(source.with_name(name).read_text(encoding="utf-8"))
    ]
    for key, title, purpose, style, dialogue, *script in definitions:
        folder = OUT / key
        folder.mkdir(parents=True, exist_ok=True)
        english = key in ("blue", "english")
        people = dict(zip("abcs", ("Me", "Jamie", "Casey", "System") if english else
                          ("小林", "小梅", "阿榆", "系统")))
        dimensions = dict(zip(("mode", "bubble", "avatar", "timestamp", "composer", "background"), style.split()))
        w, h = (960, 432) if key == "tablet" else (432, 960)
        dimensions.update(width=w, height=h, language="en" if english else "zh-en" if key == "night" else "zh",
                          nickname="above" if dimensions["avatar"] == "multi" else "none",
                          palette=dict(zip(("background","incoming","outgoing","outgoing_text"), PALETTES[key])))
        messages = []
        for index, item in enumerate(dialogue, 1):
            sender, body = item.split(":", 1)
            prefix = body[0]
            kind = "system" if sender == "s" else KINDS.get(prefix, "text")
            content = body[1:] if prefix in KINDS else body
            spoken = content if kind == "voice" else None
            reply = content.split("\n", 1) if kind == "reply" else None
            screen = {
                "voice": None, "image": "", "sticker": "",
                "card": content + ("\nShared note" if english else "\n查看详情"),
            }.get(kind, content)
            voice = None
            if spoken:
                voice = (("en-US-GuyNeural" if sender == "a" else "en-US-JennyNeural") if english else
                         ("zh-CN-YunxiNeural" if sender == "a" else "zh-CN-XiaoxiaoNeural"))
            played = prefix == "+"
            assert content or kind in ("image", "sticker")
            messages.append(dict(id=f"m{index:02d}", sender=people[sender], role=sender,
                                 type=kind, screen_text=screen, spoken_text=spoken, tts_voice=voice,
                                 played=played, negative_sample=kind not in ("text", "reply") and not played,
                                 tts_file=None))
            if reply:
                messages[-1].update(reply_quote=reply[0], reply_body=reply[1])
        scene = dict(id=key, title=title, purpose=purpose, style=dimensions, messages=messages,
                     script=script[0] if script else None,
                     initially_visible_count=script[1] if len(script) > 1 else len(messages))
        assert 10 <= len(messages) <= 35
        assert 3 <= sum(m["type"] == "voice" for m in messages) <= 25, key
        dump(folder / "dialogue.json", scene)
        scenes.append(scene)
    return scenes


async def synthesize(message, gate):
    if not message["tts_voice"]:
        return
    phrase, voice = message["spoken_text"], message["tts_voice"]
    key = hashlib.sha256(f"{voice}\n{phrase}".encode()).hexdigest()[:20]
    path = OUT / "tts_cache" / (key + ".mp3")
    if not path.exists() or path.stat().st_size == 0:
        temporary = path.with_suffix(".part")
        async with gate:
            for attempt in range(7):
                try:
                    await edge_tts.Communicate(phrase, voice, connect_timeout=8).save(str(temporary))
                    temporary.replace(path)
                    break
                except Exception:
                    temporary.unlink(missing_ok=True)
                    if attempt == 6:
                        raise
                    await asyncio.sleep(min(6, 2 ** attempt))
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                   "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"])
    assert len(pcm) > 0
    seconds = len(pcm) / (2 * RATE)
    message.update(audio_samples=len(pcm) // 2, duration_s=seconds, screen_text=f"{math.ceil(seconds)}″",
                   tts_file=f"tts_cache/{path.name}", pcm=pcm)


async def tts(scenes):
    (OUT / "tts_cache").mkdir(exist_ok=True)
    gate = asyncio.Semaphore(5)
    jobs = {m["tts_voice"] + "\n" + m["spoken_text"]: m
            for scene in scenes for m in scene["messages"] if m["tts_voice"]}
    completed = await asyncio.gather(*(synthesize(m, gate) for m in jobs.values()), return_exceptions=True)
    for error in completed:
        if isinstance(error, Exception):
            raise error
    for scene in scenes:
        for m in scene["messages"]:
            if m["tts_voice"]:
                sample = jobs[m["tts_voice"] + "\n" + m["spoken_text"]]
                m.update({k: sample[k] for k in ("audio_samples", "duration_s", "screen_text", "tts_file", "pcm")})


@functools.lru_cache
def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def photo_background(key, width, height):
    source = OUT / "assets" / f"{key}.jpg"
    base = ImageOps.fit(Image.open(source).convert("RGB"), (width, height))
    rng = random.Random(key)
    pixels = bytes(min(255,max(0,round(rng.gauss(128,65)))) for _ in range(width*height))
    noise = Image.frombytes("L", base.size, pixels).convert("RGB")
    return Image.blend(base, noise, .27), source


def draw_wallpaper(base, kind):
    w, h = base.size
    brush = ImageDraw.Draw(base)
    if kind == "graph_paper":
        for x in range(0, w, 29):
            brush.line((x, 0, x, h), fill="#c5dbcf")
        for y in range(0, h, 29):
            brush.line((0, y, w, y), fill="#c5dbcf")
    elif kind == "botanical":
        for i in range(7):
            y = 60 + i * 140
            x = 32 if i % 2 == 0 else w - 34
            brush.line((x, y + 130, x + 12, y), fill="#c195a4", width=3)
            for j in range(4):
                brush.ellipse((x - 20, y + 31*j, x + 9, y + 31*j + 16), fill="#e4b9c5")
                brush.ellipse((x + 10, y + 31*j - 12, x + 36, y + 31*j + 4), fill="#e4b9c5")
    elif kind == "contours":
        for step in range(0, 260, 17):
            brush.ellipse((-178-step, 200-step, 190+step, 685+step), outline="#bfacd9", width=2)
        for step in range(0, 130, 17):
            brush.ellipse((282-step, -70-step, 620+step, 248+step), outline="#bfacd9", width=2)
    elif kind == "stadium":
        for y in range(0, h, 120):
            brush.rectangle((0, y, w, y + 60), fill="#203149")
        brush.line((w//2, 0, w//2, h), fill="#425b75", width=2)
        brush.ellipse((w//2-90, h//2-90, w//2+90,h//2+90), outline="#425b75", width=2)
    elif kind == "rain":
        rng = random.Random(kind)
        for _ in range(170):
            x, y = rng.randrange(w), rng.randrange(h)
            length = rng.randrange(12, 30)
            brush.line((x, y, x-7, y+length), fill="#d6b8b2", width=2)
    elif kind == "light_beams":
        brush.polygon([(0,20),(92,0),(w,h-180),(w,h-30)], fill="#29294b")
        brush.polygon([(120,0),(200,0),(w,482),(w,610)], fill="#39314f")
        brush.polygon([(0,390),(0,530),(255,h),(176,h)], fill="#202940")


def wrap(text, limit, size):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for token in re.findall(r"[A-Za-z0-9]+|.", paragraph):
            if line and font(size).getlength(line + token) > limit:
                lines.append(line.rstrip())
                line = ""
            line += token if line else token.lstrip()
        lines.append(line.rstrip())
    return lines


def render(scene):
    key, style, messages = scene["id"], scene["style"], scene["messages"]
    folder = OUT / key
    w, h = style["width"], style["height"]
    pane = 245 if key == "tablet" else 0
    top = 104
    mode, shape, avatar, stamp, composer, background = (
        style[k] for k in ("mode", "bubble", "avatar", "timestamp", "composer", "background"))
    bg, incoming, outgoing, outgoing_ink = PALETTES[key]
    dark = mode == "dark"
    chrome = "#22232b" if dark else "#fafafa"
    ink = "#f2f1f4" if dark else "#202128"
    muted = "#bbc0cd" if dark else "#555c6b"
    normal_bottom = h if composer == "none" else h - 62
    base = Image.new("RGB", (w, h), bg)
    if background in ("photo", "photo_haze", "photo_night"):
        photo_key = {"photo_haze": "photo", "photo_night": "voice_queue"}.get(background, key)
        if background == "photo":
            base, source_photo = photo_background(photo_key, w, h)
        else:
            source_photo = OUT / "assets" / f"{photo_key}.jpg"
            with Image.open(source_photo) as photo:
                base = ImageOps.fit(photo.convert("RGB"), (w, h), centering=(.67, .37))
            if background == "photo_haze":
                base = Image.blend(base.filter(ImageFilter.GaussianBlur(4)), Image.new("RGB", base.size, "#e0ebf6"), .48)
            else:
                base = Image.blend(base.filter(ImageFilter.GaussianBlur(1)), Image.new("RGB", base.size, "#152633"), .68)
        author, url = PHOTO_SOURCES[photo_key]
        scene["wallpaper_source"] = dict(file=f"assets/{source_photo.name}", author=author,
                                         url=url, license="CC0-1.0", treatment=background)
    if background == "pattern":
        pattern = ImageDraw.Draw(base)
        for x in range(14, w, 37):
            for y in range(116 + x % 19, h, 39):
                pattern.arc((x, y, x + 16, y + 12), 25, 300,
                            fill="#444665" if dark else "#adc8b6", width=2)
    else:
        draw_wallpaper(base, background)
    art = Image.new("RGB", (260, 104), "#afdaeb")
    draw_art = ImageDraw.Draw(art)
    draw_art.ellipse((170, 9, 203, 42), fill="#fff2a6")
    draw_art.polygon([(0, 103), (72, 28), (120, 85), (178, 41), (259, 97), (259, 104)],
                     fill="#476e82")
    draw_art.polygon([(0, 104), (67, 66), (150, 103), (216, 70), (260, 90), (260, 104)],
                     fill="#688957")
    if background == "photo":
        art = ImageOps.fit(Image.open(source_photo).convert("RGB"), art.size)
    if key == "mute":
        d = ImageDraw.Draw(art)
        d.rectangle((0, 0, 260, 104), fill="#bfb0a1")
        d.polygon([(0,65), (260,43), (260,104), (0,104)], fill="#777067")
        d.polygon([(164,30), (233,36), (242,77), (169,86)], fill="#ad865a")
        d.polygon([(30,74), (43,34), (65,26), (93,43), (108,82), (51,91)], fill="#514d4e")
        d.line((42,47, 91,54), fill="#a7a3a3", width=4)
    if key in ("interrupted", "long_listen"):
        d = ImageDraw.Draw(art)
        d.rectangle((0,0,260,104), fill="#d6c8b4")
        d.polygon([(0,70),(260,37),(260,105),(0,105)], fill="#8c7762")
        d.rounded_rectangle((72,13,180,88), 10, fill="#a1a5a7")
        d.ellipse((88,25,163,75), outline="#586366", width=4)
        d.rectangle((178,29,203,58), fill="#625748")
    if key == "english":
        d = ImageDraw.Draw(art)
        d.rectangle((0,0,260,104), fill="#cfc0b1")
        d.line((26,83,208,16), fill="#4d535a", width=5)
        d.polygon([(51,62),(169,9),(220,13),(190,49),(63,78)], fill="#314941")
        for x in range(70, 202, 21):
            d.line((x, max(15, 90-x*.4), x+12, max(23, 107-x*.4)), fill="#e7cdac", width=4)
    layout = []
    cursor = 12
    for i, m in enumerate(messages):
        own = m["role"] == "a"
        kind = m["type"]
        time = f"09:{12+i//3:02d}"
        m["timestamp"] = time if stamp == "inline" or (stamp == "group" and i % 4 == 0) else None
        if stamp == "group" and i % 4 == 0:
            layout.append(("timestamp", cursor, 24, time, None))
            cursor += 29
        if kind == "system":
            layout.append(("system", cursor, 25, m["screen_text"], m))
            cursor += 34
            continue
        nick = style["nickname"] == "above"
        if nick:
            cursor += 22
        lines = wrap(m["screen_text"], 255 if shape != "flat" else w - pane - 100, 19)
        width = max(70, math.ceil(max(font(19).getlength(line) for line in lines)) + 28)
        height = len(lines) * 26 + 16
        if kind in ("image", "sticker", "voice", "card", "reply"):
            width, height = {"image": (260, 104), "sticker": (86, 67), "voice": (150, 46),
                             "card": (242, 78), "reply": (288, 79)}[kind]
        if kind == "voice" and scene["script"] and shape != "flat":
            width += min(110, round(m["duration_s"] * 5))
        if shape == "flat":
            width = w - pane - 86
        if stamp == "inline":
            height += 17
        pos = pane + (65 if avatar != "none" else 17)
        if own and shape != "flat":
            pos = w - width - (65 if avatar != "none" else 17)
        layout.append(("message", cursor, height, (pos, width, lines, own, nick), m))
        cursor += height + (11 if key == "group" else 15)
    by_id = {m["id"]: (y, ht) for _, y, ht, _, m in layout if m}
    message_by_id = {m["id"]: m for m in messages}
    actions = []
    audio = []
    tick = 0
    offset = 0
    draft = None
    count_visible = scene["initially_visible_count"]
    unread = 0

    def action(kind, seconds, target=None, scroll=None, overlay=None, focus=None):
        nonlocal tick, offset
        end = offset if scroll is None else scroll
        count = round(seconds * FPS)
        actions.append(dict(action=kind, start_frame=tick, end_frame_exclusive=tick + count,
                            from_offset=offset, to_offset=end, message_id=target, keyboard=draft is not None,
                            draft=draft, overlay=overlay, focus_message_id=focus,
                            message_count=count_visible, unread_count=unread))
        offset = end
        tick += count

    def target_offset(target):
        y, ht = by_id[messages[count_visible-1]["id"]]
        viewport = normal_bottom - top - (242 if draft is not None else 0)
        limit = max(0, y + ht + 16 - viewport)
        if target == "end":
            return limit
        if target == "top":
            return 0
        return min(limit, max(0, by_id[target][0] - round(viewport * .26)))

    def bring_into_view(target):
        y, ht = by_id[target]
        viewport = normal_bottom - top - (242 if draft is not None else 0)
        if y < offset + 12 or y + ht > offset + viewport - 12:
            dst = target_offset(target)
            if dst != offset:
                action("scroll", .56, scroll=dst)
                action("hold", .28)

    def play(target, clip_seconds=None, source_start=0, speed=1):
        m = message_by_id[target]
        assert m["played"] and int(target[1:]) <= count_visible, target
        bring_into_view(target)
        source_sample = round(source_start * RATE)
        available = m["audio_samples"] - source_sample
        take = min(available, round(clip_seconds * RATE * speed)) if clip_seconds is not None else available
        assert take > 0, target
        clip = m["pcm"][2*source_sample:2*(source_sample+take)]
        if speed != 1:
            clip = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-",
                 "-af", f"atempo={speed}", "-f", "s16le", "-"], input=clip)
        start_sample = tick * (RATE // FPS)
        event = dict(id=f"p{len(audio)+1:02d}", message_id=target, start_s=tick/FPS,
                     end_s=(start_sample+len(clip)//2)/RATE, start_sample=start_sample,
                     audio_samples=len(clip)//2, source_start_sample=source_sample,
                     source_end_sample=source_sample+take, speed=speed,
                     interrupted=source_sample+take < m["audio_samples"])
        audio.append((event, clip))
        if "playbacks" not in m:
            m.update(play_start_frame=tick, play_start_s=event["start_s"], play_end_s=event["end_s"], playbacks=[])
        m["playbacks"].append(event)
        action("tap_play" if not source_sample else "resume_play", math.ceil(len(clip)/(2*RATE)*FPS)/FPS, target)
        actions[-1]["playback_id"] = event["id"]

    if scene["script"]:
        for op, *args in scene["script"]:
            if op == "start":
                offset = target_offset(args[0])
            elif op == "jump":
                target, seconds = args
                dst = target_offset(target)
                unread = 0 if target == "end" else unread
                action("jump_to_latest" if target == "end" and abs(offset-dst) > 240 else "swipe",
                       seconds, scroll=dst)
            elif op == "play":
                play(*args)
            elif op == "overlay":
                kind, seconds, *targets = args
                if targets:
                    bring_into_view(targets[0])
                action("show_" + kind, seconds, overlay=kind, focus=targets[0] if targets else None)
                action("dismiss_" + kind, .35)
            elif op == "draft":
                value, seconds = args
                draft = value or None
                action("edit_draft" if value else "dismiss_keyboard", seconds)
            elif op == "arrive":
                new_count = args[0]
                assert count_visible < new_count <= len(messages)
                unread += new_count - count_visible
                count_visible = new_count
                action("new_messages", .8)
            elif op == "send":
                new_message = messages[count_visible]
                assert new_message["role"] == "a" and new_message["screen_text"] == draft
                count_visible += 1
                draft = ""
                action("send_message", .7, scroll=target_offset("end"), focus=new_message["id"])
            else:
                assert op == "hold", op
                action("hold", args[0])
        if tick < 25 * FPS:
            action("hold", 25.6 - tick/FPS)
    else:
        action("hold", 2.4)
        for m in messages:
            if m["played"]:
                action("hold", .85)
                play(m["id"])
        action("scroll", 1.1, scroll=target_offset("end"))
        action("hold", 2)
        if composer == "keyboard":
            draft = ""
            action("keyboard_open", 2.5)
            draft = None
            action("keyboard_close", .7)
        if offset:
            action("scroll_back", 1.2, scroll=0)
        action("hold", max(3, 27 - tick / FPS))
    assert all(m["played"] == bool(m.get("playbacks")) for m in messages), key
    scene.update(actions=actions, fps=FPS, sample_rate=RATE, audio_channels=1, frame_count=tick)
    scene["playback_events"] = [event for event, _ in audio]
    scene["negative_samples"] = sorted({m["type"] if m["type"] != "voice" else "unplayed_voice"
                                        for m in messages if m["negative_sample"]} | {"decorative_ui"})
    scene["negative_samples"] += sorted({a["overlay"] for a in actions if a["overlay"]})
    if any(a["draft"] for a in actions):
        scene["negative_samples"].append("unsent_draft")
    if any(m["type"] == "reply" for m in messages):
        scene["negative_samples"].append("reply_quote")
    public_messages = [{k: v for k, v in m.items() if k != "pcm"} for m in messages]
    dump(folder / "scene.json", dict(scene, messages=public_messages))
    dump(folder / "messages.json", public_messages)
    rows = [f'# {scene["title"]}', "", scene["purpose"], "",
            "界面规格与动作见 scene.json。语音秒数向上取整，实际时长见下表。",
            "负样本包括 " + "、".join(scene["negative_samples"]) + "。", "",
            "| ID | 发送者 | 类型 | 屏上文本 | 朗读文本 | 音频秒数 | 点播秒 | 负样本 |",
            "|---|---|---|---|---|---:|---:|---|"]
    for m in messages:
        cells = [m["id"], m["sender"], m["type"], m["screen_text"], m["spoken_text"],
                 round(m.get("duration_s", 0), 3) or "",
                 " / ".join(f'{e["start_s"]:.2f}–{e["end_s"]:.2f}' for e in m.get("playbacks", [])),
                 "是" if m["negative_sample"] else "否"]
        rows.append("| " + " | ".join(str(v if v is not None else "").replace("\n", "<br>") for v in cells) + " |")
    (folder / "messages.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    event_by_id = {event["id"]: event for event, _ in audio}

    def draw_frame(scroll, playing, tapped, keyboard, draft_text, overlay, focus, shown_count, unread_count, event_id):
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        labels = []

        def label(x, y, value, size, color, role, m=None, center=False):
            if center:
                x -= font(size).getlength(value) / 2
            d.text((x, y), value, font=font(size), fill=color, anchor="lt")
            bbox = d.textbbox((x, y), value, font=font(size), anchor="lt")
            labels.append(dict(text=value, bbox=list(map(round, bbox)), role=role,
                               message_id=m["id"] if m else None,
                               negative_sample=(m["negative_sample"] if role == "voice_duration"
                                                else role != "text")))

        visible = []
        bottom = normal_bottom - (242 if keyboard else 0)
        for typ, doc_y, ht, content, m in layout:
            if m and int(m["id"][1:]) > shown_count:
                continue
            y = top + doc_y - scroll
            if y + ht <= top or y - 22 >= bottom:
                continue
            if typ != "message":
                color = chrome if dark or background == "photo" else "#e2e2e9"
                cx = (pane + w) / 2
                half = font(13).getlength(content) / 2 + 9
                d.rounded_rectangle((cx-half, y, cx+half, y+21), 7, fill=color)
                label(cx, y+3, content, 13, muted, typ, m, center=True)
                box = (cx-half, y, cx+half, y+21)
            else:
                x, width, lines, own, nick = content
                color = outgoing if own else incoming
                fg = outgoing_ink if own else ink if dark else "#202128"
                kind = m["type"]
                if shape == "flat":
                    d.line((x, y+ht, x+width, y+ht), fill=muted, width=1)
                elif kind != "sticker":
                    radius = {"square": 2, "round": 20, "tail": 15}[shape]
                    d.rounded_rectangle((x, y, x+width, y+ht), radius, fill=color)
                    if shape == "tail":
                        side, step = (x+width, 1) if own else (x, -1)
                        d.polygon([(side-3*step, y+ht-14), (side+8*step, y+ht-2),
                                   (side-5*step, y+ht-4)], fill=color)
                if avatar != "none" and (nick or not own or avatar == "square"):
                    ax = x+width+10 if own and shape != "flat" else pane+14
                    tint = {"a":"#6683ac", "b":"#ab607c", "c":"#5d8d65"}[m["role"]]
                    d.rounded_rectangle((ax, y, ax+34, y+34), 17 if avatar in ("circle", "multi") else 4, fill=tint)
                    d.ellipse((ax+12, y+6, ax+22, y+16), fill="#fff3dc")
                    d.rounded_rectangle((ax+7, y+18, ax+27, y+28), 5, fill="#fff3dc")
                if nick:
                    label(x+2, y-19, m["sender"], 14, muted, "nickname", m)
                if kind == "voice":
                    if playing == m["id"]:
                        d.rectangle((x+14, y+15, x+18, y+30), fill=fg)
                        d.rectangle((x+22, y+15, x+26, y+30), fill=fg)
                    else:
                        d.polygon([(x+14,y+14), (x+14,y+31), (x+28,y+22)], fill=fg)
                    for j, length in enumerate([5, 10, 15, 9, 18, 13, 8, 14, 6]):
                        bx = x + 38 + j * 5
                        d.line((bx, y+22-length/2, bx, y+22+length/2), fill=fg, width=2)
                    label(x+96, y+13, lines[0], 17, fg, "voice_duration", m)
                    if playing == m["id"] and event_by_id[event_id]["speed"] != 1:
                        label(x+132,y+15,f'{event_by_id[event_id]["speed"]:g}×',13,fg,"playback_speed",m)
                    if tapped == m["id"]:
                        d.ellipse((x+5,y+7,x+36,y+38), outline=fg, width=2)
                elif kind == "image":
                    frame.paste(art, (x, y))
                elif kind == "sticker":
                    d.ellipse((x+10,y+5,x+69,y+64), fill="#ffd35b")
                    d.ellipse((x+25,y+21,x+31,y+29), fill="#442f22")
                    d.ellipse((x+47,y+21,x+53,y+29), fill="#442f22")
                    d.arc((x+25,y+28,x+54,y+51), 10, 170, fill="#442f22", width=3)
                elif kind == "reply":
                    d.rounded_rectangle((x+8,y+4,x+width-8,y+37),6,fill="#464056")
                    d.line((x+9,y+6,x+9,y+33),fill="#b7a2e0",width=3)
                    label(x+16,y+11,m["reply_quote"],14,"#fff4ff","reply_quote",m)
                    label(x+13,y+44,m["reply_body"],19,fg,"text",m)
                else:
                    for index, line in enumerate(lines):
                        label(x+13, y+9+index*26, line, 19, fg, kind, m)
                if stamp == "inline":
                    mark = m["timestamp"]
                    right = x + width - 8
                    label(right-font(12).getlength(mark)-(18 if own else 0), y+ht-16,
                          mark, 12, fg, "timestamp", m)
                    if own:
                        for step in (0, 5):
                            bx = right - 15 + step
                            d.line((bx,y+ht-9,bx+3,y+ht-6,bx+9,y+ht-13), fill=fg, width=1)
                box = (x, y, x+width, y+ht)
            x1, y1, x2, y2 = box
            if m and y2 > top and y1 < bottom:
                visible.append(dict(id=m["id"], type=m["type"], bbox=[round(x1), max(top, y1), round(x2), min(bottom, y2)],
                                    clipped=y1 < top or y2 > bottom, negative_sample=m["negative_sample"]))
        chat_labels = []
        for row in labels:
            x1, y1, x2, y2 = row["bbox"]
            if y2 > top and y1 < bottom:
                row["bbox"] = [x1, max(top, y1), x2, min(bottom, y2)]
                row["clipped"] = y1 < top or y2 > bottom
                chat_labels.append(row)
        labels = chat_labels
        d.rectangle((0, 0, w, top-1), fill=chrome)
        label(19, 11, "9:41", 15, ink, "status")
        label(w-82, 11, "5G   87%", 14, ink, "status")
        label(pane+17, 50, "‹", 30, ink, "navigation")
        label((pane+w)/2, 51, scene["title"], 22, ink, "title", center=True)
        if stamp == "header":
            label((pane+w)/2, 79, "09:12", 13, muted, "timestamp", center=True)
        if pane:
            d.rectangle((0, 36, pane-1, h), fill="#e8e3f4")
            for i, title in enumerate(["会话", "展览筹备组", "设计文件", "咖啡预订", "打印店"]):
                if i == 1:
                    d.rounded_rectangle((9, 90, pane-10, 140), 12, fill="#d2c5ef")
                label(26, 52+i*51, title, 20, "#362650", "sidebar")
        if composer != "none":
            d.rectangle((pane, bottom, w, h), fill=chrome)
            d.rounded_rectangle((pane+48,bottom+10,w-50,bottom+49), 18,
                                fill="#373848" if dark else "#e8e8ed")
            label(pane+16,bottom+14,"＋",22,ink,"composer")
            placeholder = "Message" if style["language"] == "en" else "输入消息"
            label(pane+62,bottom+20,draft_text or placeholder,15,
                  ink if draft_text else muted,"draft" if draft_text else "composer")
            label(w-42,bottom+17,"↑",23,ink,"composer")
            if keyboard:
                d.rectangle((pane, bottom+62, w, h), fill="#c6c9d3")
                label(pane+20,bottom+72,"收到     好的     稍等     在路上",18,"#282b36","keyboard")
                for i, chars in enumerate(("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM")):
                    for j, char in enumerate(chars):
                        x = 8 + (10-len(chars))*20 + j*42
                        y = bottom+106+i*45
                        d.rounded_rectangle((x,y,x+37,y+37), 5, fill="#fff")
                        label(x+18,y+9,char,16,"#282b36","keyboard",center=True)
                label(w//2,bottom+252,"空格",16,"#282b36","keyboard",center=True)
        if unread_count:
            d.rounded_rectangle((w-142,bottom-51,w-18,bottom-13), 19, fill=chrome)
            label(w-80,bottom-41,f"↓ {unread_count} 条新消息",14,ink,"unread_badge",center=True)
        if overlay:
            if overlay in ("image", "map"):
                d.rectangle((0,0,w,h), fill="#131619")
                labels.clear()
                visible.clear()
                label(20,25,"‹",32,"#f4f5fa","viewer")
                title = "图片预览" if overlay == "image" else "位置预览"
                label(w/2,34,title,18,"#f4f5fa","viewer",center=True)
                if overlay == "image":
                    preview = ImageOps.contain(art, (w-28,h-140))
                    frame.paste(preview, ((w-preview.width)//2,(h-preview.height)//2))
                    label(w/2,h-54,"1 / 1",16,"#f4f5fa","viewer",center=True)
                else:
                    coordinates = (20,165,w-20,h-172)
                    d.rounded_rectangle(coordinates,12,fill="#dbe4cf")
                    for index in range(5):
                        y = 215 + index*103
                        d.line((22,y,w-22,y+60),fill="#f9f6ed",width=11)
                        x = 45 + index*79
                        d.line((x,166,x+30,h-172),fill="#f9f6ed",width=9)
                    d.ellipse((w/2-13,h/2-18,w/2+13,h/2+8),fill="#c13046")
                    label(w/2,h-121,message_by_id[focus]["screen_text"].split("\n")[0],
                          18,"#fafafa","preview_title",center=True)
            else:
                if overlay == "notification":
                    rect = (12,7,w-12,103)
                    items = [(27,20,"日程提醒"),(27,57,"15 分钟后 · 缴费提醒")]
                elif overlay == "volume":
                    rect = (w-57,196,w-18,390)
                    items = [(w-47,357,"♪")]
                else:
                    y = max(120,min(bottom-200,top+by_id[focus][0]-scroll+36))
                    rect = (33,y,158,y+147)
                    items = [(49,y+14,"转发"),(49,y+58,"收藏"),(49,y+103,"多选")]
                x1,y1,x2,y2 = rect
                labels = [r for r in labels if not (x1 < r["bbox"][2] and x2 > r["bbox"][0]
                                                     and y1 < r["bbox"][3] and y2 > r["bbox"][1])]
                visible = [r for r in visible if not (x1 <= r["bbox"][0] and x2 >= r["bbox"][2]
                                                       and y1 <= r["bbox"][1] and y2 >= r["bbox"][3])]
                d.rounded_rectangle(rect, 13, fill="#343742")
                if overlay == "volume":
                    d.rounded_rectangle((x1+11,y1+70,x2-11,y2-43),7,fill="#bdc9df")
                for x,y,value in items:
                    label(x,y,value,17,"#ffffff",overlay)
        return frame, labels, visible, bottom

    pcm = bytearray(tick * (RATE // FPS) * 2)
    for event, clip in audio:
        start = 2 * event["start_sample"]
        pcm[start:start+len(clip)] = clip
    audio_path = folder / "_track.pcm"
    audio_path.write_bytes(pcm)
    mp4 = folder / f"{key}.mp4"
    pending = folder / "_pending.mp4"
    picture_path = folder / "_video.mp4"
    previous = None
    with av.open(str(picture_path), "w") as output, (folder / "frames.jsonl").open("w", encoding="utf-8") as handle:
        stream = output.add_stream("libx264", rate=FPS, options={"preset":"ultrafast","crf":"17"})
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.codec_context.thread_count = 2
        for act in actions:
            start, end = act["start_frame"], act["end_frame_exclusive"]
            for idx in range(start, end):
                frac = (idx-start+1)/(end-start)
                ease = frac*frac*(3-2*frac)
                scroll = round(act["from_offset"] + (act["to_offset"]-act["from_offset"])*ease)
                state = (scroll, act["message_id"], act["message_id"] if idx-start < 8 else None, act["keyboard"],
                         act["draft"], act["overlay"], act["focus_message_id"],
                         act["message_count"], act["unread_count"], act.get("playback_id"))
                if state != previous:
                    picture, lines, visible, bottom = draw_frame(*state)
                    frame = av.VideoFrame.from_image(picture).reformat(format="yuv420p")
                    frame.time_base = Fraction(1,FPS)
                    previous = state
                frame.pts = idx
                for packet in stream.encode(frame):
                    output.mux(packet)
                record = dict(frame_idx=idx, timestamp_s=round(idx/FPS, 6), action=act["action"],
                              scroll_offset=scroll, keyboard=act["keyboard"], playing_message_id=act["message_id"],
                              playback_id=act.get("playback_id"), overlay=act["overlay"],
                              unread_count=act["unread_count"], message_count=act["message_count"],
                              chat_roi=None if act["overlay"] in ("image","map") else [pane, top, w, bottom],
                              lines=lines, visible_messages=visible)
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        for packet in stream.encode():
            output.mux(packet)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(picture_path),
                    "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", str(audio_path),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                    str(pending)], check=True)
    pending.replace(mp4)
    audio_path.unlink()
    picture_path.unlink()
    print(f"{key}: {tick} frames, {len(audio)} played", flush=True)
    return mp4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--tts-only", action="store_true")
    options = parser.parse_args()
    scenes = prepare()
    if options.ids:
        assert set(options.ids) <= {s["id"] for s in scenes}
        scenes = [s for s in scenes if s["id"] in options.ids]
    asyncio.run(tts(scenes))
    if not options.tts_only:
        for scene in scenes:
            render(scene)
