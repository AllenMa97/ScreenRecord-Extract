"""
场景时间线 / Semantic scene timeline
====================================

纯规则(不依赖 LLM/VLM)的页面切分与事件标注:
  1. 观测单元: 每张已OCR帧 = (时间, 是否聊天界面, 原始OCR文本)
  2. 切分: 聊天标志翻转 或 时间断档 → 新片段
  3. 打标: 非聊天片段按 OCR 关键词规则分类(账户信息/设置/转账账单/图片回单...)
  4. 输出: segments(起止/类型/标签/代表帧/代表文本) + highlights(非聊天页访问)

为什么用规则而不是 VLM:
  当前输入是受控的手机App录屏, 页面类型有限, 文案稳定。经典做法(关键词/
  版面特征/模板匹配)在这个约束下足够, 且确定、可解释、零调用成本; VLM 只在
  开放域页面识别时才有必要。
"""

from typing import Dict, Iterable, List

CHAT_LABEL = "聊天记录"

# 页面关键词规则: 命中关键词最多的规则作为页面标签(中文App界面常见文案)。
_PAGE_RULES = [
    ("账户信息", ("个人信息", "账户", "账号", "实名", "昵称", "头像",
                  "资料", "手机号")),
    ("设置", ("设置", "通用", "关于", "版本", "通知", "隐私", "字体", "存储")),
    ("转账/账单", ("转账", "账单", "明细", "余额", "收款", "付款", "交易", "红包")),
    ("图片/回单", ("回单", "凭证", "原图", "图片")),
    ("联系人/群聊", ("通讯录", "联系人", "新的朋友", "群聊", "标签", "公众号")),
    ("小程序", ("小程序", "扫一扫", "发现")),
    ("搜索", ("搜索", "取消")),
]


def classify_page(texts: Iterable[str], events: Iterable[str] = ()) -> str:
    """按关键词规则给非聊天页打标签; 无命中时用元素模型结果(银行卡/转账等),
    仍无则为"其他页面"。"""
    joined = " ".join(t or "" for t in texts)
    best_label, best_hits = "", 0
    for label, kws in _PAGE_RULES:
        hits = sum(1 for kw in kws if kw in joined)
        if hits > best_hits:
            best_label, best_hits = label, hits
    if best_label:
        return best_label
    for ev in events:
        if ev:
            return ev
    return "其他页面"


def _excerpt(texts: Iterable[str], max_items: int = 5,
             max_len: int = 60) -> List[str]:
    """去重后的代表文本(限条数/长度), 避免时间线膨胀。"""
    seen, out = set(), []
    for t in texts:
        t = (t or "").strip()
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        out.append(t[:max_len])
        if len(out) >= max_items:
            break
    return out


def build_timeline(observations: List[Dict], gap_seconds: float = 3.0,
                   min_segment_seconds: float = 0.4) -> Dict:
    """把逐帧观测压成页面片段与高光事件。

    参数:
        observations: [{"ts": float, "is_chat": bool,
                        "texts": [str], "fid": int}, ...]
        gap_seconds: 超过该时长的空档视为新片段
        min_segment_seconds: 短于此的非聊天片段不计入 highlights
    """
    obs = sorted((o for o in observations if o.get("ts") is not None),
                 key=lambda o: o["ts"])
    if not obs:
        return {"segments": [], "highlights": [], "summary": ""}

    # 1. 原始切分: 聊天标志翻转 或 时间断档
    raw: List[Dict] = []
    for o in obs:
        flag = bool(o.get("is_chat", True))
        if (raw and flag == raw[-1]["is_chat"]
                and o["ts"] - raw[-1]["last_ts"] <= gap_seconds):
            seg = raw[-1]
            seg["last_ts"] = o["ts"]
            seg["texts"].extend(o.get("texts") or [])
            seg["events"].extend(o.get("events") or [])
            seg["fids"].append(o.get("fid"))
        else:
            raw.append({"is_chat": flag, "start": o["ts"], "last_ts": o["ts"],
                        "texts": list(o.get("texts") or []),
                        "events": list(o.get("events") or []),
                        "fids": [o.get("fid")]})

    # 2. 丢弃过渡抖动碎片(短且无文本的片段, 如聊天判定翻转的1帧), 并入前段
    collapsed: List[Dict] = []
    for seg in raw:
        dur = seg["last_ts"] - seg["start"]
        if (collapsed and not seg["texts"]
                and dur < min_segment_seconds):
            prev = collapsed[-1]
            prev["last_ts"] = max(prev["last_ts"], seg["last_ts"])
            prev["fids"].extend(seg["fids"])
            prev["events"].extend(seg["events"])
            continue
        collapsed.append(seg)

    # 3. 打标 + 合并相邻同标签片段
    segments: List[Dict] = []
    for seg in collapsed:
        kind = "chat" if seg["is_chat"] else "app_page"
        if seg["is_chat"]:
            label = CHAT_LABEL
        else:
            # 页面段优先用具体元素标签(银行卡/转账/红包), 比关键词大类
            # "转账/账单"更准确; 无事件时再走关键词分类。
            evs: List[str] = []
            for ev in seg["events"]:
                if ev and ev not in evs:
                    evs.append(ev)
            label = evs[0] if evs else classify_page(seg["texts"])
        if (segments and segments[-1]["kind"] == kind
                and segments[-1]["label"] == label
                and seg["start"] - segments[-1]["end"] <= gap_seconds):
            prev = segments[-1]
            prev["end"] = seg["last_ts"]
            prev["texts"].extend(seg["texts"])
            prev["events"].extend(seg["events"])
            continue
        segments.append({
            "start": round(seg["start"], 2),
            "end": round(seg["last_ts"], 2),
            "kind": kind,
            "label": label,
            "frame_id": next((f for f in seg["fids"] if f), None),
            "texts": seg["texts"],
            "events": seg["events"],
        })

    # 4. 精简输出 + 高光事件(非聊天页面访问)
    out_segments: List[Dict] = []
    highlights: List[Dict] = []
    for s in segments:
        duration = max(0.0, s["end"] - s["start"])
        events: List[str] = []
        for ev in s["events"]:
            if ev and ev not in events:
                events.append(ev)
        out_segments.append({
            "start": s["start"], "end": s["end"], "kind": s["kind"],
            "label": s["label"], "frame_id": s["frame_id"],
            "texts": _excerpt(s["texts"]),
            "events": events,
        })
        if s["kind"] == "app_page" and (
                duration >= min_segment_seconds
                or len(_excerpt(s["texts"])) >= 2):
            highlights.append({
                "start": s["start"], "end": s["end"],
                "label": s["label"], "frame_id": s["frame_id"],
            })
        # 元素模型高光(银行卡/转账/红包/APK/链接): 即使出现在聊天段内也记一条;
        # 相邻同标签事件合并为一个时间区间, 避免逐帧刷屏。
        for ev in events:
            if (highlights and highlights[-1]["label"] == ev
                    and s["start"] - highlights[-1]["end"] <= gap_seconds):
                highlights[-1]["end"] = s["end"]
                continue
            highlights.append({
                "start": s["start"], "end": s["end"],
                "label": ev, "frame_id": s["frame_id"],
            })

    labels: List[str] = []
    for s in out_segments:
        if not labels or labels[-1] != s["label"]:
            labels.append(s["label"])
    summary = " → ".join(labels)
    return {"segments": out_segments, "highlights": highlights,
            "summary": summary}
