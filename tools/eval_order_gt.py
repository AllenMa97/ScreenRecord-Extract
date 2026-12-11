# -*- coding: utf-8 -*-
"""内容 / 次序 / 语音配对 诊断评测 / Content, order & voice-pairing diagnostics.

为什么 / Why:
    tools/eval_voice_gt.py 只给"严格一对一 P/R/F1 + 方向准确率", 回答不了
    "到底哪条内容错了、错在哪一层、语音次序为什么乱"。本工具针对合成/实录 GT 逐条定位:
      1) 内容: 每条 GT 消息 → 命中/缺失/多余(幻觉)/错字(CER + 差异片段), 并区分
         OCR 层(通道 B)与最终输出层(通道 A), 一眼看出是"没识别到"还是"组装丢了";
      2) 次序: 最终输出行序 vs GT 文档顺序 → 逆序对清单 + Kendall tau + LIS;
      3) 语音配对: 第 k 段音频/第 k 条语音行 是否对应 GT 里第 k 条被播放的语音;
      4) 音频侧: ASR 段 vs GT 语音段(内容 + 顺序)。

用法 / Usage:
    python tools/eval_order_gt.py <video_stem> [--gt <messages.json>] [--out <output.json>]
    例: python tools/eval_order_gt.py v1_voice_order
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import eval_voice_gt as E  # noqa: E402  复用归一化/前缀/方向解析口径

TH = 0.80
AUDIO_LINE_RE = re.compile(r"\[语音\]")


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0
    sm = SequenceMatcher(None, ref, hyp)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return max(0.0, 1.0 - matched / float(len(ref)))


def diff_hint(ref: str, hyp: str) -> str:
    """把差异片段压成一行, 便于肉眼定位错字。"""
    sm = SequenceMatcher(None, ref, hyp)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        out.append(f"{tag}: GT「{ref[i1:i2]}」→ OUT「{hyp[j1:j2]}」")
    return " ; ".join(out[:4])


def load_gt(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_output(stem: str, out_json: Optional[str]) -> Tuple[dict, List[str], List[str]]:
    p = Path(out_json) if out_json else ROOT / "output" / f"extracted_content_{stem}.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    lines, sides = [], []
    for sec in data.get("sections", []):
        for raw in sec.get("content", "").split("\n"):
            raw = raw.strip()
            if not raw:
                continue
            m = E.SIDE_RE.search(raw)
            sides.append(m.group(1) if m else "")
            lines.append(E.PREFIX.sub("", raw))
    return data, lines, sides


def gt_expected_text(g: dict) -> str:
    """这条 GT 在最终输出里应该长成什么文本。

    语音: 屏上有转文字气泡 → 期望转写文本; 否则只有"被点开且录到声音"的才期望
    语音内容(音频注入); 未点开/未录到声音的语音**不应**产出任何文本(幻觉检查)。
    表情包/图片/系统行/合并转发卡片: 不应强制产出文本(卡片作为整体被装饰过滤也合理)。
    """
    if g["kind"] in ("system", "sticker", "image", "merged"):
        return ""
    if g["kind"] == "voice":
        if g.get("screen_text"):
            return g["screen_text"]
        if g.get("played") and g.get("captured"):
            return g.get("spoken_text") or ""
        return ""
    return g.get("screen_text") or ""


def gt_optional_texts(msgs: List[dict]) -> List[str]:
    """可选文本: 引用块原文 / 转账红包卡片文字 —— 屏上确实有, 但管线按装饰卡片过滤也合理。"""
    out = []
    for g in msgs:
        if g.get("quote_text"):
            out.append(g["quote_text"])
        if g.get("sender_name"):
            # 群聊昵称: 屏上可见但属于 UI, 被 OCR 带出不算幻觉
            out.append(g["sender_name"])
        if g["kind"] in ("transfer", "redpacket") and g.get("screen_text"):
            out.append(g["screen_text"])
        if g["kind"] == "merged" and g.get("screen_text"):
            # 合并转发卡片: 整张卡片一条, 内部预览行被拆出也只算"可选"而非幻觉
            out.append(g["screen_text"])
            out.extend(x for x in g.get("screen_text", "").split(" / ") if x)
    return out


def match_lines(gt_msgs: List[dict], lines: List[str], th: float = TH):
    """贪心一对一匹配(相似度降序), 返回 (gt_idx→line_idx, 未匹配 GT, 未匹配行)。"""
    cand = []
    for gi, g in enumerate(gt_msgs):
        exp = gt_expected_text(g)
        if not exp:
            continue
        el = E.loose(exp)
        for li, ln in enumerate(lines):
            s = E.sim(el, E.loose(ln))
            if s >= th:
                cand.append((s, gi, li))
    cand.sort(reverse=True)
    used_g, used_l = set(), set()
    pair = {}
    for s, gi, li in cand:
        if gi in used_g or li in used_l:
            continue
        used_g.add(gi)
        used_l.add(li)
        pair[gi] = (li, s)
    missing = [i for i, g in enumerate(gt_msgs)
               if gt_expected_text(g) and i not in used_g]
    extra = [li for li in range(len(lines)) if li not in used_l]
    return pair, missing, extra


def order_stats(seq: List[int], gt_order: List[int]) -> dict:
    """seq: 输出行序里命中的 GT 序号(1-based); gt_order: GT 全序。"""
    pos = {g: i for i, g in enumerate(gt_order)}
    rank = [pos[g] for g in seq if g in pos]
    inv = []
    for i in range(len(rank)):
        for j in range(i + 1, len(rank)):
            if rank[i] > rank[j]:
                inv.append((seq[i], seq[j]))
    n = len(rank)
    tau = 1.0 - 2.0 * len(inv) / (n * (n - 1) / 2.0) if n > 1 else 1.0
    # 最长递增子序列(保持正确相对顺序的最大条数)
    import bisect
    tails: List[int] = []
    for r in rank:
        k = bisect.bisect_left(tails, r)
        if k == len(tails):
            tails.append(r)
        else:
            tails[k] = r
    return {"n": n, "inversions": inv, "kendall_tau": round(tau, 4),
            "lis": len(tails), "lis_ratio": round(len(tails) / max(1, n), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--gt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--th", type=float, default=TH)
    ap.add_argument("--json", default="", help="把报告写到该路径")
    args = ap.parse_args()

    gt_path = Path(args.gt) if args.gt else (
        ROOT / "synthetic" / "wechat_real" / "gt" / f"{args.stem}.messages.json")
    if not gt_path.exists():
        print(f"[fatal] GT 不存在: {gt_path}")
        sys.exit(1)
    gt = load_gt(gt_path)
    msgs = gt["messages"]
    data, lines, sides = load_output(args.stem, args.out or None)

    print("=" * 100)
    print(f"内容/次序/语音配对诊断 — {args.stem}")
    print(f"GT: {gt_path}  消息 {len(msgs)} 条  输出行 {len(lines)} 行")
    print("=" * 100)

    # ---------- 1) 内容 ----------
    pair, missing, extra = match_lines(msgs, lines, args.th)
    print("\n[1] 内容匹配(阈值 %.2f)" % args.th)
    n_expect = sum(1 for g in msgs if gt_expected_text(g))
    print(f"  应出现 {n_expect} 条, 命中 {len(pair)} 条, 缺失 {len(missing)} 条, "
          f"多余(幻觉) {len(extra)} 行")
    bad = []
    for gi, (li, s) in sorted(pair.items()):
        exp = gt_expected_text(msgs[gi])
        got = lines[li]
        c = cer(E.loose(exp), E.loose(got))
        if c > 0.0:
            bad.append((gi, li, c, exp, got))
    if bad:
        print("  -- 内容有差异(按 CER 降序):")
        for gi, li, c, exp, got in sorted(bad, key=lambda x: -x[2])[:20]:
            print(f"     GT#{msgs[gi]['idx']:>3} [{msgs[gi]['side'] or '-'}] CER={c:.2f} "
                  f"GT「{exp}」 OUT「{got}」  {diff_hint(E.loose(exp), E.loose(got))}")
    if missing:
        print("  -- 缺失(GT 有, 输出没有):")
        for gi in missing[:20]:
            g = msgs[gi]
            print(f"     GT#{g['idx']:>3} [{g['side'] or '-'}] {g['kind']:<9} "
                  f"「{gt_expected_text(g)}」  note={g.get('note','')}")
    if extra:
        opt = gt_optional_texts(msgs)
        print("  -- 多余(输出有, GT 无对应 → 幻觉/噪声):")
        for li in extra[:20]:
            tag = "可选(引用/卡片)" if any(
                E.sim(E.loose(o), E.loose(lines[li])) >= args.th for o in opt) else "幻觉?"
            print(f"     OUT#{li:>3} [{tag}] 「{lines[li]}」 side={sides[li] or '-'}")

    # 方向
    side_bad = []
    for gi, (li, s) in pair.items():
        want = msgs[gi]["side"]
        got = sides[li]
        if want and got and want != got:
            side_bad.append((msgs[gi]["idx"], want, got, lines[li]))
    print(f"  -- 方向错误 {len(side_bad)} 条")
    for idx, want, got, ln in side_bad[:15]:
        print(f"     GT#{idx:>3} 期望[{want}] 实得[{got}] 「{ln}」")

    # OCR 层(通道 B): 哪些**屏上文本**在 OCR 缓存里根本没见过(语音内容不算, 它不在屏上)
    frames = E.frame_texts(args.stem)
    if frames:
        alltext = "".join(t for _, t in frames)
        miss_b = []
        for gi, g in enumerate(msgs):
            exp = g.get("screen_text") or ""
            if not exp:
                continue
            if E.partial_sim(E.loose(exp), E.loose(alltext)) < args.th:
                miss_b.append(g)
        print(f"  -- OCR 层(通道 B)从未出现过的屏上文本 {len(miss_b)} 条:")
        for g in miss_b[:15]:
            print(f"     GT#{g['idx']:>3} {g['kind']:<9} 「{g.get('screen_text')}」")
    else:
        print("  -- 未找到 OCR 缓存(output/cache/<stem>_*.jsonl), 跳过通道 B")

    # ---------- 2) 次序 ----------
    seq = [msgs[gi]["idx"] for gi, (li, _) in sorted(pair.items(), key=lambda kv: kv[1][0])]
    gt_order = [g["idx"] for g in msgs if gt_expected_text(g)]
    st = order_stats(seq, gt_order)
    print("\n[2] 次序(输出行序 vs GT 文档顺序)")
    print(f"  参与 {st['n']} 条  逆序对 {len(st['inversions'])}  "
          f"Kendall tau={st['kendall_tau']}  LIS={st['lis']}/{st['n']} ({st['lis_ratio']})")
    if st["inversions"]:
        print("  -- 逆序对(输出里 a 排在 b 前面, 但 GT 里 a 在 b 之后; 前 20):")
        for a, b in st["inversions"][:20]:
            ta = next((gt_expected_text(g) for g in msgs if g["idx"] == a), "")
            tb = next((gt_expected_text(g) for g in msgs if g["idx"] == b), "")
            print(f"     GT#{a}({ta[:14]}) 被排到了 GT#{b}({tb[:14]}) 之前")
    print("  -- 输出序 vs GT 序(逐行对照):")
    for k, gi in enumerate(seq):
        g = msgs[gi - 1]
        exp = next((gt_expected_text(x) for x in msgs if x["idx"] == gi), "")
        print(f"     OUT#{k:>2} → GT#{gi:>3} [{g['side'] or '-'}] {g['kind']:<9} "
              f"「{exp[:24]}」")

    # ---------- 3) 语音配对 ----------
    print("\n[3] 语音配对(第 k 条语音行 ↔ GT 第 k 条被播放语音)")
    played = [g for g in msgs if g["kind"] == "voice" and g.get("played")]
    # 语音行判定: 原始行里带 [语音] 标记
    raw_lines = []
    for sec in data.get("sections", []):
        for raw in sec.get("content", "").split("\n"):
            if raw.strip():
                raw_lines.append(raw.strip())
    voice_out = [(li, raw_lines[li]) for li in range(len(raw_lines))
                 if AUDIO_LINE_RE.search(raw_lines[li])]
    print(f"  GT 被播放语音 {len(played)} 条, 输出语音行 {len(voice_out)} 行")
    for k, (li, raw) in enumerate(voice_out):
        exp_g = played[k] if k < len(played) else None
        txt = E.PREFIX.sub("", raw)
        best = None
        for g in played:
            s = E.sim(E.loose(g.get("spoken_text") or ""), E.loose(txt))
            if best is None or s > best[0]:
                best = (s, g)
        got_idx = best[1]["idx"] if best and best[0] >= args.th else None
        flag = "OK" if (exp_g and got_idx == exp_g["idx"]) else "✗错位"
        print(f"     行#{li:>3} {flag}  期望 GT#{exp_g['idx'] if exp_g else '-'} "
              f"实得 GT#{got_idx if got_idx else '-'}  「{txt[:26]}」")

    # ---------- 4) 音频侧 ----------
    segs = [s for s in data.get("audio", {}).get("segments", []) if s.get("text")]
    gt_audio = gt.get("audio_segments", [])
    print(f"\n[4] 音频侧 ASR 段 {len(segs)} 段 vs GT 语音段 {len(gt_audio)} 段")
    for k, s in enumerate(segs[:40]):
        want = gt_audio[k]["text"] if k < len(gt_audio) else ""
        c = cer(E.loose(want), E.loose(s["text"])) if want else 1.0
        flag = "OK" if c <= 0.2 else "✗"
        print(f"     ASR#{k:>2} {flag} CER={c:.2f} t={s.get('start', s.get('start_sec', '?'))} "
              f"GT「{want[:22]}」 ASR「{s['text'][:22]}」")

    report = {
        "stem": args.stem,
        "content": {"expect": n_expect, "hit": len(pair), "missing": missing,
                    "extra": extra, "cer_bad": [(msgs[gi]["idx"], round(c, 3), exp, got)
                                                for gi, li, c, exp, got in bad],
                    "side_bad": [(i, w, g, l) for i, w, g, l in side_bad]},
        "order": {"n": st["n"], "inversions": st["inversions"],
                  "kendall_tau": st["kendall_tau"], "lis": st["lis"],
                  "sequence": seq},
        "voice_pairing": [{"line": li, "raw": raw} for li, raw in voice_out],
        "audio": {"asr_segments": [s.get("text") for s in segs],
                  "gt_segments": [a["text"] for a in gt_audio]},
    }
    out_path = Path(args.json) if args.json else (ROOT / "output" / f"eval_order_{args.stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 / report: {out_path}")


if __name__ == "__main__":
    main()
