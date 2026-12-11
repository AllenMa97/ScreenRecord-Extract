"""Look for reversible, localized changes during transcribed playback."""

import cv2
import numpy as np

from src.visual.scroll_motion import offset_at


def _contrast(frames, box):
    x, y, width, height = map(round, box)
    if min(x, y) < 0 or width <= 0 or height <= 0:
        return None
    if y + height > frames[0].shape[0] or x + width > frames[0].shape[1]:
        return None
    views = [frame[y:y + height, x:x + width].astype(np.float32) for frame in frames]
    before, active_start, active_end, after = views
    entering = np.abs(before - active_start)
    leaving = np.abs(after - active_end)
    off_change = np.abs(before - after)
    on_change = np.abs(active_start - active_end)
    # A reversible change must stand out against that same region's quiet and
    # playing baselines at both ends. Uniform palette shifts fail this test.
    activation = np.minimum(entering, leaving)
    baseline = np.maximum(off_change, on_change)
    excess = np.maximum(activation - baseline, 0)
    if excess.max() <= np.median(activation):
        return None
    return float(excess.mean())


def match_playback(video_path, utterances, bubbles, scroll_curve, interval):
    """Map transcribed segment indexes to bubbles with a unique visual change."""
    if not bubbles or not utterances:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return {}
    decisions = {}
    try:
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 1)
        for index, segment in enumerate(utterances):
            pad = min(interval, segment.duration / 2)
            times = (max(0, segment.start - pad), segment.start + pad,
                     segment.end - pad, segment.end + pad)
            if times[-1] >= duration or times[0] >= times[1]:
                continue
            offsets = [offset_at(scroll_curve, time) for time in times]
            frames = []
            for time in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, time * 1000)
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if len(frames) != len(times):
                continue
            candidates = []
            for bubble in bubbles:
                if not bubble.obs_times or not any(times[1] <= t <= times[2] for t in bubble.obs_times):
                    continue
                box = bubble.stable_box or bubble.last_box or bubble.box
                when = bubble.stable_timestamp
                if box is None:
                    continue
                if when is None:
                    when = bubble.last_timestamp if bubble.last_box else bubble.timestamp
                y_doc = box[1] + offset_at(scroll_curve, when if when is not None else bubble.timestamp)
                x, _, w, h = box
                # The crop comparison assumes a stationary viewport; permit
                # only shifts that round to the same original screen row.
                rows = {round(y_doc - value) for value in offsets}
                if len(rows) != 1:
                    continue
                score = _contrast(frames, (x, rows.pop(), w, h))
                if score is not None:
                    candidates.append((score, bubble))
            if len(candidates) == 1:
                decisions[index] = candidates[0][1]
    finally:
        cap.release()
    return decisions
