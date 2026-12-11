"""Conservative layout evidence for OCR observations and viewport revisits."""

from collections import Counter, defaultdict
import re

import numpy as np


_COMPOSER = {"输入消息", "发送消息", "message", "typeamessage"}
_KEY_ROWS = ("QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM")
_INLINE_CLOCK = re.compile(r"(?P<time>\d{1,2}:\d{2})(?P<receipt>[√✓✔/vw]+)?")
_CARD_ACTION = {"查看详情", "sharednote"}


def _key(text):
    return re.sub(r"\s+", "", text or "").casefold()


def _overlaps_y(a, b):
    return max(a[1], b[1]) < min(a[3], b[3])


def _ordered_keys(letters, layout):
    remaining = iter(layout)
    return all(letter in remaining for letter in letters)


def _keyboard_boundary(lines):
    """Find two ordered key rows and an intervening suggestion row."""
    rows = []
    for line in sorted(lines, key=lambda row: row.bbox[1]):
        key = _key(line.text).upper()
        if not key.isascii() or not key.isalpha():
            continue
        if rows and _overlaps_y(rows[-1][0].bbox, line.bbox):
            rows[-1].append(line)
        else:
            rows.append([line])
    key_rows = []
    for row in rows:
        letters = "".join(_key(line.text).upper()
                          for line in sorted(row, key=lambda row: row.bbox[0]))
        # The recognizer can miss keys; row identity comes from their order.
        matches = [i for i, layout in enumerate(_KEY_ROWS)
                   if letters and letters[0] == layout[0] and letters[-1] in layout
                   and _ordered_keys(letters, layout)]
        if len(letters) > 1 and len(matches) == 1:
            key_rows.append((matches[0], min(line.bbox[1] for line in row)))
    if [i for i, _ in key_rows] != sorted({i for i, _ in key_rows}) or len(key_rows) < 2:
        return None
    above = sorted((line for line in lines if line.bbox[3] <= key_rows[0][1]),
                   key=lambda line: line.bbox[1])
    if not above:
        return key_rows[0][1]
    suggestions = [line for line in above if _overlaps_y(line.bbox, above[-1].bbox)]
    if len(suggestions) < 2:
        return key_rows[0][1]
    preceding = [line for line in above if line.bbox[3] <= min(x.bbox[1] for x in suggestions)]
    if preceding:
        return preceding[-1].bbox[1]
    return min(line.bbox[1] for line in suggestions)


def _sidebar_boundary(frame, lines):
    """A landscape split needs a sustained vertical seam and text on both panes."""
    if frame is None or frame.ndim != 3 or frame.shape[1] <= frame.shape[0]:
        return None
    # A seam changes the typical color of a whole column; isolated glyphs do not.
    columns = np.median(frame, axis=0)
    edges = np.abs(np.diff(columns, axis=0)).sum(axis=1)
    if not edges.size or edges.max() == 0:
        return None
    peak = np.flatnonzero(edges == edges.max())
    if len(peak) != 1:
        return None
    split = int(peak[0]) + 1
    before = [line for line in lines if line.bbox[2] <= split]
    after = [line for line in lines if line.bbox[0] >= split]
    if not before or not after or len(before) + len(after) != len(lines):
        return None
    # Reject uneven seams inside a gradient or photo. Compare each flank
    # with the discontinuity instead of setting a color-distance threshold.
    left_change = np.abs(columns[split - 1] - np.median(columns[:split], axis=0)).sum()
    right_change = np.abs(columns[split] - np.median(columns[split:], axis=0)).sum()
    return split if edges[split - 1] > left_change + right_change else None


def frame_text_roles(lines, frame, *, landscape=False, previous_sidebar=()):
    """Map observation identity to a role supported by the current frame."""
    result = {}
    if landscape:
        split = _sidebar_boundary(frame, lines)
        if split is not None:
            result.update({id(line): "sidebar" for line in lines if line.bbox[2] <= split})
        else:
            # A label already identified in the fixed pane can survive an
            # ambiguous seam when the same text occupies the same screen area.
            for line in lines:
                if any(_key(line.text) == _key(old.text)
                       and _overlaps_y(line.bbox, old.bbox)
                       and max(line.bbox[0], old.bbox[0]) < min(line.bbox[2], old.bbox[2])
                       for old in previous_sidebar):
                    result[id(line)] = "sidebar"
    bottom = _keyboard_boundary(lines)
    if bottom is not None:
        result.update({id(line): "keyboard_or_composer" for line in lines if line.bbox[1] >= bottom})
    controls = [line for line in lines if _key(line.text) in {"+", "＋", "↑", "发送"}]
    clock_rows = [(line, match) for line in lines
                  if (match := _INLINE_CLOCK.fullmatch(_key(line.text)))]
    receipt_rows = [(line, match) for line, match in clock_rows if match['receipt']]
    for line in lines:
        text = _key(line.text)
        if text in _COMPOSER and any(_overlaps_y(line.bbox, control.bbox) for control in controls):
            result[id(line)] = "composer"
        if text in _CARD_ACTION and any(
            other.bbox[3] <= line.bbox[1] < other.bbox[3] + (line.bbox[3] - line.bbox[1])
            and max(line.bbox[0], other.bbox[0]) < min(line.bbox[2], other.bbox[2])
            for other in lines
        ):
            result[id(line)] = "card_action"
    clocks = {id(row) for row, _ in clock_rows}
    for line, match in receipt_rows:
        # Right-aligned receipts repeat on distinct rows. Allow OCR box jitter
        # within the width of a glyph estimated from the row itself.
        x0, _, x1, _ = line.bbox
        glyph = (x1 - x0) / len(match[0])
        aligned = any(other is not line and not _overlaps_y(line.bbox, other.bbox)
                      and abs(x1 - other.bbox[2]) <= glyph
                      for other, _ in receipt_rows)
        if aligned or any(
            other.bbox[3] <= line.bbox[1] < other.bbox[3] + (other.bbox[3] - other.bbox[1])
            and other.bbox[0] < line.bbox[0] < other.bbox[2]
            for other in lines if id(other) not in clocks
        ):
            result[id(line)] = "bubble_footer"
    return result


def inline_clock_heights(lines, roles):
    """Collect clock values and glyph heights from independently read footers."""
    clocks = [(row, match) for row in lines
              if (match := _INLINE_CLOCK.fullmatch(_key(row.text)))]
    heights = {}
    for row, match in clocks:
        x0, y0, _, y1 = row.bbox
        height = y1 - y0
        # With no receipt, require a larger neighbouring line whose baseline
        # the small clock sits below, as in right-aligned inline metadata.
        if roles.get(id(row)) != "bubble_footer" and not any(
            body.bbox[2] <= x0 and _overlaps_y(body.bbox, row.bbox)
            and body.bbox[1] < y0 and body.bbox[3] <= y1
            and body.bbox[3] - body.bbox[1] > height
            and not _INLINE_CLOCK.fullmatch(_key(body.text))
            for body in lines
        ):
            continue
        value = match["time"]
        heights[value] = min(height, heights.get(value, height))
    return heights


def clock_message_ids(tracked, frame_bubbles, roi_width):
    """Find bare clock strings printed as the sole body of a message bubble."""
    if frame_bubbles is None:
        return set()
    frames = defaultdict(list)
    clocks = []
    for track in tracked:
        match = _INLINE_CLOCK.fullmatch(_key(track.text))
        if match and not match["receipt"]:
            clocks.append(track)
        for row in track.observations:
            frames[row.frame_id].append(row)

    message_ids = set()
    for track in clocks:
        for row in track.observations:
            if _key(row.text) != _key(track.text):
                continue
            x0, y0, x1, y1 = row.bbox
            # The detector can draw a small bubble around a centered divider.
            if x0 <= roi_width / 2 <= x1:
                continue
            boxes = [box for box, _ in frame_bubbles(row.frame_id)
                     if box[0] < x0 and x1 < box[2]
                     and box[1] < y0 and y1 < box[3]]
            if not boxes:
                continue
            bx0, by0, bx1, by1 = min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            if not (x0 < (bx0 + bx1) / 2 < x1 and y0 < (by0 + by1) / 2 < y1):
                continue
            if any(other is not row
                   and bx0 < (other.bbox[0] + other.bbox[2]) / 2 < bx1
                   and by0 < (other.bbox[1] + other.bbox[3]) / 2 < by1
                   for other in frames[row.frame_id]):
                continue
            message_ids.add(track.line_id)
            break
    return message_ids


def _unique_anchors(rows):
    candidates = [(_key(line.text), line) for line in rows]
    counts = Counter(key for key, _ in candidates)
    return {key: line for key, line in candidates
            if key and counts[key] == 1 and not _INLINE_CLOCK.fullmatch(key)}


def _aligned_revisit_rows(previous, current, shift):
    """Pair other OCR rows under the displacement supported by the anchors."""
    by_text = defaultdict(list)
    for row in previous:
        by_text[_key(row.text)].append(row)
    candidates = defaultdict(list)
    old_counts = Counter()
    for row in current:
        for old in by_text[_key(row.text)]:
            if max(row.bbox[0], old.bbox[0]) >= min(row.bbox[2], old.bbox[2]):
                continue
            dy_min = row.bbox[1] - old.bbox[3]
            dy_max = row.bbox[3] - old.bbox[1]
            if max(shift[0], dy_min) < min(shift[1], dy_max):
                candidates[id(row)].append(old)
                old_counts[id(old)] += 1
    for row in current:
        options = candidates.get(id(row), [])
        if len(options) == 1 and old_counts[id(options[0])] == 1:
            yield options[0], row


def revisit_aliases(frames, owner):
    """Link message occurrences after confirming a common screen displacement."""
    seen = defaultdict(dict)
    for rows in frames:
        rows = sorted(rows, key=lambda row: (row.bbox[1], row.bbox[0]))
        anchors = _unique_anchors(rows)
        ordered = [key for key in (_key(row.text) for row in rows) if key in anchors]
        checked = set()
        for keys in zip(ordered, ordered[1:]):
            current = tuple(anchors[key] for key in keys)
            identities = tuple(owner(row) for row in current)
            if any(a.bbox[3] > b.bbox[1] for a, b in zip(current, current[1:])):
                continue
            # Separate displacements must agree within the OCR row extents.
            for old, old_rows in seen[keys].values():
                if any(max(now.bbox[0], prev.bbox[0]) >= min(now.bbox[2], prev.bbox[2])
                       for now, prev in zip(current, old)):
                    continue
                shifts = [(
                    now.bbox[1] - prev.bbox[3],
                    now.bbox[3] - prev.bbox[1],
                ) for now, prev in zip(current, old)]
                shift = max(pair[0] for pair in shifts), min(pair[1] for pair in shifts)
                comparison = id(old_rows), shift
                if shift[0] >= shift[1] or comparison in checked:
                    continue
                checked.add(comparison)
                matches = list(_aligned_revisit_rows(old_rows, rows, shift))
                # A separate text row must support the displacement of both
                # anchors before the remaining matches can share identities.
                if len({_key(row.text) for _, row in matches}) >= 3:
                    yield from matches
            seen[keys][identities] = current, rows


def layout_tracks(tracked):
    """Filter recurring nickname rows and reconcile message tracks across revisits."""
    frames = defaultdict(list)
    owners = {}
    for index, track in enumerate(tracked):
        for row in track.observations:
            frames[row.frame_id].append(row)
            owners[id(row)] = index
    names = defaultdict(set)
    same_frame_names = defaultdict(set)
    qualifications = defaultdict(set)
    strict_names = set()
    for fid, rows in frames.items():
        ordered = sorted(rows, key=lambda row: row.bbox[1])
        for label, body in zip(ordered, ordered[1:]):
            x0, y0, x1, y1 = label.bbox
            height = y1 - y0
            key = _key(label.text)
            if not key or _INLINE_CLOCK.fullmatch(key):
                continue
            if (x0 < body.bbox[0] < x1
                    and y1 <= body.bbox[1] < y1 + max(height, body.bbox[3] - body.bbox[1])
                    and body.bbox[2] > x1
                    and not _INLINE_CLOCK.fullmatch(_key(body.text))):
                names[key].add(_key(body.text))
                same_frame_names[key, fid].add(label.bbox)
                qualifications[owners[id(label)]].add(fid)
                if height < body.bbox[3] - body.bbox[1]:
                    strict_names.add(key)
    repeated = {key for (key, _), boxes in same_frame_names.items() if len(boxes) > 1}
    suppressed = {i for i, track in enumerate(tracked)
                  if (key := _key(track.text)) in strict_names
                  and (len(names[key]) > 1 or key in repeated) and track.observations
                  and track.first_seen_frame in qualifications[i]}
    parents = list(range(len(tracked)))
    live_frames = [{row.frame_id for row in track.observations} for track in tracked]

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    rows_by_frame = ([row for row in frames[fid] if owners[id(row)] not in suppressed]
                     for fid in sorted(frames))
    for earlier, later in revisit_aliases(rows_by_frame, lambda row: owners[id(row)]):
        a, b = root(owners[id(earlier)]), root(owners[id(later)])
        if a == b or live_frames[a] & live_frames[b] or _key(tracked[a].text) != _key(tracked[b].text):
            continue
        first, duplicate = sorted((a, b), key=lambda i: tracked[i].first_seen_frame)
        parents[duplicate] = first
        live_frames[first].update(live_frames[duplicate])
    kept = [track for i, track in enumerate(tracked) if i not in suppressed and parents[i] == i]
    return kept, len(suppressed), sum(i != parent for i, parent in enumerate(parents))
