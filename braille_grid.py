"""Find complete braille cells in the green writing guide without calibration."""

import cv2
import numpy as np


def _green_border(mask, x, y, w, h):
    height, width = mask.shape
    gap = max(2, round(w * 0.06))
    if x < gap or y < gap or x + w + gap > width or y + h + gap > height:
        return False
    vertical = slice(y + h // 4, y + 3 * h // 4)
    horizontal = slice(x + w // 4, x + 3 * w // 4)
    return all(edge.mean() < 0.45 for edge in (
        mask[vertical, x - gap:x], mask[vertical, x + w:x + w + gap],
        mask[y - gap:y, horizontal], mask[y + h:y + h + gap, horizontal],
    ))


def detect_rows(frame):
    """Return visible cell rectangles in camera order, or [] on an ambiguous grid."""
    height, width = frame.shape[:2]
    step = max(1, max(height, width) // 800)
    small = frame[::step, ::step]
    # Match the paper/green separation used by the calibrated sheet collector.
    paper = (np.subtract(small[:, :, 1], small[:, :, 0], dtype=np.int16) < 32).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=8)
    openings = []
    for x, y, w, h, area in stats[1:].tolist():
        if (w * step >= 12 and h * step >= 18 and 0.35 <= w / h <= 1.04
                and area >= 0.52 * w * h and _green_border(paper, x, y, w, h)):
            openings.append((x, y, w, h))
    if len(openings) < 2:
        return []

    typical_w, typical_h = np.median(np.asarray(openings)[:, 2:], axis=0)
    rows = []
    for opening in sorted(openings, key=lambda box: box[1] + box[3] / 2):
        x, y, w, h = opening
        if not (0.74 * typical_w <= w <= 1.30 * typical_w and 0.74 * typical_h <= h <= 1.30 * typical_h):
            continue
        center_y = y + h / 2
        if not rows or center_y - (rows[-1][0][1] + rows[-1][0][3] / 2) > 0.60 * typical_h:
            rows.append([])
        rows[-1].append(opening)
    if not rows or max(map(len, rows)) < 2:
        return []

    for row in rows:
        row.sort()
    centers = [np.array([x + w / 2 for x, _, w, _ in row]) for row in rows]
    gaps = np.concatenate([np.diff(row) for row in centers])
    pitch = np.median(gaps)
    if (not 1.04 * typical_w <= pitch <= 1.80 * typical_w
            or np.any(gaps < 0.70 * pitch) or np.any(gaps > 1.48 * pitch)):
        return []

    # An occluded opening can look like a space. Stop on missing interior cells.
    row_centers = [np.median([y + h / 2 for _, y, _, h in row]) for row in rows]
    row_gaps = np.diff(row_centers)
    if np.any(row_gaps < 0.85 * typical_h) or np.any(row_gaps > 1.95 * typical_h):
        return []
    result = []
    for row in rows:
        row_height = round(float(np.median([box[3] for box in row])))
        rects = []
        for i, (x, y, w, h) in enumerate(row):
            left_pad = right_pad = max(1, round(0.18 * w))
            if i:
                left_pad = min(left_pad, (x - row[i - 1][0] - row[i - 1][2]) // 2)
            if i + 1 < len(row):
                right_pad = min(right_pad, (row[i + 1][0] - x - w) // 2)
            # Shadows can shorten a white component at the bottom of its opening.
            crop_height = max(h, row_height)
            y_pad = max(1, round(0.11 * crop_height))
            rects.append([
                max(0, x - max(0, left_pad)) * step, max(0, y - y_pad) * step,
                min(width, (x + w + max(0, right_pad)) * step), min(height, (y + crop_height + y_pad) * step),
            ])
        result.append(rects)
    return result
