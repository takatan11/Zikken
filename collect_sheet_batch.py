
"""Capture a rectangular block of the team's 9x30 braille sheets.
Place beside collect_manual_batch.py and labels.csv.
"""

import argparse
import csv
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import collect_manual_batch as batch

BASE = Path(__file__).resolve().parent


def read_sheet(path, sheet):
    records = {}

    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["sheet"]) != sheet:
                continue

            row, col, cell = (
                int(r[k])
                for k in ("row", "col_from_right", "cell")
            )

            bits = "".join(
                r[f"d{i}"].strip()
                for i in range(1, 7)
            )

            if not (
                0 <= row < 9
                and 0 <= col < 30
                and cell == row * 30 + col
                and len(bits) == 6
                and set(bits) <= {"0", "1"}
                and int(r["bits"]) == sum(
                    int(b) * (1 << i)
                    for i, b in enumerate(bits)
                )
            ):
                raise ValueError(
                    f"Invalid source label at sheet {sheet}, cell {cell}"
                )

            if (row, col) in records:
                raise ValueError(f"Duplicate cell {cell}")

            records[row, col] = bits

    if len(records) != 270:
        raise ValueError(
            f"Sheet {sheet} must have 270 distinct cells, "
            f"found {len(records)}"
        )

    return records


def select_labels(
    records,
    start_row,
    start_right,
    rows,
    cols,
    mirror=False
):
    # CSVは右から左、OpenCVは左から右の順番
    rr = range(start_row, start_row + rows)
    cc = list(range(start_right, start_right + cols))

    if not mirror:
        cc.reverse()

    keys = [(r, c) for r in rr for c in cc]

    return (
        [records[k] for k in keys],
        [r * 30 + c for r, c in keys]
    )


def capture_banner(config):
    start_row, start_right = config["start_row"], config["start_right"]
    rows, cols = config["rows"], config["cols"]
    mirror = config["mirror"]
    cells = config["source_cell_ids"]
    banner = np.full((110, 960, 3), 33, np.uint8)

    def put(text, x, y, scale):
        cv2.putText(banner, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (238, 238, 238), 1, cv2.LINE_AA)

    put(f"Target: {config['sheet']}   Rows {start_row + 1}-{start_row + rows}   "
        f"Cols {start_right + 1}-{start_right + cols} from sheet right", 16, 37, .62)
    put(f"Camera corners   TL #{cells[0]}   TR #{cells[cols - 1]}   "
        f"BL #{cells[-cols]}   BR #{cells[-1]}", 16, 70, .55)

    x, y = 632, 30
    cell_w, cell_h = 10, 8
    map_left = start_right if mirror else 30 - start_right - cols
    left, top = x + map_left * cell_w, y + start_row * cell_h
    right, bottom = left + cols * cell_w, top + rows * cell_h
    put("Sheet map (camera view)", x, 19, .46)
    cv2.rectangle(banner, (left, top), (right - 1, bottom - 1), (98, 184, 228), -1)
    for col in range(31):
        line_x = x + col * cell_w
        cv2.line(banner, (line_x, y), (line_x, y + 9 * cell_h), (112, 112, 112), 1)
    for row in range(10):
        line_y = y + row * cell_h
        cv2.line(banner, (x, line_y), (x + 30 * cell_w, line_y), (112, 112, 112), 1)
    return banner


def confirm_auto_save(frame, rects, config, labels):
    cols = config["cols"]
    mirror = config["mirror"]
    # The writing face's right edge appears on the left in a mirrored frame.
    top_right = 0 if mirror else cols - 1
    indices = range(min(2, cols)) if mirror else range(max(0, cols - 2), cols)
    panel_width = 308
    canvas = np.full((332, panel_width * len(indices), 3), 33, np.uint8)
    name = "Confirm CSV labels"

    def put(text, x, y):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (238, 238, 238), 1, cv2.LINE_AA)

    put(f"{config['sheet']}  Compare crop and pattern", 12, 22)
    put("s save / r adjust grid / q cancel", 12, 314)
    for panel, index in enumerate(indices):
        x = panel * panel_width
        cell = config["source_cell_ids"][index]
        title = "Sheet top-right" if index == top_right else "Adjacent cell"
        label = labels[index]
        cv2.rectangle(canvas, (x + 5, 38), (x + panel_width - 6, 290), (105, 105, 105), 1)
        put(f"{title}  #{cell}  R1 C{index + 1}", x + 12, 61)
        put("Captured crop", x + 16, 85)
        put("CSV pattern", x + 170, 85)
        x1, y1, x2, y2 = rects[index]
        crop = batch.fit_image(frame[y1:y2, x1:x2], 140, 184)
        height, width = crop.shape[:2]
        left = x + 12 + (140 - width) // 2
        top = 96 + (184 - height) // 2
        canvas[top:top + height, left:left + width] = crop
        batch.draw_pattern(canvas, x + 190, 148, label, config["face"], mirror)
        put(f"{label} (blank)" if label == "000000" else label, x + 170, 235)

    actions = {ord("s"): "save", ord("r"): "recalibrate", ord("q"): "cancel", 27: "cancel"}
    cv2.imshow(name, canvas)
    try:
        while True:
            key = cv2.waitKey(30) & 255
            if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                return "cancel"
            if key in actions:
                return actions[key]
    except cv2.error:
        return "cancel"
    finally:
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "split",
        choices=["train", "val", "test"]
    )
    p.add_argument(
        "sheet",
        type=int,
        choices=range(1, 7)
    )

    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--start-right", type=int, default=0)
    p.add_argument("--rows", type=int, default=2)
    p.add_argument("--cols", type=int, default=4)

    p.add_argument(
        "--labels",
        type=Path,
        default=BASE / "labels.csv"
    )

    p.add_argument("--mirror", action="store_true")
    p.add_argument("--camera-id", type=int)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)

    p.add_argument("--image", type=Path)
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument(
        "--auto-grid",
        action="store_true",
        help="Fit the green guide from the saved corner positions. --recalibrate selects corners manually."
    )

    # 自動保存モード
    p.add_argument(
        "--auto-save",
        action="store_true",
        help="Save all cells after confirming the top-right CSV labels"
    )

    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print mapped labels without camera"
    )

    args = p.parse_args()

    # 撮影範囲の確認
    if not (
        0 <= args.start_row < 9
        and 0 <= args.start_right < 30
        and 1 <= args.rows <= 9 - args.start_row
        and 1 <= args.cols <= 30 - args.start_right
    ):
        p.error("The block must fit inside 9 rows x 30 columns.")

    if args.width <= 0 or args.height <= 0:
        p.error("Invalid resolution.")

    sheet_id = f"S{args.sheet:02d}"

    batch.check_sheet(args.split, sheet_id)

    # CSVから正解ラベルを取得
    records = read_sheet(args.labels, args.sheet)

    labels, ids = select_labels(
        records,
        args.start_row,
        args.start_right,
        args.rows,
        args.cols,
        args.mirror
    )

    print("Camera order (left to right, then top to bottom): cell:label")

    for r in range(args.rows):
        print(
            "  ".join(
                f"{ids[i]}:{labels[i]}"
                for i in range(
                    r * args.cols,
                    (r + 1) * args.cols
                )
            )
        )

    if args.dry_run:
        return

    config = dict(
        split=args.split,
        sheet=sheet_id,
        rows=args.rows,
        cols=args.cols,
        face="write",
        mirror=args.mirror,
        source_sheet=args.sheet,
        source_cell_ids=ids,
        start_row=args.start_row,
        start_right=args.start_right,
        auto_save=args.auto_save
    )
    banner = capture_banner(config)

    # 画像取得
    if args.image:
        frame = cv2.imdecode(
            np.frombuffer(
                args.image.read_bytes(),
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            raise ValueError("Cannot decode image")

    else:
        cap = batch.open_camera(args)

        try:
            frame = batch.freeze(cap, banner=banner)
        finally:
            cap.release()
            cv2.destroyAllWindows()

    if frame is None:
        return

    # 元画像の保存
    frame_id = uuid4().hex[:12]

    raw_path = (
        BASE
        / "raw_images"
        / args.split
        / sheet_id
        / f"{frame_id}.png"
    )

    batch.write_png(raw_path, frame)

    batch.write_json(
        raw_path.with_suffix(".json"),
        dict(
            config=config,
            raw=raw_path.relative_to(BASE).as_posix(),
            status="pending",
            cells=[]
        )
    )

    try:
        if args.auto_save:
            print(
                f"AUTO-SAVE: Enter accepts the grid. "
                f"Check the top-right labels, then press s to save all {len(labels)} cells."
            )

        force = args.recalibrate
        while True:
            rects = batch.calibrate(frame, config, force, banner=banner, auto_grid=args.auto_grid)
            if rects is None:
                return
            if not args.auto_save:
                break
            action = confirm_auto_save(frame, rects, config, labels)
            if action == "save":
                break
            if action == "cancel":
                print("Label check cancelled; original retained, no crops saved.")
                return
            force = True

        # ============================
        # 自動保存 / 従来の確認モード
        # ============================
        if args.auto_save:

            # CSVの正解ラベルをそのまま使用
            actual = labels.copy()

            # 全マスを正常画像として承認
            states = ["ok"] * len(labels)

        else:

            # 従来の8マスずつの確認画面
            result = batch.review(
                frame,
                rects,
                config,
                labels
            )

            if result is None:
                print(
                    "Review cancelled; original retained, "
                    "no crops saved."
                )
                return

            actual, states = result

        # 切り出し画像を一括保存
        batch.save_batch(
            frame,
            rects,
            config,
            frame_id,
            raw_path,
            actual,
            states
        )

        # メタデータに元のマス番号などを記録
        meta_path = raw_path.with_suffix(".json")

        meta = json.loads(
            meta_path.read_text(encoding="utf-8")
        )

        for entry, cell, planned in zip(
            meta["cells"],
            ids,
            labels
        ):
            entry.update(
                source_cell=cell,
                planned_label=planned,
                source_row=cell // 30,
                source_col_from_right=cell % 30
            )

        batch.write_json(meta_path, meta)

        print(
            "Original and corrected labels recorded in:",
            meta_path
        )

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
