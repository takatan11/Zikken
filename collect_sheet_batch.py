"""Capture a rectangular block of the team's 9x30 braille sheets.
Place beside collect_manual_batch.py and labels.csv.
"""
import argparse
import csv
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
            row, col, cell = (int(r[k]) for k in ("row", "col_from_right", "cell"))
            bits = "".join(r[f"d{i}"].strip() for i in range(1, 7))
            if not (0 <= row < 9 and 0 <= col < 30 and cell == row*30+col
                    and len(bits) == 6 and set(bits) <= {"0", "1"}
                    and int(r["bits"]) == sum(int(b)*(1<<i) for i,b in enumerate(bits))):
                raise ValueError(f"Invalid source label at sheet {sheet}, cell {cell}")
            if (row,col) in records:
                raise ValueError(f"Duplicate cell {cell}")
            records[row,col] = bits
    if len(records) != 270:
        raise ValueError(f"Sheet {sheet} must have 270 distinct cells, found {len(records)}")
    return records

def select_labels(records, start_row, start_right, rows, cols, mirror=False):
    # The PDF and CSV count from the physical writing face's right edge.
    # OpenCV reviews left-to-right. Mirrored camera reverses that order.
    rr = range(start_row, start_row+rows)
    cc = list(range(start_right, start_right+cols))
    if not mirror:
        cc.reverse()
    keys = [(r,c) for r in rr for c in cc]
    return [records[k] for k in keys], [r*30+c for r,c in keys]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "val", "test"])
    p.add_argument("sheet", type=int, choices=range(1,7))
    p.add_argument("--start-row", type=int, default=0, help="Top row in PDF, zero based")
    p.add_argument("--start-right", type=int, default=0, help="Rightmost physical column of block, zero based")
    p.add_argument("--rows", type=int, default=2)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--labels", type=Path, default=BASE/"labels.csv")
    p.add_argument("--mirror", action="store_true", help="Camera is horizontally mirrored")
    p.add_argument("--camera-id", type=int)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--image", type=Path, help="Use a previously captured full image")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print mapped labels without camera")
    args=p.parse_args()
    if not (0<=args.start_row<9 and 0<=args.start_right<30
            and 1<=args.rows<=9-args.start_row and 1<=args.cols<=30-args.start_right):
        p.error("The block must fit inside 9 rows x 30 columns.")
    if args.width<=0 or args.height<=0:
        p.error("Invalid resolution.")
    sheet_id=f"S{args.sheet:02d}"
    batch.check_sheet(args.split,sheet_id)
    records=read_sheet(args.labels,args.sheet)
    labels, ids=select_labels(records,args.start_row,args.start_right,args.rows,args.cols,args.mirror)
    print("Camera order (left to right, then top to bottom): cell:label")
    for r in range(args.rows):
        print("  ".join(f"{ids[i]}:{labels[i]}" for i in range(r*args.cols,(r+1)*args.cols)))
    if args.dry_run:
        return
    config=dict(split=args.split,sheet=sheet_id,rows=args.rows,cols=args.cols,face="write",
                mirror=args.mirror,source_sheet=args.sheet,source_cell_ids=ids,
                start_row=args.start_row,start_right=args.start_right)
    if args.image:
        frame=cv2.imdecode(np.frombuffer(args.image.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError("Cannot decode image")
    else:
        cap=batch.open_camera(args)
        try: frame=batch.freeze(cap)
        finally: cap.release(); cv2.destroyAllWindows()
    if frame is None: return
    frame_id=uuid4().hex[:12]
    raw_path=BASE/"raw_images"/args.split/sheet_id/f"{frame_id}.png"
    batch.write_png(raw_path,frame)
    batch.write_json(raw_path.with_suffix(".json"),dict(config=config,
                     raw=raw_path.relative_to(BASE).as_posix(),status="pending",cells=[]))
    try:
        rects=batch.calibrate(frame,config,args.recalibrate)
        if rects is None: return
        result=batch.review(frame,rects,config,labels)
        if result is None:
            print("Review cancelled; original retained, no crops saved.")
            return
        actual,states=result
        batch.save_batch(frame,rects,config,frame_id,raw_path,actual,states)
        # Retain both planned and actual labels, plus the original physical cell ID.
        import json
        meta_path=raw_path.with_suffix(".json")
        meta=json.loads(meta_path.read_text(encoding="utf-8"))
        for entry,cell,planned in zip(meta["cells"],ids,labels):
            entry.update(source_cell=cell,planned_label=planned,
                         source_row=cell//30,source_col_from_right=cell%30)
        batch.write_json(meta_path,meta)
        print("Original and corrected labels recorded in:",meta_path)
    finally:
        cv2.destroyAllWindows()

if __name__=="__main__":
    main()
