"""Manual batch collection for six-dot braille. Python 3.11+, OpenCV, NumPy."""
import argparse
import json
import os
import platform
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent


def write_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f'Cannot encode {path}')
    path.write_bytes(data.tobytes())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def check_sheet(split, sheet):
    if not sheet.isascii() or not sheet.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Sheet ID: ASCII letters, digits, hyphens or underscores only.')
    for other in ('train', 'val', 'test'):
        if other == split:
            continue
        for folder in ('dataset', 'raw_images', 'plans', 'occlusion_images'):
            if (BASE / folder / other / sheet).exists():
                raise ValueError(f'Sheet {sheet} already belongs to {other}.')
        if (BASE / 'plans' / other / f'{sheet}.json').exists():
            raise ValueError(f'Sheet {sheet} already belongs to {other}.')


def columns(face, mirror=False):
    left, right = ([4, 5, 6], [1, 2, 3]) if face == 'write' else ([1, 2, 3], [4, 5, 6])
    return (right, left) if mirror else (left, right)


def preview(frame, max_w=960, max_h=540):
    h, w = frame.shape[:2]
    scale = min(1., max_w/w, max_h/h)
    small = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    return small, w/small.shape[1], h/small.shape[0]


def capture_preview(frame, banner=None):
    if banner is None:
        return preview(frame)[0]
    banner_height, width = banner.shape[:2]
    small = preview(frame, max_w=width, max_h=540 - banner_height)[0]
    canvas = np.full((banner_height + small.shape[0], width, 3), 33, np.uint8)
    canvas[:banner_height] = banner
    left = (width - small.shape[1]) // 2
    canvas[banner_height:, left:left + small.shape[1]] = small
    return canvas


def open_camera(args):
    system = platform.system()
    cam = args.camera_id if args.camera_id is not None else int(os.getenv('CAMERA_ID', '1' if system == 'Windows' else '0'))
    backend = {'Windows':cv2.CAP_MSMF, 'Linux':cv2.CAP_V4L2}.get(system, cv2.CAP_ANY)
    cap = cv2.VideoCapture(cam, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {cam}.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap


def freeze(cap, *, banner=None):
    name = 'Batch camera: f capture / q quit'
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Cannot read camera frame.')
            cv2.imshow(name, capture_preview(frame, banner))
            key = cv2.waitKey(1) & 255
            if key == ord('f'):
                print('Actual frame:', frame.shape[1], 'x', frame.shape[0])
                return frame.copy()
            if key in (ord('q'), 27):
                return None
    finally:
        cv2.destroyAllWindows()


def select_box(frame, caption):
    small, sx, sy = preview(frame)
    print('Select', caption, 'including all 6 dot positions + a little green border.')
    x, y, w, h = cv2.selectROI(caption, small, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(caption)
    if w < 4 or h < 4:
        return None
    return [round(x*sx), round(y*sy), round((x+w)*sx), round((y+h)*sy)]


def make_grid(corners, rows, cols, shape):
    # Four corner-cell rectangles, bilinear interpolation in original pixel coordinates.
    tl,tr,bl,br = np.asarray(corners, dtype=float)
    if cols > 1 and (tr[0] <= tl[0] or br[0] <= bl[0]):
        raise ValueError('Select left and right cells in camera order.')
    if rows > 1 and (bl[1] <= tl[1] or br[1] <= tr[1]):
        raise ValueError('Select top and bottom cells in camera order.')
    rects = []
    h,w = shape[:2]
    for r in range(rows):
        v = r/(rows-1) if rows > 1 else 0.
        for c in range(cols):
            u = c/(cols-1) if cols > 1 else 0.
            a = np.rint((1-v)*((1-u)*tl+u*tr)+v*((1-u)*bl+u*br)).astype(int).tolist()
            x1,y1,x2,y2 = a
            if not (0<=x1<x2<=w and 0<=y1<y2<=h and min(x2-x1,y2-y1)>=16):
                raise ValueError('Grid contains out-of-frame or tiny ROI. Recalibrate.')
            rects.append(a)
    for i,a in enumerate(rects):
        for b in rects[:i]:
            if min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]):
                raise ValueError('ROIs overlap. Select smaller corner boxes or check row/column count.')
    return rects


def _opening_span(profile, origin, center, size):
    bright = np.flatnonzero(profile >= .40)
    # Small gaps can be embossed dots or shadows within the same opening.
    gaps = np.flatnonzero(np.diff(bright) > max(2, round(size * .09))) + 1
    matches = []
    for span in np.split(bright, gaps):
        if not span.size or span[0] == 0 or span[-1] == len(profile) - 1:
            continue
        start = origin + int(span[0])
        stop = origin + int(span[-1]) + 1
        if .52 * size <= stop - start <= 1.04 * size and abs((start + stop) / 2 - center) <= .43 * size:
            matches.append((start, stop))
    return matches[0] if len(matches) == 1 else None


def _find_opening(mask, rect):
    x1, y1, x2, y2 = rect
    width, height = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    frame_h, frame_w = mask.shape

    x_pad = round(.38 * width)
    left, right = max(0, x1 - x_pad), min(frame_w, x2 + x_pad)
    strip = round(.2 * height)
    x_profile = mask[cy - strip:cy + strip, left:right].mean(axis=0)
    x_span = _opening_span(x_profile, left, cx, width)
    if x_span is None:
        return None

    lo_x, hi_x = x_span
    mid_x = (lo_x + hi_x) // 2
    strip = max(1, round(.25 * (hi_x - lo_x)))
    y_pad = round(.4 * height)
    top, bottom = max(0, y1 - y_pad), min(frame_h, y2 + y_pad)
    y_profile = mask[top:bottom, mid_x - strip:mid_x + strip].mean(axis=1)
    y_span = _opening_span(y_profile, top, cy, height)
    if y_span is None:
        return None
    return lo_x, y_span[0], hi_x, y_span[1]


def detect_green_corners(frame, previous_corners, rows, cols):
    try:
        previous = make_grid(previous_corners, rows, cols, frame.shape)
    except (TypeError, ValueError):
        return None

    # OpenCV stores BGR. The light paper openings have less green-blue contrast.
    mask = frame[:, :, 1].astype(np.int16) - frame[:, :, 0] < 32
    frame_h, frame_w = mask.shape
    corners = []
    for index in (0, cols - 1, len(previous) - cols, len(previous) - 1):
        opening = _find_opening(mask, previous[index])
        if opening is None:
            return None
        x1, y1, x2, y2 = opening
        px = max(2, round(.18 * (x2 - x1)))
        py = max(2, round(.11 * (y2 - y1)))
        corners.append([max(0, x1 - px), max(0, y1 - py), min(frame_w, x2 + px), min(frame_h, y2 + py)])

    try:
        rects = make_grid(corners, rows, cols, frame.shape)
    except ValueError:
        return None
    # A plausible corner fit can still clip an interior cell on a skewed sheet.
    for x1, y1, x2, y2 in rects:
        opening = _find_opening(mask, (x1, y1, x2, y2))
        if opening is None:
            return None
        left, top, right, bottom = opening
        if min(left - x1, top - y1, x2 - right, y2 - bottom) < 2:
            return None
    return corners


def grid_overlay(frame, rects, cols, *, banner=None):
    canvas = frame.copy()
    for i,(x1,y1,x2,y2) in enumerate(rects):
        cv2.rectangle(canvas,(x1,y1),(x2-1,y2-1),(0,230,255),2)
        cv2.putText(canvas,f'{i//cols+1},{i%cols+1}',(x1,max(15,y1+16)),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    return capture_preview(canvas, banner)


def calibrate(frame, plan, force=False, *, banner=None, auto_grid=False):
    rows,cols = plan['rows'],plan['cols']
    path = BASE / 'calibration' / f'manual_grid_{rows}x{cols}.json'
    cached = None
    if path.exists() and not force:
        cached = json.loads(path.read_text(encoding='utf-8'))
        if cached.get('shape') != list(frame.shape[:2]):
            cached = None
    if auto_grid and cached is None and not force:
        print('No saved grid at this resolution. Select the corner cells once.')
    while True:
        if cached:
            corners = cached['corners']
            cached = None
            if auto_grid:
                corners = detect_green_corners(frame, corners, rows, cols)
                if corners is None:
                    print('Could not fit the green guide. Select the corner cells manually.')
                    continue
                print('Auto grid fitted. Check all cells; press r to select corners manually.')
        else:
            corners = []
            tl = select_box(frame, '1 TOP LEFT cell')
            if tl is None: return None
            tr = select_box(frame, '2 TOP RIGHT cell') if cols > 1 else tl
            if tr is None: return None
            bl = select_box(frame, '3 BOTTOM LEFT cell') if rows > 1 else tl
            if bl is None: return None
            br = (select_box(frame, '4 BOTTOM RIGHT cell') if rows > 1 and cols > 1
                  else tr if rows == 1 else bl)
            if br is None: return None
            corners = [tl, tr, bl, br]
        try:
            rects = make_grid(corners, rows, cols, frame.shape)
        except ValueError as e:
            print(e)
            continue
        win = 'Grid check: Enter accept / r recalibrate / q quit'
        cv2.imshow(win, grid_overlay(frame, rects, cols, banner=banner))
        while True:
            key = cv2.waitKey(0)&255
            if key in (10,13,ord('r'),ord('q'),27): break
        cv2.destroyAllWindows()
        if key in (10,13):
            write_json(path, dict(shape=list(frame.shape[:2]), corners=corners))
            return rects
        if key in (ord('q'),27): return None


def draw_pattern(canvas, x, y, label, face, mirror):
    left,right = columns(face,mirror)
    for col,nums in enumerate((left,right)):
        for r,n in enumerate(nums):
            cv2.circle(canvas,(x+col*23,y+r*25),7,(80,220,240) if label[n-1]=='1' else (100,100,100),-1 if label[n-1]=='1' else 1)


def fit_image(crop, w, h):
    ch,cw = crop.shape[:2]
    scale = min(w/cw,h/ch)
    return cv2.resize(crop,(max(1,round(cw*scale)),max(1,round(ch*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)


def load_labels(path, rows, cols):
    """Optional CSV: one row of six-bit labels per physical CAMERA row."""
    if path is None:
        return [None] * (rows * cols)
    import csv
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        grid = [[v.strip() for v in row] for row in csv.reader(f) if row]
    if len(grid) != rows or any(len(row) != cols for row in grid):
        raise ValueError(f'Label CSV must have exactly {rows} rows and {cols} columns.')
    labels = [v for row in grid for v in row]
    if any(len(v) != 6 or any(b not in '01' for b in v) for v in labels):
        raise ValueError('Every CSV label must contain exactly six binary digits (including leading zeros).')
    return labels


def review(frame, rects, config, initial):
    labels = initial.copy()  # None means unlabelled, NOT blank
    state = ['pending'] * len(labels)
    selected = 0
    page_size = 8
    tile_w, tile_h = 260, 230
    name = 'Manual label review'
    colors = {'pending':(170,170,170),'ok':(90,210,100),'occluded':(0,170,255),'reject':(90,90,250)}
    def click(event,x,y,flags,param):
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < 4*tile_w and 65 <= y < 65+2*tile_h:
            idx = selected//page_size*page_size + (y-65)//tile_h*4 + x//tile_w
            if idx < len(labels): selected = idx
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, click)
    def put(img,s,x,y,color=(235,235,235),scale=.48):
        cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    def advance():
        nonlocal selected
        selected = min(selected+1, len(labels)-1)
    while True:
        start = selected//page_size*page_size
        canvas = np.full((65+2*tile_h+35,4*tile_w,3),33,np.uint8)
        put(canvas,'Click | 1-6 toggle | 0 explicit blank | Enter confirm | x hidden | b reject | g adjust ROI',10,18)
        put(canvas,'n/p next/prev | u unconfirm | a confirm labelled cells on page | s save | q quit',10,38)
        put(canvas,'Camera view: '+config['face']+'; mirrored: '+str(config['mirror'])+' | UNSET is not a blank cell',10,57)
        for j,i in enumerate(range(start,min(start+page_size,len(labels)))):
            x,y=(j%4)*tile_w,(j//4)*tile_h+65
            cv2.rectangle(canvas,(x+3,y+3),(x+tile_w-4,y+tile_h-4),colors[state[i]],3 if i==selected else 1)
            if i==selected: cv2.rectangle(canvas,(x+7,y+7),(x+tile_w-8,y+tile_h-8),(255,255,255),1)
            put(canvas,f'R{i//config["cols"]+1} C{i%config["cols"]+1}  {state[i]}',x+12,y+23,colors[state[i]])
            x1,y1,x2,y2=rects[i]
            crop=fit_image(frame[y1:y2,x1:x2],130,163)
            hh,ww=crop.shape[:2]; px=x+12+(130-ww)//2; py=y+31+(163-hh)//2
            canvas[py:py+hh,px:px+ww]=crop
            put(canvas,'Actual label',x+150,y+47,scale=.42)
            left,right=columns(config['face'],config['mirror'])
            for col,nums in enumerate((left,right)):
                for r,d in enumerate(nums):
                    cx,cy=x+170+col*43,y+72+r*31
                    active=labels[i] is not None and labels[i][d-1]=='1'
                    cv2.circle(canvas,(cx,cy),9,(80,220,240) if active else (120,120,120),-1 if active else 1)
                    put(canvas,str(d),cx+12,cy+4,scale=.38)
            put(canvas,labels[i] if labels[i] is not None else 'UNSET',x+151,y+168)
            put(canvas,f'{x2-x1}x{y2-y1} px',x+12,y+215)
        pending=state.count('pending')
        put(canvas,f'Page {start//page_size+1}/{(len(labels)+page_size-1)//page_size} | pending {pending} | ok {state.count("ok")} | hidden {state.count("occluded")} | reject {state.count("reject")}',10,canvas.shape[0]-12)
        cv2.imshow(name,canvas)
        key=cv2.waitKey(30)&255
        if ord('1')<=key<=ord('6'):
            p=key-ord('1'); bits=list(labels[selected] or '000000'); bits[p]='0' if bits[p]=='1' else '1'; labels[selected]=''.join(bits); state[selected]='pending'
        elif key==ord('0'): labels[selected]='000000'; state[selected]='pending'
        elif key in (10,13):
            if labels[selected] is None:
                print('Enter a label first. For a genuinely blank cell press 0, then Enter.')
            else: state[selected]='ok'; advance()
        elif key==ord('x'): state[selected]='occluded'; advance()
        elif key==ord('b'): state[selected]='reject'; advance()
        elif key==ord('u'): state[selected]='pending'
        elif key==ord('n'): advance()
        elif key==ord('p'): selected=max(selected-1,0)
        elif key==ord('g'):
            box=select_box(frame, 'Adjust selected cell ROI')
            if box is not None and min(box[2]-box[0],box[3]-box[1])>=16:
                if any(j!=selected and min(box[2],b[2])>max(box[0],b[0]) and min(box[3],b[3])>max(box[1],b[1]) for j,b in enumerate(rects)):
                    print('ROI overlaps another cell. Adjustment ignored.')
                else:
                    rects[selected]=box; state[selected]='pending'
            cv2.setMouseCallback(name,click)
        elif key==ord('a'):
            # Never infer that an unlabelled cell is blank.
            for i in range(start,min(start+page_size,len(labels))):
                if state[i]=='pending' and labels[i] is not None: state[i]='ok'
        elif key==ord('s'):
            if pending:
                print('Review all cells before saving. Pending:',pending); selected=state.index('pending')
            else:
                cv2.destroyAllWindows(); return labels,state
        elif key in (ord('q'),27): cv2.destroyAllWindows(); return None
        try:
            if cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: return None
        except cv2.error:
            return None


def save_batch(frame, rects, config, frame_id, raw_path, labels, states):
    if not (len(rects)==len(labels)==len(states)==config['rows']*config['cols']):
        raise ValueError('Mismatched number of cells.')
    if any(s not in ('ok','occluded','reject') or (s=='ok' and (l is None or len(l)!=6 or any(b not in '01' for b in l))) for l,s in zip(labels,states)):
        raise ValueError('Unconfirmed or invalid labels; nothing saved.')
    split,sheet=config['split'],config['sheet']
    records=[]
    for i,(rect,label,state) in enumerate(zip(rects,labels,states)):
        x1,y1,x2,y2=rect
        crop=frame[y1:y2,x1:x2]
        suffix=f'{frame_id}_r{i//config["cols"]+1:02d}c{i%config["cols"]+1:02d}.png'
        path=None
        if state=='ok':
            path=BASE/'dataset'/split/sheet/f'{label}_{suffix}'
            write_png(path,crop)
        elif state=='occluded':
            path=BASE/'occlusion_images'/split/sheet/suffix
            write_png(path,crop)
        records.append(dict(row=i//config['cols']+1,col=i%config['cols']+1,roi=rect,
                            label=label if state=='ok' else None,state=state,
                            file=path.relative_to(BASE).as_posix() if path else None))
    write_json(raw_path.with_suffix('.json'),dict(config=config,raw=raw_path.relative_to(BASE).as_posix(),status='complete',cells=records))
    print('Saved:',states.count('ok'),'CNN crops;',states.count('occluded'),'occluded;',states.count('reject'),'rejected.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['train','val','test']); p.add_argument('sheet')
    p.add_argument('--rows',type=int,default=2); p.add_argument('--cols',type=int,default=4)
    p.add_argument('--face',choices=['write','read'],default='write')
    p.add_argument('--mirror',action='store_true',help='Camera output is horizontally mirrored.')
    p.add_argument('--labels',help='Optional CSV of six-bit labels in camera row/column order.')
    p.add_argument('--camera-id',type=int); p.add_argument('--width',type=int,default=1920); p.add_argument('--height',type=int,default=1080)
    p.add_argument('--image',help='Use a saved full image instead of camera.')
    p.add_argument('--recalibrate',action='store_true'); p.add_argument('--raw-only',action='store_true',help='Save full frame only, no crops.')
    args=p.parse_args()
    if not (1<=args.rows<=20 and 1<=args.cols<=30): p.error('Choose 1-20 rows and 1-30 columns.')
    if args.width<=0 or args.height<=0: p.error('Invalid camera resolution.')
    check_sheet(args.split,args.sheet)
    initial=load_labels(args.labels,args.rows,args.cols)
    config=dict(split=args.split,sheet=args.sheet,rows=args.rows,cols=args.cols,face=args.face,mirror=args.mirror)
    if args.image:
        frame=cv2.imdecode(np.frombuffer(Path(args.image).read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError('Cannot decode input image.')
    else:
        cap=open_camera(args)
        try: frame=freeze(cap)
        finally: cap.release(); cv2.destroyAllWindows()
    if frame is None: return
    frame_id=uuid4().hex[:12]
    raw_path=BASE/'raw_images'/args.split/args.sheet/f'{frame_id}.png'
    write_png(raw_path,frame)
    write_json(raw_path.with_suffix('.json'),dict(config=config,raw=raw_path.relative_to(BASE).as_posix(),status='raw_only' if args.raw_only else 'pending',cells=[]))
    print('Original saved:',raw_path)
    if args.raw_only: return
    try:
        rects=calibrate(frame,config,args.recalibrate)
        if rects is None: return
        result=review(frame,rects,config,initial)
        if result is not None: save_batch(frame,rects,config,frame_id,raw_path,*result)
        else: print('Review aborted; original retained. No crops saved.')
    finally: cv2.destroyAllWindows()


if __name__=='__main__': main()
