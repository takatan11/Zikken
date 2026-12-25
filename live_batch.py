"""Live braille recognition with manual grids, guide tracking, or automatic reading."""
import argparse
import math
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from braille_grid import detect_rows
import collect_manual_batch as grid
from jetson_power import JetsonPowerMonitor
from model import BrailleCNN, preprocess
from translate import UNKNOWN, translate_rows
BASE=Path(__file__).resolve().parent

def predict(model, frame, rects, device):
    x=torch.stack([preprocess(frame[y1:y2,x1:x2]) for x1,y1,x2,y2 in rects]).to(device)
    with torch.inference_mode(): return model(x).sigmoid().cpu().numpy()

def translate_camera_rows(labels, uncertain, rows):
    # The trained model sees the writing face. Read each camera row right to left.
    cells = [None if unsure else label for label, unsure in zip(labels, uncertain)]
    ordered = []
    start = 0
    for row in rows:
        stop = start + len(row)
        ordered.append(list(reversed(cells[start:stop])))
        start = stop
    return translate_rows(ordered)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows',type=int,default=2); p.add_argument('--cols',type=int,default=4)
    p.add_argument('--camera-id',type=int); p.add_argument('--width',type=int,default=1920); p.add_argument('--height',type=int,default=1080)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--image', type=Path)
    source.add_argument('--stream', metavar='URL', help='Read a live stream such as the DroidCam /video URL.')
    p.add_argument('--weights',type=Path,default=BASE/'braille_written.pth')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--demo',action='store_true'); p.add_argument('--recalibrate',action='store_true')
    p.add_argument('--track-grid', action='store_true', help='Follow the green guide from the calibrated grid.')
    p.add_argument('--auto-read', action='store_true',
                   help='Find visible cells of the green guide and print Japanese kana automatically.')
    p.add_argument('--predict-words', action='store_true',
                   help='Suggest the next Japanese words after stable text in --auto-read mode.')
    p.add_argument('--jetson-power', nargs='?', type=float, const=0.0, metavar='WATTS',
                   help='Show Jetson VDD_IN power. Supply a target in watts to pace CNN inference.')
    p.add_argument('--threshold',type=float,default=.5); args=p.parse_args()
    if not (1<=args.rows<=20 and 1<=args.cols<=30 and 0<args.threshold<1): p.error('Invalid grid or threshold')
    if args.stream and args.camera_id is not None:
        p.error('--stream and --camera-id select different video sources.')
    if args.auto_read and (args.track_grid or args.recalibrate):
        p.error('--auto-read locates the grid automatically. Use it without --track-grid or --recalibrate.')
    if args.predict_words and not args.auto_read:
        p.error('--predict-words requires --auto-read.')
    power = None
    if args.jetson_power is not None:
        if not math.isfinite(args.jetson_power) or args.jetson_power < 0:
            p.error('--jetson-power requires a finite, nonnegative watt target.')
        try:
            power = JetsonPowerMonitor(args.jetson_power)
            power.sample(time.perf_counter())
        except RuntimeError as error:
            p.error(str(error))
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(42)
    model=BrailleCNN().to(device).eval()
    if not args.demo: model.load_state_dict(torch.load(args.weights,map_location=device,weights_only=True))
    else: print('DEMO: RANDOM WEIGHTS. Outputs are meaningless.')
    suggestions = None
    display = None
    prediction_error = ''
    if args.predict_words:
        from predict_words import LiveWordSuggestions, PredictionDisplay, WordPredictor

        print('次の単語を予測するモデルを読み込んでいます。', flush=True)
        try:
            suggestions = LiveWordSuggestions(WordPredictor())
        except RuntimeError as error:
            p.error(str(error))
        display = PredictionDisplay(sys.stdout)
    cap=None
    def get_frame():
        if cap is None: return still.copy()
        ok,frame=cap.read()
        if not ok: raise RuntimeError('Cannot read camera frame')
        return frame
    try:
        if args.image:
            still=cv2.imdecode(np.frombuffer(args.image.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if still is None: raise ValueError('Cannot decode image')
            frame = still.copy()
        else:
            if args.stream:
                cap = cv2.VideoCapture(args.stream)
                if not cap.isOpened():
                    raise RuntimeError('Cannot open stream. Check the camera URL and network connection.')
            else:
                cap = grid.open_camera(args)
            if not args.auto_read:
                frame = grid.freeze(cap)
                if frame is None:
                    return
        if args.auto_read:
            name = 'Automatic braille reading - q quit / p print'
        else:
            shape = frame.shape[:2]
            cfg = {'rows': args.rows, 'cols': args.cols}
            rects = grid.calibrate(frame, cfg, args.recalibrate)
            if rects is None:
                return
            corner_indices = (0, args.cols - 1, len(rects) - args.cols, len(rects) - 1)
            corners = [rects[i] for i in corner_indices]
            name = 'Batch recognition - q quit / r recalibrate / p print'
        probs = None
        prediction_positions = None
        last_prediction = float('-inf')
        elapsed = 0.0
        candidate_text = shown_text = ''
        stable_reads = 0
        prediction_text = ''
        prediction_words = None
        while True:
            frame = get_frame()
            if not args.auto_read and frame.shape[:2] != shape:
                raise RuntimeError('Frame size changed; recalibrate')
            started = time.perf_counter()
            if power is not None:
                power.sample(started)
            tracked = True
            if args.auto_read:
                cell_rows = detect_rows(frame)
                tracked = bool(cell_rows)
                rects = [box for row in cell_rows for box in row]
            elif args.track_grid:
                fitted = grid.detect_green_corners(frame, corners, args.rows, args.cols)
                tracked = fitted is not None
                if tracked:
                    corners = fitted
                    rects = grid.make_grid(corners, args.rows, args.cols, shape)

            canvas = frame.copy()
            labels = []
            status = 'Grid not found | r recalibrate'
            predicted = False
            if tracked:
                mode = 'DEMO RANDOM' if args.demo else 'MODEL'
                location = 'Auto grid' if args.auto_read else 'Tracking grid' if args.track_grid else 'Fixed grid'
                status = f'{mode} | {location} | {device} | {len(rects)} cells'
                positions = None
                if power is not None and (args.auto_read or args.track_grid):
                    positions = np.asarray(rects if args.auto_read else corners)
                if power is None or not power.limited or started - last_prediction >= power.limited_interval:
                    probs = predict(model, frame, rects, device)
                    predicted = True
                    elapsed = (time.perf_counter() - started) * 1000
                    last_prediction = started
                    prediction_positions = positions
                elif probs is not None and positions is not None:
                    if positions.shape != prediction_positions.shape or np.max(np.abs(positions - prediction_positions)) > 3:
                        probs = None
                if probs is None:
                    status += ' | Waiting for CNN'
                else:
                    status += f' | {elapsed:.1f} ms'
                    labels = [''.join('1' if bit else '0' for bit in row) for row in probs >= args.threshold]
                    uncertain = np.any(np.abs(probs - args.threshold) < .15, axis=1)
                    for (x1, y1, x2, y2), label, unsure in zip(rects, labels, uncertain):
                        if args.auto_read and label == '000000' and not unsure:
                            continue
                        color = (0, 180, 255) if unsure else (70, 220, 80)
                        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, 2)
                        scale = max(.3, min(.75, (x2 - x1) / 105))
                        cv2.putText(canvas, label, (x1, max(15, y1 + 15)), cv2.FONT_HERSHEY_SIMPLEX,
                                    scale, color, 1, cv2.LINE_AA)
            else:
                probs = None
            if args.auto_read:
                if probs is None:
                    stable_reads = 0
                    if not tracked:
                        status = 'Grid not found | keep the green guide in view'
                elif predicted:
                    result = translate_camera_rows(labels, uncertain, cell_rows)
                    stable_reads = stable_reads + 1 if result == candidate_text else 1
                    candidate_text = result
                    if display is None and stable_reads == 3 and candidate_text != shown_text:
                        shown_text = candidate_text
                        if shown_text:
                            print('\n' + shown_text, flush=True)
                if stable_reads >= 3:
                    status += ' | text in terminal' if candidate_text else ' | blank'
                if display is not None:
                    confirmed = candidate_text if stable_reads >= 3 and UNKNOWN not in candidate_text else None
                    if confirmed is not None and confirmed != prediction_text:
                        prediction_text = confirmed
                        prediction_words = None
                    if suggestions is not None:
                        try:
                            # The suggestions belong to the confirmed reading on screen.
                            words = suggestions.poll(prediction_text)
                        except (RuntimeError, ValueError) as error:
                            prediction_error = f'単語予測を停止しました: {error}'
                            if display.restore_mode is None:
                                print(prediction_error, file=sys.stderr, flush=True)
                            suggestions.close()
                            suggestions = None
                        else:
                            if words is not None:
                                prediction_words = words
                    message = prediction_error
                    if not message:
                        if not tracked:
                            message = '緑のガイドを画面に収めてください。'
                        elif confirmed is None:
                            message = '読み取りを確認中です。'
                        elif prediction_text and prediction_words is None:
                            message = '続きの候補を計算中です。'
                        if confirmed is None and prediction_text:
                            if prediction_words is None:
                                message += ' 前回の確定した読みで候補を計算中です。'
                            else:
                                message += ' 前回の確定結果を表示しています。'
                    display.update(prediction_text, prediction_words, message)
            status_height = 52 if power is not None else 29
            cv2.rectangle(canvas,(0,0),(min(canvas.shape[1],850),status_height),(25,25,25),-1)
            cv2.putText(canvas,status,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            if power is not None:
                cv2.putText(canvas, power.status(), (6, 43), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (255, 255, 255), 1)
            cv2.imshow(name,grid.preview(canvas)[0]); key=cv2.waitKey(20)&255
            if key in (ord('q'),27): break
            if key==ord('p'):
                if args.auto_read:
                    if display is None:
                        print(candidate_text if stable_reads >= 3 and candidate_text else status)
                    else:
                        display.inspect(candidate_text if probs is not None and candidate_text else status)
                elif labels:
                    for r in range(args.rows): print(' '.join(labels[r*args.cols:(r+1)*args.cols]))
                else:
                    print(status)
            if key==ord('r') and not args.auto_read:
                cv2.destroyAllWindows(); new=grid.calibrate(frame,cfg,True)
                if new is None: break
                rects=new
                corners = [rects[i] for i in corner_indices]
                probs = None
                last_prediction = float('-inf')
    finally:
        if cap is not None: cap.release()
        if suggestions is not None:
            suggestions.close()
        if display is not None:
            display.close()
        cv2.destroyAllWindows()
if __name__=='__main__': main()
