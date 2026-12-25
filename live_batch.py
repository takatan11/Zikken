"""Live braille recognition with manual grids, guide tracking, or automatic reading."""
import argparse
from collections import deque
import math
from os.path import commonprefix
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
    ordered = []
    start = 0
    for row in rows:
        stop = start + len(row)
        row_labels = labels[start:stop][::-1]
        row_uncertain = uncertain[start:stop][::-1]
        written = [index for index, label in enumerate(row_labels) if label != '000000']
        # Near-threshold blank cells in the margins are common. Keep uncertainty inside the text.
        if written:
            ordered.append([None if row_uncertain[index] else row_labels[index]
                            for index in range(written[0], written[-1] + 1)])
        else:
            ordered.append([])
        start = stop
    return translate_rows(ordered)


def stable_camera_reading(readings, previous):
    if len(readings) < readings.maxlen:
        return None
    latest = readings[-1]
    if all(text == latest for text in readings):
        return latest if not latest or latest.strip(f' {UNKNOWN}\n') else None

    # A changing tail must not block the shared beginning or erase a longer confirmed reading.
    beginning = commonprefix([text.partition(UNKNOWN)[0] for text in readings])
    if beginning.strip() and not previous.startswith(beginning.rstrip()):
        return beginning + UNKNOWN
    return None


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
    p.add_argument('--web-ui', action='store_true',
                   help='Show automatic reading in the monitor layout at http://127.0.0.1:8765/.')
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
    if args.web_ui and not args.auto_read:
        p.error('--web-ui requires --auto-read.')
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
    web = None
    prediction_error = ''
    if args.predict_words:
        from predict_words import LiveWordSuggestions, PredictionDisplay, WordPredictor

        print('次の単語を予測するモデルを読み込んでいます。', flush=True)
        try:
            suggestions = LiveWordSuggestions(WordPredictor())
        except RuntimeError as error:
            p.error(str(error))
        if not args.web_ui:
            display = PredictionDisplay(sys.stdout)
    cap=None
    def get_frame():
        if cap is None: return still.copy()
        ok,frame=cap.read()
        if not ok: raise RuntimeError('Cannot read camera frame')
        return frame
    try:
        if args.web_ui:
            from reading_web import ReadingWebDisplay

            try:
                web = ReadingWebDisplay(args.predict_words)
            except OSError as error:
                p.error(f'Could not start the monitor layout: {error}')
            print(f'モニターで {web.url} を開いてください。終了は Ctrl+C。', flush=True)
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
        candidate_text = ''
        readings = deque(maxlen=3)
        confirmed_text = ''
        confirmed_prefix = ''
        confirmed_words = None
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
            message = ''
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
                confirmed = None
                if probs is None:
                    readings.clear()
                    if not tracked:
                        status = 'Grid not found | keep the green guide in view'
                elif predicted:
                    candidate_text = translate_camera_rows(labels, uncertain, cell_rows)
                    readings.append(candidate_text)
                if probs is not None:
                    confirmed = stable_camera_reading(readings, confirmed_text)
                if confirmed is not None and confirmed != confirmed_text:
                    confirmed_text = confirmed
                    prefix = confirmed.partition(UNKNOWN)[0].rstrip()
                    if prefix != confirmed_prefix:
                        confirmed_prefix = prefix
                        confirmed_words = None
                    if display is None and web is None and confirmed_text:
                        print('\n' + confirmed_text, flush=True)
                if confirmed_text:
                    status += ' | text in browser' if web is not None else ' | text in terminal'
                elif confirmed == '':
                    status += ' | blank'
                if display is not None or web is not None:
                    if suggestions is not None:
                        try:
                            words = suggestions.poll(confirmed_prefix)
                        except (RuntimeError, ValueError) as error:
                            prediction_error = f'単語予測を停止しました: {error}'
                            if display is None or display.restore_mode is None:
                                print(prediction_error, file=sys.stderr, flush=True)
                            suggestions.close()
                            suggestions = None
                        else:
                            if words is not None:
                                confirmed_words = words
                    message = prediction_error
                    if not message:
                        messages = []
                        if not tracked:
                            messages.append('緑のガイドを画面に収めてください。')
                        elif confirmed is None and not confirmed_text:
                            messages.append('読み取りを確認中です。')
                        elif confirmed is None and UNKNOWN not in confirmed_text:
                            messages.append('読み取りを確認中です。前回の確定結果を表示しています。')
                        if UNKNOWN in confirmed_text:
                            messages.append('□は未確定の箇所です。')
                        if args.predict_words and confirmed_prefix and confirmed_words is None:
                            messages.append('続きの候補を計算中です。')
                        elif args.predict_words and UNKNOWN in confirmed_text:
                            messages.append('□より前の読みをもとに予測しています。' if confirmed_prefix
                                            else '先頭の読みが確定すると候補を表示します。')
                        message = ' '.join(messages)
                    if display is not None:
                        display.update(confirmed_text, confirmed_words, message)
            status_height = 52 if power is not None else 29
            cv2.rectangle(canvas,(0,0),(min(canvas.shape[1],850),status_height),(25,25,25),-1)
            cv2.putText(canvas,status,(6,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            if power is not None:
                cv2.putText(canvas, power.status(), (6, 43), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (255, 255, 255), 1)
            if web is not None:
                web.update(canvas, confirmed_text, confirmed_words, message)
                time.sleep(.02)
                continue
            cv2.imshow(name,grid.preview(canvas)[0]); key=cv2.waitKey(20)&255
            if key in (ord('q'),27): break
            if key==ord('p'):
                if args.auto_read:
                    if display is None:
                        print(confirmed_text or status)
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
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None: cap.release()
        if suggestions is not None:
            suggestions.close()
        if display is not None:
            display.close()
        if web is not None:
            web.close()
        if not args.web_ui:
            cv2.destroyAllWindows()
if __name__=='__main__': main()
