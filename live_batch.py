"""Fixed-grid batch inference. --demo uses random weights, not real recognition."""
import argparse, time
from pathlib import Path
import cv2
import numpy as np
import torch
import collect_manual_batch as grid
from model import BrailleCNN, preprocess
BASE=Path(__file__).resolve().parent

def predict(model, frame, rects, device):
    x=torch.stack([preprocess(frame[y1:y2,x1:x2]) for x1,y1,x2,y2 in rects]).to(device)
    with torch.inference_mode(): return model(x).sigmoid().cpu().numpy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows',type=int,default=2); p.add_argument('--cols',type=int,default=4)
    p.add_argument('--camera-id',type=int); p.add_argument('--width',type=int,default=1920); p.add_argument('--height',type=int,default=1080)
    p.add_argument('--image',type=Path); p.add_argument('--weights',type=Path,default=BASE/'braille_written.pth')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--demo',action='store_true'); p.add_argument('--recalibrate',action='store_true')
    p.add_argument('--threshold',type=float,default=.5); args=p.parse_args()
    if not (1<=args.rows<=20 and 1<=args.cols<=30 and 0<args.threshold<1): p.error('Invalid grid or threshold')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    torch.set_num_threads(min(4,torch.get_num_threads())); torch.manual_seed(42)
    model=BrailleCNN().to(device).eval()
    if not args.demo: model.load_state_dict(torch.load(args.weights,map_location=device,weights_only=True))
    else: print('DEMO: RANDOM WEIGHTS. Outputs are meaningless.')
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
        else: cap=grid.open_camera(args)
        frame=get_frame(); shape=frame.shape[:2]
        cfg={'rows':args.rows,'cols':args.cols}
        rects=grid.calibrate(frame,cfg,args.recalibrate)
        if rects is None: return
        name='Batch recognition - q quit / r recalibrate / p print'
        while True:
            frame=get_frame()
            if frame.shape[:2]!=shape: raise RuntimeError('Frame size changed; recalibrate')
            t=time.perf_counter(); probs=predict(model,frame,rects,device); ms=(time.perf_counter()-t)*1000
            labels=[''.join('1' if b else '0' for b in row) for row in probs>=args.threshold]
            canvas=frame.copy()
            for (x1,y1,x2,y2),label,pr in zip(rects,labels,probs):
                uncertain=bool(np.any(np.abs(pr-args.threshold)<.15))
                color=(0,180,255) if uncertain else (70,220,80)
                cv2.rectangle(canvas,(x1,y1),(x2-1,y2-1),color,2)
                scale=max(.3,min(.75,(x2-x1)/105))
                cv2.putText(canvas,label,(x1,max(15,y1+15)),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
            cv2.rectangle(canvas,(0,0),(min(canvas.shape[1],850),29),(25,25,25),-1)
            cv2.putText(canvas,f'{"DEMO RANDOM" if args.demo else "MODEL"} | {device} | {len(rects)} cells | {ms:.1f} ms preprocess+infer',(6,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv2.imshow(name,grid.preview(canvas)[0]); key=cv2.waitKey(20)&255
            if key in (ord('q'),27): break
            if key==ord('p'):
                for r in range(args.rows): print(' '.join(labels[r*args.cols:(r+1)*args.cols]))
            if key==ord('r'):
                cv2.destroyAllWindows(); new=grid.calibrate(frame,cfg,True)
                if new is None: break
                rects=new
    finally:
        if cap is not None: cap.release()
        cv2.destroyAllWindows()
if __name__=='__main__': main()
