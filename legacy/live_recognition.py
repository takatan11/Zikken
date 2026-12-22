from pathlib import Path
import cv2
import torch
from model import BrailleCNN, preprocess
from .camera_utils import open_camera, freeze_frame, select_cell, crop_cell

BASE = Path(__file__).resolve().parents[1]
# Minimal demonstration dictionary. All other combinations remain as dot numbers.
KANA = {(1,):'あ',(1,2):'い',(1,4):'う',(1,2,4):'え',(2,4):'お',(1,6):'か'}


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BrailleCNN().to(device)
    model.load_state_dict(torch.load(BASE / 'braille_written.pth',map_location=device,weights_only=True))
    model.eval(); print('Device:',device)
    cap = open_camera()
    try:
        while True:
            frame = freeze_frame(cap)
            if frame is None: break
            while True:
                roi = select_cell(frame)
                if roi is None: break
                crop = crop_cell(frame,roi)
                with torch.inference_mode():
                    p = model(preprocess(crop).unsqueeze(0).to(device)).sigmoid()[0].cpu().tolist()
                dots = tuple(i+1 for i,v in enumerate(p) if v>=.5)
                print('Dots:',dots,'Kana:',KANA.get(dots,'(not mapped)'),'Scores:',[round(v,3) for v in p])
                zoom=cv2.resize(crop,(240,240))
                canvas=cv2.copyMakeBorder(zoom,0,55,0,0,cv2.BORDER_CONSTANT,value=(35,35,35))
                cv2.putText(canvas,'Dots: '+(','.join(map(str,dots)) or 'none'),(8,265),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                window='Result: n = next cell, f = new frame, q = quit'
                cv2.imshow(window,canvas)
                while True:
                    key=cv2.waitKey(0)&255
                    if key in (ord('n'),ord('f'),ord('q'),27): break
                cv2.destroyWindow(window)
                if key in (ord('q'),27): return
                if key==ord('f'): break
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__ == '__main__': main()
