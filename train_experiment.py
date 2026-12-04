import argparse
import random
from augmentation import augment
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from model import BrailleCNN, preprocess

BASE = Path(__file__).resolve().parent


class DotDataset(Dataset):
    def __init__(self, split, use_augmentation=False):
        self.use_augmentation = use_augmentation and split == "train"
        self.files = sorted((BASE / 'dataset' / split).glob('*/*.png'))
        if not self.files: raise RuntimeError(f'No images in {split}')
        self.labels = []
        for p in self.files:
            label = p.stem.split('_')[0]
            if len(label) != 6 or any(x not in '01' for x in label): raise ValueError(f'Invalid label: {p}')
            self.labels.append(torch.tensor([int(x) for x in label], dtype=torch.float32))
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        im = cv2.imdecode(np.frombuffer(self.files[i].read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None: raise RuntimeError(f'Cannot read {self.files[i]}')
        if self.use_augmentation: im = augment(im)
        return preprocess(im), self.labels[i]


def evaluate(model, loader, device):
    model.eval()
    correct = torch.zeros(6, dtype=torch.long)
    tp = torch.zeros_like(correct); fp = torch.zeros_like(correct); fn = torch.zeros_like(correct)
    exact = n = 0
    with torch.inference_mode():
        for x,y in loader:
            pred = model(x.to(device)).sigmoid().cpu() >= .5
            truth = y.bool()
            match = pred == truth
            correct += match.sum(0); exact += match.all(1).sum().item(); n += len(y)
            tp += (pred & truth).sum(0); fp += (pred & ~truth).sum(0); fn += (~pred & truth).sum(0)
    return exact/n, correct.float()/n, tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--test', action='store_true', help='Evaluate the saved model only; do after final model selection.')
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Checkpoint path (relative to current folder)")
    args = parser.parse_args()
    if args.epochs < 1: parser.error("epochs must be positive")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BrailleCNN().to(device)
    path = args.output or BASE / ('braille_augmented.pth' if args.augment else 'braille_baseline.pth')
    path.parent.mkdir(parents=True, exist_ok=True)
    print('Augmentation:', args.augment and not args.test)
    print('Device:', device)
    if args.test:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        ds = DotDataset('test')
        exact, dots, tp, fp, fn = evaluate(model, DataLoader(ds,batch_size=32), device)
        print(f'Test: {len(ds)} images, exact cell accuracy: {exact:.1%}, mean dot accuracy: {dots.mean():.1%}')
        for i in range(6):
            print(f'Dot {i+1}: accuracy={dots[i]:.1%}, TP={tp[i]}, FP={fp[i]}, FN={fn[i]}')
        return
    train, val = DotDataset('train', args.augment), DotDataset('val')
    for name, ds in [('train',train),('val',val)]:
        pos = torch.stack(ds.labels).sum(0)
        print(name,len(ds),'positive per dot:',pos.int().tolist())
        if name == 'train' and ((pos==0)|(pos==len(ds))).any():
            raise RuntimeError('Each dot must have both positive and negative training examples.')
    tl = DataLoader(train,batch_size=16,shuffle=True); vl = DataLoader(val,batch_size=32)
    optim = torch.optim.Adam(model.parameters(),lr=.001)
    lossfn = nn.BCEWithLogitsLoss()
    best = (-1.,-1.)
    for epoch in range(args.epochs):
        model.train(); total=0.
        for x,y in tl:
            x,y=x.to(device),y.to(device)
            optim.zero_grad(); loss=lossfn(model(x),y); loss.backward(); optim.step(); total+=loss.item()*len(y)
        exact,dots,*_=evaluate(model,vl,device)
        score=(exact,dots.mean().item())
        if score>best:
            best=score; torch.save(model.state_dict(),path)
        print(f'Epoch {epoch+1:02d}: loss={total/len(train):.4f} val exact={exact:.1%} val dots={score[1]:.1%}')
    print('Saved:',path,'best validation exact:',f'{best[0]:.1%}')

if __name__ == '__main__': main()
