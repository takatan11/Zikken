"""Audit dataset without modifying any input file."""
import argparse, csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
BASE = Path(__file__).resolve().parent
SPLITS = ('train','val','test')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--min-width',type=int,default=48)
    p.add_argument('--min-height',type=int,default=70)
    args=p.parse_args()
    out=BASE/'dataset_report'; out.mkdir(exist_ok=True)
    issues=[]; counts={s:Counter() for s in SPLITS}; sheets=defaultdict(set); hashes=defaultdict(list); cells=defaultdict(list)
    actual_files=set(); tracked=set(); corrections=[]
    def flag(kind,path,detail): issues.append([kind,str(path),detail])
    for split in SPLITS:
        files=sorted((BASE/'dataset'/split).glob('*/*.png'))
        for f in files:
            rel=f.relative_to(BASE).as_posix(); actual_files.add(rel); sheets[f.parent.name].add(split)
            label=f.stem.split('_')[0]
            if not re.fullmatch('[01]{6}',label): flag('INVALID_LABEL',rel,label); continue
            try: im=cv2.imdecode(np.frombuffer(f.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            except (OSError,cv2.error): im=None
            if im is None: flag('UNREADABLE',rel,'Cannot decode'); continue
            h,w=im.shape[:2]; counts[split][label]+=1
            if w<args.min_width or h<args.min_height: flag('SMALL_ROI',rel,f'{w}x{h}')
            digest=hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest(); hashes[digest].append((split,rel,label))
        if not files: flag('EMPTY_SPLIT',split,'Not ready for training/evaluation')
    for sheet,parts in sheets.items():
        if len(parts)>1: flag('SHEET_LEAK',sheet,','.join(sorted(parts)))
    for entries in hashes.values():
        if len(entries)>1:
            parts={s for s,_,_ in entries}; labels={l for _,_,l in entries}
            kind='DUPLICATE_ACROSS_SPLITS' if len(parts)>1 else 'DUPLICATE_PIXELS'
            flag(kind,entries[0][1],'; '.join(f for _,f,_ in entries))
            if len(labels)>1: flag('CONFLICTING_LABELS',entries[0][1],str(sorted(labels)))
    for f in sorted((BASE/'raw_images').glob('*/*/*.json')):
        try:
            m=json.loads(f.read_text(encoding='utf-8')); cfg=m['config']; split=cfg['split']
            if m.get('status')!='complete': flag('RAW_NOT_REVIEWED',f.relative_to(BASE),m.get('status','unknown')); continue
            for c in m['cells']:
                if c.get('state')!='ok': continue
                rel=c.get('file'); label=c.get('label'); planned=c.get('planned_label'); source=c.get('source_cell'); sheet=cfg.get('source_sheet')
                if not rel: flag('MISSING_FILE_REF',f.relative_to(BASE),'Accepted cell'); continue
                tracked.add(rel)
                if rel not in actual_files: flag('MISSING_CROP',rel,'Referenced by metadata')
                if Path(rel).stem.split('_')[0]!=label: flag('METADATA_LABEL_MISMATCH',rel,str(label))
                if sheet is not None and source is not None:
                    cells[(sheet,source)].append((split,rel))
                    if planned is not None and planned!=label: corrections.append([sheet,source,planned,label,rel])
        except (ValueError,KeyError,TypeError,OSError) as e: flag('BAD_METADATA',f.relative_to(BASE),str(e))
    for (sheet,cell), entries in cells.items():
        if len(entries)>1: flag('REPEATED_PHYSICAL_CELL',f'{sheet}:{cell}','; '.join(f for _,f in entries))
        if len({s for s,_ in entries})>1: flag('PHYSICAL_CELL_LEAK',f'{sheet}:{cell}','Across splits')
    for rel in sorted(actual_files-tracked): flag('NO_BATCH_METADATA',rel,'Legacy/manual image or missing metadata; verify labels')
    def write(name, header, rows):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f); writer.writerow(header); writer.writerows(rows)
    patterns=[format(i,'06b') for i in range(64)]
    write('pattern_counts.csv',['label',*SPLITS],[[l,*[counts[s][l] for s in SPLITS]] for l in patterns])
    write('issues.csv',['type','path','detail'],issues)
    write('corrections.csv',['sheet','cell','planned','actual','file'],corrections)
    for s in SPLITS:
        c=counts[s]; n=sum(c.values()); pos=[sum(v for l,v in c.items() if l[i]=='1') for i in range(6)]
        print(f'{s}: {n} readable labelled images; patterns {len(c)}/64; blank {c["000000"]}; positive dots {pos}')
        if s=='train' and n and any(x in (0,n) for x in pos): print('WARNING: each dot needs positive AND negative examples.')
    print('Distinct source cells:',len(cells),'Corrections:',len(corrections))
    print('Issues:',dict(Counter(x[0] for x in issues)))
    print('Reports:',out)
if __name__=='__main__': main()
