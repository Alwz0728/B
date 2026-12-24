"""Replay an official FAZ test split using the supplied inference adapters."""
import argparse, csv, importlib, io, zipfile
from pathlib import Path
from PIL import Image
import numpy as np
from b_models.faz import load_faz_image

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--model',required=True,choices=('nnunet','unet','unetplusplus','segformer_b2'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--png',action='store_true',help='Root contains verified pre-stacked images/*.png')
    args=p.parse_args()
    base=Path(__file__).resolve().parent
    task='octa500_3m_faz'
    with (base/'versions.csv').open(encoding='utf-8-sig') as f:
        r=next(r for r in csv.DictReader(f) if r['model_id']==args.model and r['task_id']==task)
    model=importlib.import_module('models.'+args.model+'.adapter').load_model(task_id=task,device=args.device)
    with zipfile.ZipFile(base/r['predictions']) as archive:
        counts=[]
        for sid in range(10451,10501):
            if args.png:
                with Image.open(args.root/'images'/f'{sid}.png') as im:
                    x=np.array(im)
            else:
                x=load_faz_image(args.root,sid)
            before=x.copy()
            y=model.predict(x,prompt=None)
            if not (y.shape==(304,304) and y.dtype==np.uint8 and np.isin(y,[0,1]).all() and np.array_equal(before,x)):
                raise ValueError(f'Prediction contract failed at {sid}')
            with Image.open(io.BytesIO(archive.read(f'{sid}.png'))) as im:
                counts.append(int(np.count_nonzero(np.array(im)!=y*255)))
    print(args.model,'cases',len(counts),'changed_pixels',sum(counts),'max_per_case',max(counts))

if __name__=='__main__':
    main()
