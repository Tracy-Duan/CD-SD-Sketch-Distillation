from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request
from urllib.parse import quote
from pathlib import Path
from PIL import Image
import csv,io,json,sys,time
import numpy as np

with Path(__file__).with_name('doodle-shared-125-classes.csv').open(encoding='utf-8-sig') as labels:
    LABELS=list(csv.DictReader(labels))
CATS=[r['QuickDraw 标签'] for r in LABELS]
TU_LABELS={int(r['TU-Berlin 镜像标签编号']):r['QuickDraw 标签'] for r in LABELS}
assert len(CATS)==len(set(CATS))==len(TU_LABELS)==125
DATA = Path('data')
BASE = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
def ink(im):
    if im.mode in ('P','RGBA','LA'):
        rgba=im.convert('RGBA')
        im=Image.alpha_composite(Image.new('RGBA',im.size,'white'),rgba)
    a=np.asarray(im.convert('L'))
    border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    if np.median(border)>127: a=255-a
    yy,xx=np.where(a>24)
    if not len(yy): return np.zeros((28,28),np.uint8)
    b=Image.fromarray(a[yy.min():yy.max()+1,xx.min():xx.max()+1])
    w,h=b.size
    d=(max(1,round(w*24/max(w,h))),max(1,round(h*24/max(w,h))))
    b=b.resize(d,Image.Resampling.BOX)
    out=Image.new('L',(28,28))
    out.paste(b,((28-d[0])//2,(28-d[1])//2))
    return np.asarray(out)
def get(url,start,end):
    for i in range(5):
        try:
            with urlopen(Request(url,headers={'Range':f'bytes={start}-{end}'}),timeout=16) as req:
                if req.status != 206 or not req.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError(f'unexpected HTTP range response {req.status}')
                raw=req.read()
                if len(raw)!=end-start+1: raise ValueError('Incomplete byte range')
                return raw
        except Exception:
            if i==4: raise
            time.sleep(i+1)
def quick(name):
    out=DATA/f'quick-{name}.npy'
    if out.exists(): return
    previous=Path('../data')/out.name
    if previous.exists():
        np.save(out,np.load(previous,mmap_mode='r')[:1200])
        print('reused',out,flush=True)
        return
    url=BASE+quote(name)+'.npy'
    fp=io.BytesIO(get(url+'?doodlepilot=hdr',0,255))
    version=np.lib.format.read_magic(fp)
    assert version==(1,0), version
    (n,d),order,dtype=np.lib.format.read_array_header_1_0(fp)
    assert d==784 and not order and dtype==np.uint8
    offset=fp.tell()
    rng=np.random.default_rng(123)
    arr=[]
    for lo,hi in ((0, n//3),):
        idx=int(rng.integers(lo,hi-1500))
        start=offset+idx*d
        a=np.frombuffer(get(url+f'?doodlepilot={idx}',start,start+1200*d-1),dtype=np.uint8).reshape(-1,28,28)
        arr.extend(ink(Image.fromarray(x)) for x in a)
    np.save(out,np.asarray(arr))
    print(out, len(arr),flush=True)
def berlin():
    import pyarrow.parquet as pq
    files=sorted(DATA.glob('tu-*.parquet'))
    assert len(files)==3, files
    data={c:[] for c in CATS if not (DATA/f'tu-{c}.npy').exists()}
    if not data: return
    for path in files:
        pf=pq.ParquetFile(path)
        selected={i:c for i,c in TU_LABELS.items() if c in data}
        for group in pf.iter_batches(batch_size=128,columns=['image','label']):
            ig=group.column('image')
            for j,y in enumerate(group.column('label').to_pylist()):
                if y in selected:
                    pic=ig[j].as_py()
                    data[selected[y]].append(ink(Image.open(io.BytesIO(pic['bytes']))))
    for c,a in data.items():
        assert len(a)>=75,(c,len(a))
        np.save(DATA/f'tu-{c}.npy',np.asarray(a))
        print(c,len(a),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='quick':
        with ThreadPoolExecutor(max_workers=24) as ex: list(ex.map(quick,CATS))
    else: berlin()
