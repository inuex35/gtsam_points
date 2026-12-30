#!/usr/bin/env python3
"""Prepare 184 KITTI odometry 07 scans for the CPU iSAM2 benchmark.

Requires numpy and scipy. Fetches only selected ZIP records over HTTP Range;
does not download the entire 85 GB Velodyne archive. See the KITTI
noncommercial data license at https://www.cvlibs.net/datasets/kitti/.
"""
import concurrent.futures as cf, io, urllib.request, zipfile, zlib, struct, time, pathlib, sys, numpy as np
from scipy.spatial.transform import Rotation
URL='https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip'
with urllib.request.urlopen(urllib.request.Request(URL,method='HEAD'),timeout=30) as response:
    N=int(response.headers['Content-Length'])
def fetch(start,end):
    for i in range(4):
        try:
            q=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(q,timeout=45) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{N}':
                    raise RuntimeError('unexpected range response')
                b=r.read()
                if len(b)!=end-start+1: raise RuntimeError('short read')
                return b
        except Exception as e:
            if i==3: raise
            time.sleep(i+1)
class RangeZip(io.RawIOBase):
    def __init__(self): self.pos=0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self,o,w=0):
        self.pos=(0 if w==0 else self.pos if w==1 else N)+o
        return self.pos
    def read(self,n=-1):
        if n==-1:n=N-self.pos
        n=min(n,N-self.pos)
        if n<=0:return b''
        b=fetch(self.pos,self.pos+n-1);self.pos+=n;return b
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'kitti07-large')
p.mkdir(parents=True,exist_ok=True)
for name in ('poses','calib'):
    path=p/f'{name}.zip'
    if not path.exists():
        url=URL.replace('velodyne',name)
        with urllib.request.urlopen(url,timeout=60) as r:
            raw=r.read()
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.rename(path)
with zipfile.ZipFile(p/'poses.zip') as z:
    poses=np.loadtxt(z.open('dataset/poses/07.txt')).reshape(-1,3,4)
with zipfile.ZipFile(p/'calib.zip') as z:
    calib=z.read('dataset/sequences/07/calib.txt').decode()
tr=np.array([float(x) for x in next(l for l in calib.splitlines() if l.startswith('Tr:')).split()[1:]]).reshape(3,4)
def h(x):
    return np.vstack([x,[0,0,0,1]])
T=np.array([h(x)@h(tr) for x in poses])
T=np.linalg.inv(T[0])@T
ids=list(range(0,len(T),6))
(p/'graph.txt').write_text(''.join('v%d %s\n'%(i,' '.join(f'{x:.12g}' for x in [*T[k,:3,3],*Rotation.from_matrix(T[k,:3,:3]).as_quat()])) for i,k in enumerate(ids)))
(p/'frame_ids.txt').write_text('\n'.join(map(str,ids))+'\n')
def complete(item):
    i,_=item
    path=p/f'{i:06d}'/'points.bin'
    return path.exists() and path.stat().st_size>0 and path.stat().st_size%12==0
pending=[item for item in enumerate(ids) if not complete(item)]
print('Selected',len(ids),'frames;',len(pending),'missing',flush=True)
infos={}
if pending:
    with zipfile.ZipFile(RangeZip()) as z:
        infos={k:z.getinfo(f'dataset/sequences/07/velodyne/{k:06d}.bin') for _,k in pending}
def download(item):
    i,k=item
    d=p/f'{i:06d}';d.mkdir(exist_ok=True)
    path=d/'points.bin'
    if path.exists() and path.stat().st_size>0 and path.stat().st_size%12==0:return i,path.stat().st_size//12
    info=infos[k]
    b=fetch(info.header_offset,min(info.header_offset+info.compress_size+4095,N-1))
    assert b[:4]==b'PK\x03\x04'
    n,m=struct.unpack_from('<HH',b,26); off=30+n+m
    c=b[off:off+info.compress_size]
    assert len(c)==info.compress_size
    raw=zlib.decompress(c,-15) if info.compress_type==8 else c
    assert len(raw)==info.file_size and zlib.crc32(raw)==info.CRC
    pts=np.frombuffer(raw,dtype='<f4').reshape(-1,4)[::16,:3].copy()
    pts=pts[np.isfinite(pts).all(axis=1)]
    tmp=path.with_suffix('.tmp');pts.tofile(tmp);tmp.rename(path)
    return i,len(pts)
with cf.ThreadPoolExecutor(max_workers=8) as e:
    fs=[e.submit(download,x) for x in pending]
    for j,f in enumerate(cf.as_completed(fs),1):
        idx,n=f.result()
        if j%10==0 or j==len(fs):print('downloaded',j,'/',len(fs),'last',idx,n,flush=True)
print('complete',flush=True)
