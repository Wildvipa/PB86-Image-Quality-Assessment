"""Step 1. Download the public datasets, then build the training samples.

git clone --depth 1 https://github.com/ieee8023/covid-chestxray-dataset data/cxr
git clone --depth 1 https://github.com/agchung/Actualmed-COVID-chestxray-dataset data/act
git clone --depth 1 https://github.com/agchung/Figure1-COVID-chestxray-dataset data/fig
python build_samples.py
"""
import sys,time,glob; from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import numpy as np,pandas as pd,qcore,defects as D
from PIL import Image; from multiprocessing import Pool; from itertools import combinations
B=str(HERE/'data')+'/'
def load(f): 
    im=Image.open(f)
    if im.mode in('I;16','I'): a=np.asarray(im,float); a=a/a.max()
    else: a=np.asarray(im.convert('L'),np.float32)/255
    return D.fit(a.astype(np.float32))
def rows():
    m=pd.read_csv(B+'cxr/metadata.csv'); x=m[(m.modality=='X-ray')&(m['view']!='L')&(m.folder=='images')]; c=m[(m.modality=='CT')&(m.folder=='images')]; act=pd.read_csv(B+'act/metadata.csv')
    L=[(B+'cxr/images/'+f,'xray','covid','c'+str(p)) for f,p in zip(x.filename,x.patientid)]+[(B+'act/images/'+f,'xray','actualmed','a'+str(p)) for f,p in zip(act.imagename,act.patientid)]+[(f,'xray','figure1','f'+f.split('/')[-1][:11]) for f in sorted(glob.glob(B+'fig/images/*'))]
    return L+[(B+'cxr/images/'+f,'ct','covid','c'+str(p)) for f,p in zip(c.filename,c.patientid)]
def work(t):
    i,(f,mod,src,pid)=t; r=np.random.default_rng(1000+i); a=load(f); K=D.XR if mod=='xray' else D.CT; P=list(combinations(K,2))
    if mod=='xray': S=[['asis'],[],[]]+[[k] for k in K]+[list(P[j]) for j in r.choice(len(P),2,replace=False)]+[[K[r.integers(5)]]]
    else: S=[['asis']]+[[]]*9+[[k] for k in K for _ in range(5)]+[list(P[j]) for j in r.choice(len(P),7,replace=False)]
    o=[]
    for ds in S:
        b=a if ds==['asis'] else D.make(a,ds,mod,r); o.append((mod,src,pid,f,'asis' if ds==['asis'] else '+'.join(ds) or 'clean',[int(k in ds) for k in K],qcore.features(qcore.resize_area(b)).astype(np.float32)))
    return o
if __name__=='__main__':
    L=rows(); print(len(L)); t=time.time()
    with Pool(2) as p: R=[q for z in p.imap(work,list(enumerate(L)),4) for q in z]
    pd.to_pickle(R,str(HERE/'data/train.pkl')); print(len(R),time.time()-t)
