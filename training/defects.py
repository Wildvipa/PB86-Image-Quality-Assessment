"""Adds known quality defects to real scans (grey float images in [0,1])."""
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, shift, convolve1d, zoom
from skimage.draw import line_aa, disk
from skimage.transform import radon, iradon, resize
XR=['blur','exposure','position','cutoff','artefact']; CT=['noise','streak','metal','motion','window']
def fit(a,m=512):
    k=m/max(a.shape); return resize(a,(max(8,round(a.shape[0]*k)),max(8,round(a.shape[1]*k))),anti_aliasing=k<1,order=1).astype(np.float32) if k!=1 else a
def mild(a,r):
    a=np.clip(a**r.uniform(.92,1.08)*r.uniform(.95,1.05)+r.uniform(-.02,.02),0,1)
    if r.random()<.5: a=rotate(a,r.uniform(-2.5,2.5),reshape=False,order=1,mode='nearest')
    if r.random()<.5: a=np.clip(a+r.normal(0,.008,a.shape),0,1)
    return a.astype(np.float32)
def crop(a,r,lo,hi):
    f=r.uniform(lo,hi); h,w=a.shape; s=r.integers(4)
    return [a[int(h*f):],a[:int(h*(1-f))],a[:,int(w*f):],a[:,:int(w*(1-f))]][s]
def motion(a,r,lo,hi):
    n=int(r.integers(lo,hi)); k=np.ones(n)/n; return convolve1d(a,k,axis=int(r.integers(2)),mode='nearest')
def xray(a,d,r):
    if d=='blur': return gaussian_filter(a,r.uniform(1.8,6)) if r.random()<.4 else motion(a,r,7,34)
    if d=='exposure':
        m=r.integers(3)
        if m==0: return np.clip(.5+(a-a.mean())*r.uniform(.25,.45)+r.uniform(0,.25),0,1)
        if m==1: return np.clip(a*r.uniform(1.5,2)+r.uniform(.05,.2),0,1)
        return a**r.uniform(2.3,3.5)*r.uniform(.5,.8)
    if d=='position':
        an=r.choice([-1,1])*r.uniform(8,25); m=r.integers(3); b=np.clip(rotate(a,an,reshape=False,order=1,mode='constant' if m==0 else 'nearest'),0,1)
        if m==2: h,w=b.shape; f=r.uniform(.05,.12); b=b[int(h*f):int(h*(1-f)),int(w*f):int(w*(1-f))]
        return b
    if d=='cutoff': return crop(a,r,.24,.42)
    b=a.copy(); h,w=b.shape
    for _ in range(int(r.integers(2,6))):
        y,x=int(r.uniform(.2,.8)*h),int(r.uniform(.15,.85)*w); y2,x2=(0 if r.random()<.6 else h-1),int(r.uniform(0,1)*(w-1)); t=int(r.integers(1,3))
        for o in range(-t,t+1):
            rr,cc,v=line_aa(y,np.clip(x+o,0,w-1),y2,np.clip(x2+o,0,w-1)); b[rr,cc]=np.maximum(b[rr,cc],v*r.uniform(.8,1))
        rr,cc=disk((y,x),r.uniform(5,13),shape=b.shape); b[rr,cc]=r.uniform(.9,1)
    return b
def sq(a):
    n=max(a.shape); b=np.zeros((n,n),np.float32); o=[(n-s)//2 for s in a.shape]; b[o[0]:o[0]+a.shape[0],o[1]:o[1]+a.shape[1]]=a; return b,o
def ct(a,d,r):
    if d=='noise':
        n=r.normal(0,1,a.shape); n=gaussian_filter(n,r.uniform(0,.9)); n/=n.std(); return np.clip(a+n*r.uniform(.07,.18),0,1)
    if d=='streak':
        b,o=sq(a); m=256; s=resize(b,(m,m),anti_aliasing=True); th=np.linspace(0,180,int(r.integers(24,52)),endpoint=False)
        q=np.clip(iradon(radon(s,th,circle=False),th,circle=False,output_size=m),0,1); q=resize(q,b.shape,order=1); return q[o[0]:o[0]+a.shape[0],o[1]:o[1]+a.shape[1]].astype(np.float32)
    if d=='metal':
        h,w=a.shape; y,x=r.uniform(.3,.75)*h,r.uniform(.25,.75)*w; Y,X=np.mgrid[:h,:w]; R=np.hypot(Y-y,X-x)+1; T=np.arctan2(Y-y,X-x)
        k=int(r.integers(8,18)); ph=r.uniform(0,6.3,3); s=np.sin(k*T+ph[0])+.7*np.sin((k*2+1)*T+ph[1])+.5*np.sin((k*3+2)*T+ph[2])
        b=a+r.uniform(.22,.45)*s*np.exp(-R/(r.uniform(.18,.4)*max(h,w))); b[R<r.uniform(7,18)]=1; return np.clip(b,0,1)
    if d=='motion':
        g=np.zeros_like(a); n=int(r.integers(3,6)); amp=r.uniform(8,22); an=r.uniform(0,3.14)
        for t in np.linspace(-.5,.5,n): g+=shift(a,(np.sin(an)*amp*t,np.cos(an)*amp*t),order=1,mode='nearest')/n
        return np.clip(g,0,1)
    if r.random()<.6:
        c,w=r.uniform(.3,.7),r.uniform(.12,.3); return np.clip((a-c)/w+.5,0,1)
    return np.clip(r.uniform(.3,.7)+(a-a.mean())*r.uniform(.15,.35),0,1)
def make(a,ds,mod,r):
    a=mild(a,r)
    for d in ds: a=(xray if mod=='xray' else ct)(a,d,r)
    return np.clip(a,0,1).astype(np.float32)
