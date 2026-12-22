"""Step 2. Train Logistic Regression, Random Forest and MLP, and compare them on patients they never saw."""
import warnings; from pathlib import Path; warnings.filterwarnings('ignore')
HERE=Path(__file__).resolve().parent
import numpy as np,pandas as pd
from sklearn.neural_network import MLPClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit,GroupKFold; from sklearn.metrics import roc_auc_score,f1_score,precision_score,recall_score,accuracy_score,confusion_matrix
R=pd.read_pickle(HERE/'data/train.pkl')
def arr(mod):
    Q=[q for q in R if q[0]==mod]; return np.array([q[6] for q in Q],float),np.array([q[5] for q in Q]),np.array([q[2] for q in Q]),np.array([q[1] for q in Q]),np.array([q[4] for q in Q])
def mk(n,al,s=0): return {'Logistic Regression':lambda:make_pipeline(StandardScaler(),OneVsRestClassifier(LogisticRegression(max_iter=600,C=.3))),'Random Forest':lambda:RandomForestClassifier(300,min_samples_leaf=2,n_jobs=2,random_state=0),'MLP neural network':lambda:make_pipeline(StandardScaler(),MLPClassifier((128,64),alpha=al,max_iter=300,early_stopping=False,n_iter_no_change=12,tol=1e-4,random_state=s,learning_rate_init=1e-3))}[n]()
def pp(m,X):
    P=m.predict_proba(X); return np.stack([p[:,1] for p in P],1) if isinstance(P,list) else P
def thr(Y,P):
    T=[]
    for j in range(5):
        g=np.arange(.2,.86,.025); T.append(float(g[np.argmax([f1_score(Y[:,j],P[:,j]>=t) for t in g])]))
    return np.array(T)
def rep(Y,P,F):
    d={'per':[dict(accuracy=accuracy_score(Y[:,j],F[:,j]),precision=precision_score(Y[:,j],F[:,j],zero_division=0),recall=recall_score(Y[:,j],F[:,j]),f1=f1_score(Y[:,j],F[:,j]),auroc=roc_auc_score(Y[:,j],P[:,j]),cm=confusion_matrix(Y[:,j],F[:,j]).ravel().tolist()) for j in range(5)]}
    b,g=Y.any(1),F.any(1); d['gate']=dict(accuracy=float((b==g).mean()),recall=float(g[b].mean()),precision=float(b[g].mean()),spec=float((~g[~b]).mean()),n=len(b),bad=int(b.sum()))
    d['macro']={k:float(np.mean([q[k] for q in d['per']])) for k in('accuracy','precision','recall','f1','auroc')}; return d
def show(t,d,L=None):
    print(f"{t:34s} F1 {d['macro']['f1']:.3f} AUROC {d['macro']['auroc']:.3f} | gate acc {d['gate']['accuracy']:.3f} caught {d['gate']['recall']:.3f} good passed {d['gate']['spec']:.3f}")
    if L: print('   ',' '.join(f"{l}:{q['f1']:.2f}" for l,q in zip(L,d['per'])))
LX=['blur','exposure','position','cutoff','artefact']; LC=['noise','streak','metal','motion','window']; OUT={}
X,Y,G,S,K=arr('xray'); lab=K!='asis'
rng=np.random.default_rng(7); te=set()
for s in np.unique(S): u=np.unique(G[S==s]); rng.shuffle(u); te|=set(u[:round(len(u)*.25)])
T=np.array([g in te for g in G]); tr=np.where(~T&lab)[0]; ts=np.where(T&lab)[0]; a,v=next(GroupShuffleSplit(1,test_size=.2,random_state=0).split(tr,groups=G[tr])); a,v=tr[a],tr[v]
best=max([1e-3,.1,1,5],key=lambda al:roc_auc_score(Y[v],pp(mk('MLP neural network',al).fit(X[a],Y[a]),X[v]))); print('alpha',best,'patients train/test',len(set(G[tr])),len(te),'samples',len(tr),len(ts))
OUT['xray']={'cmp':{}}
for n in('Logistic Regression','Random Forest','MLP neural network'):
    m=mk(n,best).fit(X[a],Y[a]); th=thr(Y[v],pp(m,X[v])); P=pp(m,X[ts]); d=rep(Y[ts],P,P>=th); OUT['xray']['cmp'][n]=d; show('X new '+n,d,LX)
    if n[0]=='M':
        F=P>=th; OUT['xray'].update(P=P,Y=Y[ts],th=th,model=m,src=S[ts],split=(len(tr),len(ts),len(set(G[tr])),len(te)),asis=float((pp(m,X[T&~lab])>=th).any(1).mean()))
        for s in np.unique(S): q=S[ts]==s; show('   on '+s,rep(Y[ts][q],P[q],F[q]))
X,Y,G,S,K=arr('ct'); lab=K!='asis'; i=np.where(lab)[0]; OUT['ct']={'cmp':{}}
for n in('Logistic Regression','Random Forest','MLP neural network'):
  for al in ([1] if n[0]=='M' else [1]):
    P=np.zeros((len(X),5)); F=np.zeros((len(X),5),bool); TH=[]; fold=[]
    for a,b in GroupKFold(5).split(i,groups=G[i]):
        a,b=i[a],i[b]; Pv=np.zeros((len(a),5))
        for c,e in GroupKFold(4).split(a,groups=G[a]): Pv[e]=pp(mk(n,al).fit(X[a[c]],Y[a[c]]),X[a[e]])
        th=thr(Y[a],Pv); TH.append(th); m=mk(n,al).fit(X[a],Y[a]); P[b]=pp(m,X[b]); F[b]=P[b]>=th; fold.append(f1_score(Y[b],F[b],average='macro'))
        q=np.where(~lab&np.isin(G,G[b]))[0]; F[q]=pp(m,X[q])>=th
    d=rep(Y[i],P[i],F[i]); d['fold']=(float(np.mean(fold)),float(np.std(fold))); d['asis']=float(F[~lab].any(1).mean()); show(f'CT 5-fold {n} a={al}',d,LC); print('    folds',d['fold'],'asis flagged',d['asis'])
    if n not in OUT['ct']['cmp'] or d['macro']['auroc']>OUT['ct']['cmp'][n]['macro']['auroc']:
        OUT['ct']['cmp'][n]=d
        if n[0]=='M': OUT['ct'].update(P=P[i],Y=Y[i],F=F[i],th=np.mean(TH,0),alpha=al)
pd.to_pickle(OUT,HERE/'data/out.pkl')
