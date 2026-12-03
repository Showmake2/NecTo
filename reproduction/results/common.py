from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

def read(p,**kwargs):
    return pd.read_csv(p,float_precision='round_trip',**kwargs)

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def save(frame,out,name):
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/name,index=False)

def spcc(y,s):
    y=np.asarray(y,float);s=np.asarray(s,float)
    if len(y)<=2 or not np.isfinite(y).all() or not np.isfinite(s).all() or np.ptp(y)==0 or np.ptp(s)==0:return np.nan
    return float(pd.Series(y).rank(method='average').corr(pd.Series(s).rank(method='average')))

def weighted_correlations(frame,methods,group='group',label='y'):
    rows=[]
    for name,g in frame.groupby(group,sort=True):
        for m in methods:rows.append(dict(background=name,method=m,n=len(g),SPCC=spcc(g[label],g[m])))
    table=pd.DataFrame(rows)
    summary=[]
    for m,g in table.groupby('method',sort=False):
        good=g[np.isfinite(g.SPCC)]
        summary.append(dict(method=m,weighted_SPCC=float(np.average(good.SPCC,weights=good.n)),backgrounds=len(good),observations=int(good.n.sum())))
    return table,pd.DataFrame(summary).sort_values('weighted_SPCC',ascending=False).reset_index(drop=True)

def scatter_stats(points):
    return dict(observations=len(points),PCC_z=float(np.corrcoef(points.T)[0,1]),RMSE_z=float(np.sqrt(np.mean((points[:,0]-points[:,1])**2))))

def simple_plot(frame,x,ys,path,ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,3.8))
    for y in ys:ax.plot(frame[x],frame[y],marker='o',markersize=3,label=y)
    ax.set_xlabel(x);ax.set_ylabel(ylabel)
    if len(ys)>1:ax.legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)
