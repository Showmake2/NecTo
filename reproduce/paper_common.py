"""Independent arithmetic checks used by the current-paper analysis.

Undefined values and tied ranks are preserved. This module does not load model
weights or invoke external predictors.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
def read(p):return pd.read_csv(p,float_precision='round_trip',keep_default_na=False,na_values=['','NA','NaN','nan'])
def plain(x):
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [plain(v) for v in x]
 if isinstance(x,(np.integer,)):return int(x)
 if isinstance(x,(np.bool_,)):return bool(x)
 if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
 return x
def js(p,x):Path(p).write_text(json.dumps(plain(x),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def csv(t,p):t.to_csv(p,index=False,encoding='utf-8-sig')
def metrics(y,s):
 y=np.asarray(y,float);s=np.asarray(s,float);good=np.isfinite(y)&np.isfinite(s);y=y[good];s=s[good];n=len(y)
 out=dict(n=n,SPCC=np.nan,NDCG_high_10=np.nan,NDCG_low_10=np.nan,reason='')
 if n<=2:out['reason']='n_le_2';return out
 if np.ptp(y)==0:out['reason']='constant_labels';return out
 if np.ptp(s)==0:out['reason']='constant_predictions'
 else:out['SPCC']=np.corrcoef(pd.Series(y).rank(),pd.Series(s).rank())[0,1]
 def ndcg(y,s):
  g=(y-y.min())/np.ptp(y);k=max(1,len(y)//10);d=1/np.log2(np.arange(k)+2)
  t=pd.DataFrame({'s':s,'g':g}).sort_values('s',ascending=False,kind='stable');v=t.groupby('s',sort=False).g.transform('mean').to_numpy()
  return np.dot(v[:k],d)/np.dot(np.sort(g)[::-1][:k],d)
 out['NDCG_high_10']=ndcg(y,s);out['NDCG_low_10']=ndcg(-y,-s);return out
def parity(a,b,keys,cols,tol=1e-11):
 a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index();assert a.index.equals(b.index),(len(a),len(b),keys)
 errors={}
 for c in cols:
  assert np.array_equal(a[c].isna(),b[c].isna()),c
  err=float(np.nanmax(np.abs(a[c]-b[c]))) if a[c].notna().any() else 0.;assert err<tol,(c,err);errors[c]=err
 return {'rows':len(a),'max_errors':errors}
