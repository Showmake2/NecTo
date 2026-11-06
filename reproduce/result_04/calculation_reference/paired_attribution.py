"""Frozen paired-log-odds/Shapley algebra on supplied state cubes; no inference."""
import itertools
import numpy as np
from scipy.special import logsumexp
def marginal(v):
 # v: view x discrete state; first state is WT, final state is full MUT.
 lp=v-logsumexp(v,axis=1,keepdims=True);pooled=logsumexp(lp,axis=0)-np.log(v.shape[0]);return float(pooled[-1]-pooled[0])


def attribution(v):
 # v: view x three components x state; exact Shapley, no score fitting.
 vals={bits:marginal(v[:,list(bits)].sum(1)) if bits else 0. for n in range(4) for bits in itertools.combinations(range(3),n)}
 out=np.zeros(3)
 for order in itertools.permutations(range(3)):
  before=()
  for k in order:
   after=tuple(sorted((*before,k)));out[k]+=(vals[after]-vals[before])/6;before=after
 assert abs(out.sum()-vals[(0,1,2)])<1e-9
 return out


def pool_cubes(cubes):
 # shape view,environment,component,state; components field/interface/intra
 potentials=cubes.sum(2);ifg=np.stack([cubes[:,0,1],cubes[:,0,0]-cubes[:,1,0]-cubes[:,2,0],cubes[:,0,2]-cubes[:,1,2]-cubes[:,2,2]],axis=1)
 d=potentials[:,0]-potentials[:,1]-potentials[:,2];assert np.max(abs(d-ifg.sum(1)))<1e-8
 cycle=marginal(d);env=np.array([marginal(potentials[:,k]) for k in range(3)]);mean=float((d[:,-1]-d[:,0]).mean());ends=marginal(d[:,[0,-1]])
 shap=attribution(ifg);nested=np.stack([attribution(cubes[:,k]) for k in range(3)]);nested_ifg=np.array([nested[0,1],nested[0,0]-nested[1,0]-nested[2,0],nested[0,2]-nested[1,2]-nested[2,2]])
 assert abs(nested_ifg.sum()-(env[0]-env[1]-env[2]))<1e-8 and abs(shap.sum()-cycle)<1e-8
 assert np.max(abs(cubes[:,1:,1]))<1e-10
 errors={'reverse':abs(marginal(d[:,::-1])+cycle),'duplicate':abs(marginal(np.stack([d[0],d[0]]))-(d[0,-1]-d[0,0])),'offset':abs(marginal(d+np.array([[731.],[-529.]]))-cycle),'view_order':abs(marginal(d[::-1])-cycle),'zero':abs(marginal(np.zeros_like(d)))}
 assert max(errors.values())<1e-9,errors
 if d.shape[1]>2:
  permutation=[0]+list(range(d.shape[1]-2,0,-1))+[d.shape[1]-1];assert abs(marginal(d[:,permutation])-cycle)<1e-9
 return dict(cycle_first=cycle,environment_first=float(env[0]-env[1]-env[2]),score_mean=mean,endpoint_choice=ends),dict(cycle_I=shap[0],cycle_F=shap[1],cycle_G=shap[2],env_C=env[0],env_A=env[1],env_B=env[2],env_I=nested_ifg[0],env_F=nested_ifg[1],env_G=nested_ifg[2]),errors

