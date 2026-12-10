"""Independent translation of Lee & Ren2026 equations13,14,17.

Fixed scalar predictor only. A batch's empirical FDP is not conditional
accepted-pair risk and is not itself a population FDR estimate.
"""
import numpy as np

def ebh(e,alpha):
 e=np.asarray(e,float);M=len(e);order=np.argsort(-e,kind='stable');es=e[order];passing=np.flatnonzero(np.arange(1,M+1)*es>=M/alpha)
 return e>=es[passing[-1]] if len(passing) else np.zeros(M,bool)

def bh(p,alpha):
 p=np.asarray(p);M=len(p);ps=np.sort(p);passing=np.flatnonzero(ps<=alpha*np.arange(1,M+1)/M)
 return p<=ps[passing[-1]] if len(passing) else np.zeros(M,bool)

def scalar_pairs(p,y):
 i,j=np.triu_indices(len(p),1);dp=np.asarray(p)[i]-np.asarray(p)[j];return abs(dp),dp*(np.asarray(y)[i]-np.asarray(y)[j])<=0,i,j

def evalues(cal_p,cal_y,test_p,alpha):
 """Return raw and containment-adjusted e-values in original test-pair order."""
 cal_p=np.asarray(cal_p);cal_y=np.asarray(cal_y);test_p=np.asarray(test_p);m=len(test_p);assert m>=4 and len(cal_p)==len(cal_y)
 ci=np.arange(0,2*(len(cal_p)//2),2);cj=ci+1;n=len(ci);cg=abs(cal_p[ci]-cal_p[cj]);cw=(cal_p[ci]-cal_p[cj])*(cal_y[ci]-cal_y[cj])<=0
 i,j=np.triu_indices(m,1);g=abs(test_p[i]-test_p[j]);grid=np.unique(np.r_[0.,g,cg[cw]]);bad=np.sort(cg[cw]);C=len(bad)-np.searchsorted(bad,grid,side='right');sg=np.sort(g);total=len(g)-np.searchsorted(sg,grid,side='right');incident=np.stack([(m-1)-np.searchsorted(np.sort(abs(test_p[v]-np.delete(test_p,v))),grid,side='right') for v in range(m)])
 excluded=total[None]-incident[i]-incident[j]+(g[:,None]>grid[None]);assert (excluded>=0).all();ratio=(C[None]+1)/np.maximum(excluded,1)*((m-2)*(m-3)/2)/(n+1);ok=ratio<=alpha+1e-14;anyok=ok.any(1);ix=ok.argmax(1);threshold=np.where(anyok,grid[ix],np.inf);den=C[ix]+1;raw=np.where(g>threshold,(n+1)/den,0.)
 # Equation17: minimum e-value over intervals containing the current pair.
 order=np.argsort(test_p,kind='stable');rank=np.empty(m,int);rank[order]=np.arange(m);lo=np.minimum(rank[i],rank[j]);hi=np.maximum(rank[i],rank[j]);E=np.full((m,m),np.inf);E[lo,hi]=raw;contained=np.minimum.accumulate(np.minimum.accumulate(E,axis=0)[:,::-1],axis=1)[:,::-1];adjusted=contained[lo,hi];assert (adjusted<=raw+1e-12).all() and np.isfinite(adjusted).all()
 pvalues=(1+((cg[:,None]>=g[None])&cw[:,None]).sum(0))/(n+1)
 return dict(raw=raw,adjusted=adjusted,pvalues=pvalues,thresholds=threshold,i=i,j=j,gaps=g)

def literal_evalues(cal_p,cal_y,test_p,alpha):
 """Slow direct definitions for independent algorithm checks, small batches."""
 cp=np.asarray(cal_p);cy=np.asarray(cal_y);tp=np.asarray(test_p);m=len(tp);n=len(cp)//2;cg=np.array([abs(cp[2*k]-cp[2*k+1]) for k in range(n)]);cw=np.array([(cp[2*k]-cp[2*k+1])*(cy[2*k]-cy[2*k+1])<=0 for k in range(n)]);pairs=[(i,j) for i in range(m) for j in range(i+1,m)];E=[];thresholds=[]
 for i,j in pairs:
  others=[abs(tp[a]-tp[b]) for a,b in pairs if a not in [i,j] and b not in [i,j]];grid=sorted(set([0.,*cg[cw],*others]));T=float('inf')
  for t in grid:
   ratio=(1+sum(bool(b) and g>t for g,b in zip(cg,cw)))/max(sum(g>t for g in others),1)*len(others)/(n+1)
   if ratio<=alpha+1e-14:T=t;break
  thresholds.append(T);E.append((n+1)/(1+sum(bool(b) and g>T for g,b in zip(cg,cw))) if abs(tp[i]-tp[j])>T else 0.)
 adjusted=[]
 for i,j in pairs:
  low,high=sorted([tp[i],tp[j]]);adjusted.append(min(e for (a,b),e in zip(pairs,E) if min(tp[a],tp[b])<=low and max(tp[a],tp[b])>=high))
 return np.asarray(E),np.asarray(adjusted),np.asarray(thresholds)

def randomized_ebh_metrics(e,wrong,alpha,uniforms):
 """Use eBH change points; include ties, and integrate U exactly."""
 e=np.asarray(e);wrong=np.asarray(wrong);M=len(e);order=np.argsort(-e,kind='stable');es=e[order];cumulative=np.r_[0,np.cumsum(wrong[order])];B=alpha*np.arange(1,M+1)*es/M
 def sizes(U):
  passing=B[None]>=np.asarray(U)[:,None];index=np.max(np.where(passing,np.arange(1,M+1)[None],0),axis=1);cutoff=np.where(index>0,es[np.maximum(index-1,0)],np.inf);n=np.searchsorted(-es,-cutoff,side='right');n[index==0]=0;err=cumulative[n];return n,err
 n,err=sizes(uniforms);breaks=np.unique(np.r_[0.,np.clip(B,0,1),1.]);weights=np.diff(breaks);nn,ee=sizes((breaks[1:]+breaks[:-1])/2);expected=dict(certified_fraction=float(np.sum(weights*nn/M)),FDP=float(np.sum(weights*ee/np.maximum(nn,1))),n_certified=float(np.sum(weights*nn)),n_wrong=float(np.sum(weights*ee)),any_false_certificate=float(np.sum(weights*(ee>0))),randomization_expected=True)
 return expected,dict(U=np.asarray(uniforms),n_certified=n,n_wrong=err,FDP=err/np.maximum(n,1))
