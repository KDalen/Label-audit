"""Fixed-family baseline certificates. Population calculations are evaluation-only."""
import numpy as np
from scipy.special import logit
from scipy.stats import beta,norm
from common import *

THRESHOLDS=np.array([(a,b) for a in np.linspace(.5,.95,10) for b in np.linspace(.5,.95,10)])
ALPHA=.1
DELTA=.05
TARGETS=(.25,.95)

def empirical(p,y,thresholds=THRESHOLDS):
    pred=(p>=.5).astype(int)
    accept=np.where(pred[None,:]==0,1-p[None,:]>=thresholds[:,0,None],p[None,:]>=thresholds[:,1,None])
    c=[];e=[];n=[]
    for label in (0,1):
        mask=y==label;n.append(int(mask.sum()))
        c.append(accept[:,mask].sum(1));e.append((accept[:,mask]&(pred[mask]!=label)).sum(1))
    return np.array(c).T,np.array(e).T,np.array(n)

def intervals(count,n,total,delta=DELTA,kind='binomial'):
    phat=count/n
    if kind=='hoeffding':
        eps=np.sqrt(np.log(2*total/delta)/(2*n))
        return np.maximum(0,phat-eps),np.minimum(1,phat+eps)
    tail=delta/(2*total)
    lo=beta.ppf(tail,np.maximum(count,1),n-count+1)
    hi=beta.ppf(1-tail,count+1,np.maximum(n-count,1))
    lo=np.where(count==0,0,lo);hi=np.where(count==n,1,hi)
    return lo,hi

def bounds(p,y,kind='binomial'):
    c,e,n=empirical(p,y)
    # 100 rules x 2 classes x 2 events = 400 two-sided intervals.
    lc,uc=intervals(c,n,4*len(THRESHOLDS),kind=kind)
    le,ue=intervals(e,n,4*len(THRESHOLDS),kind=kind)
    return lc,uc,le,ue

def envelope(lc,uc,le,ue,left,right):
    mix=np.array([[1-left,left],[1-right,right]]).T
    lower_c=lc@mix;upper_c=uc@mix
    upper_e=ue@mix;lower_e=le@mix
    safe=np.all((lower_c>0)&(upper_e<=ALPHA*lower_c),axis=1)
    possible=np.all((upper_c>0)&(lower_e<=ALPHA*upper_c),axis=1)
    guaranteed=lower_c.min(1);optimistic=upper_c.min(1)
    chosen=int(np.argmax(np.where(safe,guaranteed,-1))) if safe.any() else -1
    low=float(guaranteed[chosen]) if chosen>=0 else 0.
    high=float(optimistic[possible].max()) if possible.any() else 0.
    return low,high,chosen

def population(model,mu):
    # Exact probabilities for the documented Gaussian generator and fixed
    # fitted linear logit. This is a diagnostic, never a selection input.
    scaler,lr=model[0],model[1]
    w=lr.coef_[0]/scaler.scale_;b=lr.intercept_[0]-w@scaler.mean_;sd=np.linalg.norm(w)
    c=np.empty((len(THRESHOLDS),2));e=c.copy()
    for label in (0,1):
        mean=b+(2*label-1)*(w@mu)
        low=norm.cdf((logit(1-THRESHOLDS[:,0])-mean)/sd)
        high=norm.sf((logit(THRESHOLDS[:,1])-mean)/sd)
        c[:,label]=low+high;e[:,label]=high if label==0 else low
    return c,e

def run(args):
    rows=[];diagnostics=[];student=student_module(4) if args.include_student else None
    for seed in args.seeds:
        d=load(4,f'gaussian_{seed}.npz')
        model=classifier().fit(d['X_train'].T,d['y_train'])
        source='development' if args.split=='development' else 'calibration'
        y=d['y_'+source];p=model.predict_proba(d['X_'+source].T)[:,1]
        rng=np.random.default_rng(seed+4000)
        ids=[rng.permutation(np.flatnonzero(y==c)) for c in (0,1)]
        tc,te=population(model,d['mu'])
        # Large independent pool remains an empirical check, not a population oracle.
        check='development_check' if args.split=='development' else 'test'
        tp=model.predict_proba(d['X_'+check].T)[:,1]
        test_c,test_e,test_n=empirical(tp,d['y_'+check]);test_c=test_c/test_n;test_e=test_e/test_n
        for n in (200,500,1500):
            use=np.concatenate([x[:n] for x in ids]);methods={k:bounds(p[use],y[use],k) for k in ('hoeffding','binomial')}
            if student:
                bnd=student.bounds(p[use].copy(),y[use].copy(),THRESHOLDS.copy(),DELTA)
                if len(bnd)!=4:raise ValueError('Return lower_accept, upper_accept, lower_error, upper_error.')
                bnd=tuple(np.asarray(x,float) for x in bnd)
                if any(x.shape!=(100,2) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1) for x in bnd):raise ValueError('Each bound must be a finite 100 by 2 probability array.')
                if np.any(bnd[0]>bnd[1]) or np.any(bnd[2]>bnd[3]):raise ValueError('Lower bounds exceed upper bounds.')
                methods['student']=bnd
            for method,bnd in methods.items():
                for center in (.3,.5,.7):
                    for width in (0.,.1,.2):
                        left,right=center-width/2,center+width/2
                        low,high,chosen=envelope(*bnd,left,right)
                        mix=np.array([[1-left,left],[1-right,right]]).T
                        pop_opt=envelope(tc,tc,te,te,left,right)[0]
                        for target in TARGETS:
                            status='certified_feasible' if low>=target else ('ruled_out_in_family' if high<target else 'unresolved')
                            rows.append({'seed':seed,'per_class_calibration':n,'method':method,'prior_center':center,
                                'prior_width':width,'coverage_target':target,'lower_coverage':low,'upper_coverage':high,
                                'status':status,'chosen_rule':chosen,'delta_per_setting':DELTA})
                        if chosen>=0:
                            popcov=tc[chosen]@mix;poperr=(te[chosen]@mix)/popcov
                            ecov=test_c[chosen]@mix;eer=np.divide(test_e[chosen]@mix,ecov,out=np.full(2,np.nan),where=ecov>0)
                        else:popcov=np.zeros(2);poperr=np.full(2,np.nan);ecov=popcov;eer=poperr
                        diagnostics.append({'seed':seed,'per_class_calibration':n,'method':method,'prior_center':center,
                            'prior_width':width,'exact_population_optimum_in_family':pop_opt,
                            'chosen_population_coverage':float(min(popcov)),'chosen_population_worst_error':float(max(poperr)),
                            'chosen_test_coverage':float(min(ecov)),'chosen_test_worst_error':float(max(eer))})
            np.savez_compressed(args.output/f'calibration_{seed}_{n}.npz',indices=use,thresholds=THRESHOLDS)
        print('P4',seed,'done',flush=True)
    write_csv(args.output/'evaluation_only_population_check.csv',diagnostics)
    return rows
