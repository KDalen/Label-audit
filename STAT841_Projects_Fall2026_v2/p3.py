import json,time
import numpy as np
from sklearn.linear_model import Ridge
from common import *

COSTS=(.01,.05,.15)

def design(X,p):
    # All quantities are cheap information; no gyroscope or full prediction.
    return np.vstack([X,p.T,1-p.max(1)]).T

def outcomes(y,cheap,full,take,cost):
    fixed=(cheap!=y)&(full==y);harm=(cheap==y)&(full!=y)
    pred=np.where(take,full,cheap)
    return {'error':float(np.mean(pred!=y)),'request_rate':float(np.mean(take)),
            'error_plus_cost':float(np.mean(pred!=y)+cost*np.mean(take)),
            'requests':int(take.sum()),'corrected':int(np.sum(take&fixed)),
            'new_errors':int(np.sum(take&harm)),'missed_corrections':int(np.sum(~take&fixed))}

def topk(score,k,indices):
    out=np.zeros(len(score),bool);out[np.lexsort((indices,-score))[:k]]=True;return out

def run(args):
    rows=[];matched=[];patterns=[]
    d=load(3,'har_features.npz');groups=json.loads((ROOT/FOLDERS[3]/'data'/'subjects.json').read_text())
    original_indices=np.arange(len(d['y']))
    if args.split=='development':
        keep=~np.isin(d['subject'],groups['test'])
        original_indices=original_indices[keep]
        for name in ('X_acc','X_gyro'):d[name]=d[name][:,keep]
        for name in ('y','subject','official'):d[name]=d[name][keep]
    masks={k:np.isin(d['subject'],v) for k,v in groups.items()}
    Xa=d['X_acc'];Xf=np.vstack([Xa,d['X_gyro']]);y=d['y'];person=d['subject']
    start=time.perf_counter()
    cheap_model=classifier().fit(Xa[:,masks['classifier']].T,y[masks['classifier']])
    full_model=classifier().fit(Xf[:,masks['classifier']].T,y[masks['classifier']])
    # Standardization is estimated from classifier-training people only.
    scale=cheap_model[0];Z=scale.transform(Xa.T).T
    probs=cheap_model.predict_proba(Xa.T);cheap=probs.argmax(1);full=full_model.predict(Xf.T)
    gain=(cheap!=y).astype(int)-(full!=y).astype(int)
    features=design(Z,probs)
    fit=masks['policy_fit'];val=masks['validation'];ev=masks['test'] if args.split=='test' else val
    pooled=Ridge(alpha=10.).fit(features[fit],gain[fit])
    scores={'pooled_benefit':np.clip(pooled.predict(features),-1,1),'confidence':1-probs.max(1)}
    if args.include_student:
        s=student_module(3)
        state=s.fit(Z[:,fit].copy(),probs[fit].copy(),gain[fit].copy(),person[fit].copy())
        # fit() never sees validation/test labels or gyroscope features.
        raw=np.array([float(np.asarray(s.score(state,Z[:,j:j+1].copy(),probs[j:j+1].copy())).reshape(-1)[0])
                      for j in range(len(y))])
        if raw.shape!=(len(y),) or not np.isfinite(raw).all():raise ValueError('score must return one finite benefit per observation.')
        scores['student']=raw
    seconds=time.perf_counter()-start
    thresholds={}
    for cost in COSTS:
        candidates=np.r_[-np.inf,np.unique(np.quantile(scores['confidence'][val],np.linspace(0,1,101))),np.inf]
        losses=[outcomes(y[val],cheap[val],full[val],scores['confidence'][val]>t,cost)['error_plus_cost'] for t in candidates]
        # Deterministic tie: fewer acquisitions (largest threshold).
        best=np.flatnonzero(np.isclose(losses,np.min(losses),rtol=0,atol=1e-12))[-1]
        thresholds[str(cost)]=float(candidates[best])
        methods={'never':np.zeros(len(y),bool),'always':np.ones(len(y),bool),
                 'confidence':scores['confidence']>candidates[best],
                 'pooled_benefit':scores['pooled_benefit']>cost}
        if 'student' in scores:methods['student']=scores['student']>cost
        for name,take in methods.items():
            for subject in np.unique(person[ev]):
                mask=ev&(person==subject)
                rows.append({'cost':cost,'method':name,'subject':int(subject),'windows':int(mask.sum()),
                             'setup_seconds':seconds,**outcomes(y[mask],cheap[mask],full[mask],take[mask],cost)})
        # Offline explanatory comparison. It uses a whole person's score ordering
        # but no outcomes to select the requested windows. It never tunes policies.
        for target in ['pooled_benefit']+(['student'] if 'student' in scores else []):
            for subject in np.unique(person[ev]):
                mask=ev&(person==subject);ids=np.flatnonzero(mask);k=int(methods[target][mask].sum())
                for competitor in ['confidence','pooled_benefit']:
                    take=topk(scores[competitor][mask],k,ids)
                    matched.append({'cost':cost,'target_policy':target,'ranking':competitor,'subject':int(subject),
                        **outcomes(y[mask],cheap[mask],full[mask],take,cost)})
    for stage in ['policy_fit','validation']+(['test'] if args.split=='test' else []):
        for subject in groups[stage]:
            mask=person==subject
            patterns.append({'stage':stage,'subject':subject,'windows':int(mask.sum()),
                'cheap_error':float(np.mean(cheap[mask]!=y[mask])),
                'full_error':float(np.mean(full[mask]!=y[mask])),
                'correction_rate':float(np.mean(gain[mask]==1)),
                'harm_rate':float(np.mean(gain[mask]==-1))})
    write_csv(args.output/'count_matched_diagnostic.csv',matched)
    write_csv(args.output/'person_patterns.csv',patterns)
    (args.output/'confidence_thresholds.json').write_text(json.dumps(thresholds,indent=2))
    np.savez_compressed(args.output/'evaluation_predictions.npz',column_index=original_indices[ev],subject=person[ev],
        cheap=cheap[ev],full=full[ev],y=y[ev],pooled_score=scores['pooled_benefit'][ev],confidence_score=scores['confidence'][ev])
    print('P3',args.split,'done',flush=True)
    return rows
