import json,time
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import train_test_split
from common import *

def fit_models(X,y):
    return [classifier().fit(X[8*s:8*(s+1)].T,y) for s in range(16)]

def probabilities(models,X):
    # sensor by observation by class; labels have been recoded as 0,...,5.
    return np.stack([m.predict_proba(X[8*s:8*(s+1)].T) for s,m in enumerate(models)])

def setup(X,y):
    a,b=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=841)
    hold=probabilities(fit_models(X[:,a],y[a]),X[:,b]).argmax(2)
    err=np.array([[np.mean(hold[s,y[b]==c]!=c) for c in range(6)] for s in range(16)])
    return fit_models(X,y),err,classifier().fit(X.T,y)

def choose_weights(method,source_error,history,student=None):
    if method=='uniform':return np.ones(16)/16
    if method=='source_weighted':return softmax(-3*source_error.mean(1))
    if method=='audited_loss':
        # Five source pseudo-observations per class, fixed in advance.
        errors=5*source_error.copy();counts=np.full(6,5.)
        for h in history:
            for c in range(6):
                mask=h['y']==c;counts[c]+=mask.sum()
                errors[:,c]+=np.sum(h['predictions'][:,mask]!=c,axis=1)
        return softmax(-3*(errors/counts).mean(1))
    return weights(student.weights(source_error.copy(),
        [{k:np.array(v,copy=True) for k,v in h.items()} for h in history]))

def controls(X,y,seed):
    rng=np.random.default_rng(seed+1000)
    ids=np.concatenate([rng.choice(np.flatnonzero(y==c),500 if c==0 else 100,replace=True) for c in range(6)])
    rng.shuffle(ids)
    perm=np.random.default_rng(seed).permutation(len(y));changed=X.copy();changed[:8]=X[:8,perm]
    return [('unchanged',X,y,np.arange(len(y))),('class_mix',X[:,ids],y[ids],ids),('sensor_permutation',changed,y,np.arange(len(y)))]

def run(args):
    rows=[];weight_rows=[]
    student=student_module(2) if args.include_student else None
    methods=['uniform','source_weighted','audited_loss']+(['student'] if student else [])
    d1=load(2,'batch1.npz');d2=load(2,'batch2.npz')
    if args.split=='development':
        Xs,ys=d1['X'],d1['y']
    else:Xs=np.column_stack([d1['X'],d2['X']]);ys=np.r_[d1['y'],d2['y']]
    start=time.perf_counter();models,source_error,all_model=setup(Xs,ys);setup_seconds=time.perf_counter()-start
    if args.split=='development':
        for seed in args.seeds:
            for name,X,y,original in controls(d2['X'],d2['y'],seed):
                probs=probabilities(models,X);preds=probs.argmax(2)
                ids=np.random.default_rng(seed+2000).choice(np.unique(original),30,replace=False)
                audit=np.array([np.flatnonzero(original==i)[0] for i in ids]);mask=~np.isin(original,ids)
                history=[{'y':y[audit],'predictions':preds[:,audit]}]
                np.savez_compressed(args.output/f'control_{name}_{seed}.npz',original_ids=original,audit_positions=audit,
                    evaluation_mask=mask,pre_audit_sensor_predictions=preds)
                for method in methods:
                    for phase,h in [('before_feedback',[]),('after_feedback',history)]:
                        w=choose_weights(method,source_error,h,student)
                        pred=np.einsum('s,snc->nc',w,probs).argmax(1)
                        rows.append({'seed':seed,'control':name,'method':method,'phase':phase,'evaluated':int(mask.sum()),
                            'setup_seconds':setup_seconds,**metrics(y[mask],pred[mask],range(6))})
                        weight_rows.append({'seed':seed,'control':name,'method':method,'phase':phase,**{f'sensor_{s+1}':w[s] for s in range(16)}})
                for method,model in [('fixed_all_sensor',all_model),
                    ('updated_all_sensor',classifier().fit(np.column_stack([Xs,X[:,audit]]).T,np.r_[ys,y[audit]]))]:
                    rows.append({'seed':seed,'control':name,'method':method,'phase':'after_feedback','evaluated':int(mask.sum()),
                        'setup_seconds':setup_seconds,**metrics(y[mask],model.predict(X[:,mask].T),range(6))})
            print('P2 development',seed,'done',flush=True)
    else:
        streams=json.loads((ROOT/FOLDERS[2]/'data'/'audit_streams.json').read_text())
        # Predictions of every sensor are fixed before any audit feedback.
        batches={t:load(2,f'batch{t}.npz') for t in range(3,11)}
        probs={t:probabilities(models,batches[t]['X']) for t in batches}
        for seed in args.seeds:
            history=[];Xu=Xs.copy();yu=ys.copy();updated=all_model
            for t,d in batches.items():
                y=d['y'];X=d['X'];pr=probs[t]
                for method in methods:
                    start=time.perf_counter();w=choose_weights(method,source_error,history,student)
                    pred=np.einsum('s,snc->nc',w,pr).argmax(1)
                    rows.append({'seed':seed,'batch':t,'method':method,'audited_labels_available':30*(t-3),
                        'decision_seconds':time.perf_counter()-start,'setup_seconds':setup_seconds,**metrics(y,pred,range(6))})
                    weight_rows.append({'seed':seed,'batch':t,'method':method,**{f'sensor_{s+1}':w[s] for s in range(16)}})
                for method,model in [('fixed_all_sensor',all_model),('updated_all_sensor',updated)]:
                    rows.append({'seed':seed,'batch':t,'method':method,'audited_labels_available':30*(t-3),
                        'setup_seconds':setup_seconds,**metrics(y,model.predict(X.T),range(6))})
                # Only here, after predictions have been committed, are labels revealed.
                if t<10:
                    audit=np.array(streams[str(seed)][str(t)],dtype=int)
                    history.append({'y':y[audit].copy(),'predictions':pr.argmax(2)[:,audit].copy()})
                    Xu=np.column_stack([Xu,X[:,audit]]);yu=np.r_[yu,y[audit]]
                    updated=classifier().fit(Xu.T,yu)
                    np.savez_compressed(args.output/f'audit_{seed}_{t}.npz',indices=audit,
                        pre_audit_sensor_predictions=pr.argmax(2)[:,audit],revealed_y=y[audit])
            print('P2 chronological',seed,'done',flush=True)
    write_csv(args.output/'sensor_weights.csv',weight_rows)
    return rows
