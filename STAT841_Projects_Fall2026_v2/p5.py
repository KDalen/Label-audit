import time
import numpy as np
from scipy.linalg import solve,eigh
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
from common import *

GAMMA=.35
LAMBDA=15.

def kernel(X,Y):return rbf_kernel(X.T,Y.T,gamma=GAMMA)

def nystrom(X,L):
    W=kernel(L,L);values,U=eigh(W);inverse=(U/np.sqrt(np.maximum(values,1e-10))).T
    return inverse@kernel(L,X),inverse

def run(args):
    rows=[];student=student_module(5) if args.include_student else None
    split='validation' if args.split=='development' else 'test'
    for seed in args.seeds:
        for scenario in ('easy_rare','hard_rare'):
            d=load(5,f'{scenario}_{seed}.npz');X=d['X_train'];y=d['y_train'];Xe=d['X_'+split];ye=d['y_'+split]
            n=len(y);target=2*y-1;w=np.array([n/(2*np.sum(y==c)) for c in y])
            start=time.perf_counter();K=kernel(X,X);kernel_seconds=time.perf_counter()-start;Ke=kernel(Xe,X)
            alpha=solve(K+np.diag(LAMBDA/w),target,assume_a='pos')
            full_score=Ke@alpha;full_pred=(full_score>=0).astype(int);full_seconds=time.perf_counter()-start
            base={'seed':seed,'scenario':scenario}
            rows.append({**base,'method':'full_kernel','landmarks':n,'selection_seconds':0.,'fit_predict_seconds':full_seconds,
                'relative_kernel_error':0.,'disagreement':0.,'rare_disagreement':0.,
                'model_array_bytes':int(K.nbytes+Ke.nbytes+alpha.nbytes),'selector_array_bytes':0,**metrics(ye,full_pred,[0,1])})
            leverage=None;lev_seconds=0.
            if args.include_leverage:
                start=time.perf_counter();sw=np.sqrt(w);A=sw[:,None]*K*sw[None,:];v,U=eigh(A)
                leverage=(U**2)@(np.maximum(v,0)/(np.maximum(v,0)+LAMBDA))
                leverage=np.maximum(leverage,1e-12);leverage/=leverage.sum();lev_seconds=kernel_seconds+time.perf_counter()-start
            knorm=np.sum(K*K)
            for budget in (16,32,64,128):
                chosen={};times={}
                start=time.perf_counter();chosen['uniform']=np.random.default_rng(seed+budget).choice(n,budget,replace=False);times['uniform']=time.perf_counter()-start
                start=time.perf_counter();chosen['class_balanced']=np.concatenate([np.random.default_rng(seed+budget+c).choice(np.flatnonzero(y==c),budget//2,replace=False) for c in (0,1)]);times['class_balanced']=time.perf_counter()-start
                start=time.perf_counter();centers=KMeans(budget,n_init=3,random_state=seed,max_iter=100).fit(X.T).cluster_centers_
                distance=((centers[:,None,:]-X.T[None,:,:])**2).sum(2)
                chosen['kmeans']=linear_sum_assignment(distance)[1];times['kmeans']=time.perf_counter()-start
                if leverage is not None:
                    start=time.perf_counter();chosen['ridge_leverage_reference']=np.random.default_rng(seed+budget).choice(n,budget,replace=False,p=leverage)
                    times['ridge_leverage_reference']=lev_seconds+time.perf_counter()-start
                if student:
                    start=time.perf_counter();ids=np.asarray(student.select(X.copy(),y.copy(),budget,seed,GAMMA,LAMBDA),int)
                    if len(ids)!=budget or len(np.unique(ids))!=budget or np.any(ids<0) or np.any(ids>=n):raise ValueError('select must return distinct valid column indices.')
                    chosen['student']=ids;times['student']=time.perf_counter()-start
                for method in ['kmeans']+(['student'] if student else []):
                    start=time.perf_counter();chosen[method+'_count_control']=class_matched(y,chosen[method],seed+5000+budget)
                    times[method+'_count_control']=time.perf_counter()-start
                for method,ids in chosen.items():
                    start=time.perf_counter();L=X[:,ids];Z,inverse=nystrom(X,L)
                    coefficient=solve((Z*w)@Z.T+LAMBDA*np.eye(budget),(Z*w)@target,assume_a='pos')
                    Ze=inverse@kernel(L,Xe);score=coefficient@Ze;pred=(score>=0).astype(int)
                    fit_seconds=time.perf_counter()-start
                    # Evaluation-only diagnostic: full K must not be charged as a
                    # requirement of a low-memory selector unless it actually uses it.
                    err2=max(0.,knorm-2*np.sum((Z@K)*Z)+np.sum((Z@Z.T)**2))
                    storage=int(Z.nbytes+Ze.nbytes+inverse.nbytes+coefficient.nbytes)
                    selector_storage=int(ids.nbytes)
                    if method=='ridge_leverage_reference':selector_storage+=int(K.nbytes+A.nbytes+U.nbytes+v.nbytes)
                    if method=='kmeans':selector_storage+=int(distance.nbytes+centers.nbytes)
                    rows.append({**base,'method':method,'landmarks':budget,'rare_landmarks':int(np.sum(y[ids]==1)),
                        'selection_seconds':times[method],'fit_predict_seconds':fit_seconds,'relative_kernel_error':float(np.sqrt(err2/knorm)),
                        'disagreement':float(np.mean(pred!=full_pred)),'rare_disagreement':float(np.mean(pred[ye==1]!=full_pred[ye==1])),
                        'mean_score_change':float(np.mean(np.abs(score-full_score))),'model_array_bytes':storage,'selector_array_bytes':selector_storage,
                        **metrics(ye,pred,[0,1])})
                    np.savez_compressed(args.output/f'{scenario}_{seed}_{method}_{budget}.npz',landmarks=ids,
                        score=score,full_score=full_score,true_y=ye)
            print('P5',scenario,seed,'done',flush=True)
    return rows
