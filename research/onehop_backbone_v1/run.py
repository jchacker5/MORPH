"""Genuine trained one-hop attention experiment; no hardcoded graph lookup in forward()."""
import numpy as np
import json, time, hashlib, pathlib, csv, sys
N=12; F=2*N+2; E=2*N; D=24
SEEDS=(17,29,43); TRAIN=4096; VAL=768; STEPS=1500; BATCH=64; LR=.02
OUT=pathlib.Path(__file__).resolve().parent
EYE=np.eye(N,dtype=np.float32)
def sha(b):return hashlib.sha256(b).hexdigest()
def make(seed,offset,count,seen):
    r=np.random.default_rng(seed+offset)
    q=np.zeros((count,N+1),np.float32); e=np.zeros((count,E,F),np.float32)
    y=np.empty(count,np.int64); yd=np.empty_like(y); starts=np.empty_like(y)
    ids=[]
    for i in range(count):
        while True:
            true=r.permutation(N)
            while True:
                decoy=r.permutation(N)
                if np.all(decoy!=true):break
            key=sha(true.astype(np.uint8).tobytes()+decoy.astype(np.uint8).tobytes())
            if key not in seen:break
        seen.add(key);ids.append(key)
        s=int(r.integers(N));starts[i]=s;y[i]=true[s];yd[i]=decoy[s]
        q[i,s]=1;q[i,N]=1
        rows=np.arange(N)
        et=np.zeros((E,F),np.float32)
        et[rows,rows]=1;et[rows,N+true]=1;et[rows,2*N]=1
        et[N+rows,rows]=1;et[N+rows,N+decoy]=1;et[N+rows,2*N+1]=1
        e[i]=et[r.permutation(E)]
    return q,e,y,yd,starts,ids,sha(''.join(sorted(ids)).encode())
def init(seed,dtype=np.float32):
    rng=np.random.default_rng(seed+25000)
    def w(a,b):return (rng.standard_normal((a,b))*np.sqrt(2/(a+b))).astype(dtype)
    return dict(Wq=w(N+1,D),Wk=w(F,D),Wv=w(F,D),Wo=w(D,N),bo=np.zeros(N,dtype))
def softmax(x):
    y=np.exp(x-x.max(axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)
def forward(p,q,e):
    Q=q@p['Wq'];K=e@p['Wk'];V=e@p['Wv']
    a=softmax(np.einsum('bd,bed->be',Q,K)/np.sqrt(D))
    z=np.einsum('be,bed->bd',a,V)
    prob=softmax(z@p['Wo']+p['bo'])
    return prob,(Q,K,V,a,z)
def loss_grad(p,q,e,y):
    prob,(Q,K,V,a,z)=forward(p,q,e)
    loss=-np.log(np.clip(prob[np.arange(len(y)),y],1e-30,None)).mean()
    dl=prob.copy();dl[np.arange(len(y)),y]-=1;dl/=len(y)
    g={};g['Wo']=z.T@dl;g['bo']=dl.sum(axis=0)
    dz=dl@p['Wo'].T
    da=np.einsum('bd,bed->be',dz,V)
    dV=a[:,:,None]*dz[:,None,:]
    ds=a*(da-(da*a).sum(axis=1,keepdims=True))/np.sqrt(D)
    dQ=np.einsum('be,bed->bd',ds,K)
    dK=ds[:,:,None]*Q[:,None,:]
    g['Wq']=q.T@dQ
    ef=e.reshape(-1,F)
    g['Wk']=ef.T@dK.reshape(-1,D)
    g['Wv']=ef.T@dV.reshape(-1,D)
    return float(loss),g
def gradient_check():
    q,e,y,*_=make(991,0,5,set());q=q.astype(np.float64);e=e.astype(np.float64)
    p=init(991,np.float64);_,g=loss_grad(p,q,e,y)
    checks=[]
    for k,idx in [('Wq',(0,0)),('Wk',(0,0)),('Wk',(2*N,1)),('Wv',(N,2)),('Wo',(2,3)),('bo',(0,))]:
        v=p[k][idx].copy();eps=1e-5
        p[k][idx]=v+eps;a=loss_grad(p,q,e,y)[0]
        p[k][idx]=v-eps;b=loss_grad(p,q,e,y)[0]
        p[k][idx]=v;numeric=(a-b)/(2*eps);analytic=float(g[k][idx])
        err=abs(numeric-analytic)
        assert err<2e-7,(k,idx,err)
        checks.append({'name':k,'index':list(idx),'abs_error':err})
    return checks
def evaluate(p,data):
    q,e,y,yd,starts,ids,split=data
    prob,cache=forward(p,q,e);pred=prob.argmax(1)
    qswap=q.copy();qswap[:,:N]=0;qswap[np.arange(len(starts)),(starts+1)%N]=1
    wrong=forward(p,qswap,e)[0].argmax(1)
    roles=e.copy();roles[:,:,2*N:]=roles[:,:,2*N:][:,:,::-1].copy()
    swapped=forward(p,q,roles)[0].argmax(1)
    # Independent diagnostic only: learned attention to correct source/type edge.
    att=cache[3];target_mask=(e[:,:,2*N]==1)&(e[np.arange(len(starts))[:,None],np.arange(E)[None,:],starts[:,None]]==1)
    assert np.all(target_mask.sum(1)==1)
    return {'correct':int((pred==y).sum()),'n':len(y),'wrong_query_correct':int((wrong==y).sum()),'role_swap_correct':int((swapped==yd).sum()),
        'loss_ce':float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-30,None)).mean()),'attention_true_query_mass':float((att*target_mask).sum(axis=1).mean()),
        'pred':pred,'wrong':wrong,'role':swapped}
def main():
    assert not (OUT/'result.json').exists(),"fresh output directory required"
    checks=gradient_check();print('GRADIENT_CHECK',json.dumps(checks),flush=True)
    seen=set();result={'protocol_sha256':sha((OUT/'protocol.md').read_bytes()),'source_sha256':sha(pathlib.Path(__file__).read_bytes()),
        'numpy':np.__version__,'seeds':list(SEEDS),'train_per_seed':TRAIN,'validation_per_seed':VAL,'steps':STEPS,'batch':BATCH,'lr':LR,
        'width':D,'gradient_checks':checks,'holdout_generated':False,'ood_generated':False,'runs':[]}
    start=time.perf_counter()
    for seed in SEEDS:
        train=make(seed,10000,TRAIN,seen)
        qt,et,yt=train[:3]
        p=init(seed);params=sum(v.size for v in p.values());before=sha(b''.join(v.tobytes() for v in p.values()))
        m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(z) for k,z in p.items()}
        rng=np.random.default_rng(seed+60000);losses=[];tick=time.perf_counter()
        for step in range(1,STEPS+1):
            idx=rng.integers(TRAIN,size=BATCH)
            loss,g=loss_grad(p,qt[idx],et[idx],yt[idx]);losses.append(loss)
            for k in p:
                grad=g[k].astype(p[k].dtype,copy=False)
                assert np.isfinite(grad).all()
                m[k]=.9*m[k]+.1*grad;v[k]=.999*v[k]+.001*grad*grad
                p[k]-= LR*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        train_time=time.perf_counter()-tick
        after=sha(b''.join(z.tobytes() for z in p.values()));assert before!=after
        val=make(seed,20000,VAL,seen)
        q,e,y,yd,starts,ids,split=val
        scores=evaluate(p,val);prediction=scores.pop('pred');wrong=scores.pop('wrong');role=scores.pop('role')
        predpath=OUT/f'validation-seed-{seed}.csv'
        with predpath.open('x',newline='') as f:
            wr=csv.writer(f);wr.writerow(['graph_id','start','gold_true','pred_true','wrong_query_pred','gold_decoy','role_swap_pred'])
            wr.writerows(zip(ids,starts,y,prediction,wrong,yd,role))
        weightpath=OUT/f'weights-seed-{seed}.npz'
        np.savez_compressed(weightpath,**p)
        checks_seed={'accuracy_90_percent':scores['correct']>=.9*VAL,'wrong_query_control_20_percent':scores['wrong_query_correct']<=.2*VAL}
        run={'seed':seed,'parameters':params,'train_split_sha256':train[-1],'validation_split_sha256':split,'weight_initial_sha256':before,'weight_final_sha256':after,
            'checkpoint_file_sha256':sha(weightpath.read_bytes()),'raw_prediction_file_sha256':sha(predpath.read_bytes()),'initial_loss_mean':float(np.mean(losses[:20])),'final_loss_mean':float(np.mean(losses[-20:])),
            'training_seconds':train_time,'validation':scores,'checks':checks_seed,'passes':all(checks_seed.values())}
        result['runs'].append(run);print('SEED',json.dumps(run),flush=True)
    result['total_seconds']=time.perf_counter()-start
    assert len(seen)==len(SEEDS)*(TRAIN+VAL)
    result['unique_graph_families']=len(seen);result['qualified']=all(x['passes'] for x in result['runs'])
    with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('RESULT',json.dumps({'qualified':result['qualified'],'total_seconds':result['total_seconds'],'runs':[{'seed':x['seed'],'validation':x['validation'],'passes':x['passes']} for x in result['runs']]}),flush=True)
if __name__=='__main__':main()
