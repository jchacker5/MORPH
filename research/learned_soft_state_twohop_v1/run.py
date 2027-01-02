"""Frozen genuine learned soft-state composition with matched low-rank readout control."""
import argparse,csv,hashlib,importlib.util,json,pathlib,time
import numpy as np
N=12;F=26;E=24;D=24;SEEDS=(17,29,43);RANKS=(4,8);TRAIN=3072;VAL=768;STEPS=400;BATCH=64;LR=.015
OUT=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashbytes(b):return hashlib.sha256(b).hexdigest()
def state_hash(p):return hashbytes(b''.join(v.tobytes() for v in p.values()))
def softmax(x):
    y=np.exp(x-x.max(axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)
def old_module(root):
    p=root/'run.py';assert sha(p)=='cdc0591192ab538b270ca38d1e18ec5aecccc3d66af56d68b78f665783251b83'
    spec=importlib.util.spec_from_file_location('onehop_exact',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def make(seed,offset,n,seen):
    rng=np.random.default_rng(seed+offset);q=np.zeros((n,N+1),np.float32);e=np.zeros((n,E,F),np.float32);y=np.empty(n,np.int64);first=np.empty(n,np.int64)
    hops=np.repeat(np.array([1,2],dtype=np.int64),n//2);rng.shuffle(hops);starts=np.empty(n,np.int64);ids=[]
    for i in range(n):
        while True:
            true=rng.permutation(N)
            while True:
                decoy=rng.permutation(N)
                if np.all(decoy!=true):break
            key=hashbytes(true.astype(np.uint8).tobytes()+decoy.astype(np.uint8).tobytes())
            if key not in seen:break
        seen.add(key);ids.append(key)
        s=int(rng.integers(N));starts[i]=s;first[i]=true[s];y[i]=(true[s] if hops[i]==1 else true[true[s]])
        q[i,s]=1;q[i,N]=1
        et=np.zeros((E,F),np.float32);rows=np.arange(N)
        et[rows,rows]=1;et[rows,N+true]=1;et[rows,2*N]=1
        et[N+rows,rows]=1;et[N+rows,N+decoy]=1;et[N+rows,2*N+1]=1
        e[i]=et[rng.permutation(E)]
    return q,e,y,first,hops,starts,ids,hashbytes(''.join(sorted(ids)).encode())
def features(base,p,data,arm):
    q,e,*_=data
    prob1,c1=base.forward(p,q,e)
    z1=c1[-1];l1=z1@p['Wo']+p['bo']
    assert np.array_equal(softmax(l1),prob1)
    q2=q.copy()
    if arm=='recurrent':q2[:,:N]=prob1
    _,c2=base.forward(p,q2,e)
    z2=c2[-1];l2=z2@p['Wo']+p['bo']
    return l1,z2,l2
def fit(seed,rank,feat,data):
    l1,z,l2=feat;_,_,y,_,hops,*_=data
    rng=np.random.default_rng(seed+rank+80000)
    A=(rng.standard_normal((D,rank))*.1).astype(np.float32);B=np.zeros((rank,N),np.float32)
    init_hash=hashbytes(A.tobytes()+B.tobytes());m=[np.zeros_like(A),np.zeros_like(B)];v=[x.copy() for x in m];losses=[]
    elig=np.where(hops==2)[0]
    for step in range(1,STEPS+1):
        idx=rng.choice(elig,size=BATCH,replace=True);x=z[idx];u=x@A
        prob=softmax(l2[idx]+u@B)
        loss=-np.log(np.clip(prob[np.arange(BATCH),y[idx]],1e-30,None)).mean()
        losses.append(float(loss))
        dl=prob.copy();dl[np.arange(BATCH),y[idx]]-=1;dl/=BATCH
        grads=(x.T@(dl@B.T),u.T@dl)
        for j,(param,g) in enumerate(zip((A,B),grads)):
            assert np.isfinite(g).all()
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            param-=LR*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return A,B,{'init_sha256':init_hash,'final_sha256':hashbytes(A.tobytes()+B.tobytes()),'first_loss':float(np.mean(losses[:20])),'last_loss':float(np.mean(losses[-20:]))}
def score(data,l1,z,l2,weights):
    _,_,y,_,h,*_=data
    a,b=weights
    assert a.shape[0]==D and b.shape[1]==N
    output=np.where((h==1)[:,None],l1,l2+z@a@b)
    zero=np.where((h==1)[:,None],l1,l2)
    assert np.array_equal(output[h==1],l1[h==1])
    return l1.argmax(1),output.argmax(1),zero.argmax(1)
def counts(pred,y,h):return {str(k):{'correct':int((pred[h==k]==y[h==k]).sum()),'n':int((h==k).sum())} for k in (1,2)}
def rate(p,k):return p[k]['correct']/p[k]['n']
def evaluate(label,seed,rank,base,p,data,params,record):
    _,_,y,first,h,starts,ids,split=data
    feats={arm:features(base,p,data,arm) for arm in ('recurrent','input_only')}
    assert np.array_equal(feats['recurrent'][0],feats['input_only'][0])
    outputs={arm:score(data,*feats[arm],params[arm]) for arm in feats}
    assert np.array_equal(outputs['recurrent'][0],outputs['input_only'][0])
    row={arm:{'T1':counts(z[0],y,h),'T2':counts(z[1],y,h),'zero':counts(z[2],y,h)} for arm,z in outputs.items()}
    t1=row['recurrent']['T1'];cand=row['recurrent']['T2'];ctl=row['input_only']['T2'];zero=row['recurrent']['zero']
    checks={'t1_bitwise':np.array_equal(feats['recurrent'][0],feats['input_only'][0]),
       'one_hop_90_percent':rate(t1,'1')>=.9,'one_hop_retention':cand['1']==t1['1'] and ctl['1']==t1['1'],
       'two_hop_90_percent':rate(cand,'2')>=.9,'two_hop_gain_over_t1_2pp':rate(cand,'2')-rate(t1,'2')>=.02,
       'two_hop_gain_over_control_2pp':rate(cand,'2')-rate(ctl,'2')>=.02,'adapter_retention_within_1pp':rate(cand,'2')>=rate(zero,'2')-.01}
    csvpath=OUT/f'{label}-rank{rank}-seed{seed}.csv'
    with csvpath.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['graph_id','start','hop','gold','gold_first','T1_pred','recurrent_T2','control_T2','zero_recurrent_T2','zero_control_T2'])
        w.writerows(zip(ids,starts,h,y,first,outputs['recurrent'][0],outputs['recurrent'][1],outputs['input_only'][1],outputs['recurrent'][2],outputs['input_only'][2]))
    record.update({'score':row,'checks':{k:bool(v) for k,v in checks.items()},'passes':all(checks.values()),'predictions_sha256':sha(csvpath),'split_sha256':split})
    return record
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone-root',required=True,type=pathlib.Path);args=ap.parse_args();root=args.backbone_root.resolve(strict=True)
    assert not (OUT/'result.json').exists(),'new output directory required'
    assert sha(root/'result.json')=='9095127f60214967ad0dc257066dd6d3015e7cde8f1fc38dc0c0e7f81dfcc777'
    assert sha(root/'protocol.md')=='badef9f6adf79e0311a6b9fa37716c7b2d7b4ef3410f207fc72f36333812d09f'
    receipt=json.loads((root/'result.json').read_text());assert receipt['qualified'];base=old_module(root)
    seen=set()
    for row in receipt['runs']:
        seed=row['seed'];old_train=base.make(seed,10000,4096,seen);old_val=base.make(seed,20000,768,seen)
        assert old_train[-1]==row['train_split_sha256'] and old_val[-1]==row['validation_split_sha256'];del old_train,old_val
    assert len(seen)==14592
    result={'protocol_sha256':sha(OUT/'protocol.md'),'source_sha256':sha(pathlib.Path(__file__)), 'base_result_sha256':sha(root/'result.json'),'numpy':np.__version__,'seeds':list(SEEDS),'ranks':list(RANKS),'previous_graph_families_excluded':len(seen),'validation':[],'heldout':[],'ood_generated':False}
    fitted={};start=time.perf_counter()
    for seed in SEEDS:
        row=next(r for r in receipt['runs'] if r['seed']==seed);weight=root/f'weights-seed-{seed}.npz';assert sha(weight)==row['checkpoint_file_sha256']
        with np.load(weight,allow_pickle=False) as z:p={k:z[k].copy() for k in z.files}
        frozen=state_hash(p)
        assert frozen==row['weight_final_sha256']
        train=make(seed,31000,TRAIN,seen);val=make(seed,41000,VAL,seen)
        train_features={arm:features(base,p,train,arm) for arm in ('recurrent','input_only')}
        assert np.array_equal(train_features['recurrent'][0],train_features['input_only'][0])
        for rank in RANKS:
            params={};metadata={};tick=time.perf_counter()
            for arm in ('recurrent','input_only'):
                A,B,log=fit(seed,rank,train_features[arm],train);params[arm]=(A,B);metadata[arm]=log
                path=OUT/f'adapter-{arm}-rank{rank}-seed{seed}.npz';np.savez_compressed(path,A=A,B=B)
                metadata[arm]['file_sha256']=sha(path)
            assert metadata['recurrent']['init_sha256']==metadata['input_only']['init_sha256']
            assert state_hash(p)==frozen
            r={'seed':seed,'rank':rank,'params_each_arm':rank*(D+N),'base_weight_sha256':sha(weight),'base_state_sha256':frozen,'train_split_sha256':train[-1],'training_seconds':time.perf_counter()-tick,'adapters':metadata}
            value=evaluate('validation',seed,rank,base,p,val,params,r);result['validation'].append(value)
            fitted[seed,rank]=(p,params,frozen)
            print('VALIDATION',json.dumps(value),flush=True)
    result['validation_qualified']=all(x['passes'] for x in result['validation'])
    result['heldout_generated']=False
    if result['validation_qualified']:
        result['heldout_generated']=True
        for seed in SEEDS:
            held=make(seed,51000,VAL,seen)
            for rank in RANKS:
                p,params,frozen=fitted[seed,rank];assert state_hash(p)==frozen
                r=evaluate('heldout',seed,rank,base,p,held,params,{'seed':seed,'rank':rank})
                result['heldout'].append(r);print('HELDOUT',json.dumps(r),flush=True)
    result['heldout_qualified']=result['heldout_generated'] and all(x['passes'] for x in result['heldout'])
    result['total_seconds']=time.perf_counter()-start;result['unique_families_including_excluded']=len(seen)
    assert len(seen)==14592+len(SEEDS)*(TRAIN+VAL+(VAL if result['heldout_generated'] else 0))
    with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('RESULT',json.dumps({k:v for k,v in result.items() if k not in ('validation','heldout')}),flush=True)
if __name__=='__main__':main()
