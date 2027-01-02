"""Frozen learned recurrence validation. No oracle in inference."""
import argparse,csv,hashlib,json,pathlib,importlib.util,time
import numpy as np
SEEDS=(17,29,43); DEPTHS=range(3,8); N=12; E=24; F=26; COUNT=384
OUT=pathlib.Path(__file__).resolve().parent
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p): return digest(p.read_bytes())
def load(root,name,hashes):
    for f,h in hashes.items(): assert sha(root/f)==h,(name,f)
    s=importlib.util.spec_from_file_location(name,root/'run.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m,json.loads((root/'result.json').read_text())
def make(seed,depth,seen):
    r=np.random.default_rng(seed+80000+1000*depth)
    q=np.zeros((COUNT,N+1),np.float32); e=np.zeros((COUNT,E,F),np.float32)
    path=np.empty((COUNT,depth+1),np.int64); ids=[]
    for i in range(COUNT):
        while True:
            true=r.permutation(N)
            while True:
                decoy=r.permutation(N)
                if np.all(decoy!=true): break
            key=digest(true.astype(np.uint8).tobytes()+decoy.astype(np.uint8).tobytes())
            if key not in seen: break
        seen.add(key); ids.append(key)
        s=int(r.integers(N));path[i,0]=s
        for v in range(depth): path[i,v+1]=true[path[i,v]]
        q[i,s]=q[i,N]=1
        rows=np.arange(N); et=np.zeros((E,F),np.float32)
        et[rows,rows]=1;et[rows,N+true]=1;et[rows,2*N]=1
        et[N+rows,rows]=1;et[N+rows,N+decoy]=1;et[N+rows,2*N+1]=1
        e[i]=et[r.permutation(E)]
    return q,e,path,ids
def infer(base,p,q,e,depth,recurrent):
    current=q.copy(); probs=[]
    for d in range(depth):
        prob,_=base.forward(p,current,e)
        assert np.isfinite(prob).all()
        probs.append(prob.copy())
        if recurrent: current[:,:N]=prob
    return np.stack(probs,axis=1)
def metric(pred,gold,mask):
    return {'correct':int((pred[mask]==gold[mask]).sum()),'n':int(mask.sum())}
def main():
    a=argparse.ArgumentParser();a.add_argument('--backbone-root',required=True,type=pathlib.Path);a.add_argument('--twohop-root',required=True,type=pathlib.Path);args=a.parse_args()
    assert not (OUT/'result.json').exists()
    root=args.backbone_root.resolve(strict=True);prev=args.twohop_root.resolve(strict=True)
    base,r=load(root,'base',{'run.py':'cdc0591192ab538b270ca38d1e18ec5aecccc3d66af56d68b78f665783251b83','protocol.md':'badef9f6adf79e0311a6b9fa37716c7b2d7b4ef3410f207fc72f36333812d09f','result.json':'9095127f60214967ad0dc257066dd6d3015e7cde8f1fc38dc0c0e7f81dfcc777'})
    two,s=load(prev,'twohop',{'run.py':'7a70453a9b222bc3813f0f4b8a99be0884c7a61a5b058b435e485fd31c6daa04','protocol.md':'30db20f6911262c3bb1b342c83858d6f6b0c3b7ee68259082437c529ed00f515','result.json':'0177e29569481a3588d216e660de8c05e94b81a7023f95dbc226a85cc320ad03'})
    assert r['qualified'] and s['heldout_qualified']
    seen=set()
    for row in r['runs']:
        seed=row['seed'];assert base.make(seed,10000,4096,seen)[-1]==row['train_split_sha256'];assert base.make(seed,20000,768,seen)[-1]==row['validation_split_sha256']
    assert len(seen)==14592
    for seed in SEEDS:
        rows=[z for z in s['validation'] if z['seed']==seed]
        for offset,size,key in [(31000,3072,'train_split_sha256'),(41000,768,'split_sha256')]:
            h=two.make(seed,offset,size,seen)[-1];assert all(z[key]==h for z in rows)
    for seed in SEEDS:
        h=two.make(seed,51000,768,seen)[-1];assert all(z['split_sha256']==h for z in s['heldout'] if z['seed']==seed)
    assert len(seen)==28416
    result={'protocol_sha256':sha(OUT/'protocol.md'),'source_sha256':sha(pathlib.Path(__file__)),'base_result_sha256':sha(root/'result.json'),'twohop_result_sha256':sha(prev/'result.json'),'prior_families_excluded':len(seen),'numpy':np.__version__,'seeds':SEEDS,'planned_depths':list(DEPTHS),'count_per_seed_depth':COUNT,'supplied_depth':True,'zero_adapter':True,'trained_parameters':0,'rows':[]}
    tick=time.perf_counter();first_failure=None
    for depth in DEPTHS:
        group=[]
        for seed in SEEDS:
            row=next(x for x in r['runs'] if x['seed']==seed); weight=root/f'weights-seed-{seed}.npz'
            assert sha(weight)==row['checkpoint_file_sha256']
            with np.load(weight,allow_pickle=False) as z: p={k:z[k].copy() for k in z.files}
            assert two.state_hash(p)==row['weight_final_sha256']
            q,e,path,ids=make(seed,depth,seen)
            cand=infer(base,p,q,e,depth,True); ctrl=infer(base,p,q,e,depth,False)
            assert two.state_hash(p)==row['weight_final_sha256']
            t1=cand[:,0].argmax(1); c=cand[:,-1].argmax(1); k=ctrl[:,-1].argmax(1); gold=path[:,-1]
            allmask=np.ones(COUNT,dtype=bool);nr=np.array([len(set(x))==len(x) for x in path]);diff=gold!=path[:,1]
            mm={name:{'candidate':metric(c,gold,mask),'control':metric(k,gold,mask)} for name,mask in [('all',allmask),('no_revisit',nr),('endpoint_differs_first',diff)]}
            first=metric(t1,path[:,1],allmask)
            checks={'bitwise_T1':np.array_equal(cand[:,0],ctrl[:,0]),'repeated_control_exact':np.array_equal(ctrl,np.broadcast_to(ctrl[:,0:1],ctrl.shape)),'first90':first['correct']/COUNT>=.9,'final90':mm['all']['candidate']['correct']/COUNT>=.9,'gain2pp':(mm['all']['candidate']['correct']-mm['all']['control']['correct'])/COUNT>=.02,'no_revisit90':nr.sum()>=20 and mm['no_revisit']['candidate']['correct']/nr.sum()>=.9}
            raw=OUT/f'depth{depth}-seed{seed}.npz';np.savez_compressed(raw,q=q,e=e,path=path,ids=np.array(ids),candidate=cand,control=ctrl)
            info={'seed':seed,'depth':depth,'base_weight_sha256':sha(weight),'dataset_sha256':digest(''.join(sorted(ids)).encode()),'raw_sha256':sha(raw),'first':first,'metrics':mm,'per_visit':[{ 'visit':i+1,'candidate':metric(cand[:,i].argmax(1),path[:,i+1],allmask),'control':metric(ctrl[:,i].argmax(1),path[:,i+1],allmask)} for i in range(depth)],'mean_gold_probability':float(cand[np.arange(COUNT),-1,gold].mean()),'checks':{key:bool(v) for key,v in checks.items()},'passes':all(checks.values())}
            group.append(info);print(json.dumps(info),flush=True)
        result['rows'].extend(group)
        if not all(x['passes'] for x in group):first_failure=depth;break
    result.update({'first_failure_depth':first_failure,'qualified':first_failure is None,'total_unique_families':len(seen),'seconds':time.perf_counter()-tick,'heldout':False,'official_comparison':False})
    assert len(seen)==28416+COUNT*len(result['rows'])
    with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
