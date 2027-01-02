import hashlib,json,time,os,sys
from pathlib import Path
import numpy as np
N=16;SEEDS=(17,29,43);RANKS=(4,8);STEPS=200;B=64
EYE=np.eye(N,dtype=np.float64)
def digest(x): return hashlib.sha256(x).hexdigest()
def make(seed, offset, n, seen):
    rng=np.random.default_rng(seed+offset); graphs=[]; starts=[]; hops=[]; ys=[]; keys=[]
    for h in (1,2):
        for _ in range(n//2):
            while True:
                p=rng.permutation(N); s=int(rng.integers(N)); k=digest(p.astype('uint8').tobytes()+bytes([s,h]))
                if k not in seen: break
            seen.add(k); keys.append(k);graphs.append(EYE[p]);starts.append(s);hops.append(h)
            y=s
            for __ in range(h):y=int(p[y])
            ys.append(y)
    order=rng.permutation(n)
    return tuple(np.asarray(a)[order] for a in (graphs,starts,hops,ys)),digest(''.join(sorted(keys)).encode())
def base(data):
    g,s,h,y=data
    q=EYE[s]
    first=np.einsum('bi,bij->bj',q,g)
    return first*3,first,q
def feed(data, variant):
    g,s,h,y=data
    z,first,q=base(data); query=first if variant=='recurrent' else q
    message=np.einsum('bi,bij->bj',query,g)
    return z,message*(h==2)[:,None],h,y
def acc(z,h,y):
    pred=z.argmax(axis=1)
    return {str(k):{'correct':int(((pred==y)&(h==k)).sum()),'n':int((h==k).sum())} for k in (1,2)}
def fit(seed,r,data,variant):
    rng=np.random.default_rng(seed+44000+r)
    a=rng.normal(0,.15,(N,r)); b=np.zeros((r,N)); m=[np.zeros_like(a),np.zeros_like(b)];v=[x.copy() for x in m]
    z,x,h,y=feed(data,variant)
    assert np.array_equal(z,z+x@a@b)
    for step in range(1,STEPS+1):
        idx=rng.integers(len(y),size=B); xx=x[idx]; yy=y[idx]; mid=xx@a
        logits=z[idx]+mid@b; p=np.exp(logits-logits.max(1,keepdims=True)); p/=p.sum(1,keepdims=True);p[np.arange(B),yy]-=1; p/=B
        ga=xx.T@(p@b.T); gb=mid.T@p
        for i,(w,g) in enumerate(((a,ga),(b,gb))):
            m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g; w-=.03*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    return a,b
def score(data,variant,weights):
    z,x,h,y=feed(data,variant)
    a,b=weights
    return {'T1':acc(z,h,y),'T2':acc(z+x@a@b,h,y),'t1_sha256':digest(z.tobytes())}
def gate(pair):
    a=pair['recurrent'];b=pair['input_only']
    def rate(s,t,k):return s[t][str(k)]['correct']/s[t][str(k)]['n']
    return {'T1_parity':a['t1_sha256']==b['t1_sha256'] and a['T1']==b['T1'],'gain_over_T1_pp':100*(rate(a,'T2',2)-rate(a,'T1',2)),'gain_over_control_pp':100*(rate(a,'T2',2)-rate(b,'T2',2)),'ID_no_regression':rate(a,'T2',1)>=rate(a,'T1',1)}
def passed(g):return g['T1_parity'] and g['gain_over_T1_pp']>=2 and g['gain_over_control_pp']>=2 and g['ID_no_regression']
start=time.perf_counter();out={'protocol_sha256':digest(Path('protocol.md').read_bytes()),'source_sha256':digest(Path(__file__).read_bytes()),'numpy':np.__version__,'seeds':SEEDS,'ranks':RANKS,'validation':{},'heldout':{},'split_hashes':{}}
states={};datasets={};seen=set()
for seed in SEEDS:
    train,th=make(seed,1000,2048,seen); val,vh=make(seed,2000,512,seen)
    datasets[seed]=val;out['split_hashes'][str(seed)]={'train':th,'validation':vh}
    for rank in RANKS:
        pair={}
        for variant in ('recurrent','input_only'):
            w=fit(seed,rank,train,variant);states[seed,rank,variant]=w;pair[variant]=score(val,variant,w)
        pair['gate']=gate(pair);pair['pass']=passed(pair['gate'])
        out['validation'].setdefault(str(rank),{})[str(seed)]=pair
qualify=[r for r in RANKS if all(p['pass'] for p in out['validation'][str(r)].values())]
out['validation_qualified_ranks']=qualify
if qualify:
    for seed in SEEDS:
        held,hh=make(seed,3000,512,seen);out['split_hashes'][str(seed)]['heldout']=hh
        for rank in qualify:
            pair={v:score(held,v,states[seed,rank,v]) for v in ('recurrent','input_only')}
            pair['gate']=gate(pair);pair['pass']=passed(pair['gate']);out['heldout'].setdefault(str(rank),{})[str(seed)]=pair
out['heldout_qualified_ranks']=[r for r in qualify if all(p['pass'] for p in out['heldout'][str(r)].values())]
out['elapsed_seconds']=time.perf_counter()-start;out['parameter_and_mac_counts']={str(r):{'adapter_params':32*r,'T1_MAC':256,'T2_additional_MAC':256+32*r} for r in RANKS}
Path('result.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'validation_qualified':qualify,'heldout_qualified':out['heldout_qualified_ranks'],'elapsed':out['elapsed_seconds'],'validation':{k:{s:{'g':p['gate'],'c':p['recurrent']['T2']['2'],'control':p['input_only']['T2']['2'],'t1':p['recurrent']['T1']['2']} for s,p in ps.items()} for k,ps in out['validation'].items()},'heldout':{k:{s:{'g':p['gate'],'c':p['recurrent']['T2']['2'],'control':p['input_only']['T2']['2'],'t1':p['recurrent']['T1']['2']} for s,p in ps.items()} for k,ps in out['heldout'].items()}},indent=2))
