"""Bounded, frozen-backbone experiment; no hidden score/promotion claims."""
import argparse, ast, hashlib, json, pathlib, time, math, struct
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from gated_message import MessageGate, gated_depths
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
WIDTH,HEADS,VOCAB,WINDOW,PREFIX=96,4,256,64,16
PACKAGE=pathlib.Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Experimental gate trial; requires the exact separately retained archived pilot materials.')
parser.add_argument('--pilot-root', required=True, type=pathlib.Path)
parser.add_argument('--out-dir', required=True, type=pathlib.Path, help='New, nonexistent output directory outside the pilot and package directories')
args=parser.parse_args()
ROOT=args.pilot_root.resolve(strict=True)
OUT=args.out_dir.resolve()
if OUT.exists() or OUT.is_relative_to(ROOT) or OUT.is_relative_to(PACKAGE):
 parser.error('output directory must be new and outside the pilot/package')
assert ROOT.is_dir()
SEEDS=(17,29,41)
STEPS=160
BATCH=8
LR=.003
# Reuse the exact local torch-port class definitions without triggering its
# file-loading, prior validation, optimizer or saved training script code.
source=ROOT/'train_staged.py'
source_bytes=source.read_bytes()
if hashlib.sha256(source_bytes).hexdigest()!='d14194976b788ca8136e79f6b299e5d9a82d48a5bb7d89857405a3c99f89ea13':
 raise ValueError('archived torch port digest mismatch')
parsed=ast.parse(source_bytes)
nodes=[n for n in parsed.body if isinstance(n,ast.ClassDef) and n.name in ('Block','Decoder')]
assert [n.name for n in nodes]==['Block','Decoder']
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
master=ROOT/'capstone.safetensors'
assert sha(master)=='f5427a265db93ae777e7fcffc1e748552174ca205b92a9fa0a62c1b526eeff03'
state={}
with master.open('rb') as f:
 n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n));data=f.read()
for k,v in header.items():
 if k=='__metadata__':continue
 assert v['dtype']=='F32'
 l,r=v['data_offsets'];state[k]=torch.from_numpy(np.frombuffer(data[l:r],dtype='<f4').copy().reshape(v['shape']))
base=Decoder();base.load_state_dict(state,strict=True);base.eval()
assert sum(p.numel() for p in base.parameters())==117793
for p in base.parameters():p.requires_grad_(False)
def backbone_digest(m):
 h=hashlib.sha256()
 for k,p in sorted(m.state_dict().items()):
  h.update(k.encode());h.update(p.detach().numpy().tobytes())
 return h.hexdigest()
base_digest=backbone_digest(base)
corpus=ROOT/'train-corpus.txt'
total=corpus.stat().st_size;a,b=total*8//10,total*9//10
with corpus.open('rb') as f:
 train=np.frombuffer(f.read(a),dtype=np.uint8);val=np.frombuffer(f.read(b-a),dtype=np.uint8)
# Do not read the remainder or external corpus. Validation is also pre-existing;
# it is not a fresh final holdout and no fitting decisions may use it.
assert len(train)==a and len(val)==b-a
assert hashlib.sha256(train.tobytes()).hexdigest()=='8564bb90b6305620187b212d62ee40694e1b3639401878b3fdc4ec395016ec4a'
assert hashlib.sha256(val.tobytes()).hexdigest()=='ef3b6eb3897a96dde32bc0b42686ea22f84dbf93746e611936b431d2a9524fac'
OUT.mkdir(parents=False, exist_ok=False)
def windows(data,idx):
 return np.array(data[idx[:,None]+np.arange(WINDOW+1)],dtype=np.int64)
starts=np.arange(0,len(val)-WINDOW,WINDOW-PREFIX)
dev=windows(val,starts[np.linspace(0,len(starts)-1,192,dtype=int)])
def ce(logits,y):return F.cross_entropy(logits.transpose(1,2),y,reduction='none').mean(1)
@torch.no_grad()
def evaluate(gate):
 sums=np.zeros(4);n=0;equal_t1=True
 for i in range(0,len(dev),16):
  d=torch.from_numpy(dev[i:i+16].copy());x,y=d[:,:-1],d[:,PREFIX+1:]
  z=gated_depths(base,gate,x,PREFIX)
  truth=base.logits(base.block(base.embed(x))[:,PREFIX:])
  equal_t1 &= torch.equal(z[0],truth)
  sums+=np.array([float(ce(l,y).sum()) for l in z]);n+=len(d)
 return {'bpb':(sums/(n*math.log(2))).tolist(),'windows':n,'bytes':n*(WINDOW-PREFIX),'first_pass_bitwise_equal':equal_t1}
@torch.no_grad()
def check_zero(gate):
 d=torch.from_numpy(dev[:4].copy())
 q=gated_depths(base,gate,d[:,:-1],PREFIX)
 return all(torch.equal(q[0],z) for z in q[1:])
rows=[]
for seed in SEEDS:
 for arm in ('matched_prelude','prior_message'):
  gate=MessageGate(WIDTH,prior_message=arm=='prior_message')
  assert sum(p.numel() for p in gate.parameters())==96
  assert check_zero(gate), 'zero gate failed no-op'
  opt=torch.optim.Adam([gate.gate],lr=LR)
  rng=np.random.default_rng(seed+71000);tick=time.perf_counter()
  for j in range(STEPS):
   d=torch.from_numpy(windows(train,rng.integers(0,len(train)-WINDOW,size=BATCH)))
   z=gated_depths(base,gate,d[:,:-1],PREFIX)
   y=d[:,PREFIX+1:]
   loss=.5*ce(z[1],y).mean()+.25*ce(z[2],y).mean()+.25*ce(z[3],y).mean()
   opt.zero_grad();loss.backward()
   assert gate.gate.grad is not None and torch.isfinite(gate.gate.grad).all()
   opt.step()
  secs=time.perf_counter()-tick
  assert backbone_digest(base)==base_digest,'base mutated'
  score=evaluate(gate)
  assert score['first_pass_bitwise_equal']
  weights=OUT/('gate-'+arm+'-'+str(seed)+'.npz')
  np.savez_compressed(weights,gate=gate.gate.detach().numpy())
  row={'seed':seed,'arm':arm,'validation':score,'gate_sha256':sha(weights),'gate_rms':float(gate.gate.detach().square().mean().sqrt()),'training_seconds':secs}
  rows.append(row);print(json.dumps(row),flush=True)
means={arm:np.mean([r['validation']['bpb'] for r in rows if r['arm']==arm],axis=0).tolist() for arm in ('matched_prelude','prior_message')}
c=means['prior_message'];b=means['matched_prelude']
checks={'t1_exact':all(r['validation']['first_pass_bitwise_equal'] for r in rows),'mean_t2_beats_t1_by_0_02':bool(c[1]<=c[0]-.02),'mean_t2_beats_control_by_0_01':bool(c[1]<=b[1]-.01),'no_seed_t2_regression':all(r['validation']['bpb'][1]<=r['validation']['bpb'][0] for r in rows if r['arm']=='prior_message')}
result={'protocol_sha256':sha(PACKAGE/'protocol.json'),'source_torch_port_sha256':sha(source),'base_sha256':sha(master),'base_state_digest':base_digest,'train_region_sha256':hashlib.sha256(train.tobytes()).hexdigest(),'validation_region_sha256':hashlib.sha256(val.tobytes()).hexdigest(),'means':means,'checks':checks,'passes':all(checks.values()),'rows':rows,'holdout_scored':False}
(OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('RESULT',json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)

