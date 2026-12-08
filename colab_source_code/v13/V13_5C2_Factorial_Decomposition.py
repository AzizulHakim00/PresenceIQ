# PresenceIQ V13.5C2 | paired post-NMS factorial decomposition | development only
# Single-cell CPU Colab; no model weights, images, training, inference, or GT.
from pathlib import Path
import os,sys,io,json,zipfile,hashlib,math,time,inspect,copy,subprocess,importlib.metadata as md
from types import SimpleNamespace
from collections import Counter
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
CFG=dict(input_zip='/content/PresenceIQ_V13_5C1_COMPLETE.zip',
    work='/content/presenceiq_v135c2', output='/content', resume_zip='',
    persist_checkpoint_to_drive=False, mount_drive=False,
    drive_checkpoint='/content/drive/MyDrive/PresenceIQ/checkpoints/V13_5C2_checkpoint.zip',
    max_new_jobs=None, auto_download=True, install_dependencies=True,
    ultralytics='8.4.212', lap='0.5.14', coordinate_tolerance=.001, confidence_tolerance=.000001,
    tracker=dict(tracker_type='bytetrack',track_high_thresh=.25,track_low_thresh=.10,new_track_thresh=.25,track_buffer=30,match_thresh=.80,fuse_score=True))
VERSION='V13.5C2-factorial-v1'
INPUT_SHA='cc7567dd7fa061025a8074996a6b42b1752c18809754ba3a41ac454e25b1e2f0'
PACKAGE_SHA='a011aa0b7964f57387a0fc9130f96471baac725ce59a99828be9e1a45eb194f3'
MODEL_SHA='2c82f3b359ab3c8095be1b96e4b4f05ed61d97644c5a49d5e6cd3a0d9b3549f4'
PROVENANCE_SHA='2d738f10fa70378b85e38e09cfe08abb857866b1dcc1c975d7409a49ce43309a'
XY=['x1','y1','x2','y2'];RAW=XY+['confidence','class_id'];TRACK=RAW+['track_id']
MODES=['GPU_FP32','GPU_FP16'];PAIR_IOU=.5
D=dict(width=1920,height=1080)
FRAME_HASHES=['ae63f03fceabc0da2a742e6164303d66540bf95a1361beee3436e3bb58a47118', '0b4a2683f22b69b34b82aac987d9b22b4b55d6f61654ca1f87c2b00d9597bd51', '0dd80777e08d9ecf647c9c78efbc2dc76fd00e14598786b035862fca51b37c65', 'c191dff2d77a58932cb30db6dd1d34556083d623028a598b321106b9f88839dd', '363fdb961f8a5cc5f32bfbfa11c18d197a5076dc790ec3e9b86037c9a1f6b8a0', '512b56b1d9125aa467fb6be8879f0f161d03a7cc99f35a2bd26f353e7f7a9a88', 'c7e04b46ef887b0b671e3aa7395930fac5d7077357b8220fe900c18222b9b440', '750052e75678c124ba63de952bef31be52b9d23d6fec57f34d33a1c031ca13c7', 'df714fe59182db020e486dbc7dc44016c95e3f6df7db893b1efc1e05ff846e9e', '8eb1e6a36d1d5bb0ae25ee7acf839e2af4fb7a7b9f2c9b1c6df4682fc15c1c6f', '9f5e6519fbb52be5b8d9842494d09f34422a1d8890495ddf17d5536d0a8c9897', '4f6063170ea801a08d05063ebd722ceefe93f3d0468672ece7166dd8b376967d', 'b22666f620dcce8b9764b0ae58cfeddc20693977705e566a13858114818eb2e1', 'd317e81543b1b01e69b9f152ec10b7992c35941d5c940c8b4f9bae83dafd96b3', '511788aa443ee47f29498980d70060a32a7ca657d4d61cf6568a06201b87c99a', 'de3877a42363ea42210ec95197fe7b54c74d7d39b61214e7d9b7830c53e34bcc', '188c7d71bdf79c31bd77f950afd21281eaa007f53de48e58540c84bf4512a230', 'f4ad2aebf62daf1a503bd9bd8e0554f10662ca209fc5a58e378244217befdcf8', '4d7242fa9d61725816614c262709f4b82385237551f36b077d7f937dab02ae18', 'ec96b5420a8ab36f84ab5105ddb600cdac3a9207a77fc88b80d8d2894800e77a', 'a6095555c934d9c20b4daaeadb83ee3dff1494147332f52a8b9d413dcd228c80', '973144634625a9fb7c003b708fd8a452565b5471a6b286e76e69bbfc67d30a1d', 'bdb3b209141f92ee217d9871ad5b308d1674d3dd4d70af25c19933cb3eea81d2', 'f8b90942f116538534c52075164c5ed5a6b09669d5c89e28f15e4e98b7e2edb5', '87b292b5192988410cb42c5fc96ec6cadc588fd7903bd58d12910c5821613de2', '538a5cab1ecb316876bedad55ab081c774c6f1b5cc6afd53aca160061c300174', '7c40d48608da89fbf0582aa79afaffa758967f5b2d2d1998d60d548cbba01588', '7ed382e229e06449de1bb6bae2b1603f802482419bef32fcaf57ce326c910ae4', '60047dceb21abdf860ca91d8ae8ccea6320d879df5b6a23f2f5f51fe4215a45b', '1a2ccd73e13696323e36a2ac6d1b451eb4f16cca7ccf89766cfad41de5d6b1fc', 'b0e614aaf8a9bd343910fb98271c7457602477e4a81a0cc668165218fdf62813', '0fc5855a26d4954a7bbf0dad789a43a11aaa4c07b68b4bb16eedcb1087688c17', '3f4318e1309acf91ca48954210288ce53763689239a917c1c1fd91721c34b8df', 'ad96d4b65462349b5997174122ff7e62e663b8921a9370833059f957de45d770', 'af4cefb7b73f1310ff381b0a9da824dcbb3928fcc47b746a2bf813666ba56b10', '329931bdd68a8bdc683a896d7c8363559a64d7681723569ad844927512a5573d', 'a082c69c8058318ac1eecedb68145b662343b4ad6f14540725fcb2c14baf5f88', '650f6a0b0c749d9121b9479ba4b94605f18c5adfb45e432c7be87ab9d9ff47b0', '9b186f5cdf136b86803815e819774dae91758a4a377285b833a7ac7c310dbaf4', 'c6fe50e7c1a30ee6bb9f89bd666a87914ea2c8b78e814a1980c0fbf74f2ab884', 'a30941d76d41b0cacad2dac017947994d8cdd6e3ff8543befdc3f02ed7ed0dea', '8ac4663d25b060cd120ee56466b61b86405fef9277ad3425758ae91922bec95f', '73f7cd9832bebe690b7c02856424f9255bf9787b451bfcda6b887f84b1300d06', '2839a83f4d04e2f83c7ad5c09697396d32ef240738ed7d4cc371c3ffca1b61a8', 'd54c207fc5ae89f5f018afb7ed079887b961993038550d1cd54297ad1efe1506', '04f200e2b31724fbf5854e3e01152c1ed45f1534093e2d2e7a44d587c5e57499', 'cf02ad06f7059188e7f7b8f35ee3ee3f4fd0f11cc5053186718f0eb8276125cf', 'a33280e58af03ea9a5cd69cfb91278f5c84d248d201205fc2d611260f6c62034', '30dd92b5fbb7c4f35e842e63a7759c5b212e7700e0d36ceb23d7efe836d135c1', '326fb67207d6e703b707d3ca2831b2cc44e6951f15d4aaf673d9857ee023e2a7', '0f8ab320fcd4f6833fcd7c431c945df11c2c9d797b5c688a8df066b1a0afbee0', '921af5531a7fe01c1c143b496176e75f2aa883962f1b5397faadcc74198bc804', 'f40d858d467bfd5adfa2112219c2f9e51efbbe86dbf395a915e3d4e4defac1b3', 'c274dbffbc5432d93d6a3a4bcafc94b57f9422a0b88f7a5484ad63041fab5290', '0bec56374e4cb074eb448ce0a4543b45d2a4e70c58d6bc75bdf09890623f6f15', '0d59b41eee24aea6b6bf44807bee3bd881b45b0f74b4952f65913adbe547d985', 'd4e7e84663ed3ad7a8221939a7250e14ce65b024de32034ff0188985f4ccc677', 'bc073c26a9eb10f01a57fe5ac10d4edf9ebfb7122260d0216a8697aeba01ed54', '2381483da39944dae4c0e71363dce51c99a9b813c4ae2d194223d601bb733e9a', 'b1100e8f594ee2d2e52072db41d4575606d3a48316aeaec6f6257ccff78915a5', 'd1fc7ae7c4c23637458497ec50d6eafcc57150ab4a952afdeb7b5c0a3bc9957d', '72803c2e955bb0a3276e0ad0412e137753dd4c54ee2b8eaf1653b05d33b2b824', 'b1ef74e9a4c04681b6e2edc22e7c50fe5731d7b9fa6654b06bac5b7815239dae', '96500051f567f2c62a9392697af3f009dfb7e9f836f4b1d65b80a6f840976b95', '144c57244fab6e8489295c56b0afd7d81322d205484ceac531cbe2b314de8443', '50cb134677923a80b32731d7eb6239ed3af249f2995e875e6ad600ffbee81d48', '7c2c0cc00cc7144ee2a56ca9c121aca9f808f6370f6077bd149d0348c889d42e', '80612154f7451f51219c76e95b737ad8b66150b2831ccb74bb10fbf88eb83254', '68c4c54a3ce5f00ffb80161cde50fa58c8d23f93a2f2649a5d2d9512e1e47242', 'e764f34d667e0db359004cbfa6bfd2b8f5469882769100d0087f828ec63c5923', 'a060eb6804e274e5e37eed2791debb7f1d14b78354433aecdfec7fda8adbaeae', '1e9a10cea034f28309766fb712f3285cbcc61c59a030f240b63d1e0561220fba', 'bc14f2d2f8c689c1c8ed67bd725597bac6cbc053f785db9bc003bc2f32b1207a', 'ff3ed17a7b02bc17442983bcb8263148105f4725700d73ab3d2819f5b011e778', '24096f14e1fb9526984b00aef78a6c14d95418f3e754947199e9226f033f25bb', '02cd6078082a65e0a60d85f60e5ff7a27ed1653a8a69bd548c3d4be3a1ec913d', '20b2ec4f3486601900fdf71b54e16252ae099703459142577df3ba81baa1bbe0', '1473810c5a8ca7f40af881c5530cf4f115d2727a73322ebe9e4ddbea2a97ae76', '56bfcc405b9b1285a01bec382b04f3634454f0499883b2185b5741081f34d636', 'c0260fc3b823fdba101c29c75ad6f5e44fbaee187d04a9c043e50492c6a61a2d', '55c8ecb3d682f578b4d2de9f6375d58e28963797120ce058d1d89d3fedc488c7', '0c7cabfa2d4eff6f9895dc1e2c7e97bd498b8559919a2f66c1ba13f8e8998f1d', '11054cb7cc9cfd4a17d3ab2e13c427c8dc887921d2d456a13ff2aa3b23dacbe1', '2a1a9ae921006b45af9aa5e8167fa1044c5ddee48c62ad7ddc341eb4855d016f', 'f947bc9f28415ce0ada66306a78df83c1f9125c3782413ccbeee47491aeb7388', '1852e3a94cd53dd361427afeb8eee3568b3845232050edbfa6db8722d3856fb0', 'd0b2b281ae6de65b581df3be14b7db8cd0f1c7411c7182085ef17037ade69aae', 'e0bb01d59c199ccb2f4a7a97cc25113883011d293abfebb45aa33de8421cf903', '5f226cfb6187b4e0f94bb627443626c7c6a3e0a55f28f2dbcb25383d62aa7fbc', '82dbec1e1f6e5401748488dee7dffa718cd7af69d9c35eade33200620e4fa94c', '724548dd36522ef99b90f97c010ad37cd10d0b8e76fb65b2e807267ec9a97670', 'a4ef7e1f35a8810f624cc706310f47e2e0d484aaf8ce3710a0c2b2d49fa9859f', '827be728384d3e86d5c1f8b7c9ec2e9298e7e10a3593615b333b76b0ba52056d', '0a14658257024852c9ec9bea7367273a67a64feb588974e358aa41a790cca899', '6efbc2129d042419d701a5408ca9d5c9ee4e789936efdeda7bb7647f0816f2a1', '0a12c7b1d79bee117c078dd64bed86a46b55d353083091f93becc9871af91544', '3d0e5dffe285faf1019ea1d00400a8da2aaa9c5767acf42e5c2b7d8683a8be96', '1b74e4240c327744717997a802b63119c1ce8c705cf6ae6cde9838a072dfaa53', '5522099a38e8caeffea946c3c48b10b4233e1c2f482d731277faa41938af60e9', '8a4ff0791f2612069c086c405c4550000744d3a2bc015f09a53c20628428547b']
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def jb(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def read(p):return json.loads(Path(p).read_bytes())
def atomic(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_bytes(b);t.replace(p)
def dump(p,x):atomic(p,jb(x))
def version(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return None
def checked_zip(p):
    with zipfile.ZipFile(p) as z:
        names=z.namelist();m=json.loads(z.read('manifest.json'));h=m['file_hashes']
        require(len(names)==len(set(names)) and set(names)==set(h)|{'manifest.json'},'ZIP membership mismatch')
        require(all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\' not in n for n in names),'Unsafe ZIP path')
        for n,v in h.items():require(sha(z.read(n))==v,'ZIP hash mismatch '+n)
        return m

def iou(a,b):
    a=np.asarray([[x[k] for k in XY] for x in a],float).reshape(-1,4);b=np.asarray([[x[k] for k in XY] for x in b],float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-15)
def match(m,t=PAIR_IOU):
    if not m.size:return []
    a,b=linear_sum_assignment(-((m>=t)*(min(m.shape)+1+m)))
    return [(int(i),int(j)) for i,j in zip(a,b) if m[i,j]>=t]

def configs():
    b=CFG['tracker'];return {'B0':dict(b),'B1':dict(b,new_track_thresh=.35),'B2':dict(b,track_high_thresh=.35,new_track_thresh=.35),'B5':dict(b,new_track_thresh=.30)}

def disagreement(reference,other):
    rows=[]
    for f,(a,b) in enumerate(zip(reference,other),1):
        m=iou(a,b);p=match(m);rows.append(dict(frame=f,reference_count=len(a),other_count=len(b),absolute_count_difference=abs(len(a)-len(b)),matched=len(p),unmatched_reference=len(a)-len(p),unmatched_other=len(b)-len(p),mean_matched_iou=float(np.mean([m[i,j] for i,j in p])) if p else None))
    return dict(mean_absolute_count_disagreement=float(np.mean([x['absolute_count_difference'] for x in rows])),frames_with_count_disagreement=sum(x['absolute_count_difference']>0 for x in rows),unmatched_reference=sum(x['unmatched_reference'] for x in rows),unmatched_other=sum(x['unmatched_other'] for x in rows),total_unmatched=sum(x['unmatched_reference']+x['unmatched_other'] for x in rows)),rows

def validate_raw(r,f,v):
    require(r['frame']==f['index'] and r['image_hash']==f['sha256'] and r['variant']==v,'Cached frame identity')
    for b in r['boxes']:
        require(set(b)==set(RAW) and all(math.isfinite(b[k]) for k in RAW) and b['class_id']==0 and 0<=b['confidence']<=1 and 0<=b['x1']<b['x2']<=1920 and 0<=b['y1']<b['y2']<=1080,'Invalid raw geometry')

def save_csv(p,rows,columns=None):
    atomic(p,pd.DataFrame(rows,columns=columns).to_csv(index=False).encode())

def checkpoint(work,p,sig,status):
    paths={str(f.relative_to(work)):f for f in sorted(work.rglob('*')) if f.is_file() and not f.name.endswith('.tmp')}
    m=dict(schema=VERSION,status=status,signature=sig,file_hashes={n:digest(f) for n,f in paths.items()});p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,f in paths.items():z.write(f,n)
        z.writestr('manifest.json',jb(m))
    tmp.replace(p);return p

def restore(p,work,sig):
    m=checked_zip(p);require(m['schema']==VERSION and m['signature']==sig,'Checkpoint input or environment mismatch; do not mix precision streams across environments')
    with zipfile.ZipFile(p) as z:
        for n,h in m['file_hashes'].items():
            dst=work/n
            if dst.exists():require(digest(dst)==h,'Local cache conflict '+n)
            else:atomic(dst,z.read(n))

def track_replay(raw,d,tracker=None,birth_thresholds=None):
    import torch,numpy as np
    from ultralytics.engine.results import Results
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.track import on_predict_postprocess_end
    settings=SimpleNamespace(**(tracker if tracker is not None else CFG['tracker']),device='cpu');kw={'args':settings}
    # Fixed 30 sampled-frame buffer; use nominal 30 if older constructor scales buffer by frame_rate.
    if 'frame_rate' in inspect.signature(BYTETracker).parameters:kw['frame_rate']=30
    tr=BYTETracker(**kw); dummy=np.zeros((d['height'],d['width'],3),np.uint8)
    predictor=SimpleNamespace(args=SimpleNamespace(task='detect',mode='track'),dataset=SimpleNamespace(mode='image',bs=1),trackers=[tr],vid_path=[None],results=[],save_dir=Path('/content'),_feats=None,device=torch.device('cpu'))
    output=[]; no_id_rows=0; trace=[]
    for fi,f in enumerate(raw,1):
        if birth_thresholds is not None:
            require(hasattr(tr,'args'),'Tracker does not expose dynamic threshold settings')
            tr.args.new_track_thresh=float(birth_thresholds[fi-1])
        a=np.array([[b[k] for k in RAW] for b in f],dtype=np.float32).reshape(-1,6)
        predictor.results=[Results(orig_img=dummy,path='001_W02.avi',names={0:'person'},boxes=torch.from_numpy(a.copy()))]
        on_predict_postprocess_end(predictor,persist=True)
        box=predictor.results[0].boxes;arr=box.data.detach().cpu().numpy() if box is not None else np.empty((0,6))
        require(arr.ndim==2 and arr.shape[1] in (6,7),'Unexpected tracker output')
        rows=[]
        if arr.shape[1]==7:
            for r in arr:
                x1,y1,x2,y2,tid,c,cls=map(float,r);require(tid.is_integer() and tid>0 and cls==0 and all(map(math.isfinite,r)),'Invalid track')
                require(x2>x1 and y2>y1,'Degenerate tracker box');rows.append(dict(zip(TRACK,[x1,y1,x2,y2,c,cls,int(tid)])))
        else:no_id_rows+=len(arr) # native callback sometimes returns raw boxes with no IDs; never score as tracks
        require(len({b['track_id'] for b in rows})==len(rows),'Duplicate tracker IDs');output.append(rows)
        for state, attr in [('tracked','tracked_stracks'),('lost','lost_stracks'),('removed','removed_stracks')]:
            for obj in getattr(tr,attr,[]):
                trace.append(dict(frame=fi,state=state,track_id=int(obj.track_id),activated=bool(obj.is_activated),start_frame=int(obj.start_frame),last_frame=int(obj.frame_id),score=float(obj.score)))
    return output,no_id_rows,trace




# Bits are C=confidence, G=geometry, M=membership AND source order.
# Pair map is computed once on unmodified inputs, never rematched after intervention.
# M=1 uses FP32 ordering, deletes unmatched FP16 and adds unmatched FP32 records
# (added records necessarily bring their FP32 geometry AND confidence).
# Thus M is a bundle, not pure membership independent of order or donor attributes.
BITS=['000','100','010','001','110','101','011','111']

def find_input():
    p=Path(CFG['input_zip'])
    if p.is_file():
        require(digest(p)==INPUT_SHA,'Configured input is not the audited C1 ZIP');return p
    for q in p.parent.glob('*5C1*COMPLETE*.zip'):
        if digest(q)==INPUT_SHA:return q
    from google.colab import files
    print('Upload PresenceIQ_V13_5C1_COMPLETE.zip (2.3 MB). No W02 image package needed.',flush=True)
    for n in files.upload():
        q=Path(n)
        if q.is_file() and digest(q)==INPUT_SHA:return q
    raise RuntimeError('Exact audited C1 archive not found')

def load_input(p):
    require(digest(p)==INPUT_SHA,'C1 archive SHA mismatch')
    m=checked_zip(p);require(m['status']=='COMPLETE' and m['schema']=='V13.5C1-decision-stability-v1','C1 not complete')
    raw={};expected={}
    with zipfile.ZipFile(p) as z:
        protocol=json.loads(z.read('protocol.json'));require(m['signature']==protocol,'C1 protocol mismatch')
        require(protocol['model_sha256']==MODEL_SHA and protocol['package_sha256']==PACKAGE_SHA and protocol['provenance_archive_sha256']==PROVENANCE_SHA,'C1 provenance mismatch')
        require(protocol['pair_iou']==PAIR_IOU and protocol['protocol']['tracker']==CFG['tracker'],'Tracker settings mismatch')
        require(protocol['environment']['ultralytics']==CFG['ultralytics'] and protocol['environment']['lap']==CFG['lap'],'Original dependency mismatch')
        completion=json.loads(z.read('completion.json'));require(completion==dict(status='COMPLETE',raw_frame_records=200,ground_truth_used=False),'C1 completion mismatch')
        for v in MODES:
            raw[v]=[]
            for i,h in enumerate(FRAME_HASHES,1):
                r=json.loads(z.read(f'raw/{v}/{i:03d}.json'));validate_raw(r,dict(index=i,sha256=h),v);raw[v].append(r['boxes'])
        for baseline in configs():
            for method in ['NONE','REFERENCE_FP32','ALL']:
                t=pd.read_csv(io.BytesIO(z.read(f'replays/{baseline}/{method}/tracks.csv')),float_precision='round_trip')
                require(list(t.columns)==['frame']+TRACK and not t.duplicated(['frame','track_id']).any() and t.frame.between(1,100).all(),'Invalid C1 track table')
                expected[baseline,method]=[t.loc[t.frame==i,TRACK].to_dict('records') for i in range(1,101)]
    return raw,expected,protocol

def factor_inputs(a,b):
    pairs=[match(iou(x,y)) for x,y in zip(a,b)]
    inputs={};audits={}
    for bits in BITS:
        c,g,m=map(int,bits);frames=[];rows=[]
        for f,(x,y,pp) in enumerate(zip(a,b,pairs),1):
            ix=dict(pp);iy={j:i for i,j in pp};out=[]
            def merged(i,j):
                q=copy.deepcopy(x[i]);
                if c:q['confidence']=y[j]['confidence']
                if g:
                    for k in XY:q[k]=y[j][k]
                return q
            if m:
                out=[merged(iy[j],j) if j in iy else copy.deepcopy(q) for j,q in enumerate(y)]
            else:
                out=[merged(i,ix[i]) if i in ix else copy.deepcopy(q) for i,q in enumerate(x)]
            for q in out:require(set(q)==set(RAW) and all(math.isfinite(q[k]) for k in RAW) and q['x2']>q['x1'] and q['y2']>q['y1'],'Hybrid input invalid')
            rows.append(dict(frame=f,matched_pairs=len(pp),source_fp16=len(x),source_fp32=len(y),hybrid_count=len(out),confidence_changes=sum(x[i]['confidence']!=y[j]['confidence'] for i,j in pp) if c else 0,geometry_changes=sum(any(x[i][k]!=y[j][k] for k in XY) for i,j in pp) if g else 0,removed_fp16=len(x)-len(pp) if m else 0,added_fp32=len(y)-len(pp) if m else 0,uses_reference_order=bool(m)))
            frames.append(out)
        inputs[bits]=frames;audits[bits]=rows
    require(jb(inputs['000'])==jb(a) and jb(inputs['111'])==jb(b),'Exact factorial endpoints failed')
    return inputs,audits

def replay_gate(expected,actual):
    rows=[]
    for i,(a,b) in enumerate(zip(expected,actual),1):
        x={int(q['track_id']):q for q in a};y={int(q['track_id']):q for q in b};common=x.keys()&y.keys()
        dx=max((abs(x[k][c]-y[k][c]) for k in common for c in XY),default=0.)
        dc=max((abs(x[k]['confidence']-y[k]['confidence']) for k in common),default=0.)
        passed=x.keys()==y.keys() and dx<=CFG['coordinate_tolerance'] and dc<=CFG['confidence_tolerance'] and all(x[k]['class_id']==y[k]['class_id'] for k in common)
        rows.append(dict(frame=i,expected_count=len(a),actual_count=len(b),missing_ids=len(x.keys()-y.keys()),extra_ids=len(y.keys()-x.keys()),max_coordinate_delta=dx,max_confidence_delta=dc,passed=bool(passed)))
    return rows

def association_metrics(ref,other):
    # Geometry-based frame matching followed by globally optimal ID mapping.
    # This is a custom reference agreement diagnostic, NOT official IDF1/HOTA.
    paircounts=Counter();detail=[];ious=[]
    for f,(a,b) in enumerate(zip(ref,other),1):
        mat=iou(a,b)
        for i,j in match(mat):
            k=(int(a[i]['track_id']),int(b[j]['track_id']));paircounts[k]+=1;ious.append(float(mat[i,j]));detail.append(dict(frame=f,reference_id=k[0],other_id=k[1],iou=float(mat[i,j])))
    ids1=sorted({int(q['track_id']) for fr in ref for q in fr});ids2=sorted({int(q['track_id']) for fr in other for q in fr});aix={x:i for i,x in enumerate(ids1)};bix={x:i for i,x in enumerate(ids2)};m=np.zeros((len(ids1),len(ids2)),int)
    for (a,b),n in paircounts.items():m[aix[a],bix[b]]=n
    aa,bb=linear_sum_assignment(-m) if m.size else ([],[]);mapped=int(sum(m[i,j] for i,j in zip(aa,bb)));matched=len(detail);n1=sum(map(len,ref));n2=sum(map(len,other))
    return dict(reference_observations=n1,other_observations=n2,matched_observations=matched,global_id_consistent_matches=mapped,id_partition_disagreements=matched-mapped,reference_id_count=len(ids1),other_id_count=len(ids2),mean_matched_iou=float(np.mean(ious)) if ious else None,global_id_agreement=2*mapped/max(n1+n2,1)),detail

def job_path(work,b,k):return work/'jobs'/b/k

def verify_job(dest,job_hash):
    p=dest/'result.json'
    if not p.is_file():return None
    r=read(p);require(r['job_hash']==job_hash,'Cached job hash mismatch '+str(dest))
    expected={'tracks.csv','frames.csv','matches.csv','state_trace.csv','input_edits.csv','gate.csv'} if r['bits'] in ('000','100','111') else {'tracks.csv','frames.csv','matches.csv','state_trace.csv','input_edits.csv'}
    require(set(r['artifact_hashes'])==expected,'Cached output inventory mismatch')
    require(all((dest/k).is_file() and digest(dest/k)==v for k,v in r['artifact_hashes'].items()),'Cached output corrupt '+str(dest))
    return r

def effects_table(results):
    # Saturated 2^3 contrasts: average on-minus-off across other factors,
    # interactions are differences-of-differences (not inferential statistics).
    rows=[]
    for baseline in configs():
        q={r['bits']:r for r in results if r['baseline']==baseline}
        if set(q)!=set(BITS):continue
        for metric in ('mean_absolute_count_disagreement','total_unmatched','id_partition_disagreements','global_id_agreement'):
            for positions in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
                contrast=sum(float(r[metric])*math.prod(1 if bits[i]=='1' else -1 for i in positions) for bits,r in q.items())/(2**(3-len(positions)))
                rows.append(dict(baseline=baseline,metric=metric,factor=''.join('CGM'[i] for i in positions),contrast=contrast,interpretation='descriptive; M includes ordering and donor attributes'))
    return rows

def main():
    print('PRESENCEIQ V13.5C2 | CPU FACTORIAL REPLAY | NO GROUND TRUTH',flush=True)
    if CFG['mount_drive'] or CFG['persist_checkpoint_to_drive']:
        from google.colab import drive
        drive.mount('/content/drive')
    p=find_input();raw,expected,prior=load_input(p);a,b=raw['GPU_FP16'],raw['GPU_FP32'];inputs,edits=factor_inputs(a,b)
    print('[PASS] C1 archive / 266 hashes / 200 raw records / exact factorial endpoints',flush=True)
    for k in ('ultralytics','lap'):
        if version(k)!=CFG[k]:
            require(CFG['install_dependencies'] and k not in sys.modules,'Install pinned '+k+' or restart runtime')
            subprocess.check_call([sys.executable,'-m','pip','install','-q',k+'=='+CFG[k]])
    import torch,cv2
    require(all(version(k)==CFG[k] for k in ('ultralytics','lap')),'Dependency mismatch')
    env={k:version(k) for k in ['ultralytics','lap','torch','numpy','scipy','pandas','opencv-python']};env.update(python=sys.version.split()[0],cv2=cv2.__version__)
    plan=[dict(baseline=n,bits=k) for n in configs() for k in ('111','000','100')]+[dict(baseline=n,bits=k) for n in configs() for k in BITS if k not in ('111','000','100')]
    sig=dict(version=VERSION,input_sha256=INPUT_SHA,environment=env,plan=plan,tracker_configs=configs(),pair_iou=PAIR_IOU,coordinate_tolerance=CFG['coordinate_tolerance'],confidence_tolerance=CFG['confidence_tolerance'],input_hashes={k:sha(jb(v)) for k,v in inputs.items()})
    work=Path(CFG['work'])/sha(jb(sig))[:16];work.mkdir(parents=True,exist_ok=True);out=Path(CFG['output']);out.mkdir(parents=True,exist_ok=True);ck=out/'PresenceIQ_V13_5C2_checkpoint.zip';driveck=Path(CFG['drive_checkpoint'])
    res=Path(CFG['resume_zip']) if CFG['resume_zip'] else driveck if CFG['persist_checkpoint_to_drive'] and driveck.exists() else None
    if res is not None:restore(res,work,sig)
    dump(work/'protocol.json',sig);dump(work/'c1_protocol.json',prior);dump(work/'experiment_plan.json',plan)
    dump(work/'limitations.json',dict(scope='001_W02 development only, correlated frames; no GT, no accuracy, no online inference, no runtime savings',factors='C/G replace matched proposal attributes; M deletes FP16-only, inserts FP32-only with all donor attributes and uses FP32 ordering; M is bundled, not pure membership',pairing='fixed maximum-cardinality IoU>=0.5 matching on original post-NMS detections; cannot isolate pre-NMS effects',gate='compare C1 archived FP32/FP16/full-score replay outputs within tolerances; not online equivalence',association='custom global ID agreement from frame IoU matches, not official IDF1',contrast='descriptive factorial contrasts, no independent-sample inference'))
    results=[];new=0;gates=[]
    def save(status,download=False):
        if results:save_csv(work/'summary.csv',[{k:v for k,v in r.items() if k!='artifact_hashes'} for r in results])
        if gates:save_csv(work/'replay_gates.csv',gates)
        effects=effects_table(results)
        if effects:save_csv(work/'factorial_contrasts.csv',effects)
        dump(work/'completion.json',dict(status=status,completed_jobs=len(results),planned_jobs=len(plan),ground_truth_used=False))
        checkpoint(work,ck,sig,status)
        if CFG['persist_checkpoint_to_drive']:atomic(driveck,ck.read_bytes())
        print('[CHECKPOINT]',ck,flush=True)
        if download and CFG['auto_download']:
            from google.colab import files
            files.download(str(ck))
    try:
        for job in plan:
            n,k=job['baseline'],job['bits'];dest=job_path(work,n,k);jh=sha(jb(dict(job=job,signature=sig)));r=verify_job(dest,jh);cached=r is not None
            if r is None:
                if CFG['max_new_jobs'] is not None and new>=CFG['max_new_jobs']:save('PARTIAL',True);return
                if k not in ('111','000','100'):require(len(gates)==12 and all(x['passed'] for x in gates),'All reconstruction gates must pass before new interventions')
                dest.mkdir(parents=True,exist_ok=True);t0=time.perf_counter();tracks,no,trace=track_replay(inputs[k],D,configs()[n]);elapsed=time.perf_counter()-t0
                # Use the archived FP32 output for comparison; gate ensures local replay agrees.
                ref=expected[n,'REFERENCE_FP32'];metrics,frames=disagreement(ref,tracks);assoc,detail=association_metrics(ref,tracks)
                gate_method={'111':'REFERENCE_FP32','000':'NONE','100':'ALL'}.get(k);passed=None
                if gate_method:
                    gate=replay_gate(expected[n,gate_method],tracks);save_csv(dest/'gate.csv',gate);passed=all(x['passed'] for x in gate) and no==0
                    if not passed:
                        gates.append(dict(baseline=n,bits=k,passed=False));save('BLOCKED_REPLAY_GATE',True);raise RuntimeError(f'Replay gate failed {n}/{k}; send checkpoint, do not relax tolerances silently')
                save_csv(dest/'tracks.csv',[dict(frame=i,**x) for i,f in enumerate(tracks,1) for x in f],['frame']+TRACK);save_csv(dest/'frames.csv',frames);save_csv(dest/'matches.csv',detail,['frame','reference_id','other_id','iou']);save_csv(dest/'state_trace.csv',trace);save_csv(dest/'input_edits.csv',edits[k]);r=dict(**job,job_hash=jh,confidence=int(k[0]),geometry=int(k[1]),membership_order=int(k[2]),**metrics,**assoc,native_untracked_rows=no,replay_seconds=elapsed,gate_passed=passed,artifact_hashes={f.name:digest(f) for f in dest.iterdir() if f.is_file() and f.name!='result.json' and not f.name.endswith('.tmp')});dump(dest/'result.json',r);new+=1
            if k in ('111','000','100'):
                require(r['gate_passed'] is True,'Cached gate not passed');gates.append(dict(baseline=n,bits=k,passed=True))
            results.append(r);print(f"[{'CACHE' if cached else 'NEW'}] {len(results)}/32 {n} {k} count={r['mean_absolute_count_disagreement']:.4f} unmatched={r['total_unmatched']} ID disagreements={r['id_partition_disagreements']}",flush=True);save('PARTIAL')
        require(len(results)==32 and len(gates)==12 and all(x['passed'] for x in gates),'Incomplete experiment')
        save('COMPLETE');final=out/'PresenceIQ_V13_5C2_COMPLETE.zip';checkpoint(work,final,sig,'COMPLETE');print(pd.DataFrame(results)[['baseline','bits','mean_absolute_count_disagreement','total_unmatched','id_partition_disagreements','global_id_agreement']].to_string(index=False));print('[OUTPUT]',final,flush=True)
        if CFG['auto_download']:
            from google.colab import files
            files.download(str(final))
    except BaseException:
        save('BLOCKED_REPLAY_GATE' if any(not x['passed'] for x in gates) else 'PARTIAL_ERROR');raise

if __name__=='__main__':main()
