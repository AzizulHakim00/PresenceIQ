# PresenceIQ FINAL-E1 | CPU-only analysis of pinned, published aggregate evidence
from pathlib import Path
import hashlib, io, json, os, shutil, zipfile, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import requests

# Editable settings: upload a GitHub repository ZIP to /content if raw access fails.
USE_DRIVE = False
AUTO_DOWNLOAD = True
RESUME = True
ROOT = Path('/content') if Path('/content').exists() else Path.cwd()
REPO_ZIP = ROOT / 'PresenceIQ-source.zip'
OUT = ROOT / 'PresenceIQ_FINAL_E1_results'
COMMIT = '31c03f5ca06af56fdf9b80eda219119485b55e70'
BASE = 'colab_source_code/results/'
FILES = {
 'V13_6A/video_baseline_primary_means.csv':'a5ed427d1ff9cba71a9e6d5ee4256c66f4d53779',
 'V13_6A/macro_means.csv':'edf32408856b19824fbc2fa4b21d062b39d3dd57',
 'V13_5C2/selected_job_metrics.csv':'3ea9f2f476e067b53a464439166d5a3097c864bf',
 'V13_5C3/selected_job_metrics.csv':'e4dc6b2b05dad0428b9a4971eb2b01631ce706c0',
 'V13_5C4/macro_means.csv':'0f03906871597ab2d42c92e4107d14cbcd6607f6',
 'V13_5C5/macro_means.csv':'519f710c997da0b2071db3edaffd61a848d9a0bf',
 'V13_6B1/raw_summary.csv':'24221ad34b995a2739c09ff0536572ae2faf8936',
 'V13_6B1/tracker_primary_summary.csv':'0464437fe0923140a3ef36326da871f00c38752a',
}
METRICS = ['mean_absolute_count_disagreement','total_unmatched','id_partition_disagreements','global_id_agreement']
GROUPS = ['006','012','013','017']
METHODS = ['FP16','FP32','CONFIDENCE','PERIODIC','RANDOM','INIT_PERIODIC','INIT_RANDOM','PATU_V2','V21']

def blob(b):
    return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def atomic(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp'); tmp.write_bytes(b); tmp.replace(p)

def read_source(p):
    expected=FILES[p]; cache=OUT/'inputs'/p
    candidates=[]
    if RESUME and cache.is_file(): candidates.append(cache.read_bytes())
    if REPO_ZIP.is_file():
        with zipfile.ZipFile(REPO_ZIP) as z:
            names=[n for n in z.namelist() if n.endswith('/'+BASE+p) or n==BASE+p]
            if len(names)==1: candidates.append(z.read(names[0]))
    local=ROOT/'PresenceIQ'/BASE/p
    if local.is_file(): candidates.append(local.read_bytes())
    for b in candidates:
        if blob(b)==expected: atomic(cache,b); return b
    if AUTO_DOWNLOAD:
        u=f'https://raw.githubusercontent.com/AzizulHakim00/PresenceIQ/{COMMIT}/{BASE}{p}'
        try:
            r=requests.get(u,timeout=35); r.raise_for_status(); b=r.content
            if blob(b)!=expected: raise ValueError('Git blob mismatch')
            atomic(cache,b); return b
        except (requests.RequestException,ValueError) as e:
            print(f'[SOURCE BLOCKED] {p}: {e}')
    raise RuntimeError('Exact input unavailable. Download the pinned GitHub source ZIP, upload to /content/PresenceIQ-source.zip, and rerun. Do not substitute modified CSVs.')

def write_csv(name,df):
    atomic(OUT/name,df.to_csv(index=False,float_format='%.10g').encode())

def analyze(t):
    raw=t['V13_6A/video_baseline_primary_means.csv'].copy()
    assert len(raw)==72 and not raw.duplicated(['group','baseline','method']).any()
    assert set(raw.group)==set(GROUPS) and set(raw.baseline)=={'B0','B1'} and set(raw.method)==set(METHODS)
    assert raw.groupby(['group','method']).size().eq(2).all()
    assert raw.apply(lambda r:r.budget==({'FP16':0,'FP32':100}.get(r.method,20)),axis=1).all()
    assert np.isfinite(raw[METRICS].to_numpy()).all()
    # Average B0/B1 within each recording before aggregating four recording groups.
    group=raw.groupby(['group','method'],as_index=False)[METRICS].mean()
    macro=t['V13_6A/macro_means.csv']; primary=macro[(macro.budget==20)|macro.method.isin(['FP16','FP32'])].set_index('method')
    check=group.groupby('method')[METRICS].mean().reindex(METHODS)
    assert np.allclose(check,primary.reindex(METHODS)[METRICS],atol=1e-8,rtol=1e-7), 'Macro reconstruction mismatch'
    rows=[]; paired=[]; loo=[]
    for metric in METRICS:
        wide=group.pivot(index='group',columns='method',values=metric).reindex(GROUPS)
        for method in METHODS:
            x=wide[method].to_numpy(); q=np.quantile(x,[.25,.5,.75]);
            rows.append(dict(metric=metric,method=method,n_groups=4,mean=x.mean(),sd=x.std(ddof=1),median=q[1],q25=q[0],q75=q[2],minimum=x.min(),maximum=x.max()))
            if method in ('FP32','FP16'): continue
            for comparator in ['FP16','CONFIDENCE','PERIODIC','INIT_PERIODIC','INIT_RANDOM']:
                if method==comparator: continue
                # Positive improvement always means better agreement with FP32.
                d=(x-wide[comparator].to_numpy())*(1 if metric=='global_id_agreement' else -1)
                tol=1e-8
                paired.append(dict(metric=metric,method=method,comparator=comparator,n_groups=4,mean_improvement=d.mean(),median_improvement=np.median(d),wins=int((d>tol).sum()),ties=int((abs(d)<=tol).sum()),losses=int((d< -tol).sum())))
                for i,g in enumerate(GROUPS): loo.append(dict(metric=metric,method=method,comparator=comparator,excluded_group=g,remaining_groups=3,mean_improvement=np.delete(d,i).mean()))
    write_csv('01_video_group_means.csv',group); write_csv('02_descriptive_statistics.csv',pd.DataFrame(rows)); write_csv('03_paired_comparisons.csv',pd.DataFrame(paired)); write_csv('04_leave_one_video_out.csv',pd.DataFrame(loo))
    # Factorial interventions are conditional on the same development window, not independent replicates.
    f=t['V13_5C2/selected_job_metrics.csv'].copy(); f['bits']=f.bits.astype(str).str.zfill(3)
    assert set(f.baseline)=={'B0','B1','B2','B5'} and len(f)==32 and not f.duplicated(['baseline','bits']).any()
    assert all(set(g.bits)=={''.join(x) for x in itertools.product('01',repeat=3)} for _,g in f.groupby('baseline'))
    fs=f.groupby('bits',as_index=False)[METRICS].mean(); write_csv('05_factorial_condition_means.csv',fs)
    eff=[]
    for baseline,g in f.groupby('baseline'):
        for metric in METRICS:
            for order in [1,2,3]:
                for axes in itertools.combinations(range(3),order):
                    signs=np.array([np.prod([1 if b[i]=='1' else -1 for i in axes]) for b in g.bits]); y=g[metric].to_numpy()
                    eff.append(dict(baseline=baseline,metric=metric,term='*'.join('CGM'[i] for i in axes),signed_factorial_effect=float(np.sum(signs*y)/4)))
    write_csv('06_factorial_effects.csv',pd.DataFrame(eff))
    write_csv('07_mechanism_localization.csv',t['V13_5C3/selected_job_metrics.csv'])
    budget=pd.concat([t[f'{s}/macro_means.csv'].assign(stage=s) for s in ['V13_5C4','V13_5C5','V13_6A']],ignore_index=True)
    write_csv('08_budget_sensitivity.csv',budget)
    write_csv('09_exact_image_detector.csv',t['V13_6B1/raw_summary.csv']); write_csv('10_exact_image_tracker.csv',t['V13_6B1/tracker_primary_summary.csv'])
    for metric,name in [('total_unmatched','unmatched'),('id_partition_disagreements','id_disagreement')]:
        wide=group.pivot(index='group',columns='method',values=metric).reindex(index=GROUPS,columns=METHODS)
        ax=wide.plot(kind='bar',figsize=(11,5)); ax.set_ylabel(metric.replace('_',' ')); ax.set_xlabel('Recording group'); ax.legend(ncol=3,fontsize=8); ax.set_title('V13.6A: numerical disagreement relative to FP32'); ax.figure.tight_layout(); ax.figure.savefig(OUT/f'group_{name}.png',dpi=240); plt.close(ax.figure)
    for stage,g in budget.groupby('stage'):
        ax=None
        for method in ['PATU_V2','V21','CONFIDENCE','PERIODIC','RANDOM','INIT_PERIODIC','INIT_RANDOM']:
            a=g[(g.method==method)&g.budget.between(5,30)].sort_values('budget')
            if len(a):
                if ax is None: _,ax=plt.subplots(figsize=(8,5))
                ax.plot(a.budget,a.total_unmatched,marker='o',label=method)
        if ax is not None:
            ax.set(xlabel='Verification frame budget (%)',ylabel='Mean unmatched observations',title=stage+' (within-stage comparisons only)'); ax.legend(fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(OUT/f'{stage}_budget.png',dpi=240); plt.close(ax.figure)
    print('\n[PRIMARY RESULTS: four recording groups, B0/B1 averaged]\n',check.to_string())
    return check

def main():
    global OUT
    if USE_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive'); OUT=Path('/content/drive/MyDrive/PresenceIQ/FINAL_E1_aggregate')
    OUT.mkdir(parents=True,exist_ok=True)
    print('PRESENCEIQ FINAL-E1 | CPU | pinned aggregate tables | no dataset or model needed')
    t={}; receipts=[]
    for p in FILES:
        b=read_source(p); t[p]=pd.read_csv(io.BytesIO(b),dtype={'group':str,'bits':str}); receipts.append({'path':p,'git_blob_sha1':blob(b),'sha256':hashlib.sha256(b).hexdigest(),'rows':len(t[p])}); print(f'[PASS] {p}: {len(t[p])} rows')
    atomic(OUT/'input_receipts.json',json.dumps(receipts,indent=2).encode())
    analyze(t)
    note='''FINAL-E1 scope: descriptive consolidation of eight pinned aggregate tables. No new inference, training, manual annotation or external validation. Four recording groups, correlated configurations and windows: no confirmatory p-values or frame-level independent sample claims. FP32 is a numerical comparator, not ground truth. V13.5C2 factorial contrasts use C/G/M bit order and one development window; membership includes ordering and donor attributes. Signed factorial effects are standard two-level contrasts, not causal real-world attendance effects. V13.5C4, C5 and 6A differ in protocols and must not be pooled. C5 ABSTAIN has a maximum budget, not matched realized usage. The 16 exact images provide limited detection/count evidence only, not trajectory labels. V1, detailed seed-level sensitivity and raw frame-level analysis are outside these eight tables; no synthetic reconstruction of missing evidence. No speedup or algorithm superiority claim. Next: dataset audit and frozen external protocol, AIRC blinded review, runtime measurement, manuscript.'''
    atomic(OUT/'LIMITATIONS.txt',note.encode())
    manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.tmp')}
    atomic(OUT/'manifest.json',json.dumps(manifest,indent=2).encode())
    target=ROOT/'PresenceIQ_FINAL_E1_COMPLETE.zip'
    tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'): z.write(p,str(p.relative_to(OUT)))
    tmp.replace(target)
    print(f'\n[FINAL-E1 COMPLETE] {target} ({target.stat().st_size:,} bytes)')
    print('Download the result ZIP from the Colab Files sidebar and upload it to the research chat.')

if __name__=='__main__': main()
