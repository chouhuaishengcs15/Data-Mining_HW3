"""Equal-scope CPU cost snapshot using history + 200 Validation inputs, no answers.

Each fixed model runs in a fresh process. No Test ranking or accuracy is evaluated.
Reported inference = batch scoring + candidate mask + P4 sort + record assembly.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
MODELS=['MostPop','UserCF','BPR_MF_s0','BPR_MF_s1','BPR_MF_s2','ItemCF','Content_Raw','Content_Processed',
        'FixedHybrid_Raw','FixedHybrid_Processed','EASE','FE_EASEmax_Raw','FE_EASEmax_Processed','FE_EASE_Raw','FE_EASE_Processed']


def answer_guard(event,args):
    if event=='open' and args:
        try:path=os.fsdecode(os.fspath(args[0])).replace('\\','/')
        except TypeError:return
        if path.endswith(('val_answers.jsonl','test_answers.jsonl')) or '/data/source/' in path:
            raise PermissionError('P5 cost benchmark blocks all answers and raw future interactions')


def worker(model,n):
    sys.addaudithook(answer_guard)
    import numpy as np
    sys.path.insert(0,str(ROOT/'model'))
    import p3data,p4_check,p4_baselines,recommend
    bundle=p3data.load_bundle('val')
    bundle=replace(bundle,**{k:getattr(bundle,k)[:n] for k in ['qids','user_ids','hist','hist_rows','valid','hlen','half']})
    questions=p3data.load_questions('val')[:n]
    history=p3data.load_history();wines=p3data.load_wines();catalog=p3data.load_catalog()
    # Preload the same P1 data outside model build timing for every implementation.
    p3data.load_history=lambda:history;p3data.load_wines=lambda:wines
    recommend.load_history=lambda:history;recommend.load_catalog=lambda:catalog
    t0=time.perf_counter()
    if model=='UserCF':
        S,cost=p4_baselines.fit_score_usercf(history,bundle,top_k=200,shrink=0.)
        build=cost['build_sec'];score=cost['infer_sec']
    elif model.startswith('BPR_MF_s'):
        S,cost=p4_baselines.fit_score_bpr_mf(history,bundle,n_factors=64,lr=.05,reg=.02,n_epochs=50,batch_size=1024,seed=int(model[-1]))
        build=cost['build_sec'];score=cost['infer_sec']
    else:
        rec=recommend.build(model);build=time.perf_counter()-t0
        start=time.perf_counter()
        scores=[rec.scores(q['history'],np.asarray(q['candidates'],dtype=np.int64)) for q in questions]
        score=time.perf_counter()-start
    start=time.perf_counter();records=[]
    col={int(w):i for i,w in enumerate(bundle.items)}
    for i,q in enumerate(questions):
        candidates=np.asarray(q['candidates'],dtype=np.int64)
        values=S[i,[col[int(w)] for w in candidates]] if model=='UserCF' or model.startswith('BPR_MF_s') else scores[i]
        ranked,_=p4_check.rank_candidates(values,candidates)
        records.append({'question_id':q['question_id'],'user_id':int(q['user_id']),'model':model,
                        'n_candidates':len(ranked),'ranked_wine_ids':ranked.tolist()})
    post=time.perf_counter()-start
    for q,record in zip(questions,records):
        if len(record['ranked_wine_ids'])!=len(q['candidates']) or set(record['ranked_wine_ids'])!=set(q['candidates']):
            raise ValueError('Benchmark candidate validation failed')
    return {'model':model,'n_questions':n,'cold_build_sec':build,'batch_score_sec':score,
            'candidate_sort_record_sec':post,'batch_inference_sec':score+post,
            'amortized_ms_per_question':(score+post)*1000/n,'candidate_count_mean':float(np.mean([len(q['candidates']) for q in questions])),
            'scope':'same 200 val inputs; score + candidate selection + P4 quantized sort + record assembly; no file writing',
            'model_process':'fresh process, common P1 data preloaded, no cross-model caches','answers_read':False,'test_queries_read':False,
            'question_ids_sha256':hashlib.sha256('\n'.join(q['question_id'] for q in questions).encode()).hexdigest()}


def run(out,n):
    import pandas as pd
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    rows=[]
    for model in MODELS:
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',model,'--n-questions',str(n)],
                              cwd=ROOT,env=env,text=True,capture_output=True,check=True)
        rows.append(json.loads(result.stdout));print(f'Cost measured: {model}',flush=True)
    df=pd.DataFrame(rows)
    if df.question_ids_sha256.nunique()!=1:raise ValueError('Benchmark questions differ across methods')
    df.to_csv(out/'comparable_costs_validation.csv',index=False,float_format='%.12g')
    cpu='unknown'
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.exists():cpu=next((line.split(':',1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith('model name')),cpu)
    metadata={'purpose':'supplementary equal-scope cost measurement, not Test evaluation or hyperparameter selection',
       'split':'val','n_questions':n,'question_selection':'first 200 P1 validation question IDs in supplied order, no answers inspected',
       'model_settings':'P4 locked UserCF and BPR settings; P3 existing recommend.build fixed settings',
       'machine':{'cpu':cpu,'platform':platform.platform(),'python':platform.python_version(),
                  'logical_cpus_available':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count()},
       'threads':{k:env[k] for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']},
       'process_isolation':'one fresh sequential process per model, common P1 files preloaded before timing',
       'cold_build_scope':'actual implementation structures/training, P3 shared structures recreated separately per process; common file preload excluded',
       'inference_scope':'batch score + candidate selection + quantized full sort + record assembly, excludes validation/file serialization',
       'feature_preprocessing':'existing P2 npz features loaded; generation not repeated. P2 reported 0.47 s remains separate',
       'snapshot_runs_per_model':1,'bpr_seeds':[0,1,2],'uncertainty':'single hardware snapshot; seed spread is not repeated timing uncertainty',
       'answers_read':False,'test_queries_read':False,'formal_test_predictions_generated':False,
       'worker_guard':'Python audit hook blocks val_answers, test_answers and data/source for entire worker lifetime',
       'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'comparable_cost_protocol.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',choices=MODELS);p.add_argument('--n-questions',type=int,default=200)
    p.add_argument('--out',type=Path,default=ROOT/'results/P5_Test');args=p.parse_args()
    if args.n_questions!=200:raise ValueError('The final benchmark protocol fixes exactly 200 Validation inputs')
    if args.worker:print(json.dumps(worker(args.worker,args.n_questions)))
    else:run(args.out,args.n_questions)
