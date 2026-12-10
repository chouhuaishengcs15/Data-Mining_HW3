"""Analyze P4's saved formal Test outputs. No fitting or ranking generation.

python analysis/p5_test_analysis.py
P4 owns the experiment and shared evaluator; P5 validates and explains saved results.
"""
from __future__ import annotations
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
WORK=Path(os.environ.get('P5_WORK_DIR','/data/chingyufan/codex/hw3_p5_test_runtime'))
WORK.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'matplotlib'))
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'data'))
from load_data import load_questions,load_answers,load_wines,load_catalog

SEEDS=['BPR_MF_s0','BPR_MF_s1','BPR_MF_s2']
CORE=['MostPop','ItemCF','UserCF','BPR_MF','Content_Raw','Content_Processed','FixedHybrid_Processed']
SOURCES=['main_results_test.csv','slice_results_test.csv','pairwise_stats_test.csv',
         'cost_summary_test.csv','per_question_test.csv.gz','bpr_mf_multiseed_test.json']
HASHES={}


def tracked(path):
    path=Path(path).resolve()
    try:name=str(path.relative_to(ROOT))
    except ValueError:name=str(path)
    HASHES[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def rank_metrics(r):
    r=np.asarray(r,float)
    if not np.isfinite(r).all() or (r<1).any() or (r!=np.floor(r)).any():
        raise ValueError('Ranks must be finite positive integers')
    hit=r<=10
    return {'HR@10':hit.astype(float),'NDCG@10':np.where(hit,1/np.log2(r+1),0),
            'MRR':1/r,'MRR@10':np.where(hit,1/r,0)}


def bootstrap(d,n_boot=2000,seed=0):
    d=np.asarray(d,float)
    if d.ndim!=1 or len(d)==0:raise ValueError('Nonempty paired differences required')
    rng=np.random.default_rng(seed);parts=[]
    for start in range(0,n_boot,100):
        indices=rng.integers(0,len(d),size=(min(100,n_boot-start),len(d)))
        parts.append(d[indices].mean(axis=1))
    samples=np.concatenate(parts);lo,hi=np.quantile(samples,[.025,.975])
    return {'diff':float(d.mean()),'ci95_low':float(lo),'ci95_high':float(hi),
            'p_boot':min(1.,2*min(float((samples<=0).mean()),float((samples>=0).mean())))}


def holm(pvalues):
    p=np.asarray(pvalues,float);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out


def load_and_check(source):
    """Read only supplied P4 results + P1 data; verify every saved observation."""
    source=Path(source)
    files={name:tracked(source/name) for name in SOURCES}
    main=pd.read_csv(files['main_results_test.csv'])
    official_slices=pd.read_csv(files['slice_results_test.csv'])
    pairwise=pd.read_csv(files['pairwise_stats_test.csv'])
    costs=pd.read_csv(files['cost_summary_test.csv'])
    pq=pd.read_csv(files['per_question_test.csv.gz'])
    bpr=json.loads(files['bpr_mf_multiseed_test.json'].read_text())
    for name in ['test_questions.jsonl','test_answers.jsonl','wines.csv','catalog.csv','history.csv']:
        tracked(ROOT/'data/dataset'/name)
    questions=load_questions('test');answers=load_answers('test')
    wines=load_wines().set_index('WineID');catalog=load_catalog().set_index('WineID')
    qmap={q['question_id']:q for q in questions};qids=set(qmap)
    models=sorted(pq.model.unique())
    if not set(SEEDS+['ItemCF','UserCF','Content_Raw','Content_Processed']).issubset(models):
        raise ValueError('P4 baseline, reference or controlled comparison missing')
    if pq.duplicated(['model','question_id']).any():raise ValueError('Duplicate model/question observations')
    if len(pq)!=len(questions)*len(models):raise ValueError('Unbalanced question coverage')
    meta=pd.DataFrame([{'question_id':q['question_id'],'user_id':q['user_id'],'history_len':len(q['history']),
         'answer_wine_id':answers[q['question_id']],'answer_is_tail':catalog.loc[answers[q['question_id']],'PopGroup']=='tail',
         'wine_type':wines.loc[answers[q['question_id']],'Type'],'n_candidates':len(q['candidates'])} for q in questions]).set_index('question_id')
    meta['history_bucket']=pd.cut(meta.history_len,[2,4,6,9,np.inf],labels=['3-4','5-6','7-9','10+']).astype(str)
    pq['top10_ids']=pq.top10_wine_ids.map(lambda x:[int(w) for w in str(x).split(',')])
    candidates={q['question_id']:set(q['candidates']) for q in questions}
    for m,g in pq.groupby('model'):
        if set(g.question_id)!=qids:raise ValueError(f'Incomplete questions for {m}')
    for field in ['user_id','history_len','answer_wine_id','answer_is_tail']:
        expected=pq.question_id.map(meta[field])
        if not np.array_equal(pq[field].to_numpy(),expected.to_numpy()):raise ValueError(f'P1/P4 mismatch: {field}')
    if (pq['rank']>pq.question_id.map(meta.n_candidates)).any():raise ValueError('Answer rank exceeds candidate count')
    exact=rank_metrics(pq['rank'])
    for metric,values in exact.items():
        if metric in pq and not np.allclose(pq[metric],values,atol=1e-12,rtol=0):raise ValueError('Metric mismatch: '+metric)
        pq[metric]=values
    for row in pq.itertuples():
        ids=row.top10_ids
        if len(ids)!=10 or len(set(ids))!=10 or not set(ids).issubset(candidates[row.question_id]):
            raise ValueError('Invalid Top-10: '+row.question_id)
        if (row.answer_wine_id in ids)!=(row.rank<=10) or (row.rank<=10 and ids[row.rank-1]!=row.answer_wine_id):
            raise ValueError('Top-10 and answer rank disagree')
    return pq,main,official_slices,pairwise,costs,bpr,meta,qmap,wines,catalog


def calculate_slices(pq,meta,catalog):
    tail=set(catalog.index[catalog.PopGroup=='tail']);rows=[]
    definitions=[('overall','all',meta.index),('popularity','head',meta.index[~meta.answer_is_tail]),
                 ('popularity','tail',meta.index[meta.answer_is_tail])]
    definitions += [('history',v,meta.index[meta.history_bucket==v]) for v in ['3-4','5-6','7-9','10+']]
    definitions += [('wine_type',v,meta.index[meta.wine_type==v]) for v in sorted(meta.wine_type.unique())]
    for m,g in pq.groupby('model',sort=False):
        g=g.set_index('question_id')
        for dimension,label,qids in definitions:
            part=g.loc[qids];ids=[w for block in part.top10_ids for w in block]
            rows.append({'model':m,'dimension':dimension,'slice':label,'n':len(part),
                **{k:float(part[k].mean()) for k in ['HR@10','NDCG@10','MRR','MRR@10']},
                'hits@10':int((part['rank']<=10).sum()),'Coverage@10':len(set(ids))/len(catalog),
                'TailShare@10':sum(w in tail for w in ids)/len(ids),'small_group':len(part)<30,
                'aggregation':'single frozen run','n_seeds':1})
    result=pd.DataFrame(rows);agg=[]
    metrics=['HR@10','NDCG@10','MRR','MRR@10','hits@10','Coverage@10','TailShare@10']
    for (dim,label),g in result[result.model.isin(SEEDS)].groupby(['dimension','slice'],sort=False):
        if set(g.model)!=set(SEEDS):raise ValueError('Missing BPR seed')
        r={'model':'BPR_MF','dimension':dim,'slice':label,'n':int(g.n.iloc[0]),'small_group':bool(g.small_group.iloc[0]),
           'aggregation':'mean over seeds, not pooled users or an ensemble ranking','n_seeds':3}
        for k in metrics:r[k]=float(g[k].mean());r[k+'_std']=float(g[k].std(ddof=1))
        agg.append(r)
    return pd.concat([result,pd.DataFrame(agg)],ignore_index=True)


def verify_official(slices,main,official_slices,pairwise,pq,bpr):
    mapping={'overall':('overall','all'),'head items':('popularity','head'),'tail items':('popularity','tail'),
             **{f'history {b}':('history',b) for b in ['3-4','5-6','7-9','10+']}}
    ix=slices.set_index(['model','dimension','slice']);checked=0
    for r in official_slices.to_dict('records'):
        dim,label=mapping[r['slice']];calc=ix.loc[r['model'],dim,label]
        for key in ['n','HR@10','NDCG@10','MRR','MRR@10','hits@10','Coverage@10','TailShare@10']:
            if not np.isclose(calc[key],r[key],atol=1e-12,rtol=0):raise ValueError(f'Official slice mismatch: {r["model"]} {r["slice"]} {key}')
            checked+=1
    for r in main.to_dict('records'):
        calc=ix.loc[r['model'],'overall','all'];tl=ix.loc[r['model'],'popularity','tail'];hd=ix.loc[r['model'],'popularity','head']
        values={k:calc[k] for k in ['n','HR@10','NDCG@10','MRR','MRR@10','Coverage@10','TailShare@10']}
        values.update({'NDCG@10_head':hd['NDCG@10'],'NDCG@10_tail':tl['NDCG@10'],'tail_hits':tl['hits@10'],'tail_questions':tl['n']})
        for key,v in values.items():
            if not np.isclose(v,r[key],atol=1e-12,rtol=0):raise ValueError(f'Official main mismatch: {r["model"]} {key}')
            checked+=1
    piv={k:pq.pivot(index='question_id',columns='model',values=k) for k in ['HR@10','NDCG@10']}
    stat_checks=[]
    for row in pairwise.to_dict('records'):
        p=piv[row['metric']];d=p[row['model_a']]-p[row['model_b']]
        calc=bootstrap(d.to_numpy(),int(row['n_boot']),int(row['seed']))
        for key,v in calc.items():
            if not np.isclose(v,row[key],atol=1e-12,rtol=0):raise ValueError(f'Official pairwise mismatch {row["model_a"]}/{row["model_b"]}/{key}')
        stat_checks.append({'model_a':row['model_a'],'model_b':row['model_b'],'metric':row['metric'],'bootstrap_reproduced':True})
    for metric,g in pairwise.groupby('metric',sort=False):
        if not np.allclose(holm(g.p_boot),g.p_holm,atol=1e-12,rtol=0):raise ValueError('P4 Holm family mismatch')
    means=main.set_index('model')
    for key in ['HR@10','NDCG@10','MRR','NDCG@10_tail','Coverage@10']:
        if not np.isclose(means.loc[SEEDS,key].mean(),bpr[key],atol=1e-12):raise ValueError('BPR mean mismatch')
        if not np.isclose(means.loc[SEEDS,key].std(ddof=1),bpr[key+'_std'],atol=1e-12):raise ValueError('BPR std mismatch')
    return {'aggregate_cells_verified':checked,'bootstrap_rows_reproduced':len(stat_checks),
            'holm_families':'16 comparisons separately for NDCG@10 and HR@10, as supplied by P4',
            'bpr_seed_mean_std_verified':True},pd.DataFrame(stat_checks)


def paired_patterns(pq,meta):
    rank=pq.pivot(index='question_id',columns='model',values='rank');rows=[]
    pairs=[('ItemCF','UserCF'),('ItemCF','BPR_MF_s0'),('Content_Processed','Content_Raw'),
           ('FixedHybrid_Processed','FixedHybrid_Raw'),('Content_Processed','ItemCF')]
    groupdefs=[('overall','all',meta.index),('popularity','head',meta.index[~meta.answer_is_tail]),
               ('popularity','tail',meta.index[meta.answer_is_tail])]
    groupdefs += [('history',b,meta.index[meta.history_bucket==b]) for b in ['3-4','5-6','7-9','10+']]
    for a,b in pairs:
        for dim,label,idx in groupdefs:
            pa,pb=rank.loc[idx,a],rank.loc[idx,b];ha,hb=pa<=10,pb<=10
            r={'model_a':a,'model_b':b,'dimension':dim,'slice':label,'n':len(idx),
               'a_only_hit':int((ha&~hb).sum()),'b_only_hit':int((~ha&hb).sum()),
               'both_hit':int((ha&hb).sum()),'both_miss':int((~ha&~hb).sum()),
               'rank_improved':int((pa<pb).sum()),'rank_worsened':int((pa>pb).sum()),'rank_tied':int((pa==pb).sum())}
            da=rank_metrics(pa)['NDCG@10'];db=rank_metrics(pb)['NDCG@10']
            r.update(bootstrap(da-db));r['inference_scope']='descriptive post-hoc slice; no multiplicity correction'
            rows.append(r)
    return pd.DataFrame(rows)


def wine_record(wid,wines,catalog):
    w=wines.loc[int(wid)];c=catalog.loc[int(wid)] if int(wid) in catalog.index else None
    return {'WineID':int(wid),'name':w.WineName,'type':w.Type,'country':w.Country,
            'region_id':int(w.RegionID),'region':w.RegionName,'winery_id':int(w.WineryID),'winery':w.WineryName,
            'grapes':w.Grapes,'ABV':float(w.ABV),'HistoryLikes':int(c.HistoryLikes) if c is not None else None,
            'pop_group':c.PopGroup if c is not None else 'outside catalog'}


def case_evidence(history,answer,positive_users,features):
    co=[];facts=[];content={}
    ans_users=positive_users.get(answer['WineID'],set())
    for h in history:
        users=positive_users.get(h['WineID'],set());overlap=len(users&ans_users)
        cos=overlap/np.sqrt(len(users)*len(ans_users)) if users and ans_users else 0.
        co.append({'history_WineID':h['WineID'],'answer_history_likes':len(ans_users),'history_item_likes':len(users),
                   'co_liking_users_before_2020':overlap,'item_cosine':float(cos)})
        for key in ['type','country','region_id','winery_id']:
            if h[key]==answer[key]:facts.append({'history_WineID':h['WineID'],'field':key,'value':h[key],'supported':True})
        overlap_grapes=sorted(set(h['grapes'])&set(answer['grapes']))
        for grape in overlap_grapes:facts.append({'history_WineID':h['WineID'],'field':'grape','value':grape,'supported':True})
    for variant,z in features.items():
        X=z['X'].astype(float);lookup={int(w):i for i,w in enumerate(z['wine_ids'])}
        profile=X[[lookup[h['WineID']] for h in history]].mean(axis=0);profile/=max(np.linalg.norm(profile),1e-12)
        contributions=profile*X[lookup[answer['WineID']]];fields={}
        for name,value in zip(z['vocab'],contributions):fields[str(name).split('=')[0]]=fields.get(str(name).split('=')[0],0.)+float(value)
        top=np.argsort(-contributions,kind='stable')[:20]
        content[variant]={'cosine_score':float(contributions.sum()),'field_contributions':fields,
                          'nonzero_feature_contributions':[{'feature':str(z['vocab'][j]),'contribution':float(contributions[j])} for j in top if contributions[j]>0]}
    return {'itemcf_answer_mean_cosine':float(np.mean([r['item_cosine'] for r in co])),
            'itemcf_history_pair_evidence':co,'shared_attributes':facts,'content_answer_decomposition':content,
            'scope':'Post-hoc decomposition of fixed scoring formulas on selected cases only. No full ranking generation, training, tuning or causal intervention.'}


def select_cases(pq,meta,qmap,wines,catalog):
    ranks=pq.pivot(index='question_id',columns='model',values='rank')
    top=pq.set_index(['model','question_id']).top10_ids.to_dict()
    rules=[('helps','R1',(ranks.ItemCF<=10)&(ranks.UserCF>10)&(ranks[SEEDS]>10).all(axis=1),ranks.UserCF-ranks.ItemCF,
            'ItemCF hits, UserCF and all three BPR seeds miss; greatest UserCF minus ItemCF rank, then question ID'),
           ('hurts','R2',(ranks.ItemCF>10)&(ranks.UserCF<=10),ranks.ItemCF-ranks.UserCF,
            'UserCF hits and ItemCF misses; greatest ItemCF minus UserCF rank, then question ID'),
           ('different','R3',(ranks.Content_Processed<=10)&(ranks.Content_Raw>10)&(ranks.ItemCF>10)&(ranks.UserCF>10)&meta.answer_is_tail.reindex(ranks.index),ranks.Content_Raw-ranks.Content_Processed,
            'Tail answer: processed content hits, raw content and both neighborhood CFs miss; greatest raw minus processed rank, then question ID')]
    hist=pd.read_csv(ROOT/'data/dataset/history.csv');positive=hist[hist.Liked==1]
    users={int(w):set(g.UserID.astype(int)) for w,g in positive.groupby('WineID')}
    features={v:dict(np.load(tracked(ROOT/f'EDA/processed/item_features_{v}.npz'),allow_pickle=False)) for v in ['raw','processed']}
    cases=[];chosen=set();audit=[]
    for typ,reason,mask,gain,rule in rules:
        eligible=gain[mask&~ranks.index.isin(chosen)].sort_values(ascending=False,kind='stable')
        if eligible.empty:raise ValueError('No case satisfying '+typ+'; do not fabricate one')
        qid=eligible.index[0];chosen.add(qid);q=qmap[qid]
        history=[wine_record(w,wines,catalog) for w in q['history']]
        answer=wine_record(meta.loc[qid,'answer_wine_id'],wines,catalog)
        evidence=case_evidence(history,answer,users,features)
        case={'case_id':f'C{len(cases)+1}','type':typ,'reason_id':reason,'question_id':qid,'user_id':int(q['user_id']),
              'selection_rule':rule,'eligible_questions':len(eligible),'history':history,'answer':answer,
              'answer_rank':{m:int(ranks.loc[qid,m]) for m in ranks.columns},
              'top10':{m:[wine_record(w,wines,catalog) for w in top[m,qid]] for m in ranks.columns},'evidence':evidence}
        cases.append(case)
        for fact in evidence['shared_attributes']:audit.append({'case_id':case['case_id'],'answer_WineID':answer['WineID'],**fact,'source':'data/dataset/wines.csv'})
        for variant,r in evidence['content_answer_decomposition'].items():
            if not np.isclose(sum(r['field_contributions'].values()),r['cosine_score'],atol=1e-12):raise ValueError('Feature contributions do not sum to cosine')
    return cases,pd.DataFrame(audit)


def cost_table(costs,main):
    cost=costs.copy()
    cost['timing_scope']=np.where(cost.model.str.startswith('BPR_MF_s'),'batch matrix score computation only; no candidate sort or serialization',
            np.where(cost.model=='UserCF','batch neighbor lookup and score computation; no candidate sort or serialization',
                     'per-question scores + quantized full candidate sort + record assembly; excludes writing/checking'))
    cost['build_scope']=np.where(cost.source=='P3','incremental build with recommend._shared caches; not independent cold-start build',
                                np.where(cost.model=='UserCF','history matrix and normalized user structures','matrix creation + BPR iterative training'))
    num=['p2_prep_sec','model_build_sec','total_offline_sec','infer_sec','infer_ms_per_q']
    seeds=cost[cost.model.isin(SEEDS)];agg={k:float(seeds[k].mean()) for k in num}
    agg.update({'model':'BPR_MF','source':'P4','setting':'mean over 3 fixed seeds; per-seed training cost',
                'uses_p2_features':False,'n_questions':4079,'timing_scope':seeds.iloc[0].timing_scope,'build_scope':seeds.iloc[0].build_scope})
    for k in num:agg[k+'_std']=float(seeds[k].std(ddof=1))
    cost=pd.concat([cost,pd.DataFrame([agg])],ignore_index=True)
    return cost.merge(main[['model','HR@10','NDCG@10','NDCG@10_tail','Coverage@10']],on='model',validate='one_to_one')


def read_comparable_costs(out):
    path = out / 'comparable_costs_validation.csv'
    if not path.exists():
        return None
    costs = pd.read_csv(path)
    seeds = costs[costs.model.isin(SEEDS)]
    columns = ['cold_build_sec', 'batch_score_sec', 'candidate_sort_record_sec',
               'batch_inference_sec', 'amortized_ms_per_question']
    average = seeds[columns].mean().to_dict()
    average.update({f'{key}_std': value for key, value in seeds[columns].std(ddof=1).items()})
    average.update(model='BPR_MF', n_questions=int(seeds.n_questions.iloc[0]))
    return pd.concat([costs, pd.DataFrame([average])], ignore_index=True)


def figures(out,slices,main,pairwise,costs,cases,comparable):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    dest=out/'figures';dest.mkdir(exist_ok=True)
    palette={'ItemCF':'#247caa','UserCF':'#b64a5d','BPR_MF':'#c7a14a','Content_Processed':'#438c66','FixedHybrid_Processed':'#a59ac3'}
    names={'BPR_MF':'BPR (3-seed mean)','Content_Processed':'Content processed','FixedHybrid_Processed':'Hybrid processed'}
    def save(fig,name):
        fig.savefig(dest/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.3));models=list(palette)
    for ax,(dim,labels,title) in zip(axes,[('popularity',['head','tail'],'Answer popularity'),('history',['3-4','5-6','7-9','10+'],'Liked wines in history')]):
        width=.8/len(models)
        for j,m in enumerate(models):
            part=slices[(slices.model==m)&(slices.dimension==dim)].set_index('slice').loc[labels]
            ax.bar(np.arange(len(labels))+(j-(len(models)-1)/2)*width,part['NDCG@10'],width,color=palette[m],label=names.get(m,m))
        ns=slices[(slices.model=='ItemCF')&(slices.dimension==dim)].set_index('slice').loc[labels,'n']
        ax.set_xticks(range(len(labels)),[f'{v}\nn={n:,}' for v,n in zip(labels,ns)])
        ax.set_ylabel('NDCG@10');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(fontsize=8);fig.suptitle('Formal Test: slice analysis (4,079 questions)',fontweight='bold');fig.tight_layout();save(fig,'fig1_test_slices')
    choices=[('ItemCF','UserCF'),('ItemCF','BPR_MF_s0'),('Content_Processed','Content_Raw'),('FixedHybrid_Processed','FixedHybrid_Raw'),('FE_EASEmax_Processed','FE_EASEmax_Raw'),('FE_EASE_Processed','FE_EASE_Raw')]
    selected=pairwise[pairwise.metric=='NDCG@10'].set_index(['model_a','model_b']).loc[choices]
    fig,ax=plt.subplots(figsize=(10,4.7))
    for i,((a,b),r) in enumerate(selected.iterrows()):
        color='#247caa' if r['sig_holm_0.05'] else '#8c98a4'
        ax.plot([r.ci95_low,r.ci95_high],[i,i],color=color,lw=2);ax.scatter([r['diff']],[i],color=color,zorder=3)
    ax.set_yticks(range(len(choices)),[f'{a} − {b}' for a,b in choices]);ax.invert_yaxis();ax.axvline(0,color='#b64a5d',ls='--',lw=1)
    ax.set_xlabel('NDCG@10 difference and P4 paired-bootstrap 95% CI');ax.set_title('Formal Test: gray = not significant after P4 Holm correction')
    fig.tight_layout();save(fig,'fig2_test_uncertainty')
    show=['MostPop','UserCF','BPR_MF','ItemCF','Content_Processed','FixedHybrid_Processed','EASE','FE_EASEmax_Processed']
    m=main.set_index('model').loc[show];fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,col,title in [(axes[0],'NDCG@10','Overall accuracy'),(axes[1],'NDCG@10_tail','Tail-answer accuracy (n=1,078)')]:
        ax.barh(range(len(show)),m[col],color=[palette.get(k,'#8c98a4') for k in show]);ax.set_yticks(range(len(show)),[names.get(k,k) for k in show]);ax.invert_yaxis();ax.set_xlabel(col);ax.set_title(title)
    fig.tight_layout();save(fig,'fig3_test_overall_tail')
    models = ['UserCF','BPR_MF','ItemCF','Content_Processed','FixedHybrid_Processed']
    if comparable is None:
        c = costs.set_index('model').loc[models]
        timing_columns = [('total_offline_sec', 'Reported offline total (s; cache affected)'),
                          ('infer_ms_per_q', 'Reported amortized scoring (ms/question)')]
        title = 'P4 reported timings with different scoring and sorting scopes'
    else:
        c = comparable.set_index('model').loc[models]
        timing_columns = [('cold_build_sec', 'Fresh-process build / fit (s)'),
                          ('amortized_ms_per_question', 'Scoring + full sort + records (ms/question)')]
        title = 'Comparable costs on 200 validation inputs (one BLAS thread)'
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax, (column, label) in zip(axes, timing_columns):
        ax.barh(range(len(c)),c[column],color=[palette[k] for k in c.index]);ax.set_yticks(range(len(c)),[names.get(k,k) for k in c.index]);ax.invert_yaxis();ax.set_xlabel(label)
    fig.suptitle(title,fontsize=11,fontweight='bold');fig.tight_layout();save(fig,'fig4_test_costs')
    cols=['MostPop','ItemCF','UserCF',*SEEDS,'Content_Raw','Content_Processed'];fig,ax=plt.subplots(figsize=(12.5,3.3));ax.axis('off')
    cells=[[c['case_id']+' '+c['question_id']]+[str(c['answer_rank'][m]) for m in cols] for c in cases]
    table=ax.table(cellText=cells,colLabels=['Case','Pop','ItemCF','UserCF','BPR s0','BPR s1','BPR s2','Content raw','Content proc'],loc='center',cellLoc='center')
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,2)
    for i,c in enumerate(cases,1):
        for j,m in enumerate(cols,1):
            if c['answer_rank'][m]<=10:table[i,j].set_facecolor('#d7eddf')
    ax.set_title('Formal Test cases: full-candidate answer rank (green = Top-10 hit)',fontweight='bold',pad=16);fig.tight_layout();save(fig,'fig5_test_cases')


def run(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    pq,main,official_slices,pairwise,costs,bpr,meta,qmap,wines,catalog=load_and_check(args.source)
    slices=calculate_slices(pq,meta,catalog)
    verification,stat_checks=verify_official(slices,main,official_slices,pairwise,pq,bpr)
    patterns=paired_patterns(pq,meta)
    cases,audit=select_cases(pq,meta,qmap,wines,catalog)
    ctable=cost_table(costs,main)
    comparable = read_comparable_costs(out)
    ranks=pd.DataFrame([{'case_id':c['case_id'],'reason_id':c['reason_id'],'question_id':c['question_id'],
                        'answer_WineID':c['answer']['WineID'],'answer_name':c['answer']['name'],
                        'answer_group':c['answer']['pop_group'],'history_len':len(c['history']),**c['answer_rank']} for c in cases])
    tables={'overall_results_test':main[~main.model.isin(SEEDS)],'seed_results_test':main[main.model.isin(SEEDS)],
            'slice_results_test':slices,'pairwise_stats_test':pairwise,'hit_transitions_test':patterns,
            'cost_comparison_test':ctable,'case_ranks_test':ranks,'attribute_audit_test':audit,
            'question_metadata_test':meta.reset_index(),'p4_statistic_checks':stat_checks}
    for name,table in tables.items():table.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')
    dump(out/'case_studies_test.json',{'split':'test','analysis_reference':'ItemCF; compares supplied methods, no new model selection',
                                     'bpr_case_handling':'three separate frozen seed rankings; no mean-rank or best-seed selection',
                                     'case_selection':'post-hoc illustrative fixed rules, not prevalence or causal evidence','cases':cases})
    dump(out/'bpr_seed_summary_test.json',bpr)
    with pd.ExcelWriter(out/'P5_Test_Analysis.xlsx',engine='openpyxl') as writer:
        sheets = dict(tables)
        if comparable is not None:
            sheets['comparable_costs'] = comparable
        for name,table in sheets.items():
            name=name[:31];table.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(48,max(12,max(len(str(x.value or '')) for x in list(col)[:80])+2))
        pd.DataFrame([{'source':'P4 formal Test outputs, 4,079 questions',
           'BPR':'summary = 3 seed means/std; pairwise tests from P4 use s0 only; no pooled or ensemble ranking',
           'statistics':'P4 source 16 comparisons per metric; supplementary slice CIs exploratory',
           'cost':'P4 batches and per-question ranking paths have different timing scopes',
           'comparable_costs':'Fixed Validation inputs, scoring through ranking assembly. See cost protocol for details.' if comparable is not None else 'Run benchmark_p5_costs.py before regenerating to include a comparable cost sheet.',
           'interpretability':'fixed-case formula decomposition and source attribute facts; not human or causal validation'}]).to_excel(writer,sheet_name='READ_ME',index=False)
    figures(out,slices,main,pairwise,ctable,cases,comparable)
    for p in ['model/P4_README.md','model/run_p4.py','model/p4_evaluate.py','model/p4_check.py','model/p4_baselines.py']:
        tracked(ROOT/p)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    manifest={'split':'test','data_source':'P4 committed formal Test results','source_commit':commit,'n_questions':len(meta),
       'n_seed_level_models':pq.model.nunique(),'n_summary_methods':len(tables['overall_results_test']),'metric_rows':len(pq),
       'reference_method':'ItemCF','reference_role':'existing P3 method for comparison, not selected on Test by P5',
       'baselines':['UserCF','BPR_MF'],'test_predictions_generated_by_p5':False,'models_trained_by_p5':False,'hyperparameters_changed_by_p5':False,
       'test_answers_read_for_analysis_validation':True,'formal_run_source':'model/P4_README.md, existing results/P4/test/',
       'canonical_rule':'P4 round scores to 9 decimals, score descending then WineID ascending',
       'official_statistics':verification,'supplementary_statistics':'paired bootstrap 2,000, seed 0; descriptive post-hoc slices, not multiplicity-adjusted',
       'case_ids':[c['question_id'] for c in cases],'attribute_assertions':len(audit),
       'interpretability':'selected fixed cases only: feature dot products and history-only item cosine; not new ranking generation or causal intervention',
       'cost_limits':['P3 timing uses shared warm caches','P4 UserCF/BPR times batch scores, omitting full candidate sorting and records',
                      'P3 timings include per-question scoring, candidate sorting and records','P2 feature preparation remains a previously reported 0.47 s',
                      'P4 file does not record machine details for this run; no hardware or CPU count is invented'],
       'inputs_sha256':HASHES,'runtime':{'python':platform.python_version(),**{p:version(p) for p in ['numpy','pandas','matplotlib','openpyxl']}},
       'analysis_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(out/'analysis_manifest_test.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['split','n_questions','n_seed_level_models','n_summary_methods','metric_rows','case_ids','test_predictions_generated_by_p5']},ensure_ascii=False,indent=2))
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'results/P4/test');p.add_argument('--out',type=Path,default=ROOT/'results/P5_Test')
    run(p.parse_args())
