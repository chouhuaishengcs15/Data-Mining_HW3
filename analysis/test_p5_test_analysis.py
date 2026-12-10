"""Check P5 formal Test interpretation against saved P4 results; never retrain."""
import hashlib
import json
import os
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import p5_test_analysis as p5


class StatisticalChecks(unittest.TestCase):
    def test_rank_metrics_at_boundary(self):
        m=p5.rank_metrics([1,2,10,11])
        np.testing.assert_array_equal(m['HR@10'],[1,1,1,0])
        np.testing.assert_allclose(m['NDCG@10'],[1,1/np.log2(3),1/np.log2(11),0])
        for bad in [[0],[1.5],[np.nan]]:
            with self.assertRaises(ValueError):p5.rank_metrics(bad)

    def test_paired_zero_difference_and_reproducibility(self):
        self.assertEqual(p5.bootstrap(np.zeros(20),200,3)['diff'],0)
        self.assertEqual(p5.bootstrap(np.zeros(20),200,3)['p_boot'],1)
        d=np.array([1,0,-.5,0,.25])
        self.assertEqual(p5.bootstrap(d,200,3),p5.bootstrap(d,200,3))

    def test_holm_reorders_correctly(self):
        np.testing.assert_allclose(p5.holm([.04,.01,.03]),[.06,.03,.06])


class FormalArtifactChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(os.environ.get('P5_RESULTS_DIR', p5.ROOT / 'analysis/p5_results'))
        if not (cls.out/'analysis_manifest_test.json').exists():
            raise unittest.SkipTest('Run p5_test_analysis.py first')
        cls.manifest=json.loads((cls.out/'analysis_manifest_test.json').read_text())
        cls.cases=json.loads((cls.out/'case_studies_test.json').read_text())['cases']

    def test_counts_and_no_prediction_rerun(self):
        m=self.manifest
        self.assertEqual(m['n_questions'],4079)
        self.assertEqual(m['n_seed_level_models'],15)
        self.assertEqual(m['n_summary_methods'],13)
        self.assertEqual(m['metric_rows'],4079*15)
        self.assertFalse(m['test_predictions_generated_by_p5'])
        self.assertFalse(m['models_trained_by_p5'])
        self.assertEqual(m['official_statistics']['bootstrap_rows_reproduced'],32)

    def test_source_files_unchanged(self):
        for name,expected in self.manifest['inputs_sha256'].items():
            self.assertEqual(hashlib.sha256((p5.ROOT/name).read_bytes()).hexdigest(),expected,name)

    def test_transition_partitions(self):
        t=pd.read_csv(self.out/'hit_transitions_test.csv')
        np.testing.assert_array_equal(t[['a_only_hit','b_only_hit','both_hit','both_miss']].sum(axis=1),t.n)
        np.testing.assert_array_equal(t[['rank_improved','rank_worsened','rank_tied']].sum(axis=1),t.n)
        r=t[(t.model_a=='ItemCF')&(t.model_b=='UserCF')&(t.dimension=='overall')].iloc[0]
        self.assertEqual(r.a_only_hit,190);self.assertEqual(r.b_only_hit,216)

    def test_cases_use_actual_seed_rankings(self):
        self.assertEqual(len(self.cases),3)
        self.assertEqual(len({c['question_id'] for c in self.cases}),3)
        for c in self.cases:
            a=c['answer']['WineID']
            self.assertNotIn(a,[h['WineID'] for h in c['history']])
            self.assertNotIn('BPR_MF',c['answer_rank'])  # no fictitious average ranking
            self.assertTrue(set(p5.SEEDS).issubset(c['answer_rank']))
            for model,rank in c['answer_rank'].items():
                ids=[w['WineID'] for w in c['top10'][model]]
                self.assertEqual(a in ids,rank<=10)
                if rank<=10:self.assertEqual(ids[rank-1],a)
        self.assertLessEqual(self.cases[0]['answer_rank']['ItemCF'],10)
        self.assertGreater(self.cases[0]['answer_rank']['UserCF'],10)
        self.assertGreater(self.cases[1]['answer_rank']['ItemCF'],10)
        self.assertLessEqual(self.cases[1]['answer_rank']['UserCF'],10)
        self.assertLessEqual(self.cases[2]['answer_rank']['Content_Processed'],10)
        self.assertGreater(self.cases[2]['answer_rank']['Content_Raw'],10)

    def test_field_contribution_sums(self):
        for c in self.cases:
            for result in c['evidence']['content_answer_decomposition'].values():
                self.assertAlmostEqual(sum(result['field_contributions'].values()),result['cosine_score'],places=12)
        r=self.cases[2]['evidence']['content_answer_decomposition']
        self.assertGreater(r['processed']['field_contributions']['winery'],r['raw']['field_contributions']['winery'])
        self.assertEqual(r['processed']['field_contributions']['grape'],0)

    def test_historical_overlap_is_supported(self):
        h=pd.read_csv(p5.ROOT/'data/dataset/history.csv');h=h[h.Liked==1]
        likes={int(w):set(g.UserID) for w,g in h.groupby('WineID')}
        for c in self.cases:
            answer=likes[c['answer']['WineID']]
            for r in c['evidence']['itemcf_history_pair_evidence']:
                other=likes.get(r['history_WineID'],set())
                self.assertEqual(len(answer&other),r['co_liking_users_before_2020'])
                expected=len(answer&other)/np.sqrt(len(answer)*len(other)) if answer and other else 0
                self.assertAlmostEqual(expected,r['item_cosine'],places=12)

    def test_bpr_seed_aggregation_not_user_pooling(self):
        main=pd.read_csv(self.out/'overall_results_test.csv').set_index('model')
        seeds=pd.read_csv(self.out/'seed_results_test.csv')
        self.assertEqual(len(seeds),3)
        self.assertEqual(main.loc['BPR_MF','n'],4079)
        for key in ['HR@10','NDCG@10']:
            self.assertAlmostEqual(main.loc['BPR_MF',key],seeds[key].mean(),places=11)
            self.assertAlmostEqual(main.loc['BPR_MF',key+'_std'],seeds[key].std(ddof=1),places=11)

    def test_source_attribute_assertions(self):
        wines=p5.load_wines().set_index('WineID')
        mapping={'type':'Type','country':'Country','region_id':'RegionID','winery_id':'WineryID'}
        for c in self.cases:
            a=wines.loc[c['answer']['WineID']]
            for fact in c['evidence']['shared_attributes']:
                h=wines.loc[fact['history_WineID']]
                if fact['field']=='grape':
                    self.assertIn(fact['value'],set(a.Grapes)&set(h.Grapes))
                else:
                    self.assertEqual(a[mapping[fact['field']]],fact['value'])
                    self.assertEqual(h[mapping[fact['field']]],fact['value'])

    def test_unequal_timing_scope_is_preserved(self):
        c=pd.read_csv(self.out/'cost_comparison_test.csv').set_index('model')
        self.assertIn('no candidate sort',c.loc['BPR_MF','timing_scope'])
        self.assertIn('quantized full candidate sort',c.loc['ItemCF','timing_scope'])
        self.assertIn('not independent cold-start',c.loc['ItemCF','build_scope'])

    def test_comparable_cost_snapshot_scope_and_arithmetic(self):
        d=pd.read_csv(self.out/'comparable_costs_validation.csv')
        self.assertEqual(len(d),15)
        self.assertEqual(d.question_ids_sha256.nunique(),1)
        self.assertTrue((d.n_questions==200).all())
        self.assertFalse(d.answers_read.any());self.assertFalse(d.test_queries_read.any())
        np.testing.assert_allclose(d.batch_inference_sec,d.batch_score_sec+d.candidate_sort_record_sec,atol=1e-10)
        np.testing.assert_allclose(d.amortized_ms_per_question,d.batch_inference_sec*5,atol=1e-10)
        protocol=json.loads((self.out/'comparable_cost_protocol.json').read_text())
        self.assertFalse(protocol['formal_test_predictions_generated'])
        self.assertEqual(protocol['threads']['OPENBLAS_NUM_THREADS'],'1')

    def test_cost_worker_blocks_both_answer_files(self):
        from benchmark_p5_costs import answer_guard
        for name in ['data/dataset/val_answers.jsonl','data/dataset/test_answers.jsonl','/data/example/data/source/ratings.csv']:
            with self.assertRaises(PermissionError):answer_guard('open',(name,'r',0))
        answer_guard('open',('data/dataset/val_questions.jsonl','r',0))


if __name__=='__main__':unittest.main(verbosity=2)
