import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sdoh_analysis import SDOHConfig, SDOHEvaluator, SDOHProcessor, BATCH_STRUCTURE, load_prompts, fill_prompt
from sdoh_analysis.processor import parse_response
from sdoh_analysis.visualizer import SDOHVisualizer
from scripts.parse_predictions import convert

class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = SDOHConfig()
        self.e = SDOHEvaluator(self.config)
        self.p = pd.DataFrame({'record_id':['a','b'], 'Financial_Toxicity':['Presence','Absence']})
        self.g = pd.DataFrame({'record_id':['a','b'], 'Financial Toxicity':['Presence','Absence']})

    def test_valid_metrics(self):
        m=self.e.evaluate(self.p,self.g)['Financial_Toxicity']
        self.assertEqual(m['accuracy'],1)
        self.assertEqual(m['kappa'],1)
        self.assertEqual(m['n'],2)

    def test_invalid_and_missing_labels_rejected(self):
        for value in ['INVALID', None, np.nan]:
            for target in ['prediction','reference']:
                p,g=self.p.copy(),self.g.copy()
                if target=='prediction': p.loc[0,'Financial_Toxicity']=value
                else: g.loc[0,'Financial Toxicity']=value
                with self.assertRaises(ValueError): self.e.evaluate(p,g)

    def test_explicit_aliases(self):
        p=self.p.copy();p['Financial_Toxicity']=['Yes','No']
        self.assertEqual(self.e.evaluate(p,self.g)['Financial_Toxicity']['accuracy'],1)

    def test_duplicate_and_missing_ids(self):
        for bad in [pd.concat([self.p,self.p]),self.p.drop(columns='record_id'),self.p.assign(record_id=[None,'b'])]:
            with self.assertRaises(ValueError): self.e.evaluate(bad,self.g)

    def test_unmatched_ids(self):
        with self.assertRaisesRegex(ValueError,'Unmatched'): self.e.evaluate(self.p.iloc[:1],self.g)

    def test_missing_reference_domain(self):
        with self.assertRaises(ValueError): self.e.evaluate(self.p,self.g.drop(columns='Financial Toxicity'))

    def test_raw_shape_rejected(self):
        with self.assertRaisesRegex(ValueError,'No prediction'): self.e.evaluate(self.p.rename(columns={'Financial_Toxicity':'output'}),self.g)

    def test_status_rejected(self):
        with self.assertRaises(ValueError): self.e.evaluate(self.p.assign(Financial_Toxicity_status='api_error'),self.g)

    def test_same_name_error_extraction(self):
        p=pd.DataFrame({'record_id':['x'],'Employment':['Retired']})
        g=pd.DataFrame({'record_id':['x'],'Employment':['Employed']})
        result=self.e.extract_errors(p,g,'Employment','Employment','Employment')
        self.assertEqual(result.iloc[0]['prediction'],'Retired')
        self.assertEqual(result.iloc[0]['reference'],'Employed')

    def test_mcnemar(self):
        result=self.e.mcnemar_test(['a']*6,['a']*6,['b']*5+['a'])
        self.assertAlmostEqual(result['p_value'],binomtest(5,5,.5).pvalue)
        with self.assertRaises(ValueError): self.e.mcnemar_test(['a'],[],['a'])

    def test_thresholds(self):
        self.assertEqual(self.e.check_thresholds(.95,.85),'meets_study_benchmark')
        self.assertEqual(self.e.check_thresholds(.79,.85),'below_study_benchmark')
        self.assertEqual(self.e.check_thresholds(.95,float('nan')),'undefined')

    def test_batch_aggregation_and_undefined_kappa(self):
        # Unequal sizes distinguish equal-batch averaging from pooled accuracy.
        preds=[];gold=[]
        for batch,n in [(2,2),(3,4),(4,2),(5,2)]:
            for i in range(n):
                p={'record_id':f'{batch}-{i}'};g={'record_id':p['record_id'],'batch':batch}
                for d,display in self.config.category_mapping.items():
                    labels=self.config.valid_labels[d]
                    true=labels[i%2];pred=true
                    if batch==3: pred=labels[(i+1)%2]
                    if d=='Food_Insecurity' and batch in (4,5):
                        true='Absence';pred='Presence' if batch==4 and i==0 else 'Absence'
                    p[d]=pred;g[display]=true
                preds.append(p);gold.append(g)
        result=self.e.evaluate_batches(pd.DataFrame(preds),pd.DataFrame(gold))
        self.assertEqual(result['domains']['Employment']['accuracy']['mean'],.75)
        self.assertEqual(result['batches'][4]['Food_Insecurity']['kappa'],0)
        self.assertTrue(np.isnan(result['batches'][5]['Food_Insecurity']['kappa']))
        self.assertEqual(result['domains']['Food_Insecurity']['kappa']['n_defined'],3)
        self.assertEqual(result['domains']['Food_Insecurity']['kappa']['mean'],0)
        with self.assertRaises(ValueError):
            self.e.evaluate_batches(pd.DataFrame(preds).assign(batch=2),pd.DataFrame(gold))

class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.config=SDOHConfig(sdoh_categories=['Food_Insecurity'])
        self.p=SDOHProcessor.__new__(SDOHProcessor)
        self.p.config=self.config;self.p.prompts=load_prompts();self.p.backend='databricks'

    def test_parse_failure_is_missing(self):
        self.assertIsNone(parse_response('bad','Food_Insecurity',self.config)[0])
        self.assertEqual(parse_response('CATEGORY: Presence\nRATIONALE: food bank','Food_Insecurity',self.config)[0],'Presence')

    def test_api_failure_is_missing(self):
        self.p._call_model=Mock(side_effect=RuntimeError('failure'))
        out=self.p.classify_note('synthetic note','openai-gpt-4-1')
        self.assertIsNone(out['predictions']['Food_Insecurity'])
        self.assertEqual(out['statuses']['Food_Insecurity_status'],'api_error')

    def test_parse_failure_status(self):
        self.p._call_model=Mock(return_value='bad')
        out=self.p.classify_note('synthetic note','openai-gpt-4-1')
        self.assertEqual(out['statuses']['Food_Insecurity_status'],'parse_error')

    def test_empty_note_preserved(self):
        out=self.p.process_notes(pd.DataFrame({'record_id':['a'],'note_text':[None]}),'openai-gpt-4-1')
        self.assertEqual(len(out),1)
        self.assertEqual(out.iloc[0]['Food_Insecurity_status'],'empty_input')

    def test_patient_order_and_missing_text(self):
        self.p._call_model=Mock(return_value='CATEGORY: Absence\nRATIONALE: none')
        self.p.process_patient_level(pd.DataFrame({'csn':['p']*3,'note_text':['FIRST',None,'SECOND']}),'openai-gpt-4-1')
        prompt=self.p._call_model.call_args.args[0]
        self.assertIn('FIRST\n\n===== NEW NOTE =====\n\nSECOND',prompt)
        self.assertNotIn('None',prompt)

    def test_patient_override(self):
        self.config.patient_max_tokens=8192;self.config.max_tokens=1234
        self.p._call_model=Mock(return_value='CATEGORY: Absence\nRATIONALE: none')
        self.p.classify_note('text','openai-gpt-4-1',patient_level=True)
        self.assertEqual(self.p._call_model.call_args.args[2].max_tokens,8192)
        self.p.classify_note('text','openai-gpt-4-1')
        self.assertEqual(self.p._call_model.call_args.args[2].max_tokens,1234)

    def test_openai_parameters(self):
        self.p.backend='openai';self.p.client=Mock()
        self.p.client.responses.create.return_value=SimpleNamespace(output_text='CATEGORY: Absence\nRATIONALE: none')
        self.config.max_tokens=1234;self.config.temperature=.2
        self.p.classify_note('text','gpt-4.1')
        args=self.p.client.responses.create.call_args.kwargs
        self.assertEqual(args['max_output_tokens'],1234);self.assertEqual(args['temperature'],.2)

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError): self.p.classify_note('text','unrecognized')

class ArtifactsTests(unittest.TestCase):
    def test_batch_counts(self):
        self.assertEqual([v['notes'] for v in BATCH_STRUCTURE.values()],[191,211,266,233,250])
        self.assertEqual(sum(v['patients'] for v in BATCH_STRUCTURE.values()),97)

    def test_full_prompts(self):
        prompts=load_prompts();self.assertEqual(len(prompts),5)
        for d,text in prompts.items():
            self.assertEqual(text.count('{text}'),1)
            self.assertIn('SYNTHETIC',fill_prompt(d,'SYNTHETIC'))
            self.assertGreater(len(text),2000)
        self.assertIn('older or same as 70',prompts['Employment'])

    def test_conversion(self):
        f=pd.DataFrame({'record_id':['a','b'],'domain':['Employment']*2,
            'output':['CATEGORY: Retired\nRATIONALE: retired','bad'],'status':['ok','ok']})
        out=convert([f]);self.assertEqual(out.iloc[0].Employment,'Retired')
        self.assertIsNone(out.iloc[1].Employment)
        self.assertEqual(out.iloc[1].Employment_status,'parse_error')
        with self.assertRaises(ValueError): convert([f,f])

    def test_dry_run_not_prediction(self):
        f=pd.DataFrame({'record_id':['a'],'domain':['Employment'],
            'output':['CATEGORY: Retired\nRATIONALE: example'],'status':['dry_run']})
        self.assertIsNone(convert([f]).iloc[0].Employment)

    def test_visualizations(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as d:
            v=SDOHVisualizer(d)
            with patch.object(v,'_save',side_effect=lambda fig,name: fig):
                fig=v.documented_vs_reported([{'domain':'A','agreement':.7,'kappa':.5}])
                # Bands span x, rather than the categorical y coordinate.
                patch0=fig.axes[1].patches[1]
                self.assertAlmostEqual(patch0.get_width(),.2)
                plt.close(fig)
                fig=v.iaa_bar({'A':{'absolute_match_rate':.9,'kappa':.8}})
                self.assertEqual([p.get_height() for p in fig.axes[0].patches],[.9,.8]);plt.close(fig)
            output=v.note_vs_patient({'A':.94},{'A':.88},note_sd={'A':.01},patient_sd={'A':.04})
            self.assertTrue(Path(output).is_file())

if __name__=='__main__': unittest.main()
