"""Guard reviewer-visible failure modes: identity joins, missingness and mutable inputs."""
import csv
import json
from pathlib import Path
import sys
import subprocess
import shutil
import tempfile
import unittest
import tracemalloc
from unittest import mock
from types import SimpleNamespace

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from common_input import prepare_row,read_csv,digest,chains
from pipeline import failure,merge_csv,validate_predictions,main,write_json,write_jsonl


class ReviewerContract(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.directory=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def output(self,values):
        path=self.directory/'out.jsonl'
        path.write_text(''.join(json.dumps(v)+'\n' for v in values),encoding='utf-8')
        return path
    def valid(self,identity,score):
        return dict(id=identity,method='NecTo',status='scored',score=score,
            input_sha256='abc',protocol_id='real-test-contract',model_forward=True)
    def test_reordered_predictions_preserve_duplicate_observation_rows_and_labels(self):
        requests=[dict(id='obs1',input_sha256='abc'),dict(id='obs2',input_sha256='abc')]
        predictions=validate_predictions(self.output([self.valid('obs2',2),self.valid('obs1',1)]),requests,'NecTo')
        rows=[dict(id='obs1',mutation='same',measurement='0.3'),dict(id='obs2',mutation='same',measurement='0.7')]
        path=self.directory/'merged.csv'
        merge_csv(path,['id','mutation','measurement'],rows,['NecTo'],{'NecTo':predictions})
        with path.open(encoding='utf-8-sig',newline='') as stream: merged=list(csv.DictReader(stream))
        self.assertEqual([(r['id'],r['measurement'],r['NecTo']) for r in merged],[('obs1','0.3','1'),('obs2','0.7','2')])
    def test_unknown_duplicate_hash_and_nonfinite_predictions_are_rejected(self):
        requests=[dict(id='obs1',input_sha256='abc')]
        for values in ([self.valid('unknown',1)],[self.valid('obs1',1)]*2,
                [dict(self.valid('obs1',1),input_sha256='changed')],[self.valid('obs1',float('nan'))],
                [dict(self.valid('obs1',1),model_forward=False)]):
            with self.subTest(values=values),self.assertRaises(ValueError):
                validate_predictions(self.output(values),requests,'NecTo')
    def test_malformed_runner_records_and_false_noops_are_rejected(self):
        requests=[dict(id='obs1',input_sha256='abc')]
        for values in ([[]],[dict(self.valid('obs1',1),id=[])],
                [dict(self.valid('obs1',1),status=[])],[dict(self.valid('obs1',1),status='noop')],
                [dict(self.valid('obs1',0),status='not_applicable',reason='skip')],
                [dict(self.valid('obs1',1),model_forward=False,metadata=[])],
                [dict(self.valid('obs1',1),model_forward=False,metadata={'frozen_table_reused':True,'native_forward_calls_in_session':'one'})]):
            with self.subTest(values=values),self.assertRaises(ValueError):
                validate_predictions(self.output(values),requests,'NecTo')
    def test_omitted_prediction_stays_missing_and_never_becomes_zero(self):
        requests=[dict(id='obs1',input_sha256='abc')]
        predictions=validate_predictions(self.output([]),requests,'NecTo')
        self.assertIsNone(predictions['obs1']['score']);self.assertEqual(predictions['obs1']['status'],'error')
        path=self.directory/'merged.csv'
        merge_csv(path,['id'],[{'id':'obs1'}],['NecTo'],{'NecTo':predictions})
        with path.open(encoding='utf-8-sig',newline='') as stream:row=next(csv.DictReader(stream))
        self.assertEqual(row['NecTo'],'');self.assertIn('omitted',row['NecTo__reason'])
    def test_compact_index_does_not_retain_large_metadata_and_preserves_full_output(self):
        blob='asset provenance '*8192
        requests=[dict(id=f'obs{i}',input_sha256='abc') for i in range(33)]
        raw=self.directory/'large-raw.jsonl';target=self.directory/'predictions.jsonl'
        with raw.open('w',encoding='utf-8',newline='') as stream:
            for i in range(32):
                value=dict(self.valid(f'obs{i}',i),metadata={'weights':blob,'source':['fixture.py']})
                stream.write(json.dumps(value)+'\n')
        tracemalloc.start()
        try:
            compact=validate_predictions(raw,requests,'NecTo',compact=True,copy_to=target)
            _,peak=tracemalloc.get_traced_memory()
        finally:tracemalloc.stop()
        self.assertEqual(len(compact),33)
        self.assertTrue(all(set(v)=={'score','status','reason','model_forward'} for v in compact.values()))
        self.assertLess(peak,raw.stat().st_size//2,'Repeated metadata accumulated in the parent index')
        self.assertTrue(target.read_bytes().startswith(raw.read_bytes()))
        with target.open(encoding='utf-8') as stream:
            first=json.loads(next(stream));remaining=[json.loads(line) for line in stream]
        self.assertEqual(first['metadata']['weights'],blob)
        self.assertEqual(remaining[-1]['id'],'obs32')
        self.assertEqual(remaining[-1]['status'],'error');self.assertIsNone(compact['obs32']['score'])
    def test_compact_copy_checks_cache_evidence_before_committing_full_records(self):
        requests=[dict(id='obs1',input_sha256='abc')]
        raw=self.output([dict(self.valid('obs1',1),model_forward=False,
            metadata={'frozen_table_reused':True,'native_forward_calls_in_session':0})])
        target=self.directory/'existing.jsonl';target.write_text('previous committed output\n')
        with self.assertRaisesRegex(ValueError,'in-session learned table'):
            validate_predictions(raw,requests,'NecTo',compact=True,copy_to=target)
        self.assertEqual(target.read_text(),'previous committed output\n')
        self.assertFalse(list(self.directory.glob('*.pending')))
    def test_noop_declaration_and_author_mapping_are_retained(self):
        path=BASE.parents[1]/'code/examples/1UBQ.pdb'
        request=prepare_row(dict(id='joint',task='folding',input_path=str(path),left='A',mutations='A:K27K;A:D52E'),self.directory)
        self.assertEqual(len(request['mutations']),2)
        self.assertEqual(request['mutations'][0]['sequence_index'],26)
        self.assertEqual(request['mutations'][0]['mutant'],'K')
        with self.assertRaises(ValueError):prepare_row(dict(id='bad',task='folding',input_path=str(path),mutations='A:D27E'),self.directory)
    def test_duplicate_ids_rejected_before_any_model(self):
        path=self.directory/'bad.csv';path.write_text('id,task,mutations\nx,folding,A:K27R\nx,folding,A:K27R\n')
        with self.assertRaises(ValueError):read_csv(path)
    def test_malformed_csv_and_chain_lists_fail_explicitly(self):
        path=self.directory/'bad.csv';path.write_text('task,mutations,id\nfolding,A:K27R\n')
        with self.assertRaisesRegex(ValueError,'Malformed CSV'):read_csv(path)
        for value in ('[1]','[null]','["AA"]'):
            with self.subTest(value=value),self.assertRaises(ValueError):chains(value)
    def planned_run(self):
        source=self.directory/'input.csv'
        pdb=BASE.parents[1]/'code/examples/1UBQ.pdb'
        with source.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['id','task','input_path','left','mutations'])
            writer.writeheader();writer.writerow(dict(id='x',task='folding',input_path=str(pdb),left='A',mutations='A:K27R'))
        args=['--input',str(source),'--methods','NecTo','--output',str(self.directory/'run')]
        with mock.patch.dict(sys.modules,{'runtime':SimpleNamespace(establish_identity=lambda *args:None)}):
            self.assertEqual(main(['plan',*args]),0)
        return args,self.directory/'run'
    def test_resume_rejects_output_receipt_from_a_different_mutation_contract(self):
        args,run=self.planned_run();request=json.loads((run/'requests.jsonl').read_text())
        directory=run/'methods/NecTo';directory.mkdir(parents=True)
        path=directory/'predictions.jsonl'
        write_jsonl(path,[dict(self.valid('x',1),input_sha256=request['input_sha256'])])
        write_json(directory/'receipt.json',dict(method='NecTo',sha256=digest(path),contract_fingerprint='a different mutation contract'))
        with mock.patch.dict(sys.modules,{'runtime':SimpleNamespace(establish_identity=lambda *args:None)}),mock.patch('pipeline.subprocess.run') as spawn:
            with self.assertRaisesRegex(ValueError,'receipt contract differs'):main(['run',*args,'--resume'])
            spawn.assert_not_called()
    def test_failed_runner_cannot_reuse_an_uncommitted_raw_file(self):
        args,run=self.planned_run();request=json.loads((run/'requests.jsonl').read_text())
        directory=run/'methods/NecTo';directory.mkdir(parents=True)
        write_jsonl(directory/'raw.jsonl',[dict(self.valid('x',123),input_sha256=request['input_sha256'])])
        with mock.patch.dict(sys.modules,{'runtime':SimpleNamespace(establish_identity=lambda *args:None)}),mock.patch('pipeline.subprocess.run',return_value=SimpleNamespace(returncode=1)):
            self.assertEqual(main(['run',*args,'--resume']),2)
        prediction=json.loads((directory/'predictions.jsonl').read_text())
        self.assertEqual(prediction['status'],'error');self.assertIsNone(prediction['score'])
        self.assertIn('Runner exited 1',prediction['reason'])
    def test_main_and_resume_use_compact_indexes_without_losing_runner_metadata(self):
        args,run=self.planned_run();request=json.loads((run/'requests.jsonl').read_text())
        metadata={'fixture':'large native asset receipt '*8192}
        def runner(command,**kwargs):
            raw=Path(command[command.index('--output')+1])
            write_jsonl(raw,[dict(self.valid('x',1),input_sha256=request['input_sha256'],metadata=metadata)])
            return SimpleNamespace(returncode=0)
        with mock.patch.dict(sys.modules,{'runtime':SimpleNamespace(establish_identity=lambda *args:None)}),mock.patch('pipeline.subprocess.run',side_effect=runner),mock.patch('pipeline.validate_predictions',wraps=validate_predictions) as validate:
            self.assertEqual(main(['run',*args,'--resume']),0)
            self.assertTrue(all(call.kwargs.get('compact') is True for call in validate.call_args_list))
        saved=run/'methods/NecTo/predictions.jsonl'
        self.assertEqual(json.loads(saved.read_text())['metadata'],metadata)
        saved_hash=digest(saved)
        with mock.patch.dict(sys.modules,{'runtime':SimpleNamespace(establish_identity=lambda *args:None)}),mock.patch('pipeline.subprocess.run') as spawn,mock.patch('pipeline.validate_predictions',wraps=validate_predictions) as validate:
            self.assertEqual(main(['run',*args,'--resume']),0)
            spawn.assert_not_called()
            self.assertTrue(all(call.kwargs.get('compact') is True for call in validate.call_args_list))
        self.assertEqual(digest(saved),saved_hash)
    def test_resume_refuses_modified_structure_without_loading_a_model(self):
        pdb=self.directory/'input.pdb';shutil.copyfile(BASE.parents[1]/'code/examples/1UBQ.pdb',pdb)
        source=self.directory/'input.csv'
        source.write_text('id,task,input_path,left,mutations\nx,folding,input.pdb,A,A:K27R\n')
        command=[sys.executable,'-X','utf8',str(BASE/'pipeline.py'),'plan','--input',str(source),'--methods','NecTo','--output',str(self.directory/'run')]
        first=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(first.returncode,0,first.stderr)
        with pdb.open('a') as stream:stream.write('\nREMARK edited input\n')
        second=subprocess.run(command+['--resume'],capture_output=True,text=True)
        self.assertNotEqual(second.returncode,0)
        self.assertIn('Resume refused',second.stderr)


if __name__=='__main__':unittest.main()
