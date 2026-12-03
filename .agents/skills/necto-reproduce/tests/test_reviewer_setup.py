"""Reviewer setup checks using temporary path fixtures, never model assets or installs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILL=Path(__file__).resolve().parents[1]
REPO=SKILL.parents[2]
HELPER=SKILL/'scripts/prepare_review.py'
spec=importlib.util.spec_from_file_location('reviewer_setup_under_test',HELPER)
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


class ReviewerSetup(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='NecTo-reviewer-portable-')
        self.root=Path(self.temporary.name);self.repo=self.root/'Portable Review Repository'
        for name in ('code/weights','web','data','reproduction/baselines/adapters'):(self.repo/name).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/'reproduction/baselines/methods.json',self.repo/'reproduction/baselines/methods.json')
        shutil.copyfile(REPO/'reproduction/baselines/adapters/runtime.py',self.repo/'reproduction/baselines/adapters/runtime.py')
        # Tiny path fixtures deliberately are not valid checkpoints/executables.
        (self.repo/'code/weights/necto_BB150k.pt').write_bytes(b'QA path fixture; not a model')
        self.serial=0
    def tearDown(self):self.temporary.cleanup()
    def cli(self,*args):
        return subprocess.run([sys.executable,'-S','-X','utf8',str(HELPER),*map(str,args)],
            cwd=self.root,capture_output=True,text=True,encoding='utf-8',timeout=30)
    def put(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8');return path
    def fixture(self,name):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'QA fixture only');return path
    def plan(self,methods='all',task='both'):
        self.serial+=1;work=self.root/f'session-{self.serial}'
        result=self.cli('plan','--repo',self.repo,'--task',task,'--methods',methods,'--workdir',work)
        self.assertEqual(result.returncode,0,result.stderr)
        return work
    def configure(self,work,assets,environments=None,output=None):
        self.serial+=1
        a=self.put(self.root/f'assets-{self.serial}.json',{'methods':assets})
        e=self.put(self.root/f'envs-{self.serial}.json',{'methods':environments or {m:sys.executable for m in assets}})
        output=output or self.root/f'config-{self.serial}.json'
        result=self.cli('configure','--plan',work/'review_plan.json','--assets',a,'--environments',e,'--output',output)
        report=output.with_name(output.name+'.inspection.json')
        return result,json.loads(output.read_text()) if output.is_file() else None,json.loads(report.read_text()) if report.is_file() else None
    def special_paths(self):
        source=self.root/'source';source.mkdir(exist_ok=True)
        model=self.root/'model';model.mkdir(exist_ok=True)
        cluster=self.root/'cluster';cluster.mkdir(exist_ok=True)
        quant=self.fixture('quantizer.pt')
        return dict(source_root=str(source),model_root=str(model),cluster_root=str(cluster),quantizer_checkpoint=str(quant))

    def test_cli_help_uses_standard_library_only(self):
        for args in (('--help',),('plan','--help'),('configure','--help')):
            result=self.cli(*args)
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('usage:',result.stdout)
    def test_plan_portable_roster_and_no_author_runtime_paths(self):
        work=self.plan();p=json.loads((work/'review_plan.json').read_text())
        registry=json.loads((self.repo/'reproduction/baselines/methods.json').read_text())
        expected={'NecTo',*registry['main_figure_rosters']['folding'],*registry['main_figure_rosters']['binding']}
        self.assertEqual(set(p['methods']),expected);self.assertEqual(len(p['methods']),17)
        self.assertFalse(p['model_forward']);self.assertFalse(p['setup_actions_executed'])
        for name in ('review_plan.json','assets.local.example.json','environments.local.example.json'):
            raw=(work/name).read_text()
            for forbidden in ('/vdb/','/cluster/',str(REPO)):
                self.assertNotIn(forbidden,raw)
        assets=json.loads((work/'assets.local.example.json').read_text())['methods']
        self.assertFalse(assets['FoldX']['license_confirmed']);self.assertEqual(assets['VenusREM']['msas'],{})
        self.assertEqual(assets['StructureDCA']['input_assets'],{});self.assertFalse(assets['StructureDCA']['allow_fit'])
    def test_task_roster_rejects_an_inapplicable_method(self):
        work=self.plan(task='folding');p=json.loads((work/'review_plan.json').read_text())
        self.assertEqual(len(p['methods']),14);self.assertNotIn('FAMPNN',p['methods'])
        result=self.cli('plan','--repo',self.repo,'--task','folding','--methods','FAMPNN','--workdir',self.root/'bad-scope')
        self.assertNotEqual(result.returncode,0);self.assertFalse((self.root/'bad-scope').exists())
    def test_relative_paths_become_local_absolute_config_without_readiness_claim(self):
        work=self.plan('NecTo,ProteinMPNN')
        (self.root/'native-source').mkdir();self.fixture('native-weight.pt')
        # A local path fixture also tests cross-drive portability on Windows;
        # configure must not claim imports/forward just because this file exists.
        relative_python='reviewer-env/python-path-fixture'
        self.fixture(relative_python)
        result,config,report=self.configure(work,{'NecTo':{},'ProteinMPNN':{'source_dir':'native-source','checkpoint':'native-weight.pt'}},
            {'NecTo':relative_python,'ProteinMPNN':relative_python})
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(config['methods']['NecTo']['checkpoint'],str(self.repo/'code/weights/necto_BB150k.pt'))
        self.assertEqual(config['methods']['ProteinMPNN']['source_dir'],str(self.root/'native-source'))
        self.assertEqual(config['methods']['ProteinMPNN']['checkpoint'],str(self.root/'native-weight.pt'))
        self.assertEqual(config['methods']['NecTo']['python'],str(self.root/relative_python))
        self.assertFalse(report['model_forward'])
        for value in report['methods'].values():
            self.assertTrue(value['file_configuration_present']);self.assertFalse(value['model_forward'])
            self.assertFalse(value['environment_imports_verified']);self.assertIn('not performed',value['asset_hash_validation'])
    def test_missing_interpreter_and_weights_remain_gaps(self):
        work=self.plan('ESM-2');result,_,report=self.configure(work,{'ESM-2':{'weights':['missing-weight.pt']}},{'ESM-2':'missing-python'})
        self.assertEqual(result.returncode,2);self.assertFalse(report['methods']['ESM-2']['file_configuration_present'])
        self.assertFalse(report['model_forward'])
    def test_esm1v_requires_five_members(self):
        work=self.plan('ESM-1v');weight=self.fixture('member.pt')
        result,_,report=self.configure(work,{'ESM-1v':{'weights':[str(weight)]}})
        self.assertEqual(result.returncode,2);self.assertTrue(any('Exactly 5' in x for x in report['methods']['ESM-1v']['issues']))
    def test_foldx_presence_does_not_set_licence_confirmation(self):
        work=self.plan('FoldX');binary=self.fixture('foldx-fixture');rotabase=self.fixture('rotabase-fixture.txt')
        result,config,report=self.configure(work,{'FoldX':{'binary':str(binary),'rotabase':str(rotabase)}})
        self.assertEqual(result.returncode,2);self.assertFalse(config['methods']['FoldX']['license_confirmed'])
        self.assertFalse(report['methods']['FoldX']['file_configuration_present'])
        self.assertTrue(any('licence' in x for x in report['methods']['FoldX']['issues']))
    def test_empty_msa_mappings_are_not_configured(self):
        work=self.plan('VenusREM,StructureDCA');paths=self.special_paths()
        result,_,report=self.configure(work,{'VenusREM':dict(paths,msas={}),
            'StructureDCA':{'source_root':paths['source_root'],'input_assets':{}}})
        self.assertEqual(result.returncode,2)
        self.assertTrue(all(not value['file_configuration_present'] for value in report['methods'].values()))
    def test_nonempty_bogus_msa_entries_do_not_pass_presence_check(self):
        work=self.plan('VenusREM,StructureDCA');paths=self.special_paths()
        result,_,report=self.configure(work,{'VenusREM':dict(paths,msas={'fake':{'foo':'bar'}}),
            'StructureDCA':{'source_root':paths['source_root'],'input_assets':{'fake':{'foo':'bar'}}}})
        self.assertEqual(result.returncode,2)
        for value in report['methods'].values():
            self.assertFalse(value['file_configuration_present'])
            self.assertTrue(any('provenance' in x for x in value['issues']))
    def test_sdca_false_string_cannot_enable_fitting_or_change_rsa_protocol(self):
        work=self.plan('StructureDCA');source=self.root/'source';source.mkdir()
        result,config,report=self.configure(work,{'StructureDCA':{'source_root':str(source),'input_assets':{},'allow_fit':'false','reweight_by_rsa':'false'}})
        self.assertEqual(result.returncode,2);self.assertIs(config['methods']['StructureDCA']['allow_fit'],False)
        self.assertIs(config['methods']['StructureDCA']['reweight_by_rsa'],False)
        self.assertTrue(any('JSON boolean' in x for x in report['methods']['StructureDCA']['issues']))
    def test_numeric_or_empty_asset_paths_cannot_become_present_directories(self):
        work=self.plan('ProteinMPNN');weight=self.fixture('native.pt')
        for source,checkpoint in (('',str(weight)),(123,456)):
            result,_,report=self.configure(work,{'ProteinMPNN':{'source_dir':source,'checkpoint':checkpoint}})
            self.assertEqual(result.returncode,2);self.assertFalse(report['methods']['ProteinMPNN']['file_configuration_present'])
    def test_provenance_paths_and_urls_are_preserved_as_source_evidence(self):
        evidence={'database':'QA metadata fixture','path':'https://example.invalid/archive.a2m','original':{'path':'/historical-machine/alignment'}}
        data={'path':'alignment.a2m','provenance':evidence}
        self.fixture('alignment.a2m')
        normalized=helper.normalize(data,self.root);issues=[];helper.check_paths(normalized,issues)
        self.assertEqual(normalized['provenance'],evidence)
        self.assertEqual(normalized['path'],str(self.root/'alignment.a2m'));self.assertEqual(issues,[])
    def test_existing_outputs_and_immutable_directories_are_not_overwritten(self):
        work=self.plan('NecTo');target=self.put(self.root/'existing-config.json',{'sentinel':'previous user file'});before=target.read_bytes()
        result,_,_=self.configure(work,{'NecTo':{}},output=target)
        self.assertNotEqual(result.returncode,0);self.assertEqual(target.read_bytes(),before)
        for directory in ('data','code'):
            destination=self.repo/directory/'new-config.json'
            result,_,_=self.configure(work,{'NecTo':{}},output=destination)
            self.assertNotEqual(result.returncode,0);self.assertFalse(destination.exists())
    def test_changed_registry_requires_a_new_plan(self):
        work=self.plan('NecTo');path=self.repo/'reproduction/baselines/methods.json'
        path.write_text(path.read_text()+'\n')
        result,config,_=self.configure(work,{'NecTo':{}})
        self.assertNotEqual(result.returncode,0);self.assertIn('registry changed',result.stderr);self.assertIsNone(config)
    def test_skill_references_methods_and_saprot_pins_are_resolvable(self):
        text=(SKILL/'SKILL.md').read_text(encoding='utf-8')
        self.assertTrue(text.startswith('---\nname: necto-reproduce\n'));self.assertIn('description:',text)
        for relative in ('references/reviewer_workflow.md','references/baseline_setup.md','scripts/prepare_review.py'):
            self.assertIn(relative,text);self.assertTrue((SKILL/relative).is_file())
        reference=(SKILL/'references/baseline_setup.md').read_text(encoding='utf-8')
        registry=json.loads((REPO/'reproduction/baselines/methods.json').read_text())
        for method in registry['methods']:
            self.assertIn(method['method'],reference);self.assertTrue(method['official_entry'].startswith('https://'))
        pins=json.loads((REPO/'reproduction/baselines/adapters/sequence/asset_pins.json').read_text())['SaProt']
        for name in ('restore_completion_v1.json','restore_exit_v1.json'):
            path=SKILL/'assets/saprot_provenance'/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),pins[name])
            def readiness(value):
                if isinstance(value,dict):
                    for key,item in value.items():
                        if key=='ready_for_inference':yield item
                        yield from readiness(item)
                elif isinstance(value,list):
                    for item in value:yield from readiness(item)
            states=list(readiness(json.loads(path.read_text())))
            self.assertTrue(states);self.assertTrue(all(state is False for state in states))


if __name__=='__main__':unittest.main()
