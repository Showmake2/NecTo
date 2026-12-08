"""Metadata and execution-contract tests; no Torch/TMol imports or scoring."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import tempfile
import unittest
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('NecToTMolPortableDriver',HERE/'run.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)

class ReplayContracts(unittest.TestCase):
    def test_all_frozen_sources(self):
        self.assertEqual(driver.verify_sources()['version'],'1.0.0')

    def test_complete_binding_terminal_plan(self):
        plan=driver.read(HERE/'assets/binding_batch_plan.json.gz')
        leaves=driver.terminal_batches(plan['base_batches'],plan)
        ids=[x for leaf in leaves for x in leaf['unit_ids']]
        self.assertEqual(len(ids),4697);self.assertEqual(len(set(ids)),4697)
        self.assertEqual(sum(x['repair'] for x in leaves),21)
        self.assertTrue(all(len(x['unit_ids'])==1 for x in leaves if x['repair']))
        for leaf in leaves:
            self.assertEqual(driver.batch_key(leaf['unit_ids'],leaf['split_path']),leaf['batch_key'])

    def test_corrupt_branch_identity_rejected(self):
        plan=copy.deepcopy(driver.read(HERE/'assets/binding_batch_plan.json.gz'))
        plan['failed_nodes'][0]['ids'][0]='different-source-id'
        with self.assertRaises(ValueError):driver.terminal_batches(plan['base_batches'],plan)

    def test_missing_branch_rejected(self):
        plan=copy.deepcopy(driver.read(HERE/'assets/binding_batch_plan.json.gz'))
        plan['failed_nodes'].append(dict(batch_key='f'*64,ids=['unreachable']))
        with self.assertRaises(ValueError):driver.terminal_batches(plan['base_batches'],plan)

    def test_complete_coordinate_identity_rosters(self):
        hashes=driver.read(HERE/'assets/frozen_context_hashes.json')['contexts']
        self.assertEqual({key:len(value) for key,value in hashes.items()},{'stability':601,'binding':264})
        for rows in hashes.values():
            self.assertEqual(len({x['context_id'] for x in rows}),len(rows))
            self.assertTrue(all(len(x['pdb_sha256'])==64 for x in rows))

    def test_archived_batch_layout_serialization(self):
        plan=driver.read(HERE/'assets/binding_batch_plan.json.gz')
        base=driver.load(HERE/'source/figure2/NecTo_tmol_worker.py','NecToTMolMetadataBase')
        with tempfile.TemporaryDirectory(prefix='NecToTMolMetadata-') as folder:
            path=Path(folder)/'layout.json';base.write_json(path,plan['base_batches'])
            self.assertEqual(hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),plan['base_layout_sha256'])

    def test_local_guards_keep_scientific_functions(self):
        for relative in ('prepare/NecTo_prepare_fig4_impl.py','atom_export/NecTo_audit_fig4_atoms.py'):
            source=(HERE/'source/figure4'/relative).read_text(encoding='utf-8')
            adapted=driver.local_execution_adapter(source)
            self.assertNotIn('os.environ["SLURM_JOB_ID"]',adapted)
            self.assertIn('os.environ.get("NECTO_TMOL_LOCAL_EXECUTION") == "1"',adapted)
            functions=lambda text:{n.name:ast.dump(n) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='main'}
            self.assertEqual(functions(source),functions(adapted))

    def test_old_or_changed_execution_stage_is_rejected(self):
        current=dict(portable_driver_sha256=driver.sha(HERE/'run.py'),execution='local',source_manifest_sha256=driver.sha(HERE/'source/source_manifest.json'))
        driver.check_staging_identity(current,'local')
        with self.assertRaises(ValueError):driver.check_staging_identity(current,'slurm')
        old=dict(current);old.pop('portable_driver_sha256')
        with self.assertRaises(ValueError):driver.check_staging_identity(old,'local')

    def test_locator_hash_changes_only_its_metadata_constant(self):
        source=(HERE/'source/figure4/atom_export/NecTo_audit_fig4_atoms.py').read_text(encoding='utf-8')
        adapted=driver.structure_locator_hash_adapter(source,'a'*64)
        self.assertEqual(adapted.replace('a'*64,'0ef3dcaeff958ee84d0f6db385667d6d9b45eb3c210f2e063ef30f94f8302471'),source)
        functions=lambda text:{n.name:ast.dump(n) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        self.assertEqual(functions(source),functions(adapted))

    def test_external_data_and_writable_symlinks_rejected(self):
        with tempfile.TemporaryDirectory(prefix='NecToTMolContainment-') as folder:
            root=Path(folder);repo=root/'repo';frozen=root/'external-data';work=root/'work'
            (frozen/'paper/result_02').mkdir(parents=True);repo.mkdir();work.mkdir()
            try:(repo/'data').symlink_to(frozen,target_is_directory=True)
            except OSError:self.skipTest('Directory symlinks unavailable on this host')
            with self.assertRaises(ValueError):driver.work_paths(SimpleNamespace(repository=repo,work=frozen/'new-run'))
            with self.assertRaises(ValueError):driver.work_paths(SimpleNamespace(repository=repo,work=root))
            (work/'inputs').symlink_to(frozen,target_is_directory=True)
            with self.assertRaises(ValueError):driver.work_paths(SimpleNamespace(repository=repo,work=work))

    def test_profile_keeps_original_seeds(self):
        plan=driver.read(HERE/'assets/binding_batch_plan.json.gz')
        self.assertEqual(plan['trajectory_base_seeds'],[20261205,20261206,20261207])
        leaves=driver.terminal_batches(plan['base_batches'],plan)
        self.assertTrue(any(x['split_path'] for x in leaves))
        for leaf in leaves:
            seeds=[(x+int(leaf['batch_key'][:8],16))%(2**31-1) for x in plan['trajectory_base_seeds']]
            self.assertEqual(len(set(seeds)),3)

if __name__=='__main__':unittest.main(verbosity=2)
