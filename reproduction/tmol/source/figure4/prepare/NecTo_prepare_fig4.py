"""Fixed task profile and small internal gates before the complete cohort."""
from pathlib import Path
import contextlib,sys,shutil,subprocess,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'atom_export'))
from NecTo_prepare_fig4_impl import main

def enable_serialization_diagnostics():
    import torch
    from serialization_probe import find_runtime_references
    original_save=torch.save
    def save_with_diagnostics(obj,path,*args,**kwargs):
        report=find_runtime_references(obj)
        Path(path).parent.joinpath('serialization_runtime_reference_paths.json').write_text(json.dumps(report,indent=2))
        return original_save(obj,path,*args,**kwargs)
    torch.save=save_with_diagnostics

if __name__=='__main__':
    enable_serialization_diagnostics()
    # The official Pro missing-sidechain builder supplies valid closed rings.
    # A generic Cartesian pass damaged other modeled bonds in the fixed-anchor
    # preflight. The final profile is official construction plus H-only packing;
    # all final geometry, identity and exact observed-coordinate gates remain.
    original=[arg for arg in sys.argv if arg!='--minimize-modeled-atoms']
    for flag in ['--complete-missing-context','--optimize-h-only']:
        if flag not in original:original.append(flag)
    if '--h-only-seed' not in original:original+=['--h-only-seed','42']
    if '--pdb' not in original:
        root=Path(original[original.index('--task-root')+1])
        (root/'logs').mkdir(exist_ok=True)
        sys.argv=original+['--pdb','1UBQ']
        with (root/'logs/internal_prepare_preflight.out').open('w') as out:
            with contextlib.redirect_stdout(out):
                code=main()
        if code:raise SystemExit(code)
        # Exercise the actual official atom kernels before spending time on the
        # whole panel. These internal outputs are kept outside formal results.
        shutil.copyfile(root/'cache/preflight_poses.pt',root/'cache/poses.pt')
        diagnostic=root/'diagnostics/internal_physics_preflight'
        diagnostic.mkdir(parents=True,exist_ok=True)
        with (root/'logs/internal_physics_preflight.out').open('w') as out,(root/'logs/internal_physics_preflight.err').open('w') as err:
            result=subprocess.run([sys.executable,'-u',str(root/'code/NecTo_tmol_fig4_worker.py'),
                                   '--root',str(root),'--pdb','1UBQ'],stdout=out,stderr=err)
        if (root/'outputs').exists():
            shutil.move(str(root/'outputs'),str(diagnostic/'outputs'))
            (root/'outputs').mkdir()
        receipt=root/'receipts/structures/1UBQ.json'
        if receipt.exists():shutil.move(str(receipt),str(diagnostic/'1UBQ_receipt.json'))
        if result.returncode:raise RuntimeError('Internal atom-kernel reconciliation failed; see internal_physics_preflight.err')
        sys.argv=original+['--pdb','3G5T','--pdb','4FI1','--pdb','7DSP','--pdb','9RPK']
        with (root/'logs/internal_missing_preflight.out').open('w') as out:
            with contextlib.redirect_stdout(out):
                code=main()
        if code:raise SystemExit(code)
    sys.argv=original
    raise SystemExit(main())
