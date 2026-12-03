"""Portable BB150k loader; original architecture and fixed-table readouts.

No training data or external model initialization is needed: monomer graph
buffers and all trained parameters are present in the hash-pinned checkpoint.
"""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import math
import os
import threading

from .identity import MODEL_ID, CHECKPOINT_SHA256, check_checkpoint, sha256

AA = "ACDEFGHIKLMNPQRSTVWY"

class Engine:
    def __init__(self, checkpoint=None, device="cpu", directions=None):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        import torch
        from pottsenergy.arch import PottsEnergyConfig
        from proteinpotts import atoms
        from .base_model import PreparedContextPotts
        from models.r1_bridge import R1Bridge
        from .bb150k.model import H30AtomBBModel
        from .bb150k.h30_parent import load_frozen_directions

        self.device = device
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        self.lock = threading.RLock()
        self._table_cache = None
        path = check_checkpoint(checkpoint)
        # This exact file contains trusted Python metadata; hash checked above.
        p = torch.load(path, map_location="cpu", weights_only=False)
        if (p.get("schema"),p.get("step"),p.get("variant"),p.get("seed")) != (
            "NecTo_R2_formal_atom_checkpoint_v1",150000,"H30_atom_bb_allKreg",42):
            raise ValueError("BB150k payload identity differs.")
        cfg = dict(p["base_config"])
        cfg.update(source_dir=str(Path(__file__).parent/"_vendor/proteinmpnn"),
                   augment_eps=0.,grad_checkpoint=False)
        state = p["model"]
        graphs = [{key:state[f"self_net.aa_encoder.g{i}_{key}"].clone()
                   for key in ("x","edge_index","edge_attr")} for i in range(20)]
        base = PreparedContextPotts(PottsEnergyConfig.from_dict(cfg),"sidechain",32)
        parent = R1Bridge(base,"H20",monomer_graphs=graphs,seed=42)
        direction_path = Path(directions) if directions else path.with_name("directions960.f64le")
        model = H30AtomBBModel(parent,atoms.element_table()[:,4:],
                              frozen_directions=load_frozen_directions(direction_path),seed=42)
        model.load_state_dict(state,strict=True)
        if sum(v.numel() for v in model.parameters()) != 8123469:
            raise ValueError("BB150k parameter count differs.")
        if not all(not v.is_floating_point() or bool(v.isfinite().all()) for v in model.state_dict().values()):
            raise ValueError("Nonfinite checkpoint parameters.")
        self.model = model.to(device).float().eval()
        gpu_identity=None
        if str(device).startswith("cuda"):
            from .process import verify_gpu_process_name
            gpu_identity=verify_gpu_process_name()
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.elements=atoms.element_table()
        self.identity=dict(model_id=MODEL_ID,checkpoint_sha256=CHECKPOINT_SHA256,
                           inference_checkpoint_sha256=CHECKPOINT_SHA256,
                           parameters=8123469,step=150000,seed=42,device=device,
                           checkpoint=str(path))
        if gpu_identity:self.identity["gpu_process_rows"]=gpu_identity

    def score(self, pdb_path, mutations, task="stability", left=None, right=None,
              protocol=None, graph=None):
        """PDB author numbering; one joint declared mutation set per call."""
        import torch
        from .pdb_reference import load_complex_item
        from . import stability_reference as reference
        from proteinpotts import atoms
        left=list(left or ["A"]);right=list(right or [])
        if task not in ("stability","binding"):
            raise ValueError("task must be stability or binding")
        if task=="binding":
            if not right: raise ValueError("Binding requires partner chains on both sides.")
            item, metadata = load_complex_item(pdb_path,"".join(left),"".join(right))
        else:
            if len(left)!=1 or right: raise ValueError("Stability requires one chain and no right partner.")
            # The manuscript stability parser has sequential indices and retains declared no-op masks.
            from .structures import parse_pdb
            st=parse_pdb(Path(pdb_path).read_text(encoding="utf-8"))
            residues=[r for r in st["residues"] if r["chain"]==left[0]]
            sequence="".join(r["aa"] for r in residues)
            item,_=reference.load_item(dict(kind="pdb",path=str(Path(pdb_path).resolve()),
                sha256=sha256(pdb_path),reference=sequence,chain=left[0]),atoms,torch)
            metadata=SimpleNamespace(sequence=sequence,residue_ids=tuple(
                (r["chain"],r["number"],r["icode"]) for r in residues))
        lookup={tuple(key):i for i,key in enumerate(metadata.residue_ids)}
        changes={}
        for m in mutations:
            key=(m["chain"],int(m["number"]),m.get("insertion",m.get("insertion_code","")))
            i=lookup.get(key)
            if (i is None or i in changes or not bool(item["mask"][i])
                or metadata.sequence[i]!=m["wt"] or m["mutant"] not in AA):
                raise ValueError("Mutation does not match one unique complete WT residue: "+str(m))
            changes[i]=AA.index(m["mutant"])
        return self.score_prepared(item,changes,metadata=metadata,task=task,protocol=protocol,graph=graph)

    def score_prepared(self,item,changes,*,metadata=None,task="stability",protocol=None,graph=None,export_tables=False,reuse_tables=False):
        """Already prepared RF14 item; optional exact saved [1,L,min(48,L)] graph.

        Stability keeps declared no-op positions in the target set. Binding uses
        the actual changed set, as required by single_I_multi_Full.
        """
        import torch
        from evaluation.r1_scoring_v2 import context_from_prepared,tensor_sha
        from .bb150k.scoring import scoring
        from .bb150k.scoring.readout import canonical_parts
        from proteinpotts import atoms
        n=len(item["S"])
        effective={int(i):int(a) for i,a in changes.items() if int(item["S"][i])!=int(a)}
        if task=="binding": changes=effective
        positions=tuple(sorted(changes))
        if metadata is None:
            metadata=SimpleNamespace(sequence="".join(AA[int(a)] if int(a)<20 else "X" for a in item["S"]),
                residue_ids=tuple(("A",i+1,"") for i in range(n)))
        mode=protocol or ("interaction_only" if task=="stability" else "I")
        allowed={"stability":{"interaction_only","full"},"binding":{"single_I_multi_Full","full","I"}}
        if task not in allowed or mode not in allowed[task]:raise ValueError("Unknown task/readout protocol")
        common=dict(**self.identity,scoring_mode=mode,task=task,effective_order=len(effective),
                    declared_target_positions=list(positions),units="dimensionless model compatibility score")
        if not positions:
            return dict(**common,score=0.,score_full=0.,components=dict(self=0.,atom=0.,HH=0.),
                        atoms=[],residues=[],masked_pairs=[],status="noop")
        native=[int(v) for v in item["S"]]; mutant=list(native)
        for i,a in changes.items():
            if not 0<=i<n or not 0<=a<20 or not bool(item["mask"][i]):raise ValueError("Invalid prepared mutation")
            mutant[i]=a
        if graph is None:
            _,graph=self.model.base.features._dist(item["X"][None,:,1].to(self.device),item["mask"][None].float().to(self.device))
        graph=graph.to(self.device).long()
        if tuple(graph.shape)!=(1,n,min(48,n)):raise ValueError("Saved graph shape differs")
        prepared=SimpleNamespace(x0=item,structure_metadata=metadata,context="portable_pdb")
        environment_parts={}; atom_rows=[]; pair_rows=[]; maximum=0.; raw_tables={}
        with self.lock,torch.inference_mode():
            cache_key=(self.identity.get("checkpoint_sha256"),task,positions,tensor_sha(graph),tuple(tuple(v) for v in metadata.residue_ids),
                       tuple((k,tensor_sha(item[k])) for k in ("X","X14","S","atom_mask","mask","partner","residue_idx","chain_idx"))) if reuse_tables else None
            if cache_key is not None and self._table_cache and self._table_cache[0]==cache_key:
                cached=self._table_cache[1]
            else:
                cached={}
                self._table_cache=(cache_key,cached) if reuse_tables else None
            for env in (("C",) if task=="stability" else ("C","A","B")):
                context,_,presence=context_from_prepared(item,positions,env,graph,self.elements,self.device)
                scoring.attach_backbone_mask(context,item)
                sign=1. if env=="C" else -1.
                if not bool(context["targets"].any()):
                    environment_parts[env]=dict(self=0.,atom=0.,HH=0.,total=0.);continue
                if env in cached:
                    output,tables,receipt=cached[env]
                else:
                    output=self.model(context,export_membership=True)
                    tables,receipt=scoring._freeze(self.model,output,context,prepared,positions,presence,atoms.ATOM_NAMES)
                    if reuse_tables:cached[env]=(output,tables,receipt)
                if export_tables:
                    raw_tables[env]=dict(masked_positions=list(tables.masked_positions),targets=list(tables.targets),
                        self_tables=tables.self_tables,atom_tables=receipt["atom_tables"],hh=tables.hh,
                        membership=receipt["membership"],table_sha256=receipt["table_sha256"])
                values=[]
                for label,states in (("WT",native),("MUT",mutant)):
                    actual={k:float(v.reshape(())) for k,v in self.model.energy(output,torch.tensor(states,device=self.device)[None]).items()}
                    value=canonical_parts(tables,states,actual,tolerance=1e-8)
                    maximum=max(maximum,value["closure_error"]);values.append(value)
                delta={k:values[0][k]-values[1][k] for k in ("self","atom","HH","total")}
                environment_parts[env]=delta
                for atom,raw in zip(tables.atoms,receipt["atom_tables"]):
                    wt,mt=atom.values[native[atom.target]],atom.values[mutant[atom.target]]
                    chain,number,ins=metadata.residue_ids[atom.residue]
                    target_chain,target_number,target_insertion=metadata.residue_ids[atom.target]
                    row=dict(environment=env,target_position=atom.target,neighbor_position=atom.residue,
                        target_chain=target_chain,target_number=int(target_number),target_insertion=target_insertion,
                        chain=chain,number=int(number),insertion=ins,atom_name=raw["atom_name"],
                        residue=raw["neighbor_aa"],atom_kind=raw["atom_kind"],wt=wt,mutant=mt,
                        delta=sign*(wt-mt),contribution=sign*(wt-mt))
                    if mode=="I" or task=="binding" and mode=="single_I_multi_Full" and len(effective)==1:
                        if env!="C" or int(item["partner"][atom.target])==int(item["partner"][atom.residue]):continue
                    atom_rows.append(row)
                for i,j,matrix in tables.hh:
                    wt,mt=matrix[native[i]][native[j]],matrix[mutant[i]][mutant[j]]
                    if mode=="I" and (env!="C" or int(item["partner"][i])==int(item["partner"][j])):continue
                    pair_rows.append(dict(environment=env,left_position=i,right_position=j,wt=wt,mutant=mt,delta=sign*(wt-mt)))
        components={k:math.fsum((1. if e=="C" else -1.)*v[k] for e,v in environment_parts.items()) for k in ("self","atom","HH")}
        full=math.fsum(components.values())
        if mode=="I" or task=="binding" and mode=="single_I_multi_Full" and len(effective)==1:
            score=math.fsum([r["delta"] for r in atom_rows]+[r["delta"] for r in pair_rows])
        elif task=="stability" and mode=="interaction_only":score=math.fsum((components["atom"],components["HH"]))
        else:score=full
        grouped=defaultdict(list)
        for row in atom_rows:grouped[(row["chain"],row["number"],row["insertion"],row["residue"])].append(row["delta"])
        residues=[dict(chain=k[0],number=k[1],insertion=k[2],residue=k[3],contribution=math.fsum(v),delta=math.fsum(v)) for k,v in grouped.items()]
        residues.sort(key=lambda r:-abs(r["contribution"]))
        return dict(**common,score=score,score_full=full,components=components,atoms=atom_rows,
                    residues=residues,masked_pairs=pair_rows,status="scored",environment_components=environment_parts,
                    graph_sha256=tensor_sha(graph),maximum_closure_error=maximum,
                    branch=("I" if len(effective)==1 else "Full") if task=="binding" and mode=="single_I_multi_Full" else mode,
                    raw_tables=raw_tables,
                    graph_policy="fixed common WT48; no partner refill")
