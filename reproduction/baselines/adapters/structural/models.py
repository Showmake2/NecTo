"""Portable calls to the historical native structural-method energy/LL paths."""
from collections import defaultdict
import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import random
import sys
import tempfile

from common import AA, MissingAsset, Unsupported, check_file, check_sources, canonical, changes_for, backbone_pdb
from native_helpers import native_patch, energy_helpers, contexts, context_PDB_bytes

WEIGHTS = {
    "ProteinMPNN": "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd",
    "PottsMPNN": "91724231680a066384847a537fe2b1c9b40b06bbd272f3d8e0600b434cb45b93",
    "COORDinator": "5287c6e46d07a65292ec74c597b6b06be17c2d6ef0e6d3ed5fca78cb27f1c951",
    "Caliby": "4a1c22c5f1c62c62a3aa9c1e6bec65e63a37faeccad5cd6b7d94536cedb1ee74",
}


class Model:
    def __init__(self, method, config, device):
        import numpy as np
        import torch
        requested_device = device
        if method == "COORDinator":
            device = "cpu"
        self.method, self.device, self.config = method, device, config
        self.torch, self.np = torch, np
        torch.set_num_threads(1 if method == "COORDinator" else 2)
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        self.source = Path(config["source_dir"]).expanduser().resolve()
        self.weight, digest = check_file(config["checkpoint"], WEIGHTS[method])
        self.source_pins = check_sources(method, self.source)
        sys.path.insert(0, str(self.source))
        self.calls, self.last_key, self.geometry = 0, None, {}
        self.metadata = dict(checkpoint_sha256=digest, source_files=self.source_pins,
            source_dir=str(self.source), checkpoint=str(self.weight), device=device,
            torch_version=torch.__version__, numpy_version=np.__version__,
            paper_export_equivalence="unverified; task-specific export lineage must also match")
        if requested_device != device:
            self.metadata.update(requested_device=requested_device,
                device_override_reason="The recovered COORDinator CPU reference is the verified backend; the author's CUDA merge helper has a device-index conflict in the tested environment.")
        if method in ("ProteinMPNN", "PottsMPNN"):
            self.native = importlib.import_module("protein_mpnn_utils" if method == "ProteinMPNN" else "data_utils")
            kwargs = dict(node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3,
                num_decoder_layers=3, k_neighbors=48, augment_eps=0.)
            if method == "ProteinMPNN":
                self.model = self.native.ProteinMPNN(num_letters=21, **kwargs)
            else:
                self.etab = importlib.import_module("etab_utils")
                self.model = importlib.import_module("potts_mpnn_utils").PottsMPNN(num_letters=22, vocab=22, potts_dim=400, **kwargs)
            self.model.load_state_dict(torch.load(self.weight, map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
            self.model.eval().to(device)
        elif method == "COORDinator":
            hp_path, hp_sha = check_file(config.get("model_hparams", self.source/"models/multichain_coordinator/model_hparams.json"),
                "bba91ddd1d6950a7ca35e406110f2b90f7497766d2e61fcc26f7c895c1bc5d58")
            hp = json.loads(hp_path.read_text())
            self.patches = native_patch(torch)
            self.model = importlib.import_module("terminator.models.TERMinator").TERMinator(hp, device=device).eval().float()
            self.model.load_state_dict(torch.load(self.weight, map_location="cpu", weights_only=True), strict=True)
            self.model.to(device)
            self.parse_coords = importlib.import_module("scripts.data.preprocessing.parseCoords").parseCoords
            self.metadata.update(model_hparams_sha256=hp_sha, compatibility_patches=self.patches,
                CPU_GPU_equivalence_claimed=False)
        else:
            import caliby
            from caliby.eval.eval_utils.seq_des_utils import get_sd_batch, initialize_sampling_masks
            from caliby.model.seq_denoiser.denoisers.seq_design.potts import compute_potts_energy
            from caliby.data import const
            from omegaconf import OmegaConf
            loaded = caliby.load_model(str(self.weight), device=device)
            self.model, self.data_cfg = loaded.model.eval(), loaded.data_cfg
            self.sampling = OmegaConf.to_container(loaded.sampling_cfg, resolve=True)
            self.sampling["batch_size"] = 1
            self.get_batch, self.initialize, self.energy, self.const = get_sd_batch, initialize_sampling_masks, compute_potts_energy, const
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if device.startswith("cuda"):
            from runtime import verify_gpu_identity
            self.metadata["gpu_identity"] = verify_gpu_identity()

    def protocol(self, task):
        if self.method == "ProteinMPNN":
            return "ProteinMPNN_folding_payload_seed_full_sumLL_one_order_v3" if task == "folding" else "ProteinMPNN_binding_complex_meanLL_one_order_v1"
        if self.method == "PottsMPNN":
            return "PottsMPNN_native_directed_"+("single_geometry" if task == "folding" else "C_minus_L_minus_R")+"_WT_minus_MUT_v1"
        if self.method == "COORDinator":
            return "COORDinator_CPU_reference_complex_WT_minus_MUT_v1"
        return self.method+"_native_complex_WT_minus_MUT_v1"

    def _new_input(self, request):
        path = Path(request.get("input_path") or request.get("pdb_path") or "").resolve()
        if not path.is_file(): raise Unsupported("Input file is absent: "+str(path))
        stat = path.stat()
        key = (request["input_sha256"], str(path), stat.st_size, stat.st_mtime_ns,
               request["task"], tuple(request["left"]), tuple(request["right"]), request["input_kind"])
        if key != self.last_key:
            self.structure = canonical(request)
            self.geometry = {}; self.last_key = key
        return self.structure, changes_for(request, self.structure)

    def _mpnn_features(self, request, chains):
        torch, np = self.torch, self.np
        if request["input_kind"] == "rf14":
            chain = request["left"][0]
            st = self.structure
            xyz = torch.as_tensor(st.coordinates).clone()
            # The historical native tensor adapter passes NaN for missing atoms.
            raw = torch.load(request["input_path"], map_location="cpu", weights_only=False)
            observed = raw["mask"][:, :4].bool() & xyz.isfinite().all(-1)
            xyz[~observed] = float("nan")
            pdb = dict(name="canonical", seq=st.sequence, num_of_chains=1, chain_order=[chain])
            pdb["seq_chain_"+chain] = st.sequence
            pdb["coords_chain_"+chain] = {name+"_chain_"+chain: xyz[:, i].numpy() for i, name in enumerate(("N", "CA", "C", "O"))}
            mapping = {tuple(key): i for i, key in enumerate(st.residue_ids)}
        else:
            kwargs = dict(input_chain_list=chains)
            if "skip_gaps" in inspect.signature(self.native.parse_PDB).parameters:
                kwargs["skip_gaps"] = False
            pdb = self.native.parse_PDB(request["pdb_path"] or request["input_path"], **kwargs)[0]
            mapping = None
        random.seed(0); np.random.seed(0)
        kwargs = dict(vocab=22) if self.method == "PottsMPNN" else {}
        feature = self.native.tied_featurize([pdb], self.device, {pdb["name"]: [chains, []]},
            None, None, None, None, None, ca_only=False, **kwargs)
        X, S, mask, M, enc, idx, order = feature[0], feature[1], feature[2], feature[4], feature[5], feature[12], feature[6][0]
        if mapping is None:
            observed = defaultdict(set)
            for line in Path(request["pdb_path"] or request["input_path"]).read_text().splitlines():
                if line.startswith("ENDMDL"): break
                if line.startswith(("ATOM  ", "HETATM")) and line[21] in chains and line[17:20] in (
                    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR MSE".split()):
                    observed[line[21]].add((int(line[22:26]), line[26].strip()))
            mapping, offset = {}, 0
            for chain in order:
                keys = observed[chain]
                if not keys: raise Unsupported("Selected native chain is absent.")
                ordered = []
                for number in range(min(k[0] for k in keys), max(k[0] for k in keys)+1):
                    ordered.extend(sorted(k for k in keys if k[0] == number) or [(number, "__gap__")])
                if len(ordered) != len(pdb["seq_chain_"+chain]):
                    raise Unsupported("Native gap/insertion mapping does not reproduce the author parser.")
                mapping.update({(chain, number, insertion):offset+i for i, (number, insertion) in enumerate(ordered)})
                offset += len(ordered)
            if offset != int(S.shape[1]): raise Unsupported("Native chain order length mismatch.")
        return dict(X=X, S=S, mask=mask, M=M, enc=enc, idx=idx, mapping=mapping, order=order)

    def _mpnn(self, request, changes):
        torch = self.torch
        groups = [("complex", sorted(request["left"]+request["right"]), 1)]
        if self.method == "PottsMPNN" and request["task"] == "binding":
            groups += [("left", request["left"], -1), ("right", request["right"], -1)]
        scores, raw, proofs = [], {}, {}
        for label, chains, sign in groups:
            effective = {i:a for i,a in changes.items() if self.structure.residue_ids[i][0] in chains}
            if not effective: raw[label]=0.; continue
            if label not in self.geometry:
                item = self._mpnn_features(request, chains)
                S, mask = item["S"], item["mask"]
                if self.method == "PottsMPNN":
                    self.calls += 1
                    _, edges, _, table = self.model.run_encoder(item["X"], mask, item["idx"], item["enc"])
                    item.update(edges=edges, table=torch.nn.functional.pad(self.etab.functionalize_etab(table, edges), (0, 2, 0, 2)))
                else:
                    seed_text = request["input_sha256"]
                    if request["task"] == "binding":
                        seed_text = hashlib.sha256((seed_text+"".join(item["order"])).encode()).hexdigest()
                    seed = int(seed_text[:8], 16)
                    generator = torch.Generator(device=self.device); generator.manual_seed(seed)
                    item.update(noise=torch.randn(S.shape, generator=generator, device=self.device), seed=seed)
                item["WT"] = self._mpnn_value(item, S, request["task"])
                self.geometry[label] = item
            item = self.geometry[label]
            mutant = item["S"].clone()
            for i, aa in effective.items():
                key = tuple(self.structure.residue_ids[i]); local = item["mapping"].get(key)
                if local is None or not bool(item["mask"][0, local]) or int(item["S"][0, local]) != AA.index(self.structure.sequence[i]):
                    raise Unsupported("Native mutation target is absent, incomplete or has a different WT.")
                mutant[0, local] = aa
            mt, wt = self._mpnn_value(item, mutant, request["task"]), item["WT"]
            value = mt-wt if self.method == "ProteinMPNN" else wt-mt
            scores.append(sign*value); raw[label]=value
            proofs[label] = dict(WT=wt, MUT=mt, length=int(mutant.shape[1]), valid=int(item["mask"].sum()),
                chain_order=item["order"], seed=item.get("seed"),
                reduction="mean_valid_LL" if self.method == "ProteinMPNN" and request["task"] == "binding" else
                    "sum_valid_LL" if self.method == "ProteinMPNN" else "author_directed_calc_eners_filter_false")
        return sum(scores), dict(native_scores=raw, geometries=proofs)

    def _mpnn_value(self, item, sequence, task):
        if self.method == "PottsMPNN":
            return float(self.etab.calc_eners(item["table"], item["edges"], sequence.unsqueeze(0), None, filter=False)[0].reshape(()).double())
        self.calls += 1
        logp = self.model(item["X"], sequence, item["mask"], item["M"], item["idx"], item["enc"], item["noise"])
        value = (logp.gather(2, sequence.unsqueeze(-1)).squeeze(-1)*item["mask"]).sum(-1)
        if task == "binding": value /= item["mask"].sum(-1)
        return float(value.reshape(()).double())

    def _coordinator(self, request, changes):
        torch, np, st = self.torch, self.np, self.structure
        if not self.geometry:
            ids = [i for i, aa in enumerate(st.sequence) if st.mask[i] and aa in AA]
            if not ids: raise Unsupported("No standard complete-backbone residues remain for COORDinator.")
            with tempfile.TemporaryDirectory(prefix="NecTo-COORD-") as directory:
                path = Path(directory)/"backbone.pdb"; path.write_text(backbone_pdb(st, ids))
                chains, sequence = self.parse_coords(str(path), save=False)
            if sequence != "".join(st.sequence[i] for i in ids):
                raise Unsupported("Native COORDinator parser changed the retained sequence/order.")
            xyz = np.concatenate(list(chains.values()))
            if not np.allclose(xyz, st.coordinates[ids], atol=.00051, rtol=0):
                raise Unsupported("Native COORDinator parser changed the observed backbone.")
            chain_idx = np.concatenate([np.full(len(values), i) for i, values in enumerate(chains.values())])
            self.model.top.features.top_k = min(30, len(ids))
            inputs = dict(X=torch.tensor(xyz, dtype=torch.float32, device=self.device)[None],
                x_mask=torch.ones(1, len(ids), device=self.device), chain_idx=torch.tensor(chain_idx, device=self.device)[None])
            self.calls += 1
            table, edge = self.model(inputs, len(ids))
            table, edge = table[0].reshape(len(ids), -1, 20, 20).cpu().numpy(), edge[0].cpu().numpy()
            native = np.array([AA.index(aa) for aa in sequence])
            energy, difference = energy_helpers(table, edge, native, np)
            self.geometry = dict(lookup={old:local for local,old in enumerate(ids)}, native=native,
                difference=difference, energy=energy, WT=float(energy(native)), retained=len(ids), removed=len(st.sequence)-len(ids))
        data = self.geometry
        mutant = data["native"].copy()
        for i, aa in changes.items():
            if i not in data["lookup"]: raise Unsupported("Native COORDinator complete-backbone filter removed a target.")
            mutant[data["lookup"][i]] = aa
        return data["difference"](mutant), dict(WT=data["WT"], MUT=float(data["energy"](mutant)),
            retained=data["retained"], removed=data["removed"], pair_reduction="reciprocal_mean_self_once")

    def _caliby(self, request, changes):
        if request["task"] != "binding" or request["input_kind"] != "pdb":
            raise Unsupported("Caliby belongs to the paper's binding roster; its recorded adapter requires a native PDB.")
        torch, np, st = self.torch, self.np, self.structure
        if not self.geometry:
            context = contexts(st)["complex"]
            with tempfile.TemporaryDirectory(prefix="NecTo-Caliby-") as directory:
                path = Path(directory)/"complex.pdb"
                path.write_bytes(context_PDB_bytes(request["pdb_path"] or request["input_path"], st, context))
                try:
                    batch = self.initialize(self.get_batch([str(path)], data_cfg=self.data_cfg, device=self.device))
                except ValueError as error:
                    if "ErrIfAllUnresolved" in str(error) or "All atoms are unresolved" in str(error):
                        raise Unsupported("Caliby native author featurizer reports all atoms unresolved.") from error
                    raise
            array = batch["atom_array"][0]; ca = array[array.atom_name == "CA"]
            canonical_lookup = {tuple(key):i for i,key in enumerate(st.residue_ids)}
            keys = [(str(c),int(n),str(i)) for c,n,i in zip(ca.chain_id,ca.res_id,ca.ins_code)]
            if len(set(keys)) != len(keys) or any(key not in canonical_lookup for key in keys):
                raise Unsupported("Caliby native CA identity map is not a unique subset of the input.")
            original = [canonical_lookup[key] for key in keys]
            wt = batch["restype"].argmax(-1)
            expected = torch.tensor(self.const.AF3_ENCODING.encode_aa_seq("".join(st.sequence[i] for i in original)), device=self.device).reshape(1,-1)
            if not torch.equal(wt, expected): raise Unsupported("Caliby author sequence identity differs.")
            x, y = np.asarray(ca.coord,dtype=np.float64), st.coordinates[original,1].astype(np.float64)
            error = float(np.max(np.abs(np.linalg.norm(x[:,None]-x[None,:],axis=-1)-np.linalg.norm(y[:,None]-y[None,:],axis=-1))))
            if error > .004: raise Unsupported("Caliby author backbone distances changed beyond the original tolerance.")
            batch["noise"] = None
            self.calls += 1
            parameters, batch, _ = self.model.denoiser.compute_potts_params(batch, sampling_inputs=copy.deepcopy(self.sampling))
            if not parameters["mask_i"].bool().all(): raise Unsupported("Caliby native Potts mask contains unresolved sites.")
            parameters = {key:value.detach().cpu().double() if value.is_floating_point() else value.detach().cpu()
                for key,value in parameters.items() if key in ("h","J","edge_idx","mask_i","mask_ij")}
            wt = wt.cpu()
            ew = float(self.energy(S=wt, **parameters)[0][0])
            self.geometry = dict(parameters=parameters, wt=wt, WT=ew,
                lookup={old:local for local,old in enumerate(original)}, retained=len(original),
                CA_pair_distance_max_abs_A=error, batch=batch, author_checked=False)
        data = self.geometry
        mutant = data["wt"].clone()
        for i, aa in changes.items():
            if i not in data["lookup"]: raise Unsupported("Caliby native author featurizer removed a target.")
            mutant[0,data["lookup"][i]] = int(self.const.AF3_ENCODING.encode_aa_seq(AA[aa])[0])
        em = float(self.energy(S=mutant, **data["parameters"])[0][0])
        proof = dict(WT=data["WT"], MUT=em, retained=data["retained"],
            CA_pair_distance_max_abs_A=data["CA_pair_distance_max_abs_A"], energy_dtype="float64",
            contexts_evaluated=["complex"], added_coordinates=False, native_author_filtering=True)
        if not data["author_checked"]:
            self.calls += 2
            author_wt = float(next(iter(self.model.score_samples(copy.deepcopy(data["batch"]), sampling_inputs=copy.deepcopy(self.sampling)).values()))["U"])
            author_batch = copy.deepcopy(data["batch"])
            for i, aa in changes.items():
                j = data["lookup"][i]; token = int(self.const.AF3_ENCODING.encode_aa_seq(AA[aa])[0])
                author_batch["restype"][0,j] = 0; author_batch["restype"][0,j,token] = 1
            author_mut = float(next(iter(self.model.score_samples(author_batch, sampling_inputs=copy.deepcopy(self.sampling)).values()))["U"])
            if abs(author_wt-data["WT"]) >= .02+1e-5*abs(data["WT"]) or abs((author_wt-author_mut)-(data["WT"]-em)) >= .03+1e-5*abs(data["WT"]):
                raise RuntimeError("Caliby native energy fails the recorded author score_samples parity gate.")
            proof.update(author_WT_difference=abs(author_wt-data["WT"]), author_score_difference=abs((author_wt-author_mut)-(data["WT"]-em)))
            data["author_checked"] = True
        return data["WT"]-em, proof

    def predict(self, request):
        _, changes = self._new_input(request)
        if self.method in ("ProteinMPNN", "PottsMPNN"): return self._mpnn(request, changes)
        if self.method == "COORDinator": return self._coordinator(request, changes)
        return self._caliby(request, changes)
