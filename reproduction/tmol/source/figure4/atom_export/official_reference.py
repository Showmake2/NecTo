"""Independent CPU energy exporter using frozen TMol's actual C++ potentials.

No Rosetta/TMol energy equation is reimplemented here. The three author test
bindings are combined into one separately named JIT extension; installed TMol
headers remain authoritative. Build output must be outside the frozen env.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace
from typing import Mapping, Sequence

from atom_accounting import Event, FROZEN_COMMIT


CANONICAL_PAIR_TERMS = (
    "fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec", "hbond",
    "lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_ninja(cache_root: Path) -> dict:
    """Expose an existing, verified Ninja binary only in this process's PATH.

    The standalone task dependency is installed by the controller under its
    cache/tools, never into frozen TMol/PyTorch environments. This helper does
    not install anything or scan unrelated environment trees.
    """
    import torch

    existing = shutil.which("ninja")
    candidates = [Path(existing)] if existing else []
    candidates.append(Path(os.sys.prefix) / "bin" / "ninja")
    torch_source = Path(torch.__file__).resolve()
    for parent in torch_source.parents:
        if parent.name == "site-packages":
            candidates.append(parent / "ninja" / "data" / "bin" / "ninja")
        if (parent / "lib").is_dir():
            candidates.append(parent / "bin" / "ninja")
    candidates.append(cache_root.parent / "tools" / "ninja_pkg" / "ninja" / "data" / "bin" / "ninja")
    checked = []
    for candidate in dict.fromkeys(candidates):
        checked.append(str(candidate))
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            continue
        probe = subprocess.run([str(candidate), "--version"], check=False,
                               capture_output=True, text=True, timeout=10)
        if probe.returncode != 0 or not probe.stdout.strip():
            continue
        prepend = existing is None or Path(existing).resolve() != candidate.resolve()
        if prepend:
            os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ.get("PATH", "")
        if shutil.which("ninja") is None:
            raise RuntimeError("Verified Ninja was not exposed in the build process PATH")
        return {"path": str(candidate.resolve()), "version": probe.stdout.strip(),
                "sha256": _sha(candidate), "path_prepended_in_process": prepend,
                "checked_candidates": checked}
    raise FileNotFoundError("No verified Ninja executable; checked: " + ", ".join(checked))


def build_official_reference(cache_root: str | Path):
    """Compile official author wrappers with one extra count-pair/V-only binding.

    Call only inside the allocated CPU Slurm job. This function does not edit
    TMol, install packages, set TMOL_USE_JIT, or compile any CUDA translation unit.
    The caller must verify the frozen environment/source identity independently.
    """
    import tmol
    from tmol.utility._cpp_extension import _load

    folder = Path(__file__).resolve().parent
    upstream = folder / "upstream"
    paths = [upstream / f"tmol__tests__score__{term}__potentials__compiled.pybind.cpp"
             for term in ("ljlk", "hbond", "lk_ball")]
    chunks = []
    for term, path in zip(("ljlk", "hbond", "lk_ball"), paths):
        source = path.read_text()
        if term in ("ljlk", "hbond"):
            old = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { bind_potentials<double>(m); }"
        else:
            old = ("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
                   "  bind_build_waters<double>(m);\n"
                   "  bind_potentials<double, 2>(m);\n"
                   "  bind_potentials<double, 3>(m);\n}")
        if source.count(old) != 1:
            raise RuntimeError(f"Unexpected frozen upstream binding text: {path}")
        chunks.append(source.replace(old, ""))
    # This extra binding invokes TMol's actual count-pair routine. N=1 means
    # each connection contributes the path distance for one specified atom.
    # The V-only hbond binding avoids calculating unused coordinate gradients.
    chunks.append(r'''
#include <pybind11/stl.h>
#include <tmol/score/common/count_pair.hh>
static tmol::score::ljlk::potentials::LJLKTypeParams<double> prepared_ljlk(std::vector<double> const& p) {
  TORCH_CHECK(p.size() == 13, "LJLK native parameter width");
  return {p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12]};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  tmol::score::ljlk::potentials::bind_potentials<double>(m);
  tmol::score::hbond::potentials::bind_potentials<double>(m);
  tmol::score::lk_ball::potentials::bind_build_waters<double>(m);
  tmol::score::lk_ball::potentials::bind_potentials<double, 2>(m);
  tmol::score::lk_ball::potentials::bind_potentials<double, 3>(m);
  // Frozen pose kernel uses MAX_N_WATER=4 (author tests bind only 2/3).
  tmol::score::lk_ball::potentials::bind_potentials<double, 4>(m);
  m.def("count_pair_separation", [](std::vector<int> const& di,
                                    std::vector<int> const& dj,
                                    std::vector<int> const& seps) {
    TORCH_CHECK(seps.size() == di.size() * dj.size(), "connection matrix shape");
    return tmol::score::common::count_pair::shared_mem_inter_block_separation<1, int>(
        4, 0, 0, int(di.size()), int(dj.size()), di.data(), dj.data(), seps.data());
  });
  m.def("hbond_score_V", &tmol::score::hbond::potentials::hbond_score<double, int>::template V<double>);
  // The native packed parameters (including precomputed sqrt/de-solvation and
  // smoothing coefficients) are copied, never recomputed in this adapter.
  m.def("prepared_ljlk_V", [](double dist, int cp, std::vector<double> const& pi,
                              std::vector<double> const& pj, std::vector<double> const& gp) {
    using namespace tmol::score::ljlk::potentials;
    TORCH_CHECK(gp.size() == 5, "LJ global parameter width");
    auto i = prepared_ljlk(pi), j = prepared_ljlk(pj);
    LJGlobalParams<double> g{gp[0],gp[1],gp[2],gp[3],gp[4]};
    auto lj = lj_score<double>::V(dist, cp, i.lj_params(), j.lj_params(), g);
    double lk = (!i.is_hydrogen && !j.is_hydrogen)
        ? lk_isotropic_score<double>::V(dist, cp, i.lk_params(), j.lk_params(), g) : 0;
    return std::make_tuple(lj[0], lj[1], lk);
  });
  m.def("prepared_elec_V", [](double dist, double qi, double qj, int cp,
                              std::vector<double> const& gp) {
    using namespace tmol::score::elec::potentials;
    TORCH_CHECK(gp.size() == 11, "Elec native parameter width");
    ElecGlobalParams<double> g{gp[0],gp[1],gp[2],gp[3],gp[4],gp[5],gp[6],gp[7],gp[8],gp[9],gp[10]};
    return elec<double>(dist, qi, qj, double(cp), g);
  });
  m.def("prepared_lkball_V", [](tmol::portable::Vec<double,3> I,
                                tmol::portable::Vec<double,3> J,
                                tmol::portable::Mat<double,4,3> WI,
                                tmol::portable::Mat<double,4,3> WJ, int cp,
                                std::vector<double> const& pi, std::vector<double> const& pj,
                                std::vector<double> const& gp) {
    using namespace tmol::score::lk_ball::potentials;
    TORCH_CHECK(pi.size()==9 && pj.size()==9 && gp.size()==5, "LKBall native parameter width");
    LKBallTypeParams<double> i{pi[0],pi[1],pi[2],pi[3],pi[4],pi[5],pi[6],pi[7],pi[8]};
    LKBallTypeParams<double> j{pj[0],pj[1],pj[2],pj[3],pj[4],pj[5],pj[6],pj[7],pj[8]};
    LKBallGlobalParams<double> g{gp[0],gp[1],gp[2],gp[3],gp[4]};
    return lk_ball_score<double,4>::V(I,J,WI,WJ,cp,i,j,g);
  });
}
''')
    source = "\n".join(chunks)
    digest = hashlib.sha256(source.encode()).hexdigest()
    cache_root = Path(cache_root).resolve()
    env_root = Path(os.sys.prefix).resolve()
    if cache_root == env_root or env_root in cache_root.parents:
        raise ValueError("Extension cache must be outside the frozen environment")
    ninja_receipt = _ensure_ninja(cache_root)
    build_dir = cache_root / ("NecToTMolAtom_" + digest[:16])
    build_dir.mkdir(parents=True, exist_ok=True)
    cpp = build_dir / "NecToTMolAtom.cpp"
    if not cpp.exists() or cpp.read_text() != source:
        cpp.write_text(source)
    receipt = {"frozen_commit": FROZEN_COMMIT,
               "source_sha256": digest, "tmol_path": str(Path(tmol.__file__).resolve()),
               "python_prefix": str(env_root), "cpu_only": True,
               "ninja": ninja_receipt,
               "build_directory": str(build_dir),
               "official_wrapper_sources": [{"path": str(p), "sha256": _sha(p)} for p in paths]}
    (build_dir / "source_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    module = _load("NecToTMolAtom_" + digest[:16], [str(cpp)],
                   build_directory=str(build_dir), with_cuda=False)
    return module, receipt


def scalar_parameters(table, index: int, names: Sequence[str]) -> SimpleNamespace:
    """Copy actual resolver attributes to pybind's official attribute caster."""
    return SimpleNamespace(**{name: float(getattr(table, name)[index].item()) for name in names})


@dataclass(frozen=True)
class PreparedAtom:
    index: int  # same global flattened pose-atom indexing as TMol coords
    block: int
    xyz: Sequence[float]
    # Namespace with lj_radius, lj_wdepth, lk_dgfree, lk_lambda, lk_volume,
    # is_donor, is_acceptor, is_hydroxyl, is_polarh, is_carbon_lk, is_hydrogen.
    ljlk: object
    charge: float
    ljlk_prepared: Sequence[float] | None = None
    lkball_prepared: Sequence[float] | None = None


def pair_events(module, atom_i: PreparedAtom, atom_j: PreparedAtom, *, pose: int,
                cp_ljlk: int, cp_elec: int, lj_global, elec_global) -> list[Event]:
    """One unordered all-atom LJ/LK/elec pair, exact author energy functions.

    cp_elec MUST use representative-path annotations, not raw bond distances.
    cp_ljlk MUST use the LJLK term's annotated path distances/crossover rule.
    Hydrogen LJ/elec energies are retained; LK is evaluated only for heavy pairs.
    """
    dist = math.dist(atom_i.xyz, atom_j.xyz)
    energies = {"fa_ljatr": 0.0, "fa_ljrep": 0.0, "fa_lk": 0.0}
    # Identical guard to ljlk_atom_energy, followed by the official functions.
    if dist * dist <= float(lj_global.max_dis) ** 2:
        atr, rep, lk = module.prepared_ljlk_V(dist, cp_ljlk,
                                             atom_i.ljlk_prepared, atom_j.ljlk_prepared,
                                             lj_global.prepared)
        energies["fa_ljatr"], energies["fa_ljrep"], energies["fa_lk"] = float(atr), float(rep), float(lk)
    energies["fa_elec"] = float(module.prepared_elec_V(
        dist, atom_i.charge, atom_j.charge, cp_elec, elec_global.prepared))
    return [Event(pose, term, atom_i.index, atom_j.index, value,
                  (atom_i.block, atom_j.block)) for term, value in energies.items()]


def hbond_event(module, *, pose: int, donor_block: int, acceptor_block: int,
                D: int, H: int, A: int, B: int, B0: int,
                xyz: Mapping[int, Sequence[float]], cp_hbond: int,
                pair_params, pair_polynomials, global_params,
                derived_D=None, derived_B=None, derived_B0=None) -> Event:
    """One ordered D-H→A event with official prepass-selected D/B/B0 atoms.

    D/H/A/B/B0 MUST come from _gen_hbond_bases; no name heuristics or gradients.
    Undefined D/B is handled exactly as the original kernel. B0 can be unused
    for a supported hybridisation, so a NaN sentinel vector is retained there.
    """
    energy = 0.0
    if cp_hbond >= 5 and D >= 0 and B >= 0:
        # Frozen global order: span,rise,width,sp3fade,threshold,max_ha_dis.
        if math.dist(xyz[H], xyz[A]) < float(global_params[5]):
            dxyz = derived_D if derived_D is not None else xyz[D]
            bxyz = derived_B if derived_B is not None else xyz[B]
            b0xyz = derived_B0 if derived_B0 is not None else (xyz[B0] if B0 >= 0 else [math.nan] * 3)
            energy = float(module.hbond_score_V(dxyz, xyz[H], xyz[A], bxyz, b0xyz,
                                                pair_params, pair_polynomials, global_params))
    # Invalid derived donor means no physical heavy endpoint: use H so the
    # independently validated bond graph can still give its heavy owner.
    return Event(pose, "hbond", D if D >= 0 else H, A, energy,
                 (donor_block, acceptor_block), auxiliaries=(H, B, B0),
                 metadata={"D": D, "H": H, "A": A, "B": B, "B0": B0})


def lkball_direction_events(module, atom_i: PreparedAtom, atom_j: PreparedAtom, *,
                            pose: int, cp_lkball: int, waters_i, waters_j,
                            global_params) -> list[Event]:
    """One polar-I←occluder-J direction, not an unordered pair.

    Invoke for both official directions when both endpoints are polar. The
    source function already divides bridge_uncpl by two; never divide again.
    waters MUST be official _gen_pose_waters output including NaN empty slots.
    """
    values = (0.0,) * 4
    if cp_lkball > 3 and math.dist(atom_i.xyz, atom_j.xyz) < float(global_params.distance_threshold):
        values = tuple(float(v) for v in module.prepared_lkball_V(
            atom_i.xyz, atom_j.xyz, waters_i, waters_j, cp_lkball,
            atom_i.lkball_prepared, atom_j.lkball_prepared, global_params.prepared))
    return [Event(pose, term, atom_i.index, atom_j.index, value,
                  (atom_i.block, atom_j.block),
                  metadata={"direction": "polar_i_from_occluder_j",
                            "water_anchor_i": atom_i.index, "water_anchor_j": atom_j.index})
            for term, value in zip(CANONICAL_PAIR_TERMS[5:], values)]


def check_pair_term_manifest(nonzero_offdiagonal_terms: Sequence[str], exported_terms: Sequence[str]):
    """Require explicit complete term coverage before calling a result complete."""
    expected, actual = set(nonzero_offdiagonal_terms), set(exported_terms)
    if expected != actual or not actual <= set(CANONICAL_PAIR_TERMS):
        raise ValueError(f"Pair-term coverage mismatch: expected={expected}, exported={actual}")
    return {"passed": True, "nonzero_offdiagonal_terms": sorted(expected),
            "unexported_total_terms": "must be separately inventoried from the frozen ScoreFunction"}
