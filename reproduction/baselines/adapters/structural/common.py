"""Hash-bound inputs and identity maps shared by the four structural adapters."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

AA = "ACDEFGHIKLMNPQRSTVWY"


class MissingAsset(RuntimeError):
    pass


class Unsupported(ValueError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path, expected=None):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise MissingAsset("Required asset is absent: "+str(path))
    actual = sha(path)
    if expected and actual != expected:
        raise MissingAsset("Asset SHA256 differs: "+str(path))
    return path, actual


def check_sources(method, source):
    catalog = json.loads((Path(__file__).resolve().parents[2]/"methods.json").read_text())
    item = next(row for row in catalog["methods"] if row["method"] == method)
    pins = {}
    for pin in item["upstream_code_asset_pins"]:
        _, digest = check_file(source/pin["path"], pin["sha256"])
        pins[pin["path"]] = digest
    return pins


def verify_request(request):
    path = Path(request.get("input_path") or request.get("pdb_path") or "").resolve()
    if not path.is_file():
        raise Unsupported("Input file is absent: "+str(path))
    expected = request.get("input_sha256")
    if not expected or sha(path) != expected:
        raise Unsupported("Input SHA256 is absent or differs from the request.")
    if request.get("task") not in ("folding", "binding"):
        raise Unsupported("task must be folding or binding")
    left, right = request.get("left"), request.get("right")
    if (not isinstance(left, list) or not left or not isinstance(right, list)
            or any(not isinstance(c, str) or len(c) != 1 for c in left+right)
            or len(set(left+right)) != len(left+right)):
        raise Unsupported("Explicit non-overlapping one-character chain IDs are required.")
    if request["task"] == "binding" and not right:
        raise Unsupported("Binding requires two explicit partner groups.")
    if request["task"] == "folding" and (len(left) != 1 or right):
        raise Unsupported("The recorded folding protocol accepts one chain.")
    changes = request.get("mutations")
    if not isinstance(changes, list) or not changes:
        raise Unsupported("At least one declared substitution is required.")
    seen = set()
    for change in changes:
        key = (change["chain"], change["number"], change.get("insertion", ""))
        if (key in seen or key[0] not in left+right or type(key[1]) is not int
                or any(not isinstance(change.get(name), str) or len(change[name]) != 1 or change[name] not in AA
                       for name in ("wt", "mutant"))):
            raise Unsupported("Invalid, duplicate or out-of-partner substitution.")
        seen.add(key)
    return path


def canonical(request):
    """Use the bundled exact first-model PDB parser, or byte-checked RF14 tensor."""
    import numpy as np
    path = verify_request(request)
    if request["input_kind"] == "pdb":
        from pottsenergy.ppi import load_complex
        return load_complex(path, "".join(request["left"]), "".join(request["right"]))
    if request["input_kind"] != "rf14" or request["task"] != "folding":
        raise Unsupported("RF14 inputs are supported only for the recorded single-chain folding protocol.")
    import torch
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sequence = raw["seq"]
    if request.get("reference_sequence") and sequence != request["reference_sequence"]:
        raise Unsupported("RF14 sequence differs from the declared reference.")
    xyz, observed = raw["xyz"].float(), raw["mask"].bool()
    if not isinstance(sequence, str) or xyz.shape != (len(sequence), 14, 3) or observed.shape != (len(sequence), 14):
        raise Unsupported("RF14 seq/xyz/mask schema differs from the frozen input protocol.")
    mask = (observed[:, :4] & xyz[:, :4].isfinite().all(-1)).all(-1).numpy()
    chain = request["left"][0]
    return SimpleNamespace(sequence=sequence.replace("-", "X"), coordinates=xyz[:, :4].numpy(),
        mask=mask, residue_ids=tuple((chain, i+1, "") for i in range(len(sequence))),
        chain_index=np.ones(len(sequence), dtype=np.int64), residue_index=np.arange(len(sequence)),
        partner=np.zeros(len(sequence), dtype=np.int64), left_chains=chain, right_chains="")


def changes_for(request, structure):
    lookup = {tuple(key): i for i, key in enumerate(structure.residue_ids)}
    changes = {}
    for row in request["mutations"]:
        if (type(row.get("number")) is not int or any(not isinstance(row.get(name), str)
                or len(row[name]) != 1 or row[name] not in AA for name in ("wt", "mutant"))):
            raise Unsupported("Invalid one-letter amino-acid substitution or residue number.")
        key = (row["chain"], int(row["number"]), row.get("insertion", ""))
        i = lookup.get(key)
        if i is None or i in changes or not structure.mask[i] or structure.sequence[i] != row["wt"]:
            raise Unsupported("Mutation target is absent, incomplete or has a different WT: "+str(key))
        changes[i] = AA.index(row["mutant"])
    return changes


def backbone_pdb(structure, indices):
    from pottsenergy.ppi import THREE_TO_ONE
    names = {value: key for key, value in THREE_TO_ONE.items() if key != "MSE"}
    lines = []
    for i in indices:
        chain, number, insertion = structure.residue_ids[i]
        for atom, xyz in zip(("N", "CA", "C", "O"), structure.coordinates[i]):
            lines.append(f"ATOM  {len(lines)+1:5d} {atom:>4s} {names[structure.sequence[i]]} {chain}{number:4d}{insertion or ' '}   "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {atom[0]:>2s}")
    return "\n".join(lines)+"\nEND\n"
