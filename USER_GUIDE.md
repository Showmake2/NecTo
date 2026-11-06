# Use NecTo

**For users who want to make predictions or explore them in the local website.**

NecTo accepts a protein structure and evaluates amino-acid substitutions using an explicit learned interaction model. For most users, we recommend the local website for predictions, structure inspection, candidate screening and contribution analysis. Use command-line or Python inference when you need batch processing or integration into your own scripts.

## 1. Get the prediction package

Download [NecTo-code-model.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-code-model.zip) from [release v1.0.0](https://github.com/Showmake2/NecTo/releases/tag/v1.0.0). It includes the source, the manuscript checkpoint, browser resources and a small example. This is the only package needed to use the website or code inference. The repository is private during prepublication preparation; access requires an authorised GitHub account until the owner makes it public.

The other release packages are [NecTo-paper-data.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-paper-data.zip) for manuscript replay and [NecTo-training-metadata.zip](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/NecTo-training-metadata.zip) for membership/split/sampling inspection. Their sizes, SHA256 checksums and member lists are in [manifest.json](https://github.com/Showmake2/NecTo/releases/download/v1.0.0/manifest.json). These two optional packages are not required for ordinary prediction; training metadata does not include full coordinate/tensor packs.

For a new server, copy `NecTo-code-model.zip` to your own project directory (for example with `scp NecTo-code-model.zip USER@SERVER:/path/to/project/`), log in, and extract it there:

```bash
cd /path/to/project
python3 -m zipfile -e NecTo-code-model.zip .
cd NecTo
```

Every archive contains the `NecTo/` top-level directory. Continue from that directory; do not mix this environment with the separate paper-reproduction environment. If adding an optional archive later, extract it into the same parent directory and allow the contents to merge into the existing `NecTo/`; do not extract into `NecTo/` itself. For an existing Git clone named `NecTo`, use the same parent-directory extraction. Git clone and GitHub's automatic source archive contain neither the checkpoint nor the large paper/training data packages; obtain those from the versioned release links above.

## 2. Install

Start in the extracted `NecTo/` directory (the one containing `pyproject.toml` and `weights/`). The commands below use a new Python 3.12 environment. Start with CPU inference; no CUDA driver or comparison-model installation is needed for the examples.

On a Linux server:

```bash
cd /path/to/NecTo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r environments/inference-tested.txt
python -m pip install -e .
python -m pip check
```

If `python3 --version` reports Python 3.12, `python3 -m venv .venv` is equivalent. If venv creation reports that `ensurepip` is unavailable, have your administrator install the Python 3.12 venv component, then retry. Keep this shell open for the website command.

On Windows PowerShell:

```powershell
cd C:\path\to\NecTo
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r environments/inference-tested.txt
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m pip check
```

For subsequent Windows commands, replace `python` with `& .\.venv\Scripts\python.exe`; activation is not required. Expected installation check: `No broken requirements found.` Dependencies are installed once; the website then uses local weights and bundled browser assets.

For GPU use, install the compatible CUDA build of **PyTorch 2.8.0** instead of its CPU build, following the [official version-specific instructions](https://pytorch.org/get-started/previous-versions/#v280), and use `--device cuda:0`. The [tested runtime pins](environments/inference-tested.txt) retain NumPy 1.26.4 and PyTorch 2.8.0. CPU examples are the first installation check, not a GPU throughput test.

## 3. Recommended: use the local website

### Start the application

On your own computer:

```bash
python -m necto_web --device cpu
```

Wait for `NecTo is ready: http://127.0.0.1:8765 | device: cpu`. This means the checkpoint and its source identities were verified and the model loaded. Open **http://127.0.0.1:8765** if a browser does not open automatically.

On a remote server, run in the activated environment:

```bash
python -m necto_web --device cpu --no-browser --port 8765
```

Keep that terminal running. In a **second terminal on your own computer**, open an SSH tunnel using your server login:

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 -o ExitOnForwardFailure=yes USER@SERVER
```

Replace `USER@SERVER` with your SSH account and server address, then open **http://127.0.0.1:8765 on your own computer**. The application intentionally listens on the server's loopback address: opening `http://SERVER:8765` is not the connection method. The tunnel normally stays silent and must remain open. If local port 8765 is occupied, use `-L 127.0.0.1:8766:127.0.0.1:8765` and browse to port 8766. If the server port is occupied, start NecTo with another `--port` and match the tunnel's final port to it.

### First example: one stability prediction

1. Click **ddG · Ubiquitin** under Built-in examples. Check that 1UBQ loads with **76 residues**, one chain, and a visible 3D structure. Leave Protein chain as **A**.
2. Keep **Changes per variant = 1** and set **Variants to test = 1**.
3. In the Residue navigator, click **K27** on chain A. Confirm **Selected region** and **1 selected**; only this residue should be selected.
4. Expand **Search options** and replace Allowed amino acids with **KR**. Leave the ranking objective at Higher stability.
5. Click **Run mutation screen**. The single allowed change is **A:K27R**. Expect one ranked candidate with score approximately **-3.202943**, `Exhaustive` search and all allowed combinations scored. A negative score is a valid prediction.
6. Click the candidate's **Explain** action. Check the score reconciliation, residue contribution table and structure coloring. Switch **Residues / Residue pairs**, or use **View in 3D** and the contribution links to inspect the terms.
7. Download **CSV** and **Full report** (JSON), then **Residues CSV** and **Explanation JSON**. Keep these before closing the server; uploaded structures and jobs are session data held in memory.

The 3D viewer requires browser WebGL. If it is blank, enable browser hardware acceleration/WebGL and reload. Structure colors and contribution links refer to the input coordinates; no mutant structure is generated.

### Second example: binding prediction

Click **PPI · Trypsin–inhibitor** to load 2PTC. Set Partner A to **E** and Partner B to **I**. Keep one change and one returned variant, select only **K15 on chain I**, and use alphabet **KR**. Run the screen for **I:K15R**, then select **Explain**. Expect one binding score of approximately **-1.155201**, reconciled contributions, and a two-partner 3D view. The result records `ppi_regraph_partners_fp64`; this is the browser/CLI protocol described below.

Once both examples work, upload your own PDB and expand the search region or allowed amino acids. Large multi-mutation screens take longer than these one-candidate checks.

The website uses the packaged offline structure viewer and needs no account. Computation occurs on the computer/server running NecTo. With a remote deployment, your browser sends the structure through the SSH tunnel to that server. Stop NecTo with Ctrl+C in its server terminal and stop the tunnel with Ctrl+C in its local terminal.

## 4. Optional: run the command-line example

From the same `NecTo/` directory and environment:

```bash
python -m necto predict --pdb examples/1UBQ.pdb --left A --input examples/1ubq_variants.csv --output outputs/1ubq.csv --device cpu
```

Expected files:

| Output | Expected contents |
|---|---|
| `outputs/1ubq.csv` | Five input rows retained: three `scored`, two `noop`; no `NA` |
| `outputs/1ubq.mapping.csv` | Model indices mapped to the 76 author-numbered residues |
| `outputs/1ubq.json` | Checkpoint/structure identity, scoring mode and coverage |

Compare with [examples/expected_1ubq_cpu.csv](examples/expected_1ubq_cpu.csv): A:K27R is approximately -3.202943, the double substitution -5.433317, and the remaining scored row -3.686915. No-change scores are exactly zero. The website's one-candidate example and the corresponding CLI row use the same model and readout. Small floating-point differences can occur across platforms; row identities, statuses and checkpoint identity should agree.

The CLI writes tables and metadata, not a rendered 3D image. Use the website example above to inspect the same mutation's structure and contributions. The checkpoint at `weights/necto.pt` is verified by SHA256 before loading. For weights stored elsewhere, add `--checkpoint /path/to/necto.pt`.

## 5. Code inference for batch workflows

Prepare a PDB file and a CSV with a `mutations` column. `id` is optional:

```csv
id,mutations
variant_1,A:K27R
variant_2,A:K27R;A:D52N
wild_type,
```

The syntax is **chain:wild-type residue + author residue number + mutant residue**. Multiple substitutions are separated by semicolons. Use the PDB's author residue numbering, not atom serial numbers or a newly numbered sequence. For an insertion code A at residue 27, use `A:K27AR`; use `_` for a blank chain identifier.

For stability, select one chain:

```bash
python -m necto predict --task ddg --pdb protein.pdb --left A --input variants.csv --output outputs/stability.csv --device cpu
```

For PPI, explicitly select the two partners; comma-separated chain lists represent a multichain partner:

```bash
python -m necto predict --task ppi --pdb complex.pdb --left A --right B --input variants.csv --output outputs/binding.csv --device cpu
```

Use `--device cuda:0` to select a GPU. The input interface supports up to three substitutions per variant. Each row is retained:

| Status | Meaning |
|---|---|
| `scored` | Valid variant; a score was produced |
| `noop` | No amino-acid change; score is zero |
| `NA` | Invalid/unavailable input; the `error` column gives the reason |

Missing backbone atoms, wild-type mismatches and invalid residue identifiers are reported rather than silently remapped. A file containing invalid rows returns a nonzero exit code while preserving the valid results and error rows. See [detailed input and output definitions](docs/usage.md).

## 6. Read the result correctly

Higher scores indicate greater model preference under the displayed scoring protocol. They are **statistical energy differences in arbitrary units**, not calibrated experimental ΔΔG in kcal/mol. The contribution view decomposes the model's score into explicit site and pair terms.

The browser/CLI PPI mode reconstructs the isolated partners' graphs. The manuscript also contains a distinct saved-common-graph analysis. The output records `scoring_mode` so these results are not confused; [protocol details](docs/protocols.md) and the [fixed-graph research API](docs/paper_scoring.md) are available when needed.

Large browser screens use a bounded search and report whether all combinations were enumerated. The website currently retains that search implementation; the paper's separately measured acceleration code is documented in the reviewer route.

## If something fails

| Message/problem | Action |
|---|---|
| `No module named necto` or `torch` | Run with the Python from `.venv`; install from the directory containing `pyproject.toml` |
| Browser cannot connect to a remote server | Wait for the ready message, keep the server and SSH tunnel running, and browse to the local tunnel port |
| Blank 3D panel | Enable WebGL/hardware acceleration in the browser, then reload |
| Dependency download fails | Check outbound access to the package index; rerun the failed pip command in the same environment |
| Checkpoint missing | Place the supplied `necto.pt` in `weights/`, or pass `--checkpoint` |
| Checkpoint SHA mismatch | Use the checkpoint from this release; do not bypass the identity check |
| CUDA unavailable | Use `--device cpu`, or install the matching CUDA-enabled PyTorch build |
| Residue not found / wild-type mismatch | Check chain, author number, insertion code and the submitted PDB |
| Port already in use | Select another `--port`; do not stop an unrelated server |

For paper reproduction, use [REVIEWER_GUIDE.md](REVIEWER_GUIDE.md). For training, see [docs/training.md](docs/training.md). Ordinary prediction does not require training data or any comparison method such as FoldX.

## Tested installation and examples

The [2 November new-server walkthrough](docs/validation/user_walkthrough_validation.json) records a fresh Linux/Python 3.12 environment, model loading, both browser examples and their exported explanations, browser structure/contribution views, and matching CLI predictions. The CPU example route was actually executed; CUDA installation and performance were not tested in this walkthrough.
