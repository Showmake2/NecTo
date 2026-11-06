# Main-model training

Read [docs/training.md](../docs/training.md) before running. The portable entry implements the frozen merged A1 main-model update: PL21, an effective batch of 16 structures, BF16 CUDA, 100k-step original cosine schedule and constant endpoint learning rate for the 100k→150k continuation.

```bash
python training/run.py --smoke
python training/run.py --config /path/main_model.json --data /path/portable_pack --output /path/new_run
```

The first command is a small synthetic CPU engineering check; it is not a main-model training experiment. The second requires the original sealed input pack and schedule. The actual scientific configuration is in [main_model.json](main_model.json), including the original initialization SHA and unchanged architecture. Bind it to an exact portable export with `prepare_config.py` to obtain the working configuration; the example JSON is only a schema illustration.

`pack.py` is the original parameterized atom14 input packer. `export_data.py` repacks already frozen IDs and schedules without selecting or resampling them. Neither command reconstructs missing historical training membership or sampling probabilities from a source summary.
