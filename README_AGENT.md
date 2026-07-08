# Agent Operating Notes

This folder is a long-running harness for hard-question expansion.

Start every session by reading:

1. `feature_list.json`
2. `progress.md`
3. `pipeline.yaml`

Then run:

```powershell
python .\xinkuohard\verify_pipeline.py
```

Use dry-run before external model calls:

```powershell
python .\xinkuohard\run_pipeline.py --dry-run --batch-id batch_0001
```

Batch run command:

```powershell
python .\xinkuohard\run_pipeline.py --batch-id batch_0001
```

Full batch plan command:

```powershell
python .\xinkuohard\run_pipeline.py
```

Do not put API keys in `pipeline.yaml`; use `xinkuohard/.env`.

When changing pipeline behavior:

- Update `feature_list.json` status and acceptance criteria.
- Append verification evidence to `progress.md`.
- Keep paths relative to the `xinkuohard` directory unless there is a clear reason.
