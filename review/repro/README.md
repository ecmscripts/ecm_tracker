# Reproduction scripts (November 2026 review)

These are the probes the review used as evidence, copied unchanged from the review session's
scratch folder. Each one builds synthetic data in a temporary folder and sets its own temporary
`TRACKER_CONFIG_DIR`; none of them touches `mts_assets/`, the `plugins/` folder or the user's
settings. Run them from the repository root, for example:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"; uv run python review/repro/mts/probe_wheel_discards_tracking.py
```

They record behaviour; they are not tests. After the fixes on the `review-fixes` branch, the
probes for the fixed findings print the corrected behaviour. The regression tests are in
`tests/test_review_critical.py`.

The `gui/common.py` and `mts/common.py` helpers put the repository root on `sys.path`.
`mts/common.py` hard-codes this machine's checkout path.
