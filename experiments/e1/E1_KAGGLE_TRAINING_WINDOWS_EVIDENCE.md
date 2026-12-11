# Kaggle E1 training from Windows-accepted data

## Input evidence and scope

`E1_Train_120k_Kaggle_Windows_Evidence.ipynb` consumes the already completed E1 dataset. It never calls the generator or writes a new Manifest. Full 120,000-image PNG hashing/replay, journal integrity, quotas, source audit, and the 515-sample Human QA were accepted using Windows evidence and the source-bundled `windows_acceptance_evidence.json` receipt. Kaggle verifies the pinned source bundle, small E1 metadata, approval, the E1 Manifest as it is read once to build training rows, and the E0 lock/validation Manifest. It does **not** re-hash/decode all E1 PNGs, re-run the journal/quota/Human QA audit, or verify the original E0 ZIP from an extracted directory. Each PNG hash and image contract is still checked when the training or validation DataLoader reads that sample. The original E0 archive SHA is explicitly recorded as not reverified on Kaggle.

The receipt preserves `writer_disjoint_verified=false`; the owner-approved MNIST writer limitation remains in effect. Human QA covers 515 reviewed samples, not individual inspection of all 120,000 images. Synthetic-test and real-test are not opened or used.

## Kaggle input setup

Attach the existing private E1, E0, approval, and source Kaggle Datasets. Replace the old source-v7 input with the source bundle generated for this notebook (source v8); upload/extract its contents as the configured `e1-capsnet-source` dataset. Keep the E1/E0/approval datasets unchanged. Attach one Kaggle T4, enable Internet, and configure the private checkpoint Dataset `phngngbchminh/e1-capsnet-checkpoints` with an API credential in Kaggle's supported secret mechanism. Never place API tokens in notebook text or output.

The notebook is `RUN_TRAINING=False` by default, but Run All performs T4/resource preflight and a real private checkpoint sink probe upload/read-back. This intentionally creates a small probe version in the private checkpoint Dataset. Select a new unique `RUN_ID` for a new run. The notebook refuses a sink that already contains a training snapshot. For resume, select `TRAINING_MODE='resume'`; the newest snapshot must match the E1 Manifest and config, and both best/last checkpoints, optimizer state, history, and checksums must verify before restore.

Only set `USER_CONFIRMED_GPU_QUOTA=True` after checking the Kaggle account's remaining GPU quota, and set `RUN_TRAINING=True` after reviewing all preflight output. Training uses the locked config, T4/CUDA only, and the existing epoch-boundary checkpoint/resume code. A Kaggle run's access preflight is not a repeat of the Windows dataset acceptance.

## Local checks and limitations

Run from the worktree root with `PYTHONPATH=src;.` on Windows or `PYTHONPATH=src:.` on Linux:

```powershell
$env:PYTHONPATH="$PWD\src;$PWD"
python -m unittest tests.test_e1_kaggle_windows_acceptance -v
python -m unittest discover -s tests -p "test_e1*.py" -v
```

Local fixture tests verify acceptance-receipt gates, lightweight metadata loading, E0 validation lock/Manifest reading, and fail-closed mismatches. They do not prove Kaggle private-input access, T4/quota availability, private checkpoint upload/read-back, Linux memory budget, or an actual training/resume run. Those are only verified by running the notebook in Kaggle. Training has not been run by preparing this notebook.
