# E2-B private checkpoint sink

Create this Kaggle Dataset as **Private** under the `phngngbchminh` account with this directory's `dataset-metadata.json` and this README. Required handle: `phngngbchminh/e2b-capsnet-checkpoints`. Privacy is selected in Kaggle's UI; metadata JSON does not prove privacy.

This sink is dedicated to E2-B; do not reuse E0, E1, or another E2 sink. Keep only these initialization files before the first run. The notebook verifies Kaggle-reported privacy, current sink contents, nonce upload and a fresh read-back before training. For MODE=`resume`, preflight is read-only and verifies the exact RUN_ID, E1 Manifest, effective config, source identity, receipt, and checkpoint checksums.

Never place datasets, credentials, or unrelated files here. Checkpoints are appended as new Kaggle Dataset versions; an existing valid checkpoint is not overwritten by a new-run preflight.
