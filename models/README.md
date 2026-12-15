# Pre-generated model batches

The model batches of the Vivado campaigns, as `gen_models.py` wrote them. The
models have random weights, so generating them again gives different models;
these archives are the ones the published runs used.

| Archive | Files | Unpacked | Used by |
|---|---|---|---|
| `dense_latency_models.tar.xz` | 334 | 124 MB | HPRC campaign `dense_latency` |
| `dense_resource_models.tar.xz` | 334 | 123 MB | HPRC campaign `dense_resource` |
| `dense_latency_fast_small.tar.xz` | 200 | 312 MB | no campaign file (`dense_latency_fast` reads `dense_latency_fast/`, which is not in the repo) |
| `conv1d_models.tar.xz` | 668 | 230 MB | HPRC campaign `conv1d` |
| `conv2d_models.tar.xz` | 668 | 226 MB | HPRC campaign `conv2d`, Kubernetes campaign `conv2d` |

`models/unpack.sh [name ...]` checks an archive against `SHA256SUMS` and unpacks
it to `<repo>/<name>/`, where the campaigns read it. `HPRC_scripts/hls4ml_slurm.sh`
does this itself when a campaign's folder is missing.

The archives were made with
`tar --sort=name --mtime=2020-01-01 --owner=0 --group=0 --numeric-owner -cf - <name> | xz -6`.
