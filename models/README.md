# Models

`example_autoencoder_v0.1.0.pt` is a small, deterministic technical reference
checkpoint trained only on `examples/data/synthetic_spectra.csv`. It exercises
the repository's real `mlp_ae` implementation, preprocessing, checkpoint load,
and inference paths. It is not a scientifically validated PGAA model and must
not be used for measurement interpretation.

Validated project checkpoints are not currently published in this checkout.
Each future model must be listed in `manifest.json` with its checksum, model
version, code release, configuration, training-data identifier, license/status,
and intended use. Large weights should be attached to a GitHub Release or an
archived research-data record instead of committed directly to Git.
