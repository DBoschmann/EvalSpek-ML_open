# Limitations and validation status

- The maintained boundary starts from prepared dill payloads. Raw detector-file
  parsing and the original HSU data-preparation environment are not included.
- Dill/pickle input is unsafe when obtained from an untrusted source.
- Dataset sizes and splits are version-dependent and must be read from manifests.
- No scientifically validated trained network is currently public in this checkout.
- The bundled checkpoint and spectra are synthetic-only technical smoke assets.
- Automatic CUDA selection is supported by training code, but numerical results
  can still vary across hardware/library combinations. Preserve image digest,
  seed, config, split manifest, and output manifest.
- Grad-CAM is an image-space diagnostic. It is not a validated inverse mapping
  to calibrated one-dimensional spectral importance, especially for MTF.
- Several dual-head v2 variants and diffusion correction are research/experimental
  until their corresponding release evidence and validation reports are approved.
- A final owner-approved open-source license and complete contributor/citation
  metadata are still required before declaring an open-source release.
