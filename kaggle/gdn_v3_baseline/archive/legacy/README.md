# Legacy NGRC and LAERC implementations

These implementations document the project's earlier research stages. They are not part of the production build.

- `ngrc.hpp` contains the ridge-regression NGRC baseline.
- `laerc.hpp` contains the original MLP-based LAERC model.
- `laerc_v2.hpp` contains the streaming reservoir and Delta-memory experiment.
- `laerc_v2_quant.hpp` contains its quantized inference path.

The active model is GDN v3 in `src/gdn.hpp` and `src/gdn_quant.hpp`.
