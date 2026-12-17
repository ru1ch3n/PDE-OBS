# Third-Party Notices

This repository provides an original benchmark harness. It **does not redistribute** third-party datasets, pretrained weights, or upstream source code. Users must download external assets from official sources and comply with their licenses/terms.

## DiffusionPDE (code / datasets / pretrained checkpoints)
- Official repo:
  ```text
  https://github.com/jhhuangchloe/DiffusionPDE
  ```
- Paper:
  ```text
  https://arxiv.org/abs/2406.17763
  ```
- License/terms: see upstream repository.
- PDE-OBS does not vendor DiffusionPDE source. The numerical protocol cites
  its published use of second-order finite differences, FNO-derived periodic
  solvers, and related PDE-generation settings. DiffusionPDE is CC BY-NC-SA 4.0;
  do not copy its training code or redistribute its assets as MIT content.

## NeuralOperator (FNO ecosystem)
- Official repo:
  ```text
  https://github.com/neuraloperator/neuraloperator
  ```
- Original data-generation reference:
  ```text
  https://github.com/ixScience/fourier_neural_operator/tree/master/data_generation
  ```
- License/terms: see upstream repository.
- The periodic vorticity solver design follows the MIT-licensed FNO
  data-generation reference (pseudospectral streamfunction, 2/3 dealiasing,
  Crank--Nicolson viscosity, and the reference `1e-4` internal time step).
  PDE-OBS contains an independently written, NumPy-based implementation and
  records its own solver ID.

## Convolutional Neural Operator (CNO)
- Official repo:
  ```text
  https://github.com/camlab-ethz/ConvolutionalNeuralOperator
  ```
- Paper:
  ```text
  https://arxiv.org/abs/2302.01178
  ```
- License/terms: see upstream repository.

## DeepONet reference implementation
- Reference repo:
  ```text
  https://github.com/lululxvi/deeponet
  ```
- License/terms: see upstream repository.
- The campaign adapter is independently implemented from the published
  branch--trunk construction. No DeepONet source is redistributed. The
  inspected reference revision is recorded in the campaign registry and is
  licensed CC BY-NC-SA 4.0 upstream.

## Transolver
- Official repo:
  ```text
  https://github.com/thuml/Transolver
  ```
- Paper:
  ```text
  https://arxiv.org/abs/2402.02366
  ```
- License/terms: MIT in the inspected upstream revision.
- PDE-OBS uses an independently integrated structured-grid, mask-conditioned
  physics-attention adapter and does not vendor the upstream source tree.

## GNOT
- Official repo:
  ```text
  https://github.com/thu-ml/GNOT
  ```
- Paper:
  ```text
  https://proceedings.mlr.press/v202/hao23c.html
  ```
- No license file was found in the inspected upstream revision. Consequently,
  PDE-OBS does not copy or redistribute GNOT source. Its local adapter is an
  independent paper-guided implementation of heterogeneous normalized
  attention and is not described as an exact code reproduction.

## PINNs reference implementation
- Reference repo:
  ```text
  https://github.com/maziarraissi/PINNs
  ```
- License/terms: see upstream repository.

## Representative PDE Benchmarks (RPB), Poisson part - October 2026 revision
- Data record (CNO authors):
  ```text
  https://zenodo.org/records/10406879
  ```
- Paper: Raonic et al., Convolutional Neural Operators for robust and accurate learning of PDEs (NeurIPS 2023).
- Licence: CC BY 4.0 (data). PDE-OBS does **not** redistribute the RPB files. Download `data.zip`
  (md5 268a51a9c90f4ee01cd0c1495664ec25) from Zenodo; `pdeobs.revision.external.rpb` converts the two
  Poisson files without changing values and keeps the authors' train / validation / test / OOD split.
  Results derived from these data must attribute the source.
- Also the RPB setting of the November 2026 STATIC-5 study; its models are under `november2026/models/static5/` of
  `ru1ch3n/PDE-OBS` (weights only; no RPB data).

## RealPDEBench Cylinder, measured branch - November 2026 (`pdeobs.measurements`, REAL-5)
- Data record (Hugging Face dataset, revision 0ae44260):
  ```text
  https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench
  ```
- Paper: arXiv:2601.01829.
- Licence: CC BY-NC 4.0 (data). PDE-OBS does **not** redistribute these data; `pdeobs.measurements.realpdebench`
  converts a local copy of the measured cylinder branch. The REAL-5 weights under `november2026/models/real5/` of
  `ru1ch3n/PDE-OBS` were trained on these data. Results derived from these data must attribute the source.

## DeepJEB - November 2026 (`pdeobs.geometry`, DeepJEB demo)
- Data record (Hugging Face dataset, v1.0):
  ```text
  https://huggingface.co/datasets/KAIST-SmartDesignLab/DeepJEB
  ```
- Paper: Hong, Kwon, Shin, Park and Kang, DeepJEB: 3D Deep Learning-Based Synthetic Jet Engine Bracket Dataset,
  Journal of Mechanical Design 147(4), 041703 (2025).
- Licence: ODC-By (attribution required). PDE-OBS does **not** redistribute DeepJEB data;
  `pdeobs.api.create_deepjeb_dataset` converts a local copy, and derived records keep the attribution duty. The DeepJEB
  demo models under `november2026/models/deepjeb/` of `ru1ch3n/PDE-OBS` were trained on records derived from it.
