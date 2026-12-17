# Complex geometry: DeepJEB brackets as PDE-OBS records

`pdeobs.api.create_deepjeb_dataset` turns the DeepJEB jet-engine brackets (3-D finite-element solutions on parts with
holes, ribs and fillets) into ordinary PDE-OBS records. Everything downstream is the existing API: observation protocols
including the nine paper views, `api.train` with the learned models, `api.predict` and the strict `api.evaluate`.

Added in November 2026; the original benchmark code and results are unchanged.

## Source

Hong, Kwon, Shin, Park and Kang, *DeepJEB: 3D Deep Learning-Based Synthetic Jet Engine Bracket Dataset*, Journal of
Mechanical Design 147(4), 041703 (2025); Hugging Face dataset `KAIST-SmartDesignLab/DeepJEB` v1.0, licence ODC-By
(attribution required). PDE-OBS ships no DeepJEB data; derived records keep the attribution duty.

- 2,138 bracket designs (Ti-6Al-4V) in one common coordinate frame (mm), quadratic tetrahedral meshes.
- Four linear static load cases: vertical (`ver`), horizontal (`hor`), diagonal (`dia`), torsional (`tor`). Bolted
  interfaces fixed.
- Nodal fields per load case: displacement `x_disp`, `y_disp`, `z_disp`, `resultant_disp` (mm), signed von Mises `stress` (MPa).
- The source's own train/test design lists: `Metadata/{train,test}_split_{random,latent,performance}.json`.

Files needed per design: `FieldMesh/<id>.h5` (mesh) and `Field/<id>.csv` (nodal fields with coordinates), from the source's
`FieldMesh.tar.gz` and `Field.tar.gz`; `Metadata/` for the official splits.

**Node order.** In the files checked, the H5 `nodal_variables` follow the CSV row order, not the order of the H5 `vertices`,
and the H5 lacks the vertical-case x displacement. The loader takes every field from the CSV and places it on the vertices
by a one-to-one coordinate match (tolerance 1e-3 mm), and refuses a design that does not match.

## Records

One record is one design x one load case x one section plane of one field component.

- **Section.** The plane `z = offset` (default offsets 11, 22, 33, 44, 55 mm, from the base plate to the loading lug) on a
  fixed 128 x 128 grid over the common design frame x [-40, 72] mm, y [-166, 22] mm. The window is the same for every design,
  so a cell has the same physical size everywhere (0.875 mm in x, 1.47 mm in y). Rows increase y, columns increase x.
- **Values.** Each cell centre is located in a tetrahedron and the field is evaluated with the element's quadratic shape
  functions, i.e. the finite-element solution itself at that point.
- **Channels of the canonical record.**
  - `trajectory` (1, H, W, 1): the field on the section, 0 outside the part.
  - `geometry` (H, W, 1): 1 outside the part, 0 on the material. These cells are not part of the domain, like the solid
    cells of the grid PDEs; the learned models receive this channel (`geometry_channels=1`, the paper setting).
  - `condition` (H, W, 1): 1 on the material (the section shape). The `forward` task maps this shape to the field; it is
    well posed only for a dataset with a single load case (`load_cases=["ver"]`).
- **Skipped sections.** A section with less than 1 % material is not written; the receipt lists it.
- **Split.** Every record carries `split` = `train` / `test` of its design, so all load cases and sections of one design stay
  on one side. Train with `split="stored"`. Rules: `holdout:<n>` (n test designs by SHA-256 rank of the id; default
  `holdout:6`), `deepjeb:random|latent|performance` (the source's lists), `all`, or explicit design lists.
- **Metadata** per record: design, load case, component, units, section (axis, offset, cell size, material fraction), the
  coordinate-match distance and the mid-node check of the mesh.
- `deepjeb_receipt.json` in the output directory records the source, the designs and their split, the grid, skipped
  sections, timings and the sample-id digest.

The paper views are defined on the whole 128 x 128 array. On a section they also observe cells outside the part (value 0,
known from `geometry`), and the perimeter band `BD` falls mostly outside the part.

## Usage

```python
from pdeobs import api

data = api.create_deepjeb_dataset(raw="DeepJEB", out="runs/deepjeb-stress", component="stress")
obs = api.make_observation("paper:R50")
run = api.train(data, task="recovery", model="fno", preset="paper", observation=obs, split="stored",
                budget={"epochs": 100}, out="runs/deepjeb-fno")
predictor = api.load_predictor(run.artifact.path)
package, targets = api.inference_input_from_dataset(data, api.make_observation("paper:CL"), sample_ids=run.split.test_ids)
score = api.evaluate(api.predict(predictor, package), targets)
```

Command line:

```
python -m pdeobs.geometry.deepjeb describe --raw <dir with FieldMesh/ and Field/>
python -m pdeobs.geometry.deepjeb build --raw <dir> --out <new dir> --component stress --split holdout:6
```

`create_deepjeb_dataset` refuses a non-empty output directory, a design outside the frame and an unknown component.

## Code

- `pdeobs.geometry.mesh`: `MeshCase`, tetrahedron shape functions, `sample_plane`.
- `pdeobs.geometry.deepjeb`: source reader, coordinate placement, splits, `write_records`.
- `pdeobs.api.create_deepjeb_dataset`: the API entry; returns an ordinary `DatasetHandle`.

Tests: `tests/test_geometry_deepjeb.py`. They use a synthetic quadratic-tetrahedron box written in the source layout,
including a permuted CSV. They check that quadratic fields are reproduced exactly on sections, cover splits and refusals,
and run the API route end to end (train, predict, evaluate).
