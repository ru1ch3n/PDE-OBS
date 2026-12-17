# Bring your own measurement data

`pdeobs.measurements` is a small, documented interface for using **measured or otherwise user-supplied fields** with
PDE-OBS predictors and the PDE-OBS scoring rules, without writing a dataset-specific evaluation loop. It keeps three
roles apart:

| role | object | contains | seen by the predictor |
|---|---|---|---|
| prediction inputs | `MeasurementInputs` | observed values, where they are, channel names / order / units, availability, declared grid and domain, record table, provenance | yes |
| evaluation reference (optional) | `EvaluationReference` | reference values, declared scoring support and how it was built, source validity status, reference type | **never** |
| provenance and grouping | `RecordTable` + provenance dictionaries | record, physical run, frame, split; case, source, licence, preprocessing, normalisation | as metadata only |

`predict()` accepts only prediction inputs and returns predictions in physical units; it has no reference argument and
produces no accuracy number. `score()` needs a separately supplied reference.

RealPDEBench Cylinder (measured PIV branch) is the worked integration example (`pdeobs.measurements.realpdebench`); a
synthetic example shows the generic path (`examples/measurements/generic_toy.py`).

## Supported inputs and limits

Supported:
- fields on a **regular 2-D grid** (`GridSpec(kind="regular_2d")`), channels-last arrays `(N, H, W, C)`;
- any number of named channels, with units recorded as given ("unspecified" is allowed and kept explicit);
- sensor locations given as grid cells (an availability mask), or as physical coordinates that lie on cell centres,
  mapped with `cells_from_coordinates` (it refuses off-centre, out-of-grid and duplicated points);
- predictors: a trained PyTorch field model with a frozen per-channel normaliser (`TorchFieldPredictor`, built from a
  checkpoint with `load_torch_predictor`), and the covariance-weighted linear reconstruction (`CovarianceFieldPredictor`,
  fitted on training fields with `fit_covariance`).

Not supported, and refused with an error rather than guessed:
- unstructured meshes, point clouds off the grid, raw camera images (map them onto a grid first with an explicit,
  documented method of your own);
- unspecified channel conventions (channel names and order must be declared and must match the predictor's);
- other spatial dimensions (1-D / 3-D);
- resampling: a predictor runs only on the grid it was built for;
- normalisation statistics computed from the data being predicted.

**Accepting a dataset is not evidence of generalisation.** The interface checks that inputs are well-formed and match
what a model expects. Whether a model trained elsewhere is accurate on new data is an empirical question that needs its
own evaluation (typically: a model trained on the new data through the existing training workflows).

## The data contract (schema `pdeobs-measurements/1`)

Arrays, channels-last:

| array | shape | dtype | meaning |
|---|---|---|---|
| `values` | `(N, H, W, C)` | float (stored as float32) | observed values; finite where available; NaN elsewhere (not inputs) |
| `available` | `(N, H, W)` | bool | True = the values of all C channels at this location are given to the predictor |
| `domain` | `(H, W)` | bool | optional: where measurements can exist / where a predictor is defined |
| reference `values` | `(N, H, W, C)` | float | reference fields, finite inside the scoring support |
| `scoring_support` | `(H, W)` or `(N, H, W)` | bool | the declared evaluation region |
| `validity` | `(N, H, W)` | bool | only when the source provides validity (`Validity("provided", mask)`) |

Counting. N is the number of records. A record with K available locations and C channels has K spatial locations and
K x C scalar readings: two velocity components at 256 locations are 256 locations and 512 readings
(`inputs.locations_per_record`, `inputs.readings_per_record`). If `observation["locations_per_record"]` is declared,
it must equal the realized count of every record exactly.

Records, runs, frames and software runs are different things:
- `RecordTable.record_id`: one record = one field / snapshot (unique);
- `run_id`: the **physical experimental run** (trajectory, experiment) the record comes from; scores are aggregated per
  run and then over runs;
- `frame_id`: the source frame / time index within that run;
- `split`: the train / validation / test assignment; a run may not appear in two splits (checked);
- software executions (jobs, processes, invocations) are never encoded in these fields.

Files: one `.npz` per object with the arrays and a JSON `schema` entry (role, channels, grid, validity, provenance,
declared observation). Inputs and references are separate files; loading a reference as inputs (or an inputs file
carrying extra arrays) raises.

## Python API

```python
from pdeobs import measurements as M

M.GridSpec(shape, spacing=None, origin=None, units="unspecified", axis_order=("y", "x"), kind="regular_2d")
M.Channel(name, unit="unspecified", description="")
M.RecordTable(record_id, run_id=None, frame_id=None, split=None, time=None)
M.Validity(status="unknown" | "provided", mask=None, note="")
M.MeasurementInputs(values, available, channels, grid, records, domain=None, validity=Validity(), provenance={}, observation={})
M.EvaluationReference(values, channels, grid, records, scoring_support, support_provenance={}, validity=Validity(),
                      reference_type="unspecified", provenance={})

M.predict(predictor, inputs) -> M.MeasurementPrediction          # target-free
M.score(prediction, reference, group_by="run_id", channel_scale=None, validity="restrict", bootstrap=0, seed=0) -> dict
M.run(predictor, inputs, reference=None, **score_options) -> {"prediction": ..., "score": None | dict}

M.ChannelNormaliser(mean, std, source)                             # frozen statistics; .from_mapping / .from_training_fields
M.load_torch_predictor(architecture, checkpoint, *, grid_shape, geometry=None, domain=None, state_key="model",
                       normaliser_key="norm", normaliser=None, device="cpu", batch_size=32,
                       fft="native" | "cufft_compat") -> M.TorchFieldPredictor   # cufft_compat: CPU replay of a GPU-trained FNO
M.register_architecture(name, builder, *, channels, encoding="zero_fill" | "nearest_fill", geometry, description)
M.fit_covariance(training_fields, *, channels, domain, reg, rank=2048, provenance=None) -> M.CovarianceFieldPredictor
M.cells_from_coordinates(points, grid, tolerance=0.25) -> flat cell indices
M.availability(cells_per_record, grid_shape) -> (N, H, W) bool
```

Command line (same implementation):

```
python -m pdeobs.measurements describe <package.npz>
python -m pdeobs.measurements [--plugin MODULE] predict --inputs inputs.npz (--covariance cov.npz | --checkpoint ck.pt
       --architecture NAME [--geometry g.npy] [--domain d.npy]) --out prediction.npz
python -m pdeobs.measurements score --prediction prediction.npz --reference reference.npz --out score.json
       [--group-by run_id] [--channel-scale s1,s2] [--bootstrap 2000]
```

## Minimal generic example

`examples/measurements/generic_toy.py` uses synthetic two-channel fields (a software example, not a real-data
experiment; the synthetic family has 96 degrees of freedom, more than the 80 readings, so the reconstruction is not
exact): the user gives 40 sensor positions as physical coordinates, maps them to cells, fits the covariance
reconstruction on synthetic training fields (ridge chosen on synthetic validation fields), predicts without a reference,
scores with a separate reference grouped by run, shows that a different reference changes the score but not the
prediction, and repeats the prediction and score through the command line.

```python
cells = M.cells_from_coordinates(points_yx, grid)                       # (K, 2) physical coordinates on cell centres
avail = M.availability([cells] * n, grid.shape)
inputs = M.MeasurementInputs(values=np.where(avail[..., None], readings, np.nan), available=avail, channels=["a", "b"],
                             grid=grid, records=M.RecordTable(record_id=ids, run_id=runs, frame_id=frames, split=["test"] * n))
prediction = M.predict(predictor, inputs)                               # no reference anywhere in this call
report = M.score(prediction, M.EvaluationReference(values=fields, channels=["a", "b"], grid=grid,
                                                   records=inputs.records, scoring_support=domain))
```

## Worked integration example: RealPDEBench Cylinder PIV

`pdeobs.measurements.realpdebench` maps the measured branch of RealPDEBench Cylinder (licence CC BY-NC 4.0; not
redistributed by PDE-OBS) onto the contract and reproduces the frozen choices of the completed REV-REAL evaluation:

- records: frames 20, 60, ..., 3980 of each run (100 per run); record id `"<run>/<frame>"`; run id = the source file name
  (the Reynolds number);
- splits: the source's `in_dist` test runs (10) and `out_dist` test runs (10, the source's edge / extreme parameter list);
  validation = every seventh of the 72 `remain` runs in Re order from position 3 (10), training = the other 62;
- channels `u`, `v` (units not stated in the source files), 64 x 128 grid with the source's axes;
- observations: U<K>, C<K> or G<K> locations inside the scoring support V, both components at every location;
- scoring support V and normalisation: frozen artifacts of the study (training statistics only);
- validity: `unknown` (the source has no validity field; it interpolated invalid vectors, also through the cylinder).

```
python -m pdeobs.measurements.realpdebench convert --store <assets/real_piv_v1> --part test_in --view U256 --runs 3093 --out <dir>
python -m pdeobs.measurements --plugin pdeobs.measurements.realpdebench predict --inputs <dir>/inputs.npz \
       --checkpoint <rev_real_v1>/runs/voronoi__MXR2__s1101/last.pt --architecture realpdebench_piv_voronoi \
       --geometry <assets/real_piv_v1>/support.npy --domain <assets/real_piv_v1>/support.npy --out <dir>/prediction.npz
python -m pdeobs.measurements score --prediction <dir>/prediction.npz --reference <dir>/reference.npz --out <dir>/score.json
```

`examples/measurements/realpdebench_piv.py` runs the same chain in Python for one run (one demonstration invocation on
one physical run; not the full evaluation) and, with `--compare`, compares each record with the study's stored scores.
`reproduce/measurements/realpdebench_replay.py` replays the complete multi-run evaluation (all runs, populations, views
and models of the study) through the interface and compares every record and every aggregate with the stored results.

## Supplying an evaluation reference

Build an `EvaluationReference` with the same record ids (any order; scoring aligns by id and refuses missing or extra
records), the same channels and grid, and a **declared scoring support** fixed independently of the test references
(for example from training statistics), described in `support_provenance`. Scores:

- `hidden`: support minus the locations available to the predictor (the primary score);
- `support`: the whole support;
- `all`: every cell, only when the prediction is defined everywhere and the reference is finite everywhere;
- optional per-channel NRMSE on `hidden` with fixed scales (`channel_scale`, e.g. the training standard deviation).

Aggregation: the mean over the records of each run, then the unweighted mean over runs (`mean_of_group_means`); record
means are reported too. A record with a non-finite or undefined prediction on a scored region is a failure: it is listed
in `failures`, counted in `failed_records` and shown as `None` per record; group means are taken over the finite records
of the group (the REV-REAL convention), so a mean is only complete when `failed_records` is 0, and any non-zero count
must be reported with it. Finite poor predictions are ordinary values (never clipped or dropped). `bootstrap=B` adds a
percentile interval that resamples physical runs (not seeds, not time blocks).

## Validity, preprocessing and support are recorded, not inferred

- The availability mask says which values a predictor receives; it is not a validity mask.
- Source validity is `provided` (with the source's mask; `validity="restrict"` scores only cells marked valid) or
  `unknown` (no mask is created, and values are not described as individually verified measurements). Reports state
  which applied.
- Preprocessing and normalisation provenance travel in `provenance` (inputs) and in the predictor description
  (`normaliser.source`, checkpoint path and SHA-256). Normalisation statistics are never refitted on prediction inputs.
- The scoring support and its construction travel in `support_provenance` and appear in every score report.

## Using existing models, or fitting / training one

- A trained field model works if its channels, grid and domain match: register its builder with `register_architecture`
  (channels, input encoding, meaning of its geometry channel) and load it with `load_torch_predictor`; its checkpoint must
  carry the frozen training normaliser (or pass it explicitly). Incompatible combinations raise `IncompatibleInputs`
  naming what is missing.
- A classical reconstruction can be fitted on your training fields with `fit_covariance`; choose `reg` on validation data
  (`CovarianceReconstructor.select_reg`), never on test data. It solves one linear system per record (of size min(K, r)
  for K observed scalars and rank r). Records are independent: for large evaluations split them into chunks and run the
  chunks in separate processes with single-threaded BLAS, as `reproduce/measurements/realpdebench_replay.py
  --classical-procs N` does; one process with many BLAS threads is slow for systems of this size.
- To train a network for a new dataset, use the existing PDE-OBS training workflows (`pdeobs.api.train`, the revision
  training code); the measurement interface then serves the trained model on measured inputs.
