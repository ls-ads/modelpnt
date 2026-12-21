# modelpnt output evaluation

BATCH-051. Use the same reporting protocol across recipes. A timing comparison
can qualify a component. Changing a default requires independent output checks
and measurements of the complete job with the candidate actually selected.

## Check a mesh offline

Run from the modelpnt checkout with Python 3.12 (tested with 3.12.10). Install the optional
packages from `tools/eval3d/requirements.txt` in a local virtual environment.

~~~sh
python -m pip install -r tools/eval3d/requirements.txt
python -B tools/trellis_accel/fixtures.py target/reference
python -B tools/eval3d/evaluate.py target/reference/table.ply --reference target/reference/table.ply
python -B tools/eval3d/evaluate.py candidate.glb --reference target/reference/table.ply
~~~

Any generator can supply a trusted local **static triangle mesh** in GLB, STL,
OBJ or PLY. Omit the reference for topology checks alone. Bake a pose and
apply transforms before exporting. For XYZ or PLY point clouds, use
`--points --reference reference.ply` with a mesh or cloud. This produces
`modelpnt.points.v1` with surface distances and F@2% only. Each point set
uses up to 16,384 points sampled without replacement. Density affects
the scores. A Gaussian center cloud does not represent splat appearance.
Convert a radiance field to a surface or common rendered views for other
tests and record the conversion separately. Motion,
animation, rig quality, collision safety, image likeness, texture accuracy
and self-intersections are outside this mesh test. Do not run on untrusted files.

### Reading modelpnt.mesh.v1

* SHA-256 binds the report to each input. The original longest bounding-box
  side is recorded in file units. The evaluation centers each bounding box
  and independently sets its longest side to one. Absolute scale and position
  errors require separate checks in application units.
* Topology uses exact coordinate welding across seams. The report counts
  collapsed or near-zero faces, duplicate triangles, connected components,
  boundary edges, edges shared by more than two faces and pairs with conflicting
  winding. Edge counts and Euler characteristic use unique, nondegenerate
  triangles. A change in Euler characteristic can flag a lost hole. An open
  surface can be intentional. Only compare like assets.
* For GLB, inspect UV presence, coordinates outside the unit square, collapsed
  UV triangles and decoded base color dimensions per geometry. Tiling outside
  [0,1] can be intentional. A valid atlas does not establish visual likeness.
* Sample 16,384 area-weighted surface points per mesh using seed 42. For
  unknown axis conventions, choose the lowest symmetric sample distance on
  the first 1,024 points over 24 proper axis rotations. No reflection or
  arbitrary registration. Use `--fixed-axes` when orientation matters.
* Compute the two nearest-neighbor distances and report their combined
  mean and 95th percentile. Precision is the candidate fraction within
  0.02 of the reference surface sample. Recall reverses that direction.
  F@2% is their harmonic mean. Surface sampling has a noise floor.
* Orthographically rasterize the XY, XZ and YZ silhouettes at 256 pixels
  and average the three intersection-over-union ratios. Internal defects
  can be invisible in every silhouette. Read scores alongside edge counts,
  reference views and actual renders. No universal pass threshold is implied.

## Benchmark protocol for recipe authors

1. Pin the source, model weights, runtime versions, hardware, inputs and
   parameters. Select a representative corpus with permitted publication
   rights and a quality measure appropriate to the output. Keep raw outputs
   private unless explicitly cleared.
2. Plan the session with modelpnt. Record hourly quote, cap, cold start,
   transfer, installation and load separately. Prove the runtime actually
   selected, including precision. Explicitly record unsupported, failed,
   or fallback paths. Never attribute fallback output to an accelerator.
3. Use a warm-up outside the scored set. Compare PyTorch, ONNX Runtime and
   TensorRT where available. For other models, identify the native reference
   and every applicable compiled backend. Preserve seed and input hashes,
   rotate execution order and repeat the reference. Log per-output sample,
   export and end-to-end timings. Include units, aggregation and sample size.
4. Distinguish parity of an intermediate tensor from quality measured on the
   final output. For 3D meshes use this evaluator with known reference geometry
   and a same-input baseline repeat. For other output types provide a suitable
   task metric, its implementation and known limitations. Never convert a
   missing quality measurement to a passing score.
5. Run the [queue and tensor batch sweep](../throughput/README.md) on
   each actual runtime. Record unsupported modes. Screen every output
   against repeated serial controls before ranking passing configurations.
6. Publish reviewed aggregate measurements with hardware, precision, version,
   sample count, method and a reproducible command. Exclude private paths,
   provider identifiers and credentials. Stop the session and verify deletion.
   Keep candidates disabled until speed, quality and usage rights are reviewed.

See the [TRELLIS implementation](../trellis_accel/README.md) for a complete
example. Other models need their own runtime adapters and test inputs.

## Compare another generator

Run `python -B -m tools.eval3d.series experiment.json`. Place the local
files under the manifest folder. Each entry supplies elapsed seconds for
the same timed interval, the actual backend from its runtime receipt,
an input file and static output and reference meshes. The example shows
the minimum structure for a case. Replace the sample times with your own.
Use distinct exports for both native runs. A repeated seed can still
produce a different mesh.

~~~json
{
  "model": "example", "revision": "1", "hardware": "gpu", "baseline": "native",
  "runs": [
    {"case":"ring","backend":"native","actual_backend":"native","seconds":12,"input":"ring.png","reference":"ring.ply","output":"a.glb"},
    {"case":"ring","backend":"native","actual_backend":"native","seconds":13,"input":"ring.png","reference":"ring.ply","output":"b.glb"},
    {"case":"ring","backend":"onnx","actual_backend":"onnx","seconds":11,"input":"ring.png","reference":"ring.ply","output":"c.glb"}
  ]
}
~~~

The tool rejects mismatched declared backends, changed input/reference
hashes and unbalanced cases. It trusts the supplied timing and runtime
labels. A model adapter should verify these against the original logs.
It does not execute the generator or grant permission to publish its work.
