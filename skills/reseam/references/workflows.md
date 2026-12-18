# Named parts and repeatable workflows

The launcher accepts `workflow NAME --request "<absolute JSON>" --output "<new directory>"`. Read `result.json` and follow its actual paths. All templates contain placeholders. Make a working copy and fill in real IDs, absolute paths, hashes and observations. Do not execute the untouched templates.

## Rebuild selected parts

Start with `asset.prepare_parts`. Define the source placement, cover every intended original face and protect details that must remain independent. Inspect named regions and confirm the part map. Use [rebuild.json](templates/rebuild.json) with the returned snapshot, state hash and real part IDs. The operation stages local UVs without final packing.

A part selects the editable faces. The unwrap backend chooses a layout inside them.

- Select `harmonic` for a suitable open disk, or use an installed Blender solver. On an open surface with a verified perimeter, `seam_edges: []` requests a fresh internal seam layout. Do not remove every opening from a closed shell.
- For Foil use `backend: "foil"` and `initial_uv: "geometry"`. The default strategy may subdivide the selection. Try `foil_strategy: "part_disk"` to start directly with disk cuts. It can still produce more than one chart. Regional Foil preserves original vertex identities. `foil_protected_sets` is a list of disjoint face-ID sets for small interior features. Explicit cuts take priority.
- To transfer Foil's actual cut edges into another solver use `"foil_guide":{"mode":"actual"}`. To guide extra openings use `"foil_guide":{"mode":"paths","cost":"foil","count":1}`. Set count from the selected surface. Compare with `"cost":"length"` if needed. Inspect the resulting seams from relevant views. Do not combine guidance with manual cuts, automatic openings or protection sets.
- Verify topology before OptCuts. If tiny closed parts pose a risk, isolate the relevant region or choose a different solver. Do not remove a component without permission.

## Prepare and inspect a preview

Use [preview-prepare.json](templates/preview-prepare.json). It packs, inspects, freezes a BaseColor target and renders evidence. Use `packing_backend: "rectangles"` without Blender. Check the original, target and difference for each camera in `preparation.json`. Inspect contact areas, eyes, text and small tips at close range.

Only after inspection, use [preview-bake.json](templates/preview-bake.json). The camera names must match the complete prepared camera set. Record the actual reviewer and observations. If a view is missing or a target has changed, stop and prepare again. This workflow uses the visual policy. Run numeric validation separately when needed.

## Collect or report

Use `artist.compare`, `artist.review` and `artist.export` for a genuine whole-model keep decision. Use [collect.json](templates/collect.json) to bind the same snapshot, named parts file, bake, visual review, export manifest and model. Changing any of them calls for a new review.

Use [report.json](templates/report.json) to compare actual images, states and evidence. Include failures. Bind every bake to its own snapshot. Keep variants with changed topology separate. Rendering missing views requires the reports dependencies and the declared sources.
