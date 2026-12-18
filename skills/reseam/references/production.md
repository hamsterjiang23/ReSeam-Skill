# From inspection to export

## Freeze the input

Keep one working folder per asset and one new output directory per tool. Record the source and any external textures. Read `diagnosis_summary.json` or the direct import result, then inspect the actual images. For `diagnose`, set `--resolution`, `--gap-pixels` and `--border-pixels` to the delivery atlas. Specify the same profile explicitly in subsequent UV operations.

A minimal inspection request looks like this. Replace every example path, identity and number with the actual values for the asset.

```json
{
  "snapshot": "/path/to/snapshot.json",
  "state_hash": "state_hash from the previous result",
  "profile": {"resolution": 1024, "gap_pixels": 16, "border_pixels": 8}
}
```

For a separate color image, set `basecolor_texture` and the correct `uv_channel` during import. For explicit FBX material maps, check `pbr_textures`, `pbr_factors` and `normal_convention`. Preserve additional UV channels. Determine which channel the material actually reads. If the model has several named objects, inspect the original placement before deciding whether to use `asset.prepare_parts`.

## Repair only what needs work

- Good starting UVs. Keep them. Examine `view.render` in checker, charts, basecolor, distortion and wireframe modes. Look at logos, silhouettes, thin pieces, folds and junctions. Confirm whether the issue is UV, geometry or texture sampling.
- Hard surfaces. Inspect `mesh.hard_edges` and normal evidence. Separate imported sharp edges from geometric creases, generated triangulation diagonals and texture cues. Keep long panels continuous where possible. Cut along a feature before accepting obvious stretch.
- Topology. Use `mesh.index`, `mesh.query` and `seam.select` to identify original edges. Preview cuts with `seam.preview` or `seam.inspect_cut_topology`. Apply a hash-bound plan through `seam.submit_plan` and `seam.apply` where appropriate. Do not infer adjacency by position. Flag non-manifold inputs and obtain permission before changing topology.
- Repeated components. Start with `reuse.find_candidates` and visual inspection. Restrict both sides to original faces. Use `reuse.check_pair` in exact, similarity or paired-domain mode. A successful check returns a proposal tied to the current state. Apply it with `reuse.apply` and that same parent. Recheck later proposals against the new state. Leave an ambiguous pair independent.
- Local cuts. Name and protect regions with `region.define` or `artist.protect`. Rebuild complete neighboring charts. Internal slits can reduce stretch without changing the connected island count. Use `artist.checkpoint` before trying alternatives. Inspect the global result for new fragments.

## Bake, inspect and deliver

1. Use `uv.pack` then `uv.inspect`. Repack shared tiles as a unit. Set pixel separation to accommodate padding on both neighbors. Resolve unlicensed overlaps before relying on reuse metrics.
2. Freeze a color target with `material.target` and `policy=source_original`. For intentional symmetrization use only approved groups, protect unique features and review the current target again. With the target path, `view.render` in basecolor mode emits original, target and difference views. Inspect them before baking.
3. For color-only delivery call `material.bake` with `mode=basecolor_reuse`, the target, actual resolution and padding. Pass its `bake` path to `quality.validate` with matching geometry settings, render size and explicit mip levels. Compare the actual baked texture on the model against the source at matching camera angles. Generated mip levels and verified levels are separate.
4. For PBR, run `material.preflight` first. Verify the source, face-corner normals, tangent sign on mirrored parts and the normal map convention. Use `mode=pbr_reuse` on target and bake when applicable. Use `same_surface_face_corner` only with verified ordered corners. Check finite rays for projection misses on distinct source meshes. Inspect actual BaseColor, normal-lit and packed channels independently. Keep the validation scope in the final response.
5. Export an accepted result with `asset.export` using the exact snapshot, bake and validation. Keep rejected exports explicitly diagnostic. For a visual decision use `artist.compare`, inspect the actual views, record the real reviewer and observations via `artist.review`, then use `artist.export` only for a bound keep decision. A visual keep cannot change a numeric rejection.
6. For UV-only work use `uv-preview --snapshot "<snapshot.json>" --state-hash "<actual hash>" --output "<new folder>"`. This writes a neutral GLB preview. It does not preserve the source material, rig or animation. Keep the original asset for production transfer.

Report the final model, texture folder, comparison and any limitations. Show island count and distinct tiles separately. Report shared surface only when metrics are verified. Compare actual texture bytes before claiming storage savings.
