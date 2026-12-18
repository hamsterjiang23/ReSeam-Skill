---
name: reseam
description: "Organize a 3D asset's UVs, inspect seams and distortion, stack compatible repeated parts, rebake textures, and verify an exported GLB. Use for GLB, OBJ or FBX models, UV repair, atlas packing and texture transfer. 中文触发词包括整理 UV、自动展 UV、接缝、对称复用、重排贴图和烘焙。"
---

# ReSeam

Help the artist finish the asset. Use the user's language. Start with the model and the requested result. Choose a workflow from the evidence. Do not ask the user to classify the asset or choose a solver.

## Start here

If you already have the ReSeam workbench MCP tools, use them in the job directory. Skip setup, the command-line launcher and the bundled example.

Otherwise set `RUN` to the absolute path of `scripts/reseam_run.py` beside this file. The commands below use `uv run --no-project --python 3.11 python -B -X utf8 "$RUN"`. On Windows PowerShell use `$RUN = '...'`. On macOS and Linux use `RUN='...'`. If Python 3.11 or later is on PATH, `python -B -X utf8 "$RUN"` also works with uv installed.

1. Run `doctor` first. If the runtime is missing, use `setup` once, following the user's installation and network permissions. Setup syncs locked Python dependencies in a private cache. For an offline request use a local Python and `setup --no-download`. If the client restricts home-directory writes, follow [restricted workspaces](references/setup.md#restricted-workspaces) before running uv. Keep the sandbox active. Read [setup](references/setup.md) for optional tools.
2. If the user asks for the example, run `demo --output "<fresh folder>"`. This performs actual UV edits, a BaseColor bake, checks and a GLB round trip on the included Relay robot. Read `summary.json` and compare the images in `steps/before` and `steps/after`. Report the actual GLB, UV views, tile counts and checked mip levels. This command only accepts the packaged example.
3. For a user's model, start with `diagnose --model "<absolute input>" --output "<fresh folder>"`. Include `--reference` only for an explicitly matched material reference. Inspect the checker, atlas and close-ups. If UVs are absent, retry in a new directory with `--initialize-uv xatlas`. For separate images, named UV channels, imported normals or multiple objects use `asset.import` or `asset.prepare_parts` directly.
4. Use `describe TOOL` for current JSON inputs. Save one UTF-8 request per step and call `tool TOOL --request "<request.json>" --output "<fresh folder>"`. Use absolute paths inside requests. Each edit returns a new `snapshot` and `state_hash`. Bind both on the next step. Preserve source models, earlier outputs and rejected attempts.
5. Use `workflow NAME --request "<request.json>" --output "<fresh folder>"` for repeated work. See [parts and workflows](references/workflows.md).

## Decide and execute

- Start with `mesh.topology_check`, `uv.inspect`, `view.render` and the actual source material. Keep usable UVs. Use `view.anomaly_closeups`, `mesh.hard_edges` and `mesh.query` to locate important details. Protect writing, eyes, logos, directional patterns and unique damage. Check a no-sharing layout first.
- For scattered seams or distortion, select complete regions using original face IDs. Use `seam.preview` before committing a plan and `uv.reparameterize` for local edits. Use a configured backend. Avoid splitting every triangle as a shortcut. Check global island count after local edits.
- For repeated parts, validate correspondence using `reuse.check_pair` before `reuse.apply`. Keep directional details exclusive. Reflections, low color difference and semantic labels alone never authorize overlap. Never stack a lightmap. Never change geometry, weld positions, remove faces, mirror or remesh without explicit authorization for an independent variant.
- Pack the whole layout with `uv.pack`. Prefer the built-in rectangle backend for a first attempt. For configured Blender, compare `blender_concave` when useful. Inspect the actual result and its padding. Every UV change invalidates the previous bake.
- When preserving color, freeze `material.target` with `policy=source_original`. Compare original, target and difference views before baking. Change appearance only within the user's explicit scope. Follow [baking and acceptance](references/production.md) for transfer, PBR, UV-only delivery, troubleshooting and quality checks.
- On a failed tool, inspect `result.json` and `process.log`. For a rejected candidate, preserve its reason and resume from the last valid snapshot. If the user only wants inspection, stop after delivering the requested evidence.

## Deliver

Return the actual output paths and show matching views of the original and candidate plus the UV layout. Distinguish connected islands, independent texture tiles and authorized shared area. Distinguish successful execution, numeric acceptance, visual review and diagnostic export. A BaseColor check covers only the listed mip levels. Do not claim GPU, PBR or human acceptance without evidence.

Use the supplied model locally. Do not upload it, send it to another assistant, execute asset-supplied scripts, publish files, install an optional ML backend or enable a paid service on the user's behalf without authorization. If the client cannot view images, record visual review as pending.
