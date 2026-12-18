# Running ReSeam from source

For the assistant-first experience, follow the [installation instructions](../README.md#try-it-with-your-assistant). This page is for a complete source checkout. Scripts for external applications and the browser workbench live alongside the Python package.

## Run locally

From the root, with [uv](https://docs.astral.sh/uv/getting-started/installation/) available, run the following commands.

```sh
uv sync --locked --python 3.11 --all-extras
uv run --no-sync reseam doctor
uv run --no-sync reseam tools list
uv run --no-sync reseam tools describe asset.import
```

To run the [example](../skills/reseam/examples/relay.glb) without an AI client, choose a new output directory.

```sh
uv run --no-sync python -m reseam.demo --model skills/reseam/examples/relay.glb --output output/relay
```

Read `output/relay/summary.json`. Compare the matching cameras and UV views under `steps/before` and `steps/after`. Open `steps/export/asset.glb` to check the baked texture. The sample's panel selection and texture density are specific to Relay.

## Use a custom asset

For a first look, run the Skill launcher against a local file. Replace the placeholder and keep the output directory new.

```sh
uv run --no-sync python skills/reseam/scripts/reseam_run.py diagnose --model "path/to/model.glb" --output output/inspect
```

The JSON response includes the snapshot directory, state hash, UV inspection and views. Preserve the original. Each tool writes an independent result. Use `tools describe` before preparing a UTF-8 request, include absolute paths in it and bind every edit to the returned snapshot and state hash.

```sh
uv run --no-sync reseam tools describe uv.inspect
uv run --no-sync reseam tools run uv.inspect --request request.json --output output/check
uv run --no-sync reseam uv-preview --snapshot "path/to/snapshot" --state-hash "hash" --output output/preview
```

The last command exports geometry and UVs only. Use `material.target`, `material.bake`, `quality.validate` and `asset.export` for a textured delivery. Check the status and declared scope in each receipt. A diagnostic export can still fail validation. Read the [review checklist](../skills/reseam/references/production.md) before delivery.

The [workflow templates](../skills/reseam/references/workflows.md) cover `rebuild`, `preview`, `collect` and `report`. For example, fill in a copy of the rebuild template, then run `uv run --no-sync reseam workflow rebuild --request rebuild.json --output output/rebuild`. Never enter a visual review for views you haven't seen.

## Local workbench

Use a current Node.js installation, pnpm and a signed-in Codex CLI. The interface is in Chinese. From the checkout run the following commands.

```sh
pnpm --dir src/reseam/workbench_ui install --frozen-lockfile --ignore-scripts
uv run --no-sync reseam workbench
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). Select a model and its textures together. Check the main file and describe what to protect. Choosing **开始整理** starts an actual Codex task using your account. The local queue continues after closing the tab while the server stays running. Reopen the page to inspect revisions, download results or give more instructions. Use `--data` to select a private storage folder. The default is `~/.local/share/reseam/workbench`. The workbench creates a scoped MCP bridge for the job. Keep the server on loopback.

The assistant may send job details and previews to its provider. Keep private inputs, credentials, logs, generated models and runtime settings out of Git. Only use assets you have permission to process.

## Optional tools

Use the [setup guide](../skills/reseam/references/setup.md) and [notices](../THIRD_PARTY.md). For a checkout, copy only the needed settings from [runtime.example.json](../configs/runtime.example.json) to `configs/runtime.local.json`. Set `RESEAM_RUNTIME_CONFIG` to the absolute file path to share those settings with the Skill launcher. Use a trusted executable and verify any downloaded weights.

- xatlas is a Python dependency. Blender supplies additional unwrap and packing methods, format conversion and projection.
- Foil can initialize a model, suggest seam paths or unwrap selected faces. The region controls where to operate. Correspondence and texture checks still govern sharing.
- OptCuts uses an external Linux binary. On Windows configure a WSL distribution and a drive-mounted binary.
- PartUV, PartField and FlattenAnything use separate environments and are opt-in. Their dependencies and weights are excluded from the package.

## Test and build

For the complete suite, build the hash-checked MikkTSpace dependency with GCC. When available, point `RESEAM_BLENDER` to a Blender 4.5 executable for the optional integration tests. The suite uses generated geometry.

```sh
uv run --no-sync python scripts/build_mikktspace.py
uv run --no-sync ruff check .
uv run --no-sync basedpyright src scripts skills/reseam tests
uv run --no-sync pytest -q -ra
uv run --no-sync python scripts/package_skill.py --output dist
```

`dist` contains the Skill ZIP, `SHA256SUMS.txt` and `release-manifest.json`. The build uses a file allowlist, a locked source archive and a catalog computed from the active tool registry. Different bytes never replace an existing release file. Use a fresh directory when rebuilding a changed package. Verify the checksum of the downloaded ZIP before installation with `Get-FileHash .\reseam-v0.1.0.zip -Algorithm SHA256` in PowerShell or `sha256sum -c SHA256SUMS.txt` on Linux.

To upgrade, move any old `reseam` folder outside the client's skills directory and then install the new version. Keep any customizations in your backup. To uninstall, remove the installed folder from `.agents/skills` or `.claude/skills`. Cache data and previous workbench jobs are separate from the installation.
