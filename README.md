# ReSeam

[中文](README.zh-CN.md) · **[Download the Agent Skill](https://github.com/hamsterjiang23/ReSeam-Skill/releases/download/v0.1.0/reseam-v0.1.0.zip)** · [Checksums](https://github.com/hamsterjiang23/ReSeam-Skill/releases/download/v0.1.0/SHA256SUMS.txt) · [Setup guide](skills/reseam/references/setup.md)

Ask your AI assistant to **fix stretched UVs, reuse matching parts and rebake a texture**. Compare the result with the original model before you keep it.

![A textured blue dragon with before and after head distortion maps and UV layouts](docs/images/dragon.png)

*Same dragon, same geometry. A local Foil unwrap reduced stretching around the head. Warmer colors show higher distortion. The number of islands stayed the same. The dragon is shown with permission and is not included.*

## Try it with your assistant

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Download **`reseam-v0.1.0.zip`** from [Releases](https://github.com/hamsterjiang23/ReSeam-Skill/releases/tag/v0.1.0). GitHub's automatic source archive has no embedded runtime.

Extract the ZIP and open a terminal **inside the `reseam` folder** next to `SKILL.md`. Choose your assistant and run one command.

**[Codex](https://learn.chatgpt.com/docs/build-skills)**

```sh
uv run --no-project --python 3.11 python -B install.py codex
```

**[Claude Code](https://code.claude.com/docs/en/skills)**

```sh
uv run --no-project --python 3.11 python -B install.py claude
```

Open a new chat. Start with `$reseam` in Codex or `/reseam` in Claude Code, then paste this request.

> Run the included Relay demo in a new folder. Compare the model and UVs before and after. Show me the exported GLB and tell me which checks passed.

Your assistant needs local file and command access. First use may download Python and locked packages. The example runs on CPU without Blender or a model checkpoint. If you prefer a project install, append `--project "path/to/project"`. For another compatible host, copy the extracted `reseam` folder to its skills directory.

![Relay robot and its original and repacked UV layouts](docs/images/relay.png)

Relay is an [original sample](skills/reseam/examples/relay.glb). The [demo](src/reseam/demo.py) lets paired panels share texture space, adjusts detail density and repacks the atlas. Separate UV islands can use the same tile. Coverage reflects **all** of these edits. Check `summary.json`, `steps/before`, `steps/after` and `steps/export/asset.glb` in the output folder.

## Bring a model

Start with a copy of a textured GLB. Keep external textures and material files beside the model. Tell your assistant which details must stay unique.

> Organize the UVs on `robot.glb`. Keep the geometry, lettering and one-sided scratches. Try sharing matching panels. Show the checker and texture from the same views before and after. Save the new model separately and flag anything you could not verify.

- **Inspect** seams, UV overlap, stretch and texture density. Repair selected parts and keep a fallback.
- **Rebuild** the atlas. Share compatible surfaces only after checking correspondence. Rebake after every layout change.
- **Review** the exported asset. A BaseColor check only covers color at the reported levels of detail. Verify normals, other channels and your target renderer separately.

Geometry and baking run locally. Your assistant may send prompts, file contents or previews to its provider. Review its privacy and billing settings before using private assets.

## More ways to use ReSeam

- [Setup and optional backends](skills/reseam/references/setup.md) · [Tools and workflows](skills/reseam/references/workflows.md) · [Production checks](skills/reseam/references/production.md)
- [Local workbench, CLI and development](docs/development.md) · [Release notes](CHANGELOG.md)

ReSeam's own code and Relay are available under the [MIT license](LICENSE). Check [third-party terms](THIRD_PARTY.md) before enabling optional tools. Some components restrict commercial use.
