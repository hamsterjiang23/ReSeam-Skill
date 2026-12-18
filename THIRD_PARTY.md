# Third-party software and example media

The MIT grant in [LICENSE](LICENSE) covers ReSeam's own code and the original Relay example. It does not relicense third-party programs, model weights or artwork. The dragon comparison is published for viewing. Its model, source textures and scene files are excluded.

## Included

- [Foil core](https://github.com/codepawl/foil/tree/0ab1d816331d7870a829746404ef6e0852ccd86e/crates/foil-core) is Copyright © 2026 CodePawl under [MIT](native/foil-core/LICENSE). The source modules are retained. The standalone Cargo manifest omits upstream benchmark dependencies. The ReSeam adapter and regional selection logic are separate in `native/foil_adapter`.
- [OptCuts](https://github.com/liminchen/OptCuts/tree/cd2302671af7954f263b0ea93d8419aa943d54be) is an optional external solver. Its [license notice](licenses/OptCuts.txt) is retained. The program and its dependencies are not bundled.

## Installed by the user or during setup

- Python dependencies, including [xatlas-python](https://github.com/mworchel/xatlas-python) and [xatlas](https://github.com/jpcy/xatlas), are listed in `pyproject.toml` and `uv.lock`. The optional local workbench uses [model-viewer](https://github.com/google/model-viewer) through its pnpm lockfile. No Python environment or Node dependency tree is shipped.
- [Blender](https://www.blender.org/about/license/) runs as an external application. Optional portable downloads are verified against [Blender's release checksums](https://download.blender.org/release/Blender4.5/blender-4.5.11.sha256). [MikkTSpace](https://github.com/mmikk/MikkTSpace) is fetched only when requested. Its source hashes are pinned in the build script.
- [PartUV](https://github.com/EricWang12/PartUV/tree/46bad07092a9396f00d7e04ea90369ded7de3d18) and its [PartField component](https://github.com/EricWang12/PartUV/blob/46bad07092a9396f00d7e04ea90369ded7de3d18/LICENSE) have different terms. The NVIDIA license for the included upstream PartField code restricts it to noncommercial use. Check the license for any weights separately. Neither is installed by default.
- [FlattenAnything](https://github.com/keeganhk/FlattenAnything/tree/215680a42ec3d384533c2abb3a61efb51a16883d) has no license file in the referenced snapshot. This project provides an adapter only. Obtain permission for your use before providing code or binaries.
- Optional AI clients are separate services. Their own terms, accounts and costs apply.

No third-party inference code, checkpoints, trained models or prebuilt native libraries are included in the Skill ZIP.
