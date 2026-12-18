# Release notes

## 0.1.0

[English guide](README.md) · [中文指南](README.zh-CN.md)

ReSeam is distributed as one Agent Skill. Download `reseam-v0.1.0.zip` and check it against `SHA256SUMS.txt`. The package includes the original Relay robot, a source runtime, a tool catalog and workflow templates.

- Inspect UVs, preview seams, unwrap selected parts, check repeated surfaces and pack the atlas.
- Bake textures and compare the exported GLB with the input. The bundled demo verifies BaseColor at mip levels 0, 1 and 2. It does not test full PBR, a GPU renderer or artist approval.
- Install into a Codex or Claude Code skill directory. Use the local workbench and JSON CLI from a complete checkout.
- Supply optional tools separately. Review [third-party terms](THIRD_PARTY.md) before enabling external solvers or models.

首次安装请选择 `reseam-v0.1.0.zip`。让助手先跑随包的 Relay 示例，核对整理前后的模型和 UV，再让它处理你的模型。首次使用需要 uv 和 Python 依赖。龙的封面画面只作展示，示例包中没有龙模型。
