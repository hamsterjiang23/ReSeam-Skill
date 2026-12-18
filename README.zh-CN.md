# ReSeam

[English](README.md) · **[下载 Agent Skill](https://github.com/hamsterjiang23/ReSeam-Skill/releases/download/v0.1.0/reseam-v0.1.0.zip)** · [校验文件](https://github.com/hamsterjiang23/ReSeam-Skill/releases/download/v0.1.0/SHA256SUMS.txt) · [安装说明](skills/reseam/references/setup.md)

**让 AI 生成的 3D 模型也有整齐、易编辑的 UV。** 装上 ReSeam Skill，你的 AI 助手就能按部件整理散落的 UV 碎片，重新展开、排布并烘焙贴图。

![Tripo 蓝龙原有 121 个 UV 岛，ReSeam 按部件整理后得到 18 个。金色是头部，蓝色是躯干和尾巴，紫色是腿，绿色是翅膀。](docs/images/dragon.png)

**看金色的龙头。** 在 Tripo 原始模型里，龙头的面分散在 59 个 UV 岛上。整理后，整个龙头连成 1 个岛，身体和尾巴连成另一个岛，两条腿各自展开。

这个案例还清理了孤立小面，并镜像了部分翅膀。左右翼的对应区域共用贴图空间，最终 18 个 UV 岛占用 11 个独立图块。蓝龙仅作授权展示，安装包里有可直接试用的原创小机器人。

## 用自己的助手试一次

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。到[下载页](https://github.com/hamsterjiang23/ReSeam-Skill/releases/tag/v0.1.0)选择 **`reseam-v0.1.0.zip`**。GitHub 自动生成的 Source code 压缩包缺少内嵌运行包。

解压后，进入能看到 `SKILL.md` 的 **`reseam` 文件夹**，在这里打开终端。根据你用的助手选一条命令运行。

**[Codex](https://learn.chatgpt.com/docs/build-skills)**

```sh
uv run --no-project --python 3.11 python -B install.py codex
```

**[Claude Code](https://code.claude.com/docs/en/skills)**

```sh
uv run --no-project --python 3.11 python -B install.py claude
```

新开对话。Codex 输入 `$reseam`，Claude Code 输入 `/reseam`，然后接上这句话。

> 跑一下自带的 Relay 小机器人，把结果存进新目录。给我看模型和 UV 的前后对比、导出的 GLB，以及哪些检查通过了。

助手需能读写本地文件、运行命令。首次使用可能联网下载 Python 和锁定版本的依赖。小样只用 CPU，无需 Blender 或模型权重。只装到单个项目时，在安装命令末尾加 `--project "项目目录"`。其他支持 Agent Skills 的客户端可将解压出的整个 `reseam` 目录复制到对应的技能目录。

![Relay 机器人整理前后的上色模型和 UV 排布](docs/images/relay.png)

[原创小样 Relay](skills/reseam/examples/relay.glb) 的[示例流程](src/reseam/demo.py)让成对面板共享贴图空间，单独调整细节密度，再重新排布。多个连通岛可以共用一块纹理。图中的覆盖率变化包含上述操作的共同影响。结果目录下可以直接查看 `summary.json`、`steps/before`、`steps/after` 和 `steps/export/asset.glb`。

## 换成你的模型

建议先用带贴图的 GLB 副本。外置贴图和材质文件放在模型旁边，告诉助手哪些细节必须单独保留。

> 帮我整理 AI 生成的 `creature.glb`。先给我看原始 UV，再按头部、躯干、腿和翅膀整理碎片。尽量让脸连成一块，保留眼睛和单侧花纹。保持几何不变，调整后重新烘焙贴图，用同一视角对照前后效果。另存新模型并列出没能验证的部分。

- **先看问题**。检查接缝、重叠、拉伸和纹素密度。只修需要调整的部位，保留上一步的结果。
- **再整理贴图**。核对表面对应后决定哪些区域能共用。每次改动 UV 布局都要重新烘焙。
- **最后看成品**。BaseColor 验收只覆盖报告列出的颜色和细节层级。法线、其他材质通道和目标引擎里的表现要分别检查。

几何处理和烘焙在本机执行。助手可能将提示词、文件内容或预览图发给服务商。处理私有资产前，请先确认客户端的隐私与计费设置。

## 更多用法

- [环境和可选后端](skills/reseam/references/setup.md) · [工具与工作流](skills/reseam/references/workflows.md) · [制作检查清单](skills/reseam/references/production.md)
- [本地工作台、命令行与开发说明](docs/development.md) · [版本说明](CHANGELOG.md)

ReSeam 自有代码与 Relay 小样使用 [MIT 许可](LICENSE)。使用可选组件前请阅读[第三方声明](THIRD_PARTY.md)，部分组件有商业使用限制。
