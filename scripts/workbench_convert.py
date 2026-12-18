"""Run inside the configured Blender to create a separate static GLB input."""

import sys
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]


def main() -> None:
    source, output = map(Path, sys.argv[sys.argv.index("--") + 1:])
    imports = {
        ".gltf": ("import_scene", "gltf"),
        ".glb": ("import_scene", "gltf"),
        ".fbx": ("import_scene", "fbx"),
        ".obj": ("wm", "obj_import"),
        ".ply": ("wm", "ply_import"),
        ".stl": ("wm", "stl_import"),
        ".usd": ("wm", "usd_import"),
        ".usda": ("wm", "usd_import"),
        ".usdc": ("wm", "usd_import"),
        ".usdz": ("wm", "usd_import"),
        ".abc": ("wm", "alembic_import"),
        ".dae": ("wm", "collada_import"),
    }
    extension = source.suffix.lower()
    if extension == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if extension not in imports:
            raise ValueError(f"No configured Blender importer for {extension}")
        category, name = imports[extension]
        operator = getattr(getattr(bpy.ops, category), name)
        if "FINISHED" not in operator(filepath=str(source)):
            raise ValueError(f"Blender import failed for {source.name}")
    if not any(obj.type == "MESH" for obj in bpy.context.scene.objects):
        raise ValueError("The imported scene has no mesh")
    result = bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB",
                                       export_animations=False, export_cameras=False, export_lights=False)
    if "FINISHED" not in result:
        raise ValueError("GLB conversion failed")


if __name__ == "__main__":
    main()
