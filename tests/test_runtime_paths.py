"""Optional integration checks use the same tool discovery as the product."""

from pathlib import Path

from reseam.runtime import resolve_blender

try:
    DEFAULT_BLENDER = resolve_blender(Path(__file__).resolve().parents[1])
except FileNotFoundError:
    DEFAULT_BLENDER = Path("blender-not-installed")
