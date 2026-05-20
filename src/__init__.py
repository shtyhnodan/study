from pathlib import Path

from src.models.registry import MODELS

ROOT_DIR = str(Path(__file__).parent.parent)
MODELS.discover(start_path=Path(ROOT_DIR) / "src" / "models", package_name="src.models")
