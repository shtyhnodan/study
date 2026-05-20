import logging
from glob import glob
from pathlib import Path
from typing import Dict, Union

import yaml

from src import ROOT_DIR


class MLflowArifactPathReplacer:
    def __init__(
        self, artifact_location: str = "artifact_location", artifact_uristr="artifact_uri", artifacts: str = "artifacts"
    ):
        self.artifact_location = artifact_location
        self.artifact_uristr = artifact_uristr
        self.artifacts = artifacts

    def _artifact_uristr_updater(
        self, meta_file: str, meta_data: Dict[str, Union[str, int]]
    ) -> Dict[str, Union[str, int]]:
        if (Path(meta_file) / self.artifacts).exists():
            new_value = f"file://{Path(meta_file).parent}/{self.artifacts}"
            if meta_data[self.artifact_uristr] != new_value:
                result = f"file://{Path(meta_file).parent}/{self.artifacts}"
                meta_data[self.artifact_uristr] = result
        return meta_data

    def _artifact_location_updater(
        self, meta_file: str, meta_data: Dict[str, Union[str, int]]
    ) -> Dict[str, Union[str, int]]:
        if self.artifact_location in meta_data.keys():
            new_value = f"file://{Path(meta_file).parent}"
            if meta_data[self.artifact_location] != new_value:
                meta_data[self.artifact_location] = new_value
        return meta_data

    def _artifact_path_updater(
        self, meta_file: str, meta_data: Dict[str, Union[str, int]]
    ) -> Dict[str, Union[str, int]]:
        if self.artifact_uristr in meta_data.keys():
            meta_data = self._artifact_uristr_updater(meta_file=meta_file, meta_data=meta_data)
        elif self.artifact_location in meta_data.keys():
            meta_data = self._artifact_location_updater(meta_file=meta_file, meta_data=meta_data)
        return meta_data

    @staticmethod
    def _yaml_file_updater(
        meta_file: str, meta_data: Dict[str, Union[str, int]], new_meta_data: Dict[str, Union[str, int]]
    ) -> None:
        if meta_data != new_meta_data:
            with open(meta_file, "w") as file:
                file.write(yaml.dump(meta_data, default_flow_style=False))
            logging.info(f"Updated {meta_file}")
        else:
            logging.info(f"Skipped {meta_file}")

    def run(self):
        """Process meta.yaml files in mlruns directory to ensure file:// prefix.

        Finds mlruns folder in project root and processes meta.yaml files to add
        file:// prefix to artifact_location paths.
        """
        mlruns_path = Path(ROOT_DIR) / "mlruns"
        meta_file = "meta.yaml"
        if mlruns_path.exists() and mlruns_path.is_dir():
            meta_files = list(glob(pathname=f"{str(mlruns_path)}/**/{meta_file}", recursive=True))
            logging.info(f"Found {len(meta_files)} meta.yaml files in mlruns root")
            for meta_file in meta_files:
                try:
                    with open(meta_file, "r") as file:
                        meta_data = yaml.full_load(file)
                    new_meta_data = self._artifact_path_updater(meta_file=meta_file, meta_data=meta_data)
                    self._yaml_file_updater(meta_file=meta_file, meta_data=meta_data, new_meta_data=new_meta_data)
                except Exception as e:
                    logging.error(f"Error processing {meta_file}: {e}")
        else:
            logging.warning(f"mlruns folder not found at {mlruns_path}")
