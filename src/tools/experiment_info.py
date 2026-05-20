import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Union

import pandas as pd
from tqdm import tqdm


class MLFlowFolders:
    """Constants for MLFlow folder paths."""

    METRICS: str = "metrics"
    PARAMS: str = "params"


class MLFlowMetrics:
    """Constants for MLFlow metrics subfolders."""

    GENERAL: str = "general"
    BEST: str = "best"


class MLFlowPaths:
    """Constants for MLFlow file paths."""

    SAVE_FOLDER: str = "artifacts"
    SUMMARY_FILE: str = "mlflow_summary.txt"


class MLFlowExperimentSummary:
    """Summarizes MLFlow experiment data from files."""

    @staticmethod
    def run(experiment_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run experiment summary.

        Args:
            experiment_path: Path to the experiment folder.

        Returns:
            Tuple of (params_df, general_metrics_df, best_metrics_df).
        """
        files_map = MLFlowExperimentSummary.get_params_metrics(experiment_path)
        df_params = MLFlowExperimentSummary.get_df_params(files_map[MLFlowFolders.PARAMS])
        df_general_metrics = MLFlowExperimentSummary.get_df_metric(
            files_map[MLFlowFolders.METRICS][MLFlowMetrics.GENERAL], is_best=False
        )
        df_best_metrics = MLFlowExperimentSummary.get_df_metric(
            files_map[MLFlowFolders.METRICS][MLFlowMetrics.BEST], is_best=True
        )
        return df_params, df_general_metrics, df_best_metrics

    @staticmethod
    def get_df_params(fnames: List[str]) -> pd.DataFrame:
        """Create DataFrame from params files.

        Args:
            fnames: List of param file paths.

        Returns:
            DataFrame with params as index and values as column.
        """
        params_map = {Path(param_fname).name: param_fname for param_fname in fnames}
        summary_params_map = {}
        for param, fname in params_map.items():
            with open(fname, "r") as f:
                param_value = f.read()
            summary_params_map[param] = param_value
        result = pd.DataFrame.from_dict(data=summary_params_map, orient="index", columns=["value"])
        result = result.reset_index().rename(columns={"index": "params"})
        return result

    @staticmethod
    def get_df_metric(fnames: List[str], is_best: bool = False) -> pd.DataFrame:
        """Create DataFrame from metrics files.

        Args:
            fnames: List of metric file paths.
            is_best: Whether to extract only best metric values.

        Returns:
            DataFrame with metrics data.
        """
        metrics_map = {Path(metric_fname).name: metric_fname for metric_fname in fnames}
        summary_metrics_map: Dict[str, Union[str, List[float]]] = {}

        for metric, fname in metrics_map.items():
            df_metric = pd.read_csv(fname, header=None, sep=" ")
            if is_best:
                summary_metrics_map[metric] = df_metric.iloc[:, 1].iat[-1]
            else:
                summary_metrics_map[metric] = df_metric.iloc[:, 1].values
                if "step" not in summary_metrics_map:
                    summary_metrics_map["step"] = df_metric.iloc[:, 2].values

        if is_best:
            result = pd.DataFrame.from_dict(data=summary_metrics_map, orient="index", columns=["value"])
            result = result.reset_index().rename(columns={"index": "metric"})
        else:
            result = pd.DataFrame.from_dict(data=summary_metrics_map)

        return result

    @staticmethod
    def get_params_metrics(path: str) -> Dict[str, Union[Dict[str, str], List[str]]]:
        """Get mapping of param and metric files.

        Args:
            path: Path to the experiment folder.

        Returns:
            Dict with params list and metrics dict (general/best).
        """
        result = {
            MLFlowFolders.PARAMS: [],
            MLFlowFolders.METRICS: {
                MLFlowMetrics.GENERAL: [],
                MLFlowMetrics.BEST: [],
            },
        }
        for filename in Path(path).rglob("*"):
            obj = Path(filename)
            if obj.is_file():
                if obj.parent.name == MLFlowFolders.PARAMS:
                    result[MLFlowFolders.PARAMS].append(str(obj))
                elif obj.parent.name == MLFlowFolders.METRICS:
                    if "_best" in obj.name:
                        result[MLFlowFolders.METRICS][MLFlowMetrics.BEST].append(str(obj))
                    else:
                        result[MLFlowFolders.METRICS][MLFlowMetrics.GENERAL].append(str(obj))
        return result


class ExperimentsInfo:
    """Manages MLFlow experiment information extraction and saving."""

    @staticmethod
    def run(mlruns_folder: str, ex_save_folder: str = MLFlowPaths.SAVE_FOLDER) -> None:
        """Extract and save experiment information to files.

        Args:
            mlruns_folder: Path to the mlruns root folder.
            ex_save_folder: Subfolder name for saving experiment summaries.
        """
        all_experiments = ExperimentsInfo.get_all_experiments(mlruns_folder)
        total_experiments = sum(len(value) for value in all_experiments.values())
        with tqdm(total=total_experiments) as pbar:
            for ex_folder, experiments in all_experiments.items():
                for ex_name, ex_path in experiments.items():
                    df_params, df_general_metrics, df_best_metrics = MLFlowExperimentSummary.run(
                        experiment_path=ex_path
                    )
                    ex_info = ExperimentsInfo.mlflow_concat(
                        **{
                            "Params of experiment:": df_params.to_json(orient="records"),
                            "General metrics of experiment:": df_general_metrics.to_json(orient="split"),
                            "Best metrics of experiment (based on best subset accuracy result)": df_best_metrics.to_json(
                                orient="records"
                            ),
                        }
                    )
                    current_save_path = Path(
                        mlruns_folder,
                        ex_folder,
                        ex_name,
                        ex_save_folder,
                        MLFlowPaths.SUMMARY_FILE,
                    )
                    Path(current_save_path).parent.mkdir(parents=True, exist_ok=True)
                    with open(current_save_path, "w") as f:
                        f.write(ex_info)
                    pbar.update(1)

    @staticmethod
    def mlflow_concat(**kwargs) -> str:
        """Concatenate key-value pairs into a single string.

        Args:
            kwargs: Dictionary of keys and values to concatenate.

        Returns:
            String with "key\nvalue" pairs joined by newlines.
        """
        result: List[str] = []
        for key, arg in kwargs.items():
            result.append(f"{key}\n{arg}")
        return "\n".join(result)

    @staticmethod
    def get_all_experiments(mlruns_folder: str) -> Dict[str, Dict[str, str]]:
        """Get all experiments organized by folder hierarchy.

        Args:
            mlruns_folder: Path to the mlruns root folder.

        Returns:
            Dict mapping folder names to dicts of experiment names and paths.
        """
        result: Dict[str, Dict[str, str]] = {}
        for ex_folder in Path(mlruns_folder).glob("*"):
            if ex_folder.is_dir() and ex_folder.name != ".trash":
                result[ex_folder.name] = {}
                for ex_name in ex_folder.glob("*"):
                    if ex_name.is_dir():
                        result[ex_folder.name][ex_name.name] = str(ex_name)
                if not result[ex_folder.name]:
                    del result[ex_folder.name]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlruns_folder", default="mlruns", type=str)
    args = parser.parse_args()
    ExperimentsInfo.run(mlruns_folder=args.mlruns_folder, ex_save_folder=MLFlowPaths.SAVE_FOLDER)
