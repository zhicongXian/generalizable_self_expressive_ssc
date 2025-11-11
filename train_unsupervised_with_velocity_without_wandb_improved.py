import os
import warnings
import itertools

import wandb
import typer

from multiple_runs import run_multiple_experiments
from training import train_model
from training_unsupervised_with_velocity_improved import train_model_unsupervised
from sweep import load_sweep_config
from inference import perform_inference
from config_kt3dmoseg import CONFIG
from typing_extensions import Annotated

app = typer.Typer()


def setup_directories():
    os.makedirs("out", exist_ok=True)
    os.makedirs("out/models", exist_ok=True)
    print("Created output directories: out/ and out/models/")


def validate_data_directories():
    data_dir = "data"

    if not os.path.exists(data_dir):
        warnings.warn(
            f"Data directory '{data_dir}' not found! Please create it and add your datasets.",
            UserWarning,
        )
        return

    expected_datasets = ["KT3DMoSeg"]#["Hopkins155", "Hopkins12", "KT3DMoSeg"]

    for dataset in expected_datasets:
        dataset_path = os.path.join(data_dir, dataset)
        if not os.path.exists(dataset_path):
            warnings.warn(
                f"Dataset directory '{dataset_path}' not found. "
                f"If you plan to use {dataset}, please add the data to this directory.",
                UserWarning,
            )
        elif not os.listdir(dataset_path):
            warnings.warn(
                f"Dataset directory '{dataset_path}' exists but is empty. "
                f"Please add the {dataset} dataset files.",
                UserWarning,
            )
        else:
            print(f"Found {dataset} data in {dataset_path}")


@app.command()
def train(sweep: Annotated[bool, typer.Option("--sweep")] = False, unsupervised: Annotated[bool, typer.Option("--unsupervised")]  = False):
    setup_directories()
    validate_data_directories()

    config = CONFIG
    # with wandb.init(project="trajectory-subspace-clustering", config=config):
    #     if sweep:
    #         for key in wandb.config.as_dict():
    #             config[key] = wandb.config.as_dict().get(key)
    if unsupervised:
        # in the unsupervised objective, validation is done on the ful dataset
        config["validation_split"] = 1.0
        model = train_model_unsupervised(config=config)
    else:
        model = train_model(config=config)


@app.command()
def sweep(sweep_id: str = "", count: int = 100):
    setup_directories()
    validate_data_directories()

    sweep_config = load_sweep_config()
    if sweep_id == "":
        sweep_id = wandb.sweep(sweep_config, project="trajectory-subspace-clustering")

    wandb.agent(
        sweep_id,
        function=lambda: train(sweep=True, unsupervised=False),
        project="trajectory-subspace-clustering",
        count=count,
    )


@app.command()
def unsupervised_sweep(sweep_id: str = "", count: int = 200):
    setup_directories()
    validate_data_directories()

    sweep_config = load_sweep_config()
    if sweep_id == "":
        sweep_id = wandb.sweep(sweep_config, project="trajectory-subspace-clustering")

    wandb.agent(
        sweep_id,
        function=lambda: train(sweep=True, unsupervised=True),
        project="trajectory-subspace-clustering",
        count=count,
    )


@app.command()
def inference(model_name: str):
    validate_data_directories()

    perform_inference(model_name=model_name, config=CONFIG)


def run_flexible_config_experiment(
    param_config, num_runs=25, name_prefix="", unsupervised=False
):
    """
    Args:
        param_config: Dict with parameter names as keys and lists of values
                     e.g., {"param1": [val1, val2], "param2": [val3, val4]}
        num_runs: Number of runs per configuration
        name_prefix: Prefix for naming experiments

    Example Usage:
        param_config = {
            "augmentation_occlusion_percent": [0.1, 0.2, 0.3],
            "augmentation_trajectory_individual_shift_percent": [0.1, 0.2, 0.3],
            "augmentation_trajectory_individual_shift_distance": [0.05, 0.1, 0.2],
        }
        run_flexible_config_experiment(param_pconfig, name_prefix="sup_trajectory_individual_shift")

    Returns:
        List of results for each configuration
    """
    param_names = list(param_config.keys())
    param_values = list(param_config.values())
    all_combinations = list(itertools.product(*param_values))

    all_results = []

    for i, combination in enumerate(all_combinations, 1):
        new_config = CONFIG.copy()
        param_dict = {}

        for param_name, value in zip(param_names, combination):
            new_config[param_name] = value
            param_dict[param_name] = value

        param_str = "_".join([f"_{value}" for name, value in param_dict.items()])
        name = f"_{name_prefix}_{param_str}"

        print(f"Running configuration {i}/{len(all_combinations)}: {param_dict}")

        results = run_multiple_experiments(
            num_runs=num_runs, unsupervised=unsupervised, config=new_config, name=name
        )

        all_results.append(
            {"config_id": i, "parameters": param_dict, "results": results}
        )

    return all_results


if __name__ == "__main__":
    app()
