"""Generate the controlled synthetic dataset from the configured template."""

import argparse

import _bootstrap  # noqa: F401
from experiment import generate
from utils.config import load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    args = parser.parse_args()

    dataset = load_config(args.config)["dataset"]
    generate(
        project_path(dataset["reference"]),
        project_path(dataset["synthetic_output"]),
        dataset["target_id"],
    )


if __name__ == "__main__":
    main()
