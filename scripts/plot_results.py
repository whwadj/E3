"""Create metric plots from an experiment summary."""

import argparse

import _bootstrap  # noqa: F401
from experiment import plot_results
from utils.config import load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--summary", help="Override the configured summary CSV")
    parser.add_argument("--output", help="Override the configured plot directory")
    args = parser.parse_args()

    settings = load_config(args.config)["plot"]
    summary = project_path(args.summary or settings["summary"])
    output = project_path(args.output or settings["output"])
    plot_results(summary, output)


if __name__ == "__main__":
    main()
