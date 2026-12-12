"""Run the SIFT/ORB benchmark using the configured manifests."""

import argparse

import _bootstrap  # noqa: F401
from experiment import run
from utils.config import load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--output", help="Override the configured output directory")
    parser.add_argument("--repeats", type=int, help="Override the repeat count")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = config["dataset"]
    settings = config["experiment"]
    manifests = [
        project_path(dataset["real_manifest"]),
        project_path(dataset["synthetic_manifest"]),
    ]
    output = project_path(args.output or settings["output"])
    repeats = args.repeats if args.repeats is not None else settings["repeats"]
    run(manifests, output, repeats)


if __name__ == "__main__":
    main()
