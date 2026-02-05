"""Training entrypoint for SWAN surrogate model.

This script will parse a config, instantiate datamodules and models,
then launch PyTorch Lightning training.
"""

from src.training.train_cli import main


if __name__ == "__main__":
    main()
