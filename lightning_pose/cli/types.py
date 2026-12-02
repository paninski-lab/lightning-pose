"""Custom argparse type validators for CLI path arguments."""

import argparse
from pathlib import Path


def config_file(filepath: str) -> Path:
    """
    Custom argparse type for validating that a file exists and is a yaml file.

    Args:
    filepath: The file path string.

    Returns:
    A pathlib.Path object if the file is valid, otherwise raises an error.
    """
    path = Path(filepath)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {filepath}")
    if not path.suffix == ".yaml":
        raise argparse.ArgumentTypeError(f"File must be a yaml file: {filepath}")
    return path


def model_dir(filepath: str | Path) -> Path:
    """Convert a filepath string or Path to a ``pathlib.Path`` for a model directory.

    Args:
        filepath: path string or Path object pointing to a model directory.

    Returns:
        ``pathlib.Path`` of the given filepath.
    """
    path = Path(filepath)
    return path


def existing_model_dir(filepath: str | Path) -> Path:
    """Validate and return the path to an existing model directory.

    Args:
        filepath: path string or Path object pointing to an existing model directory.

    Returns:
        ``pathlib.Path`` of the directory.

    Raises:
        argparse.ArgumentTypeError: if the path does not point to an existing directory.
    """
    path = model_dir(filepath)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(
            f"Directory model_dir does not exist: {filepath}"
        )

    return path


def model_dir_or_published_name(value: str | Path) -> Path | str:
    """Accept a model directory, or the name of a model published on the Hugging Face Hub.

    A directory that exists wins over a published name. Nothing is downloaded here: a name is
    returned as given, for the command to fetch.

    Args:
        value: a path to a model directory, or a name from
            :func:`lightning_pose.models.hub.known_names`.

    Returns:
        ``pathlib.Path`` of the directory, or the published name as a ``str``.

    Raises:
        argparse.ArgumentTypeError: if it is neither an existing directory nor a published name.
    """
    path = Path(value)
    if path.is_dir():
        return path
    # imported here because the models package is slow to import
    from lightning_pose.models import hub

    if hub.canonical_name(str(value)) is not None:
        return str(value)
    raise argparse.ArgumentTypeError(
        f"{value} is neither an existing model directory nor a published model "
        f"(published models: {', '.join(hub.known_names())})"
    )
