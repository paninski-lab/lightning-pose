"""Image file discovery.

The image counterpart of :mod:`lightning_pose.io.videos`: :func:`is_image_file` and
:func:`list_image_files` are the shared definition of "an image file" and the one place
directories are scanned for images; accepted formats are :data:`IMAGE_SUFFIXES`.
"""

from pathlib import Path

# image formats accepted for prediction on raw images; compared case-insensitively
IMAGE_SUFFIXES: tuple[str, ...] = ('.png', '.jpg', '.jpeg')

# to ignore imports for sphinx-autoapidoc
__all__ = [
    'IMAGE_SUFFIXES',
    'is_image_file',
    'list_image_files',
]


def is_image_file(path: str | Path, suffixes: tuple[str, ...] = IMAGE_SUFFIXES) -> bool:
    """Return whether ``path`` has a supported image suffix (case-insensitive).

    This only inspects the name; it does not check that the file exists.

    Args:
        path: path to test.
        suffixes: accepted suffixes, including the leading dot.

    Returns:
        ``True`` if the suffix is in ``suffixes``.
    """
    return Path(path).suffix.lower() in suffixes


def list_image_files(
    path: str | Path,
    suffixes: tuple[str, ...] = IMAGE_SUFFIXES,
) -> list[Path]:
    """List the image files at ``path``, which may be a single file or a directory.

    Args:
        path: an image file or a directory of images (not searched recursively).
        suffixes: accepted suffixes, including the leading dot.

    Returns:
        sorted list of image files; ``[path]`` for an image file, and an empty list if the path
        is missing, is not an image file, or is a directory without images.
    """
    path = Path(path)
    if path.is_file():
        return [path] if is_image_file(path, suffixes) else []
    if path.is_dir():
        return sorted(f for f in path.iterdir() if f.is_file() and is_image_file(f, suffixes))
    return []
