"""Publish a complete training fold or cohort on the same filesystem."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp


@contextmanager
def staged_directory(destination):
    """The writer creates the child. Keep interrupted attempts for inspection."""
    if destination.exists():
        raise FileExistsError(f"Existing output preserved: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = Path(mkdtemp(prefix=f".partial-{destination.name}-", dir=destination.parent))
    work = parent / destination.name
    yield work
    if destination.exists():
        raise FileExistsError(f"Existing output preserved: {destination}")
    work.rename(destination)
    parent.rmdir()
