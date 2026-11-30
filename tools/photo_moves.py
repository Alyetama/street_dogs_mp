"""Where a photo lives after the lab's 2026 drive reorganization.

Detections, gate/leash/audit tables and the frozen worklists record each
photo by (cell, drive) -- the drive it was on when it was swept. In Nov-Dec
2026 whole cells were copied off capybara/jackal/lynx/bobcat onto new drives
(zebra, macaw; later jackal again), one flat folder per drive:

    <mount of the new drive>/street_dogs_photos/<cell>/ground_animal_images/<id>.jpg

Rather than rewriting ~60M stored drive labels, every place that turns a
(drive, cell) into a folder asks ``root_for()``. The moves live in the
gitignored ``data/photo_moves.csv`` (cell, old_drive, old_folder, new_drive,
new_folder); override with $PHOTO_MOVES_FILE. With no file, or a moved cell
whose new folder is not mounted, the original root is returned unchanged, so
this is a no-op until the file exists.
"""
import csv
import functools
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def moves_file():
    return os.environ.get('PHOTO_MOVES_FILE') or os.path.join(
        REPO, 'data', 'photo_moves.csv')


@functools.lru_cache(maxsize=1)
def _moves():
    """{(old_drive, cell): new root (the folder that holds <cell>/)}."""
    out = {}
    try:
        with open(moves_file(), newline='') as fh:
            for r in csv.DictReader(fh):
                new = (r.get('new_folder') or '').rstrip('/')
                if r.get('old_drive') and r.get('cell') and new:
                    out[(r['old_drive'], r['cell'])] = os.path.dirname(new)
    except OSError:
        pass
    return out


@functools.lru_cache(maxsize=65536)
def _moved_root(drive, cell):
    new = _moves().get((drive, cell))
    if new and os.path.isdir(os.path.join(new, cell)):
        return new
    return None


def root_for(roots, drive, cell):
    """The root holding <cell>/ground_animal_images for a photo recorded on
    `drive`: its new home if that cell moved (and is mounted), else
    roots[drive]. `roots` is the usual {drive label: grid_runs root}."""
    moved = _moved_root(str(drive), str(cell)) if drive and cell else None
    if moved:
        return moved
    return roots.get(drive) if roots else None


def pair_root(pair_roots, cell, drive):
    """Same, for the frozen-worklist style {(cell, drive): root} maps."""
    moved = _moved_root(str(drive), str(cell)) if drive and cell else None
    if moved:
        return moved
    return pair_roots.get((cell, drive)) if pair_roots else None


def clear_cache():
    _moves.cache_clear()
    _moved_root.cache_clear()
