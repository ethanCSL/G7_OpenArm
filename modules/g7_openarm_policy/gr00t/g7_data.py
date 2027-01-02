"""Where the demonstrations are: a folder, or a dataset on Hugging Face that is fetched first.

Every version of a dataset gets a folder of its own in Hugging Face's cache. So nothing that
was thrown away is left in it, and GR00T computes the statistics of each version anew: it
keeps them in meta/, and would go on using old ones. Runs in GR00T's environment.
"""

import json
import os
import re
from pathlib import Path


def fetched(name: str) -> Path:
    """train/ of the dataset ``name``, downloaded where it is not here yet, or a folder."""
    here = Path(name).expanduser()
    if here.exists():
        return here
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        raise SystemExit(f"{name} is not here")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        folder = Path(snapshot_download(name, repo_type="dataset"))
    except RepositoryNotFoundError as e:
        raise SystemExit(
            f"{name} is no folder here, and no dataset on Hugging Face that this computer may "
            "read. A private one needs `hf auth login` once."
        ) from e
    print(f"{name} is in {folder}")
    return folder / "train"


def cameras(data: list[Path]) -> str:
    """Those of the datasets, as G7_CAMERAS of g7_modality.py."""
    found = {
        ",".join(json.loads((folder / "meta" / "modality.json").read_text())["video"])
        for folder in data
    }
    if len(found) > 1:
        raise SystemExit(f"the datasets have different cameras: {' and '.join(sorted(found))}")
    return found.pop()


def prepare(names: list[str]) -> list[Path]:
    """The folders to train on. G7_CAMERAS stays as it is where somebody has set it."""
    data = [fetched(name) for name in names]
    os.environ.setdefault("G7_CAMERAS", cameras(data))
    print(f"cameras: {os.environ['G7_CAMERAS']}")
    return data
