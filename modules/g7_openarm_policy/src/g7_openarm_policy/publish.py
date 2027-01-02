"""The kept trials of one task as a dataset on this disk, ready to be sent (hub.py).

    datasets/<name>/train/, holdout/   as `policy.py convert` writes them
    datasets/<name>/g7_dataset.json    which trial went where, and which were left out and why
    datasets/<name>/README.md          the dataset's page on Hugging Face
    datasets/.films/                   the videos of all of them, see Films

It is made anew every time: trials are added, and one may have been thrown away since. Only
the videos of new trials are encoded.
"""

# ruff: noqa: RUF001 (the dataset's page is in Chinese)
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from g7_openarm_contact import recording

from .convert import FPS, HEIGHT, PARTS, convert
from .layout import CAMERAS
from .lerobot import ENCODING, write_video

MARK = "g7_dataset.json"  # a dataset on Hugging Face without it is not one of ours
CARD = "README.md"
LONGEST_NAME = 60  # Hugging Face takes 96 characters, with what is put around it


def dataset_name(task: str) -> str:
    """A name that Hugging Face takes. Tasks that differ in more than capitals and punctuation
    get different ones, also where they only differ at the end or are not in English."""
    plain = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")
    short = plain[:LONGEST_NAME].strip("-")
    if short != plain or not task.isascii() or not short:
        short = f"{short}-{hashlib.sha256(task.encode()).hexdigest()[:6]}".strip("-")
    return f"g7-openarm-{short}"


def by_time(path: Path) -> tuple[str, str]:
    """The console's names end in when they were recorded."""
    when = re.search(r"\d{8}-\d{6}$", path.stem)
    return when.group() if when else "", path.stem


def by_task(files: list[Path]) -> dict[str, list[Path]]:
    """Task -> its recordings, oldest first. What cannot be read is left out."""
    found: dict[str, list[Path]] = {}
    for path in sorted(files, key=by_time):
        if path.name.startswith("."):
            continue  # being written
        try:
            task = str(recording.load_meta(path).get("task", "")).strip()
        except Exception as e:  # np.load raises what the broken file makes it raise
            print(f"  left out  {path.stem}: cannot be read: {e}", flush=True)
            continue
        found.setdefault(task, []).append(path)
    return found


def filmed(videos: Path, trial: str) -> tuple[str, ...]:
    """The cameras whose video of a trial is here."""
    files = {name: videos / trial / f"{name}.mp4" for name in CAMERAS}
    return tuple(n for n, f in files.items() if f.is_file() and f.with_suffix(".csv").is_file())


def usual_cameras(files: list[Path], videos: Path | None) -> tuple[str, ...]:
    """Every trial of a dataset has the same cameras. Those that most trials have: a camera
    that failed once costs that trial, not the camera."""
    sets = Counter(filmed(videos or path.parent / "video", path.stem) for path in files)
    sets.pop((), None)
    return max(sets, key=lambda cameras: (sets[cameras], len(cameras)), default=())


class Films:
    """Encoded videos, each under a name made of what went into it. They are linked into the
    datasets, so they take their place on the disk only once."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def __call__(
        self, source: Path, wanted: np.ndarray, goal: Path, fps: int, height: int
    ) -> list[int]:
        at = source.stat()
        made_of = f"{source.parent.name}/{source.name} {at.st_size} {at.st_mtime_ns}"
        made_of += f" {fps} {height} {ENCODING} "
        name = hashlib.sha256(made_of.encode() + wanted.tobytes()).hexdigest()[:32]
        film = self._folder / f"{name}.mp4"
        if not film.exists():
            partial = self._folder / f".{name}.partial.mp4"
            write_video(source, wanted, partial, fps, height)
            partial.replace(film)
        goal.parent.mkdir(parents=True, exist_ok=True)
        os.link(film, goal)
        capture = cv2.VideoCapture(str(film))
        try:
            size = (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
            return [*(int(capture.get(what)) for what in size), 3]
        finally:
            capture.release()

    def forget_unused(self) -> None:
        """What no dataset holds any more, and what an interruption left half written."""
        for film in self._folder.glob("*.mp4"):
            if film.stat().st_nlink == 1:
                film.unlink()


def earlier(folder: Path) -> dict[str, str]:
    """Trial -> train or holdout, in the dataset that is here already."""
    with contextlib.suppress(OSError, ValueError, KeyError):
        before = json.loads((folder / MARK).read_text(encoding="utf-8"))
        return {trial: part for part in PARTS for trial in before[part]}
    return {}


def make(
    files: list[Path],
    folder: Path,
    *,
    videos: Path | None = None,
    cameras: tuple[str, ...] = (),
    task: str = "",
    begins: Callable[[int], None] = lambda index: None,
) -> dict[str, Any]:
    """Writes ``folder`` and returns what its g7_dataset.json says. What was there before stays
    until the new one is complete. Raises ValueError when no trial can be used."""
    if folder.exists() and not (folder / MARK).exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} holds something else than a dataset; not touched")
    cameras = cameras or usual_cameras(files, videos)
    if not cameras:
        raise ValueError("none of the trials has a video")
    films = Films(folder.parent / ".films")
    new = folder.parent / ".new" / folder.name
    shutil.rmtree(new, ignore_errors=True)
    (folder.parent / ".films").mkdir(parents=True, exist_ok=True)
    done = convert(
        files,
        new,
        cameras,
        videos=videos,
        known=earlier(folder),
        task=task,
        film=films,
        begins=begins,
    )
    # Everybody may read it, and a file's whole path tells whose computer this is.
    for path in files:
        if path.stem in done.left_out:
            why = done.left_out[path.stem]
            done.left_out[path.stem] = why.replace(str(path), path.name)
    if not done.train:
        shutil.rmtree(new, ignore_errors=True)
        why = "; ".join(f"{trial}: {text}" for trial, text in done.left_out.items())
        raise ValueError(f"no trial can be used. {why}")
    info = {
        "made_by": "https://github.com/ethanCSL/G7_OpenArm scripts/policy.py upload",
        "tasks": _tasks(new),
        "cameras": list(cameras),
        "fps": FPS,
        "height": HEIGHT,
        "train": done.train,
        "holdout": done.holdout,
        "left_out": done.left_out,
    }
    folder.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        shutil.rmtree(folder / part, ignore_errors=True)
        if (new / part).exists():
            (new / part).rename(folder / part)
    shutil.rmtree(new)
    (folder / MARK).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    films.forget_unused()
    return info


def _tasks(folder: Path) -> list[str]:
    """The task texts as they are in the dataset, which is what a policy has to be told."""
    texts: dict[str, None] = {}
    for part in PARTS:
        with contextlib.suppress(FileNotFoundError):
            lines = (folder / part / "meta" / "tasks.jsonl").read_text(encoding="utf-8")
            texts |= {json.loads(line)["task"]: None for line in lines.splitlines()}
    return list(texts)


def seconds(folder: Path) -> float:
    """Of all its episodes together."""
    infos = [folder / part / "meta" / "info.json" for part in PARTS]
    return sum(json.loads(f.read_text())["total_frames"] for f in infos if f.exists()) / FPS


def write_card(folder: Path, info: dict[str, Any], repo: str) -> None:
    """What the page of the dataset says. Nothing in it changes when the trials do not."""
    count = len(info["train"]) + len(info["holdout"])
    tasks = "\n".join(f"- `{task}`" for task in info["tasks"])
    left_out = "".join(f"- `{trial}`：{why}\n" for trial, why in info["left_out"].items())
    text = f"""---
task_categories:
- robotics
tags:
- LeRobot
- g7-openarm
---

# {repo.partition("/")[2]}

G7 OpenArm 雙臂的 Quest 遙操作示範，共 {count} 筆、{seconds(folder) / 60:.1f} 分鐘。
格式是 LeRobot v2.1，另外有 GR00T N1.7 的 `meta/modality.json`。

{tasks}

| | |
|---|---|
| `train/` | {len(info["train"])} 筆，訓練用 |
| `holdout/` | {len(info["holdout"])} 筆，不參加訓練，離線評估用 |
| 相機 | {", ".join(info["cameras"])} |
| 每秒格數 | {info["fps"]} |
| `{MARK}` | 每一筆試驗的名稱、分到哪一邊、哪些沒有採用 |

在裝好 GR00T 的電腦上可以直接下載並訓練。資料集是私人的時候，要先登入一次（`hf auth login`）：

```bash
uv run python <G7_OpenArm>/modules/g7_openarm_policy/gr00t/finetune.py \\
    --base ~/models/gr00t-n1.7 --data {repo} --out ~/models/{repo.partition("/")[2]} --fit 40
```

這一頁和資料由程式產生，每次上傳都會重寫，不要在網頁上改。
"""
    if left_out:
        text += f"\n## 沒有採用的試驗\n\n{left_out}"
    (folder / CARD).write_text(text, encoding="utf-8")
