"""Recordings of the console to train/ and holdout/, two LeRobot datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from g7_openarm_optitrack.kinematics import TcpKinematics

from .episodes import Unusable, build
from .lerobot import Film, Writer, write_video

FPS, HEIGHT = 30, 256  # steps per second; of the pictures, as GR00T makes them itself
EVERY = 10  # one trial of so many is held out
PARTS = ("train", "holdout")


@dataclass
class Converted:
    train: list[str] = field(default_factory=list)  # the trials, in the order of the episodes
    holdout: list[str] = field(default_factory=list)
    left_out: dict[str, str] = field(default_factory=dict)  # trial -> why

    def __len__(self) -> int:
        return len(self.train) + len(self.holdout)


def convert(
    files: list[Path],
    out: Path,
    cameras: tuple[str, ...],
    *,
    videos: Path | None = None,
    fps: int = FPS,
    height: int = HEIGHT,
    every: int = EVERY,
    known: Mapping[str, str] | None = None,
    task: str = "",
    trim: bool = True,
    film: Film = write_video,
    begins: Callable[[int], None] = lambda index: None,
) -> Converted:
    """``videos``: default video/ next to each recording. ``every``: this many trials, one is
    held out, 0 = none. ``known``: trials that are in train or holdout already stay there, so
    that a policy is never tested on what an earlier one was trained on. ``begins``: told
    before each file."""
    kinematics, known, done = TcpKinematics(), known or {}, Converted()
    writers = {part: Writer(out / part, cameras, fps, height, film) for part in PARTS}
    for index, path in enumerate(files):
        begins(index)
        where = known.get(path.stem)
        if where is None:
            due = every > 0 and len(done.holdout) < (len(done) + 1) // every
            where = "holdout" if due else "train"
        try:
            folder = videos or path.parent / "video"
            episode = build(path, folder, cameras, fps, kinematics, trim, task)
            writers[where].add(episode)
        except Unusable as e:
            print(f"  left out  {path.stem}: {e}", flush=True)
            done.left_out[path.stem] = str(e)
            continue
        getattr(done, where).append(path.stem)
        print(f"  {where:8}  {episode.trial}: {len(episode) / fps:.1f} s, {episode.task!r}")
        for note in episode.notes:
            print(f"            {note}", flush=True)
    for writer in writers.values():
        if writer.lengths:
            writer.close()
    return done
