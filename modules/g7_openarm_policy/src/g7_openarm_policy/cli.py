"""Demonstrations to a dataset, and a policy against demonstrations.

uv run scripts/policy.py convert --out datasets/nut
uv run scripts/policy.py upload --only "turn the nut onto the bolt"
uv run scripts/policy.py check datasets/nut/train
uv run scripts/policy.py evaluate datasets/nut/holdout
"""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
from pathlib import Path
from typing import Any, NoReturn

from .layout import CAMERAS

AGAIN = 75  # sysexits.h EX_TEMPFAIL, for the console


def _recordings(paths: list[Path]) -> list[Path]:
    return [f for p in paths for f in (sorted(p.glob("*.npz")) if p.is_dir() else [p])]


def _cameras(text: str) -> tuple[str, ...]:
    cameras = tuple(name for name in text.split(",") if name)
    if unknown := set(cameras) - set(CAMERAS):
        raise SystemExit(f"unknown cameras: {', '.join(unknown)}; there are {', '.join(CAMERAS)}")
    return cameras


def convert(args: argparse.Namespace) -> None:
    from .convert import PARTS
    from .convert import convert as run

    cameras = _cameras(args.cameras)
    files = _recordings(args.recordings)
    if not files:
        raise SystemExit(f"no recordings in {', '.join(map(str, args.recordings))}")
    if args.out.exists():
        if not args.replace:
            raise SystemExit(f"{args.out} is there already; --replace writes it again")
        if any(p.name not in PARTS for p in args.out.iterdir()):
            raise SystemExit(f"{args.out} holds something else than a dataset; not touched")
        shutil.rmtree(args.out)
    done = run(
        files,
        args.out,
        cameras,
        videos=args.videos,
        fps=args.fps,
        height=args.height,
        every=args.holdout,
        task=args.task,
        trim=not args.keep_still,
    )
    print(f"{len(done)} of {len(files)} recordings in {args.out}")
    if not done:
        raise SystemExit(1)


def upload(args: argparse.Namespace) -> None:
    """One task, one dataset. Ends with AGAIN when it may work later."""
    from huggingface_hub.utils import disable_progress_bars

    from g7_openarm_monitor.task import settings

    from . import hub, publish

    if args.console:  # the page has its own words for it, and every step would be a line there
        disable_progress_bars()

    def tell(state: str, **more: Any) -> None:
        if args.console:
            print(f"status {json.dumps({'state': state} | more)}", flush=True)

    def fail(code: str, text: str, again: bool = False) -> NoReturn:
        tell("failed", code=code, text=text)
        print(text, flush=True)
        raise SystemExit(AGAIN if again else 1)

    wanted = settings.load(args.settings).upload
    account = args.account or wanted.account
    if not account and not args.keep_here:
        raise SystemExit("no account: [upload] account in console.toml, or --account")
    files = _recordings(args.recordings)
    tasks = {args.task: files} if args.task else publish.by_task(files)
    tasks.pop("", None)
    if args.only:
        name = publish.dataset_name(args.only)
        tasks = {t: f for t, f in tasks.items() if publish.dataset_name(t) == name}
    names = {publish.dataset_name(task) for task in tasks}
    if not names:
        fail("empty", "no recordings of this task" if args.only else "no recording has a task")
    if len(names) > 1:
        listed = "\n".join(f'  --only "{task}"   {len(f)} trials' for task, f in tasks.items())
        raise SystemExit(f"several tasks, each is a dataset of its own. Choose one:\n{listed}")
    name = args.name or names.pop()
    chosen = sorted((f for some in tasks.values() for f in some), key=publish.by_time)
    repo, folder = f"{account}/{name}", args.out / name

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fail("running", f"another upload works in {args.out}", again=True)
        try:
            if not args.keep_here:
                hub.check_login(account)
            info = publish.make(
                chosen,
                folder,
                videos=args.videos,
                cameras=_cameras(args.cameras),
                task=args.task,
                begins=lambda index: tell("converting", done=index, of=len(chosen)),
            )
            publish.write_card(folder, info, repo)
            size = sum(f.stat().st_size for f in hub.files_of(folder).values())
            count, mb = len(info["train"]) + len(info["holdout"]), round(size / 1e6, 1)
            print(f"{count} of {len(chosen)} trials, {mb} MB: {folder}", flush=True)
            if args.keep_here:
                return
            tell("sending", trials=count, mb=mb)
            commit = hub.send(folder, repo, wanted.private)
        except hub.NotSent as e:
            fail(e.code, str(e), e.again)
        except ValueError as e:
            fail("empty", str(e))
    url = hub.address(repo)
    left_out = info["left_out"]
    tell("done", repo=repo, url=url, trials=count, mb=mb, left_out=left_out, commit=commit)
    print(f"{url} has them")


def check(args: argparse.Namespace) -> None:
    from .evaluate import Dataset, describe

    print(describe(Dataset(args.dataset)))


def evaluate(args: argparse.Namespace) -> None:
    from .client import PolicyClient
    from .config import load
    from .evaluate import Dataset
    from .evaluate import evaluate as run

    server = load(args.config).server
    client = PolicyClient(args.host or server.host, args.port or server.port, timeout_s=60.0)
    try:
        print(run(Dataset(args.dataset), client, args.every, args.most))
    finally:
        client.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="policy.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("convert", help="recordings of the console to a LeRobot dataset")
    p.add_argument("recordings", nargs="*", type=Path, default=[Path("logs/recordings")])
    p.add_argument("--out", type=Path, required=True, help="gets train/ and holdout/")
    p.add_argument("--videos", type=Path, help="default: video/ next to the recording")
    p.add_argument("--cameras", default=",".join(CAMERAS), help="default: %(default)s")
    p.add_argument("--task", default="", help="use this text instead of the recorded one")
    p.add_argument("--fps", type=int, default=30, help="steps per second (default: %(default)s)")
    p.add_argument("--height", type=int, default=256, help="of the pictures; 0 = as recorded")
    p.add_argument("--holdout", type=int, default=10, metavar="N", help="every Nth is held out")
    p.add_argument("--keep-still", action="store_true", help="do not cut the still ends")
    p.add_argument("--replace", action="store_true", help="write over an earlier dataset")
    p.set_defaults(run=convert)

    p = commands.add_parser("upload", help="the kept trials of a task to Hugging Face")
    p.add_argument("recordings", nargs="*", type=Path, default=[Path("logs/recordings")])
    p.add_argument("--only", default="", metavar="TASK", help="which one, when there are several")
    p.add_argument("--task", default="", help="use this text instead of the recorded one")
    p.add_argument("--out", type=Path, default=Path("datasets"), help="default: %(default)s")
    p.add_argument("--videos", type=Path, help="default: video/ next to the recording")
    p.add_argument("--cameras", default="", help="default: those that most of the trials have")
    p.add_argument("--name", help="of the dataset; default: made from the task")
    p.add_argument("--account", help="default: [upload] of console.toml")
    p.add_argument("--keep-here", action="store_true", help="make it in --out, send nothing")
    p.add_argument("--settings", type=Path, default=Path("console.toml"), help=argparse.SUPPRESS)
    p.add_argument("--console", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(run=upload)

    p = commands.add_parser("check", help="what a dataset holds")
    p.add_argument("dataset", type=Path)
    p.set_defaults(run=check)

    p = commands.add_parser("evaluate", help="a running policy server against held-out trials")
    p.add_argument("dataset", type=Path)
    p.add_argument("--config", type=Path, default=Path("policy.toml"))
    p.add_argument("--host", help="default: policy.toml")
    p.add_argument("--port", type=int)
    p.add_argument("--every", type=float, default=0.5, help="seconds between the moments asked")
    p.add_argument("--most", type=int, default=400, help="moments asked at most")
    p.set_defaults(run=evaluate)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
