"""What was collected goes to Hugging Face by itself, when nothing else needs this computer.

A task is due when a session of it has ended, or when one of its trials was thrown away or
taken back after it had been sent. `scripts/policy.py upload` does the work, in a program of
its own that steps aside for every other. Packing videos could still make the arms' controller
late, so it only runs while no trial is collected and the arms stand, and is ended when that
changes: it loses little, and goes on later. What is due is kept in a file, so a console that
was closed goes on with it the next time.
"""

# ruff: noqa: RUF001 (the page is in Chinese)
from __future__ import annotations

import contextlib
import json
import os
import shlex
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .programs import ProgramError, Programs
from .session import SessionError, Trials
from .settings import UploadSettings

AGAIN = 75  # how `policy.py upload` ends when it may work later
PAUSES_S = (60.0, 300.0, 900.0, 1800.0)  # before the next attempts; the last one again and again
SETTLED_S = 20.0  # no video is on its way for so long: the missing ones do not come
LOOK_S = 2.0  # how often the login and the videos are looked for
WAITS = {
    "busy": "正在收資料、校正或控制底盤，結束後才能上傳",
    "arms": "手臂在動，按停住之後才能上傳",
    "login": "還沒登入 Hugging Face，請在終端機執行 uv run hf auth login --force",
}


def stored_login() -> str | None:
    """The token that `hf auth login` has left here. It goes nowhere but into a comparison. The
    library's own get_token() may ask Hugging Face for a new one, and the page would stand."""
    from huggingface_hub.constants import HF_TOKEN_PATH

    with contextlib.suppress(OSError):
        return os.environ.get("HF_TOKEN") or Path(HF_TOKEN_PATH).read_text().strip() or None
    return None


class Uploads:
    def __init__(
        self,
        settings: UploadSettings,
        programs: Programs,
        trials: Trials,
        recordings: Path,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings, self._programs, self._trials = settings, programs, trials
        self._recordings, self._clock = recordings, clock
        self._file = recordings / "console" / "uploads.json"
        self.automatic = settings.automatic
        self.due: list[str] = []  # tasks
        self.sent: dict[str, dict[str, Any]] = {}  # by task: what became of it last
        self.failed: dict[str, Any] | None = None  # until an upload succeeds
        with contextlib.suppress(OSError, ValueError, KeyError):
            known = json.loads(self._file.read_text())
            self.automatic, self.due = known["automatic"], known["due"]
            self.sent, self.failed = known["sent"], known["failed"]
        self.why = ""  # it does not start yet
        self._doing = ""  # the task that is being sent
        self._now: dict[str, Any] = {}  # what the program said last
        self._interrupted = False
        self._tries, self._again_at = 0, 0.0
        self._asked = ""  # by the person: does not wait for videos
        self._token: str | None = None
        self._refused: str | None = None  # the token that Hugging Face did not take
        self._looked, self._here = float("-inf"), False
        self._moving = clock()  # when a video was last on its way
        self._look()

    def _save(self) -> None:
        known = {"automatic": self.automatic, "due": self.due}
        known |= {"sent": self.sent, "failed": self.failed}
        self._file.parent.mkdir(parents=True, exist_ok=True)
        partial = self._file.with_name(".uploads.partial")
        partial.write_text(json.dumps(known, ensure_ascii=False, indent=1))
        partial.replace(self._file)

    # ----------------------------------------------------------- what is due

    def finished(self, task: str, kept: int) -> None:
        """A session has ended, with so many trials."""
        if kept or task in self.sent:
            self._add(task)

    def changed(self, task: str) -> None:
        """A trial was thrown away or taken back."""
        if task in self.sent:
            self._add(task)

    def _add(self, task: str) -> None:
        if not self.automatic or not self._settings.account:
            return
        if not task:
            self.failed = {"task": "", "code": "no_task", "text": ""}
        elif task not in self.due:
            self.due.append(task)
        elif task == self._doing:
            self._interrupt()  # what it sends is old already
        self._tries, self._again_at, self._looked = 0, 0.0, float("-inf")
        self._save()

    def act(self, what: str, task: str, on: bool, resting: bool) -> None:
        """Raises SessionError with what to tell the person."""
        if not self._settings.account:
            raise SessionError("console.toml 的 [upload] account 還沒填，不能上傳")
        if what == "automatic":
            self.automatic = on
            if not on:
                self.due = [one for one in self.due if one == self._doing]
        elif what == "now":
            self._look()
            if not task:
                raise SessionError("請先填要上傳哪一個任務")
            if why := self._held_up(resting):
                raise SessionError(WAITS[why])
            self.due = [task, *(one for one in self.due if one != task)]
            self._asked, self._again_at = task, 0.0
        elif what == "stop":
            self.due = [one for one in self.due if one != self._doing] if self._doing else []
            self._interrupt()
        else:
            raise SessionError(f"沒有 {what!r} 這個動作")
        self._save()

    # ------------------------------------------------------------- the clock

    def step(self, resting: bool, cameras: dict[str, Any] | None) -> None:
        """With every report. ``resting``: nothing is collected, calibrated or driven.
        ``cameras``: cameras.read_status()."""
        if self._doing:
            if (code := self._programs.ended("upload")) is not None:
                self._ended(code)
            elif not resting or not self._arms_stand():
                self._interrupt()
            return
        if (cameras or {}).get("copying"):
            self._moving = self._clock()
        if self._clock() - self._looked > LOOK_S:
            self._look()
        self.why = self._held_up(resting)
        if not self.due or self.why:
            return
        if self._clock() < self._again_at:
            self.why = "again"
        elif self.due[0] != self._asked and not self._films_here(cameras):
            self.why = "videos"
        else:
            self._start(self.due[0])

    def _look(self) -> None:
        self._looked = self._clock()
        self._token = stored_login() if self._settings.account else None
        self._here = bool(self.due) and all(
            (self._recordings / "video" / trial["trial"] / f"{camera}{end}").exists()
            for trial in self._trials.list
            if trial["kept"] and trial.get("task") == self.due[0]
            for camera in trial["videos"]
            for end in (".mp4", ".csv")
        )

    def _held_up(self, resting: bool) -> str:
        if not resting:
            return "busy"
        if self._token is None or self._token == self._refused:
            return "login"
        return "" if self._arms_stand() else "arms"

    def _arms_stand(self) -> bool:
        """Also where they are controlled from another terminal, of which nothing is known."""
        if self._programs.outside("arms"):
            return False
        if not self._programs.running("arms"):
            return True
        now = self._programs.arms_now()
        return now is not None and now["mode"] == "HOLD"

    def _films_here(self, cameras: dict[str, Any] | None) -> bool:
        """The videos come from the robot computer after the trials, while its program runs."""
        if self._here:
            return True
        copies = cameras is not None and not cameras.get("problem")
        return copies and self._clock() - self._moving > SETTLED_S

    # ----------------------------------------------------------- the program

    def _start(self, task: str) -> None:
        self._doing, self._now, self._interrupted = task, {}, False
        try:
            self._programs.upload(task, self._recordings, self._line)
        except ProgramError as e:
            self._doing = ""
            self._fail(task, {"code": "crashed", "text": str(e)}, again=False)

    def _line(self, line: str) -> bool:
        if not line.startswith("status "):
            return False
        with contextlib.suppress(ValueError):
            self._now = json.loads(line.removeprefix("status "))
        return True

    def _interrupt(self) -> None:
        """What is due stays so, and starts again when the computer is free."""
        if not self._doing or self._interrupted:
            return
        self._interrupted = True

        def stop() -> None:
            with contextlib.suppress(ProgramError):  # it has just ended
                self._programs.stop("upload")

        threading.Thread(target=stop, daemon=True).start()

    def _ended(self, code: int) -> None:
        task, now = self._doing, self._now
        self._doing = self._asked = ""
        self._looked = float("-inf")
        if code == 0 and now.get("state") == "done":
            # Interrupted as it ended: everything was sent, but something has changed since.
            if not self._interrupted:
                self.due = [one for one in self.due if one != task]
            self.sent[task] = now | {"at": round(time.time(), 1)}
            self.failed, self._tries = None, 0
            self._save()
        elif not self._interrupted:
            said = now if now.get("state") == "failed" else {"code": "crashed", "text": ""}
            self._fail(task, said, again=code == AGAIN)

    def _fail(self, task: str, said: dict[str, Any], again: bool) -> None:
        self.failed = {"task": task, "code": said["code"], "text": said["text"]}
        if again:
            self._again_at = self._clock() + PAUSES_S[min(self._tries, len(PAUSES_S) - 1)]
            self._tries += 1
        elif said["code"] == "login":
            self._refused = self._token = stored_login()  # until somebody logs in again
        else:
            self.due = [one for one in self.due if one != task]
        self._save()

    # ---------------------------------------------------------------- report

    def state(self, task: str) -> dict[str, Any]:
        working = bool(self._doing) and not self._interrupted
        return {
            "account": self._settings.account,
            "automatic": self.automatic,
            "login": self._token is not None and self._token != self._refused,
            "due": self.due,
            "why": "" if working else self.why,
            "again_s": max(round(self._again_at - self._clock()), 0),
            "doing": self._doing if working else "",
            "now": self._now if working else {},
            "sent": self.sent.get(task),
            "failed": self.failed,
        }

    def command(self, task: str) -> str:
        """For a terminal."""
        only = f" --only {shlex.quote(task)}" if task else ""
        return f"uv run scripts/policy.py upload{only}"

    def close(self) -> None:
        """What is due stays in the file. The program is ended with the others."""
        if self.due:
            print(f"not uploaded yet, the next console does it: {', '.join(self.due)}")
