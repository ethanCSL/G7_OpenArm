"""When what was collected is sent, and when not. Nothing is sent here: the program that does
it is a pretended one."""

import json
from pathlib import Path

import pytest

from g7_openarm_monitor import arrival
from g7_openarm_monitor.task import settings, uploads
from g7_openarm_monitor.task.session import SessionError
from g7_openarm_monitor.task.settings import UploadSettings
from g7_openarm_monitor.task.uploads import AGAIN, PAUSES_S, SETTLED_S, Uploads

ROOT = Path(__file__).parents[3]
DONE = {"state": "done", "repo": "me/x", "url": "https://x", "trials": 3, "left_out": {}}
DONE["visibility"] = "public"


class Programs:
    """As far as Uploads needs them."""

    def __init__(self):
        self.started, self.asked, self.code, self.stopped = [], [], None, 0
        self.arms, self.elsewhere = None, False  # the arms' mode where the page started them

    def upload(self, arguments, on_line):
        *self.asked, only = arguments
        self.started.append(only.removeprefix("--only="))
        self.code, self.say = None, lambda **said: on_line(f"status {json.dumps(said)}")

    def ended(self, name):
        return self.code

    def stop(self, name):
        self.stopped += 1
        self.code = -15

    def outside(self, name):
        return self.elsewhere

    def running(self, name):
        return self.arms is not None

    def arms_now(self):
        return {"mode": self.arms} if self.arms else None


class Trials:
    def __init__(self, folder):
        self.folder, self.list = folder, []

    def add(self, task, films=True):
        name = f"{task}-{len(self.list)}"
        self.list.append({"trial": name, "task": task, "kept": True, "videos": {"head": 1.0}})
        if films:
            self.film(name)

    def film(self, name):
        (self.folder / "video" / name).mkdir(parents=True)
        for end in ("mp4", "csv"):
            (self.folder / "video" / name / f"head.{end}").write_text("x")


class Lab:
    def __init__(self, folder):
        self.now, self.token = 0.0, "one"
        self.folder, self.trials, self.cameras = folder, Trials(folder), None
        self.resting = True
        self.open()

    def open(self, **more):
        self.programs = Programs()
        wanted = UploadSettings(**{"account": "me", "visibility": "public"} | more)
        self.uploads = Uploads(wanted, self.programs, self.trials, self.folder, lambda: self.now)

    def wait(self, seconds=3.0):
        for _ in range(round(seconds / 0.5)):
            self.now += 0.5
            self.uploads.step(self.resting, self.cameras)
        return self.state()

    def state(self, task="nut"):
        return self.uploads.state(task)

    def collect(self, task="nut", **more):
        self.trials.add(task, **more)
        self.uploads.finished(task, 1)
        return self.wait()

    def act(self, what, task="nut"):
        self.uploads.act(what, task, self.resting)

    def choose(self, visibility, task="nut"):
        self.uploads.act("visibility", task, self.resting, visibility)
        return self.state(task)

    def send(self, visibility):
        """Collected and sent, and it is that there."""
        self.collect()
        return self.ends(**DONE | {"visibility": visibility})

    def ends(self, ended=0, **said):
        self.programs.say(**(said or DONE))
        self.programs.code = ended
        return self.wait(0.5)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    one = None
    monkeypatch.setattr(uploads, "stored_login", lambda: one.token if one else "one")
    one = Lab(tmp_path)
    return one


def test_a_task_is_sent_once_when_its_session_has_ended(lab):
    assert lab.wait()["doing"] == "" and not lab.programs.started
    assert lab.collect()["doing"] == "nut"
    lab.programs.say(state="converting", done=1, of=3)
    assert lab.wait()["now"] == {"state": "converting", "done": 1, "of": 3}
    state = lab.ends()
    assert state["sent"]["trials"] == 3 and state["sent"]["at"] > 0
    assert not state["due"] and not state["doing"] and not state["failed"]
    lab.wait(60)
    assert lab.programs.started == ["nut"]


def test_nothing_is_sent_for_a_session_without_a_trial_or_a_task(lab):
    lab.uploads.finished("nut", 0)
    assert not lab.wait()["due"]
    lab.uploads.finished("", 2)
    assert lab.wait()["failed"]["code"] == "no_task"
    assert not lab.programs.started


def test_it_waits_for_the_arms_and_is_interrupted_by_them(lab):
    lab.programs.arms = "TRACKING"
    assert lab.collect()["why"] == "arms"
    lab.programs.arms = "HOLD"
    assert lab.wait()["doing"] == "nut"
    lab.programs.arms = "TRACKING"
    state = lab.wait()
    assert lab.programs.stopped == 1 and state["due"] == ["nut"] and state["why"] == "arms"
    assert state["failed"] is None
    lab.programs.arms = None
    lab.programs.elsewhere = True  # in another terminal: nobody knows what they do
    assert lab.wait()["why"] == "arms"
    lab.programs.elsewhere = False
    assert lab.wait()["doing"] == "nut" and len(lab.programs.started) == 2


def test_a_new_session_goes_first(lab):
    lab.collect()
    lab.resting = False
    assert lab.wait()["why"] == "busy" and lab.programs.stopped == 1
    lab.resting = True
    assert lab.collect()["doing"] == "nut"
    lab.ends()
    assert not lab.uploads.due


def test_videos_that_are_on_their_way_are_waited_for(lab):
    lab.cameras = {"problem": "", "copying": {"trials": ["nut-0"]}}
    lab.collect(films=False)
    assert lab.wait(120)["why"] == "videos"
    lab.trials.film("nut-0")
    assert lab.wait()["doing"] == "nut"
    lab.ends()
    # The one of the next trial is lost. Nothing is on its way: the others are sent.
    lab.cameras = {"problem": "", "copying": None}
    lab.now += SETTLED_S
    assert lab.collect(films=False)["doing"] == "nut"
    lab.ends()
    # Without the camera program they would never come: the person has to start it, or says so.
    lab.cameras = None
    lab.collect(films=False)
    assert lab.wait(120)["why"] == "videos"
    lab.act("now")
    assert lab.wait()["doing"] == "nut"


def test_it_is_tried_again_later_and_later(lab):
    lab.collect()
    for pause in (*PAUSES_S, PAUSES_S[-1]):
        state = lab.ends(AGAIN, state="failed", code="network", text="no route")
        assert state["failed"]["code"] == "network" and state["due"] == ["nut"]
        tries = len(lab.programs.started)
        state = lab.wait(pause - 2)
        assert state["why"] == "again" and len(lab.programs.started) == tries
        assert lab.wait(3)["doing"] == "nut"
    assert lab.ends()["failed"] is None


@pytest.mark.parametrize("said", [{"state": "failed", "code": "taken", "text": "x"}, {"state": 1}])
def test_what_would_fail_again_waits_for_the_person(lab, said):
    lab.collect()
    state = lab.ends(1, **said)
    assert state["failed"]["code"] == said.get("code", "crashed") and not state["due"]
    lab.wait(7200)
    assert lab.programs.started == ["nut"]
    lab.act("now")
    assert lab.wait()["doing"] == "nut"


def test_without_a_login_it_waits_for_one(lab):
    lab.token = None
    state = lab.collect()
    assert state["why"] == "login" and not state["login"]
    with pytest.raises(SessionError, match="hf auth login"):
        lab.act("now")
    lab.token = "old"
    assert lab.wait()["doing"] == "nut"
    state = lab.ends(1, state="failed", code="login", text="expired")
    assert lab.wait(3600)["why"] == "login" and state["due"] == ["nut"]
    lab.token = "new"
    assert lab.wait()["doing"] == "nut"


def test_a_trial_thrown_away_later_is_taken_out_there_too(lab):
    lab.uploads.changed("nut")  # it was never sent
    assert not lab.wait()["due"]
    lab.collect()
    lab.ends()
    lab.uploads.changed("nut")
    assert lab.wait()["doing"] == "nut"
    lab.uploads.changed("nut")  # and another one, while the first is under way
    lab.wait()
    assert lab.programs.stopped == 1 and len(lab.programs.started) == 3
    assert not lab.ends()["due"]


def test_what_is_due_outlives_the_console(lab, capsys):
    lab.resting = False
    lab.collect()
    lab.choose("private")
    lab.uploads.close()
    assert "nut" in capsys.readouterr().out
    lab.resting = True
    lab.programs.code = -15
    assert lab.wait()["failed"] is None  # it was ended with the console
    lab.open()
    assert lab.wait()["doing"] == "nut" and "--visibility=private" in lab.programs.asked
    lab.ends(**DONE | {"visibility": "private"})
    lab.open()
    state = lab.state()
    assert state["sent"]["repo"] == "me/x" and state["visibility"] == "private"
    assert not lab.uploads.due and lab.state("another")["visibility"] == "private"


def test_the_person_can_switch_it_off_and_stop_it(lab):
    lab.choose("off")
    assert not lab.collect()["due"]
    with pytest.raises(SessionError, match="不上傳"):
        lab.act("now")
    lab.choose("public")
    lab.act("now")
    assert lab.wait()["doing"] == "nut"
    lab.act("stop")
    state = lab.wait()
    assert lab.programs.stopped == 1 and not state["due"] and not state["failed"]
    lab.programs.arms = "TRACKING"
    with pytest.raises(SessionError, match="停住"):
        lab.act("now")
    with pytest.raises(SessionError, match="沒有"):
        lab.choose("friends")


# ---------------------------------------------------------- who sees it


def test_every_task_keeps_its_own_choice(lab):
    assert lab.state()["visibility"] == "public"  # console.toml's
    lab.resting = False
    lab.collect()
    lab.choose("private", task="pour")
    assert lab.state("new")["visibility"] == "private"  # what was chosen last
    assert lab.state("nut")["visibility"] == "public"  # it was collected before that
    lab.choose("off", task="")  # no task is filled in yet
    lab.collect("secret")
    lab.choose("public", task="pour")
    assert lab.state("secret")["visibility"] == "off" and lab.uploads.due == ["nut"]
    lab.resting = True
    lab.wait()
    assert lab.programs.asked == ["upload", str(lab.folder), "--visibility=public"]


def test_a_dataset_that_is_there_changes_at_once(lab):
    lab.send("public")
    lab.programs.arms, lab.resting = "TRACKING", False  # packs nothing, so it does not wait
    state = lab.choose("private")
    assert state["there"] == "public" and state["visibility"] == "private"
    assert lab.wait()["now"] == {"state": "turning", "visibility": "private"}
    assert lab.programs.asked == ["visibility", "private"]
    lab.choose("public")  # on second thoughts: what has begun is waited for, then undone
    lab.choose("private")
    lab.choose("public")
    assert lab.programs.stopped == 0
    state = lab.ends(state="turned", visibility="private")
    assert state["there"] == "private"
    assert lab.wait()["now"]["visibility"] == "public"
    state = lab.ends(state="turned", visibility="public")
    assert state["there"] == state["visibility"] == "public" and not state["doing"]
    started = len(lab.programs.started)
    lab.wait(60)
    assert len(lab.programs.started) == started


def test_what_was_sent_before_there_was_a_choice_is_private(lab):
    was = {"repo": "me/x", "url": "https://x", "trials": 3, "left_out": {}, "at": 1.0}
    old = {"automatic": True, "due": ["pour"], "sent": {"nut": was}, "failed": None}
    lab.uploads._file.parent.mkdir()
    lab.uploads._file.write_text(json.dumps(old))
    lab.open()
    assert lab.state()["there"] == lab.state()["visibility"] == "private"
    assert lab.state("new")["visibility"] == "public" and lab.wait()["doing"] == "pour"
    lab.uploads._file.write_text(json.dumps(old | {"automatic": False}))
    lab.open()
    assert lab.state("new")["visibility"] == "off" and lab.state()["visibility"] == "private"


def test_off_leaves_what_is_there(lab):
    lab.send("public")
    state = lab.choose("off")
    assert state["there"] == "public" and state["visibility"] == "off"
    lab.uploads.changed("nut")
    lab.collect()
    assert lab.programs.started == ["nut"]
    assert lab.choose("public")["visibility"] == "public"
    assert lab.wait()["doing"] == ""  # it is so already


def test_a_private_one_stays_private_until_the_person_says_otherwise(lab):
    """Sending never exposes one. uploads.json is new here, or somebody changed it there."""
    state = lab.send("private")
    assert lab.programs.asked[-1] == "--visibility=public" and lab.programs.started == ["nut"]
    assert state["visibility"] == state["there"] == "private" and state["sent"]["stays"]
    assert not lab.wait()["doing"] and lab.state("new")["visibility"] == "public"
    lab.choose("public")
    lab.wait()
    assert lab.programs.asked == ["visibility", "public"]
    state = lab.ends(state="turned", visibility="public")
    assert not state["sent"]["stays"]
    # Made private on Hugging Face's own page: the old choice is not carried out again.
    state = lab.send("private")
    assert state["visibility"] == "private" and not lab.wait()["doing"]


def test_a_choice_while_it_is_sent_for_the_first_time(lab):
    lab.collect()
    lab.programs.say(state="sending", trials=1, mb=2)
    lab.choose("private")  # by then it may be there already, for everybody
    state = lab.wait()
    assert lab.programs.stopped == 1 and lab.programs.asked == ["visibility", "private"]
    assert state["there"] == "public" and state["sent"] is None
    lab.ends(1, state="failed", code="missing", text="x")  # it was not
    state = lab.wait()
    assert lab.programs.asked[-1] == "--visibility=private" and not state["failed"]
    state = lab.ends(**DONE | {"visibility": "private"})
    assert state["visibility"] == "private" and not state["due"]


def test_a_choice_interrupts_another_tasks_upload(lab):
    lab.send("public")
    lab.collect("pour")
    assert lab.state()["doing"] == "pour"
    lab.choose("private")
    assert lab.wait()["now"]["state"] == "turning" and lab.programs.stopped == 1
    lab.ends(state="turned", visibility="private")
    assert lab.wait()["doing"] == "pour"


def test_a_change_that_fails_is_told_as_such(lab):
    lab.send("private")
    lab.choose("public")
    lab.wait()
    state = lab.ends(AGAIN, state="failed", code="network", text="no route")
    assert state["failed"]["turn"] == "public" and lab.wait(1)["why"] == "again"
    assert lab.wait(PAUSES_S[0])["doing"] == "nut"
    state = lab.ends(1, state="failed", code="forbidden", text="no")
    assert state["failed"]["turn"] == "public" and state["visibility"] == "private"
    assert not lab.wait()["doing"]
    lab.token = None
    lab.wait()
    assert lab.choose("public")["failed"] is None
    assert lab.wait()["why"] == "login" and not lab.state()["doing"]


def test_without_an_account_nothing_is_ever_sent(lab):
    lab.open(account="")
    assert not lab.collect()["due"] and not lab.programs.started
    with pytest.raises(SessionError, match=r"console\.toml"):
        lab.act("now")


def test_console_toml_names_the_account(as_written, tmp_path):
    assert as_written(ROOT / "console.toml").upload == UploadSettings("ethanCSL", "public")
    assert settings.load(ROOT / "console.toml").upload.account == ""  # in every test
    text = (ROOT / "console.toml").read_text(encoding="utf-8")
    for old, new in (('"ethanCSL"', '"a/../b"'), ('"public"\n', '"everybody"\n')):
        (tmp_path / "console.toml").write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match="upload"):
            as_written(tmp_path / "console.toml")


def test_the_login_is_read_without_asking_anybody(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(tmp_path / "token"))
    assert uploads.stored_login() is None
    (tmp_path / "token").write_text("one\n")
    assert uploads.stored_login() == "one"


def test_the_lab_check_tells_who_is_logged_in(monkeypatch):
    import huggingface_hub

    me = {"name": "Me", "orgs": [{"name": "lab"}]}
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "x")
    monkeypatch.setattr(huggingface_hub.HfApi, "whoami", lambda self: me)

    def level(account):
        (found,) = arrival.hugging_face({"account": account})
        return found.level

    assert level("me") == level("lab") == level("") == arrival.GOOD
    assert level("somebody") == arrival.UNSURE
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    assert level("me") == arrival.UNSURE
