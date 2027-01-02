"""The trials of a task to Hugging Face, and back on the computer that trains. Nothing here
leaves this computer: fake_hub.py answers the library."""

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pytest
from demo_trials import trial
from fake_hub import TOKEN, Hub

from g7_openarm_monitor.task import demo
from g7_openarm_monitor.task.server import KEY_HEADER
from g7_openarm_optitrack.kinematics import TcpKinematics
from g7_openarm_policy import publish
from g7_openarm_policy.evaluate import Dataset

ROOT = Path(__file__).parents[3]
NUT = "Turn the nut onto the bolt."
NAME = "g7-openarm-turn-the-nut-onto-the-bolt"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Four trials of one task, and one of another."""
    out, kinematics = tmp_path_factory.mktemp("recorded"), TcpKinematics()
    for i in range(4):
        cameras = ("head",) if i != 2 else ()  # the camera failed once
        name = f"nut-20270101-10000{i}"
        trial(out, name, kinematics, 4.0, task=NUT, cameras=cameras, seed=i)
    trial(out, "cup-20270101-090000", kinematics, 4.0, task="把杯子放到盤子上", cameras=("head",))
    return out


@pytest.fixture
def recordings(recorded, tmp_path):
    return Path(shutil.copytree(recorded, tmp_path / "recordings"))


@pytest.fixture
def hub():
    one = Hub()
    yield one
    one.close()


@pytest.fixture
def run(tmp_path, hub, recordings):
    """`policy.py upload` in a folder of its own, as the console starts it."""
    (tmp_path / "console.toml").write_bytes((ROOT / "console.toml").read_bytes())

    def upload(*more, token=TOKEN, code=0):
        env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
        env |= {"HF_ENDPOINT": hub.address, "HF_HOME": str(tmp_path / "hf")}
        env |= {"HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        env |= {"HF_TOKEN": token} if token else {}
        command = [sys.executable, ROOT / "scripts/policy.py", "upload", recordings]
        if more[:1] == ("visibility",):
            command, more = command[:2], more
        command += [*more, "--console", "--account=me"]
        done = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
        assert done.returncode == code, done.stdout + done.stderr
        assert "%|" not in done.stdout + done.stderr  # progress bars would fill the page
        said = [line for line in done.stdout.splitlines() if line.startswith("status ")]
        return [json.loads(line.removeprefix("status ")) for line in said]

    upload.env = {"HF_ENDPOINT": hub.address, "HF_HOME": str(tmp_path / "other")}
    upload.env |= {"HF_HUB_DISABLE_XET": "1", "HF_TOKEN": TOKEN}
    return upload


def episodes(dataset):
    """How many there are. Each has a picture for every step."""
    one = Dataset(dataset)
    for i in range(len(one.episodes)):
        for camera in one.cameras:
            film = cv2.VideoCapture(str(one.video(i, camera)))
            assert film.get(cv2.CAP_PROP_FRAME_COUNT) == len(one.numbers(i)[0]) > 30
    return len(one.episodes)


def test_every_task_has_a_name_of_its_own():
    assert publish.dataset_name(NUT) == publish.dataset_name("turn the nut onto the bolt") == NAME
    long = "put the towel into the box and " * 4
    tasks = ("倒水", "插孔", "A倒水", long + "close", long + "go")
    names = {publish.dataset_name(task) for task in tasks}
    assert len(names) == 5
    for name in names:
        assert len(name) < 90 and name.isascii() and "--" not in name and name[-1] != "-"


def test_trials_are_told_apart_by_task_and_sorted_by_time(recordings):
    (recordings / "broken-20270101-120000.npz").write_bytes(b"half a file")
    (recordings / ".nut-20270101-130000.npz").write_bytes(b"being written")
    found = publish.by_task(sorted(recordings.glob("*.npz"), reverse=True))
    assert {task: len(files) for task, files in found.items()} == {NUT: 4, "把杯子放到盤子上": 1}
    assert [f.stem[-1] for f in found[NUT]] == ["0", "1", "2", "3"]


def test_only_new_trials_are_packed_and_none_changes_sides(recordings, tmp_path, monkeypatch):
    packed, real = [], publish.write_video
    monkeypatch.setattr(
        publish, "write_video", lambda source, *more: packed.append(source) or real(source, *more)
    )
    files = publish.by_task(sorted(recordings.glob("*.npz")))[NUT]
    folder = tmp_path / "datasets" / NAME
    first = publish.make(files[:2], folder)
    assert first["train"] == [files[0].stem, files[1].stem] and first["holdout"] == []
    assert first["cameras"] == ["head"] and len(packed) == 2
    (folder / publish.MARK).write_text(
        json.dumps(first | {"train": [files[0].stem], "holdout": [files[1].stem]})
    )
    again = publish.make(files, folder)
    assert again["train"] == [files[0].stem, files[3].stem]
    assert again["holdout"] == [files[1].stem] and len(packed) == 3
    assert "no video" in again["left_out"][files[2].stem]
    assert episodes(folder / "train") == 2 and episodes(folder / "holdout") == 1
    gone = publish.make([files[0], files[3]], folder)
    assert gone["holdout"] == [] and not (folder / "holdout").exists() and len(packed) == 3
    assert len([*(folder.parent / ".films").iterdir()]) == 2
    with pytest.raises(ValueError, match="no trial"):
        publish.make([files[2]], folder, cameras=("head",))
    assert (folder / "train").exists()  # the one before stays
    (tmp_path / "datasets" / "mine").mkdir()
    (tmp_path / "datasets" / "mine" / "letter.txt").write_text("x")
    with pytest.raises(ValueError, match="not touched"):
        publish.make(files, tmp_path / "datasets" / "mine")


def test_a_task_is_sent_and_trained_on_elsewhere(run, hub, recordings, tmp_path):
    said = run(f"--only={NUT}")
    assert [one["state"] for one in said] == [*["converting"] * 4, "sending", "done"]
    done = said[-1]
    assert done["repo"] == f"me/{NAME}" and done["trials"] == 3
    assert done["url"] == f"https://huggingface.co/datasets/me/{NAME}"
    assert list(done["left_out"]) == ["nut-20270101-100002"]
    assert hub.private == {f"me/{NAME}": False}  # the other task is not sent
    assert done["visibility"] == "public"
    there, here = hub.files(done["repo"]), tmp_path / "datasets" / NAME
    files = [f for f in here.rglob("*") if f.is_file()]
    copies = {f.relative_to(here).as_posix(): f.read_bytes() for f in files}
    assert {k: v for k, v in there.items() if k != ".gitattributes"} == copies
    assert f"--data me/{NAME}" in there["README.md"].decode()

    # The computer that trains has only GR00T's folder of this repository.
    code = "import sys, g7_data; print(*g7_data.prepare(sys.argv[1:]), sep='\\n')"
    gr00t = ROOT / "modules/g7_openarm_policy/gr00t"

    def prepare(*names):
        env = os.environ | run.env | {"PYTHONPATH": str(gr00t)}
        env.pop("G7_CAMERAS", None)
        command = [sys.executable, "-c", code, *names]
        return subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True)

    got = prepare(done["repo"], str(here / "train"))
    assert got.returncode == 0, got.stderr
    *_, cameras, fetched, folder = got.stdout.splitlines()
    assert cameras == "cameras: head" and folder == str(here / "train")
    assert sorted(f.relative_to(fetched) for f in Path(fetched).rglob("*")) == sorted(
        f.relative_to(here / "train") for f in (here / "train").rglob("*")
    )
    assert episodes(Path(fetched)) == 3
    for wrong, why in (("me/nothing", "hf auth login"), ("datasets/no/train", "is not here")):
        got = prepare(wrong)
        assert got.returncode == 1 and why in got.stderr

    # Nothing has changed: nothing is sent, and there is no new version.
    sent = len(hub.sent)
    assert run(f"--only={NUT}")[-1]["commit"] == done["commit"]
    assert len(hub.sent) == sent and len(hub.versions[done["repo"]]) == 2
    # One is thrown away: it leaves the dataset, and only what moved up is sent.
    (recordings / "nut-20270101-100000.npz").unlink()
    assert run(f"--only={NUT}")[-1]["trials"] == 2
    films = [name for name in hub.files(done["repo"]) if name.endswith(".mp4")]
    assert len(films) == 2


def test_why_nothing_was_sent(run, hub, tmp_path):
    def why(*more, code=1, **how):
        *_, last = run(f"--only={NUT}", *more, code=code, **how)
        assert last["state"] == "failed" and last["text"]
        return last["code"]

    assert why(token=None) == why(token="hf_an_old_one") == "login"
    assert not (tmp_path / "datasets" / NAME).exists()  # told before the work
    hub.account = "somebody"
    assert why() == "account"
    hub.account = "me"
    hub.add(f"me/{NAME}", {"data.csv": b"1"})
    assert why() == "taken"
    hub.add(f"me/{NAME}", {"README.md": b""})
    hub.down = True
    assert why(code=75) == "refused"
    hub.close()
    assert why(code=75) == "network"
    assert run("--only=pour", code=1)[-1]["code"] == "empty"
    assert hub.files(f"me/{NAME}") == {"README.md": b""}


def test_only_the_person_makes_a_private_dataset_public(run, hub):
    repo = f"me/{NAME}"
    assert run(f"--only={NUT}", "--visibility=private")[-1]["visibility"] == "private"
    assert run(f"--only={NUT}")[-1]["visibility"] == "private" and hub.private[repo]
    here = f"--only={NUT}"
    assert run("visibility", "public", here) == [{"state": "turned", "visibility": "public"}]
    assert not hub.private[repo]
    assert run("visibility", "private", here)[-1]["visibility"] == "private"
    assert hub.private[repo] and run("visibility", "private", here)  # as it is already
    assert run("visibility", "public", "--only=pour", code=1)[-1]["code"] == "missing"
    # Somebody has made it public there, and private is wanted: nothing new is sent before.
    hub.private[repo] = False
    assert run(f"--only={NUT}", "--visibility=private")[-1]["visibility"] == "private"
    assert hub.private[repo]
    hub.add("me/mine", {"data.csv": b"1"})
    assert run("visibility", "public", "--name=mine", code=1)[-1]["code"] == "taken"
    assert hub.private["me/mine"]


def test_what_everybody_can_read_says_nothing_about_the_lab(run, hub, recordings, tmp_path):
    """Only the task, the trials' names and what the arms and cameras did."""
    name = "nut-20270101-100008"
    noted = trial(recordings, name, TcpKinematics(), 4.0, task=NUT, cameras=("head",), seed=8)
    noted.meta["note"] = "a private note"
    noted.save(recordings / f"{name}.npz")
    broken = "nut-20270101-100009"
    trial(recordings, broken, TcpKinematics(), 4.0, task=NUT, cameras=("head",), seed=9)
    (recordings / "video" / broken / "head.mp4").write_text("x")
    done = run(f"--only={NUT}")[-1]
    assert broken in done["left_out"]
    assert name in hub.files(done["repo"])["g7_dataset.json"].decode()
    private = (str(tmp_path), str(Path.home()), "a private note", "/home/", TOKEN)
    for path, data in hub.files(done["repo"]).items():
        for words in private:
            assert words.encode() not in data, (path, words)


def test_the_copy_alone_needs_no_login(run, hub, tmp_path):
    run(f"--only={NUT}", "--keep-here", token=None)
    assert (tmp_path / "datasets" / NAME / "README.md").exists() and not hub.versions


def test_several_tasks_are_never_mixed(run, hub):
    assert run(code=1) == [] and not hub.versions


def test_a_session_on_the_page_ends_on_hugging_face(tmp_path):
    """The real console, recorder, camera program and upload with a pretended robot."""
    for name in ("config.toml", "contact_data.toml", "console.toml", "scripts", "modules"):
        (tmp_path / name).symlink_to(ROOT / name)
    (made,), _ = demo.recordings(["free"], 3, ROOT / "contact_data.toml", jobs=1)
    made.save(tmp_path / "source.npz")
    hub = Hub("ethanCSL")  # as in console.toml
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    env |= {"HF_ENDPOINT": hub.address, "HF_HOME": str(tmp_path / "hf"), "HF_TOKEN": TOKEN}
    env |= {"HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": "1"}
    live = ROOT / "modules/g7_openarm_monitor/tests/run_live.py"
    run = [sys.executable, "-u", live, "91", "92", "console", "--port", "0"]
    fake = ROOT / "modules/g7_openarm_contact/tests/fake_dds.py"
    page = subprocess.Popen(run, cwd=tmp_path, stdout=subprocess.PIPE, text=True, env=env)
    robot = None
    try:
        lines = iter(page.stdout.readline, "")
        port, key = next(m.groups() for x in lines if (m := re.search(r":(\d+)/#key=(\S+)", x)))
        robot = subprocess.Popen(
            [sys.executable, fake, tmp_path / "source.npz", "91", "92", "60"], env=env
        )

        def ask(method, path, **asked):
            connection = http.client.HTTPConnection("127.0.0.1", int(port), timeout=20)
            connection.request(method, path, json.dumps(asked), {KEY_HEADER: key})
            return connection.getresponse()

        def until(what, seconds=40.0):
            """Until the console says so."""
            end, stream = time.monotonic() + seconds, ask("GET", "/events")
            for line in iter(stream.readline, b""):
                assert time.monotonic() < end, "timed out"
                if line == b"event: console\n":
                    said = json.loads(stream.readline().removeprefix(b"data: "))
                    if what(said):
                        return said
            raise AssertionError("the console is gone")

        assert ask("POST", "/do", action="start", program="cameras").status == 200
        until(lambda s: [c["state"] for c in (s["cameras"] or {}).values()] == ["ok"] * 3)
        until(lambda s: s["programs"]["recorder"]["state"] == "running")
        begin = {"trials": 1, "trial_s": 4, "reset_s": 0, "task": NUT}
        assert ask("POST", "/do", action="begin", settings=begin).status == 200
        sent = until(lambda s: s["upload"]["sent"] or s["upload"]["failed"])["upload"]
        assert sent["failed"] is None and sent["due"] == [] and sent["sent"]["trials"] == 1
        there = hub.files(f"ethanCSL/{NAME}")
        films = [name for name in there if name.endswith(".mp4")]
        assert len(films) == 3 and hub.private == {f"ethanCSL/{NAME}": False}
        choice = {"what": "visibility", "visibility": "private"}
        assert ask("POST", "/do", action="upload", **choice).status == 200
        until(lambda s: s["upload"]["there"] == "private")
        assert hub.private == {f"ethanCSL/{NAME}": True}
        # Thrown away on the page: nothing is left to train on, which is told.
        trial = until(lambda s: s["trials"])["trials"][0]["trial"]
        assert ask("POST", "/do", action="keep", trial=trial, kept=False).status == 200
        assert until(lambda s: s["upload"]["failed"])["upload"]["failed"]["code"] == "empty"
    finally:
        if robot:
            robot.kill()
            robot.wait()
        page.send_signal(2)
        page.wait(30)
        hub.close()
    assert page.returncode == 0
