"""For every test here: these may run on the lab's computers, where console.toml names the real
robot computer, and which are logged in to Hugging Face. No test may reach either."""

from dataclasses import replace

import pytest

from g7_openarm_monitor.task import settings

_load = settings.load


def _alone(*args):
    loaded = _load(*args)
    robot, upload = replace(loaded.robot, ssh=""), replace(loaded.upload, account="")
    return replace(loaded, robot=robot, upload=upload)


settings.load = _alone  # also for fixtures that live longer than one test


@pytest.fixture
def as_written():
    return _load
