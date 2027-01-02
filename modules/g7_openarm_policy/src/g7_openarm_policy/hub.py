"""Sends a dataset of publish.py to Hugging Face.

Everything changes in one commit, so whoever downloads it gets the old dataset or the new
one, never half of each. Files that are there already are not sent again, also when an
earlier attempt broke off. Sending never makes a private dataset public, only turn() does.
The login is the one of `hf auth login` on this computer; no token is ever read from a
setting, or printed.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from .convert import PARTS
from .publish import CARD, MARK

if TYPE_CHECKING:
    from huggingface_hub import HfApi

LOGIN = "uv run hf auth login"
ANEW = f"{LOGIN} --force"  # without it, a login that is there is kept, whatever it is worth
EMPTY = {".gitattributes", CARD}  # a repository that was only just made has nothing else


class NotSent(Exception):
    """``code``: what the console's page has words for. ``again``: it may work later."""

    def __init__(self, code: str, text: str, again: bool = False) -> None:
        super().__init__(text)
        self.code, self.again = code, again


@contextmanager
def _explained() -> Iterator[None]:
    """What Hugging Face's library raises, as NotSent."""
    import httpx
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

    try:
        yield
    except NotSent:
        raise
    except LocalTokenNotFoundError as e:
        raise NotSent("login", f"not logged in to Hugging Face: {LOGIN}") from e
    except HfHubHTTPError as e:
        status = e.response.status_code if e.response is not None else 0
        said = (e.server_message or str(e)).strip()
        if status == 401:
            raise NotSent("login", f"the login is no longer valid: {ANEW}") from e
        if status == 403:
            need = f"{ANEW}, with a token that may write"
            raise NotSent("forbidden", f"Hugging Face does not allow it: {said}. {need}") from e
        later = status >= 500 or status in (0, 408, 429)
        raise NotSent("refused", f"Hugging Face answered {status}: {said}", later) from e
    except (httpx.HTTPError, ConnectionError, TimeoutError, RuntimeError) as e:  # hf_xet's too
        raise NotSent("network", f"{type(e).__name__}: {e}", again=True) from e


def check_login(account: str) -> None:
    """Raises NotSent unless this computer may send to ``account``, as far as can be told."""
    from huggingface_hub import HfApi, get_token

    if get_token() is None:
        raise NotSent("login", f"not logged in to Hugging Face: {LOGIN}")
    with _explained():
        me = HfApi().whoami()
    names = [me["name"], *(one["name"] for one in me.get("orgs", []))]
    if account.lower() not in [name.lower() for name in names]:
        raise NotSent("account", f"logged in as {me['name']}, not as {account}: {ANEW}")


def files_of(folder: Path) -> dict[str, Path]:
    """What is sent: path there -> file here."""
    inside = [f for part in PARTS for f in sorted((folder / part).rglob("*")) if f.is_file()]
    return {f.relative_to(folder).as_posix(): f for f in (folder / CARD, folder / MARK, *inside)}


def _look(api: HfApi, repo: str) -> tuple[bool, set[str]]:
    """Whether it is private, and its files. Raises NotSent where it is not one of ours."""
    private = bool(api.repo_info(repo, repo_type="dataset").private)
    there = set(api.list_repo_files(repo, repo_type="dataset"))
    if there - EMPTY and MARK not in there:
        raise NotSent("taken", f"{repo} is there already and holds something else")
    return private, there


def turn(repo: str, private: bool) -> None:
    """Makes a dataset that is there public or private, with everything in it."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi()
    with _explained():
        try:
            now, _ = _look(api, repo)
        except RepositoryNotFoundError as e:
            raise NotSent("missing", f"{repo} is not on Hugging Face") from e
        if now != private:
            api.update_repo_settings(repo, repo_type="dataset", private=private)


def send(folder: Path, repo: str, private: bool) -> tuple[str, bool]:
    """Makes the dataset ``repo`` on Hugging Face the same as ``folder``. The commit's id, and
    whether it is private: one that was so stays so."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api, here = HfApi(), files_of(folder)
    with _explained():
        try:
            hidden, there = _look(api, repo)
        except RepositoryNotFoundError:
            api.create_repo(repo, repo_type="dataset", private=private)
            hidden, there = private, set()
        if private and not hidden:  # before anything new is sent
            api.update_repo_settings(repo, repo_type="dataset", private=True)
            hidden = True
        gone = [path for path in there - here.keys() if path.partition("/")[0] in PARTS]
        changes: list[CommitOperationAdd | CommitOperationDelete] = []
        changes += [CommitOperationDelete(path_in_repo=path) for path in sorted(gone)]
        changes += [CommitOperationAdd(path, str(file)) for path, file in here.items()]
        count = sum(path.endswith(".parquet") for path in here)
        done = api.create_commit(
            repo, changes, commit_message=f"{count} episodes", repo_type="dataset"
        )
    return done.oid, hidden


def address(repo: str) -> str:
    return f"https://huggingface.co/datasets/{repo}"
