"""Check out a locked Git dependency for an editable, patched or recursive build."""

import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import tomllib


def checkout(name, extra, destination):
    with Path(__file__).with_name("uv.lock").open("rb") as f:
        packages = tomllib.load(f)["package"]
    project = next(p for p in packages if p["name"] == "verl-ascend")
    dep = next(d for d in project["optional-dependencies"][extra] if d["name"] == name)
    # uv omits source on edges that have just one possible target.
    (package,) = [p for p in packages if p["name"] == name and ("source" not in dep or dep["source"] == p["source"])]
    url = urlsplit(package["source"]["git"])
    repo = url._replace(query="", fragment="").geturl()

    def git(*args):
        subprocess.run(["git", "-C", destination, *args], check=True, stdout=sys.stderr)

    Path(destination).mkdir()
    git("init")
    git("remote", "add", "origin", repo)
    git("fetch", "--depth=1", "origin", url.fragment)
    git("checkout", "--detach", url.fragment)
    # Shallow checkouts by SHA lack the tags setuptools-scm uses for versioning.
    print(package["version"])
    if name == "vllm-ascend":
        git("submodule", "update", "--init", "--recursive")


if __name__ == "__main__":
    checkout(*sys.argv[1:])
