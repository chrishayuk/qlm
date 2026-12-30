"""From what `cargo build --message-format=json` said on standard input: the rustc arguments, one on a line, that compile
a program against the libraries of that build. Each library's digest is added to the file named first."""

import json
from pathlib import Path
import sys

from frozen import require, sha

WANTED = ("qlm_block", "serde_json", "rayon")
LIBRARIES = {".rlib", ".rmeta", ".dylib", ".so"}


def main(inputs):
    folders, found = set(), {name: [] for name in WANTED}
    for made in map(json.loads, sys.stdin):
        if made["reason"] != "compiler-artifact":
            continue
        files = [f for f in map(Path, made["filenames"]) if f.suffix in LIBRARIES]
        folders.update(f.parent for f in files)
        if made["target"]["name"] in found:
            found[made["target"]["name"]] += [f for f in files if f.suffix == ".rlib"]
    for folder in sorted(folders):
        print("-L", f"dependency={folder}", sep="\n")
    with inputs.open("a") as out:
        for name, files in found.items():
            require(len(files) == 1, f"expected one release library for {name}: {files}")
            print("--extern", f"{name}={files[0]}", sep="\n")
            print(sha(files[0]), files[0], sep="  ", file=out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
