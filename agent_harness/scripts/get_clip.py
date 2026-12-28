"""Install the three optional CLIP files into a chosen local directory."""

import argparse
import shutil
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen

from agent_harness.manipulation.semantic import FILES

REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        path = args.directory / name
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            sub = "onnx/" if name.endswith(".onnx") else ""
            url = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}/{sub}{name}"
            with urlopen(url, timeout=120) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            with partial.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError(f"checksum error on {name}")
            partial.rename(path)
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"wrong local file {name}")
        print("verified", name)


if __name__ == "__main__":
    main()
