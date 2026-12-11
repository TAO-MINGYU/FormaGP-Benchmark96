"""Fetch the fixed upstream source releases used by the Operon build recipe."""
import json
from pathlib import Path
import sys
from urllib.request import urlretrieve

root = Path(__file__).resolve().parent
target = Path(sys.argv[1])
for source in json.loads((root / "dependencies.json").read_text()):
    urlretrieve(source["url"], target / (source["name"] + ".tar.gz"))
