"""Download the instrument response curves that common.py reads into data/bands/.

Kepler: Van Cleve 2009, Kepler Instrument Handbook (high-resolution response).
TESS: Vanderspek 2020, response function v2.0.
Spitzer IRAC: IRSA calibration files, channels 1-4, electrons per photon.
CFHT WIRCam Ks has no curve here; common.py uses a top-hat over 1.98-2.36 um.
Each file is checked against the SHA-256 of the copy the published run used; a mismatch stops the run.
"""
import hashlib
import os
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

DEST = Path(__file__).resolve().parent.parent / "data" / "bands"
IRAC = "https://irsa.ipac.caltech.edu/data/SPITZER/docs/irac/calibrationfiles/spectralresponse/"
FILES = {
    "https://keplergo.github.io/KeplerScienceWebsite/data/kepler_response_hires1.txt":
        "0e9d13f7b22af974923c433bdaacb950d3f5eac1e54b814617fe71f3bf648eb4",
    "https://heasarc.gsfc.nasa.gov/docs/tess/data/tess-response-function-v2.0.csv":
        "0751093d8e3384719ead1d1e82bc6423d97c52e602d80fa11176112d0b541928",
    f"{IRAC}080924ch1trans_full.txt": "4d57bdec204c3b31a5508401fa1fb99eb2523ac520d483a08f60b4eee2431e04",
    f"{IRAC}080924ch2trans_full.txt": "995a4dc4e214a26f7b6341cefa98429fa6d62ec5c5562f438d3e2ecc0bcf7b5e",
    f"{IRAC}080924ch3trans_full.txt": "c9cabaeb073123a75de625a99fda35f3d759817dbad620e22a8bae8bb3742226",
    f"{IRAC}080924ch4trans_full.txt": "7bf2a6f589ac7220e5737101a0d7b59d1609e994eb8dbc0c7e0ac2e91a2243da",
}

# uv's standalone Python lacks the CA chain IRSA serves; certifi's bundle has it
CTX = ssl.create_default_context(cafile=certifi.where())
DEST.mkdir(parents=True, exist_ok=True)
for url, sha in FILES.items():
    out = DEST / url.rsplit("/", 1)[1]
    if not out.exists():
        with urllib.request.urlopen(url, context=CTX, timeout=60) as r:
            part = out.with_name(out.name + ".part")
            part.write_bytes(r.read())
        os.replace(part, out)                     # a killed download never leaves a file that looks complete
        print(f"fetch {out.name} ({out.stat().st_size} bytes)")
    got = hashlib.sha256(out.read_bytes()).hexdigest()
    if got != sha:
        sys.exit(f"{out.name}: SHA-256 {got} differs from the published run's {sha}; the upstream file changed")
    print(f"ok    {out.name}")
