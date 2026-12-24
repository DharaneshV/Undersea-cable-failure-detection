"""Fetch the six pinned CSVs used by python -m benchmarks.field."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1] / "datasets" / "external_research"
BRISTOL = (
    "https://media.githubusercontent.com/media/hpn-bristol/"
    "Open-Source-Data-for-Multi-Domain-Network-Monitoring-and-Sensing-in-Optical-and-Wireless-Networks/"
    "cc35a13cb65c535593f037f2d3712f2692ed5940/OTN%20Monitoring%20Data_one_month/"
)
ALIBABA = (
    "https://raw.githubusercontent.com/alibaba/alibaba-cloud-transport-system/"
    "16e448c6f9fdbe7072a92568acf8bfa517a3167f/data/"
)
SOURCES = {
    "bristol": (BRISTOL, {
        "ADVA_onemonth_15minsampling.csv": "8167dd542ae6f270275e204ecb595ebfda179daf788de8cb3d7ed1d38a225db4",
        "Ciena_onemonth_15minsampling.csv": "6ba06604640d9b8be71bf0cce6fa13b67b33fb06218ab2262e8637704773f7f7",
        "Voyager_onemonth_15minsampling.csv": "9cc61219ee29f48975257a0a556e6c69b12fa0af17552a0984b5a9abb5d78608",
    }),
    "alibaba/data": (ALIBABA, {
        "ocm.csv": "f3d32014da8d2c436b1091a6ce337b2a827c3cfa35351c35e9cb3275690a262e",
        "performance_elec.csv": "aaf2989716af1986e0b35831c866d9da6445e55ba4de37ca788331d3da03ffbf",
        "performance_optical.csv": "795185e2451aa9d5f25622a73c7b97088b96f1b3790a15c2332e38d7798068f4",
    }),
}


def fetch(path, url, expected):
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local file differs from the pinned dataset. Check {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {url}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        temp_path.write_bytes(data)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    for folder, (base, files) in SOURCES.items():
        for filename, digest in files.items():
            fetch(ROOT / folder / filename, base + filename, digest)
            print("Verified", filename)
