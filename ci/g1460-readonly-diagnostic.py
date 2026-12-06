"""Read one already sealed checkpoint; emit no private identifiers, bytes or values."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
import urllib.error
import zipfile

import release_handoff as handoff

RUN = 47660950910
WORKFLOW = "e5cff9e77c8848306b2d6c39711e8dc5dd1d9e41"
GENERATION = 1460
ROOT = "bootstrap-g1460"
SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
PARTS = {"battle", "draft", "selection", "values"}
LIMIT = 160 * 1024 * 1024
PHASE = "private-repository"

def require(value):
    if not value:
        raise ValueError("integrity check")

def sha(value):
    return hashlib.sha256(value).hexdigest()

def bad_float(_):
    raise ValueError("nonfinite JSON")

def read_json(raw):
    return json.loads(raw, parse_constant=bad_float)

def get_json(path):
    with handoff.request(handoff.API + path) as response:
        data = response.read((4 << 20) + 1)
    require(len(data) <= (4 << 20))
    return read_json(data)

def private_file(commit, path):
    require(SHA1.fullmatch(commit) and path in {"launch.json", "index.json", "report.json"})
    source = get_json("/git/commits/" + commit)
    require(source["sha"] == commit and SHA1.fullmatch(source["tree"]["sha"]))
    tree = get_json("/git/trees/" + source["tree"]["sha"])
    require(tree["truncated"] is False)
    matching = [item for item in tree["tree"] if item["path"] == path]
    require(len(matching) == 1)
    meta = matching[0]
    require(meta["type"] == "blob" and meta["mode"] == "100644" and SHA1.fullmatch(meta["sha"]))
    obj = get_json("/git/blobs/" + meta["sha"])
    require(obj["encoding"] == "base64" and obj["sha"] == meta["sha"])
    raw = base64.b64decode("".join(obj["content"].split()), validate=True)
    require(len(raw) == obj["size"] == meta["size"])
    actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    require(actual == obj["sha"])
    return raw

def inspect_zip(data):
    # Integrity only: no unpickling or optimizer/model execution.
    from io import BytesIO
    with zipfile.ZipFile(BytesIO(data)) as z:
        infos = z.infolist()
        require(0 < len(infos) < 20000 and len({x.filename for x in infos}) == len(infos))
        require(sum(x.file_size for x in infos) <= LIMIT and z.testzip() is None)

def finite(value):
    if isinstance(value, list):
        return all(finite(x) for x in value)
    if isinstance(value, dict):
        return all(finite(x) for x in value.values())
    return not isinstance(value, float) or math.isfinite(value)

def inspect_archive(path, report):
    with tarfile.open(path, "r:gz") as tar:
        members = {}
        total = 0
        for entry in tar:
            require(len(members) < 1024 and (entry.isfile() or entry.isdir()))
            name = PurePosixPath(entry.name)
            require(not name.is_absolute() and ".." not in name.parts and name.parts[0] == ROOT)
            if entry.isfile():
                relative = "/".join(name.parts[1:])
                require(relative and relative not in members and 0 <= entry.size <= LIMIT)
                members[relative] = entry
                total += entry.size
                require(total <= LIMIT)

        def get(name):
            require(name in members)
            with tar.extractfile(members[name]) as data:
                return data.read()

        pins = {}
        for line in get("file-pins.sha256").decode("ascii").splitlines():
            digest, relative = line.split("  ", 1)
            require(SHA256.fullmatch(digest) and relative not in pins)
            pins[relative] = digest
        require(set(pins) == set(members) - {"file-pins.sha256"})
        for key, digest in pins.items():
            require(sha(get(key)) == digest)

        checkpoint = get("checkpoint-g0.pt")
        ck_index = read_json(get("checkpoint-index.json"))
        gen = read_json(get("generation-manifest.json"))
        require(gen["generation"] == ck_index["generation"] == GENERATION)
        require(ck_index["completed_steps"] == 0)
        require(sha(checkpoint) == ck_index["sha256"] == report["finalBootstrapSha256"])
        inspect_zip(checkpoint)

        manifests = {}
        for family, binding in [("actor", "main_sha256"), ("magnet", "magnet_sha256")]:
            raw = get(f"{family}/manifest.json")
            manifest = read_json(raw)
            require(sha(raw) == gen[binding] and set(manifest["files"]) == PARTS)
            for name, digest in manifest["files"].items():
                raw_model = get(f"{family}/{name}.json")
                require(sha(raw_model) == digest and finite(read_json(raw_model)))
            manifests[family] = manifest
        require(manifests["actor"]["generation"] == GENERATION)
        require(manifests["actor"]["files"] == report["actorFiles"])
        require(gen["main_sha256"] == report["actorManifestSha256"])

def run():
    global PHASE
    handoff.ensure_private()
    PHASE = "launch-pin"
    lines = Path("ci/g700-rich-parallel-launch.txt").read_text(encoding="ascii").splitlines()
    require(len(lines) == 4)
    plan_digest = lines[0].split()[2]
    ref, commit, digest = lines[1].split()
    require(ref == "lab/g700-rich/launch-continuous-g1461-a2" and SHA1.fullmatch(commit)
            and SHA256.fullmatch(digest) and SHA256.fullmatch(plan_digest))
    raw = private_file(commit, "launch.json")
    require(sha(raw) == digest)
    request = read_json(raw)
    require(request["schema"] == "g700-rich-production-launch-v1" and request["end"] == 1461)
    require(request["continuation"] == "rich-production-g2000-v1" and request["planSha256"] == plan_digest)
    anchor = request["resume"]["rich-r0"]
    require(anchor["run"] == RUN and anchor["workflow"] == WORKFLOW and anchor["generation"] == GENERATION)
    seal = anchor["commit"]
    require(SHA1.fullmatch(seal))

    PHASE = "seal"
    canonical = get_json(f"/git/ref/heads/lab/g700-rich/run-{RUN}/rich-r0/g{GENERATION}")
    require(canonical["object"]["type"] == "commit" and canonical["object"]["sha"] == seal)
    index = read_json(private_file(seal, "index.json"))
    report = read_json(private_file(seal, "report.json"))
    require(index["generation"] == GENERATION and report["endGeneration"] == GENERATION)
    require(report["run"] == RUN and report["workflow"] == WORKFLOW and report["planSha256"] == plan_digest)
    require(report["schema"] == "g700-rich-production-report-v1" and report["arm"] == "rich" and report["rep"] == 0)
    require(report["researchOnly"] is True and report["championPromoted"] is False)
    require(report["actorPath"] == ROOT + "/actor")
    pin = index["release_asset"]

    PHASE = "download"
    asset = get_json("/releases/assets/" + str(handoff.id_check(pin["id"])))
    require(asset["state"] == "uploaded" and asset["name"] == "checkpoint.tar.gz")
    require(asset["digest"] == "sha256:" + pin["sha256"] and asset["size"] == pin["size"])

    with tempfile.TemporaryDirectory() as work:
        checkpoint = Path(work) / "sealed-checkpoint.tar.gz"
        handoff.fetch(checkpoint, pin)
        os.environ.pop("HANDOFF_HTTP_TOKEN", None)
        PHASE = "archive-and-policy-integrity"
        inspect_archive(checkpoint, report)
    print("G1460 read-only diagnostic: sealed bytes, checkpoint container, actor and Magnet verified.")
    print("No episode replay, checkpoint publication, or training was performed.")

if __name__ == "__main__":
    try:
        run()
    except urllib.error.HTTPError as e:
        code = e.code if type(e.code) is int and 400 <= e.code <= 599 else 0
        print(f"G1460 read-only diagnostic stopped at {PHASE} (HTTP {code}).", file=sys.stderr)
        sys.exit(2)
    except Exception:
        print(f"G1460 read-only diagnostic stopped at {PHASE}.", file=sys.stderr)
        sys.exit(2)
