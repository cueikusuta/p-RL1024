"""Opaque checkpoint archive transport within the existing private handoff repo."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

REPO = "cueikusuta/p-rl1024-handoff-private"
API = "https://api.github.com/repos/" + REPO
UPLOAD = "https://uploads.github.com/repos/" + REPO
MAX = 35*1024*1024
PHASE = "validation"

def stage(name):
    global PHASE
    PHASE = name

class SignedDownloadOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        # Do not forward the App token off api.github.com.
        if req.get_method()!="GET" or url.scheme!="https" or not (url.hostname or "").endswith(".githubusercontent.com") or url.port not in (None,443) or url.username or url.password:
            raise RuntimeError("unexpected GitHub redirect")
        return urllib.request.Request(newurl, headers={"Accept":"application/octet-stream"})

def request(url, method="GET", data=None, content_type=None, accept="application/vnd.github+json"):
    token = os.environ["HANDOFF_HTTP_TOKEN"]
    if not token or any(not 33 <= ord(c) <= 126 for c in token):
        raise RuntimeError("malformed scoped token")
    headers={"Authorization":"Bearer "+token,"Accept":accept,"X-GitHub-Api-Version":"2022-11-28"}
    if content_type: headers["Content-Type"]=content_type
    return urllib.request.build_opener(SignedDownloadOnly()).open(urllib.request.Request(url,data=data,headers=headers,method=method),timeout=35)

def object_call(url, payload=None, binary=False):
    data = payload if binary else json.dumps(payload).encode() if payload is not None else None
    with request(url,"POST" if data is not None else "GET",data, "application/octet-stream" if binary else "application/json" if data is not None else None) as response:
        return json.loads(response.read(128*1024))

def ensure_private():
    repo=object_call(API)
    if repo.get("full_name","").lower()!=REPO or repo.get("private") is not True or repo.get("visibility")!="private":
        raise RuntimeError("private repository identity mismatch")

def id_check(n):
    if type(n) is not int or not 0<n<2**53: raise RuntimeError("invalid id")
    return n

def fetch(dest, pin):
    n=id_check(pin["id"])
    size=pin["size"]
    digest=pin["sha256"]
    if type(size) is not int or not 0<size<=MAX or not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise RuntimeError("invalid checkpoint archive pin")
    h=hashlib.sha256()
    total=0
    if dest.exists():
        raise FileExistsError(dest)
    written=False
    try:
        with request(f"{API}/releases/assets/{n}",accept="application/octet-stream") as response, dest.open("xb") as f:
            written=True
            while block:=response.read(512*1024):
                total+=len(block)
                if total>size: raise RuntimeError("oversize response")
                h.update(block)
                f.write(block)
            if total!=size or h.hexdigest()!=digest:
                raise RuntimeError("download does not match checksum")
    except Exception:
        if written: dest.unlink(missing_ok=True)
        raise

def upload(archive, session, generation, output, run, *, rich_g2000=False):
    stage("repository")
    ensure_private()
    stage("validation")
    allowed=(session=="9877201700" and 1001<=generation<=2000) if rich_g2000 else 601<=generation<=1000
    if not re.fullmatch(r"[0-9]{10}",session) or not allowed or not 0<int(run)<2**53:
        raise RuntimeError("unexpected window identifiers")
    if not 0<archive.stat().st_size<=MAX:
        raise RuntimeError("archive larger than reserve")
    binary=archive.read_bytes()
    digest=hashlib.sha256(binary).hexdigest()
    release_tag=f"handoff-{session}-g{generation}-run{run}"
    stage("release-create")
    # Default branch avoids requiring permission to write workflow files.
    release=object_call(API+"/releases",{"tag_name":release_tag,"name":release_tag,"draft":True,"generate_release_notes":False})
    stage("release-identity")
    release_id=id_check(release["id"])
    if release.get("draft") is not True or release.get("tag_name")!=release_tag:
        raise RuntimeError("release is not the expected private draft")
    stage("asset-upload")
    asset=object_call(f"{UPLOAD}/releases/{release_id}/assets?name=checkpoint.tar.gz",binary,True)
    stage("asset-metadata")
    if asset.get("name")!="checkpoint.tar.gz" or asset.get("size")!=len(binary) or asset.get("state")!="uploaded" or asset.get("digest")!="sha256:"+digest:
        raise RuntimeError("provider asset seal mismatch")
    pin={"id":id_check(asset["id"]),"release_id":release_id,"size":len(binary),"sha256":digest}
    readback=archive.with_suffix(".readback")
    stage("asset-readback")
    fetch(readback,pin)
    readback.unlink()
    stage("local-seal")
    with output.open("x") as f: json.dump(pin,f)

def main():
    if sys.argv[1] in ("upload","upload-rich-g2000") and len(sys.argv)==7:
        upload(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),Path(sys.argv[5]),sys.argv[6],
               rich_g2000=sys.argv[1]=="upload-rich-g2000")
    elif sys.argv[1]=="fetch" and len(sys.argv)==4:
        ensure_private()
        pin=json.loads(Path(sys.argv[3]).read_bytes())
        fetch(Path(sys.argv[2]),pin["release_asset"])
    else: raise RuntimeError("unexpected arguments")

if __name__=="__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        code = e.code if type(e.code) is int and 400 <= e.code <= 599 else 0
        print(f"Release diagnostic: {PHASE} HTTP {code}", file=sys.stderr)
        sys.exit(2)
    except Exception:
        print(f"Release diagnostic: {PHASE} failed", file=sys.stderr)
        sys.exit(2)
