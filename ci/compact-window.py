"""Bind lineage for the completed logical generations in a hosted window."""
import hashlib
import json
from pathlib import Path
import sys

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def finalize(parent, work, child, store, run):
    result=read(work/"result.json")
    proof=read(work/"strict.json")
    ix=read(child/"checkpoint-index.json")
    previous=read(parent/"checkpoint-index.json")
    g=result["generation"]
    final=work/"output"/f"checkpoint-g{g+1}.pt"
    if not (previous["generation"]==g and ix["generation"]==g+1 and
            proof["accepted"]==proof["audits"]==result["accepted"]==result["audits"]==len(proof["pairs"])==1280 and
            result["actual_ordered_updates"]==40 and
            result["checkpoint_sha256"]==ix["prior_generation_checkpoint_sha256"]==digest(final)):
        raise RuntimeError("incomplete generation")
    if g>1:
        prev=store/f"g{g}.json"
        if prev.exists() and read(prev)["checkpointSHA256"]!=previous["prior_generation_checkpoint_sha256"]:
            raise RuntimeError("generation chain broken")
    record=dict(
        inputGeneration=g,generation=g+1,workflowRun=run,matches=1280,audits=1280,orderedUpdates=40,
        checkpointSHA256=result["checkpoint_sha256"],parentCheckpointSHA256=previous["prior_generation_checkpoint_sha256"],
        bootstrapCheckpointSHA256=ix["sha256"],learnerElapsedSeconds=result["active_elapsed_s"],
        pairVerification=proof)
    p=store/f"g{g+1}.json"
    with p.open("x") as f: json.dump(record,f,separators=(",",":"))

if __name__=="__main__":
    finalize(*(Path(s) for s in sys.argv[1:5]),int(sys.argv[5]))
