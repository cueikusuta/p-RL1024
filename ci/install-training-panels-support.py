"""Scope the actor numerical fix to the already pinned runtime worktree."""
from pathlib import Path
import hashlib
import sys


def install(root):
    source = root / 'scripts/rnad/shared_league_actor.mjs'
    target = source.with_name('league-actor-magnet.mjs')
    raw = source.read_bytes()
    pinned = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if pinned != 'd7f43b9013945dcf263c197c145d8643cdc75ec7':
        raise RuntimeError('Pinned native Actor source changed')
    original = raw.decode('utf-8')
    old = 'const raw=softmax(logits),mp=softmax(ref);'
    if original.count(old) != 1 or target.exists():
        raise RuntimeError('Pinned Actor magnet softmax boundary changed')
    target.write_bytes(Path(__file__).with_name('league-actor-magnet.mjs').read_bytes())
    replaced = original.replace(old, 'const raw=preserveLegalSupport(softmax(logits)),mp=preserveLegalSupport(softmax(ref));')
    source.write_text("import {preserveLegalSupport} from './league-actor-magnet.mjs';\n"+replaced,
                      encoding='utf-8')


if __name__=='__main__':
    install(Path(sys.argv[1]))

