"""Require bit-for-bit ordered round winner sequences on both pinned intact actors."""
import hashlib
import json
from pathlib import Path
import sys


def verify(plan, generation, result, first):
    table = plan['smoke_controls'][str(generation)][str(first)]
    assert result['a'] == generation and result['b'] == 'AQ'
    assert result['aq'] == plan['aq_sha256']
    assert result['pins'] == [plan['inputs'][str(generation)]['actor_sha256'], None]
    rows=result['rows']
    assert len(rows)==2*table['pairs']
    assert [(x[0],x[1]) for x in rows]==[(s,t) for s in range(first,first+table['pairs']) for t in (0,1)]
    raw=json.dumps(rows,separators=(',',':')).encode()
    assert hashlib.sha256(raw).hexdigest()==table['rows_sha256']


if __name__=='__main__':
    plan=json.loads(Path(sys.argv[1]).read_bytes())
    verify(plan,int(sys.argv[2]),json.loads(Path(sys.argv[4]).read_bytes()),int(sys.argv[3]))
