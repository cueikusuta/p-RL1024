from pathlib import Path
import json
import os
p=json.loads(Path('ci/width-benchmark.json').read_text())
if type(p.get('actors')) is not int or p['actors'] not in (8, 12, 16, 17, 18) or set(p)!={'actors'}:
    raise SystemExit('Invalid benchmark layout')
n=p['actors']
with open(os.environ['GITHUB_OUTPUT'],'a') as out:
    print('width='+str(n),file=out)
    print('shards='+json.dumps(list(range(n)),separators=(',',':')),file=out)
