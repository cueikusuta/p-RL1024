"""Use the verified relay's private protocol, avoiding the truncated generic release list."""
import hashlib
from pathlib import Path

p=Path(__file__).with_name('parallel-prod-relay.py')
raw=p.read_bytes()
EXPECTED='b1bc0267315d7b3a1f11095e3ae0c38ad7e227a652ff31263ddbcbc3d796ec45'
if hashlib.sha256(raw).hexdigest()!=EXPECTED:
    raise RuntimeError('Unexpected exact relay source')
src=raw.decode('utf-8')
def one(old,new):
    global src
    if src.count(old)!=1: raise RuntimeError('Unverified relay edit site')
    src=src.replace(old,new)
one("def lookup():\n    hits =",'''def lookup():
    key=os.environ.get('LEAGUE_RELAY_RELEASE_ID','')
    if key:
        assert re.fullmatch(r'[1-9][0-9]{3,15}',key)
        try:
            return own(obj('GET','/releases/'+key))
        except urllib.error.HTTPError as exc:
            if exc.code==404:return None
            raise
    # Prepare is the only allowed actor without an exact release ID. Run IDs
    # are unique; a single attempt prepares once, and the actor never lists all releases.
    assert sys.argv[1]=='create'
    hits =''')
one("    print('Private draft verified; anonymous request returned 404, and readiness marker committed.',flush=True)",
'''    with open(os.environ['GITHUB_OUTPUT'],'a',encoding='utf-8') as output:
        print('release_id='+str(r['id']),file=output)
    print('Private draft verified; anonymous request returned 404, and readiness marker committed.',flush=True)''')
one('exc.code in (502,503,504) or (listed_asset and exc.code==404):',
    'exc.code in (500,502,503,504) or (listed_asset and exc.code==404):')
exec(compile(src,str(p),'exec'),dict(globals(),__file__=str(p)))
