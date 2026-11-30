"""Private scratch packet receiver; exact frozen validators, no eval of payload."""
from pathlib import Path
import hashlib,json,struct,zipfile,re,os,traceback,math
import orjson,zstandard
from scripts.rnad import shared_league_contract as c
from scripts.rnad import pack_league_battle_audit as a
_LIMIT=24*1024**2
_MATCH=re.compile(r'g424-a([0-9]+)-s([0-9]+)-seat([01])\.json\.gz\Z')
def digest(b):return hashlib.sha256(b).hexdigest()
# Retain every per-Match validation in the frozen full-Actor verifier.
s=Path(c.__file__).read_text().split('def verify_actor(manifest, payload):',1)[1].split('\n\ndef expected_actor_roles',1)[0]
s='def actor_subset(manifest, payload):'+s
s=s.replace('len(matches) == MATCHES_PER_ACTOR','len(matches) == 8')
x=s.index('    expected = {(seed, seat)');y=s.index('    return {',x)
s=s[:x]+s[y:]
ns=dict(vars(c));exec(compile(s,c.__file__,'exec'),ns)
actor_subset=ns['actor_subset']
# Exact frozen audit correspondence/round-verification body.
s=Path(a.__file__).read_text().split('            pairs = ',1)[1].split('        except (OSError,',1)[0]
s='            pairs = '+s
ns={};exec(compile('def audit_match(row, match):\n'+''.join(l[8:] if l.startswith('        ') else l for l in s.splitlines(True)),a.__file__,'exec'),ns)
audit_match=ns['audit_match']
def envelope(path,plan,limit_roles):
    path=Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size<=_LIMIT
    m=re.fullmatch(r'G424-'+re.escape(plan['runId'])+r'-windows-w([0-9]{3})\.zip',path.name)
    assert m
    with zipfile.ZipFile(path) as z:
       indexes=z.infolist();assert len(indexes)<=33 and sum(i.file_size for i in indexes)<=_LIMIT
       names=[i.filename for i in indexes];assert len(names)==len(set(names)) and 'envelope.json' in names
       a=orjson.loads(z.read('envelope.json'))
       assert a['schema']=='private-league-wave-v1' and a['run']==plan['runId'] and a['manifest_sha256']==plan['manifestSHA'] and a['host']=='windows' and a['wave']==int(m.group(1))
       by={p['task']:p for p in plan['packets'] if p['actor'] in limit_roles}
       tasks=a['tasks'];assert 0<len(tasks)<=16 and len(set(tasks))==len(tasks) and set(tasks)<=set(by)
       body={task:(z.read(task+'.json'),z.read(task+'.zst')) for task in tasks}
       assert set(names)=={'envelope.json'}|{t+ext for t in tasks for ext in ('.json','.zst')}
       for t,v in body.items():assert all(digest(b)==a['sha256'][t+k] for b,k in zip(v,('.json','.zst')))
       return a,body
def persist(path,data):
    with path.open('xb') as f:f.write(data)
def _receipt_policy_predicate(event):
    """Classify an already rejected event. These checks never admit a row."""
    phase = event['phase']
    n = len(event['phase_input'][{'draft': 'codes', 'selection': 'legal', 'battle': 'actions'}[phase]])
    ix, behavior, pi, magnet, value, log_magnet = (
        event[k] for k in ('action_index','behavior_prob','policy_pi','magnet_pi',
                          'predicted_value','magnet_log_prob'))
    finite = lambda x: type(x) in (int, float) and math.isfinite(x)
    if type(ix) is not int or not 0 <= ix < n:
        return 'actor-index'
    if not isinstance(pi, list) or not isinstance(magnet,list) or not len(pi) == len(magnet) == n:
        return 'actor-vector-shape'
    for vector, name in ((pi, 'policy'), (magnet, 'magnet')):
        if not all(finite(x) for x in vector):
            return 'actor-'+name+'-nonfinite'
        if not all(x > 0 for x in vector):
            return 'actor-'+name+'-support'
        if abs(sum(vector)-1) >= 1e-5:
            return 'actor-'+name+'-mass'
    if not finite(behavior) or not 0 < behavior <= 1:
        return 'actor-behavior-range'
    if abs(behavior - ((1-.02) * pi[ix] + .02/n)) >= 1e-6:
        return 'actor-behavior-mixture'
    if not finite(log_magnet) or abs(log_magnet - math.log(magnet[ix])) >= 1e-5:
        return 'actor-magnet-log'
    if not finite(value) or abs(value) > 1.00001:
        return 'actor-value'
    return None


def _verify_packet(task,p,man,plan,receipt,packed,where):
    receipt=orjson.loads(receipt)
    assert receipt['schema']=='g423-portable-receipt-v1' and receipt['task']==task
    assert len(packed)==receipt['encodedBytes']<=32*1024**2 and digest(packed)==receipt['encodedSHA']
    n=receipt['rawBytes'];assert 8<n<=96*1024**2+32768 and zstandard.frame_content_size(packed)==n
    raw=zstandard.ZstdDecompressor().decompress(packed,max_output_size=n)
    assert len(raw)==n and digest(raw)==receipt['rawSHA'] and raw[:4]==b'GLR1'
    h=struct.unpack_from('>I',raw,4)[0];assert 0<h<=32768
    header=orjson.loads(raw[8:8+h]);assert header['task']==task
    fields=header['fields'];assert len(fields)==16
    at=h+8; decoded=[]
    for i,(name,typ,sz,expected_sha) in enumerate(fields):
        assert name==p['rows'][i//2]['name'] and typ==('accepted','audit')[i%2] and 0<sz<=16*1024**2 and at+sz<=n
        b=raw[at:at+sz];at+=sz
        assert digest(b)==expected_sha
        decoded.append((name,typ,b,orjson.loads(b),expected_sha))
    assert at==n
    role,opp=c._opponent(man,p['actor'])
    matches=[r[3] for r in decoded[::2]]
    env={k:man[k] for k in ('generation','policy_id','main_sha256','magnet_sha256','source_sha','engine_sha')}
    env.update(schema=c.ACTOR_SCHEMA,actor_id=p['actor'],manifest_sha256=plan['manifestSHA'],
                 role=role,opponent_id=opp['id'],opponent_sha256=opp['sha256'],matches=matches)
    try:
        ids=actor_subset(man,env)
    except ValueError as exc:
        if str(exc) == 'Illegal Actor behavior/magnet probability/value':
            detail = next((detail for match in matches for event in match['events']
                           if (detail := _receipt_policy_predicate(event))), None)
            if detail in _ACTOR_POLICY_REJECTIONS:
                raise ValueError(detail) from exc
        raise
    proofs={}
    for (name,_,value,m,accepted_sha),(_,_,audit_data,audit,audit_sha) in zip(decoded[::2],decoded[1::2],strict=True):
        assert name.removesuffix('.json.gz')==m['match_id'] in ids
        assert audit['auditSha']==man['source_sha'] and audit['generation']==man['generation'] and audit['actorId']==p['actor'] and audit['role']==role
        assert audit['runId']==plan['runId'] and str(audit['runAttempt'])==plan['runAttempt']
        assert audit['coverage']['dropped']==0
        audit_match(audit,m)
        out=where/'matches'/(name.removesuffix('.gz'))
        persist(out,value)
        # Keep every audit check and return the already verified digests.
        # Audits are not durable in this isolated experiment.
        proofs[m['match_id']]=(accepted_sha,audit_sha)
    return proofs

# Only fixed labels and source locations can cross the diagnostic boundary.
# Never log packet identities, decoded rows, or arbitrary exception messages.
_PACKET_REJECTIONS = {
    'Illegal Actor behavior/magnet probability/value': 'actor-probability-or-value',
    'Invalid public versioned battle feature/action tensor': 'battle-tensor',
    'Invalid authoritative draft public candidate tensor': 'draft-tensor',
    'Invalid canonical public selection 60 candidate contract': 'selection-tensor',
    'Incomplete accepted 3-phase timeline': 'timeline',
    'Incomplete accepted phase coverage': 'phase-coverage',
    'Wrong accepted battle counts by seat': 'seat-count',
    'Illegal/privileged phase or seat': 'phase-or-seat',
    'Missing public/own phase actor input': 'phase-input',
    'Invalid zero-sum payoff': 'payoff',
    'Unexpected nonterminal or terminal payoff': 'terminal-payoff',
    'Incomplete, stale or incorrect authoritative Match metadata': 'match-metadata',
    'Audit provenance differs from accepted match': 'audit-provenance',
    'Inconsistent audit coverage': 'audit-coverage',
    'Invalid audit sequence': 'audit-sequence',
    'Missing accepted actions in complete log': 'audit-actions',
    'Invalid round-boundary coverage': 'audit-rounds',
    'Invalid authority round start/winner': 'audit-round-start',
    'Invalid authority round end': 'audit-round-end',
    'Round totals do not reproduce score': 'audit-score',
    'Different accepted action or policy support': 'audit-action-policy',
    'Different retained draft support': 'audit-draft-policy',
}
_ACTOR_POLICY_REJECTIONS = frozenset(["actor-index","actor-vector-shape","actor-policy-nonfinite","actor-policy-support","actor-policy-mass","actor-magnet-nonfinite","actor-magnet-support","actor-magnet-mass","actor-behavior-range","actor-behavior-mixture","actor-magnet-log","actor-value"])
_PACKET_FRAME_FILES = ('speed_profile_receive.py','shared_league_contract.py','pack_league_battle_audit.py')


def verify_packet(task,p,man,plan,receipt,packed,where):
    try:
        return _verify_packet(task,p,man,plan,receipt,packed,where)
    except ValueError as exc:
        reason = str(exc)
        label = reason if reason in _ACTOR_POLICY_REJECTIONS else _PACKET_REJECTIONS.get(reason, 'unclassified-value')
        frames = [
            '%s:%d' % (Path(frame.filename).name, frame.lineno)
            for frame in traceback.extract_tb(exc.__traceback__)
            if Path(frame.filename).name in _PACKET_FRAME_FILES
        ][-5:]
        print(f'Packet verifier diagnostic: {label}.' +
              ''.join(' ' + frame for frame in frames), flush=True)
        raise
