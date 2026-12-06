"""Private scratch validation only. Does not download, print pins or run models."""
from hashlib import sha256
import json,re

REPORT='g700-rich-production-report-v1'
SCHEMA='g700-rich-milestone-eval-v1'
COHORT={'first':918560000,'pairs_per_slice':1024,'slices':4}
HEADS={1200:47510981858,1300:47567300634}
KNOWN_CELLS={f'{opp}-s{i}' for opp in ('aq','basic') for i in range(4)}
NAMES={'battle','draft','selection','values'}
def hexd(x,n):
    return isinstance(x,str) and re.fullmatch('[a-f0-9]{%d}'%n,x) is not None
def verify(two_raw,expected):
    assert set(two_raw)==set(HEADS)
    assert set(expected)==set(HEADS)
    result={}
    for g,run in HEADS.items():
        outer=expected[g]
        assert outer['generation']==g and outer['run']==run
        ref,commit,digest=outer['plan']
        assert ref==f'eval/g700/milestone-plan-g{g}-g2000-a1' and hexd(commit,40) and hexd(digest,64)
        payload=two_raw[g]
        assert isinstance(payload,bytes) and len(payload)<=30000
        assert sha256(payload).hexdigest()==digest
        q=json.loads(payload)
        assert q['schema']==SCHEMA and q['generation']==g and q['cohort']==COHORT
        cells=q['cells']
        assert len(cells)==8 and {x['id'] for x in cells}==KNOWN_CELLS
        for c in cells:
            o,k=c['id'].split('-s')
            assert (c['arm'],c['generation'],c['opponent'],c['slice'])==('rich',g,{'aq':'AQ','basic':'Basic'}[o],int(k))
            assert c['input']==outer['donor']
        donor=outer['donor']
        assert donor['ref']==f'lab/g700-rich/run-{run}/rich-r0/g{g}' and hexd(donor['commit'],40)
        assert hexd(donor['archive_sha256'],64) and donor['archive_sha256']==outer['archive']
        assert hexd(donor['actor_sha256'],64) and donor['actor_sha256']==outer['manifest']
        assert isinstance(outer['files'],dict) and set(outer['files'])==NAMES and all(hexd(x,64) for x in outer['files'].values())
        e=q['engine']; cr,ch,cd=q['implementation']
        assert re.fullmatch(r'bench20/[0-9]+/input',e['ref']) and hexd(e['commit'],40) and hexd(e['archive_sha256'],64)
        assert re.fullmatch(r'lab/g700-rich/plan-[A-Za-z0-9/-]+',cr) and hexd(ch,40) and hexd(cd,64)
        assert hexd(q['evaluator_sha256'],64)
        result[g]=(e,(cr,ch,cd),q['evaluator_sha256'])
    assert result[1200]==result[1300]
    return result[1200]
