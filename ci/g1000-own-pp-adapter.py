"""Enable an opt-in evaluation view, without changing default match behavior."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
def edit(path,*edits):
 f=root/path
 data=f.read_text()
 for prior,new in edits:
  assert data.count(prior)==1,(path,prior)
  data=data.replace(prior,new)
 f.write_text(data)
edit("aq-runtime/scripts/dev/simulator/strategy-match.js",
 ("pureRlSessions=null,pureRlAllPhases=false,", "pureRlSessions=null,pureRlAllPhases=false,pureRlBattleView=null,"),
 ("()=>pureRlSessions[seat].select(view))", "()=>pureRlSessions[seat].select(pureRlBattleView===null?view:pureRlBattleView(battle,seat,view)))"))
edit("scripts/rnad/evaluate-shared-g012-vs-aq.mjs",
 ("{modelDir,seat}){","{modelDir,seat,projectBattleObservation=null}){"),
 ("const obs=projectRnadObservation(view,{seat});","""const obs=projectBattleObservation!==null&&view.rnadOwnMovePpPilot
      ?projectBattleObservation(view,{seat}):projectRnadObservation(view,{seat});"""))
