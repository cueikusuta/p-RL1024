#!/usr/bin/env bash
set -euo pipefail
read -r _ _ _ _ _ _ _ _ rounds < <(python3 ci/parallel-prod-config.py "${1:?}" "${2:?}")
export LEAGUE_PROD_ROUNDS="$rounds"
role="${2:?}"
[[ "$role" == prepare || "$role" == cleanup ]]
rc=0
for ((round=1; round<=rounds; round++)); do
  export LEAGUE_WARM_ROUND="$round"
  if [[ "$role" == cleanup ]]; then
    python3 ci/parallel-prod-relay.py cleanup || rc=1
  else
    python3 ci/parallel-prod-relay.py create
    if (( round < rounds )); then
      python3 ci/parallel-prod-relay.py await_previous
      if (( round > 1 )); then
        LEAGUE_WARM_ROUND="$((round-1))" python3 ci/parallel-prod-relay.py cleanup
      fi
    fi
  fi
done
exit "$rc"
