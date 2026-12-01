#!/usr/bin/env bash
set -euo pipefail
umask 077
export LEAGUE_ACTOR_WIDTH=18 LEAGUE_PROD_ROUNDS=1 LEAGUE_WARM_ROUND=1
[[ "${GITHUB_RUN_ATTEMPT:?}" == 1 ]]
case "${1:?}" in prepare) v=create;; cleanup) v=cleanup;; *) exit 2;; esac
printf '%s  %s
' b1bc0267315d7b3a1f11095e3ae0c38ad7e227a652ff31263ddbcbc3d796ec45 ci/parallel-prod-relay.py | sha256sum --quiet -c -
[[ "$v" != cleanup || "${LEAGUE_RELAY_RELEASE_ID:-}" =~ ^[1-9][0-9]{3,15}$ ]] || exit 0
python3 ci/g700-rich-parallel-relay.py "$v" >/dev/null 2>&1 || {
 printf 'Rich parallel relay control failed at %s. No data emitted.
' "$v" >&2
 exit 1
}
