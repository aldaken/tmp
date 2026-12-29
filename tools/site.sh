# shellcheck shell=bash
# Which cluster are we on, and where do things live there? Sourced by tools/env.sh, tools/install.sh and
# the submit scripts, so one checkout works on both clusters. It only sets variables:
#
#   DPHPC_SITE   student (D-INFK student cluster) or euler; detected, or set it yourself
#   DPHPC_BASE   folder for large files that are not in git: the toolchain (opt/), T9's references (t9_ref/)
#
# Euler: home has 45 GB and is kept; scratch deletes files after about two weeks, so nothing goes there.
if [[ -z ${DPHPC_SITE:-} ]]; then
    if [[ -d /cluster/home && -d /cluster/apps ]]; then DPHPC_SITE=euler; else DPHPC_SITE=student; fi
fi
case ${DPHPC_SITE} in
    euler)   DPHPC_BASE=${DPHPC_BASE:-/cluster/home/${USER:-$(id -un)}} ;;
    student) DPHPC_BASE=${DPHPC_BASE:-/scratch/users/${USER:-$(id -un)}} ;;
    *) echo "tools/site.sh: DPHPC_SITE=${DPHPC_SITE} is not known (use student or euler)" >&2; return 1 ;;
esac
export DPHPC_SITE DPHPC_BASE
