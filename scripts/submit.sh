#!/bin/bash
# usage: submit.sh <name> <gpu> "<command>"
export CCTL_NO_UPDATE_CHECK=1 CCTL_SERVER=https://cybertron.modelbest.co
NAME=$1; GPU=$2; CMD=$3
for i in 1 2 3 4; do
  out=$(cctl job create --project autosft-7 --cluster beijing --resource-pool model-autosft \
    --billing-account-id N00069 --image cybertron/auto-sft:79ddba75c0de \
    --gpu $GPU --gpu-model H800 --cpu $((GPU*12)) --memory $((GPU*64)) --priority ${PRIO:-NORMAL} \
    --entry "cd /user/xiaohuiyu/clip-based-cil && $CMD" --description "clipcil: $NAME" -o json 2>/tmp/submit_err.txt)
  id=$(echo "$out" | python3 -c "import sys,json; t=sys.stdin.read(); print(json.loads(t[t.index('{'):]).get('name',''))" 2>/dev/null)
  if [ -n "$id" ]; then echo "$NAME $id" | tee -a /user/xiaohuiyu/clip-based-cil/logs/jobs.txt; exit 0; fi
  echo "retry $i: $out $(cat /tmp/submit_err.txt)" >&2; echo "$out" | grep -q '"id"' && { echo "ambiguous submit, abort" >&2; exit 2; }; sleep $((5*i))
done
exit 1
