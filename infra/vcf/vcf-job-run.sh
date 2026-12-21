#!/bin/bash
# vcf-job-run.sh NAME PARTITION MINUTES JOBSCRIPT [SBATCH_ARG...]: run on the control pod, deployed as /data/vcf/vcf-job-run.sh.
# Submits JOBSCRIPT as one Slurm batch job on VCF's cluster under the account its key names, waits for it, copies its output to OUT
# (default /data/vcf-jobs/NAME-STAMP/) on the pod, and removes the job's directory under the account's home. Only the pod holds
# the key; nothing of ours but JOBSCRIPT and SEND's payload is sent there. MINUTES is at most 240; a job
# still pending after PEND_MIN minutes (default 20) is cancelled. sacct.txt records its node, submit, start and end.
# With SEND (a payload.sh archive), vcf-publish.sh beside it then publishes each run directory the job left under
# result/runs/ to the evidence store with run custody.
# vcf-job-run.sh --cancel JOBID: scancel that job of the account's and print its state after (empty once Slurm has dropped it);
# the waiting vcf-job-run.sh that submitted it then copies and publishes what the job left, as for any ended job.
#   SEND=/data/vcf/payloads/x.tar.gz vcf-job-run.sh native-peak main 30 /data/vcf/vcf-bench.sh --gres=gpu:1 --cpus-per-task=16 --mem=64G
set -u
H=login.verifiable.studio; U=daniel_reuter; KEY=/data/state/secrets/vcf-b300-login
WANT='SHA256:c3MF4tUfCJIPPyQgLNM8Tf6mPuhvEQLXyi/khc+8R8s'
KH=/data/state/vcf-studio-known-hosts
if [ ! -s "$KH" ]; then
  T=$(mktemp); ssh-keyscan -T 15 -t ed25519 "$H" > "$T" 2>/dev/null
  [ "$(ssh-keygen -lf "$T" 2>/dev/null | awk '{print $2}' | head -n 1)" = "$WANT" ] || { rm -f "$T"; echo "the host's key is not the one recorded: stopped" >&2; exit 3; }
  install -m 600 "$T" "$KH"; rm -f "$T"
fi
S=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -o IdentityAgent=none -o ForwardAgent=no -o ClearAllForwardings=yes -o ConnectTimeout=15
   -o PreferredAuthentications=publickey -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$KH" -o GlobalKnownHostsFile=/dev/null
   -i "$KEY" "$U@$H")
if [ "${1:-}" = --cancel ]; then
  case "${2:-}" in ''|*[!0-9]*) echo "--cancel JOBID: digits only" >&2; exit 2;; esac
  "${S[@]}" "scancel $2 && squeue -h -j $2 -o %T 2>/dev/null | head -n 1"; exit $?
fi
NAME=${1:?name}; PART=${2:?partition}; MIN=${3:?minutes}; JOB=${4:?job script}; shift 4
[ "$MIN" -le 240 ] 2>/dev/null || { echo "MINUTES: a whole number, at most 240" >&2; exit 2; }
[ -f "$JOB" ] || { echo "no job script at $JOB" >&2; exit 2; }
case "$NAME" in *[!A-Za-z0-9_-]*) echo "NAME: letters, digits, - and _ only" >&2; exit 2;; esac
PEND=${PEND_MIN:-20}
STAMP=$(date -u +%Y%m%dT%H%M%SZ); D="verity-jobs/$NAME-$STAMP"; OUT=${OUT:-/data/vcf-jobs/$NAME-$STAMP}
mkdir -p "$OUT" || exit 4
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$OUT/vcf-job.log"; }
say "submit $NAME on $PART for $MIN min, extra: $*"
if [ -n "${SEND:-}" ]; then
  [ -f "$SEND" ] || { say "no file at SEND=$SEND"; exit 2; }
  "${S[@]}" "mkdir -p '$D' && cat > '$D/payload.tar.gz'" < "$SEND" || { say "the payload's copy failed"; "${S[@]}" "rm -rf '$D'"; exit 5; }
  say "payload sent: $(stat -c %s "$SEND") bytes"
fi
# A connection the login node closes before the session opens ran nothing there, so that submit alone is tried again.
for try in 1 2 3 4 5 6; do
  ID=$("${S[@]}" "mkdir -p '$D' && cat > '$D/job.sh' && cd '$D' && sbatch --parsable --job-name='$NAME' --partition='$PART' --time='$MIN' --output=out.txt --error=err.txt $* job.sh" < "$JOB" 2> "$OUT/submit.err" | tr -dc '0-9;' | cut -d';' -f1)
  [ -z "$ID" ] && grep -q -E '^(Connection closed by [^ ]+ port [0-9]+|kex_exchange_identification: .*)$' "$OUT/submit.err" && [ "$(grep -c . "$OUT/submit.err")" -le 2 ] || break
  say "the login node closed the connection before the session: submit tried again"; sleep $((try * 5))
done
# sbatch can fail to answer though the scheduler took the job: a job of this name submitted in these minutes is this one.
if [ -z "$ID" ]; then
  say "no job id in sbatch's answer: $(tr '\n' ' ' < "$OUT/submit.err" | cut -c1-300)"
  for try in 1 2 3 4; do
    sleep $((try * 5))
    q=$("${S[@]}" "sacct -n -X -P --name='$NAME' -S now-20minutes -o JobID 2>/dev/null | head -n 1; echo READ" 2>/dev/null)
    case "$q" in *READ) ;; *) continue;; esac
    ID=$(printf '%s\n' "$q" | head -n 1 | tr -dc '0-9'); [ -z "$ID" ] || { say "found by its name"; break; }
  done
fi
# Nothing is removed there: the scheduler may hold a job this did not find.
[ -n "$ID" ] || { say "not submitted: no job named $NAME was found; $D is left"; exit 5; }
say "job $ID"
n=0
while [ $n -lt $(((PEND + MIN) * 4 + 40)) ]; do
  n=$((n + 1)); sleep 15
  # An ssh call that fails says nothing of the job: only the queue's own answer, which ends with READ, counts as one.
  q=$("${S[@]}" "squeue -h -j $ID -o %T 2>/dev/null; echo READ" 2>/dev/null)
  case "$q" in *READ) ;; *) continue;; esac
  st=$(printf '%s\n' "$q" | head -n 1); [ "$st" != READ ] || break
  if [ "$st" = PENDING ] && [ $n -ge $((PEND * 4)) ]; then
    say "still pending after $PEND min: cancelled"; "${S[@]}" "scancel $ID" 2>/dev/null; sleep 15; break
  fi
  [ $((n % 8)) = 0 ] && say "state $st"
done
copied=no
for try in 1 2 3 4 5 6; do
  "${S[@]}" "sacct -n -X -P -j $ID -o JobID,State,ExitCode,NodeList,Submit,Start,End,Elapsed,AllocTRES 2>/dev/null | head -n 1" > "$OUT/sacct.txt" 2>/dev/null
  if [ -s "$OUT/sacct.txt" ] && "${S[@]}" "cd '$D' && tar -cf - out.txt err.txt \$(ls result 2>/dev/null | sed 's#^#result/#')" 2>/dev/null | tar --no-same-owner -C "$OUT" -xf -; then copied=yes; break; fi
  sleep $((try * 10))
done
say "ended: $(cut -c1-200 < "$OUT/sacct.txt")"
# What was not copied stays on the cluster, for a person to fetch.
if [ $copied = yes ]; then "${S[@]}" "rm -rf '$D'; rmdir verity-jobs 2>/dev/null; true" 2>/dev/null; else say "the copy of the output failed: left in $D"; fi
say "output in $OUT: $(ls "$OUT" | tr '\n' ' ')"
[ -n "${SEND:-}" ] || exit 0
bash "$(dirname "$0")/vcf-publish.sh" "$OUT" "$SEND" 2>&1 | while read -r l; do say "$l"; done
exit "${PIPESTATUS[0]}"
