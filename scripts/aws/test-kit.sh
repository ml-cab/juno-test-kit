#!/bin/bash
# =============================================================
#  test-kit.sh — run the hardware validation kit on one EC2 instance
#
#  Launches one instance from the golden AMI (baked by make-ami.sh on first
#  use), clones juno and juno-test-kit side by side at one git ref, runs
#  ./juno-kit.sh with --yes, copies the results zip back, and terminates the
#  instance and its security group.
#
#  Usage:
#    ./launcher.sh test-kit.sh [options]
#
#  Options:
#    --instance-type TYPE   EC2 instance type (default: m7i-flex.large, 8 GiB: the
#                           quick suite's 10 GiB probe is listed as not runnable;
#                           GPU types such as g4dn.xlarge run the GPU probes too)
#    --git REF              branch or tag of juno and juno-test-kit (default: main)
#    --suite NAME           quick | cpu | gpu | all (default: quick)
#    --kit-args "ARGS"      more juno-kit.sh options, e.g. "--budget 45m"
#    --out DIR              local folder for the zip (default: <kit>/juno-kit-results)
#    --volume GB            root volume size (default: the golden AMI's, 50; never less)
#    --region REGION        AWS region (default: AWS_DEFAULT_REGION or eu-north-1)
#    --keep                 leave the instance running after the run (prints SSH)
#
#  Ctrl+C or any failure terminates the instance unless --keep is given.
#  The remote run is detached (nohup): a dropped SSH connection does not stop it.
#  Its console streams live (tail -F, resumed after a reconnect) and is kept in
#  <out>/kit-console-<instance>.log.
# =============================================================

# The whole script is one brace group: bash parses it in full before running, so an
# edit to this file during a run cannot change what the running copy executes.
{
set -euo pipefail

INSTANCE_TYPE="m7i-flex.large"
GIT="main"
SUITE="quick"
KIT_ARGS=""
VOLUME_GB=""
REGION="${AWS_DEFAULT_REGION:-eu-north-1}"
KEEP=false
KEY_NAME="juno-deploy-key"
SSH_KEY_FILE="${HOME}/.ssh/juno-deploy-key.pem"
REPO_BASE="https://github.com/ml-cab"
POLL_SECONDS=20

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)/juno-kit-results"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; RESET='\033[0m'
log()  { echo -e "${GREEN}[test-kit]${RESET} $*"; }
warn() { echo -e "${YELLOW}[warn]${RESET} $*"; }
die()  { echo -e "${RED}[error]${RESET} $*"; exit 1; }

usage() { awk 'NR > 2 && /^# =/ { exit } NR > 2 { sub(/^#/, ""); sub(/^  /, ""); print }' "$0"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --instance-type) INSTANCE_TYPE="$2"; shift 2 ;;
    --git)           GIT="$2";           shift 2 ;;
    --suite)         SUITE="$2";         shift 2 ;;
    --kit-args)      KIT_ARGS="$2";      shift 2 ;;
    --out)           OUT_DIR="$2";       shift 2 ;;
    --volume)        VOLUME_GB="$2";     shift 2 ;;
    --region)        REGION="$2";        shift 2 ;;
    --keep)          KEEP=true;          shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               die "Unknown option: $1 (--help lists them)" ;;
  esac
done
export AWS_DEFAULT_REGION="$REGION"

for c in aws jq ssh scp curl; do
  command -v "$c" >/dev/null || die "$c not found on PATH"
done

INSTANCE_ID="" SG_ID="" IP=""
SSH_OPTS=(-o ConnectTimeout=10 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
          -o LogLevel=ERROR -o BatchMode=yes -o ServerAliveInterval=30 -i "$SSH_KEY_FILE")
rssh() { ssh "${SSH_OPTS[@]}" "ubuntu@$IP" "$@"; }

# ── Copy the results back ─────────────────────────────────────
# The newest zip; with none (the kit stopped early), `juno-kit.sh pack` first packs the
# newest run directory, finished or not. Used at the end and by cleanup.
KIT_STARTED=false RESULTS_COPIED=false
fetch_results() {
  local zip
  zip=$(rssh "cd ~/juno-space/juno-test-kit 2>/dev/null || exit 0
              z=\$(ls -t juno-kit-results/*.zip 2>/dev/null | head -1)
              if [ -z \"\$z\" ]; then
                d=\$(ls -td juno-kit-results/*/ 2>/dev/null | head -1)
                [ -n \"\$d\" ] && timeout 300 ./juno-kit.sh pack \"\$d\" >/dev/null 2>&1
                z=\$(ls -t juno-kit-results/*.zip 2>/dev/null | head -1)
              fi
              [ -n \"\$z\" ] && echo \"\$PWD/\$z\"" 2>/dev/null || true)
  mkdir -p "$OUT_DIR"
  [[ -f "${LOCAL_LOG:-}" ]] || scp "${SSH_OPTS[@]}" "ubuntu@$IP:kit-console.log" \
    "$OUT_DIR/kit-console-${INSTANCE_ID}.log" >/dev/null 2>&1 || true
  [[ -n "$zip" ]] || return 1
  scp "${SSH_OPTS[@]}" "ubuntu@$IP:$zip" "$OUT_DIR/" || return 1
  RESULTS_COPIED=true
  log "Results: $OUT_DIR/$(basename "$zip")"
  log "  Ingest (maintainer): ./juno-kit.sh ingest $OUT_DIR/$(basename "$zip")"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if $KIT_STARTED && ! $RESULTS_COPIED && ! $KEEP && [[ -n "$IP" ]]; then
    warn "Stopped before the results were copied: fetching what the kit wrote…"
    fetch_results || warn "No results on the instance to fetch"
  fi
  if [[ -n "$INSTANCE_ID" ]] && $KEEP; then
    log "Instance kept: $INSTANCE_ID  ssh -i $SSH_KEY_FILE ubuntu@$IP"
    log "  Terminate later: aws ec2 terminate-instances --instance-ids $INSTANCE_ID"
    exit "$rc"
  fi
  if [[ -n "$INSTANCE_ID" ]]; then
    log "Terminating $INSTANCE_ID…"
    aws ec2 terminate-instances --instance-ids "$INSTANCE_ID" --output text >/dev/null 2>&1 || \
      warn "terminate-instances failed: terminate $INSTANCE_ID by hand"
    aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID" 2>/dev/null || true
  fi
  if [[ -n "$SG_ID" ]]; then
    aws ec2 delete-security-group --group-id "$SG_ID" >/dev/null 2>&1 || \
      warn "Could not delete security group $SG_ID: delete it by hand"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

log "Caller : $(aws sts get-caller-identity --query Arn --output text)"
log "Region : $REGION   Type: $INSTANCE_TYPE   Git: $GIT   Suite: $SUITE ${KIT_ARGS:+  ($KIT_ARGS)}"

# ── Key pair (shared with juno-deploy.sh) ─────────────────────
if aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  [[ -f "$SSH_KEY_FILE" ]] || die "Key pair $KEY_NAME exists in AWS but $SSH_KEY_FILE is missing"
else
  log "Creating key pair $KEY_NAME…"
  mkdir -p "$(dirname "$SSH_KEY_FILE")"
  aws ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial --output text > "$SSH_KEY_FILE"
  chmod 600 "$SSH_KEY_FILE"
fi

# ── Golden AMI (existing, or baked now) ───────────────────────
AMI_ID=$(bash "$SCRIPT_DIR/make-ami.sh" --base "Ubuntu 22.04 LTS" --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" --key-file "$SSH_KEY_FILE" --region "$REGION") || die "make-ami.sh failed"
[[ -n "$AMI_ID" && "$AMI_ID" != "None" ]] || die "make-ami.sh returned no AMI ID"
log "AMI    : $AMI_ID"
AMI_GB=$(aws ec2 describe-images --image-ids "$AMI_ID" \
  --query "Images[0].BlockDeviceMappings[?DeviceName=='/dev/sda1'].Ebs.VolumeSize | [0]" --output text)
[[ "$AMI_GB" =~ ^[0-9]+$ ]] || die "Could not read the root volume size of $AMI_ID"
if [[ -z "$VOLUME_GB" ]]; then VOLUME_GB="$AMI_GB"
elif (( VOLUME_GB < AMI_GB )); then warn "--volume $VOLUME_GB is below the AMI snapshot ($AMI_GB GB): using $AMI_GB"; VOLUME_GB="$AMI_GB"; fi
log "Volume : ${VOLUME_GB} GB gp3"

# ── Subnets offering the type (default VPC) ───────────────────
SUBNETS=()
VPC_ID=""
for AZ in $(aws ec2 describe-instance-type-offerings --location-type availability-zone \
              --filters "Name=instance-type,Values=$INSTANCE_TYPE" \
              --query "InstanceTypeOfferings[].Location" --output text); do
  read -r SN VP < <(aws ec2 describe-subnets \
    --filters "Name=availabilityZone,Values=$AZ" "Name=defaultForAz,Values=true" \
    --query "Subnets[0].[SubnetId,VpcId]" --output text)
  if [[ -n "${SN:-}" && "$SN" != "None" ]]; then
    SUBNETS+=("$SN")
    [[ -z "$VPC_ID" ]] && VPC_ID="$VP"
  fi
done
[[ ${#SUBNETS[@]} -gt 0 ]] || die "$INSTANCE_TYPE has no default subnet in $REGION"

# ── Security group: SSH from this host only ───────────────────
MY_IP=$(curl -sf https://checkip.amazonaws.com) || die "Could not resolve this host's public IP"
SG_ID=$(aws ec2 create-security-group --group-name "juno-kit-sg-$(date +%s)" \
  --description "juno test-kit run (temporary)" --vpc-id "$VPC_ID" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG_ID" \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=${MY_IP}/32,Description=SSH}]" \
  >/dev/null
log "SG     : $SG_ID (SSH from this host)"

# ── Launch (tagged Project=juno at launch: juno-bot may only manage tagged instances)
ERR=$(mktemp)
for SN in "${SUBNETS[@]}"; do
  if INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" --count 1 \
        --key-name "$KEY_NAME" --subnet-id "$SN" --security-group-ids "$SG_ID" --associate-public-ip-address \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=${VOLUME_GB},VolumeType=gp3,DeleteOnTermination=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=juno-test-kit},{Key=Project,Value=juno}]" \
        --query "Instances[0].InstanceId" --output text 2>"$ERR"); then
    break
  fi
  INSTANCE_ID=""
  grep -qE 'InsufficientInstanceCapacity|Unsupported' "$ERR" || { cat "$ERR"; rm -f "$ERR"; die "run-instances failed"; }
  warn "No capacity in subnet $SN, trying the next one…"
done
rm -f "$ERR"
[[ -n "$INSTANCE_ID" ]] || die "No subnet had capacity for $INSTANCE_TYPE"
log "Instance: $INSTANCE_ID — waiting for running…"
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
  --query "Reservations[0].Instances[0].PublicIpAddress" --output text)

log "Waiting for SSH on $IP…"
for _ in $(seq 1 40); do rssh true 2>/dev/null && break; sleep 6; done
rssh true || die "SSH did not come up on $IP"

# ── Checkouts, then the detached kit run ──────────────────────
log "Cloning juno and juno-test-kit at $GIT…"
rssh "set -e; cloud-init status --wait >/dev/null 2>&1 || true; mkdir -p ~/juno-space && cd ~/juno-space
      git clone -q --depth 1 --branch '$GIT' $REPO_BASE/juno.git
      git clone -q --depth 1 --branch '$GIT' $REPO_BASE/juno-test-kit.git
      java -version 2>&1 | head -1; mvn -v 2>/dev/null | head -1"

log "Running ./juno-kit.sh --suite $SUITE --yes --no-color $KIT_ARGS"
# Only the nohup command goes to the background (braces), with every stream redirected,
# so this SSH call returns at once; '&' at the end of an && chain would background the
# whole chain, keep the SSH channel open until the kit ends, and race the pid file.
rssh "cd ~/juno-space/juno-test-kit && rm -f ~/kit.exit ~/kit.pid && : > ~/kit-console.log && \
      { nohup bash -c './juno-kit.sh --suite $SUITE --yes --no-color $KIT_ARGS > ~/kit-console.log 2>&1; echo \$? > ~/kit.exit' \
          >/dev/null 2>&1 < /dev/null & echo \$! > ~/kit.pid; }"
KIT_STARTED=true

# Live console: tail -F over SSH, ended by tail itself when the kit process exits (--pid).
# A dropped connection reconnects and resumes after the lines already shown; every line
# is also kept locally.
mkdir -p "$OUT_DIR"
LOCAL_LOG="$OUT_DIR/kit-console-${INSTANCE_ID}.log"
: > "$LOCAL_LOG"
log "Console copy: $LOCAL_LOG   (also: ssh -i $SSH_KEY_FILE ubuntu@$IP tail -f kit-console.log)"
while true; do
  SHOWN=$(wc -l < "$LOCAL_LOG")
  rssh "tail -n +$(( SHOWN + 1 )) -F --pid=\$(cat ~/kit.pid) ~/kit-console.log 2>/dev/null" 2>/dev/null \
    | tee -a "$LOCAL_LOG" || true
  EXIT_CODE=$(rssh "cat ~/kit.exit 2>/dev/null" 2>/dev/null || true)
  [[ -n "$EXIT_CODE" ]] && break
  warn "Console stream ended before the kit did; reconnecting in ${POLL_SECONDS}s…"
  sleep "$POLL_SECONDS"
done
log "juno-kit.sh exited $EXIT_CODE"

fetch_results || die "No results zip on the instance (console log copied; rerun with --keep to inspect)"
exit 0
}
