#!/bin/bash
# [--warm|--gate|--gate-grad|--precise|--panel CONFIG] dry|check|submit CAMPAIGN GPUS_PER_NODE WORKER [WORKER]
set -euo pipefail
umask 077
probe=flat_bench
files=(flat_bench.py flat_bench.sbatch flat_postclip.py)
if [[ ${1:-} == --warm ]]; then
    probe=warm_extensions
    files=(warm_extensions.py warm_extensions.sbatch)
    shift
elif [[ ${1:-} == --gate ]]; then
    probe=gate_bench
    files=(gate_bench.py gate_bench.sbatch gate_kernel.py)
    shift
elif [[ ${1:-} == --gate-grad ]]; then
    probe=gate_grad
    files=(gate_grad.py gate_kernel.py gate_vjp.py)
    shift
elif [[ ${1:-} == --precise ]]; then
    probe=gate_precise
    files=(gate_grad.py gate_precise.py)
    shift
elif [[ ${1:-} == --panel ]]; then
    probe=latency_quality
    files=(latency_quality.sbatch)
    config=$(realpath -e "$2")
    shift 2
fi
[[ $# == 4 || $# == 5 ]]
[[ $1 =~ ^(dry|check|submit)$ && $2 =~ ^repeat-[a-zA-Z0-9]{8}$ ]]
action=$1 campaign=$2 gpu=$3
shift 3
case $probe in
    flat_bench) [[ $#:$gpu =~ ^(1:8|2:4|2:8)$ ]] ;;
    warm_extensions) [[ $#:$gpu == 1:8 ]] ;;
    gate_bench|gate_grad|gate_precise|latency_quality) [[ $#:$gpu == 1:1 ]] ;;
esac
for node in "$@"; do [[ $node =~ ^worker-[0-9]+$ ]]; done
folder=$(mktemp -d)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$folder"' EXIT
cd "$(dirname "$0")"
cp "${files[@]}" "$folder/"
if [[ $probe == latency_quality ]]; then
    tools=scripts/openbind/profiling
    mkdir -p "$folder/$tools"
    cp "$config" "$folder/endpoint.json"
    files+=(endpoint.json)
    for file in latency_quality.py zip_{quality,results,compare,replay}.py; do
        cp "$file" "$folder/$tools/"
        files+=("$tools/$file")
    done
elif [[ $probe == gate_precise ]]; then
    sed -i 's/from gate_vjp import Gate/from gate_precise import Gate/' "$folder/gate_grad.py"
    grep -Fq 'from gate_precise import Gate' "$folder/gate_grad.py"
    sed 's/python -B gate_bench.py/python -B gate_grad.py/' gate_bench.sbatch > "$folder/gate_precise.sbatch"
    files+=(gate_precise.sbatch)
elif [[ $probe == gate_grad ]]; then
    sed 's/python -B gate_bench.py/python -B gate_grad.py/' gate_bench.sbatch > "$folder/gate_grad.sbatch"
    files+=(gate_grad.sbatch)
fi
cd "$folder"
printf '%s\n' "$@" | sort -u > nodes
[[ $(wc -l < nodes) == "$#" ]]
bash -n "$probe.sbatch"
sha256sum "${files[@]}" nodes > inputs.sha256
digest=$(sha256sum inputs.sha256 | cut -d' ' -f1)
echo "$probe, ${#}x$gpu, $digest"
[[ $action != dry ]] || exit 0
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ && $OF3_STAGE/ != */../* ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
[[ $STAGE == "$PWD" && -s env/runtime-8399.tar && -O profiling/$2 ]]
echo "cec22f1dd60ae94e9e6b3403f39306775e451f249cfe2bf1e7fad9f02cc79622  profiling/$2/plan.json" | sha256sum --quiet -c -
campaign=$2 action=$3 digest=$4 gpu=$5 probe=$6
shift 6
prefix=flat
case $probe in
    flat_bench|gate_bench|gate_grad|gate_precise) per=1 ;;
    latency_quality) per=1 prefix=zip-eval ;;
    warm_extensions) per=8 ;;
    *) exit 2 ;;
esac
available() {
    for node in "$@"; do
        [[ -z $(squeue -ah -t PENDING -w "$node" -o %i) ]]
        sinfo -p main -N -h -t idle -o '%N %G' | awk -v w="$node" '$1==w && /h100.*:8/ {f=1} END{exit !f}'
    done
}
available "$@"
[[ $action != check ]] || exit 0
dest=$(mktemp -d "$STAGE/profiling/$prefix-XXXXXXXX")
cd "$dest"
tar xf -
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$digest" ]]
sha256sum --quiet -c inputs.sha256
printf '%s\n' "$@" | sort -u | cmp - nodes
available "$@"
for var in "${!SBATCH_@}"; do unset "$var"; done
echo "${dest##*/}"
sbatch --parsable -w "$(paste -sd, nodes)" -N "$#" --ntasks-per-node="$per" \
    --gres="gpu:nvidia_h100_80gb_hbm3:$gpu" "$probe.sbatch" "$digest" "$campaign" "$gpu" | tee id
REMOTE
)
bash -n -c "$remote"
command=$(python3 -BS -c 'import shlex,sys;print(shlex.join(sys.argv[1:]))' \
    bash -c "$remote" bash "$OF3_STAGE" "$campaign" "$action" "$digest" "$gpu" "$probe" "$@")
if [[ $action == check ]]; then
    ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command" </dev/null
else
    tar cf - . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
fi
