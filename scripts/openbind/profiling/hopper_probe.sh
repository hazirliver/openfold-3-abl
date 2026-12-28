#!/bin/bash
# Rehearse or submit one isolated H100 validation job on the current pilot stage.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
base=3fa4cbbd4b1cb40a6ee65fc1d5a61d829d74e569
action=${1:?dry or submit}
case "$action" in dry|submit) ;; *) exit 2 ;; esac
experiment=${2:?experiment name}
target=${3:?token count or cuEq capture job ID}
worker=${4:?expected worker name}
[[ $worker =~ ^worker-[0-9]+$ ]]
files=(hopper.sbatch)
# All snapshots using the shared reader must include its lazy validators.
readers=(hopper_checks.py check_shape_sustain.py check_shape_power.py
    check_pair_groups.py check_transition_tiles.py check_bmm_pack.py
    check_residual_bf16.py residual_bf16.py check_bias_layout.py check_bias_sdpa.py check_bias_adds.py check_bias_out.py
    check_gate_bf16.py gate_bf16.py check_projection_gate.py projection_gate.py
    check_head_projection.py head_projection.py
    projection_power.py check_compile_restart.py check_loss_compile.py check_loss_reuse.py)
case "$experiment" in
    shape-power)
        [[ $target == full ]]
        files+=(check_shape_power.py)
        ;;
    shape-sustain)
        [[ $target == full ]]
        files+=(check_shape_power.py check_shape_sustain.py)
        ;;
    pair-dispatch)
        [[ $target == full ]]
        files+=(test_pair_norm_dispatch.py pair-norm.patch pair_norm.py)
        ;;
    pair-norm|pair-bf16)
        [[ $target =~ ^(8180|8181|8192)$ ]]
        files+=(check_pair_norm.py pair_norm.py pair_norm_bf16.py)
        ;;
    pair-grad)
        [[ $target =~ ^(8180|8181|8192)$ ]]
        files+=(check_pair_norm.py check_pair_grad.py pair_norm.py pair_norm_bf16.py pair_norm_grad.py)
        ;;
    norm-counters)
        [[ $target == 8181 ]]
        files+=(norm_counters.sh norm_counters.py norm_extract.py check_pair_norm.py
            pair_norm.py pair_norm_bf16.py pair_norm_grad.py hopper_extract.py "${readers[@]}")
        ;;
    group-index)
        [[ $target == 384 ]]
        files+=(check_group_index.py group-index.patch)
        ;;
    pair-groups)
        [[ $target == 384 ]]
        files+=(check_pair_groups.py)
        ;;
    transition-tiles|transition-sweep)
        [[ $target == 768 ]]
        files+=(check_transition_tiles.py)
        ;;
    bmm-pack)
        [[ $target == 768 ]]
        files+=(check_bmm_pack.py)
        ;;
    head-projection)
        [[ $target == 768 ]]
        files+=("${readers[@]}")
        ;;
    output-gate|output-vjp|output-leaf)
        [[ $target == 768 ]]
        files+=("${readers[@]}" check_output_gate.py output_gate_receipt.py output_gate.py)
        if [[ $experiment == output-vjp || $experiment == output-leaf ]]; then
            files+=(check_output_vjp.py output_gate_vjp.py)
        fi
        if [[ $experiment == output-leaf ]]; then
            files+=(check_output_leaf.py output_gate_leaf.py)
        fi
        ;;
    projection-gate)
        [[ $target == 768 ]]
        files+=(check_projection_gate.py projection_gate.py gate_bf16.py
                check_transition_tiles.py projection_power.py check_shape_sustain.py check_shape_power.py)
        ;;
    gate-bf16)
        [[ $target == 768 ]]
        files+=(gate_bf16.py check_gate_bf16.py residual_bf16.py check_residual_bf16.py)
        ;;
    residual-bf16)
        [[ $target == 768 ]]
        files+=(residual_bf16.py check_residual_bf16.py)
        ;;
    residual-counters)
        [[ $target == 768 ]]
        files+=(residual_counters.sh residual_counters.py residual_extract.py
            hopper_extract.py "${readers[@]}"
            norm_extract.py norm_counters.py check_pair_norm.py pair_norm.py
            pair_norm_bf16.py pair_norm_grad.py)
        ;;
    bias-layout)
        [[ $target =~ ^(384|640|768)$ ]]
        files+=(check_bias_layout.py)
        ;;
    bias-out)
        [[ $target == 768 ]]
        files+=(check_bias_layout.py check_bias_adds.py check_bias_out.py)
        ;;
    bias-adds)
        [[ $target == 768 ]]
        files+=(check_bias_layout.py check_bias_adds.py)
        ;;
    bias-softmax)
        [[ $target == 768 ]]
        files+=("${readers[@]}" bias_softmax.py check_bias_softmax.py bias_softmax_report.py)
        ;;
    bias-sdpa)
        [[ $target == 768 ]]
        files+=(check_bias_layout.py check_bias_sdpa.py)
        ;;
    pair-swiglu)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_pair_swiglu.py)
        ;;
    packed-qkv)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_packed_qkv.py packed-qkv.patch)
        ;;
    hybrid-attn)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_hybrid_attn.py hybrid-attn.patch)
        ;;
    compile-restart)
        [[ $target == 4401 ]]
        files+=(check_compile_restart.py check_loss_compile.py check_loss_reuse.py loss-reuse.patch)
        ;;
    loss-reuse|loss-compile)
        [[ $target =~ ^(4401|14388)$ ]]
        files+=(check_loss_reuse.py loss-reuse.patch)
        if [[ $experiment == loss-compile ]]; then files+=(check_loss_compile.py); fi
        ;;
    rollout-bias)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_rollout_bias.py rollout-bias.patch)
        ;;
    rollout-graph)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_rollout_bias.py check_rollout_graph.py)
        ;;
    rollout-replay|rollout-amp|denoise-graph|denoise-amp)
        [[ $target =~ ^(128|384|640|768)$ ]]
        files+=(check_rollout_bias.py check_rollout_replay.py rollout-graph.patch)
        if [[ $experiment == denoise-graph || $experiment == denoise-amp ]]; then files+=(check_denoise_graph.py); fi
        ;;
    ema-foreach)
        [[ $target == full ]]
        files+=(check_ema.py ema-foreach.patch)
        ;;
    grad-runs)
        [[ $target == full ]]
        files+=(check_grad_runs.py grad-runs.patch)
        ;;
    grad-foreach)
        [[ $target == full ]]
        files+=(check_grad_foreach.py check_grad_runs.py grad-foreach.patch)
        ;;
    tpf-joint-build)
        [[ $target == 768 ]]
        files+=(hopper_attention.py tpf_tune_sr.py tpf_replay_cache.py "${readers[@]}"
            tpf_tune_banks.py tpf_tune_stats.py tpf_pv_variant.py tpf_pv.py
            tpf_dkv_variant.py tpf_dkv.py tpf_dkv_stats.py tpf_joint.py tpf_joint_build.py)
        ;;
    attention|shadow-delta|sr-bound|sr-banks|sr-counters|sr-stats|tpf-replay-cache|tpf-pv|tpf-dkv|tpf-joint)
        [[ $target =~ ^[1-9][0-9]+$ ]]
        files+=(hopper_attention.py)
        if [[ $experiment == shadow-delta ]]; then files+=(tpf_tune_delta.py); fi
        if [[ $experiment == sr-bound ]]; then files+=(tpf_tune_sr.py); fi
        if [[ $experiment == tpf-replay-cache || $experiment == tpf-pv || $experiment == tpf-dkv || $experiment == tpf-joint ]]; then
            [[ $target == 8138 ]]
            files+=(tpf_tune_sr.py tpf_replay_cache.py "${readers[@]}")
            if [[ $experiment == tpf-joint ]]; then
                files+=(tpf_tune_banks.py tpf_tune_stats.py tpf_pv_variant.py tpf_pv.py
                    tpf_dkv_variant.py tpf_dkv.py tpf_dkv_stats.py tpf_joint.py)
            fi
            if [[ $experiment == tpf-pv ]]; then files+=(tpf_pv_variant.py tpf_pv.py); fi
            if [[ $experiment == tpf-dkv ]]; then files+=(tpf_dkv_variant.py tpf_dkv.py); fi
        fi
        if [[ $experiment == sr-banks || $experiment == sr-counters || $experiment == sr-stats ]]; then
            [[ $target == 8138 ]]
            files+=(tpf_tune_sr.py tpf_tune_banks.py)
            if [[ $experiment == sr-stats ]]; then files+=(tpf_tune_stats.py); fi
            if [[ $experiment == sr-counters ]]; then files+=(sr_counters.sh); fi
        fi
        ;;
    *) exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$tmp"' EXIT
git archive "$base" openfold3 pyproject.toml | tar xf - -C "$tmp"
tools=scripts/openbind/profiling
mkdir -p "$tmp/$tools"
cp scripts/openbind/turbo.py "$tmp/scripts/openbind/"
for f in "${files[@]}"; do cp "$tools/$f" "$tmp/$tools/"; done
cd "$tmp"
if [[ $experiment == bias-softmax ]]; then
    # The existing 9505 runner already has the correct dimensions and options.
    sed -i -e 's/^    bias-adds)$/    bias-softmax)/' \
        -e 's/\.profiling\.check_bias_adds /\.profiling.check_bias_softmax /' "$tools/hopper.sbatch"
    grep -Fxq "    bias-softmax)" "$tools/hopper.sbatch"
    grep -Fq ".profiling.check_bias_softmax --hopper --tokens \"\$2\" | tee check.log" "$tools/hopper.sbatch"
fi
if [[ $experiment == output-gate || $experiment == output-vjp || $experiment == output-leaf ]]; then
    # Adapt only the disposable one-GPU runner. Preserve prior manifests.
    module=check_${experiment//-/_}
    sed -i -e "s/^    gate-bf16)$/    $experiment)/" \
        -e "s/\\.profiling\\.check_gate_bf16 |/.profiling.$module |/" "$tools/hopper.sbatch"
    grep -Fxq "    $experiment)" "$tools/hopper.sbatch"
    grep -Fq ".profiling.$module | tee check.log" "$tools/hopper.sbatch"
fi
bash -n "$tools/hopper.sbatch"
for file in "${files[@]}"; do
    if [[ $file == *.patch ]]; then git apply --check "$tools/$file"; fi
done
if [[ $experiment == pair-dispatch ]]; then
    patch --silent --batch --fuzz=0 --reject-file=- -o "$tools/pair_norm_staged.py" \
        openfold3/core/model/latent/base_blocks.py < "$tools/pair-norm.patch"
fi
# Check direct imports in the actual snapshot, outside the full checkout.
python3 -B - <<'PY'
import ast
from pathlib import Path

for path in Path("scripts").rglob("*.py"):
    for node in ast.walk(ast.parse(path.read_text())):
        modules = []
        if isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        for module in modules:
            if module.startswith("scripts."):
                target = Path(*module.split("."))
                if not (target.is_dir() or target.with_suffix(".py").is_file()):
                    raise SystemExit(f"{path.name} requires missing module {module}")
PY
find openfold3 scripts pyproject.toml -type f -print0 | sort -z | xargs -0 sha256sum > hopper.sha256
sha256sum --quiet -c hopper.sha256
sha256sum hopper.sha256
printf '%s %s %s %s\n' "$action" "$experiment" "$target" "$worker"
if [[ $action == dry ]]; then exit 0; fi
[[ ${OF3_HOST:?} != -* && ${OF3_STAGE:?} =~ ^/data/[a-zA-Z0-9_./-]+$ ]]
remote=$(cat <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
test -O pilot.env
set -a
source ./pilot.env >/dev/null
set +a
test "$STAGE" = "$PWD"
export RUNTIME=8399
grep -Fxq turbopairformer==0.1.3.post1 "env/installed-$RUNTIME.txt"
test -s "env/runtime-$RUNTIME.tar"
test -s "env/runtime-$RUNTIME.sha256"
sinfo -p main -N -h -t idle -o '%N %G' | awk -v w="$4" '$1==w && /h100.*:8/ {found=1} END{exit !found}'
target=$3
if [[ $2 == attention || $2 == shadow-delta || $2 == sr-bound || $2 == sr-banks || $2 == sr-counters || $2 == sr-stats ||
      $2 == tpf-replay-cache || $2 == tpf-pv || $2 == tpf-dkv || $2 == tpf-joint || $2 == pair-norm || $2 == pair-bf16 || $2 == pair-grad || $2 == norm-counters ]]; then
    tensor=attention.pt
    if [[ $2 == pair-norm || $2 == pair-bf16 || $2 == pair-grad || $2 == norm-counters ]]; then tensor=norm.pt; fi
    matches=()
    for d in "$STAGE"/profiling/h100-20261223/cueq-*-case.*; do
        if [[ -e $d/id && $(cat "$d/id") == "$target" && -s $d/rank-0/$tensor && -e $d/partial-verified ]]; then
            matches+=("$d")
        fi
    done
    [[ ${#matches[@]} == 1 ]]
    target=${matches[0]}
fi
dest=$(mktemp -d "$STAGE/profiling/hopper-XXXXXXXX")
cd "$dest"
tar xzf -
sha256sum --quiet -c hopper.sha256
echo "Probe ${dest##*/}"
printf '%s %s %s\n' "$2" "$3" "$4" > selection
limits=()
if [[ $2 == tpf-joint-build ]]; then limits+=(--time=00:20:00); fi
if [[ $2 == output-gate || $2 == output-vjp || $2 == output-leaf ]]; then limits+=(--time=00:06:00); fi
if [[ $2 == bias-softmax || $2 == bias-adds || $2 == bias-out || $2 == head-projection || $2 == denoise-amp ]]; then limits+=(--time=00:10:00); fi
sbatch --parsable "${limits[@]}" -w "$4" -J "of3-$2" --output="$dest/job.log" scripts/openbind/profiling/hopper.sbatch "$2" "$target" | tee id
REMOTE
)
# Quote the entire remote program for the login shell. stdin carries the archive.
command=$(python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' bash -c "$remote" bash "$OF3_STAGE" "$experiment" "$target" "$worker")
tar czf - . | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$OF3_HOST" "$command"
