#!/bin/bash
# Literal job snippets and --wrap variables expand in the scheduled job.
# shellcheck disable=SC2016
# Run from a fresh snapshot root. Never reuse an experiment directory.
set -euo pipefail
umask 077
export PAIR_ROOT="$PWD"
action=${1:?}
node=${2:-auto}
[[ $action == dry || $action == submit ]]
OF3_SHARED_GRAPH_LOOP=$(python3 -c 'import json; print(int(json.load(open("plan.json")).get("shared_graph_loop",False)))')
export OF3_SHARED_GRAPH_LOOP
if [[ -f "$PAIR_ROOT/candidate/src/scripts/openbind/profiling/compile_chunk.py" ]]; then
    export TORCHINDUCTOR_COMPILE_THREADS=2
fi
mkdir "$PAIR_ROOT/submission"
if [[ $action == dry ]]; then
    # Actual launcher and generated jobs, with submission replaced locally.
    export STAGE="$PWD" RUNTIME=0 PARENT=rehearsal CONTROL_A=rehearsal
    node=dry
    sbatch() {
        local n
        n=$(wc -l < "$PAIR_ROOT/submission/commands")
        printf '%q ' "$@" >> "$PAIR_ROOT/submission/commands"
        printf '\n' >> "$PAIR_ROOT/submission/commands"
        echo "$((100+n))"
    }
    export -f sbatch
    touch submission/commands
else
    test "$PWD" != "$STAGE"
    if [[ $node == auto ]]; then
        node=$(sinfo -p main -N -h -t idle -o '%N %G' | awk '/h100.*:8/ {print $1}' | sort -u | sed -n '1p')
    fi
    [[ -n $node ]] || { echo 'No idle H100 node. Use --node to queue on a specific node.' >&2; exit 1; }
    test -s "$STAGE/runs/$PARENT/checkpoints/last.ckpt"
fi
python3 - <<'PY' > submission/queue
import json
from pathlib import Path
p=json.load(open('plan.json'))
tools = Path('candidate/src/scripts/openbind/profiling')
if 'zip16_pair' in p or (tools / 'zip16_stage.py').exists():
 import os,sys
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 from scripts.openbind.profiling import rerun, zip16_stage
 zip16_stage.stage(Path.cwd(), p)
 if Path(os.environ['STAGE']) != Path.cwd() and (
     os.environ['PARENT'] != 'parent-native-384-8433'
     or os.environ['RUNTIME'] != '8399'
     or os.environ['AUDIT_384'] != 'audit-8431'
     or os.environ['OF3_GRAPH_REFERENCE'] != rerun.GRAPH_REFERENCE):
  raise ValueError('Wrong two-host ZIP parent, runtime, audit or schedule')
if 'stack16' in p or p['case']=='candidate-scale' or (tools/'stack16.py').exists():
 import os,sys
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 from scripts.openbind.profiling import rerun, stack16
 from scripts.openbind.profiling.graph_depth import sources
 rerun.validate_stack16(p)
 root=Path.cwd()
 sources(root,p)
 if rerun.sha(root/'candidate.patch') != rerun.STACK_PLACEMENT_PATCH:
  raise ValueError('Unexpected 768 source change')
 stage=Path(os.environ['STAGE'])
 if stage != root:
  if (os.environ['PARENT'] != 'parent-native-384-8433'
      or os.environ['RUNTIME'] != '8399'
      or stage / os.environ['AUDIT_768'] != stage / 'audit-8432'
      or os.environ['OF3_GRAPH_REFERENCE'] != rerun.GRAPH_REFERENCE):
   raise ValueError('Wrong 16-rank parent, audit or schedule')
  stack16.schedule(stage)
  if p['case']=='candidate-scale':
   ref = stage / p['stack16_smoke_reference']
   if (stage / os.environ['OF3_SCALE_SMOKE'] != ref or ref.resolve()!=ref
       or json.loads((ref.parents[2]/'plan.json').read_bytes())['case']!='candidate-smoke'):
    raise ValueError('Wrong 16-rank reference')
   stack16.extract(ref.parents[2],int(ref.name.split('-')[-1]))
if ('index_pair_384' in p or (tools / 'zip_index_rank.py').exists()
    or 'suffix_pair_384' in p or (tools / 'zip_suffix_rank.py').exists()
    or 'norm_pair_384' in p or (tools / 'zip_norm_rank.py').exists()):
 import os, sys
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 if 'suffix_pair_384' in p or (tools / 'zip_suffix_rank.py').exists():
  from scripts.openbind.profiling import zip_suffix as comparison
 elif 'norm_pair_384' in p or (tools / 'zip_norm_rank.py').exists():
  from scripts.openbind.profiling import zip_norm as comparison
 else:
  from scripts.openbind.profiling import zip_index as comparison
 comparison.stage(Path.cwd(), p)
 stage = Path(os.environ['STAGE'])
 if stage != Path.cwd() and (
     os.environ['PARENT'] != 'parent-cueq-384-8051'
     or os.environ['RUNTIME'] != '8399'
     or stage / os.environ['AUDIT_384'] != stage / 'audit-8047'):
  raise ValueError('Wrong depth-12 comparison parent, runtime or audit')
if 'receiver_pair_384' in p or ((tools / 'zip_receive_rank.py').exists() and 'suffix_gc_sha256' not in p):
 import os, sys
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 from scripts.openbind.profiling import graph_depth, rerun, zip_compare, zip_receive
 zip_receive.validate_plan(p)
 zip_receive.check_gc_files(tools, p)
 graph_depth.sources(Path.cwd(), p)
 for side in ('baseline','candidate'):
  zip_compare.check_helpers(Path(side) / 'src', p['experiment'])
 if (rerun.sha(tools / 'queue_thread.py') != p['receiver_sha256']
     or rerun.sha(tools / 'receive_rank.py') != rerun.RECEIVE_RANK_SHA256
     or rerun.sha(tools / 'zip_receive_rank.py') != rerun.ZIP_RECEIVE_RANK_SHA256):
  raise ValueError('Unexpected depth-12 receiver files')
 stage = Path(os.environ['STAGE'])
 if stage != Path.cwd() and (
     os.environ['PARENT'] != 'parent-cueq-384-8051'
     or os.environ['RUNTIME'] != '8399'
     or stage / os.environ['AUDIT_384'] != stage / 'audit-8047'):
  raise ValueError('Wrong depth-12 receiver parent, runtime or audit')
if p['case'] == 'candidate-nsys' or any('candidate-nsys' in job for job in p['jobs']+p.get('profiles',[])):
 import sys
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 from scripts.openbind.profiling.rerun import validate_graph_probe
 validate_graph_probe(p)
stack_cases = {'candidate-phases', 'candidate-placement', 'receiver-pair', 'candidate-sync', 'candidate-receive',
               'stack-index-pair', 'candidate-control', 'candidate-index',
               'stack-adds-pair', 'candidate-adds-original', 'candidate-adds-fused',
               'stack-head-pair', 'candidate-head-original', 'candidate-head-direct',
               'stack-joint-pair', 'candidate-joint-original', 'candidate-joint-tiles',
               'stack-optimizer-pair', 'candidate-compiled', 'candidate-batched',
               'bmm-pair', 'candidate-stock', 'candidate-pack',
               'gate-pair', 'candidate-unfused', 'candidate-gated',
               'residual-pair', 'candidate-plain', 'candidate-fused'}
if p['case'] in stack_cases or any(stack_cases.intersection(job) for job in p['jobs']+p.get('profiles',[])):
 import os, sys
 from pathlib import Path
 sys.dont_write_bytecode=True
 sys.path.insert(0,'candidate/src')
 from scripts.openbind.profiling import rerun
 from scripts.openbind.profiling.graph_depth import sources
 if p['case'] in ('candidate-placement', 'receiver-pair', 'bmm-pair', 'residual-pair', 'gate-pair', 'stack-index-pair', 'stack-optimizer-pair', 'stack-adds-pair','stack-head-pair','stack-joint-pair'):
  if p['case'] == 'stack-index-pair':
   from scripts.openbind.profiling import stack_index_pair
   stack_index_pair.stage(Path.cwd(),p)
  elif p['case'] == 'stack-adds-pair':
   from scripts.openbind.profiling import stack_adds_pair
   stack_adds_pair.stage(Path.cwd(),p)
  elif p['case'] == 'stack-head-pair':
   from scripts.openbind.profiling import stack_head_pair
   stack_head_pair.stage(Path.cwd(),p)
  elif p['case'] == 'stack-joint-pair':
   from scripts.openbind.profiling import stack_joint_pair
   stack_joint_pair.stage(Path.cwd(),p)
  elif p['case'] == 'stack-optimizer-pair':
   from scripts.openbind.profiling import stack_optimizer_pair
   stack_optimizer_pair.stage(Path.cwd(),p)
  elif p['case'] == 'receiver-pair':
   rerun.validate_receiver_pair(p)
   tools = Path('candidate/src/scripts/openbind/profiling')
   if (rerun.sha(tools / 'queue_thread.py') != p['receiver_sha256']
       or rerun.sha(tools / 'receive_rank.py') != rerun.RECEIVE_RANK_SHA256):
    raise ValueError('Unexpected receiver or entry point')
  elif p['case'] == 'gate-pair':
   rerun.validate_gate_pair(p)
   rerun.check_gate_files(Path('candidate/src/scripts/openbind/profiling'))
  elif p['case'] == 'residual-pair':
   rerun.validate_residual_pair(p)
   rerun.check_residual_files(Path('candidate/src/scripts/openbind/profiling'))
  elif p['case'] == 'bmm-pair':
   rerun.validate_bmm_pair(p)
   rerun.check_bmm_files(Path('candidate/src/scripts/openbind/profiling'))
  else:
   rerun.validate_stack_placement(p)
  for file, key in [('candidate.patch','patch_sha256'),
                    ('candidate/src/scripts/openbind/dispatch.py','chunk_dispatch_sha256'),
                    ('candidate/src/scripts/openbind/profiling/compile_chunk.py','chunk_sha256')]:
   if rerun.sha(Path(file)) != p[key]:
    raise ValueError('Unexpected stack placement source or observer')
  stage = Path(os.environ['STAGE'])
  if stage != Path.cwd() and (
      os.environ['PARENT'] != 'parent-cueq-384-8051'
      or os.environ['RUNTIME'] != '8399'
      or stage / os.environ['AUDIT_768'] != stage / 'audit-8050'
      or os.environ['OF3_PROBE_REFERENCE'] != p['phase_probe_reference']):
   raise ValueError('Wrong placement parent, runtime, audit or reference')
  if p['case'] == 'stack-index-pair' and stage != Path.cwd():
   stack_index_pair.references(stage)
  if p['case'] == 'stack-optimizer-pair' and stage != Path.cwd():
   stack_optimizer_pair.references(stage)
  if p['case'] == 'stack-adds-pair' and stage != Path.cwd():
   stack_adds_pair.preflight(Path.cwd(),stage)
  if p['case'] == 'stack-head-pair' and stage != Path.cwd():
   stack_head_pair.preflight(Path.cwd(),stage)
  if p['case'] == 'stack-joint-pair' and stage != Path.cwd():
   stack_joint_pair.preflight(Path.cwd(),stage)
  if p['case'] in ('receiver-pair', 'bmm-pair', 'residual-pair', 'gate-pair', 'stack-adds-pair','stack-head-pair','stack-joint-pair') and stage != Path.cwd():
   from scripts.openbind.profiling import suite
   reference = stage / p['phase_probe_reference']
   if rerun.sha(reference.parents[1] / 'preflight/core') != rerun.PHASE_CORE:
    raise ValueError('Wrong archived receiver reference')
   suite.receiver_evidence(p, reference, reference=True)
 else:
  rerun.validate_phase_probe(p)
 sources(Path.cwd(), p)
for side,key,mode in p['jobs']+p.get('profiles',[]):
 backend=p['backend']
 if p['case']=='suite':
  backend=p['candidate_backend'] if side=='candidate' else key.split('-')[0]
 print(side,key,mode,backend,p['crop'],p['rank'],p['first']-1,p['last']+1,400 if mode=='off' else p['stop'],p.get('nodes',1),p.get('per_node',8),int(p.get('expandable',False)),p.get('train_seed',42),int(p.get('observe',0)),int(p.get('compile_triangles',False)))
PY
unset RETRY AFTER_OK
while read -r side key mode backend crop rank lo hi stop nodes per expandable seed observe compiled; do
    unset OF3_OBSERVE OF3_REPLAY OF3_OUTER_ONLY
    ledger=submission/ids
    if [[ $key == candidate-phases ]]; then
        [[ $observe == 1 && $mode == markers && $side == candidate ]]
        export OF3_OBSERVE="$PAIR_ROOT/observations/$key" OF3_OUTER_ONLY=1
    elif [[ $observe == 1 && $mode == off ]]; then
        # A clean round has the same key on both sides of an S01 comparison.
        export OF3_OBSERVE="$PAIR_ROOT/observations/$key"
        if [[ $key == clean-* ]]; then
            export OF3_OBSERVE="$PAIR_ROOT/observations/$side-$key"
        fi
    elif [[ $observe == 1 && $mode == nsys ]]; then
        export OF3_REPLAY="${key%-profile}-1" OF3_OUTER_ONLY="$compiled"
        ledger=submission/profiles
    fi
    export OF3_TRAIN_SEED=$seed
    unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
    if [[ $expandable == 1 ]]; then export PYTORCH_ALLOC_CONF=expandable_segments:True; fi
    export OF3_NODES=$nodes OF3_PER_NODE=$per OF3_AUDIT_RANKS=$((nodes*per))
    export C="$PAIR_ROOT/$side" RUN_KEY="$key" FIRST="$lo" LAST="$hi" STOP="$stop" DETAIL_RANK="$rank"
    if [[ $action == dry ]]; then
        (cd "$C/src"; sha256sum --quiet -c "$C/preflight/core"; sha256sum --quiet -c "$C/preflight/helpers")
    fi
    id=$(bash "$C/src/scripts/openbind/profiling/launch.sh" "$backend" "$crop" "$mode" "$node")
    [[ $id =~ ^[0-9]+$ ]]
    printf '%s %s %s\n' "$side" "$key" "$id" | tee -a "$ledger"
    export AFTER_OK="$id"
done < submission/queue
if [[ -f candidate/src/scripts/openbind/profiling/zip16_stage.py ]]; then
    [[ -s baseline/plan/clean-1 && -s candidate/plan/clean-1 ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Two-host decoder comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -f candidate/src/scripts/openbind/profiling/zip_suffix_rank.py ]]; then
    [[ -s baseline/plan/clean-1 && -s candidate/plan/clean-1 ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Depth-12 checkpoint suffix comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -f candidate/src/scripts/openbind/profiling/zip_norm_rank.py ]]; then
    [[ -s baseline/plan/clean-1 && -s candidate/plan/clean-1 ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Depth-12 ordered normalization comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -f candidate/src/scripts/openbind/profiling/zip_index_rank.py ]]; then
    [[ -s baseline/plan/clean-1 && -s candidate/plan/clean-1 ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Depth-12 ordered indexing comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -f candidate/src/scripts/openbind/profiling/zip_receive_rank.py ]]; then
    [[ -s candidate/plan/clean-1 && -s candidate/plan/clean-2 && ! -e baseline/plan ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Depth-12 receiver comparison in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e baseline/plan/candidate-compiled || -e candidate/plan/candidate-batched ]]; then
    [[ -s baseline/plan/candidate-compiled && -s candidate/plan/candidate-batched ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Compiled optimizer comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -e baseline/plan/candidate-control || -e candidate/plan/candidate-index ]]; then
    [[ -s baseline/plan/candidate-control && -s candidate/plan/candidate-index ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Compiled indexing comparison in $PAIR_ROOT/submission/ids"
    exit 0
fi
if [[ -e candidate/plan/candidate-unfused || -e candidate/plan/candidate-gated ]]; then
    [[ -s candidate/plan/candidate-unfused && -s candidate/plan/candidate-gated ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "BF16 gate comparison in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-plain || -e candidate/plan/candidate-fused ]]; then
    [[ -s candidate/plan/candidate-plain && -s candidate/plan/candidate-fused ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "BF16 residual comparison in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-stock || -e candidate/plan/candidate-pack ]]; then
    [[ -s candidate/plan/candidate-stock && -s candidate/plan/candidate-pack ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Packing comparison in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-adds-original || -e candidate/plan/candidate-adds-fused ]]; then
    [[ -s candidate/plan/candidate-adds-original && -s candidate/plan/candidate-adds-fused ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Ordered additions timing pair in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-head-original || -e candidate/plan/candidate-head-direct ]]; then
    [[ -s candidate/plan/candidate-head-original && -s candidate/plan/candidate-head-direct ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Projection timing pair in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-joint-original || -e candidate/plan/candidate-joint-tiles ]]; then
    [[ -s candidate/plan/candidate-joint-original && -s candidate/plan/candidate-joint-tiles ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Hopper kernel timing pair in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-sync || -e candidate/plan/candidate-receive ]]; then
    [[ -s candidate/plan/candidate-sync && -s candidate/plan/candidate-receive ]]
    [[ $(wc -l < submission/ids) == 2 && ! -e submission/profiles ]]
    echo "Receiver comparison in $PAIR_ROOT/candidate/plan"
    exit 0
fi
if [[ -e candidate/plan/candidate-scale ]]; then
    [[ $(wc -l < submission/ids) == 1 && ! -e submission/profiles ]]
    echo "Compiled 16-rank run: $PAIR_ROOT/candidate/plan/candidate-scale"
    exit 0
fi
if [[ -e candidate/plan/candidate-placement ]]; then
    [[ $(wc -l < submission/ids) == 1 && ! -e submission/profiles ]]
    echo "Compiled stack placement: $PAIR_ROOT/candidate/plan/candidate-placement"
    exit 0
fi
if [[ -e candidate/plan/candidate-phases ]]; then
    [[ $(wc -l < submission/ids) == 1 && ! -e submission/profiles ]]
    echo "Candidate phase probe: $PAIR_ROOT/candidate/plan/candidate-phases"
    exit 0
fi
if [[ -e candidate/plan/candidate-nsys ]]; then
    [[ $(wc -l < submission/ids) == 1 && ! -e submission/profiles ]]
    echo "Candidate Nsight probe: $PAIR_ROOT/candidate/plan/candidate-nsys"
    exit 0
fi
if [[ -e candidate/plan/placement ]]; then
    echo "Placement continuation: $PAIR_ROOT/candidate/plan/placement"
    exit 0
fi
if [[ -e candidate/plan/candidate-markers ]]; then
    echo "Candidate host markers: $PAIR_ROOT/candidate/plan/candidate-markers"
    exit 0
fi
if [[ -e candidate/plan/candidate-smoke ]]; then
    echo "Candidate smoke check: $PAIR_ROOT/candidate/plan/candidate-smoke"
    exit 0
fi
if [[ -e baseline/plan/smoke ]]; then
    echo "Smoke check: $PAIR_ROOT/baseline/plan/smoke"
    exit 0
fi
if [[ -e baseline/plan/native-1 ]]; then
    tools="$PAIR_ROOT/baseline/src/scripts/openbind/profiling"
    bash -n "$tools/quality.sbatch"
    # Finish and preserve the performance report even if validation later fails.
    export PYTHONPATH="$PAIR_ROOT/baseline/src" PYTHONDONTWRITEBYTECODE=1
    id=$(sbatch --parsable --dependency="afterok:$AFTER_OK" --kill-on-invalid-dep=yes -p main -N1 -n1 -c4 --mem=16G -t 00:30:00 -J of3-report --chdir="$PAIR_ROOT" -o "$PAIR_ROOT/analysis.log" --wrap='python3 "$PYTHONPATH/scripts/openbind/profiling/suite.py" "$PAIR_ROOT"')
    [[ $id =~ ^[1-9][0-9]*$ ]]
    printf 'analysis timing %s\n' "$id" | tee -a submission/ids
    id=$(sbatch --parsable --dependency="afterok:$id" --kill-on-invalid-dep=yes -w "${node%%,*}" --chdir="$PAIR_ROOT" -o "$PAIR_ROOT/quality.log" "$tools/quality.sbatch")
    [[ $id =~ ^[1-9][0-9]*$ ]]
    printf 'analysis quality %s\n' "$id" | tee -a submission/ids
    echo "Results: $PAIR_ROOT/comparison.html"
    exit 0
fi
if [[ $action == dry ]]; then
    if [[ $OF3_SHARED_GRAPH_LOOP == 1 ]]; then
        [[ $(wc -l < submission/commands) == 6 ]]
        [[ $(grep -c -- '-t 00:45:00 ' submission/commands) == 6 ]]
        for side in baseline candidate; do
            for index in 1 2 3; do
                attempt=$(tail -1 "$side/plan/clean-$index")
                [[ $(cat "$attempt/config") == 'cueq 384 off 232 238 400 0' ]]
                grep -Fq 'touch "$ATTEMPT/verified"' "$attempt/job"
            done
        done
        exit 0
    fi
    for side in baseline candidate; do
        for job in "$side"/*-nsys.*/job; do
            grep -Fq 'exec bash "$ATTEMPT/tools/rank.sh"' "$job"
            grep -Fq 'export PYTHONPATH="$C/src"' "$job"
            grep -Fq 'partial-verified' "$job"
        done
    done
    # Only temporary dry-run directories exist at this point.
    exit 0
fi
export PYTHONDONTWRITEBYTECODE=1
id=$(sbatch --parsable --dependency="afterok:$AFTER_OK" --kill-on-invalid-dep=yes -p main -N1 -n1 -c4 --mem=32G -t 00:45:00 -J of3-compare --chdir="$PAIR_ROOT" -o "$PAIR_ROOT/analysis.log" --wrap='export PYTHONPATH="$PAIR_ROOT/baseline/src"; python3 "$PAIR_ROOT/baseline/src/scripts/openbind/profiling/compare_runs.py" "$PAIR_ROOT"')
printf 'analysis compare %s\n' "$id" | tee -a submission/ids
echo "Results: $PAIR_ROOT/comparison.md"
