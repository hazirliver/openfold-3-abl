#!/bin/bash
#SBATCH --job-name=of3-check-collective
#SBATCH --partition=main
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:8
#SBATCH --mem=64G
#SBATCH --time=00:02:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
[[ $SLURM_NTASKS == 16 && $SLURM_JOB_NUM_NODES == 2 ]]
scontrol show hostnames "$SLURM_JOB_NODELIST" | sort | cmp - <(sort nodes)
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,P2P
srun -N2 -n16 --ntasks-per-node=8 -c2 --mpi=pmix --kill-on-bad-exit=1 \
    --gpu-bind=none --cpu-bind=cores bash -ec '
        export NCCL_DEBUG_FILE="$PWD/nccl.$SLURMD_NODENAME.$$"
        exec all_reduce_perf_mpi -b 2097152 -e 2147483648 -f 2 -n 3 -w 2 -c 1 -g 1
    ' > results.log
touch completed
