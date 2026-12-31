# Shared checks for formal baseline training. Source from the method launchers.
baseline_clean_checkout() {
    local changes
    changes="$(git --no-optional-locks -C "$1" status --porcelain --untracked-files=normal)" || return 1
    if [[ -n "$changes" ]]; then
        echo "Use a clean checkout. Keep inputs and outputs outside the repository." >&2
        return 1
    fi
}

baseline_check_gpu() {
    # Keep the scheduler's allocation, including UUIDs. Never choose a physical GPU.
    if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && ( -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == *,* ) ]]; then
        echo "Training requires one visible CUDA GPU. Check CUDA_VISIBLE_DEVICES." >&2
        return 2
    fi
    "$1" -B -c 'import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Training requires one visible CUDA GPU. Check the allocation and PyTorch build.")'
}
