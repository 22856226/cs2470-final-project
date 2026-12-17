# Sourced by the pipeline scripts: make sure two jobs (or two tasks of one job) never work on the
# same thing at once.
#   take_lock <directory> <label> || exit 0      # the lock is <directory>/.running
#   release_lock                                 # optional; it is also released when the script exits
# The owner is recorded as <job id>.<step id>. A lock whose job no longer exists is taken over.
take_lock() {
    _lock=$1/.running
    _me=${SLURM_JOB_ID:-local}.${SLURM_STEP_ID:-0}
    mkdir -p "$1"
    if ! mkdir "$_lock" 2>/dev/null; then
        _owner=$(cat "$_lock/job" 2>/dev/null || echo "")
        _owner_job=${_owner%%.*}
        if [ -n "$_owner" ] && [ "$_owner" != "$_me" ] && [ "$_owner_job" != "local" ] \
            && command -v squeue >/dev/null 2>&1 && [ -n "$(squeue -h -j "$_owner_job" 2>/dev/null)" ]; then
            echo "$_owner is already working on $2; leaving it alone"
            return 1
        fi
    fi
    echo "$_me" > "$_lock/job"
    trap 'rm -rf "$_lock"' EXIT
    trap 'rm -rf "$_lock"; exit 143' INT TERM
    return 0
}
release_lock() {
    rm -rf "$_lock"
}
