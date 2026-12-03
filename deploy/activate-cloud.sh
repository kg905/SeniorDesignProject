# Source this file in a cloud shell: source deploy/activate-cloud.sh
export PIP_CACHE_DIR=/workspace/nestwatch-runtime/cache/pip
export XDG_CACHE_HOME=/workspace/nestwatch-runtime/cache
export MPLCONFIGDIR=/workspace/nestwatch-runtime/matplotlib
export LD_LIBRARY_PATH="/workspace/nestwatch-runtime/native/usr/lib/$(dpkg-architecture -qDEB_HOST_MULTIARCH)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /workspace/SeniorDesignProject/.venv/bin/activate
