# Source from a local single-host simulation launcher. Respect user profiles.
if [[ "${ROBOMINI_SHM:-auto}" != "off" && -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" && -z "${FASTDDS_DEFAULT_PROFILES_FILE:-}" && "${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" == "rmw_fastrtps_cpp" ]]; then
    free_kb="$(df -Pk /dev/shm 2>/dev/null | awk 'END {print $4}')"
    if [[ "${free_kb:-0}" -ge 262144 ]]; then
        export FASTRTPS_DEFAULT_PROFILES_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)/config/fastdds_local.xml"
        echo "Local simulation | Fast DDS 32 MiB shared memory per participant"
    else
        echo "Limited /dev/shm space. Using host DDS defaults." >&2
    fi
fi
