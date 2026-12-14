#!/bin/sh
# Builds gen_vectors against firmware/common and regenerates host/tests/data/fw_vectors.json.
set -e
here=$(cd "$(dirname "$0")" && pwd)
common="$here/../../common"
out="$here/../../../host/tests/data/fw_vectors.json"
cxx=${CXX:-g++}
mkdir -p "$(dirname "$out")"
"$cxx" -std=c++17 -O1 -Wall -Wextra -I"$common" "$here/gen_vectors.cpp" \
  "$common/crc16.cpp" "$common/cobs.cpp" "$common/mocap_frames.cpp" -o "$here/gen_vectors.exe"
"$here/gen_vectors.exe" "$out"
rm -f "$here/gen_vectors.exe"
