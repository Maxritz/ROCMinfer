#!/usr/bin/env bash
# Compile the Vulkan compute shaders to SPIR-V with glslangValidator and
# regenerate the embedded blob header (src/core/vulkan/vk_spirv_blobs.h).
#
# Run after editing any file under src/core/vulkan/shaders/ (edit the GLSL in
# scripts/gen_vk_shaders.py, run it first, then this script), and commit the
# regenerated .spv files + header. glslangValidator is located via
# $GLSLANG_VALIDATOR, then PATH, then a vendored copy under tools/.
set -euo pipefail

cd "$(dirname "$0")/.."

VALIDATOR="${GLSLANG_VALIDATOR:-}"
if [ -z "$VALIDATOR" ]; then
    if command -v glslangValidator >/dev/null 2>&1; then
        VALIDATOR=glslangValidator
    elif [ -x tools/glslangValidator ]; then
        VALIDATOR=tools/glslangValidator
    else
        echo "glslangValidator not found. Install the Vulkan SDK / glslang tools," >&2
        echo "or set GLSLANG_VALIDATOR=/path/to/glslangValidator." >&2
        exit 1
    fi
fi

mkdir -p src/core/vulkan/spirv
for src in src/core/vulkan/shaders/*.comp; do
    name="$(basename "$src" .comp)"
    case "$name" in
        # Integer-dot shaders need SPIR-V 1.4 / Vulkan 1.3 for the
        # SPV_KHR_integer_dot_product capability.
        gemv_sdot_*) "$VALIDATOR" -V --target-env vulkan1.3 "$src" -o "src/core/vulkan/spirv/$name.spv" ;;
        *) "$VALIDATOR" -V "$src" -o "src/core/vulkan/spirv/$name.spv" ;;
    esac
done

python3 scripts/gen_spirv_header.py
echo "Vulkan shaders rebuilt."
