# Compile the Vulkan compute shaders to SPIR-V with glslangValidator and
# regenerate the embedded blob header (src\core\vulkan\vk_spirv_blobs.h).
#
# Run after editing any file under src\core\vulkan\shaders\ (edit the GLSL in
# scripts\gen_vk_shaders.py, run it first, then this script), and commit the
# regenerated .spv files + header. glslangValidator is located via
# $env:GLSLANG_VALIDATOR, then PATH, then a vendored copy under tools\.
$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

$validator = $env:GLSLANG_VALIDATOR
if (-not $validator) {
    $cmd = Get-Command glslangValidator -ErrorAction SilentlyContinue
    if ($cmd) { $validator = $cmd.Source }
    elseif (Test-Path "tools\glslangValidator.exe") { $validator = "tools\glslangValidator.exe" }
    else {
        Write-Error "glslangValidator not found. Install the Vulkan SDK / glslang tools, or set GLSLANG_VALIDATOR."
        exit 1
    }
}

New-Item -ItemType Directory -Force -Path "src\core\vulkan\spirv" | Out-Null
Get-ChildItem "src\core\vulkan\shaders\*.comp" | ForEach-Object {
    $name = $_.BaseName
    if ($name -like "gemv_sdot_*") {
        # Integer-dot shaders need SPIR-V 1.4 / Vulkan 1.3 for the
        # SPV_KHR_integer_dot_product capability.
        & $validator -V --target-env vulkan1.3 $_.FullName -o "src\core\vulkan\spirv\$name.spv"
    } else {
        & $validator -V $_.FullName -o "src\core\vulkan\spirv\$name.spv"
    }
    if ($LASTEXITCODE -ne 0) { throw "glslangValidator failed for $name" }
}

if (Get-Command python -ErrorAction SilentlyContinue) {
    python scripts\gen_spirv_header.py
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    python3 scripts\gen_spirv_header.py
} else {
    Write-Error "python not found on PATH."
    exit 1
}
Write-Host "Vulkan shaders rebuilt."
