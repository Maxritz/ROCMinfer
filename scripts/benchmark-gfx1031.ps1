param(
    [Parameter(Mandatory = $true)]
    [string] $Model,

    [string] $Runner = (Join-Path $PSScriptRoot '..\build-clean-ninja\rocminfer_run.exe'),
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '..\artifacts\benchmarks\benchmark-gfx1031'),
    [int[]] $PromptLengths = @(32, 128, 512, 1024, 2048, 4096),
    [int[]] $DecodeLengths = @(128, 256, 512),
    [int] $PrefillContext = 8192,
    [int] $DecodeContext = 512,
    [int] $DecodePromptLength = 1,
    [int] $Chunk = 512,
    [int] $Warmup = 1,
    [int] $Runs = 5,
    [double] $BusyThreshold = 1.0,
    [switch] $SkipPrefill,
    [switch] $SkipDecode
)

$ErrorActionPreference = 'Stop'

function Assert-GpuIdle {
    $activeRunner = Get-Process -Name 'rocminfer_run' -ErrorAction SilentlyContinue
    if ($activeRunner) {
        throw "A rocminfer_run process is already active (PID $($activeRunner[0].Id)); refusing to overlap GPU work."
    }
    try {
        $samples = (Get-Counter '\GPU Engine(*)\Utilization Percentage').CounterSamples
    } catch {
        throw "GPU activity could not be checked; refusing to start a benchmark. $($_.Exception.Message)"
    }
    $busy = @($samples | Where-Object { $_.CookedValue -gt $BusyThreshold })
    if ($busy.Count -gt 0) {
        $summary = ($busy | Select-Object -First 8 | ForEach-Object {
            '{0}={1:N1}%' -f $_.InstanceName, $_.CookedValue
        }) -join '; '
        throw "GPU is active; no benchmark was started: $summary"
    }
}

function Invoke-BenchCase {
    param(
        [string] $Case,
        [int] $PromptLength,
        [int] $DecodeLength,
        [int] $Context,
        [string] $SeedIds
    )
    $logPath = Join-Path $OutputDirectory ($Case + '.log')
    $runnerArgs = @(
        $resolvedModel, 'benchmark',
        '--seed', $SeedIds,
        '--tokens', [string] $DecodeLength,
        '--context', [string] $Context,
        '--chunk', [string] $Chunk,
        '--warmup', [string] $Warmup,
        '--bench-runs', [string] $Runs,
        '--ids'
    )
    "CASE=$Case MODEL=$resolvedModel PROMPT=$PromptLength NEW_TOKENS=$DecodeLength CONTEXT=$Context CHUNK=$Chunk RUNS=$Runs WARMUP=$Warmup" |
        Set-Content -LiteralPath $logPath -Encoding utf8
    Assert-GpuIdle
    & $resolvedRunner @runnerArgs 2>&1 | Tee-Object -FilePath $logPath -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Benchmark case $Case exited with code $exitCode. See $logPath"
    }
}

if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
    throw "Model file not found: $Model"
}
if (-not (Test-Path -LiteralPath $Runner -PathType Leaf)) {
    throw "ROCMinfer runner not found: $Runner"
}
if (($SkipPrefill -and $SkipDecode) -or
    (-not $SkipPrefill -and $PromptLengths.Count -eq 0) -or
    (-not $SkipDecode -and $DecodeLengths.Count -eq 0) -or
    $PrefillContext -le 0 -or $DecodeContext -le 1 -or $DecodePromptLength -le 0 -or
    $Chunk -le 0 -or $Runs -le 0 -or $Warmup -lt 0) {
    throw 'Prompt/decode lengths, contexts, chunk, run count, and warm-up values must be valid.'
}

Assert-GpuIdle
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$resolvedModel = (Resolve-Path -LiteralPath $Model).Path
$resolvedRunner = (Resolve-Path -LiteralPath $Runner).Path

# Prefill is timed with generation disabled, so these values can be compared to
# llama-bench ppN instead of mixing prefill and decode contexts in one result.
if (-not $SkipPrefill) {
    foreach ($promptLength in $PromptLengths) {
        if ($promptLength -le 0 -or $promptLength -gt $PrefillContext) {
            throw "Invalid prefill case p=$promptLength for context=$PrefillContext."
        }
        $seedIds = (1..$promptLength) -join ','
        Invoke-BenchCase -Case ('pp{0}' -f $promptLength) -PromptLength $promptLength `
            -DecodeLength 0 -Context $PrefillContext -SeedIds $seedIds
    }
}

# Decode is measured separately from a fixed one-token prompt at short context,
# matching llama-bench's standalone tgN workload as closely as this runner allows.
if (-not $SkipDecode) {
    foreach ($decodeLength in $DecodeLengths) {
        if ($decodeLength -le 0 -or
            ($DecodePromptLength + $decodeLength - 1) -gt $DecodeContext) {
            throw "Invalid decode case n=$decodeLength for context=$DecodeContext."
        }
        $seedIds = (1..$DecodePromptLength) -join ','
        Invoke-BenchCase -Case ('tg{0}' -f $decodeLength) -PromptLength $DecodePromptLength `
            -DecodeLength $decodeLength -Context $DecodeContext -SeedIds $seedIds
    }
}
