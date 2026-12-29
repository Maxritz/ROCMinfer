param(
    [Parameter(Mandatory = $true)]
    [string] $Model,

    [string] $Runner = (Join-Path $PSScriptRoot '..\build-clean-ninja\rocminfer_run.exe'),
    [string] $PerfChase = (Join-Path $PSScriptRoot '..\build-clean-ninja\rocminfer_perf_chase.exe'),
    [string] $PerfAb = (Join-Path $PSScriptRoot '..\build-clean-ninja\rocminfer_perf_ab.exe'),
    [string] $TraceAnalyzer = (Join-Path $PSScriptRoot 'analyze_trace.py'),
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '..\artifacts\perf_chase'),

    # Which stages to run: roofline, scan, sweep, trace, ab
    [string[]] $Stages = @('roofline', 'scan', 'trace', 'ab'),

    # Prompt for trace + A/B stages
    [string] $Prompt = 'The quick brown fox jumps over the lazy dog.',
    [int] $Tokens = 128,
    [int] $Context = 4096,
    [int] $Chunk = 512,

    # A/B env vars to test (space-separated list of ROCMINFER_RDNA2_* names without prefix)
    [string[]] $AbEnvs = @('ATTN_DOT2', 'A8_DECODE', 'SPARSE_ATTN'),

    # Sweep configuration
    [string] $SweepKernel = 'matmul_decode',
    [string] $SweepDim = 'K',
    [int] $SweepLo = 512,
    [int] $SweepHi = 8192,
    [int] $SweepStep = 512,

    [int] $Runs = 3,
    [int] $Warmup = 1,
    [switch] $Json
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
    throw "Model file not found: $Model"
}

New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'

function Invoke-Stage {
    param([string] $Name, [scriptblock] $Block)
    Write-Host "`n=== Stage: $Name ===" -ForegroundColor Cyan
    & $Block
}

# --- Stage: roofline ---
if ($Stages -contains 'roofline' -and (Test-Path $PerfChase -PathType Leaf)) {
    Invoke-Stage 'roofline' {
        $out = Join-Path $OutputDirectory "roofline_$timestamp.jsonl"
        & $PerfChase roofline --json | Tee-Object -FilePath $out
        Write-Host "Saved: $out"
    }
}

# --- Stage: scan (all kernels ranked by roofline gap) ---
if ($Stages -contains 'scan' -and (Test-Path $PerfChase -PathType Leaf)) {
    Invoke-Stage 'scan' {
        $out = Join-Path $OutputDirectory "scan_$timestamp.jsonl"
        if ($Json) {
            & $PerfChase scan --json | Tee-Object -FilePath $out
        } else {
            & $PerfChase scan | Tee-Object -FilePath $out
        }
        Write-Host "Saved: $out"
    }
}

# --- Stage: sweep ---
if ($Stages -contains 'sweep' -and (Test-Path $PerfChase -PathType Leaf)) {
    Invoke-Stage "sweep $SweepKernel by $SweepDim" {
        $out = Join-Path $OutputDirectory "sweep_${SweepKernel}_${SweepDim}_$timestamp.jsonl"
        & $PerfChase sweep $SweepKernel $SweepDim $SweepLo $SweepHi $SweepStep --json |
            Tee-Object -FilePath $out
        Write-Host "Saved: $out"
    }
}

# --- Stage: trace ---
if ($Stages -contains 'trace' -and (Test-Path $Runner -PathType Leaf)) {
    Invoke-Stage 'trace' {
        $traceFile = Join-Path $OutputDirectory "trace_$timestamp.jsonl"
        $runnerArgs = @(
            $Model, 'benchmark',
            '--seed', '1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16',
            '--tokens', [string] $Tokens,
            '--context', [string] $Context,
            '--chunk', [string] $Chunk,
            '--warmup', [string] $Warmup,
            '--bench-runs', '1',
            '--ids',
            '--trace', $traceFile
        )
        & $Runner @runnerArgs 2>&1 | Tee-Object -FilePath (Join-Path $OutputDirectory "trace_run_$timestamp.log")
        if (Test-Path $TraceAnalyzer -PathType Leaf) {
            Write-Host "`n--- Trace Analysis ---" -ForegroundColor Yellow
            & python $TraceAnalyzer $traceFile
        } else {
            Write-Host "Trace analyzer not found: $TraceAnalyzer"
            Write-Host "Trace saved: $traceFile"
        }
    }
}

# --- Stage: A/B comparison ---
if ($Stages -contains 'ab' -and (Test-Path $PerfAb -PathType Leaf)) {
    Invoke-Stage 'A/B comparison' {
        $out = Join-Path $OutputDirectory "ab_$timestamp.jsonl"
        foreach ($env in $AbEnvs) {
            Write-Host "`n  Testing env: $env" -ForegroundColor Yellow
            & $PerfAb $Model --env $env --text $Prompt --tokens $Tokens `
                --context $Context --chunk $Chunk --runs $Runs --warmup $Warmup `
                $(if ($Json) { '--json' }) | Tee-Object -FilePath $out -Append
        }
        Write-Host "Saved: $out"
    }
}

Write-Host "`n=== Performance chase complete ===" -ForegroundColor Green
Write-Host "Output directory: $OutputDirectory"
