param(
    [string[]] $Roots = @('C:\models', 'D:\', 'E:\'),
    [string[]] $ModelPaths = @(),
    [string] $TokenizerModel = '',
    [string] $PromptText = 'Write a 120-word explanation of why GPU prefill and token-by-token decode have different performance. Continue until the explanation is complete.',
    [switch] $ChatTemplate,
    [switch] $Trace,
    [string] $Runner = (Join-Path $PSScriptRoot '..\build-clean-ninja\rocminfer_run.exe'),
    [string] $OutputDirectory = (Join-Path $PSScriptRoot ('..\artifacts\benchmarks\benchmark-gfx1031-model-matrix-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))),
    [int] $PromptLength = 512,
    [int] $DecodeLength = 128,
    [int] $Context = 2048,
    [int] $Chunk = 512,
    [int] $Warmup = 1,
    [int] $Runs = 3,
    [int] $VramMiB = 6000,
    [int] $HostMiB = 8192,
    [int] $ModelTimeoutSeconds = 600,
    [double] $BusyThreshold = 1.0,
    [int] $MaxModels = 0,
    [switch] $Resume
)

$ErrorActionPreference = 'Stop'

function Assert-GpuIdle {
    $activeRunner = Get-Process -Name 'rocminfer_run' -ErrorAction SilentlyContinue
    if ($activeRunner) {
        throw "rocminfer_run is already active (PID $($activeRunner[0].Id)); refusing GPU overlap."
    }
    try {
        $samples = (Get-Counter '\GPU Engine(*)\Utilization Percentage').CounterSamples
    } catch {
        throw "GPU telemetry unavailable; refusing to start work. $($_.Exception.Message)"
    }
    $busy = @($samples | Where-Object { $_.CookedValue -gt $BusyThreshold })
    if ($busy.Count -gt 0) {
        $summary = ($busy | Select-Object -First 8 | ForEach-Object {
            '{0}={1:N1}%' -f $_.InstanceName, $_.CookedValue
        }) -join '; '
        throw "GPU is active; no next model was started: $summary"
    }
}

if (-not (Test-Path -LiteralPath $Runner -PathType Leaf)) {
    throw "ROCMinfer runner not found: $Runner"
}
if ($TokenizerModel -and -not (Test-Path -LiteralPath $TokenizerModel -PathType Leaf)) {
    throw "Tokenizer GGUF not found: $TokenizerModel"
}
if ($PromptLength -le 0 -or $DecodeLength -le 0 -or $Context -lt ($PromptLength + $DecodeLength) -or
    $Chunk -le 0 -or $Warmup -lt 0 -or $Runs -le 0 -or $VramMiB -le 0 -or $HostMiB -le 0 -or
    $ModelTimeoutSeconds -le 0) {
    throw 'Prompt/decode lengths, context, chunk, run count, and memory budgets must be valid.'
}

$resolvedRunner = (Resolve-Path -LiteralPath $Runner).Path
$candidates = @()
if ($ModelPaths.Count -gt 0) {
    foreach ($path in $ModelPaths) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Model not found: $path" }
        $candidates += Get-Item -LiteralPath $path
    }
} else {
    $candidates = @(
        foreach ($root in $Roots) {
            if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
            Get-ChildItem -LiteralPath $root -File -Filter '*.gguf' -ErrorAction SilentlyContinue |
                Where-Object {
                    $_.Name -notmatch '(?i)(^dflash-|^mtp-|^dspark-Inkling-2-Mini-|Qwen3\.8-27B-DSpine|qwen35moe-mtp|neutrino-2-draft|gemma-4-e4b-it-mtp|gemma-4-12B-it-DFlash|REAP-MTP|DFlash2|laguna-xs21-dflash|Laguna-XS-2\.1-DFlash)' -and
                    (($_.Name -notmatch '\d{5}-of-\d{5}') -or ($_.Name -match '00001-of-\d{5}'))
                }
        }
    )
}
$models = @(
    foreach ($file in ($candidates | Sort-Object FullName -Unique)) {
        $totalBytes = [long]$file.Length
        if ($file.Name -match '^(?<base>.+)-00001-of-\d{5}\.gguf$') {
            $pattern = $Matches.base + '-*-of-*.gguf'
            $parts = @(Get-ChildItem -LiteralPath $file.DirectoryName -File -Filter $pattern -ErrorAction SilentlyContinue)
            if ($parts.Count -gt 1) {
                $totalBytes = [long](($parts | Measure-Object -Property Length -Sum).Sum)
            }
        }
        [pscustomobject]@{ File = $file; TotalBytes = $totalBytes }
    }
) | Sort-Object TotalBytes, @{Expression={$_.File.FullName}}

if ($MaxModels -gt 0) { $models = @($models | Select-Object -First $MaxModels) }
if ($models.Count -eq 0) { throw 'No target GGUF files found in the requested roots.' }
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$resolvedOutput = (Resolve-Path -LiteralPath $OutputDirectory).Path
$seedIds = (1..$PromptLength) -join ','
$summaryPath = Join-Path $resolvedOutput 'summary.csv'
$results = [System.Collections.Generic.List[object]]::new()
if ($Resume -and (Test-Path -LiteralPath $summaryPath)) {
    foreach ($old in (Import-Csv -LiteralPath $summaryPath)) { $results.Add($old) }
}
$completed = @{}
if ($Resume) {
    foreach ($old in $results) {
        if ($old.status -eq 'ok' -or $old.status -like 'exit_*') { $completed[$old.model] = $true }
    }
}

if ($Resume) {
    "MATRIX_RESUME=$([DateTime]::Now.ToString('o')) MODELS=$($models.Count) ALREADY_COMPLETED=$($completed.Count)" |
        Add-Content -LiteralPath (Join-Path $resolvedOutput 'matrix.txt') -Encoding utf8
} else {
    "MATRIX_START=$([DateTime]::Now.ToString('o')) MODELS=$($models.Count) CHAT_TEMPLATE=$ChatTemplate TRACE=$Trace PROMPT=$PromptLength DECODE=$DecodeLength CONTEXT=$Context CHUNK=$Chunk WARMUP=$Warmup RUNS=$Runs VRAM_MIB=$VramMiB HOST_MIB=$HostMiB" |
        Set-Content -LiteralPath (Join-Path $resolvedOutput 'matrix.txt') -Encoding utf8
}

foreach ($model in $models) {
    $file = $model.File
    if ($completed.ContainsKey($file.FullName)) { continue }
    $safeName = [System.IO.Path]::GetFileNameWithoutExtension($file.Name) -replace '[^A-Za-z0-9_.-]', '_'
    $logPath = Join-Path $resolvedOutput ($safeName + '.log')
    $started = [DateTime]::Now
    $status = 'ok'
    $exitCode = -1
    $stopMatrix = $false
    [long]$peakWorkingSetBytes = 0
    [long]$peakPrivateBytes = 0
    try {
        Assert-GpuIdle
        $runPrompt = if ($ChatTemplate) { $PromptText } else { 'benchmark' }
        $case = @($file.FullName, $runPrompt)
        if (-not $ChatTemplate) { $case += @('--seed', $seedIds) }
        $case += @(
            '--tokens', [string]$DecodeLength, '--context', [string]$Context,
            '--chunk', [string]$Chunk, '--warmup', [string]$Warmup,
            '--bench-runs', [string]$Runs, '--vram-mib', [string]$VramMiB,
            '--host-mib', [string]$HostMiB, '--ids', '--ignore-stop-tokens'
        )
        if ($TokenizerModel) { $case += @('--tokenizer-model', (Resolve-Path -LiteralPath $TokenizerModel).Path) }
        if ($Trace) { $case += @('--trace', (Join-Path $resolvedOutput ($safeName + '.trace.jsonl'))) }
        if ($ChatTemplate) { $case += '--chat-template' }
        "MODEL=$($file.FullName) BYTES=$($model.TotalBytes) START=$($started.ToString('o'))" |
            Set-Content -LiteralPath $logPath -Encoding utf8
        $quotedArgs = @($case | ForEach-Object { '"' + ([string]$_ -replace '"', '\"') + '"' })
        $stdoutPath = $logPath + '.stdout.tmp'
        $stderrPath = $logPath + '.stderr.tmp'
        $process = Start-Process -FilePath $resolvedRunner -ArgumentList ($quotedArgs -join ' ') `
            -PassThru -NoNewWindow -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
        $process.Refresh()
        $peakWorkingSetBytes = [Math]::Max($peakWorkingSetBytes, [long]$process.PeakWorkingSet64)
        $peakPrivateBytes = [Math]::Max($peakPrivateBytes, [long]$process.PrivateMemorySize64)
        $lastHeartbeat = [DateTime]::Now
        while (-not $process.HasExited) {
            Start-Sleep -Seconds 2
            $process.Refresh()
            try {
                $peakWorkingSetBytes = [Math]::Max($peakWorkingSetBytes, [long]$process.PeakWorkingSet64)
                $peakPrivateBytes = [Math]::Max($peakPrivateBytes, [long]$process.PrivateMemorySize64)
            } catch { }
            $elapsed = ([DateTime]::Now - $started).TotalSeconds
            if ($elapsed -ge $ModelTimeoutSeconds) {
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
                $process.WaitForExit(10000) | Out-Null
                $status = 'timeout_stopped_own_process'
                $stopMatrix = $true
                break
            }
            if (([DateTime]::Now - $lastHeartbeat).TotalSeconds -ge 30) {
                "MATRIX_MODEL_RUNNING=$($file.Name) ELAPSED_S=$([math]::Round($elapsed,0))"
                $lastHeartbeat = [DateTime]::Now
            }
        }
        try {
            $process.Refresh()
            $peakWorkingSetBytes = [Math]::Max($peakWorkingSetBytes, [long]$process.PeakWorkingSet64)
            $peakPrivateBytes = [Math]::Max($peakPrivateBytes, [long]$process.PrivateMemorySize64)
        } catch { }
        if ($process.HasExited) {
            $exitCode = $process.ExitCode
            $gone = $false
            for ($try = 0; $try -lt 20; ++$try) {
                if (-not (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) {
                    $gone = $true
                    break
                }
                Start-Sleep -Milliseconds 250
            }
            if (-not $gone) {
                $status = 'runner_process_still_exiting'
                $stopMatrix = $true
            }
        }
        if (Test-Path -LiteralPath $stdoutPath) {
            "--- STDOUT ---" | Add-Content -LiteralPath $logPath -Encoding utf8
            Get-Content -LiteralPath $stdoutPath | Add-Content -LiteralPath $logPath -Encoding utf8
        }
        if (Test-Path -LiteralPath $stderrPath) {
            "--- STDERR ---" | Add-Content -LiteralPath $logPath -Encoding utf8
            Get-Content -LiteralPath $stderrPath | Add-Content -LiteralPath $logPath -Encoding utf8
        }
        "RESOURCE peak_working_set_bytes=$peakWorkingSetBytes sampled_peak_private_bytes=$peakPrivateBytes trace=$Trace" |
            Add-Content -LiteralPath $logPath -Encoding utf8
        if (-not $stopMatrix -and $exitCode -ne 0) { $status = "exit_$exitCode" }
        if ($exitCode -ne 0) { $status = "exit_$exitCode" }
    } catch {
        $status = 'preflight_or_launch_error'
        $stopMatrix = $true
        $_ | Out-String | Add-Content -LiteralPath $logPath -Encoding utf8
    }
    $results.Add([pscustomobject]@{
        model = $file.FullName
        size_bytes = $model.TotalBytes
        status = $status
        exit_code = $exitCode
        seconds = [math]::Round(([DateTime]::Now - $started).TotalSeconds, 2)
        peak_working_set_bytes = $peakWorkingSetBytes
        peak_private_bytes = $peakPrivateBytes
        log = $logPath
    })
    $results | Export-Csv -LiteralPath $summaryPath -NoTypeInformation -Encoding utf8
    "MATRIX_MODEL_DONE=$($file.Name) STATUS=$status ELAPSED_S=$([math]::Round(([DateTime]::Now - $started).TotalSeconds,2))"
    if ($stopMatrix) { break }
}

"MATRIX_END=$([DateTime]::Now.ToString('o')) COMPLETED=$($results.Count) OUTPUT=$resolvedOutput" |
    Add-Content -LiteralPath (Join-Path $resolvedOutput 'matrix.txt') -Encoding utf8
$results | Format-Table model,status,seconds -AutoSize
