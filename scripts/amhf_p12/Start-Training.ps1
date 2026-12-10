param(
    [Parameter(Mandatory)] [string] $Readiness,
    [Parameter(Mandatory)] [string] $Python,
    [Parameter(Mandatory)] [string] $GpuLeaseProvider,
    [Parameter(Mandatory)] [string] $RunDirectory,
    [string] $StartDate,
    [switch] $AuthorizeSession,
    [switch] $Resume
)

$ErrorActionPreference = 'Stop'
if (-not $AuthorizeSession) { throw 'Для этой сессии требуется явное подтверждение -AuthorizeSession.' }
$readyPath = (Resolve-Path -LiteralPath $Readiness).Path
$ready = Get-Content -LiteralPath $readyPath -Raw -Encoding utf8 | ConvertFrom-Json
$r2 = [bool]$ready.launch.r2_contract
if ($ready.status -ne 'TRAINING_READY' -or $ready.launch.selection_policy -ne 'p12-full-dev') {
    throw 'Требуется новая квитанция готовности с отбором по всем 32 задачам B08.'
}

$runPath = [IO.Path]::GetFullPath($RunDirectory)
$sessionName = [Guid]::NewGuid().ToString('N')
$attemptRoot = Join-Path $runPath 'attempts'
[IO.Directory]::CreateDirectory($attemptRoot) | Out-Null
$grant = Join-Path $attemptRoot "$sessionName.grant.json"
$attempt = Join-Path $attemptRoot $sessionName
$modelPath = Join-Path $runPath 'model'
$trainingArguments = @(
    'train', $ready.plan.path, $modelPath, '--bank', $ready.bank.path,
    '--bank-sha256', $ready.bank.sha256, '--device', 'cuda',
    '--epochs', [string]$ready.launch.epochs, '--batch-size', [string]$ready.launch.batch_size,
    '--accumulation', [string]$ready.launch.accumulation,
    '--selection-policy', $ready.launch.selection_policy,
    '--checkpoint-every', [string]$ready.launch.checkpoint_every,
    '--partition-size', [string]$ready.launch.partition_size,
    '--learning-rate', [string]$ready.launch.learning_rate, '--cache-bytes', [string]$ready.launch.cache_bytes
)
if (-not $r2) {
    $trainingArguments += @('--validate-every', [string]$ready.launch.validate_every,
        '--schedule-steps', [string]$ready.launch.schedule_steps)
}
if ($ready.launch.execution_policy) {
    $trainingArguments += @('--execution-policy', $ready.launch.execution_policy)
}
if ($ready.launch.reuse_actions -eq $true) {
    $trainingArguments += '--reuse-actions'
}
if ($ready.launch.hp_prepared) {
    if (-not $r2 -and ($ready.launch.plateau_schedule -ne $true -or $ready.launch.hp_objective -ne $true)) {
        throw 'Для DATA-R1 необходимы подтверждённые objective и расписание.'
    }
    $trainingArguments += @('--hp-prepared', $ready.launch.hp_prepared,
        '--hp-prepared-sha256', $ready.launch.hp_prepared_sha256,
        '--hp-development-bank', $ready.launch.hp_development_bank,
        '--hp-development-bank-sha256', $ready.launch.hp_development_bank_sha256,
        '--hp-real-updates-go')
    if ($r2) {
        $trainingArguments += @('--r2-contract', $ready.launch.r2_contract,
            '--r2-contract-sha256', $ready.launch.r2_contract_sha256)
    } else {
        $trainingArguments += @('--plateau-schedule', '--hp-objective')
    }
}
foreach ($key in @('optimizer_route', 'sampler_policy', 'burst_updates', 'prefetch_policy', 'host_cache_bytes', 'warmup_steps', 'unroll_steps',
        'manufactured_train_groups', 'teacher_admission', 'teacher_admission_sha256', 'max_steps', 'min_lr_ratio',
        'stale_validation_limit')) {
    if ($ready.launch.PSObject.Properties.Name -contains $key) {
        $trainingArguments += @("--$($key.Replace('_', '-'))", [string]$ready.launch.$key)
    }
}
if ($ready.launch.native_library) {
    $trainingArguments += @('--native-library', $ready.launch.native_library,
        '--native-library-sha256', $ready.launch.native_library_sha256)
}
if ($Resume) {
    $previous = Join-Path $modelPath 'last.pt'
    if (-not (Test-Path -LiteralPath $previous -PathType Leaf)) { throw 'Контрольная точка last.pt отсутствует.' }
    $trainingArguments += @('--resume', $previous)
} else {
    if (Test-Path -LiteralPath $modelPath) { throw 'Расчёт уже существует. Для продолжения укажи -Resume.' }
    if (-not $r2) {
        $initial = (Resolve-Path -LiteralPath $ready.warm_initialization.path).Path
        if ((Get-FileHash -LiteralPath $initial -Algorithm SHA256).Hash -ne $ready.warm_initialization.sha256) {
            throw 'Хеш весов пилота отличается от квитанции.'
        }
        $trainingArguments += @('--initial-checkpoint', $initial, '--initial-checkpoint-sha256', $ready.warm_initialization.sha256)
        if ($ready.immutable_incumbent) {
            $incumbent = (Resolve-Path -LiteralPath $ready.immutable_incumbent.path).Path
            $trainingArguments += @('--incumbent-checkpoint', $incumbent,
                '--incumbent-checkpoint-sha256', $ready.immutable_incumbent.sha256)
        }
    }
}

$launcher = Join-Path $PSScriptRoot 'gpu_session.py'
$smokePath = (Resolve-Path -LiteralPath $GpuLeaseProvider).Path
& $Python -B -X utf8 $launcher --grant $grant --smoke $smokePath --smoke-sha256 $ready.lease_provider.sha256 `
    --attempt $attempt --job train --wall-s 36000 --authorize-ten-hour `
    --ready $readyPath --harness-status $ready.harness_status.path -- @trainingArguments
exit $LASTEXITCODE
