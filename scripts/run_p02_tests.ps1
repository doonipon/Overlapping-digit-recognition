$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:PYTHONPATH = Join-Path $repoRoot "src"

$reportDir = Join-Path $repoRoot "output\test-results"
New-Item -ItemType Directory -Path $reportDir -Force | Out-Null

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = Join-Path $reportDir "unittest_$timestamp.log"
$summaryPath = Join-Path $reportDir "unittest_$timestamp.json"

$branch = (git branch --show-current).Trim()
$commit = (git rev-parse HEAD).Trim()
$command = "python -m unittest discover -s tests -v"

"Branch: $branch" | Tee-Object -FilePath $logPath
"Commit: $commit" | Tee-Object -FilePath $logPath -Append
"Command: $command" | Tee-Object -FilePath $logPath -Append
"" | Tee-Object -FilePath $logPath -Append

# PowerShell 5.1 treats native stderr lines as errors. Redirect stderr inside cmd.exe first.
& $env:ComSpec /d /c "python -m unittest discover -s tests -v 2>&1" | Tee-Object -FilePath $logPath -Append
$testExitCode = $LASTEXITCODE

$summary = [ordered]@{
    schema_version = "1"
    timestamp = (Get-Date).ToString("o")
    branch = $branch
    commit = $commit
    command = $command
    exit_code = $testExitCode
    status = if ($testExitCode -eq 0) { "PASS" } else { "FAIL" }
    log_file = (Resolve-Path -Relative $logPath)
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -Path $summaryPath -Encoding UTF8

Write-Host ""
Write-Host "Test status: $($summary.status)"
Write-Host "Log: $logPath"
Write-Host "Summary: $summaryPath"

if ($testExitCode -ne 0) {
    exit $testExitCode
}
