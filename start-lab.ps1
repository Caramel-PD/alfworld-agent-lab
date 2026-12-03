param([string]$Action = 'Menu')
$ErrorActionPreference = 'Stop'
$projectPath = Join-Path $PSScriptRoot '实验题目2\alfworld_agent_lab'
if ($Action -eq 'Code') {
    & code $projectPath
    exit $LASTEXITCODE
}
& (Join-Path $projectPath 'launch.ps1') -Action $Action
exit $LASTEXITCODE
