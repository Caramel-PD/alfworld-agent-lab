param(
    [ValidateSet('Menu','Viewer','Plan','Refit','Stats','Tests','Demo','Play','Setup','Stop','Legacy')]
    [string]$Action = 'Menu'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $PSScriptRoot
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent

# ---------------------------------------------------------------- offline Python (CPU)
function Test-OfflinePython([string]$Interpreter) {
    if (-not (Test-Path -LiteralPath $Interpreter)) { return $false }
    try {
        & $Interpreter -c 'import sklearn, scipy, numpy, matplotlib, pytest' 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Get-OfflinePython {
    foreach ($dir in @('.venv', '.venv-v7')) {
        $python = Join-Path $PSScriptRoot "$dir/Scripts/python.exe"
        if (Test-OfflinePython $python) { return $python }
    }
    $target = Join-Path $PSScriptRoot '.venv-v7'
    $python = Join-Path $target 'Scripts/python.exe'
    $requirements = Join-Path $PSScriptRoot 'v7/requirements-offline.txt'
    Write-Host '第一次使用：正在准备离线 Python 环境（numpy、scikit-learn 等，约 150 MB）……'
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        & $uv.Source venv --python 3.11 $target
        if ($LASTEXITCODE -eq 0) { & $uv.Source pip install --python $python -r $requirements }
    } else {
        $base = $null
        foreach ($candidate in @(@('py', '-3.11'), @('python'))) {
            if (Get-Command $candidate[0] -ErrorAction SilentlyContinue) {
                $probe = @($candidate | Select-Object -Skip 1) + @('-c', 'import sys; sys.exit(sys.version_info[:2] < (3, 11))')
                & $candidate[0] @probe 2>$null
                if ($LASTEXITCODE -eq 0) { $base = $candidate; break }
            }
        }
        if (-not $base) { throw '没有找到 Python 3.11 或更新版本。请先安装 Python 3.11（python.org），或安装 uv 后重试。' }
        $venvArgs = @($base | Select-Object -Skip 1) + @('-m', 'venv', $target)
        & $base[0] @venvArgs
        if ($LASTEXITCODE -eq 0) { & $python -m pip install --disable-pip-version-check -r $requirements }
    }
    if (-not (Test-OfflinePython $python)) { throw '离线环境安装失败，请检查网络后重试。' }
    return $python
}

function Invoke-Offline([string[]]$PythonArgs) {
    $python = Get-OfflinePython
    & $python -X utf8 @PythonArgs
    if ($LASTEXITCODE -ne 0) { throw '运行结果与正式实验不一致或出错，请看上方输出。' }
}

# ---------------------------------------------------------------- Docker and the local model
function Invoke-Compose {
    & docker compose @args
    if ($LASTEXITCODE -ne 0) { throw 'Docker 命令执行失败，请看上方输出。' }
}

function Ensure-Docker {
    try {
        & docker info --format '{{.ServerVersion}}' *> $null
        if ($LASTEXITCODE -eq 0) { return }
    } catch { }
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Test-Path -LiteralPath $desktop)) { throw '这一项需要 Docker Desktop。请先安装并启动它，然后选 8 完成首次安装。' }
    Start-Process -FilePath $desktop -WindowStyle Hidden
    Write-Host '正在启动 Docker，请稍候……'
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Seconds 2
        try {
            & docker info --format '{{.ServerVersion}}' *> $null
            if ($LASTEXITCODE -eq 0) { return }
        } catch { }
    }
    throw 'Docker 尚未就绪，请打开 Docker Desktop 查看提示。'
}

function Start-Model {
    $modelId = & docker compose ps -q --status running ollama
    if (-not $modelId) { Invoke-Compose up -d ollama }
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $tags = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
            if (@($tags.models | Where-Object { $_.name -eq 'qwen2.5:7b-instruct' }).Count -eq 1) { return }
            throw '本机还没有 Qwen2.5-7B 模型。请先选 8 完成首次安装。'
        } catch [System.Net.WebException] { Start-Sleep -Seconds 1 }
    }
    throw '模型服务未就绪。请运行 docker compose logs ollama 查看原因。'
}

function Get-DataVolumeArgs {
    # A Docker volume copy of the ALFWorld data loads much faster than the Windows folder mount.
    $fast = @(& docker volume ls --format '{{.Name}}' --filter 'name=^alfworld-course-revision-data$')
    if ($fast -contains 'alfworld-course-revision-data') { return @('-v', 'alfworld-course-revision-data:/data/alfworld') }
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'data/json_2.1.1'))) {
        throw '还没有 ALFWorld 场景数据。请先选 8 完成首次安装。'
    }
    return @()
}

function Invoke-Demo {
    Ensure-Docker
    $volume = Get-DataVolumeArgs
    Start-Model
    Write-Host ''
    Write-Host '同一个任务依次运行三种策略：ReAct 每步问模型、固定每 3 步问一次、学习触发器（省钱档）。'
    Write-Host '默认任务是“洗一把叉子放进抽屉”，正式实验里固定 k=3 在这里失败，学习触发只问 4 次就成功。'
    Write-Host '本机用的是 4-bit 量化模型，个别步骤可能和正式实验（A40 原版权重）不同。全程约 3 分钟。'
    $game = Read-Host '直接回车用默认任务，或输入 valid_seen 任务名的一部分'
    $cmd = @('run', '--rm', '-e', 'LLM_MODEL=qwen2.5:7b-instruct') + $volume + @('lab', 'python', '-u', '-m', 'v7.demo')
    if ($game) { $cmd += @('--game', $game) }
    Invoke-Compose @cmd
}

# ---------------------------------------------------------------- menu actions
function Open-File([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { throw "找不到文件：$Path" }
    Start-Process -FilePath $Path
}

function Show-Legacy {
    Write-Host ''
    Write-Host '旧版材料（v6 及更早，仅供追溯；当前结论以 v7 为准）'
    Write-Host '  1  v6 实验报告 PDF'
    Write-Host '  2  v6 结果浏览器'
    Write-Host '  3  首版结果浏览器'
    Write-Host '  0  返回'
    switch (Read-Host '输入编号') {
        '1' { Open-File (Join-Path $PSScriptRoot 'delivery/新版实验报告.pdf') }
        '2' { Open-File (Join-Path $PSScriptRoot 'delivery/新版结果浏览器.html') }
        '3' { Open-File (Join-Path $PSScriptRoot 'delivery/结果浏览器.html') }
    }
}

function Run-Action([string]$Selected) {
    switch ($Selected) {
        'Viewer' { Open-File (Join-Path $PSScriptRoot 'delivery/v7_结果浏览器.html') }
        'Plan'   { Open-File (Join-Path $RepoRoot '改进方案2.0.md') }
        'Refit'  { Invoke-Offline @('-m', 'v7.verify', 'refit') }
        'Stats'  { Invoke-Offline @('-m', 'v7.verify', 'stats') }
        'Tests'  { Invoke-Offline @('-m', 'pytest', 'v7/test_v7.py', '-q', '-p', 'no:cacheprovider') }
        'Demo'   { Invoke-Demo }
        'Play'   {
            Ensure-Docker
            $volume = Get-DataVolumeArgs
            $cmd = @('run', '--rm') + $volume + @('lab', 'python', 'tools/play.py')
            Invoke-Compose @cmd
        }
        'Setup'  {
            Ensure-Docker
            Invoke-Compose build lab
            Invoke-Compose run --rm lab python tools/download_data.py
            Invoke-Compose up -d ollama
            Invoke-Compose exec ollama ollama pull qwen2.5:7b-instruct
            Invoke-Compose run --rm lab python tools/check_environment.py --model
            $null = Get-OfflinePython
            Write-Host '首次安装完成。' -ForegroundColor Green
        }
        'Stop'   { Ensure-Docker; Invoke-Compose stop ollama; Write-Host '模型已停止，显存已释放。' }
        'Legacy' { Show-Legacy }
    }
}

function Show-Menu {
    Write-Host ''
    Write-Host '==============================================='
    Write-Host ' ALFWorld 事件触发推理：什么时候值得再问一次模型'
    Write-Host '==============================================='
    Write-Host ' 看结果（离线，打开即用）'
    Write-Host '   1  结果浏览器：结论表、同一任务逐步对比、学习触发器学到了什么'
    Write-Host '   2  改进方案 2.0：实验设计和事先写定的假设'
    Write-Host ' 自己核对（离线，CPU，各约 10 秒）'
    Write-Host '   3  用保存的 240 局数据重新训练学习触发器，核对与正式实验所用的一致'
    Write-Host '   4  用保存的全部轨迹重新计算结果表和假设检验，核对与报告一致'
    Write-Host '   5  运行单元测试'
    Write-Host ' 现场演示（需要 Docker Desktop 和 NVIDIA 显卡）'
    Write-Host '   6  同一任务对比三种策略：每步问 / 固定间隔 / 学习触发'
    Write-Host '   7  自己动手玩一局文字家居'
    Write-Host ' 其他'
    Write-Host '   8  首次安装（演示环境、场景数据、本机模型，约 7 GB）'
    Write-Host '   9  停止本机模型，释放显存'
    Write-Host '  10  旧版材料（v6 报告与浏览器）'
    Write-Host '   0  退出'
}

try {
    if ($Action -ne 'Menu') { Run-Action $Action; exit 0 }
    $actions = @{'1'='Viewer';'2'='Plan';'3'='Refit';'4'='Stats';'5'='Tests';'6'='Demo';'7'='Play';'8'='Setup';'9'='Stop';'10'='Legacy'}
    do {
        Show-Menu
        $choice = (Read-Host '输入编号').Trim()
        if ($actions.ContainsKey($choice)) {
            try { Run-Action $actions[$choice] }
            catch { Write-Host $_.Exception.Message -ForegroundColor Red }
        } elseif ($choice -ne '0') { Write-Host '没有这个编号。' }
    } while ($choice -ne '0')
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
