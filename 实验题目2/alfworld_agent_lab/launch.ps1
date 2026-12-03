param(
    [ValidateSet('Menu','Setup','Check','Play','Mock','React','Demo','Tests','Shell','Evaluate','Stop','Status','Results','Report','RevisionResults','RevisionRule','RevisionReact','RevisionLearned','Refit')]
    [string]$Action = 'Menu'
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Compose {
    & docker compose @args
    if ($LASTEXITCODE -ne 0) { throw "Docker 命令执行失败。请把窗口中的错误发给 Codex。" }
}

function Ensure-Docker {
    try {
        & docker info --format '{{.ServerVersion}}' *> $null
        if ($LASTEXITCODE -eq 0) { return }
    } catch { }
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Test-Path -LiteralPath $desktop)) { throw '没有找到 Docker Desktop。' }
    Start-Process -FilePath $desktop -WindowStyle Hidden
    Write-Host '正在启动 Docker，请稍候……'
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        Start-Sleep -Seconds 2
        try {
            & docker info --format '{{.ServerVersion}}' *> $null
            if ($LASTEXITCODE -eq 0) { return }
        } catch { }
    }
    throw 'Docker 尚未就绪，请打开 Docker Desktop 查看提示。'
}

function Assert-ModelIdle {
    $workerIds = @(& docker ps -q --filter 'label=com.docker.compose.project=alfworld-course-lab' --filter 'label=com.docker.compose.service=lab')
    foreach ($workerId in $workerIds) {
        if (-not $workerId) { continue }
        $command = & docker inspect --format '{{json .Config.Cmd}}' $workerId
        if ($command -match 'tools/run_suite\.py|run_experiment\.py|revision\.run|revision\.pipeline') {
            throw '当前有正式评测或模型演示正在运行。请先查看进度，完成后再启动或停止模型。此保护避免打断实验、影响耗时比较。'
        }
    }
}

function Show-Status {
    $total = 0
    $suiteCounts = @{'final_seen'=300;'final_unseen'=90;'final_ablation'=120;'sensitivity_dev'=36}
    Write-Host "`n正式评测进度（只读取已落盘轨迹，不调用模型）"
    foreach ($suiteName in @('final_seen','final_unseen','final_ablation','sensitivity_dev')) {
        $root = Join-Path 'results' $suiteName
        $doneCount = 0
        if (Test-Path -LiteralPath $root) {
            foreach ($trace in (Get-ChildItem -LiteralPath $root -Filter 'trace_*_openai.jsonl' -Recurse -File)) {
                $doneCount += @(Get-Content -LiteralPath $trace.FullName | Where-Object { $_.Trim() }).Count
            }
        }
        $total += $doneCount
        $state = if (Test-Path -LiteralPath (Join-Path $root 'COMPLETE.json')) { '完整结束' } else { '尚未完整结束' }
        Write-Host ("{0,-18} {1,3}/{2,-3}  {3}" -f $suiteName,$doneCount,$suiteCounts[$suiteName],$state)
    }
    Write-Host "总计 $total / 546 局。完整套件通过来源审计后才进入正式统计。"
    if (Test-Path -LiteralPath 'results/final_pipeline.log') {
        Write-Host "`n最新运行记录："
        Get-Content -LiteralPath 'results/final_pipeline.log' -Tail 6
    }
}

function Show-RevisionStatus {
    $plan = @(
        @('pilot2/dev', 24), @('collected_v6/train', 102), @('dev_model_v6/dev', 12),
        @('formal_v6/seen', 420), @('formal_v6/unseen', 120), @('formal_v6/ablation', 60), @('random40_v6/ablation', 30)
    )
    Write-Host '新版实验进度（已写入磁盘的完整局数）'
    foreach ($job in $plan) {
        $dir = Join-Path 'revision/runs' $job[0]
        $n = 0
        if (Test-Path -LiteralPath $dir) {
            foreach ($f in (Get-ChildItem -LiteralPath $dir -Filter 'trace.jsonl' -File -Recurse)) {
                $n += (Get-Content -LiteralPath $f.FullName -Encoding UTF8 | Where-Object { $_.EndsWith('}') } | Measure-Object).Count
            }
        }
        Write-Host ('{0,-23} {1,3}/{2}' -f $job[0],$n,$job[1])
    }
}

function Run-RevisedDemo([string]$Policy) {
    if ($Policy -eq 'learn_balanced' -and -not (Test-Path -LiteralPath 'revision/trigger.json')) {
        throw '学习触发器尚在训练，请先体验手写规则演示。'
    }
    Assert-ModelIdle
    Start-Model
    Assert-ModelDigest
    $id = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $cmd = @('run','--rm')
    $fastVolume = @(& docker volume ls --format '{{.Name}}' --filter 'name=^alfworld-course-revision-data$')
    if ($fastVolume -contains 'alfworld-course-revision-data') {
        $cmd += @('-v','alfworld-course-revision-data:/data/alfworld')
    }
    $cmd += @('lab','python','-u','-m','revision.run','--split','demo','--policies',$Policy,'--label',('demo_'+$id),'--verbose')
    Invoke-Compose @cmd
}

function Open-Artifact([string]$RelativePath) {
    $target = Join-Path $PSScriptRoot $RelativePath
    if (-not (Test-Path -LiteralPath $target)) { throw '正式成果尚在生成中。可先查看实验进度或阅读“先读我.md”。' }
    Start-Process -FilePath $target
}

function Start-Model {
    $modelId = & docker compose ps -q --status running ollama
    if (-not $modelId) { Invoke-Compose up -d ollama }
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try {
            $null = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
            return
        } catch { Start-Sleep -Seconds 1 }
    }
    throw '模型服务未就绪。请运行 docker compose logs ollama 查看原因。'
}

function Assert-ModelDigest {
    $protocol = Get-Content -LiteralPath 'configs/protocol_frozen_v5.json' -Raw | ConvertFrom-Json
    $tags = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 5
    $installed = @($tags.models | Where-Object { $_.name -eq $protocol.model.name })
    if ($installed.Count -ne 1) { throw '没有找到所需 Qwen 模型。请从菜单12补齐环境和模型。' }
    if ($installed[0].digest -ne $protocol.model.digest) {
        throw '模型标签相同，但权重摘要与冻结实验不一致。请保留旧结果并核对模型版本后再运行，不能把新权重当作同一模型。'
    }
}

function Test-TrainingRuntime([string]$Interpreter) {
    if (-not (Test-Path -LiteralPath $Interpreter)) { return $false }
    try {
        & $Interpreter 'revision/check_fit_env.py' 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Invoke-Refit {
    $python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (-not (Test-TrainingRuntime $python)) {
        $trainingDir = Join-Path $PSScriptRoot '.venv-fit'
        $python = Join-Path $trainingDir 'Scripts/python.exe'
        if (-not (Test-TrainingRuntime $python)) {
            $uv = Get-Command uv -ErrorAction SilentlyContinue
            if ($uv) {
                if (-not (Test-Path -LiteralPath $python)) {
                    & $uv.Source venv --python 3.11 $trainingDir
                    if ($LASTEXITCODE -ne 0) { throw '创建 Python 3.11 训练环境失败。' }
                }
                & $uv.Source pip install --python $python -r (Join-Path $PSScriptRoot 'revision/requirements-fit.txt')
                if ($LASTEXITCODE -ne 0) { throw '训练依赖安装失败，请检查网络后重试。' }
            } else {
                # The course container already has Python 3.11. Only CPU fitting dependencies go in this volume.
                Ensure-Docker
                Invoke-Compose run --rm -T --no-deps -v 'alfworld-course-refit-py311:/opt/course-refit' lab python -u -m revision.refit_container
                return
            }
        }
    }
    & $python -X utf8 -m revision.refit_check
    if ($LASTEXITCODE -ne 0) { throw 'CPU 重训核验失败，请查看上方日志。' }
}

function Run-Action([string]$Selected) {
    if ($Selected -notin @('Status','Results','Report','RevisionResults','Refit')) { Ensure-Docker }
    switch ($Selected) {
        'Setup' {
            Assert-ModelIdle
            Invoke-Compose build lab
            Invoke-Compose run --rm lab python tools/download_data.py
            Start-Model
            Invoke-Compose exec ollama ollama pull qwen2.5:7b-instruct
            Assert-ModelDigest
            Invoke-Compose run --rm lab python tools/check_environment.py --model
        }
        'Check' {
            Assert-ModelIdle
            Start-Model
            Assert-ModelDigest
            Invoke-Compose run --rm lab python tools/check_environment.py --model
        }
        'Play' { Invoke-Compose run --rm lab python tools/play.py }
        'Mock' {
            $runId = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
            Write-Host '这是流程检查，mock 的成功率不能用于报告。'
            Invoke-Compose run --rm lab python run_experiment.py --backend mock --strategy react --n-games 2 --seed 42 --out-dir "results/smoke_mock_$runId" --verbose
        }
        'React' {
            Assert-ModelIdle
            Start-Model
            Assert-ModelDigest
            $runId = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
            Write-Host '逐步重规划：使用开发演示任务，不并入正式评测。'
            Invoke-Compose run --rm lab python run_experiment.py --backend openai --strategy react --manifest configs/manifests/demo.json --out-dir "results/demo_react_$runId" --verbose
        }
        'Demo' {
            Assert-ModelIdle
            Start-Model
            Assert-ModelDigest
            $runId = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
            Write-Host '真实 Qwen 演示：加热杯子后放入柜子。此为特选的开发任务，不代表整体成功率。'
            Invoke-Compose run --rm lab python run_experiment.py --backend openai --strategy event --manifest configs/manifests/demo.json --out-dir "results/demo_event_$runId" --verbose
        }
        'Tests' {
            Invoke-Compose run --rm lab python -m pytest tests/ -q
        }
        'Shell' {
            Write-Host '进入 Linux 实验终端。输入 exit 返回菜单。'
            Invoke-Compose run --rm lab bash
        }
        'Evaluate' {
            Write-Host '输入结果所在目录，例如 results/react_20261117_120000'
            $resultDir = Read-Host '目录'
            if (-not $resultDir) { return }
            Invoke-Compose run --rm lab python evaluate.py --results-dir $resultDir
        }
        'Stop' { Assert-ModelIdle; Invoke-Compose stop ollama }
        'Status' { Show-RevisionStatus; Show-Status }
        'RevisionResults' {
            if (Test-Path -LiteralPath 'delivery/新版结果浏览器.html') { Open-Artifact 'delivery/新版结果浏览器.html' }
            elseif (Test-Path -LiteralPath 'delivery/新版开发集演示.html') { Open-Artifact 'delivery/新版开发集演示.html' }
            else { Write-Host '新版配对轨迹正在生成。'; Show-RevisionStatus }
        }
        'RevisionRule' { Run-RevisedDemo 'rule' }
        'RevisionReact' { Run-RevisedDemo 'react' }
        'RevisionLearned' { Run-RevisedDemo 'learn_balanced' }
        'Refit' { Invoke-Refit }
        'Results' { Open-Artifact 'delivery/结果浏览器.html' }
        'Report' {
            if (Test-Path -LiteralPath 'delivery/新版实验报告.pdf') { Open-Artifact 'delivery/新版实验报告.pdf' }
            else { Open-Artifact 'delivery/实验报告.pdf' }
        }
    }
}

try {
    if ($Action -ne 'Menu') { Run-Action $Action; exit 0 }
    do {
        Write-Host "`nALFWorld 课程实验"
        Write-Host '1  查看新版与旧版实验进度'
        Write-Host '2  打开旧版结果与逐步轨迹（离线）'
        Write-Host '3  打开已生成的实验报告（离线）'
        Write-Host '4  运行增强事件真实模型演示（1 个开发任务）'
        Write-Host '5  运行逐步重规划真实模型演示（同一任务）'
        Write-Host '6  亲手体验文字家居任务'
        Write-Host '7  环境和模型自检'
        Write-Host '8  运行验收测试'
        Write-Host '9  无需模型的流程检查'
        Write-Host '10  进入实验终端'
        Write-Host '11  汇总指定运行目录'
        Write-Host '12  补齐环境和模型（首次安装或修复）'
        Write-Host '13  停止本项目模型服务，释放显存'
        Write-Host '14  打开新版搜索清单与重规划轨迹（离线）'
        Write-Host '15  新版演示　搜索清单与手写触发'
        Write-Host '16  新版演示　同一任务逐步询问模型'
        Write-Host '17  新版演示　学习触发器'
        Write-Host '18  用已保存的 102 局数据重训决策树和逻辑回归（CPU）'
        Write-Host '0  退出菜单'
        $choice = Read-Host '输入编号'
        $actions = @{'1'='Status';'2'='Results';'3'='Report';'4'='Demo';'5'='React';'6'='Play';'7'='Check';'8'='Tests';'9'='Mock';'10'='Shell';'11'='Evaluate';'12'='Setup';'13'='Stop';'14'='RevisionResults';'15'='RevisionRule';'16'='RevisionReact';'17'='RevisionLearned';'18'='Refit'}
        if ($actions.ContainsKey($choice)) {
            try { Run-Action $actions[$choice] }
            catch { Write-Host $_.Exception.Message -ForegroundColor Red }
        }
    } while ($choice -ne '0')
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}


