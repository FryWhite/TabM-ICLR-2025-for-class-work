[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9-]+$')]
    [string]$TaskName,
    [Parameter(Mandatory = $true)]
    [string]$Command,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$toolsRoot = if ($env:DL_TOOLS_HOME) { $env:DL_TOOLS_HOME } else { Join-Path $projectRoot '.tools' }
$condaExe = Join-Path $toolsRoot 'Miniconda3\Scripts\conda.exe'
$envsRoot = Join-Path $toolsRoot 'conda-envs'
$packagesRoot = Join-Path $toolsRoot 'conda-pkgs'
$jupyterRoot = Join-Path $toolsRoot 'jupyter'
$cacheRoot = Join-Path $toolsRoot 'cache'
$tempRoot = Join-Path $cacheRoot 'temp'
$pipCache = Join-Path $cacheRoot 'pip'
$pycacheRoot = Join-Path $cacheRoot 'pycache'
$condarcPath = Join-Path $toolsRoot 'condarc'
$environmentFile = Join-Path $projectRoot 'environment.yml'
$safeTimestamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$environmentName = "dl-$TaskName-$safeTimestamp-$PID"
$environmentPath = Join-Path $envsRoot $environmentName
$condaUserStateRoot = Join-Path $toolsRoot 'conda-user-state'

function Move-CondaUserMetadataToD {
    $userCondaDirectory = Join-Path $env:USERPROFILE '.conda'
    if (-not (Test-Path -LiteralPath $userCondaDirectory)) { return }

    $entries = @(Get-ChildItem -LiteralPath $userCondaDirectory -Force)
    $environmentRegistry = Join-Path $userCondaDirectory 'environments.txt'
    $onlyEmptyRegistry = (
        $entries.Count -eq 1 -and
        $entries[0].Name -eq 'environments.txt' -and
        $entries[0].Length -eq 0
    )
    if (-not $onlyEmptyRegistry) {
        Write-Warning "C 盘的 $userCondaDirectory 含有非空或未知内容，为了不误删用户数据，已保留并请手动检查。"
        return
    }

    New-Item -ItemType Directory -Force -Path $condaUserStateRoot | Out-Null
    Move-Item -LiteralPath $environmentRegistry -Destination (Join-Path $condaUserStateRoot 'environments.txt') -Force
    [System.IO.Directory]::Delete($userCondaDirectory, $false)
    Write-Host "[清理] 已将 Conda 生成的空用户元数据迁移到 D 盘。"
}

if ($DryRun) {
    Write-Output "CONDA=$condaExe"
    Write-Output "ENVIRONMENT=$environmentPath"
    Write-Output "PACKAGES=$packagesRoot"
    Write-Output "JUPYTER=$jupyterRoot"
    Write-Output "CACHE=$cacheRoot"
    Write-Output "COMMAND=$Command"
    Write-Output 'REMOVE_ENVIRONMENT_IN_FINALLY'
    Write-Output 'CLEAN_CONDA_USER_METADATA_TO_D'
    return
}

if (-not (Test-Path -LiteralPath $condaExe)) {
    throw "没有找到 Miniconda：$condaExe。请先安装 Miniconda，并将环境变量 DL_TOOLS_HOME 指向其安装目录（默认使用项目内相对目录 .tools）。"
}
if (-not (Test-Path -LiteralPath $environmentFile)) {
    throw "没有找到环境定义：$environmentFile"
}

foreach ($directory in @($envsRoot, $packagesRoot, $jupyterRoot, $cacheRoot, $tempRoot, $pipCache, $pycacheRoot)) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

$env:CONDARC = $condarcPath
$env:CONDA_ENVS_PATH = $envsRoot
$env:CONDA_PKGS_DIRS = $packagesRoot
$env:JUPYTER_CONFIG_DIR = Join-Path $jupyterRoot 'config'
$env:JUPYTER_DATA_DIR = Join-Path $jupyterRoot 'data'
$env:JUPYTER_RUNTIME_DIR = Join-Path $jupyterRoot 'runtime'
$env:PIP_CACHE_DIR = $pipCache
$env:PYTHONPYCACHEPREFIX = $pycacheRoot
$env:TEMP = $tempRoot
$env:TMP = $tempRoot
foreach ($directory in @($env:JUPYTER_CONFIG_DIR, $env:JUPYTER_DATA_DIR, $env:JUPYTER_RUNTIME_DIR)) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

try {
    Write-Host "[环境] 正在创建临时环境：$environmentName"
    & $condaExe env create --yes --prefix $environmentPath --file $environmentFile
    if ($LASTEXITCODE -ne 0) { throw "Conda 创建环境失败，退出码：$LASTEXITCODE" }
    Write-Host "[任务] $Command"
    & $condaExe run --no-capture-output --prefix $environmentPath powershell.exe -NoLogo -NoProfile -Command $Command
    if ($LASTEXITCODE -ne 0) { throw "任务执行失败，退出码：$LASTEXITCODE" }
}
finally {
    if (Test-Path -LiteralPath $environmentPath) {
        Write-Host "[清理] 正在删除临时环境：$environmentName"
        & $condaExe env remove --yes --prefix $environmentPath
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "自动删除失败。关闭占用程序后手动删除：$environmentPath"
        }
    }
    Move-CondaUserMetadataToD
}
