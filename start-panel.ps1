param(
    [int]$Port = 38542,
    [switch]$Open
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "未找到虚拟环境 $python，请先运行: uv venv .venv --python 3.12; uv pip install --python .venv\Scripts\python.exe -e '.[dev]'"
}
$argsList = @('-m', 'colab_panel', '--port', $Port)
if ($Open) { $argsList += '--open' }
& $python @argsList
