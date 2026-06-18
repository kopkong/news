& "$PSScriptRoot\.venv-ml\Scripts\Activate.ps1"
$env:MPLCONFIGDIR = "$PSScriptRoot\.cache\matplotlib"
Write-Host "ML environment activated: $PSScriptRoot\.venv-ml"
Write-Host "Python: $(python --version)"
