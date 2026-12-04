# Fresh-clone verification on Windows 10/11. No changes to your working Git repository.
param(
    [string]$BasePython = "$env:USERPROFILE\anaconda3\envs\dnlp_tools\python.exe"
)
$ErrorActionPreference = 'Stop'
$kit = Split-Path -Parent $PSScriptRoot
$root = Join-Path $env:TEMP ("BioWorkflowAI_fresh_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$venv = Join-Path $root '.venv'
$port = 8529
$server = $null
$entered = $false
try {
    if (-not (Test-Path $BasePython)) { throw "Python 없음: $BasePython" }
    Write-Host "[1/7] Fresh clone: $root"
    git clone --depth 1 'https://github.com/kimnahyun005-tech/BioWorkflow-AI.git' $root
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
    Copy-Item (Join-Path $kit 'src\train_model_c.py') (Join-Path $root 'src\train_model_c.py') -Force
    Copy-Item (Join-Path $kit 'scripts\export_model_c_type_predictions.py') (Join-Path $root 'scripts\export_model_c_type_predictions.py') -Force
    Copy-Item (Join-Path $kit 'scripts\verify_streamlit_fresh.py') (Join-Path $root 'scripts\verify_streamlit_fresh.py') -Force

    Write-Host '[2/7] Create isolated Python environment'
    & $BasePython -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
    $py = Join-Path $venv 'Scripts\python.exe'
    Push-Location $root
    $entered = $true
    Write-Host '[3/7] Install dependencies into isolated venv'
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    Write-Host '[4/7] Train all models from tracked source (no weights in GitHub)'
    & $py scripts/retrain_models_for_submission.py
    if ($LASTEXITCODE -ne 0) { throw 'model retrain failed' }
    Write-Host '[5/7] Generate and verify Model C type predictions CSV'
    & $py scripts/export_model_c_type_predictions.py
    if ($LASTEXITCODE -ne 0) { throw 'model C predictions export failed' }
    Write-Host '[6/7] Verify model inference and Streamlit AppTest'
    & $py scripts/verify_streamlit_fresh.py
    if ($LASTEXITCODE -ne 0) { throw 'inference or Streamlit AppTest failed' }
    Write-Host '[7/7] Start Streamlit and verify HTTP health endpoint'
    $server = Start-Process -FilePath $py -ArgumentList @('-m','streamlit','run','src/app.py','--server.headless=true',"--server.port=$port",'--server.address=127.0.0.1','--browser.gatherUsageStats=false') -PassThru -RedirectStandardOutput (Join-Path $root 'streamlit.log') -RedirectStandardError (Join-Path $root 'streamlit.err.log')
    $healthy = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Seconds 1
        if ($server.HasExited) { break }
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/_stcore/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { $healthy = $true; break }
        } catch { }
    }
    if (-not $healthy) { throw "Streamlit health endpoint failed. Check $root\streamlit.err.log" }
    Write-Host 'PASS: Fresh clone + venv + A/B/C retrain + Model C CSV + model inference + Streamlit UI + HTTP health'
    Write-Host "Test work directory: $root"
} finally {
    if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
    if ($entered) { Pop-Location }
}
