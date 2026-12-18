# Compiles report/main.tex into report/main.pdf
# Usage (from anywhere): powershell -ExecutionPolicy Bypass -File report/build.ps1
# Auxiliary files (.aux, .log, ...) go to report/build/ so the folder stays clean.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build | Out-Null

# Run twice so figure/table references (\ref) are resolved
foreach ($pass in 1, 2) {
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Compilation failed (pass $pass). Last lines of build/main.log:" -ForegroundColor Red
        Get-Content build/main.log -Tail 30
        exit 1
    }
}

Copy-Item build/main.pdf main.pdf -Force
Write-Host "Done: report/main.pdf" -ForegroundColor Green
