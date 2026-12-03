$ErrorActionPreference = "Stop"
& python -m src.evaluation.validate_paper_config --network VGG11 --batch_size 2 --time_step 4
if ($LASTEXITCODE -ne 0) { throw "VGG11 structural smoke test failed." }
& python -m src.evaluation.validate_paper_config --network WRN16 --batch_size 2 --time_step 4
if ($LASTEXITCODE -ne 0) { throw "WRN16 structural smoke test failed." }
Write-Host "Both structural smoke tests passed."
