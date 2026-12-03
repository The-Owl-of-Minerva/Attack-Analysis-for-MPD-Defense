$ErrorActionPreference = 'Stop'
& python -m src.evaluation.evaluate_apgd_sapgd_visual `
 --manifest 'configs/checkpoints_noMPD.json' `
 --dataset cifar10 `
 --data_dir './data' `
 --device_ids 0 `
 --time_step 4 `
 --node_type LIF `
 --encoder dir `
 --wrn_widen_factor 4 `
 --vgg_dropout 0 `
 --wrn_dropout 0 `
 --batch_size 32 `
 --worker 2 `
 --epsilon 8 `
 --steps 100 `
 --restarts 1 `
 --loss ce `
 --apgd_atan_alpha 12 `
 --sapgd_atan_alpha 16 `
 --attacks apgd sapgd `
 --seed 2026 `
 --max_batches -1 `
 --visual_samples 10 `
 --out_dir './results/results_noMPD_APGD_SAPGD'
if($LASTEXITCODE -ne 0){ throw 'APGD/SA-PGD evaluation failed' }
Write-Host "`nDONE: APGD + SA-PGD"
