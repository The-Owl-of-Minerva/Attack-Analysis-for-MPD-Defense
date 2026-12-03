$ErrorActionPreference = 'Stop'
$COMMON=@(
 '--manifest','configs/checkpoints_noMPD.json','--dataset','cifar10','--data_dir','./data','--device_ids','0',
 '--time_step','4','--node_type','LIF','--encoder','dir','--wrn_widen_factor','4',
 '--bptt_sg','triangle','--bptt_alpha','1.0',
 '--assg_sg','assg','--assg_a','0.425','--relax','1.5','--beta_1','0.9','--beta_2','0.9',
 '--gradients','bptt','bptr','assg'
)
Write-Host "`n=== no-MPD FGSM / PGD / BIM : BPTT + BPTR + ASSG ==="
$L=$COMMON+@('--batch_size','32','--worker','2','--attacks','fgsm','pgd','bim','--epsilon','8',
 '--pgd_steps','7','--bim_steps','7','--iter_alpha','0.01','--max_batches','-1','--resume_eval',
 '--out_dir','./results/results_noMPD_FGSM_PGD_BIM')
& python -m src.evaluation.evaluate_vgg11_wrn16_grid @L
if($LASTEXITCODE -ne 0){ throw 'FGSM/PGD/BIM evaluation failed' }
Write-Host "`n=== no-MPD C&W-L2 : BPTT + BPTR + ASSG ==="
$C=$COMMON+@('--batch_size','8','--worker','2','--attacks','cw','--cw_c_values','0.01','0.1','1','10','100',
 '--cw_steps','50','--cw_lr','0.01','--cw_kappa','0','--max_batches','-1','--resume_eval',
 '--out_dir','./results/results_noMPD_CW')
& python -m src.evaluation.evaluate_vgg11_wrn16_grid @C
if($LASTEXITCODE -ne 0){ throw 'CW evaluation failed' }
Write-Host "`nDONE: classic 4 attacks"
