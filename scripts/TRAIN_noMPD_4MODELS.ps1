param(
  [ValidateSet('all','VGG11_noAT','WRN16_noAT','VGG11_AT','WRN16_AT')]
  [string]$Only = 'all'
)
$ErrorActionPreference = 'Stop'
$common = @(
  '--dataset','cifar10','--data_dir','./data','--batch_size','64','--epochs','300',
  '--device_ids','0','--worker','4','--lr','0.1','--momentum','0.9','--weight_decay','0.0005',
  '--time_step','4','--encoder','dir','--v_threshold','1.0','--tau','1.0','--sg_gamma','1.0',
  '--tdbn_alpha','1.0','--deterministic','--seed','3142','--log_every','50'
)
function Run-One([string]$Name,[string]$Network,[string]$SaveDir,[bool]$AT){
  if($Only -ne 'all' -and $Only -ne $Name){ return }
  Write-Host "`n=================================================="
  Write-Host "Training $Name | Network=$Network | noMPD | AT=$AT"
  Write-Host "=================================================="
  $extra=@('--network',$Network,'--save_dir',$SaveDir)
  if($Network -eq 'WRN16'){ $extra += @('--wrn_widen_factor','4') }
  if($AT){ $extra += @('--adv_training','--eps','2','--pgd_iters','2') }
  & python -m src.training.train_nomdp_paper_aligned @common @extra
  if($LASTEXITCODE -ne 0){ throw "$Name training failed" }
}
Run-One 'VGG11_noAT' 'VGG11' 'VGG11_noMPD_PAPER' $false
Run-One 'WRN16_noAT' 'WRN16' 'WRN16_noMPD_PAPER' $false
Run-One 'VGG11_AT' 'VGG11' 'VGG11_noMPD_AT_PAPER_EPS2_K2_A1' $true
Run-One 'WRN16_AT' 'WRN16' 'WRN16_noMPD_AT_PAPER_EPS2_K2_A1' $true
Write-Host "`nRequested no-MPD training jobs completed."
