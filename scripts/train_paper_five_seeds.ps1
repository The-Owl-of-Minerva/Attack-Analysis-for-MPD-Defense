$ErrorActionPreference = "Stop"
$seeds = @(3142, 3143, 3144, 3145, 3146)
foreach ($seed in $seeds) {
  & python -m src.training.train_mpd_sgr --dataset cifar10 --network VGG11 --data_dir .\data --batch_size 64 --epochs 300 --device_ids 0 --worker 4 --lr 0.1 --momentum 0.9 --weight_decay 0.0005 --time_step 4 --encoder dir --v_threshold 1 --tau 1 --sg_gamma 1 --tdbn_alpha 1 --mpd_eta 0.05 --mpd_gamma 1 --no-mpd_skip_last --strict_mpd_layers --seed $seed --save_dir "VGG11_MPD_seed$seed"
  if ($LASTEXITCODE -ne 0) { throw "VGG11 seed $seed failed." }
  & python -m src.training.train_mpd_sgr --dataset cifar10 --network WRN16 --wrn_widen_factor 4 --data_dir .\data --batch_size 64 --epochs 300 --device_ids 0 --worker 4 --lr 0.1 --momentum 0.9 --weight_decay 0.0005 --time_step 4 --encoder dir --v_threshold 1 --tau 1 --sg_gamma 1 --tdbn_alpha 1 --mpd_eta 0.05 --mpd_gamma 1 --no-mpd_skip_last --strict_mpd_layers --seed $seed --save_dir "WRN16_MPD_seed$seed"
  if ($LASTEXITCODE -ne 0) { throw "WRN16 seed $seed failed." }
}
