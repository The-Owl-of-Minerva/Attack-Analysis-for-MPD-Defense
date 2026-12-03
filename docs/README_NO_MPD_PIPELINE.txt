NO-MPD CONTROL PIPELINE
========================

目标：补齐 VGG11/WRN16 的 noMPD-noAT 与 noMPD-AT，并做六攻击。

训练：
- noMPD-noAT：与现有 MPD-noAT 保持模型、T=4、TriangleGrad gamma=1、tdBN、SGD、lr=0.1、momentum=0.9、wd=5e-4、cosine、300 epoch、seed=3142；只移除 MPD loss。
- noMPD-AT：同上，并保持正式 AT：PGD eps=2/255, k=2, alpha=1/255；只移除 MPD loss。

攻击：
- FGSM/PGD/BIM/CW：继续 BPTT + BPTR + ASSG 三梯度框架。
- APGD/SA-PGD：继续现有 evaluate_apgd_sapgd_visual.py 框架。

运行顺序：
1) conda activate mpd-paper
2) Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
3) .\TRAIN_noMPD_4MODELS.ps1
4) python .\VERIFY_noMPD_CHECKPOINTS.py
5) .\RUN_noMPD_CLASSIC_4ATTACKS.ps1
6) .\RUN_noMPD_APGD_SAPGD.ps1
7) python .\MERGE_noMPD_6ATTACK_RESULTS.py

可分开训练：
.\TRAIN_noMPD_4MODELS.ps1 -Only VGG11_noAT
.\TRAIN_noMPD_4MODELS.ps1 -Only WRN16_noAT
.\TRAIN_noMPD_4MODELS.ps1 -Only VGG11_AT
.\TRAIN_noMPD_4MODELS.ps1 -Only WRN16_AT

最终 checkpoint：
ckpt/cifar10/VGG11/VGG11_noMPD_PAPER/weight_c.pth
ckpt/cifar10/WRN16/WRN16_noMPD_PAPER/weight_c.pth
ckpt/cifar10/VGG11/VGG11_noMPD_AT_PAPER_EPS2_K2_A1/weight_c.pth
ckpt/cifar10/WRN16/WRN16_noMPD_AT_PAPER_EPS2_K2_A1/weight_c.pth
