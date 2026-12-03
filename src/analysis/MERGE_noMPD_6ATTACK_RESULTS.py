from pathlib import Path
import pandas as pd
sources=[
 ('classic',Path('results/results_noMPD_FGSM_PGD_BIM/summary.csv')),
 ('classic',Path('results/results_noMPD_CW/summary.csv')),
 ('adaptive',Path('results/results_noMPD_APGD_SAPGD/summary.csv')),
]
frames=[]
for family,p in sources:
    if not p.is_file():
        print('[SKIP]',p); continue
    df=pd.read_csv(p); df['attack_family']=family
    if 'gradient' not in df.columns: df['gradient']='current_APGD_framework'
    frames.append(df)
if not frames: raise SystemExit('No summary.csv files found')
all_df=pd.concat(frames,ignore_index=True,sort=False)
out=Path('results/results_noMPD_ALL6'); out.mkdir(exist_ok=True)
all_df.to_csv(out/'all6_long.csv',index=False,encoding='utf-8-sig')
idx=[c for c in ['network','training','experiment','gradient'] if c in all_df.columns]
wide=all_df.pivot_table(index=idx,columns='attack',values='robust_acc',aggfunc='first').reset_index()
wide.to_csv(out/'robust_acc_wide.csv',index=False,encoding='utf-8-sig')
print('[DONE]',out/'all6_long.csv'); print('[DONE]',out/'robust_acc_wide.csv')
