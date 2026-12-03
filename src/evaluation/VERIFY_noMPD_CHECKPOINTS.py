from pathlib import Path
import json, sys
manifest=Path('configs/checkpoints_noMPD.json')
rows=json.loads(manifest.read_text(encoding='utf-8'))['experiments']
ok=True
for e in rows:
    p=Path(e['checkpoint']); print(f"{e['name']:<22} exists={p.is_file()}  {p}"); ok &= p.is_file()
if not ok:
    print('NOT READY: train missing no-MPD checkpoints first.'); sys.exit(2)
print('READY: all 4 no-MPD checkpoints exist.')
