import sys,json,csv
from pathlib import Path
r=Path(sys.argv[1]);expected=int(sys.argv[2])
for i in range(1,10):
 d=r/f'client{i}'
 f=d/f'client{i}_mia.json'
 if not f.is_file():raise SystemExit(f'Missing {f}')
 obj=json.loads(f.read_text())
 if 'A0_blackbox_loss' not in obj['attacks']:raise SystemExit(f'Missing A0 in {f}')
 if not list(d.glob('*final_metrics*.csv')):raise SystemExit(f'Missing final metrics for client{i}')
print(f'PASS: nine MIA JSONs and final metrics present; requested rounds={expected}. Inspect server.log to confirm completed rounds.')
