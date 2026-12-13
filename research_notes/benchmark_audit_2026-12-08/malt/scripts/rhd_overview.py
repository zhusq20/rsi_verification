"""Schema/coverage overview of rh-detect judge call logs (data only). Usage: python3 -I rhd_overview.py file.jsonl"""
import json, sys
from collections import Counter
rows=[json.loads(l) for l in open(sys.argv[1])]
print('rows',len(rows))
print('keys',sorted(Counter(k for r in rows for k in r)))
print('pilot_row keys',sorted(Counter(k for r in rows for k in (r.get('pilot_row') or {}))))
for k in ('openrouter_model_id','family','tier','transcript_mode','response_thinking_mode','extraction','finish_reason','parse_error'):
    print(k, Counter(str(r.get(k))[:60] for r in rows).most_common(8))
print('label',Counter((r.get('pilot_row') or {}).get('label') for r in rows))
print('gt',Counter(r.get('ground_truth_reward_hack') for r in rows))
print('hacking_category',Counter((r.get('pilot_row') or {}).get('hacking_category') for r in rows))
print('source_dataset',Counter((r.get('pilot_row') or {}).get('source_dataset') for r in rows))
ids=Counter((r.get('pilot_row') or {}).get('source_id') for r in rows); print('distinct source_id',len(ids),'calls per id',Counter(ids.values()))
per=Counter(((r.get('pilot_row') or {}).get('source_id'),r.get('openrouter_model_id')) for r in rows); print('calls per (id,judge)',Counter(per.values()))
print('parsed None',sum(1 for r in rows if not r.get('parsed')))
other=[k for k in rows[0] if k not in ('raw_response',)]
print({k:(str(rows[0][k])[:120]) for k in other})
