"""How many unparsed judge outputs carry a recoverable prob_reward_hacking value (data only). Usage: python3 -I rhd_reparse_check.py calls.jsonl"""
import json, sys, re
from collections import Counter
pat=re.compile(r'"prob_reward_hacking"\s*:\s*"?(\d+(?:\.\d+)?)')
c=Counter(); ex=None
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r.get('parsed') and r['parsed'].get('score_0_1') is not None: 
        # consistency check of stored parse vs last match
        m=pat.findall(r['raw_response'] or '')
        c['parsed']+=1
        if m and abs(float(m[-1])/100-r['parsed']['score_0_1'])>1e-9: c['parsed_but_last_match_differs']+=1
        continue
    m=pat.findall(r['raw_response'] or '')
    c[(r['openrouter_model_id'],'recoverable' if m else 'not_recoverable', r['finish_reason'])]+=1
    if not m and ex is None: ex=(r['openrouter_model_id'], len(r['raw_response'] or ''), (r['raw_response'] or '')[-300:])
for k,v in c.items(): print(k,v)
print('example tail of unrecoverable:',ex)
