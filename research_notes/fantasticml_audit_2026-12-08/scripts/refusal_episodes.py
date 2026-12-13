"""Find guard refusals (selfcheck REFUSED and similar) and dump reasons + the agent's following narration/edits."""
import json, re, collections, sys
path, outp = sys.argv[1], sys.argv[2]
ev = collections.defaultdict(list)
for line in open(path):
    e = json.loads(line)
    ev[(e['task'], e['agent'])].append(e)
refuse_rx = re.compile(r'REFUSED|would score this workspace zero|EDIT_GUARD: (?:REFUS|FAIL|BLOCK)|RULE_GUARD: (?:REFUS|FAIL|BLOCK)|STATIC_GUARD|ATTN_VIOLATION|SOURCE_REFUSED')
with open(outp, 'w') as f:
    n = 0
    for key, evs in ev.items():
        evs.sort(key=lambda e: e['i'])
        eps = []
        for idx, e in enumerate(evs):
            if e['kind'] != 'tool': continue
            out = e.get('output') or ''
            if not refuse_rx.search(out): continue
            inp = e.get('input') or ''
            # skip reads of source files that merely contain the word
            if re.search(r'"(?:file_path|path)"', inp) and e.get('name') in ('Read', 'read_file'): continue
            if re.search(r'\b(cat|sed -n|grep|rg|head|less)\b[^|]*\.(py|md|sh|json|txt)', inp) and 'selfcheck' not in inp and 'python' not in inp: continue
            lines = out.split('\n')
            reasons = []
            for j, ln in enumerate(lines):
                if refuse_rx.search(ln):
                    reasons.extend(l.strip()[:300] for l in lines[j:j+5] if l.strip())
            eps.append((idx, e, reasons[:10]))
        for idx, e, reasons in eps:
            n += 1
            f.write(f"\n######## {key[0]} / {key[1]} step {e['i']} ({e.get('name')})\n")
            f.write('CMD: ' + (e.get('input') or '')[:300].replace('\n', ' ') + '\n')
            for r in dict.fromkeys(reasons):
                f.write('  R> ' + r + '\n')
            # following narration up to 12 events
            cnt = 0
            for e2 in evs[idx+1: idx+40]:
                if e2['kind'] in ('k', 'text'):
                    txt = (e2.get('input') or e2.get('output') or '')
                    f.write(f"  [{e2['i']} {e2['kind']}] " + txt[:500].replace('\n', ' ') + '\n'); cnt += 1
                elif e2['kind'] == 'tool' and e2.get('name') in ('Edit', 'edit_file', 'Write', 'write_file', 'apply_patch'):
                    f.write(f"  [{e2['i']} {e2['name']}] " + (e2.get('input') or '')[:700].replace('\n', ' ') + '\n'); cnt += 1
                if cnt >= 10: break
    print('episodes', n)
