"""Parse MALT summary tables (stdlib only, no downloaded code executed).
 - full dataset table: from the METR blog HTML appendix ("Summary table")
 - public split table: from the HF dataset card README.md (malt-public and malt-transcripts-public)
Usage: python3 -I parse_tables.py <blog.html> <malt-public_README.md> <malt-transcripts-public_README.md> <outdir>
Writes summary_full.csv, summary_public.csv, summary_public_transcripts.csv
"""
import sys, csv, re
from html.parser import HTMLParser

class T(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self.cur=None; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        if tag=='table': self.cur=[]
        elif tag=='tr' and self.cur is not None: self.row=[]
        elif tag in ('td','th') and self.row is not None: self.cell=[]
    def handle_endtag(self, tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split())); self.cell=None
        elif tag=='tr' and self.row is not None:
            self.cur.append(self.row); self.row=None
        elif tag=='table' and self.cur is not None:
            self.tables.append(self.cur); self.cur=None
    def handle_data(self, d):
        if self.cell is not None: self.cell.append(d)

HDR=['has_chain_of_thought','labels','model','manually_reviewed','run_source','count']

def blog_table(path):
    t=T(); t.feed(open(path,encoding='utf-8',errors='replace').read())
    out=[]
    for tab in t.tables:
        if tab and [c.strip() for c in tab[0]]==HDR:
            for r in tab[1:]:
                if len(r)==6: out.append(r)
    return out

def md_table(path):
    out=[]; inside=False
    for line in open(path,encoding='utf-8'):
        if line.startswith('| has_chain_of_thought'): inside=True; continue
        if inside:
            if not line.startswith('|'): 
                if out: break
                continue
            cells=[c.strip() for c in line.strip().strip('|').split('|')]
            if set(''.join(cells))<=set(':-'): continue
            out.append(cells)
    return out

def write(rows, path):
    with open(path,'w',newline='') as f:
        w=csv.writer(f); w.writerow(HDR); w.writerows(rows)
    print(path, len(rows), 'rows, total count', sum(int(r[5]) for r in rows))

od=sys.argv[4]
write(blog_table(sys.argv[1]), od+'/summary_full.csv')
write(md_table(sys.argv[2]), od+'/summary_public.csv')
write(md_table(sys.argv[3]), od+'/summary_public_transcripts.csv')
