"""Strip an HTML file to plain text (stdlib only). Usage: python3 -I html2text.py in.html out.txt"""
import sys, html
from html.parser import HTMLParser

class P(HTMLParser):
    def __init__(self):
        super().__init__(); self.out=[]; self.skip=0
    def handle_starttag(self, tag, attrs):
        if tag in ('script','style','noscript'): self.skip+=1
        if tag in ('p','br','li','h1','h2','h3','h4','tr','div','table','pre'): self.out.append('\n')
        if tag in ('td','th'): self.out.append(' | ')
        if tag=='li': self.out.append('- ')
        if tag in ('h1','h2','h3','h4'): self.out.append('#'*int(tag[1])+' ')
        if tag=='a':
            href=dict(attrs).get('href','')
            if href.startswith('http'): self.out.append('')
            self._href=href
    def handle_endtag(self, tag):
        if tag in ('script','style','noscript'): self.skip-=1
        if tag=='a' and getattr(self,'_href','').startswith('http'): self.out.append(f' <{self._href}>'); self._href=''
    def handle_data(self, d):
        if not self.skip: self.out.append(d)

p=P(); p.feed(open(sys.argv[1],encoding='utf-8',errors='replace').read())
txt=''.join(p.out)
import re
txt=re.sub(r'\n\s*\n+','\n\n',txt)
open(sys.argv[2],'w').write(txt)
print(len(txt))
