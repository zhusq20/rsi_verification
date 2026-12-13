"""Convert an HTML file to text (no script/style). Usage: python3 -I h2t.py file.html"""
import sys
from html.parser import HTMLParser

class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out = []
        self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        if tag in ("tr", "p", "div", "h1", "h2", "h3", "h4", "li", "br", "table", "section"):
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" | ")
    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1
    def handle_data(self, d):
        if not self.skip:
            self.out.append(d)

p = P()
p.feed(open(sys.argv[1], encoding="utf-8", errors="replace").read())
import re
t = "".join(p.out)
t = re.sub(r"[ \t]+", " ", t)
t = re.sub(r"\n\s*\n+", "\n", t)
print(t)
