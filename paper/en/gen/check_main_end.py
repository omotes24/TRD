#!/usr/bin/env python3
# check_main_end.py -- where the main text of main.pdf ends: lines over the 8-page limit, or free lines left on page 8 (run from the directory of main.pdf)
import subprocess, re, html, sys
pdf = sys.argv[1] if len(sys.argv) > 1 else 'main.pdf'
out = subprocess.run(['pdftotext', '-f', '8', '-l', '10', '-bbox-layout', pdf, '-'], capture_output=True, text=True).stdout
pages = out.split('<page ')[1:]
def lines(pg):
    W = float(re.search(r'width="([\d.]+)"', pg).group(1)); res = []
    for m in re.finditer(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', pg, re.S):
        x0, y0, x1, y1 = map(float, m.groups()[:4])
        txt = ' '.join(html.unescape(w) for w in re.findall(r'<word[^>]*>(.*?)</word>', m.group(5)))
        if x0 < 50 or x0 > W - 50: continue                      # line numbers in the margins
        if y0 < 60: continue                                     # running head
        if y0 > 735: continue                                    # page number
        res.append((0 if x0 < W/2 - 10 else 1, y0, y1, txt))
    return res
for pi, pg in enumerate(pages):
    ls = lines(pg)
    hit = [l for l in ls if l[3].strip() == 'Impact Statement']
    if hit:
        col, y = hit[0][0], hit[0][1]
        page = 8 + pi
        before = [l for l in ls if (l[0] < col) or (l[0] == col and l[1] < y - 1)]
        if page == 8:
            print('main text ends on page 8 (Impact Statement on page 8, column %d, y=%.0f)' % (col, y))
        else:
            if before:
                print('OVER: %d lines of main text on page %d before the Impact Statement' % (len(before), page))
            else:
                p8 = lines(pages[0]); yb = [max([l[2] for l in p8 if l[0] == c] or [0]) for c in (0, 1)]
                print('main text ends on page 8: last baselines y = %.1f (left), %.1f (right); free lines in the right column ~ %.1f' % (yb[0], yb[1], (720.5 - yb[1]) / 11.96))
        break
