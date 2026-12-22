"""Render aggregated backtest counts as a GitHub-compatible SVG."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest import evaluate

data = evaluate(pd.read_csv(sys.argv[1]))
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="365" viewBox="0 0 920 365">',
         '<rect width="920" height="365" rx="14" fill="#101f33"/>',
         '<g font-family="Arial,sans-serif" fill="#f3f6fa">']
def label(x, y, message, size=16, color="#f3f6fa", anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{message}</text>')
label(35,42,"Playoff qualifiers correctly identified",26)
label(35,71,"Eight spots per season   /   Historical team benchmark",16,"#bed0e1")
colors = ["#92b7d6","#ffb65c"]
for j, title in enumerate(["Previous win rate","Logistic regression"]):
    key = ["wins","logistic"][j]
    label(642, 36+j*33, f"{title}   {data[key].sum()}/64",17,colors[j])
for tick in range(0,9,2):
    y = 304-tick*23
    parts.append(f'<path d="M60 {y}H885" stroke="#30455b"/>')
    label(40,y+5,tick,14,"#bed0e1","middle")
for i,row in data.iterrows():
    x = 110 + i*103
    label(x,335,f"Season {row.season}",15,"#bed0e1","middle")
    for j,key in enumerate(["wins","logistic"]):
        h = row[key]*23
        left = x-32+34*j
        parts.append(f'<rect x="{left}" y="{304-h}" width="30" height="{h}" rx="2" fill="{colors[j]}"/>')
        label(left+15,297-h,row[key],15,colors[j],"middle")
Path("benchmark.svg").write_text("\n".join(parts+["</g></svg>"]),encoding="utf-8")
