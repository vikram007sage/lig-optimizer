"""Stateless simulator for comparing candidate settings within the published model."""
import json
import math
import os
import sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bo_engine import LIGOptimizer

def plan(rows):
    if not isinstance(rows,list) or not 2<=len(rows)<=60:
        raise ValueError("Enter 2 to 60 rows.")
    values=[]
    for row in rows:
        if not isinstance(row,(list,tuple)) or len(row)!=3 or any(type(n) not in (float,int) for n in row):
            raise ValueError("Each reading needs three numbers.")
        p,s,y=map(float,row)
        if not (5<=p<=50 and 1000<=s<=10000 and math.isfinite(y) and 0<y<=1e9):
            raise ValueError("Check the model bounds and positive resistance values.")
        values.append((p,s,y))
    if len({(p,s) for p,s,_ in values})<2:
        raise ValueError("Use at least two distinct settings.")
    model=LIGOptimizer(base_noise=.05)
    model.fit(values)
    rules=[{"power_threshold":38,"min_speed":2200}]
    points=model.suggest_batch(n=3,constraints=rules)
    return {"best":min(y for _,_,y in values),"points":[[float(p),float(s)] for p,s in points]}

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        status=200
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=12000 or self.headers.get_content_type()!='application/json':
                raise ValueError("Use the form to submit up to 60 readings.")
            data=plan(json.loads(self.rfile.read(size)))
        except (TypeError,ValueError,OverflowError,RecursionError):
            status,data=400,{"error":"Use 2–60 complete readings with distinct settings within the model bounds."}
        except Exception:
            status,data=422,{"error":"Could not fit the model. Check your data and try different readings."}
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
