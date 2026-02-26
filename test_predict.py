import urllib.request
import json
import sys

payload = {"features": {"HR": 80, "O2Sat": 95, "Temp": 36.8}}
data = json.dumps(payload).encode('utf-8')
req = urllib.request.Request('http://127.0.0.1:8000/predict', data=data, headers={'Content-Type': 'application/json'})

try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        status = getattr(resp, 'status', None)
        body = resp.read().decode('utf-8')
        print('STATUS:', status)
        print('BODY:', body)
except Exception as e:
    print('ERROR:', repr(e), file=sys.stderr)
    raise
