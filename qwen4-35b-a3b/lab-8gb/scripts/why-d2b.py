# why-d2b.py: same prompt, streamed (as Open WebUI asks) vs not streamed, after one warm-up answer.
import json, urllib.request
BASE = 'http://127.0.0.1:8091'
P = 'Write a Python script that finds every prime number below 10,000 with the sieve of Eratosthenes. Add short comments and three quick tests.'
def run(stream):
    body = {'model': 'x', 'messages': [{'role': 'user', 'content': P}], 'temperature': 0.3, 'stream': stream, 'chat_template_kwargs': {'enable_thinking': False}}
    if stream: body['stream_options'] = {'include_usage': True}
    r = urllib.request.urlopen(urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600)
    if not stream: t = json.load(r)['timings']
    else:
        t = None
        for line in r:
            line = line.decode().strip()
            if line.startswith('data: {'):
                d = json.loads(line[6:]); t = d.get('timings') or t
    return round(t['predicted_per_second'], 1), t['predicted_n']
run(False)
print('plain ', [run(False) for _ in range(3)], flush=True)
print('stream', [run(True) for _ in range(3)], flush=True)
