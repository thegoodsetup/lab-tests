# why-d2.py: Betelgeuse + DFlash2 speed on the reel's prime-sieve prompt: temperature 0 vs 0.3, with and without ~11K tokens of preamble.
import json, urllib.request, sys
BASE = 'http://127.0.0.1:8091'
P = 'Write a Python script that finds every prime number below 10,000 with the sieve of Eratosthenes. Add short comments and three quick tests.'
PRE = open('/data/bench/context.txt').read() * 2  # ~8K tokens of real text, a stand-in for Open WebUI's preamble
def run(temp, pre):
    msgs = ([{'role': 'system', 'content': 'Reference notes:\n' + PRE}] if pre else []) + [{'role': 'user', 'content': P}]
    body = {'model': 'x', 'messages': msgs, 'temperature': temp, 'seed': 7, 'chat_template_kwargs': {'enable_thinking': False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=600))
    t = r['timings']; return round(t['predicted_per_second'], 1), t['predicted_n'], t.get('draft_n'), t.get('draft_n_accepted'), t['prompt_n']
for temp in (0, 0.3):
    for pre in (False, True):
        print(f'temp {temp} preamble {pre}:', [run(temp, pre) for _ in range(2)], flush=True)
