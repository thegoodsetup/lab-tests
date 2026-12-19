#!/usr/bin/env python3
"""Engine-agnostic version of our first-test bench.py (same 8 tasks and checks) for OpenAI-compatible servers
(llama.cpp, Betelgeuse, Magnitude). Usage: python3 bench2.py <base_url> <label> [runs] [ctx_note]
Decode speed = (completion tokens - 1) / (last token time - first token time), measured client-side on the
same machine, so every engine is timed the same way; server timings and draft acceptance are kept when given."""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request

BASE, LABEL = sys.argv[1].rstrip('/'), sys.argv[2]
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
NOTE = sys.argv[4] if len(sys.argv) > 4 else ''
HERE = os.path.dirname(os.path.abspath(__file__))
CTX = open(os.path.join(HERE, 'context.txt')).read()
STEPS = open(os.path.join(HERE, 'context-answer.txt')).read().splitlines()
AUTH = {'Authorization': 'Bearer ' + os.environ['BENCH_API_KEY']} if os.environ.get('BENCH_API_KEY') else {}  # never printed
MODEL = os.environ.get('BENCH_MODEL') or json.load(urllib.request.urlopen(urllib.request.Request(BASE + '/v1/models', headers=AUTH), timeout=30))['data'][0]['id']


def ask(prompt, think=False, num_predict=1200):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'stream': True,
            'stream_options': {'include_usage': True}, 'temperature': 0, 'seed': 7, 'max_tokens': num_predict,
            'chat_template_kwargs': {'enable_thinking': think}}
    req = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json', **AUTH})
    t0 = time.time(); first = last = None; text = reasoning = ''; usage = timings = None; pieces = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            d = json.loads(line[5:])
            usage = d.get('usage') or usage
            timings = d.get('timings') or timings
            for c in d.get('choices', []):
                delta = c.get('delta', {})
                got = delta.get('content') or ''
                rs = delta.get('reasoning_content') or delta.get('reasoning') or ''
                if got or rs:
                    now = time.time(); first = first or now; last = now; pieces += 1
                    text += got; reasoning += rs
    n = (usage or {}).get('completion_tokens') or pieces
    p = (usage or {}).get('prompt_tokens') or 0
    ttft = (first - t0) if first else None
    return {'text': text, 'reasoning': reasoning, 'gen_tokens': n, 'prompt_tokens': p,
            'gen_tps': round((n - 1) / (last - first), 1) if first and last and last > first and n > 1 else None,
            'ttft_s': round(ttft, 3) if ttft else None,
            'prompt_tps_client': round(p / ttft, 1) if ttft and p else None,
            'server_timings': timings, 'wall_s': round(time.time() - t0, 2)}


def isbn_ok(code):
    m = re.search(r'```(?:python)?\n(.*?)```', code, re.S)
    src = m.group(1) if m else code
    test = src + '''
cases = {"0306406152": True, "0-306-40615-2": True, "080442957X": True, "0306406153": False, "12345": False, "ABCDEFGHIJ": False}
print(all(is_valid_isbn10(k) == v for k, v in cases.items()))
'''
    try:
        out = subprocess.run([sys.executable, '-I', '-c', test], capture_output=True, text=True, timeout=10)
        return out.stdout.strip().endswith('True')
    except Exception:
        return False


TASKS = [
    ('short_en', False, 'Explain in three sentences what a DNS server does, for someone who is not technical.', None),
    ('long_es', False, 'Escribe una guía de unas 400 palabras, en español neutro, para hacer un respaldo 3-2-1 de las fotos familiares en casa.', None),
    ('context', False, CTX + '\n\nList the titles of every numbered step in the guide above, exactly as written, one per line. Nothing else.',
     lambda t: sum(s.lower() in t.lower() for s in STEPS) / len(STEPS)),
    ('math', False, 'Pens cost $1.25 each and notebooks $3.40 each. I buy 7 pens and 4 notebooks and pay with a $50 bill. How much change do I get? End with "ANSWER: <number>".',
     lambda t: '27.65' in t.split('ANSWER')[-1]),
    ('math_think', True, 'Pens cost $1.25 each and notebooks $3.40 each. I buy 7 pens and 4 notebooks and pay with a $50 bill. How much change do I get? End with "ANSWER: <number>".',
     lambda t: '27.65' in t.split('ANSWER')[-1]),
    ('days', False, 'Today is Thursday. What day of the week will it be in 100 days? End with "ANSWER: <day>".',
     lambda t: 'saturday' in t.split('ANSWER')[-1].lower()),
    ('code', False, 'Write a Python function is_valid_isbn10(s: str) -> bool that accepts hyphens, an uppercase X as the last check digit, and rejects anything else. Return only the code in one ```python block.',
     isbn_ok),
    ('facts_es', False, 'Responde solo con JSON de la forma {"capital": ..., "anio": ..., "bits": ...}: la capital de Australia, el año en que el ser humano llegó a la Luna y cuántos bits tiene un byte.',
     lambda t: all(x in t for x in ('Canberra', '1969')) and re.search(r'"bits"\s*:\s*"?8', t) is not None),
]

results = {'base': BASE, 'model': MODEL, 'label': LABEL, 'note': NOTE, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'runs': []}
for run in range(RUNS):
    for name, think, prompt, check in TASKS:
        try:
            d = ask(prompt, think)
        except urllib.error.HTTPError as e:  # e.g. prompt longer than the server's context: record and go on
            print(f"run {run+1} {name:10s} ERROR {e.code} {e.read()[:200]!r}", flush=True)
            results['runs'].append({'run': run + 1, 'task': name, 'think': think, 'error': e.code})
            continue
        st = d['server_timings'] or {}
        row = {'run': run + 1, 'task': name, 'think': think, **{k: v for k, v in d.items() if k not in ('text', 'reasoning')},
               'server_gen_tps': st.get('predicted_per_second'), 'server_prompt_tps': st.get('prompt_per_second'),
               'draft_n': st.get('draft_n'), 'draft_accepted': st.get('draft_n_accepted'),
               'correct': (check(d['text']) if check else None), 'response': d['text'], 'thinking': d['reasoning']}
        results['runs'].append(row)
        acc = f" draft {row['draft_accepted']}/{row['draft_n']}" if row['draft_n'] else ''
        print(f"run {run+1} {name:10s} prompt {row['prompt_tokens']:5d} ttft {row['ttft_s']}s | gen {row['gen_tokens']:4d} @ {row['gen_tps']} t/s (server {row['server_gen_tps']}){acc} | ok={row['correct']}", flush=True)

os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump(results, open(os.path.join(HERE, 'results', f'{LABEL}.json'), 'w'), indent=1, ensure_ascii=False)
print('saved', LABEL)
