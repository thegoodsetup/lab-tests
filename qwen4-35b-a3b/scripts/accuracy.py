#!/usr/bin/env python3
"""Accuracy suite: 30 checkable tasks (15 code with tests, 15 maths/logic with one exact answer), temperature 0,
thinking off, one pass (at temperature 0 a configuration answers the same way every time, so breadth matters, not
repeats). Usage: python3 accuracy.py <base_url> <label>   (BENCH_MODEL / BENCH_API_KEY as in bench2.py)
Writes results/acc-<label>.json and prints the score and speed."""
import json, os, re, subprocess, sys, time, urllib.request

BASE, LABEL = sys.argv[1].rstrip('/'), sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
AUTH = {'Authorization': 'Bearer ' + os.environ['BENCH_API_KEY']} if os.environ.get('BENCH_API_KEY') else {}
MODEL = os.environ.get('BENCH_MODEL') or json.load(urllib.request.urlopen(urllib.request.Request(BASE + '/v1/models', headers=AUTH), timeout=30))['data'][0]['id']


def ask(prompt):
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'seed': 7,
            'max_tokens': 1500, 'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json', **AUTH})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    wall = time.time() - t
    return d['choices'][0]['message'].get('content') or '', d.get('usage', {}).get('completion_tokens', 0), wall, d.get('timings') or {}


def run_code(text, fn, cases):
    m = re.search(r'```(?:python)?\n(.*?)```', text, re.S)
    src = m.group(1) if m else text
    test = src + '\nimport json\ncases = json.loads(' + repr(json.dumps(cases)) + ')\n' + \
        f'print(all((json.loads(json.dumps({fn}(*c[0]))) == c[1]) for c in cases))\n'
    try:
        out = subprocess.run([sys.executable, '-I', '-c', test], capture_output=True, text=True, timeout=20)
        return out.stdout.strip().endswith('True')
    except Exception:
        return False


CODE = [  # (fn, prompt, cases [[args], expected])
    ('is_valid_isbn10', 'Write a Python function is_valid_isbn10(s: str) -> bool that accepts hyphens, an uppercase X as the last check digit, and rejects anything else.',
     [[["0306406152"], True], [["0-306-40615-2"], True], [["080442957X"], True], [["0306406153"], False], [["12345"], False], [["ABCDEFGHIJ"], False]]),
    ('luhn_valid', 'Write a Python function luhn_valid(number: str) -> bool that checks a credit card number with the Luhn algorithm. Spaces are allowed and ignored; any other non-digit makes it invalid; fewer than 2 digits is invalid.',
     [[["4539 3195 0343 6467"], True], [["8273 1232 7352 0569"], False], [["0"], False], [["059"], True], [["055a 444 285"], False]]),
    ('roman_to_int', 'Write a Python function roman_to_int(s: str) -> int that converts a valid Roman numeral (I, V, X, L, C, D, M, with subtractive forms) to an integer.',
     [[["III"], 3], [["LVIII"], 58], [["MCMXCIV"], 1994], [["CDXLIV"], 444], [["MMXXVI"], 2026]]),
    ('int_to_roman', 'Write a Python function int_to_roman(n: int) -> str that converts 1 <= n <= 3999 to a Roman numeral using subtractive notation.',
     [[[4], "IV"], [[9], "IX"], [[58], "LVIII"], [[1994], "MCMXCIV"], [[3999], "MMMCMXCIX"]]),
    ('balanced', 'Write a Python function balanced(s: str) -> bool that returns True when every (), [] and {} in s is properly opened and closed in order. Other characters are ignored.',
     [[["([]{})"], True], [["([)]"], False], [["a(b)c"], True], [["(("], False], [[""], True], [["}{"], False]]),
    ('rle', 'Write a Python function rle(s: str) -> str that run-length encodes a string as count followed by character, e.g. "aaab" -> "3a1b". Empty string returns "".',
     [[["aaab"], "3a1b"], [[""], ""], [["abc"], "1a1b1c"], [["zzzzzzzzzzzz"], "12z"]]),
    ('merge_intervals', 'Write a Python function merge_intervals(iv: list) -> list that merges overlapping closed intervals given as [start, end] lists and returns them sorted by start as lists. Touching intervals like [1,2] and [2,3] merge.',
     [[[[[1, 3], [2, 6], [8, 10], [15, 18]]], [[1, 6], [8, 10], [15, 18]]], [[[[1, 4], [4, 5]]], [[1, 5]]], [[[]], []], [[[[5, 7], [1, 2]]], [[1, 2], [5, 7]]]]),
    ('days_between', 'Write a Python function days_between(a: str, b: str) -> int that returns the absolute number of days between two dates given as "YYYY-MM-DD". Use only the standard library.',
     [[["2024-01-01", "2024-03-01"], 60], [["2023-03-01", "2023-01-01"], 59], [["2000-02-28", "2000-03-01"], 2], [["2026-12-18", "2026-12-18"], 0]]),
    ('to_base', 'Write a Python function to_base(n: int, b: int) -> str that converts a non-negative integer n to base b (2 <= b <= 36) using digits 0-9 then uppercase A-Z.',
     [[[0, 2], "0"], [[255, 16], "FF"], [[10, 2], "1010"], [[35, 36], "Z"], [[1295, 36], "ZZ"]]),
    ('is_prime', 'Write a Python function is_prime(n: int) -> bool for any integer n.',
     [[[-7], False], [[0], False], [[1], False], [[2], True], [[97], True], [[7919], True], [[7917], False]]),
    ('word_freq', 'Write a Python function word_freq(text: str) -> list that returns the three most frequent words as (word, count) tuples, case-insensitive, words being runs of letters a-z, ties broken alphabetically.',
     [[["the cat and the hat and THE bat"], [["the", 3], ["and", 2], ["bat", 1]]]]),
    ('flatten', 'Write a Python function flatten(x: list) -> list that flattens arbitrarily nested lists of integers into one list, keeping order.',
     [[[[1, [2, [3, [4]], 5], []]], [1, 2, 3, 4, 5]], [[[]], []], [[[[[[]]]]], []]]),
    ('next_weekday', 'Write a Python function next_weekday(date: str, weekday: str) -> str that returns the first date strictly after date ("YYYY-MM-DD") falling on weekday (English name, any case), as "YYYY-MM-DD".',
     [[["2026-12-18", "monday"], "2026-12-21"], [["2026-12-18", "Friday"], "2026-12-25"], [["2024-02-27", "thursday"], "2024-02-29"]]),
    ('valid_ipv4', 'Write a Python function valid_ipv4(s: str) -> bool: four decimal numbers 0-255 separated by dots, no leading zeros except "0" itself, nothing else.',
     [[["192.168.1.1"], True], [["255.255.255.255"], True], [["256.1.1.1"], False], [["01.2.3.4"], False], [["1.2.3"], False], [["1.2.3.4 "], False], [["0.0.0.0"], True]]),
    ('change_ways', 'Write a Python function change_ways(amount: int, coins: list) -> int that returns how many ways the amount can be made from unlimited coins of the given values (order does not matter).',
     [[[5, [1, 2, 5]], 4], [[3, [2]], 0], [[10, [10]], 1], [[100, [1, 5, 10, 25, 50]], 292]]),
]
CODE_SUFFIX = ' Return only the code in one ```python block.'

MATH = [  # (prompt, expected answer string after ANSWER:)
    ('A shirt costs $40. It is discounted 25%, then a 10% tax is added to the discounted price. What is the final price in dollars?', '33'),
    ('How many seconds are there in 3 days, 4 hours and 5 minutes?', '273900'),
    ('What is the remainder when 7^100 is divided by 13?', '9'),
    ('A train leaves at 09:47 and the trip takes 2 hours 38 minutes. At what time does it arrive? Answer as HH:MM.', '12:25'),
    ('How many integers from 1 to 1000 inclusive are divisible by 3 or 5?', '467'),
    ('What is the sum of the digits of 2^20?', '31'),
    ('In how many ways can 5 people sit in a row if two particular people must sit next to each other?', '48'),
    ('A rectangle has a perimeter of 46 cm and a diagonal of 17 cm. What is its area in square cm?', '120'),
    ('What day of the week was 1 January 2000? Answer with the English name.', 'saturday'),
    ('If 3 workers build a wall in 12 days, how many days do 4 workers take at the same rate?', '9'),
    ('What is the least common multiple of 18, 24 and 40?', '360'),
    ('A savings account pays 5% interest compounded yearly. Starting with $2,000, how many dollars are in it after 3 years? Round to the cent.', '2315.25'),
    ('Alice is 3 times as old as Bob. In 12 years she will be twice as old as him. How old is Alice now?', '36'),
    ('How many trailing zeros does 100! (100 factorial) have?', '24'),
    ('Convert 0.375 to a fraction in lowest terms. Answer as a/b.', '3/8'),
]
MATH_SUFFIX = ' Show brief working, then end with a final line "ANSWER: <answer>".'


def math_ok(text, exp):
    tail = text.split('ANSWER')[-1].lower().replace('$', '').replace(',', '').replace('*', '').strip(': \n')
    line = re.sub(r'\s+', ' ', tail.split('\n')[0]).strip()
    return re.match(re.escape(exp.lower()) + r'(\.0+)?(?![0-9/:.])', line) is not None


rows, t0 = [], time.time()
for fn, prompt, cases in CODE:
    text, n, wall, tm = ask(prompt + CODE_SUFFIX)
    rows.append({'kind': 'code', 'task': fn, 'ok': run_code(text, fn, cases), 'tokens': n, 'wall': round(wall, 2), 'tps': tm.get('predicted_per_second'), 'response': text})
for i, (prompt, exp) in enumerate(MATH):
    text, n, wall, tm = ask(prompt + MATH_SUFFIX)
    rows.append({'kind': 'math', 'task': f'm{i+1}', 'ok': math_ok(text, exp), 'expected': exp, 'tokens': n, 'wall': round(wall, 2), 'tps': tm.get('predicted_per_second'), 'response': text})
ok = sum(r['ok'] for r in rows)
fails = [r['task'] for r in rows if not r['ok']]
toks = sum(r['tokens'] for r in rows); secs = sum(r['wall'] for r in rows)
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
json.dump({'label': LABEL, 'model': MODEL, 'score': ok, 'of': len(rows), 'fails': fails, 'rows': rows}, open(os.path.join(HERE, 'results', f'acc-{LABEL}.json'), 'w'), indent=1, ensure_ascii=False)
print(f'{LABEL}: {ok}/{len(rows)} right | fails {fails} | {toks} tokens in {secs:.0f}s wall ({toks/secs:.0f} t/s incl. prompt)')
