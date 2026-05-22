"""
Fix broken \\mathrm{...} patterns in paper source
"""
import re

path = 'paper_output/final_paper_source.md'
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

# Find all \\mathrm{WORD patterns that are missing the closing }
# and fix them by adding } after WORD
words_to_fix = [
    'theory', 'total', 'std', 'constrained', 'service', 'subsidy',
    'effective', 'theoretical', 'daily',
    'Coverage', 'Satisfaction', 'Penalty', 'CAP', 'Metric',
    'emergency', 'new', 'death', 'trans', 'round', 'load', 'price',
    '小型', '中型', '大型',
]

# Escape backslash for regex: need \\\\ to match literal \ in the text
for w in words_to_fix:
    # Pattern: \mathrm{WORD (missing closing })
    # Match \mathrm{WORD followed by a non-} character (space, =, (, ), \, <, ^, _, CJK, etc.)
    # In the text, \mathrm is a literal backslash + 'mathrm'
    pattern = re.compile(
        r'\\mathrm\{' + re.escape(w) + r'(?=[\s=\\\(\)\<\^\_\-一-鿿　-〿＀-￯])',
    )
    replacement = r'\\mathrm{' + w + '}'
    text = pattern.sub(replacement, text)

# Also fix patterns at end of line or before $$
for w in words_to_fix:
    # Before $$ (end of display math)
    pattern = re.compile(r'\\mathrm\{' + re.escape(w) + r'\$\$')
    text = pattern.sub(r'\\mathrm{' + w + r'}\$\$', text)
    # Before $ (end of inline math)
    pattern = re.compile(r'\\mathrm\{' + re.escape(w) + r'\$')
    text = pattern.sub(r'\\mathrm{' + w + r'}\$', text)

# Check remaining broken
remaining = []
for match in re.finditer(r'\\mathrm\{[a-zA-Z一-鿿]+(?=[\s=\(\)\^\_\<\$\-\\])', text):
    remaining.append(match.group())

if remaining:
    print('Remaining broken patterns:')
    for r in sorted(set(remaining)):
        print(f'  {r}')
else:
    print('No broken \\mathrm patterns remaining!')

# Count }}
count = text.count('}}')
print(f'\nRemaining }} count: {count}')
for i, line in enumerate(text.split('\n'), 1):
    if '}}' in line:
        idx = line.find('}}')
        start = max(0, idx - 40)
        end = min(len(line), idx + 40)
        print(f'  Line {i}: ...{line[start:end]}...')

with open(path, 'w', encoding='utf-8') as f:
    f.write(text)
print('\nDone fixing!')
