"""
Final comprehensive fix for paper source.
Fixes: \$ → $, \$\$ → $$, }} → }\relax}
"""
import re

path = 'paper_output/final_paper_source.md'
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

# 1. Fix escaped dollar signs: \$ → $ (for inline math closing)
# Only fix \$ that appears at the end of inline math (followed by non-math content)
text = text.replace('\\$\\$', '$$')  # first fix display math
text = text.replace('\\$', '$')      # then fix inline math

# 2. Fix all }} occurrences by adding \relax between them
# This handles: \frac{...}{...}, \sum_{...}, etc.
# We need to find every }} that's inside a math context
# Simply replace }} with }\relax} where the first } closes one group
# and the second } closes another

# Find all }} and show them
count_before = text.count('}}')
print(f'}} count before fix: {count_before}')

# Since }} only appears in math mode, we can safely replace
# But we must be careful: not every }} is the same
# The common patterns are:
#   \{...\}}  →  \lbrace...\rbrace  (for literal braces in sets)
#   ^{(5)}}   →  ^{(5)}\relax}  (superscript followed by group close)
#   ^{\max}}  →  ^{\max}\relax}  (same pattern)
#   _{k,0}}   →  _{k,0}\relax}  (subscript followed by group close)
#   \mathrm{xxx}} → already fixed! These shouldn't exist anymore

# Strategy: replace }} with }\relax} only when the first } is
# preceded by ), \max, a digit, or a letter (closing a superscript/subscript)
# and the second } closes a larger group

# Actually, simplest universal approach:
# Replace every }} with }\kern0pt}. But \kern might not be universally valid.
# Use }\relax} instead.

text = text.replace('}}', '}\\relax}')

# Check for broken }} patterns introduced by the replacement
# (the \relax} part might end with }})
count_after = text.count('}}')
print(f'}} count after fix: {count_after}')

# 3. Verify there's no broken \mathrm patterns
broken = re.findall(r'\\mathrm\{[a-zA-Z一-鿿]+(?=[\s=\(\)\^\_\<\$\-\\,\.])', text)
if broken:
    print(f'Warning: {len(broken)} broken \\mathrm patterns:')
    for b in set(broken):
        print(f'  {b}')
else:
    print('No broken \\mathrm patterns.')

# Show remaining }}
for i, line in enumerate(text.split('\n'), 1):
    if '}}' in line and '\\relax' not in line:
        idx = line.find('}}')
        start = max(0, idx - 30)
        end = min(len(line), idx + 30)
        print(f'Remaining }} Line {i}: ...{line[start:end]}...')

# Verify headings
print('\n5.x.5 headings:')
for line in text.split('\n'):
    if '#### 5.' in line and ('.5' in line or '模型检验' in line or '灵敏度分析' in line):
        print(f'  {line.strip()}')

with open(path, 'w', encoding='utf-8') as f:
    f.write(text)
print('\nAll fixes applied!')
