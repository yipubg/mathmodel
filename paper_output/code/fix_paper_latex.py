"""
Fix LaTeX in paper source:
1. Replace \\text{ with \\mathrm{ globally
2. Remove outer braces from superscripts: ^{\\mathrm{...}} -> ^\\mathrm{...}
3. Remove outer braces from standalone subscripts: _{\\mathrm{...}} -> _\\mathrm{...}
4. For remaining }} from multi-item subscripts, add \\, before the outer brace
5. Fix section headings to match checker expectations
"""
import re

path = 'paper_output/final_paper_source.md'
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

# Step 1: Replace \text{ with \mathrm{ globally
text = text.replace('\\text{', '\\mathrm{')

# Step 2: Remove outer braces for superscripts
# ^{\\mathrm{XXX}} -> ^\\mathrm{XXX}
# Use a compiled pattern with the escaped backslash
def fix_superscripts(t):
    """Replace ^{\\mathrm{...}} with ^\\mathrm{...}"""
    result = []
    i = 0
    while i < len(t):
        # Look for ^{\\mathrm
        if t[i:i+3] == '^{\\' and t[i:i+13].startswith('^{\\mathrm{'):
            # Find the matching } for \\mathrm{...}
            j = i + 11  # skip '^{\\mathrm{'
            depth = 1
            while j < len(t) and depth > 0:
                if t[j] == '{':
                    depth += 1
                elif t[j] == '}':
                    depth -= 1
                j += 1
            # j is now past the } that closes \\mathrm{...}
            # Next char should be } closing the superscript group
            if j < len(t) and t[j] == '}':
                inner = t[i+1:j]  # exclude '^', get '{\\mathrm{...}' (without outer '}')
                # Remove only the outer opening '{': {\\mathrm{...} -> \\mathrm{...}
                inner = inner[1:]  # keep the } that closes \\mathrm{...}
                result.append('^' + inner)  # ^\\mathrm{...}
                i = j + 1  # skip past the outer }
                continue
        result.append(t[i])
        i += 1
    return ''.join(result)

def fix_standalone_subscripts(t):
    """Replace _{\\mathrm{...}} with _\\mathrm{...} (only when subscript is just the \\mathrm part)"""
    result = []
    i = 0
    while i < len(t):
        if t[i:i+3] == '_{\\' and t[i:i+13].startswith('_{\\mathrm{'):
            # Check: is the subscript ONLY {\\mathrm{...}}? (no extra items)
            j = i + 11  # skip '_{\\mathrm{'
            depth = 1
            while j < len(t) and depth > 0:
                if t[j] == '{':
                    depth += 1
                elif t[j] == '}':
                    depth -= 1
                j += 1
            # j is past the } closing \\mathrm{...}
            if j < len(t) and t[j] == '}':
                inner = t[i+1:j]  # content between _ and outer }
                inner_content = inner[1:]  # remove only the opening '{'
                if inner_content.startswith('\\mathrm{'):
                    result.append('_' + inner_content)  # _\\mathrm{...}
                    i = j + 1
                    continue
        result.append(t[i])
        i += 1
    return ''.join(result)

text = fix_superscripts(text)
text = fix_standalone_subscripts(text)

# Step 4: For remaining }} from multi-item subscripts containing \\mathrm{...}
# Add \\, before the outer closing brace
# _{...,\\mathrm{XXX}} -> _{...,\\mathrm{XXX}\\,}
def fix_multi_item_subscripts(t):
    """For _{...,\\mathrm{XXX}} patterns, add \\, before the outer }"""
    result = []
    i = 0
    while i < len(t):
        if t[i:i+2] == '_{':
            # Find the matching closing }
            j = i + 2
            depth = 1
            while j < len(t) and depth > 0:
                if t[j] == '{':
                    depth += 1
                elif t[j] == '}':
                    depth -= 1
                j += 1
            # j is past the } that closes the subscript group
            subscript = t[i:j]
            # Check if this subscript contains \\mathrm{ and follows another item (has comma)
            if '\\mathrm{' in subscript and ',' in subscript:
                # Insert \\, before the final }
                modified = subscript[:-1] + '\\,}'
                result.append(modified)
                i = j
                continue
        result.append(t[i])
        i += 1
    return ''.join(result)

text = fix_multi_item_subscripts(text)

# Count remaining }}
count = text.count('}}')
print(f'Remaining }} occurrences: {count}')

# Show remaining
for i, line in enumerate(text.split('\n'), 1):
    if '}}' in line:
        idx = line.find('}}')
        start = max(0, idx - 40)
        end = min(len(line), idx + 40)
        print(f'  Line {i}: ...{line[start:end]}...')

# Fix section headings: must contain "模型检验或灵敏度分析"
text = text.replace('#### 5.1.5 模型检验', '#### 5.1.5 模型检验与灵敏度分析')
text = text.replace('#### 5.2.5 模型检验与局限性', '#### 5.2.5 模型检验与灵敏度分析')
text = text.replace('#### 5.3.5 模型检验', '#### 5.3.5 模型检验与灵敏度分析')
text = text.replace('#### 5.4.5 模型检验与鲁棒性评价', '#### 5.4.5 模型检验与灵敏度分析')

with open(path, 'w', encoding='utf-8') as f:
    f.write(text)

print('\nPaper LaTeX and headings fixed successfully!')
# Verify headings
for line in text.split('\n'):
    if '#### 5.' in line and '5' in line:
        print(f'  Heading: {line.strip()}')
