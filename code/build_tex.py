"""Build main.tex and supplement.tex from main_src.tex and supplement_src.tex.
1. Generated tables are inlined (\\input inside a tabular breaks booktabs rules).
2. The paper and the supplement refer to each other by number: \\ref and \\eqref in the supplement to a label of the
   paper, and \\supp{label} in the paper to a label of the supplement, become the printed number.  So each file compiles
   on its own, and the numbers cannot go out of date.
3. Result macros (\\RTRGLrec, ...) are replaced by their values in both files, so main.tex reads as plain text in any editor and language checker.
For drafts (--draft), any \\R... or \\Eth... macro used in the text but not yet generated is defined as '??'."""
import re, sys, os
P = os.environ.get('BETA_PAPER', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper'))
THEOREMS = ('theorem', 'proposition', 'corollary', 'definition')


def read(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def inline(s):
    return re.sub(r'\\input\{tables/(tab_[a-z_]+)\}',
                  lambda m: read(f'{P}/tables/{m.group(1)}.tex').rstrip('\n') if os.path.exists(f'{P}/tables/{m.group(1)}.tex')
                  else r'\multicolumn{3}{l}{(pending)} \\', s)


def roman(n):
    out = ''
    for v, r in ((50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')):
        out += r * (n // v)
        n %= v
    return out


def numbers(s):
    """Printed number of every label, counted as LaTeX counts: Roman sections and tables in the journal style, Arabic ones
    in the compsoc style, prefix S and Arabic numbers in the supplement."""
    s = re.sub(r'(?<!\\)%.*', '', s)
    head, body = s.split(r'\begin{document}', 1)
    pre = 'S' if r'\renewcommand{\thesection}{S' in head else ''
    compsoc = re.search(r'\\documentclass\[[^\]]*compsoc', head) is not None
    big = str if (compsoc or pre) else roman
    count, cur, stack, out = {}, '', [], {}

    def step(name, reset=()):
        count[name] = count.get(name, 0) + 1
        for r in reset:
            count[r] = 0
        return count[name]

    def section():
        return pre + big(count.get('section', 0))

    for m in re.finditer(r'\\(section|subsection|subsubsection)(\*?)\{|\\(begin|end)\{([a-z]+)\*?\}|\\(caption)\{|\\label\{([^}]*)\}'
                         r'|(\\\\)|\\(nonumber|notag)\b', body):
        head_, star, be, env, cap, lab, row, skip = m.groups()
        if head_ and not star:
            if head_ == 'section':
                step('section', ('subsection', 'subsubsection'))
                cur = section()
            elif head_ == 'subsection':
                n = step('subsection', ('subsubsection',))
                cur = f'{section()}.{n}' if compsoc else f'{section()}-{chr(64 + n)}'
            else:
                n, u = step('subsubsection'), count['subsection']
                cur = f'{section()}.{u}.{n}' if compsoc else f'{section()}-{chr(64 + u)}{n}'
        elif be == 'begin':
            stack.append((env, cur))
            if env in THEOREMS:
                cur = str(step(env))
            elif env in ('equation', 'align'):
                cur = pre + str(step('equation'))
        elif be == 'end' and stack:
            cur = stack.pop()[1]
        elif cap and stack:
            env = next((e for e, _ in reversed(stack) if e in ('figure', 'table', 'algorithm')), None)
            if env:
                n = step(env)
                cur = (pre if 'thealgocf' in head else '') + str(n) if env == 'algorithm' else pre + (big(n) if env == 'table' else str(n))
        elif row and stack and stack[-1][0] == 'align':
            cur = pre + str(step('equation'))
        elif skip:
            count['equation'] -= 1
        elif lab:
            out[lab] = cur
    return out


values = {}
for f in ('macros', 'macros_llm', 'macros_vr', 'macros_agent', 'macros_labels'):
    if os.path.exists(f'{P}/tables/{f}.tex'):
        values |= dict(re.findall(r'^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$', read(f'{P}/tables/{f}.tex'), re.M))


def expand(s):
    """Write the value of every result macro into the text, as TeX would: spaces after a macro without {} are dropped."""
    for _ in range(3):
        s = re.sub(r'\\([A-Za-z]+)(\{\}|[ \t]*)', lambda m: values[m[1]] if m[1] in values else m[0], s)
    left = set(re.findall(r'\\([A-Za-z]+)', s)) & set(values)
    assert not left, left
    return s if 'tables/llm_prompt' in s else re.sub(r'\\input\{tables/macros\w*\}\n', '', s)


have = set()
for f in ('macros', 'macros_llm', 'llm_prompt'):
    if os.path.exists(f'{P}/tables/{f}.tex'):
        have |= set(re.findall(r'\\newcommand\{\\((?:R|Eth)[A-Za-z]+)\}', read(f'{P}/tables/{f}.tex')))
text = {k: inline(read(f'{P}/{k}_src.tex')) for k in ('main', 'supplement') if os.path.exists(f'{P}/{k}_src.tex')}
prompt = read(f'{P}/tables/llm_prompt.tex') if os.path.exists(f'{P}/tables/llm_prompt.tex') else ''
num = {k: numbers(s.replace(r'\input{tables/llm_prompt}', prompt)) for k, s in text.items()}
missing_all, bad = set(), []
for doc, s in text.items():
    other = num.get('supplement' if doc == 'main' else 'main', {})
    if doc == 'supplement':                     # the supplement has no bibliography: methods are cited in the paper
        s = re.sub(r'~?\\cite\{[^}]*\}', '', s)
        s = re.sub(r'\\(eq)?ref\{([^}]*)\}', lambda m: m.group(0) if m.group(2) in num[doc] or m.group(2) not in other
                   else f'({other[m.group(2)]})' if m.group(1) else other[m.group(2)], s)
    else:
        s = re.sub(r'\\supp\{([^}]*)\}', lambda m: other.get(m.group(1)) or bad.append(m.group(1)) or '??', s)
    bad += [r for r in re.findall(r'\\(?:eq)?ref\{([^}]*)\}', re.sub(r'(?<!\\)%.*', '', s)) if r not in num[doc]]
    used = set(re.findall(r'\\((?:R|Eth)[A-Za-z]+)', s)) - {'Return', 'Rightarrow'}
    missing = sorted(used - have)
    if '--draft' in sys.argv:
        s = s.replace(r'\input{tables/macros}', r'\input{tables/macros}' + '\n' + r'\input{tables/missing}', 1)
        missing_all |= set(missing)
    elif missing:
        print(f'{doc}_src.tex: {len(missing)} undefined result macros, e.g.', missing[:10])
    if '--draft' not in sys.argv:
        s = expand(s)
    with open(f'{P}/{doc}.tex', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(s)
if '--draft' in sys.argv:
    with open(f'{P}/tables/missing.tex', 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(''.join(f'\\providecommand{{\\{m}}}{{??}}\n' for m in sorted(missing_all)))
    print('missing macros:', len(missing_all), sorted(missing_all)[:40])
if bad:
    sys.exit(f'references without a label: {sorted(set(bad))}')
