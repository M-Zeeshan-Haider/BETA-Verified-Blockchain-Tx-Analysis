#!/bin/sh
# Redraw Fig. 1 (architecture) into ../paper/figures/fig_arch.pdf and .png
cd "$(dirname "$0")"
THEME="$(python3 -c "import json; d = json.load(open('fig_arch_theme.json')); d['out'] = '../paper/figures/fig_arch'; print(json.dumps(d))")" python3 fig_arch.py
