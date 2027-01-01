"""Derive data/eth_labels_2026.csv (service wallets for the windows of R8) and data/thief_labels.csv (R8's labels) from public label sets.
Usage: python make_eth_labels_2026.py combinedAccountLabels.json accounts.csv
  combinedAccountLabels.json   brianleect/etherscan-labels (MIT), snapshot of 2 Oct 2023
  accounts.csv                 dawsbot/eth-labels (MIT), branch v1, commit d9b21ae: data/csv/accounts.csv
Service wallets: eth_labels.csv plus the addresses that the newer snapshot puts into the same Etherscan categories, by the same rules.
Thief labels are kept apart, and no tracer reads them."""
import csv, json, os, re, sys
from make_eth_labels import EXCHANGES, MIXERS, NOT_WALLET
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
MORE = ['bitget', 'bybit', 'mexc', 'cex-io']                      # exchanges that only the newer snapshot has
THIEF = re.compile(r'^(.*(?:Exploiter|Hacker))[\s:#]*(\d*)$')


def main(old, new):
    rows = {r['address']: r for r in csv.DictReader(open(f'{D}/eth_labels.csv', encoding='utf-8'))}
    thief = {}
    def add_thief(a, name, src):
        m = THIEF.match((name or '').strip())
        if m:
            thief.setdefault(a.lower(), (m[1].strip().replace('ByBit', 'Bybit'), name.strip(), src))
    for a, v in json.load(open(old, encoding='utf-8')).items():
        add_thief(a, v.get('name'), '2023')
    for r in csv.DictReader(open(new, encoding='utf-8')):
        if r['chainId'] != '1':
            continue
        a, n, l = r['address'].lower(), (r['nameTag'] or '').strip(), r['label']
        add_thief(a, n, '2026')
        n = '' if n == 'null' else n
        kind = ('exchange' if l in EXCHANGES + MORE and not NOT_WALLET.search(n) else
                'mixer' if l in MIXERS + ['mixer'] and n.lower().startswith(('tornado.cash', 'typhoon.cash')) else 'bridge' if l == 'bridge' else None)
        if kind and a not in rows and a not in thief:
            rows[a] = dict(address=a, name=n, kinds=kind, categories=l)
    with open(f'{D}/eth_labels_2026.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['address', 'name', 'kinds', 'categories']); w.writeheader(); w.writerows(rows[a] for a in sorted(rows) if a not in thief)
    with open(f'{D}/thief_labels.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['address', 'theft', 'name', 'snapshot']); w.writerows([a, *thief[a]] for a in sorted(thief, key=lambda a: (thief[a][0], a)))
    return rows, thief


if __name__ == '__main__':
    from collections import Counter
    rows, thief = main(*sys.argv[1:3])
    print(len(rows), Counter(r['kinds'] for r in rows.values())); print(Counter(t[0] for t in thief.values()).most_common(25))
