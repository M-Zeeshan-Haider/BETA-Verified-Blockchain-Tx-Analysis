"""Derive data/eth_labels.csv from the public Etherscan label set of brianleect/etherscan-labels (MIT license,
snapshot of 2023-10-02, file data/etherscan/combined/combinedAccountLabels.json).

Usage: python make_eth_labels.py PATH/TO/combinedAccountLabels.json
Kinds:  exchange  custodial wallets of centralized exchanges, OTC desks and custodial lenders (hot, cold, deposit
                  and multisig wallets; token, deployer, staking and other contracts of these entities are dropped);
        bridge    cross-chain bridges and rollup gateways (Etherscan category 'bridge');
        mixer     Tornado.Cash and Typhoon.Cash contracts;
        ofac      addresses on the OFAC SDN list (reported, never used by any method).
An address may carry several kinds; the ledger uses the first of exchange, mixer, bridge."""
import csv, json, os, re, sys

EXCHANGES = ['abcc', 'allbit', 'ascendex', 'bgogo', 'binance', 'binance-deposit', 'bitfinex', 'bithumb', 'bitmart',
             'bitmex', 'bitstamp', 'bittrex', 'blockfi', 'changenow', 'cobinhood', 'coinbase', 'coinhako', 'coinlist',
             'coinone', 'coinsquare', 'coss-io', 'crex24', 'crypto-com', 'deribit', 'digifinex', 'ftx', 'gate-io',
             'gemini', 'hitbtc', 'hoo-com', 'hotbit', 'huobi', 'korbit', 'kraken', 'kryptono', 'kucoin', 'latoken',
             'lcx-ag', 'liquid', 'maskex', 'nexo', 'okx', 'paribu', 'poloniex', 'quadrigacx', 'remitano', 'shapeshift',
             'tidex', 'topbtc', 'upbit', 'yunbi', 'zb-com', 'hot-wallet', 'cold-wallet', 'fiat-gateway', 'otc',
             'celsius-network']
NOT_WALLET = re.compile(r'token|deployer|contract|blacklister|commerce|airdrop|distributor|staking|treasury|router|'
                        r'nft|unlock|3x|eth2|peg|swap|mining|pool|charity|binance usd|fox|dao|eurt|euro tether|'
                        r'reserve|partners|team|wbtc merchant|recovery|stablecoin|tether|^$', re.I)
MIXERS = ['tornado-cash', 'typhoon-cash', 'ethereum-mixer']


def main(path, out):
    d = json.load(open(path))
    rows = []
    for a, v in d.items():
        name, labs = v.get('name', '') or '', set(v.get('labels', []))
        kinds = []
        if labs & set(EXCHANGES) and not NOT_WALLET.search(name):
            kinds.append('exchange')
        if labs & set(MIXERS) and name.lower().startswith(('tornado.cash', 'typhoon.cash')):
            kinds.append('mixer')
        if 'bridge' in labs:
            kinds.append('bridge')
        if 'ofac-sanctions-lists' in labs:
            kinds.append('ofac')
        if kinds:
            rows.append((a.lower(), name, ';'.join(kinds), ';'.join(sorted(labs))))
    rows.sort()
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['address', 'name', 'kinds', 'categories'])
        w.writerows(rows)
    return rows


if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = main(sys.argv[1], os.path.join(root, 'data', 'eth_labels.csv'))
    from collections import Counter
    print(len(rows), Counter(k for r in rows for k in r[2].split(';')))
