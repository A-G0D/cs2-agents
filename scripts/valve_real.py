"""Emit data/derived/{weapons_real.csv,economy_real.txt,sim_vs_real.txt} from local Valve files."""
import sys, csv, os
sys.path.insert(0, os.path.dirname(__file__)); import valve_kv
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; D = R + 'data/derived/'
ig = valve_kv.parse(open(R+'data/valve/items_game.txt', errors='replace').read())['items_game']
pf = ig['prefabs']
def res(n, seen=()):
    p = pf.get(n, {}); out = {}
    for b in p.get('prefab', '').split():
        if b not in seen: out.update(res(b, seen+(b,)))
    a = dict(out.get('attributes', {})); a.update(p.get('attributes', {}))
    out.update({k: v for k, v in p.items() if k != 'attributes'}); out['attributes'] = a; return out
WANT = "ak47 m4a1 m4a1_silencer awp deagle glock usp_silencer p250 famas galil mp9 mac10 ssg08 tec9 fiveseven p90".split()
ATTR = ["damage","armor ratio","range modifier","cycletime","max player speed","spread","inaccuracy stand","recoil magnitude","headshot multiplier","penetration","primary clip size","kill award","in game price"]
rows = []
for it in ig['items'].values():
    n = it.get('name', '')
    if n.startswith('weapon_') and n[7:] in WANT:
        a = res(it.get('prefab', ''))['attributes']; a.update(it.get('attributes', {}))
        rows.append([n[7:]] + [a.get(k, '') for k in ATTR])
with open(D+'weapons_real.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['weapon'] + ATTR); w.writerows(rows)
eq = {it['name']: res(it.get('prefab', ''))['attributes'].get('in game price', it.get('attributes', {}).get('in game price', ''))
      for it in ig['items'].values() if it.get('name', '').startswith('item_')}
eq = {k: v for k, v in eq.items() if v}
open(D+'economy_real.txt', 'w').write(
 "# From Valve files. gamemodes.txt competitive UI: cash $800, 2 min rounds, buy 45 s, 30 rounds to win(max).\n"
 "# NOT FOUND in install: mp_startmoney/mp_roundtime_defuse/mp_c4timer/mp_freezetime/mp_maxmoney convars, loss-bonus ladder, kill awards, per-weapon stats (CS2 keeps them in compiled vdata).\n"
 "start_cash 800\nround_time_s 120\nbuy_time_s 45\n" + "".join(f"price_{k} {v}\n" for k, v in eq.items()))
print(len(rows), eq)
