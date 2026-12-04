# usage: map_meta.py mapname ; one map: tris.bin, nav stats, meta.txt, appends a line to maps_result.txt data (printed)
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import sys,os,subprocess,struct,collections; sys.path.insert(0,_R + "/scripts")
import kv3,navparse
m=sys.argv[1]; R=_R + "/"; V=R+'data/valve/'; T='/tmp/cs2ents/'
G=os.path.expanduser("~/Library/Application Support/Steam/steamapps/common/Counter-Strike Global Offensive/game/csgo/maps/%s.vpk"%m)
def x(entry,dst): subprocess.run(['python3','-I',R+'scripts/vpkx.py',G,entry,dst],check=True,stdout=subprocess.DEVNULL)
os.makedirs(T,exist_ok=True)
phys=V+m+'_world_physics.vmdl_c'
x('maps/%s/world_physics.vmdl_c'%m,phys)
out=subprocess.run(['python3','-I',R+'scripts/export_tris.py',phys,V+m+'_tris.bin'],check=True,capture_output=True,text=True).stdout.split(None,1)
os.remove(phys); ntri=out[0]; bb=out[1].strip().split(' ',3)[-1] if False else out[1].split(']',1)[0].split(' ',2)[-1]+']'
# nav
areas,_,_=navparse.parse(V+m+'.nav'); n=len(areas); idx={a['id']:i for i,a in enumerate(areas)}; par=list(range(n))
def f(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for i,a in enumerate(areas):
    for c in a['conn']:
        if c in idx: par[f(i)]=f(idx[c])
big=max(collections.Counter(f(i) for i in range(n)).values())*100.0/n
# entities
ls=subprocess.run(['python3','-I',R+'scripts/vpkls.py',G,'.vents_c'],capture_output=True,text=True).stdout.splitlines()[1:]
ents=[]
for l in ls:
    e=eval(l)[0]; x(e,T+'e.vents_c'); ents+=kv3.read_resource(T+'e.vents_c')['DATA']['m_entityKeyValues']
def vec(s): return [float(t) for t in s.split()] if isinstance(s,str) else list(s)
sp=[];sites=[]
for e in ents:
    v=e['keyValues3Data'].get('values',{}); c=v.get('classname')
    if c in('info_player_terrorist','info_player_counterterrorist'): sp.append(('T' if c.endswith('terrorist') and 'counter' not in c else 'CT',vec(v['origin'])))
    if c=='func_bomb_target':
        o=vec(v['origin']); lo=hi=None
        try:
            mm=v['model'].replace('.vmdl','.vmdl_c'); x(mm,T+'s.vmdl_c')
            s=kv3.read_resource(T+'s.vmdl_c')['PHYS']['m_parts'][0]['m_rnShape']; B=[]
            for h in s['m_hulls']: B.append((h['m_Hull']['m_Bounds']['m_vMinBounds'],h['m_Hull']['m_Bounds']['m_vMaxBounds']))
            for q in s['m_meshes']: B.append((q['m_Mesh']['m_vMin'],q['m_Mesh']['m_vMax']))
            lo=[o[i]+min(b[0][i] for b in B) for i in range(3)]; hi=[o[i]+max(b[1][i] for b in B) for i in range(3)]
        except Exception as ex: print('sitebox fail',ex)
        sites.append(('AB'[int(float(v.get('bomb_site_designation','0')))] if str(v.get('bomb_site_designation','0')) in('0','1') else '?',o,lo,hi))
with open(V+m+'_meta.txt','w') as w:
    for t,p in sp: w.write('spawn %s %.1f %.1f %.1f\n'%(t,*p))
    for s,o,lo,hi in sites: w.write('site %s %s\n'%(s,' '.join('%.1f'%q for q in (lo+hi if lo else o+o))))
print('%s areas=%d big=%.1f%% tris=%s bbox=%s spawns=%s(T%d/CT%d) sites=%s'%(m,n,big,ntri,bb,'y' if sp else 'n',sum(1 for t,_ in sp if t=='T'),sum(1 for t,_ in sp if t=='CT'),'y' if sites else 'n'),file=sys.stdout)
