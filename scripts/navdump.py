import sys,os,glob,collections; sys.path.insert(0,'scripts')
import navparse, random
areas,_,_=navparse.parse('data/valve/de_dust2.nav')
def inside(poly,x,y):
    c=False; n=len(poly)
    for i in range(n):
        x1,y1,_=poly[i]; x2,y2,_=poly[(i+1)%n]
        if (y1>y)!=(y2>y) and x<(x2-x1)*(y-y1)/(y2-y1)+x1: c=not c
    return c
# grid index
G=128; grid=collections.defaultdict(list)
bb=[]
for i,a in enumerate(areas):
    xs=[p[0] for p in a['poly']];ys=[p[1] for p in a['poly']];zs=[p[2] for p in a['poly']]
    bb.append((min(xs),max(xs),min(ys),max(ys),min(zs),max(zs)))
    for gx in range(int(min(xs)//G),int(max(xs)//G)+1):
        for gy in range(int(min(ys)//G),int(max(ys)//G)+1): grid[gx,gy].append(i)
def find(x,y,z):
    best=None;bd=1e9
    for i in grid.get((int(x//G),int(y//G)),()):
        b=bb[i]
        if b[0]<=x<=b[1] and b[2]<=y<=b[3] and b[4]-80<=z<=b[5]+80 and inside(areas[i]['poly'],x,y):
            d=abs(z-(b[4]+b[5])/2)
            if d<bd: bd=d;best=i
    return best
if __name__=='__main__':
    import duckdb
    ms=sorted(glob.glob('data/cs1k/de_dust2/*'))[:16]
    c=duckdb.connect(); c.execute("set threads=2; set memory_limit='1GB'")
    q=lambda m:c.execute(f"select pos_x,pos_y,pos_z,last_place_name,team_num,round_idx,tick from '{m}/states.parquet' where player_alive and last_place_name is not null and last_place_name<>''").fetchall()
    test=q(ms[0]); random.seed(1); samp=random.sample(test,min(5000,len(test)))
    with open('sim/stubs/navpos_dust2.txt','w') as f:
        for r in samp: f.write(f"{r[0]:.2f} {r[1]:.2f} {r[2]:.2f} {r[3]}\n")
    # spawns: first tick of each round per team, from all 16 matches
    sp={2:[],3:[]}
    for m in ms[:6]:
        rows=c.execute(f"select team_num,pos_x,pos_y,pos_z,tick,round_idx from '{m}/states.parquet' where player_alive and team_num in (2,3) qualify tick=min(tick) over (partition by round_idx)").fetchall()
        for t,x,y,z,_,_ in rows: sp[t].append((x,y,z))
    with open('sim/stubs/navspawn_dust2.txt','w') as f:
        for t,n in((2,'T'),(3,'CT')):
            v=sp[t]; med=[sorted(p[k] for p in v)[len(v)//2] for k in range(3)]
            f.write(f"{n} {med[0]:.1f} {med[1]:.1f} {med[2]:.1f}\n")
    # learned place per area from training matches (excluding test match)
    cnt=collections.defaultdict(collections.Counter)
    for m in ms[1:]:
        for x,y,z,pl,*_ in q(m)[::5]:
            i=find(x,y,z)
            if i is not None: cnt[areas[i]['id']][pl]+=1
    with open('sim/stubs/navplace_dust2.txt','w') as f:
        for k,v in cnt.items(): f.write(f"{k} {v.most_common(1)[0][0]}\n")
    ins=[find(*r[:3]) for r in samp]; n_in=sum(i is not None for i in ins)
    lab={k:v.most_common(1)[0][0] for k,v in cnt.items()}
    mt=sum(1 for r,i in zip(samp,ins) if i is not None and lab.get(areas[i]['id'])==r[3])
    print('sampled',len(samp),'inside',n_in,'place_match',mt,'labeled_areas',len(lab))
