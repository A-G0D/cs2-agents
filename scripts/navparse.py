import struct
def parse(path):
    d=open(path,'rb').read(); p=[0]
    def u32():
        v=struct.unpack_from('<I',d,p[0])[0]; p[0]+=4; return v
    def skip(n): p[0]+=n
    def kv3():
        p[0]=(p[0]+7)//8*8
        m=u32(); assert m&0xFFFFFF00==0x4B563300, hex(m); v=m&0xFF
        skip(16); meth=u32(); skip(4); skip(16); skip(4)
        unc,cmp_,nb,nbl=struct.unpack_from('<iiii',d,p[0]); p[0]+=16
        sbc=0
        if v>=4: skip(4); sbc=struct.unpack_from('<i',d,p[0])[0]; p[0]+=4
        if v>=5:
            u1,c1,u2,c2=struct.unpack_from('<iiii',d,p[0]); p[0]+=16; skip(32)
        else: u1,c1,u2,c2=unc,cmp_,0,0
        assert nb==0 and nbl==0
        skip((u1 if meth==0 else c1)+(u2 if meth==0 else c2)+sbc)
    assert u32()==0xFEEDFACE; ver=u32(); u32(); u32()
    if ver>=36: kv3()
    nc=u32(); cs=[struct.unpack_from('<fff',d,p[0]+12*i) for i in range(nc)]; skip(12*nc)
    npoly=u32(); polys=[]
    for _ in range(npoly):
        n=d[p[0]]; p[0]+=1
        polys.append([cs[struct.unpack_from('<I',d,p[0]+4*i)[0]] for i in range(n)]); skip(4*n)
        if ver>=35: skip(4)
    skip(4)
    if ver>=35:
        for _ in range(u32()):
            while d[p[0]]: p[0]+=1
            skip(1+48)
    if ver>=36: kv3()
    na=u32(); areas=[]
    for _ in range(na):
        aid=u32(); skip(8); hull=d[p[0]]; p[0]+=1
        poly=polys[u32()]; skip(4)
        conn=[]
        for _ in poly:
            for _ in range(u32()): conn.append(u32()); skip(4)
        skip(5)
        la=[u32() for _ in range(u32())]; lb=[u32() for _ in range(u32())]
        areas.append(dict(id=aid,poly=poly,conn=conn,la=la,lb=lb,hull=hull))
    return areas, len(d)-p[0], d[p[0]:p[0]+64]
if __name__=='__main__':
    a,rest,tail=parse('data/valve/de_dust2.nav')
    print(len(a),rest,tail[:32].hex(), sum(len(x['conn']) for x in a))
