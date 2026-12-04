import struct,sys
f=open(sys.argv[1],'rb'); sig,ver,tree=struct.unpack('<III',f.read(12))
assert sig==0x55aa1234,hex(sig)
if ver==2: f.read(16)
def s():
    b=b''
    while (c:=f.read(1))!=b'\0': b+=c
    return b.decode('utf8','replace')
out=[]
while (e:=s()):
    while (p:=s()):
        while (n:=s()):
            crc,pre,arch,off,ln,term=struct.unpack('<IHHIIH',f.read(18)); f.read(pre)
            out.append((f"{p}/{n}.{e}",ln,arch,off))
print(ver,len(out))
for o in out:
    if any(k in o[0] for k in sys.argv[2:]): print(o)
