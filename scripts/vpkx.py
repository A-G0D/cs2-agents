import struct,sys,zlib,os
vpk,want,dst=sys.argv[1],sys.argv[2],sys.argv[3]
f=open(vpk,'rb'); sig,ver,tree=struct.unpack('<III',f.read(12)); hdr=28 if ver==2 else 12
f.read(16 if ver==2 else 0)
def s():
    b=b''
    while (c:=f.read(1))!=b'\0': b+=c
    return b.decode()
while (e:=s()):
    while (p:=s()):
        while (n:=s()):
            crc,pre,arch,off,ln,term=struct.unpack('<IHHIIH',f.read(18)); pb=f.read(pre)
            if f"{p}/{n}.{e}"==want:
                if arch==0x7fff: src=vpk; base=hdr+tree
                else: src=vpk.replace('_dir.vpk',f'_{arch:03d}.vpk'); base=0
                g=open(src,'rb'); g.seek(base+off); data=pb+g.read(ln)
                assert zlib.crc32(data)&0xffffffff==crc,"crc"
                open(dst,'wb').write(data); print("ok",want,len(data)); sys.exit()
print("missing",want)
