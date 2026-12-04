# usage: export_tris.py in.vmdl_c out.bin ; format: u32 N, then N*9 float32 (x,y,z per vertex). Meshes + hull fan faces.
import os; _R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root
import sys,struct; sys.path.insert(0,_R + "/scripts")
import kv3
def run(src,dst):
    s=kv3.read_resource(src)['PHYS']['m_parts'][0]['m_rnShape']
    out=bytearray(); nm=nh=0
    for m in s['m_meshes']:
        m=m['m_Mesh']; V=m['m_Vertices']; T=m['m_Triangles']
        nv=len(V)//12; vs=struct.unpack('<%df'%(nv*3),V); ix=struct.unpack('<%dI'%(len(T)//4),T)
        assert max(ix)<nv,"idx"
        for i in ix: out+=struct.pack('<3f',*vs[3*i:3*i+3])
        nm+=len(ix)//3
    for h in (s['m_hulls'] if len(sys.argv)>3 else []):  # 3rd arg: include hull faces (dust2 file has none)
        h=h['m_Hull']; P=h['m_VertexPositions']; E=h['m_Edges']; F=h['m_Faces']
        vs=struct.unpack('<%df'%(len(P)//4),P); nv=len(vs)//3
        for f in F:
            # edge: next,twin,origin,face (u8 each)
            vl=[]; e=f
            while True:
                vl.append(E[4*e+2]); e=E[4*e]
                if e==f or len(vl)>255: break
            for k in range(1,len(vl)-1):
                for i in (vl[0],vl[k],vl[k+1]): out+=struct.pack('<3f',*vs[3*i:3*i+3])
                nh+=1
    n=len(out)//36
    open(dst,'wb').write(struct.pack('<I',n)+out)
    xs=struct.unpack('<%df'%(len(out)//4),out)
    bb=[(round(min(xs[a::3])),round(max(xs[a::3]))) for a in range(3)]
    print(n,nm,nh,bb)
run(sys.argv[1],sys.argv[2])
