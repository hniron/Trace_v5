#!/usr/bin/env python
"""trace -> payload.bin
- 16B record: type(u8) rw(u8) pad(u16) bytes(u32) addr(u64)
  type: 0=LD/ST, 1=PREFETCH, 2=BARRIER
- regular: type0, rw from opcode, bytes=size, addr=va
- TMA: bytes=nelem*itemsize; split CHUNK; per tile: 先全部 PREFETCH, 再全部 LD
- 每层: 在第一个 MoE 专家 TMA 事件前插入一个 BARRIER
- 两通道按 grid_launch_id 归并(近似)；Header 4KB
"""
import argparse, json, re, struct, os
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/workstation1/nvbit_trace_v5')
    ap.add_argument('--token', type=int, default=3)
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--out', default='/home/workstation1/nvbit_trace_v5/payload/payload.bin')
    a=ap.parse_args(); D=a.dir; TK=a.token; CHUNK=a.chunk
    REG=os.path.join(D,'v5_trace.51233.bin'); TMA=os.path.join(D,'v5_trace.51233.tma.bin'); META=os.path.join(D,'v5_trace.51233.meta')
    # meta
    opname={}; kmap={}
    for line in open(META):
        if line.startswith('OPCODE '):
            _,i,nm=line.split(' ',2); opname[int(i)]=nm.strip()
        elif line.startswith('KERNEL '):
            p=line.split(' ',2); kmap[int(p[1])]=p[2].strip()
    # allocator intervals with cat/itemsize
    amap=json.load(open(os.path.join(D,'allocator_map.json'))); W=amap['weights']; kvr=amap['kv']['kv_ranges']
    ymin=min([w[1] for w in W]+[k[0] for k in kvr])
    def wcat(n):
        n=n.lower()
        if 'embed_tokens' in n: return 'embed'
        if '.experts.' in n: return 'moe'
        if 'shared_expert' in n: return 'shared'
        if 'self_attn' in n or 'linear_attn' in n: return 'attn'
        if 'lm_head' in n: return 'lmhead'
        return 'weight'
    def isz(dt):
        s=str(dt)
        if 'uint8' in s or 'int8' in s or 'float8' in s: return 1
        if 'bfloat16' in s or 'float16' in s or 'half' in s: return 2
        if 'float32' in s or 'float' in s: return 4
        return 1
    ws=[];we=[];wc=[];wi=[]
    for nm,p,nb,sh,dt in W: ws.append(p);we.append(p+nb);wc.append(wcat(nm));wi.append(isz(dt))
    ws=np.array(ws,np.int64);we=np.array(we,np.int64);wc=np.array(wc,object);wi=np.array(wi,np.int64)
    o=np.argsort(ws);ws=ws[o];we=we[o];wc=wc[o];wi=wi[o]
    ks=np.array([s for s,e in kvr],np.int64);ke=np.array([e for s,e in kvr],np.int64);ko=np.argsort(ks);ks=ks[ko];ke=ke[ko]
    def lookup(addr):
        j=np.searchsorted(ws,addr,'right')-1;jc=np.clip(j,0,len(ws)-1)
        inw=(j>=0)&(addr<we[jc])&(addr>=ws[jc])
        cat=np.where(inw,wc[jc],'act'); it=np.where(inw,wi[jc],2)
        j2=np.searchsorted(ks,addr,'right')-1;jc2=np.clip(j2,0,len(ks)-1)
        ink=(j2>=0)&(addr<ke[jc2])&(addr>=ks[jc2])&(~inw)
        cat=np.where(ink,'kv',cat); it=np.where(ink,1,it)
        return cat,it
    # ---------- regular: 收集 token TK ----------
    dt=np.dtype([('grid','<u8'),('cta','<u4'),('warp','<u2'),('opcode','<u2'),('addr','<u8'),('size','<u4'),('layer','<u4')])
    n=os.path.getsize(REG)//32; mm=np.memmap(REG,dtype=dt,mode='r'); CH=20_000_000
    tok=0; last=-1; parts=[]
    wset={i for i,nm in opname.items() if nm.startswith('STG') or nm.startswith('RED') or 'ATOM' in nm}
    for s in range(0,n,CH):
        c=mm[s:s+CH]; lay=c['layer'].astype(np.int32)
        prev=np.empty_like(lay);prev[0]=last;prev[1:]=lay[:-1]
        tk_ids=tok+np.cumsum((lay==100)&(prev==200)); tok=int(tk_ids[-1]); last=int(lay[-1])
        m=(tk_ids==TK)
        if m.any():
            sub=c[m]; op=sub['opcode'].astype(np.int64)
            rw=np.isin(op,np.array(sorted(wset),np.int64)).astype(np.uint8)
            parts.append(np.stack([sub['grid'].astype(np.int64), sub['layer'].astype(np.int64).astype(np.int64), sub['addr'].astype(np.int64), sub['size'].astype(np.int64), rw.astype(np.int64)],1))
        if tok>TK: break
    R=np.concatenate(parts) if parts else np.zeros((0,5),np.int64)
    print('regular records(token %d)=%d'%(TK,len(R)),flush=True)
    # 按 grid 稳定排序(通常已单调，保险)
    if len(R)>1 and not np.all(R[1:,0]>=R[:-1,0]):
        idx=np.argsort(R[:,0],kind='stable'); R=R[idx]
    rg=R[:,0]; rl=R[:,1]; ra=R[:,2]; rs=R[:,3]; rw=R[:,4]
    # ---------- TMA: 收集 token TK ----------
    td=np.dtype([('grid','<u8'),('layer','<u4'),('is_write','<u1'),('pad','<u1',(3,)),('start','<u8'),('span','<u8'),('nelem','<u8')])
    t=np.fromfile(TMA,dtype=td)
    tlay=t['layer'].astype(np.int64)
    wrap=np.where(tlay[1:]-tlay[:-1]<-40)[0]+1
    tk=np.searchsorted(wrap,np.arange(len(t)),side='right')
    mt=(tk==TK)
    tg=t['grid'][mt].astype(np.int64); tl=t['layer'][mt].astype(np.int64)
    ts=t['start'][mt].astype(np.int64); tn=t['nelem'][mt].astype(np.int64); tw=t['is_write'][mt].astype(np.uint8)
    tcat,tit=lookup(ts)
    tbytes=np.maximum(1,(tn*tit)).astype(np.int64)
    tt=t['span'][mt].astype(np.int64)
    print('TMA records(token %d)=%d, tile_bytes(sum)=%.3f GB'%(TK,len(tg),tbytes.sum()/1e9),flush=True)
    order=np.argsort(tg,kind='stable'); tg=tg[order];tl=tl[order];ts=ts[order];tn=tn[order];tw=tw[order];tcat=tcat[order];tit=tit[order];tbytes=tbytes[order]
    # ---------- writer ----------
    PD=np.dtype([('type','u1'),('rw','u1'),('pad','<u2'),('bytes','<u4'),('addr','<u8')])
    f=open(a.out,'wb'); f.write(b'\x00'*4096)  # reserve header
    BUF=2_000_000; buf=np.empty(BUF,dtype=PD); pos=0; nrec=0; amin=(1<<63)-1; amax=0
    def flush():
        nonlocal pos
        if pos: buf[:pos].tofile(f); pos=0
    def add_arr(rec):
        nonlocal pos,nrec,amin,amax
        L=len(rec)
        if L==0: return
        nonlocal_ok=True
        mm_=rec['type']!=2
        if mm_.any():
            aa=rec['addr'][mm_]; amin=min(amin,int(aa.min())); amax=max(amax,int(aa.max()))
        nrec+=L
        if L>BUF: flush(); rec.tofile(f); return
        if pos+L>BUF: flush()
        buf[pos:pos+L]=rec; pos+=L
    def add1(tp,rwv,by,ad):
        nonlocal pos,nrec,amin,amax
        if pos+1>BUF: flush()
        buf[pos]=(tp,rwv,0,by,ad); pos+=1; nrec+=1
        if tp!=2:
            amin=min(amin,ad); amax=max(amax,ad)
    # ---------- merge by grid ----------
    i=0; j=0; NR=len(rg); NT=len(tg); barred=set(); nbar=0; npf=0; nld=0; nreg=0
    while i<NR or j<NT:
        g=min(rg[i] if i<NR else (1<<63), tg[j] if j<NT else (1<<63))
        # regular group with grid==g
        if i<NR and rg[i]==g:
            k=i
            while k<NR and rg[k]==g: k+=1
            rec=np.empty(k-i,dtype=PD); rec['type']=0; rec['rw']=rw[i:k].astype(np.uint8); rec['pad']=0; rec['bytes']=rs[i:k].astype(np.uint32); rec['addr']=ra[i:k].astype(np.uint64)
            add_arr(rec); nreg+=k-i; i=k
        # TMA group with grid==g
        if j<NT and tg[j]==g:
            k=j
            while k<NT and tg[k]==g:
                L=int(tl[k]); cat=tcat[k]; wr=int(tw[k]); st=int(ts[k]); by=int(tbytes[k])
                # barrier before first moe TMA of each layer
                if (cat=='moe') and (L not in barred):
                    add1(2,0,0,0); barred.add(L); nbar+=1
                if wr:
                    for off in range(0,by,CHUNK):
                        ln=min(CHUNK,by-off); add1(0,1,ln,st+off); nld+=1
                else:
                    for off in range(0,by,CHUNK):
                        ln=min(CHUNK,by-off); add1(1,0,ln,st+off); npf+=1
                    for off in range(0,by,CHUNK):
                        ln=min(CHUNK,by-off); add1(0,0,ln,st+off); nld+=1
                k+=1
            j=k
    flush(); f.flush()
    # header
    flags=(1<<1)|(1<<2)  # little endian | tma expanded
    hdr=bytearray(4096)
    struct.pack_into('<IHH',hdr,0x00,0x50594C44,1,16)
    struct.pack_into('<Q',hdr,0x08,nrec)
    struct.pack_into('<Q',hdr,0x10,0)        # addr_base
    struct.pack_into('<Q',hdr,0x18,amin)
    struct.pack_into('<Q',hdr,0x20,amax)
    struct.pack_into('<I',hdr,0x28,TK)
    struct.pack_into('<I',hdr,0x2C,flags)
    struct.pack_into('<I',hdr,0x30,CHUNK)
    struct.pack_into('<I',hdr,0x34,1)
    struct.pack_into('<Q',hdr,0x38,0)
    f.seek(0); f.write(hdr); f.close()
    sz=os.path.getsize(a.out)
    print('=== payload 完成 ===')
    print('records=%d (reg=%d, prefetch=%d, ld/st_from_tma=%d, barrier=%d)'%(nrec,nreg,npf,nld,nbar))
    print('file bytes=%d (%.3f GB), header=4096, records*16=%d'%(sz,sz/1e9,nrec*16))
    print('addr_min=0x%x addr_max=0x%x chunk=%d token=%d'%(amin,amax,CHUNK,TK))
    print('saved:',a.out)

if __name__=='__main__': main()
