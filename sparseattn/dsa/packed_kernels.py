"""Exact full-history tiled KL with bounded optional teacher-probability stripes.
Triton streaming reductions use FP32 statistics; all teacher heads/keys/queries.
The backward recomputes or reuses teacher tiles with deterministic reductions.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _teacher_lse(Q,K,L,DS,N,H:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    rows=tl.program_id(0)*M+tl.arange(0,M);head=tl.program_id(1)
    dd=tl.arange(0,D); kk=tl.arange(0,B)
    q=tl.load(Q+head*N*D+rows[:,None]*D+dd[None,:],rows[:,None]<N,0)
    m=tl.full((M,),-float('inf'),tl.float32); z=tl.zeros((M,),tl.float32)
    for start in range(tl.min(tl.load(DS+rows,rows<N,N)),tl.minimum((tl.program_id(0)+1)*M,N),B):
        cols=start+kk
        k=tl.load(K+(head//(H//KV))*N*D+cols[None,:]*D+dd[:,None],cols[None,:]<N,0)
        x=tl.dot(q,k,input_precision='tf32x3')*(D**-.5)
        x=tl.where((cols[None,:]<=rows[:,None])&(cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<N),x,-float('inf'))
        nm=tl.maximum(m,tl.max(x,1));safe=tl.where(nm==-float('inf'),0.,nm)
        z=z*tl.where(m==-float('inf'),0.,tl.exp(m-safe))+tl.sum(tl.exp(x-safe[:,None]),1);m=nm
    tl.store(L+head*N+rows,m+tl.log(z),rows<N)

@tr.jit
def _teacher_tile(TQ,TK,TL,DS,rows,cols,N,H:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    dd=tl.arange(0,D);p=tl.zeros((M,B),tl.float32)
    for head in range(H):
        q=tl.load(TQ+head*N*D+rows[:,None]*D+dd[None,:],rows[:,None]<N,0)
        k=tl.load(TK+(head//(H//KV))*N*D+cols[None,:]*D+dd[:,None],cols[None,:]<N,0)
        lse=tl.load(TL+head*N+rows,rows<N,0)
        x=tl.dot(q,k,input_precision='tf32x3')*(D**-.5)
        p+=tl.exp(x-lse[:,None])
    return tl.where((rows[:,None]<N)&(cols[None,:]<=rows[:,None])&(cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<N),p/H,0.)

@tr.jit
def _teacher_reuse(TQ,TK,TL,DS,rows,cols,N,H:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr,CP,BEGIN,END,CACHED:tl.constexpr):
    if CACHED:
        return tl.load(CP+(rows[:,None]-BEGIN).to(tl.int64)*N+cols[None,:],
                       (rows[:,None]>=BEGIN)&(rows[:,None]<END)&(cols[None,:]<=rows[:,None])&
                       (cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<END),0.)
    else:
        return _teacher_tile(TQ,TK,TL,DS,rows,cols,N,H,KV,D,M,B)

@tr.jit
def _cache_teacher(TQ,TK,TL,DS,P,N,H:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,BEGIN,END):
    rows=BEGIN+tl.program_id(0)*64+tl.arange(0,64)
    cols=tl.program_id(1)*128+tl.arange(0,128)
    # Tiles wholly before this query block's first document or after its
    # causal end are never read. Skipping them matters for short packed docs.
    first=tl.min(tl.load(DS+rows,rows<N,N))
    if (tl.program_id(1)*128 < tl.minimum(BEGIN+(tl.program_id(0)+1)*64,END)) & (tl.program_id(1)*128+128 > first):
        p=_teacher_tile(TQ,TK,TL,DS,rows,cols,N,H,KV,D,64,128)
        tl.store(P+(rows[:,None]-BEGIN).to(tl.int64)*N+cols[None,:],p,
                 (rows[:,None]<END)&(cols[None,:]<END))

@tr.jit
def _score_tile(Q,K,W,rows,cols,N,J:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr,A:tl.constexpr):
    dd=tl.arange(0,D)
    k=tl.load(K+cols[None,:]*D+dd[:,None],cols[None,:]<N,0)
    score=tl.zeros((M,B),tl.float32)
    for j in tl.static_range(J):
        q=tl.load(Q+rows[:,None]*J*D+j*D+dd[None,:],rows[:,None]<N,0)
        w=tl.load(W+rows*J+j,rows<N,0)
        dots=tl.dot(q,k,input_precision='tf32x3')
        score+=tl.where(dots>0,dots,A*dots)*w[:,None]
    return score

@tr.jit
def _forward(TQ,TK,TL,DS,Q,K,W,SL,STATS,N,H:tl.constexpr,KV:tl.constexpr,TD:tl.constexpr,J:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr,A:tl.constexpr,CP=None,BEGIN=0,END=0,CACHED:tl.constexpr=False):
    rows=BEGIN+tl.program_id(0)*M+tl.arange(0,M); kk=tl.arange(0,B)
    m=tl.full((M,),-float('inf'),tl.float32);z=tl.zeros((M,),tl.float32)
    cross=tl.zeros((M,),tl.float32);entropy=tl.zeros((M,),tl.float32);mass=tl.zeros((M,),tl.float32)
    for start in range(tl.min(tl.load(DS+rows,rows<N,N)),tl.minimum(BEGIN+(tl.program_id(0)+1)*M,N),B):
        cols=start+kk
        p=_teacher_reuse(TQ,TK,TL,DS,rows,cols,N,H,KV,TD,M,B,CP,BEGIN,END,CACHED)
        s=_score_tile(Q,K,W,rows,cols,N,J,D,M,B,A)
        cross+=tl.sum(p*s,1);entropy-=tl.sum(p*tl.log(tl.maximum(p,1.e-30)),1);mass+=tl.sum(p,1)
        s=tl.where((cols[None,:]<=rows[:,None])&(cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<N),s,-float('inf'))
        nm=tl.maximum(m,tl.max(s,1));safe=tl.where(nm==-float('inf'),0.,nm)
        z=z*tl.where(m==-float('inf'),0.,tl.exp(m-safe))+tl.sum(tl.exp(s-safe[:,None]),1);m=nm
    lse=m+tl.log(z);ce=mass*lse-cross
    tl.store(SL+rows,lse,rows<N)
    tl.store(STATS+rows,ce-entropy,rows<N);tl.store(STATS+N+rows,ce,rows<N);tl.store(STATS+2*N+rows,entropy,rows<N)
    tl.store(STATS+3*N+rows,mass,rows<N)

@tr.jit
def _backward_query(TQ,TK,TL,DS,Q,K,W,SL,STATS,DQ,DW,N,H:tl.constexpr,KV:tl.constexpr,TD:tl.constexpr,J:tl.constexpr,D:tl.constexpr,DEN,M:tl.constexpr,B:tl.constexpr,A:tl.constexpr,CP=None,BEGIN=0,END=0,CACHED:tl.constexpr=False):
    rows=BEGIN+tl.program_id(0)*M+tl.arange(0,M);kk=tl.arange(0,B);dd=tl.arange(0,D)
    lse=tl.load(SL+rows,rows<N,0);mass=tl.load(STATS+3*N+rows,rows<N,0)
    # Teacher computation is shared across student heads within each CTA.
    # DQ/DW are accumulated in memory to keep register pressure bounded.
    for start in range(tl.min(tl.load(DS+rows,rows<N,N)),tl.minimum(BEGIN+(tl.program_id(0)+1)*M,N),B):
        cols=start+kk
        p=_teacher_reuse(TQ,TK,TL,DS,rows,cols,N,H,KV,TD,M,B,CP,BEGIN,END,CACHED)
        s=_score_tile(Q,K,W,rows,cols,N,J,D,M,B,A)
        valid=(rows[:,None]<N)&(cols[None,:]<=rows[:,None])&(cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<N)
        ds=tl.where(valid,(tl.exp(s-lse[:,None])*mass[:,None]-p)/DEN,0.)
        k=tl.load(K+cols[None,:]*D+dd[:,None],cols[None,:]<N,0)
        for j in tl.static_range(J):
            q=tl.load(Q+rows[:,None]*J*D+j*D+dd[None,:],rows[:,None]<N,0)
            w=tl.load(W+rows*J+j,rows<N,0)
            dots=tl.dot(q,k,input_precision='tf32x3')
            dg=ds*w[:,None]*tl.where(dots>0,1.,A)
            dq=tl.dot(dg,tl.trans(k).to(tl.float32),input_precision='tf32x3')
            dw=tl.sum(ds*tl.where(dots>0,dots,A*dots),1)
            # This CTA exclusively owns its query rows; no atomic needed for Q/W.
            qp=DQ+rows[:,None]*J*D+j*D+dd[None,:];wp=DW+rows*J+j
            oldq=tl.load(qp,rows[:,None]<N,0);oldw=tl.load(wp,rows<N,0)
            tl.store(qp,oldq+dq,rows[:,None]<N);tl.store(wp,oldw+dw,rows<N)



@tr.jit
def _backward_key(TQ,TK,TL,DS,DE,Q,K,W,SL,STATS,DK,N,H:tl.constexpr,KV:tl.constexpr,TD:tl.constexpr,J:tl.constexpr,D:tl.constexpr,DEN,M:tl.constexpr,B:tl.constexpr,A:tl.constexpr,CP=None,BEGIN=0,END=0,CACHED:tl.constexpr=False):
    cols=tl.program_id(0)*B+tl.arange(0,B);rr=tl.arange(0,M);dd=tl.arange(0,D)
    k=tl.load(K+cols[None,:]*D+dd[:,None],cols[None,:]<N,0)
    dk=tl.zeros((B,D),tl.float32)
    limit=tl.max(tl.load(DE+cols,cols<N,0))
    if CACHED:
        limit=tl.minimum(limit,END)
    for start in range(tl.maximum(tl.program_id(0)*B,BEGIN),limit,M):
        rows=start+rr
        lse=tl.load(SL+rows,rows<N,0);mass=tl.load(STATS+3*N+rows,rows<N,0)
        p=_teacher_reuse(TQ,TK,TL,DS,rows,cols,N,H,KV,TD,M,B,CP,BEGIN,END,CACHED)
        s=_score_tile(Q,K,W,rows,cols,N,J,D,M,B,A)
        valid=(rows[:,None]<N)&(cols[None,:]<=rows[:,None])&(cols[None,:]>=tl.load(DS+rows,rows<N,N)[:,None])&(cols[None,:]<N)
        ds=tl.where(valid,(tl.exp(s-lse[:,None])*mass[:,None]-p)/DEN,0.)
        for j in tl.static_range(J):
            q=tl.load(Q+rows[:,None]*J*D+j*D+dd[None,:],rows[:,None]<N,0)
            w=tl.load(W+rows*J+j,rows<N,0)
            dots=tl.dot(q,k,input_precision='tf32x3')
            dg=ds*w[:,None]*tl.where(dots>0,1.,A)
            dk+=tl.dot(tl.trans(dg),q.to(tl.float32),input_precision='tf32x3')
    if CACHED:
        # Stripes execute sequentially on the same stream: deterministic, no atomics.
        dk+=tl.load(DK+cols[:,None]*D+dd[None,:],cols[:,None]<N,0.)
    tl.store(DK+cols[:,None]*D+dd[None,:],dk,cols[:,None]<N)

@tr.jit
def _probability_check(TQ,TK,TL,DS,P,N,H:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    rows=tl.program_id(0)*M+tl.arange(0,M);cols=tl.program_id(1)*B+tl.arange(0,B)
    p=_teacher_tile(TQ,TK,TL,DS,rows,cols,N,H,KV,D,M,B)
    tl.store(P+rows[:,None]*N+cols[None,:],p,(rows[:,None]<N)&(cols[None,:]<N))

def teacher_lse(tq,tk,starts):
    h,n,d=tq.shape;kv=tk.shape[0]
    lse=torch.empty((h,n),device=tq.device,dtype=torch.float32)
    _teacher_lse[(tr.cdiv(n,32),h)](tq,tk,lse,starts,n,h,kv,d,32,64)
    return lse

def teacher_probabilities(tq,tk,starts):
    tq=tq.contiguous();tk=tk.contiguous();h,n,d=tq.shape;kv=tk.shape[0]
    lse=teacher_lse(tq,tk,starts);p=torch.empty((n,n),device=tq.device)
    _probability_check[(tr.cdiv(n,32),tr.cdiv(n,64))](tq,tk,lse,starts,p,n,h,kv,d,32,64)
    return p

def packed_loss(tq,tk,q,k,w,denominator,starts,ends,backward=True,lse=None,negative_slope=0.,teacher_cache_rows=0):
    if teacher_cache_rows < 0 or teacher_cache_rows % 128:
        raise ValueError('teacher_cache_rows must be zero or a positive multiple of 128')
    tq=tq.contiguous();tk=tk.contiguous();h,n,td=tq.shape;kv=tk.shape[0];j,d=q.shape[1:]
    q=q.contiguous();k=k.contiguous();w=w.contiguous()
    if lse is None:lse=teacher_lse(tq,tk,starts)
    lse=lse.contiguous();sl=torch.empty(n,device=q.device);stats=torch.empty((4,n),device=q.device)
    if backward:
        dq=torch.zeros_like(q,dtype=torch.float32);dk=torch.zeros_like(k,dtype=torch.float32);dw=torch.zeros_like(w,dtype=torch.float32)
    if teacher_cache_rows and backward:
        # One layer / one query stripe at a time. FP32 teacher probabilities;
        # at 128K with 2048 rows the scratch is 1 GiB, not a full 64 GiB matrix.
        cache=torch.empty((min(n,teacher_cache_rows),n),device=q.device,dtype=torch.float32)
        for begin in range(0,n,teacher_cache_rows):
            end=min(n,begin+teacher_cache_rows);grid=(tr.cdiv(end-begin,64),)
            _cache_teacher[(tr.cdiv(end-begin,64),tr.cdiv(end,128))](tq,tk,lse,starts,cache,n,h,kv,td,begin,end)
            _forward[grid](tq,tk,lse,starts,q,k,w,sl,stats,n,h,kv,td,j,d,64,128,negative_slope,cache,begin,end,True,num_stages=1)
            _backward_query[grid](tq,tk,lse,starts,q,k,w,sl,stats,dq,dw,n,h,kv,td,j,d,denominator,64,128,negative_slope,cache,begin,end,True,num_stages=1)
            _backward_key[(tr.cdiv(end,128),)](tq,tk,lse,starts,ends,q,k,w,sl,stats,dk,n,h,kv,td,j,d,denominator,64,128,negative_slope,cache,begin,end,True,num_stages=1)
    else:
        grid=(tr.cdiv(n,64),)
        _forward[grid](tq,tk,lse,starts,q,k,w,sl,stats,n,h,kv,td,j,d,64,128,negative_slope)
        if backward:
            _backward_query[grid](tq,tk,lse,starts,q,k,w,sl,stats,dq,dw,n,h,kv,td,j,d,denominator,64,128,negative_slope)
            _backward_key[(tr.cdiv(n,128),)](tq,tk,lse,starts,ends,q,k,w,sl,stats,dk,n,h,kv,td,j,d,denominator,64,128,negative_slope)
    if backward:
        torch.autograd.backward((q,k,w),(dq.to(q.dtype),dk.to(k.dtype),dw.to(w.dtype)))
    return stats[:3].sum(1)
