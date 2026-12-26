"""Issuance and settlement in one array. Inputs at receipt: only the random tag and score."""
import numpy as np
from credit import bit,size,paths


def layout(model,n):
    d,m,t,p,gamma,hot=model
    spec=[]
    for l in range(len(hot)):
        w=min(size(l,m),4*t*t)
        scale=len(hot)*w/(2*gamma)
        assert scale==int(scale) and n*(1+2*int(scale))<2**31
        spec.append((w,int(scale)))
    return spec


def start(x,q,before,tag,model):
    """Vectorized sum of per-task writes. The histogram is a simulation accelerator."""
    d,m,t,p,gamma,hot=model
    mask,level,row,r=tag
    mem=[]
    for l,(w,scale) in enumerate(layout(model,len(x))):
        z,s=paths(x,q,l,d,m)
        H=bit(l,np.arange(w)[:,None],np.arange(size(l,m))[None,:],m,t,p,hot[l])
        direct=np.bincount(z,weights=s*before,minlength=size(l,m)).astype(np.int64)
        value=H@direct
        i=np.flatnonzero(mask & (level==l))
        correction=H[row[i]%w,z[i]]*before[i]
        if l:
            correction*=s[i]
        np.add.at(value,row[i]%w,-scale*correction)
        assert np.max(np.abs(value))<2**31
        mem.append(value.astype(np.int32))
    return mem


def finish(mem,tag,reward,model,n):
    mask,level,row,r=tag
    for l,(w,scale) in enumerate(layout(model,n)):
        i=np.flatnonzero(mask & (level==l))
        np.add.at(mem[l],row[i]%w,scale*r[i]*(2*reward[i].astype(np.int64)-1))


def recover(mem,model,n):
    d,m,t,p,gamma,hot=model
    out=[]
    for l,(w,scale) in enumerate(layout(model,n)):
        H=bit(l,np.arange(w)[:,None],np.arange(size(l,m))[None,:],m,t,p,hot[l])
        out.append(((mem[l]@H)/(w*n)).reshape(-1,m))
    return out


def scalar_start(mem,x,q,c,tag,model,spec):
    # A storage-bounded realization. Scalar tags refer to the same experiment.
    d,m,t,p,gamma,hot=model
    mask,level,row,r=tag
    for l,(w,scale) in enumerate(spec):
        z,s=paths(x,q,l,d,m)
        for j in range(w):
            delta=int(bit(l,j,z,m,t,p,hot[l]))*s*c
            mem[l][j]+=delta*(1-scale*int(mask and level==l and j==row%w))


def scalar_finish(mem,tag,y,spec):
    mask,l,row,r=tag
    if mask:
        w,scale=spec[l]
        mem[l][row%w]+=int(scale*r*(2*y-1))


def scalar_reader(mem,model,n):
    d,m,t,p,gamma,hot=model
    def read(l,j):
        v=mem[l]
        return np.array([sum(int(value)*int(bit(l,w,j*m+q,m,t,p,hot[l]))
                             for w,value in enumerate(v)) for q in range(m)])/(n*len(v))
    return read
