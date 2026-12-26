"""Integer checks for the endpoints, polynomial inequality and reverse example."""
from itertools import product
from graphs import restrictions,ext
from math import prod

SHARED="-++-+ 2 -++++ 2 +-+-+ 2 +-+++ 2 ++--+ 2 ++-++ 2 +++-- 2 ++++- 2"
A="-+-++ 1 -+-+- 1 -++++ 1 -+++- 1 +-+-+ 2 +-+++ 2 ++-++ 1 ++-+- 1 +++-+ 2 +++++ 3 ++++- 1"
B="--+++ 1 --++- 1 -+-++ 1 -+-+- 1 +-+++ 1 +-++- 1 ++-++ 1 ++-+- 1 +++-+ 2 +++-- 2 +++++ 2 ++++- 2"
REVERSE="--+++ 2 -+-++ 2 +-+++ 2 ++-++ 2 +++-+ 4 ++++- 4"

def verify(s,k,words,x,y):
    tok=words.split()
    signs=[([1 if c=='+' else -1 for c in u],int(p)) for u,p in zip(tok[::2],tok[1::2])]
    def mom(mask):
        return sum(p*prod(v for i,v in enumerate(u) if mask>>i&1) for u,p in signs)
    assert mom(0)==16 and [mom(1<<i) for i in range(5)]==[8,8,8,x,y]
    for m in restrictions([1,1,4,s,k]):assert mom(m)==0

if __name__=='__main__':
    for k in [20,21]:
        for s in [11,14]:verify(s,k,SHARED,0,8)
        verify(11,k,A,8,8);verify(14,k,B,8,0)
        assert {2,12,14}<=ext([1,1,4,14],k)
    for k in [30,31]:
        verify(14,k,REVERSE,8,8)
        assert {1,2,3}<=ext([1,1,4,11],k)
    assert {6,10,18,28,30}<=restrictions([1,1,4,14,20])
    assert {6,9,12,13,14,15}<=restrictions([1,1,4,11])
    for i,j,k,l in product([-1,1],repeat=4):
        assert (1-i)*(2-j-k-l+j*k*l)>=0
    print("All ten endpoint cases and obstruction certificates passed.")