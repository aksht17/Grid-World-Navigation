import numpy as np
from scipy.sparse import lil_matrix
def state_to_idx(N,px,py,rx,ry):
    return((px-1)*N**3)+((py-1)*N**2)+((rx-1)*N)+(ry-1)
def kernel(N):
    S=N**4;A=5
    P=lil_matrix((S*A,S),dtype=np.float32)
    for px in range(1,N+1):
        for py in range(1,N+1):
            for rx in range(1,N+1):
                for ry in range(1,N+1):
                    s=state_to_idx(N,px,py,rx,ry)
                    for a in range(A):
                        r=s*A+a;x,y=px,py
                        if a==1 and py<N:y+=1
                        elif a==2 and py>1:y-=1
                        elif a==3 and px>1:x-=1
                        elif a==4 and px<N:x+=1
                        if x==rx and y==ry:
                            p=1.0/(N**2-1)
                            for i in range(1,N+1):
                                for j in range(1,N+1):
                                    if i!=x or j!=y:
                                        ns=state_to_idx(N,x,y,i,j)
                                        P[r,ns]+=p
                        else:
                            mv=[(rx,ry)]
                            if ry<N:mv.append((rx,ry+1))
                            if ry>1:mv.append((rx,ry-1))
                            if rx>1:mv.append((rx-1,ry))
                            if rx<N:mv.append((rx+1,ry))
                            p=1.0/len(mv)
                            for m in mv:
                                ns=state_to_idx(N,x,y,m[0],m[1])
                                P[r,ns]+=p
    return P.tocsr()