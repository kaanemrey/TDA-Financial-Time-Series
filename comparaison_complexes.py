import numpy as np
from itertools import combinations

EPS = 2.1
R = EPS / 2
TOL = 1e-9
X1 = np.array([[-1,0],[1,0],[0,np.sqrt(3)]])
X2 = np.array([[-1,0],[1,0],[0,.4]])
a = np.deg2rad(17)
Q = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
X3 = np.vstack([X1, X2 @ Q.T + [5,.65]])

def candidates(P):
    # Centers of minimum enclosing disks in the plane.
    yield from P
    for p,q in combinations(P,2):
        yield (p+q)/2
    for p,q,s in combinations(P,3):
        M = 2*np.array([q-p,s-p])
        if abs(np.linalg.det(M)) > TOL:
            yield np.linalg.solve(M, [q@q-p@p,s@s-p@p])

def alpha_candidates(X, P):
    # Closest feasible point in the restricted Voronoi intersection.
    p = P[0]
    A = 2*(X-p)
    b = np.sum(X*X,axis=1)-p@p
    yield p
    for u,v in zip(A,b):
        if u@u > TOL:
            yield p + (v-u@p)/(u@u)*u
    for i,j in combinations(range(len(X)),2):
        M = A[[i,j]]
        if abs(np.linalg.det(M)) > TOL:
            yield np.linalg.solve(M,b[[i,j]])

def belongs(X, s, kind):
    P = X[list(s)]
    if kind == 'Rips':
        return all(np.linalg.norm(p-q)<=EPS+TOL
                   for p,q in combinations(P,2))
    if kind == 'Cech':
        return any(np.max(np.linalg.norm(P-y,axis=1))<=R+TOL
                   for y in candidates(P))
    for y in alpha_candidates(X,P):
        d = np.linalg.norm(X-y,axis=1)
        if np.max(d[list(s)])<=min(d)+TOL and min(d)<=R+TOL:
            return True
    return False

def complex_of(X,kind):
    return [[s for s in combinations(range(len(X)),k+1)
             if belongs(X,s,kind)] for k in range(3)]

def boundary(low,high):
    M = np.zeros((len(low),len(high)),dtype=np.uint8)
    for j,s in enumerate(high):
        for t in combinations(s,len(s)-1):
            M[low.index(t),j] = 1
    return M

def rank2(M):
    M = M.copy(); r = 0
    for j in range(M.shape[1]):
        piv = np.flatnonzero(M[r:,j])
        if not len(piv): continue
        i = r+piv[0]
        M[[r,i]] = M[[i,r]]
        for i in range(r+1,len(M)):
            if M[i,j]: M[i] ^= M[r]
        r += 1
    return r

for i,X in enumerate([X1,X2,X3],1):
    for kind in ['Alpha','Cech','Rips']:
        V,E,F = complex_of(X,kind)
        n0,n1,n2 = map(len,(V,E,F))
        r1 = rank2(boundary(V,E))
        r2 = rank2(boundary(E,F))
        print(i,kind,n0,n1,n2,n0+n1+n2,r1,r2,
              n0-r1,n1-r1-r2)
