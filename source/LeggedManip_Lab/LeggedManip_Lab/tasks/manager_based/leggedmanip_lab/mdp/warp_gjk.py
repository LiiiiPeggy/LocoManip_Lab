# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import warp as wp

wp.init()
EPS=1e-8

@wp.func
def seg_closest(a: wp.vec3, b: wp.vec3) -> tuple[wp.vec3, int, wp.vec3, wp.vec3]:
    ab=b-a; den=wp.dot(ab,ab)
    if den < 1e-18:
        return a, 1, a, a
    t=wp.clamp(-wp.dot(a,ab)/den, 0.0, 1.0)
    p=a+t*ab
    if t <= 0.0:
        return p, 1, a, a
    if t >= 1.0:
        return p, 1, b, b
    return p, 2, a, b

@wp.func
def tri_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> tuple[wp.vec3, int, wp.vec3, wp.vec3, wp.vec3]:
    ab=b-a; ac=c-a
    d00=wp.dot(ab,ab); d01=wp.dot(ab,ac); d11=wp.dot(ac,ac)
    d20=-wp.dot(a,ab); d21=-wp.dot(a,ac)
    den=d00*d11-d01*d01
    if den > 1e-18:
        v=(d11*d20-d01*d21)/den; w=(d00*d21-d01*d20)/den; u=1.0-v-w
        if u >= -1e-8 and v >= -1e-8 and w >= -1e-8:
            p=u*a+v*b+w*c
            return p, 3, a, b, c
    # closest on the three edges
    p1,n1,a1,b1=seg_closest(a,b)
    p2,n2,a2,b2=seg_closest(b,c)
    p3,n3,a3,b3=seg_closest(c,a)
    d1=wp.dot(p1,p1); d2=wp.dot(p2,p2); d3=wp.dot(p3,p3)
    if d1 <= d2 and d1 <= d3:
        return p1, n1, a1, b1, a1
    if d2 <= d3:
        return p2, n2, a2, b2, a2
    return p3, n3, a3, b3, a3

@wp.func
def tetra_closest(
    a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3
) -> tuple[wp.vec3, int, int, wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    # barycentric of origin in tetrahedron (Cramer)
    ab=b-a; ac=c-a; ad=d-a; rhs=-a
    det=wp.determinant(wp.matrix_from_cols(ab,ac,ad))
    inside=0
    if wp.abs(det) > 1e-18:
        bx=wp.determinant(wp.matrix_from_cols(rhs,ac,ad))/det
        cx=wp.determinant(wp.matrix_from_cols(ab,rhs,ad))/det
        dx=wp.determinant(wp.matrix_from_cols(ab,ac,rhs))/det
        if bx >= -1e-8 and cx >= -1e-8 and dx >= -1e-8 and (1.0-bx-cx-dx) >= -1e-8:
            inside=1
    if inside == 1:
        return wp.vec3(0.0,0.0,0.0), 1, 1, a, b, c, d
    p1,n1,r10,r11,r12=tri_closest(a,b,c)
    p2,n2,r20,r21,r22=tri_closest(a,b,d)
    p3,n3,r30,r31,r32=tri_closest(a,c,d)
    p4,n4,r40,r41,r42=tri_closest(b,c,d)
    d1=wp.dot(p1,p1); d2=wp.dot(p2,p2); d3=wp.dot(p3,p3); d4=wp.dot(p4,p4)
    if d1 <= d2 and d1 <= d3 and d1 <= d4:
        return p1, 0, n1, r10, r11, r12, a
    if d2 <= d3 and d2 <= d4:
        return p2, 0, n2, r20, r21, r22, a
    if d3 <= d4:
        return p3, 0, n3, r30, r31, r32, a
    return p4, 0, n4, r40, r41, r42, a

@wp.func
def support(pts: wp.array(dtype=wp.vec3), base: int, n: int, d: wp.vec3) -> wp.vec3:
    best=pts[base]
    bd=wp.dot(best,d)
    for i in range(1, n):
        p=pts[base+i]
        v=wp.dot(p,d)
        if v > bd:
            bd=v; best=p
    return best

@wp.kernel
def gjk_kernel(pa: wp.array(dtype=wp.vec3), pb: wp.array(dtype=wp.vec3),
               na: wp.array(dtype=wp.int32), nb: wp.array(dtype=wp.int32),
               stride: int, tol: float, margin: float, max_iter: int,
               dist: wp.array(dtype=wp.float32), status: wp.array(dtype=wp.int32),
               iters: wp.array(dtype=wp.int32)):
    i=wp.tid()
    base=i*stride
    nA=na[i]; nB=nb[i]
    meanA=wp.vec3(0.0); meanB=wp.vec3(0.0)
    for j in range(nA): meanA += pa[base+j]
    for j in range(nB): meanB += pb[base+j]
    meanA=meanA/float(nA); meanB=meanB/float(nB)
    d=meanB-meanA
    if wp.dot(d,d) < 1e-18: d=wp.vec3(1.0,0.0,0.0)
    v=support(pa,base,nA,d)-support(pb,base,nB,-d)
    p0=v; p1=v; p2=v; p3=v; n=int(1)
    stat=int(2); dd=float(wp.length(v)); its=int(max_iter)
    for it in range(max_iter):
        inside=int(0); cnt=int(1); r0=wp.vec3(0.0); r1=wp.vec3(0.0); r2=wp.vec3(0.0); r3=wp.vec3(0.0)
        if n == 1:
            v=p0; cnt=int(1); r0=p0; r1=p0; r2=p0
        elif n == 2:
            v,cnt,r0,r1=seg_closest(p0,p1); r2=r1; r3=r1
        elif n == 3:
            v,cnt,r0,r1,r2=tri_closest(p0,p1,p2)
        else:
            v,inside,cnt,r0,r1,r2,r3=tetra_closest(p0,p1,p2,p3)
        vv=wp.dot(v,v)
        if inside == 1 or vv <= tol*tol:
            stat=0; dd=0.0; its=it; break
        d=-v
        w=support(pa,base,nA,d)-support(pb,base,nB,-d)
        vn=wp.sqrt(wp.max(vv,1e-18))
        # w supports C in -v; C lies in dot(x,-v) <= dot(w,-v). If dot(w,v) > 0,
        # the plane separates the origin from C at distance dot(w,v)/||v||.
        lower=wp.dot(v,w)/vn
        if lower > margin:
            stat=1; dd=lower; its=it; break
        if vv - wp.dot(v,w) <= tol:
            stat=1; dd=wp.sqrt(vv); its=it; break
        # append w to the reduced simplex
        if cnt == 1:
            p0=r0; p1=w; p2=w; p3=w; n=2
        elif cnt == 2:
            p0=r0; p1=r1; p2=w; p3=w; n=3
        else:
            p0=r0; p1=r1; p2=r2; p3=w; n=4
    dist[i]=dd; status[i]=stat; iters[i]=its

def warp_gjk_batch(A, B, na, nb, margin=0.015, tol=1e-4, max_iter=24):
    """A/B: [N, V, 3] float32 numpy (padded with zeros); na/nb: actual vertex counts."""
    n = A.shape[0]
    vmax = max(A.shape[1], B.shape[1])
    pa_np = np.zeros((n, vmax, 3), np.float32); pb_np = np.zeros((n, vmax, 3), np.float32)
    pa_np[:, : A.shape[1]] = A; pb_np[:, : B.shape[1]] = B
    pa = wp.array(pa_np.reshape(-1, 3), dtype=wp.vec3)
    pb = wp.array(pb_np.reshape(-1, 3), dtype=wp.vec3)
    wa = wp.array(np.asarray(na, np.int32), dtype=wp.int32)
    wb = wp.array(np.asarray(nb, np.int32), dtype=wp.int32)
    dist = wp.zeros(n, dtype=wp.float32); status = wp.zeros(n, dtype=wp.int32); iters = wp.zeros(n, dtype=wp.int32)
    wp.launch(gjk_kernel, n, inputs=[pa, pb, wa, wb, vmax, float(tol), float(margin), int(max_iter)],
              outputs=[dist, status, iters])
    return dist.numpy(), status.numpy(), iters.numpy()


def warp_gjk_torch(A, B, na, nb, margin=0.015, tol=1e-4, max_iter=24):
    """Same kernel, zero-copy from contiguous CUDA torch tensors; returns a CUDA tensor."""
    import torch

    n = A.shape[0]
    vmax = max(A.shape[1], B.shape[1])
    pa = wp.from_torch(A.reshape(-1, 3).contiguous(), dtype=wp.vec3)
    pb = wp.from_torch(B.reshape(-1, 3).contiguous(), dtype=wp.vec3)
    wa = wp.from_torch(torch.as_tensor(na, dtype=torch.int32, device=A.device))
    wb = wp.from_torch(torch.as_tensor(nb, dtype=torch.int32, device=A.device))
    dist = wp.zeros(n, dtype=wp.float32, device=str(A.device))
    status = wp.zeros(n, dtype=wp.int32, device=str(A.device))
    iters = wp.zeros(n, dtype=wp.int32, device=str(A.device))
    wp.launch(gjk_kernel, n, inputs=[pa, pb, wa, wb, vmax, float(tol), float(margin), int(max_iter)],
              outputs=[dist, status, iters], device=str(A.device))
    wp.synchronize()
    return wp.to_torch(dist), wp.to_torch(status), wp.to_torch(iters)

if __name__ == "__main__":
    print("warp_gjk: import warp_gjk_batch(A, B, na, nb)")
