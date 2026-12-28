"""Native support, anatomical masks and projection into source radiograph coordinates."""
import cv2
import numpy as np

from kneeoa.methods.ours.preprocessing.patch_extraction import PATCH_POINT_INDICES as idx

REGIONS = ("OSFL", "OSFM", "OSTL", "OSTM", "JSNL", "JSNM")
EDGES = ((10,11,12), (24,25,26), (45,46,47), (63,64,65))
BANDS = ((*range(13,18), *range(53,47,-1)), (*range(19,24), *range(62,56,-1)))


def medial_mask(xx, yy, p, left):
    a, b = p[[18, 55]]
    dx, dy = b - a
    if dy <= 0:
        raise ValueError("Expected landmark 55 below 18")
    line = a[0] + (yy - a[1]) * dx / dy
    return xx < line if left else xx >= line


def outcomes(kl, y):
    for label, t, grades in [
        ("JSN", y[:,0]-y[:,1], y[:,:2]),
        ("OS", y[:,2]+y[:,3]-y[:,4]-y[:,5], y[:,2:]),
    ]:
        yield label, t, (kl>=2) & (grades!=-999).all(1) & (t!=0)


def masks_from_distances(edges, bands, medial):
    """Freeze the 2 mm joint-space expansion after removing the original 4 mm rims."""
    sides = np.stack([~medial, medial])
    os_side = np.tile(sides, (2, 1))
    jsn = (bands <= 2) & sides & ~((edges <= 4) & os_side).any(0)
    os = (edges <= 6) & os_side & ~jsn.any(0)
    overlap = os[:2] & os[2:]
    femoral = edges[:2] <= edges[2:]
    os[:2] &= ~overlap | femoral
    os[2:] &= ~overlap | ~femoral
    return np.vstack([os, jsn])


def geometry(k, p, w, row):
    sy, sx = row['spacing_mm']
    if not (sx == sy and sx > 0):
        raise ValueError(f'Expected isotropic spacing for {k}')
    lo = (p[idx]-w/2).astype(int)
    hi = (p[idx]+w/2).astype(int)
    if lo.min()<0 or (hi > row['image_shape'][::-1]).any():
        raise ValueError(f'Invalid patch bounds for {k}')
    org = lo.min(0)
    width, height = hi.max(0)-org
    boxes = list(zip(lo-org, hi-org))
    count = np.zeros((height, width), np.uint8)
    for (l,t),(r,b) in boxes:
        count[t:b,l:r] += 1
    y,x = np.nonzero(count)
    med = medial_mask(x+org[0]+.5, y+org[1]+.5, p, k.endswith('_L'))
    masks = region_masks(p,org,count,y,x,med,sx)
    if not masks.any(1).all() or (masks.sum(0)>1).any():
        raise ValueError(f'Empty or overlapping regions for {k}')
    return org, boxes, count, y, x, med, masks


def region_masks(p, org, count, y, x, med, sx):
    """Evaluate shared anatomy at any covered pixel centers in a source crop."""
    points = np.rint(p-org-.5).astype(np.int32)

    def distance(indices, polygon=False):
        c = np.ones_like(count)
        pts = points[list(indices)]
        if polygon:
            cv2.fillPoly(c, [pts], 0)
        else:
            cv2.polylines(c, [pts], False, 0, 1)
        return cv2.distanceTransform(c, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[y,x]*sx

    masks = masks_from_distances(np.stack([distance(v) for v in EDGES]),
                                 np.stack([distance(v, True) for v in BANDS]), med)
    return masks


def project_maps(patches, left, geometry_data):
    """Input axes: channel, patch, height, width. Preserve all-zero channels."""
    _, boxes, count, y, x, _, _ = geometry_data
    image = np.zeros((*count.shape, len(patches)), np.float32)
    for patch, ((l,t),(r,b)) in zip(patches.transpose(1,2,3,0), boxes, strict=True):
        resized = cv2.resize(patch[:,::-1] if left else patch, (r-l,b-t))
        image[t:b,l:r] += resized.reshape(b-t,r-l,-1)
    v = image[y,x]/count[y,x,None]
    peak = v.max(0)
    if not np.isfinite(v).all() or v.min()<0:
        raise ValueError('Invalid attribution')
    return v.astype(float)/np.where(peak>0, peak, 1)


def paired_roi(maps):
    """Invert the two 128-pixel windows of roi.patch_pair, including the medial flip."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.shape != (2, 10, 10) or not np.isfinite(maps).all() or maps.min() < 0:
        raise ValueError("Invalid Tiulpin attribution pair")
    roi = np.zeros((350, 350), np.float32)
    for x, plane in ((25, maps[0]), (197, maps[1, :, ::-1])):
        roi[125:253, x:x+128] = cv2.resize(plane, (128, 128), interpolation=cv2.INTER_LINEAR)
    peak = roi.max()
    if peak > 0:
        roi /= peak
    return roi


def project_branches(maps, row):
    """Use a constant-input projection to define support independently of activation."""
    x0,y0,x1,y1 = row['box_xyxy']
    l,t,r,b = row['pad_ltrb']
    h,w = row['image_shape']
    if (l,t,r,b)!=(max(0,-x0),max(0,-y0),max(0,x1-w),max(0,y1-h)):
        raise ValueError('Invalid padding')
    def resize(branches):
        a = paired_roi(branches)
        if row['flipped']:
            a = a[:,::-1]
        return cv2.resize(a,(x1-x0,y1-y0))[t:y1-y0-b,l:x1-x0-r]
    support = resize(np.ones((2,10,10)))>0
    yy,xx = np.nonzero(support)
    v = np.stack([resize(m)[yy,xx] for m in maps],1)
    peak = v.max(0)
    return yy+y0+t,xx+x0+l,v.astype(float)/np.where(peak>0,peak,1)


def sample_grid(k,p,w,row,patches,branches):
    """One grid for both footprints, including points outside the Ours patch union."""
    geo = geometry(k,p,w,row)
    org,_,_,oy,ox,_,_ = geo
    ox,oy = ox+org[0],oy+org[1]
    ty,tx,t = project_branches(branches,row)
    o = project_maps(patches,k.endswith('_L'),geo)
    lo = np.minimum([ox.min(),oy.min()],[tx.min(),ty.min()])
    # Preserve round-to-even landmark rasterization when expanding the source crop.
    lo -= (org-lo)%2
    hi = np.maximum([ox.max(),oy.max()],[tx.max(),ty.max()])+1
    footprint = np.zeros(tuple((hi-lo)[::-1]),np.uint8)
    footprint[oy-lo[1],ox-lo[0]] = 1
    footprint[ty-lo[1],tx-lo[0]] |= 2
    y,x = np.nonzero(footprint)
    med = medial_mask(x+lo[0]+.5,y+lo[1]+.5,p,k.endswith('_L'))
    masks = region_masks(p,lo,footprint,y,x,med,row['spacing_mm'][0])
    code = footprint[y,x]
    a,b = (code&1)>0,(code&2)>0
    # Both coordinate streams are in source raster order.
    np.testing.assert_array_equal(masks[:,a],geo[-1])
    return lo,footprint,y,x,med,masks,a,b,o,t
