import cv2
import numpy as np


def mouth_composite(warped, solved_controls, closed=False):
    """Restrained authored cavity; closure remains explicitly experimental."""
    h, w = warped.shape[:2]
    alpha = np.zeros((h*4, w*4), np.uint8)
    if not closed:
        contour = np.concatenate((solved_controls[:7], solved_controls[7:14][::-1]))
        cv2.fillPoly(alpha, [np.round(contour*4).astype(np.int32)], 255)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA).astype(float)/255
    cavity = np.array([66., 38., 30.])
    output = warped*(1-alpha[..., None])+cavity*alpha[..., None]
    # No invented teeth or borrowed anatomy; the unchanged warped rim bounds the cavity.
    return np.round(output).astype(np.uint8), alpha


def make_interior_patch(source, source_controls, width=256, height=96):
    """Author one deterministic paint-textured recess in local mouth coordinates.

    Source mouth color/texture is an artistic reference, not inferred anatomy.
    This patch is fixed for all poses and contains no generated teeth/tongue.
    """
    u = np.linspace(0, 1, width)
    samples = np.linspace(0, 1, 7)
    upper = np.column_stack([np.interp(u, samples, source_controls[:7, k]) for k in range(2)])
    lower = np.column_stack([np.interp(u, samples, source_controls[7:14, k]) for k in range(2)])
    v = np.linspace(0, 1, height)[:, None, None]
    coordinates = upper[None] * (1-v) + lower[None] * v
    texture = cv2.remap(source, coordinates[..., 0].astype(np.float32),
                        coordinates[..., 1].astype(np.float32), cv2.INTER_LINEAR).astype(float)
    # Retain subtle painted variation but suppress bright source teeth/highlights.
    reference = texture[height//4:3*height//4, width//6:5*width//6].reshape(-1, 3)
    base = np.percentile(reference, 30, axis=0) * .65
    low_frequency = cv2.GaussianBlur(texture, (0, 0), 5)
    detail = np.clip(texture-low_frequency, -12, 12)*.35
    vertical = np.linspace(0, 1, height)[:, None]
    horizontal = np.linspace(-1, 1, width)[None, :]
    # Darker upper recess and corners, subtly lighter lower interior.
    shade = .72 + .22*vertical - .12*horizontal**2
    return np.clip(base[None, None]*shade[..., None]+detail, 0, 255).astype(np.uint8)


def textured_interior(warped, source_controls, solved_controls, patch, closed=False):
    """Blend a narrow authored recess only into the *added* aperture.

    A source-sized lip/texture band is retained. This conservative 2D reveal
    is an authored effect, not a physical visibility or disocclusion solution.
    """
    h, w = warped.shape[:2]
    if closed:
        return warped.copy(), np.zeros((h, w), dtype=float)
    left = (solved_controls[0]+solved_controls[7])/2
    right = (solved_controls[6]+solved_controls[13])/2
    tangent = (right-left)/np.linalg.norm(right-left)
    normal = np.array([-tangent[1], tangent[0]])
    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack((xx, yy), axis=-1).astype(float)
    x = (pixels-left)@tangent
    y = (pixels-left)@normal
    upper_xy = (solved_controls[:7]-left)@np.stack((tangent, normal), axis=1)
    lower_xy = (solved_controls[7:14]-left)@np.stack((tangent, normal), axis=1)
    if np.any(np.diff(upper_xy[:, 0])<=0) or np.any(np.diff(lower_xy[:, 0])<=0):
        raise ValueError("Lip rims must be monotone in the mouth-local axis")
    upper = np.interp(x, upper_xy[:, 0], upper_xy[:, 1])
    lower = np.interp(x, lower_xy[:, 0], lower_xy[:, 1])
    gap = lower-upper
    if np.any(gap < -1e-8):
        raise ValueError("Crossed lip rims")
    u = np.clip(x / np.linalg.norm(right-left), 0, 1)
    source_left = (source_controls[0]+source_controls[7])/2
    source_right = (source_controls[6]+source_controls[13])/2
    source_tangent = (source_right-source_left)/np.linalg.norm(source_right-source_left)
    source_normal = np.array([-source_tangent[1], source_tangent[0]])
    source_gaps = (source_controls[7:14]-source_controls[:7])@source_normal
    original_gap = np.interp(u, np.linspace(0, 1, 7), source_gaps)
    added = np.maximum(gap-original_gap, 0)
    # New gap is represented by a narrow center band, leaving existing rims intact.
    center = (upper+lower)/2
    half = added*.5
    distance = np.abs(y-center)
    feather = .7  # working pixels; fixed across both poses
    alpha = np.clip((half+feather/2-distance)/feather, 0, 1)
    alpha *= np.clip(added/feather, 0, 1)*.85
    # Clip strictly inside solved lips; no blur leaking onto exterior lip paint.
    edge = np.minimum(y-upper, lower-y)
    alpha *= np.clip(edge/.65, 0, 1)
    alpha *= (x>=max(upper_xy[0,0],lower_xy[0,0])) & (x<=min(upper_xy[-1,0],lower_xy[-1,0]))
    v = np.clip((y-(center-half))/np.maximum(added, 1e-6), 0, 1)
    cavity = cv2.remap(patch, (u*(patch.shape[1]-1)).astype(np.float32),
                       (v*(patch.shape[0]-1)).astype(np.float32), cv2.INTER_LINEAR)
    output = warped*(1-alpha[..., None])+cavity*alpha[..., None]
    return np.clip(np.round(output), 0, 255).astype(np.uint8), alpha


def compressed_lip_contact(warped, solved_controls, strength=1.):
    """Author contact paint over a thin residual strip; never collapse the mesh.

    Colors come from immediately adjacent upper/lower painted lips. This hides
    stretched source interior highlights at closure, not by adding a cavity.
    The caller blends strength with the closed-pose weight during transitions.
    """
    if not 0<=strength<=1: raise ValueError("Contact strength must be in [0,1]")
    h,w=warped.shape[:2]
    if strength==0: return warped.copy(),np.zeros((h,w))
    left=(solved_controls[0]+solved_controls[7])/2
    right=(solved_controls[6]+solved_controls[13])/2
    tangent=(right-left)/np.linalg.norm(right-left)
    normal=np.array([-tangent[1],tangent[0]])
    basis=np.stack((tangent,normal),axis=1)
    upper=(solved_controls[:7]-left)@basis
    lower=(solved_controls[7:14]-left)@basis
    if np.any(np.diff(upper[:,0])<=0) or np.any(np.diff(lower[:,0])<=0):
        raise ValueError("Contact requires monotone lip rims")
    yy,xx=np.mgrid[:h,:w];pixels=np.stack((xx,yy),axis=-1)
    local=(pixels-left)@basis;x,y=local[...,0],local[...,1]
    top=np.interp(x,upper[:,0],upper[:,1]);bottom=np.interp(x,lower[:,0],lower[:,1])
    if np.any(bottom<top):raise ValueError("Crossed contact rims")
    gap=np.maximum(bottom-top,1e-8);fraction=np.clip((y-top)/gap,0,1)
    def sample(level):
        coords=left+x[...,None]*tangent+level[...,None]*normal
        return cv2.remap(warped,coords[...,0].astype(np.float32),coords[...,1].astype(np.float32),cv2.INTER_LINEAR).astype(float)
    paint=sample(top-.9)*(1-fraction[...,None])+sample(bottom+.9)*fraction[...,None]
    # Restrained contact crease, rather than the original bright interior streak.
    crease=np.exp(-((fraction-.5)/.22)**2)*.10
    paint*=1-crease[...,None]
    distance=np.minimum(y-top,bottom-y)
    alpha=np.clip(distance/.35,0,1)*strength
    alpha*=(x>=max(upper[0,0],lower[0,0])) & (x<=min(upper[-1,0],lower[-1,0]))
    result=warped*(1-alpha[...,None])+paint*alpha[...,None]
    return np.clip(np.round(result),0,255).astype(np.uint8),alpha
