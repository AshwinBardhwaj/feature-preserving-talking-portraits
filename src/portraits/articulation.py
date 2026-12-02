"""Experimental inner/outer-lip articulation; no inferred 3D anatomy."""
import numpy as np


def extend_controls(controls):
    # Provisional outer boundaries authored by inspecting the actual 433x512 crop.
    upper=[[149,258],[154,258.5],[159,260],[164,262],[170,264],[177,267],[184,270]]
    lower=[[150,266],[154,273],[160,278],[166,280],[173,279],[179,275],[184,273]]
    return np.vstack((controls,np.asarray(upper),np.asarray(lower)))


def articulation_poses(controls):
    if controls.shape!=(32,2): raise ValueError("Expected 18 existing plus 14 outer-lip controls")
    left=(controls[0]+controls[7])/2; right=(controls[6]+controls[13])/2
    length=float(np.linalg.norm(right-left)); tangent=(right-left)/length
    normal=np.array([-tangent[1],tangent[0]]); center=(left+right)/2
    basis=np.stack((tangent,normal),axis=1)
    local=(controls-center)@basis
    upper,lower=local[:7],local[7:14]
    middle=(upper+lower)/2
    profile=np.sin(np.linspace(0,np.pi,7))**.8
    original_gap=lower[:,1]-upper[:,1]
    settings={
        "closed":dict(width=.86,gap=.008,jaw=0.,upper_share=.45,thickness=.78),
        "open":dict(width=.96,gap=.32,jaw=.09,upper_share=.18,thickness=.92),
        "wide":dict(width=1.14,gap=.12,jaw=.02,upper_share=.25,thickness=.82),
        "rounded":dict(width=.76,gap=.25,jaw=.045,upper_share=.40,thickness=1.18),
        "labiodental":dict(width=.98,gap=.035,jaw=.005,upper_share=0.,thickness=.72),
    }
    poses={"neutral":controls.copy()}
    for name,s in settings.items():
        target=local.copy()
        # Nonzero rim separation preserves topology at corners and closure.
        gap=np.maximum(original_gap*(.06 if name=="closed" else .12),s["gap"]*length*profile)
        delta=gap-original_gap
        target[:7,0]=upper[:,0]*s["width"]
        target[7:14,0]=lower[:,0]*s["width"]
        target[:7,1]=upper[:,1]-s["upper_share"]*delta
        target[7:14,1]=lower[:,1]+(1-s["upper_share"])*delta
        if name=="closed":
            target[:7,1]=middle[:,1]-gap/2
            target[7:14,1]=middle[:,1]+gap/2
        # Move outer vermilion boundaries separately to control lip thickness.
        # Offsets preserve source asymmetry instead of imposing a frontal template.
        for inner,outer in [(slice(0,7),slice(18,25)),(slice(7,14),slice(25,32))]:
            offset=local[outer]-local[inner]
            offset[:,0]*=s["width"]
            offset[:,1]*=s["thickness"]
            target[outer]=target[inner]+offset
        target[14:18,1]+=s["jaw"]*length*np.array([.7,1.,.9,.4])
        poses[name]=target@basis.T+center
    return poses,length,normal,settings
