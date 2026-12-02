"""Visual annotations only: MediaPipe is not used as a speech-motion model."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--video',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--face-crop',type=int,nargs=4)
    args=parser.parse_args()
    options=vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path='.tools/face_landmarker.task'),
        running_mode=vision.RunningMode.IMAGE,num_faces=1,min_face_detection_confidence=.4,
        min_face_presence_confidence=.4)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        if args.video:
            cap=cv2.VideoCapture(str(args.video));fps=cap.get(cv2.CAP_PROP_FPS);tracks=[];times=[]
            i=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                view=frame
                if args.face_crop:
                    x0,y0,x1,y1=args.face_crop
                    view=cv2.resize(frame[y0:y1,x0:x1],(512,round(512*(y1-y0)/(x1-x0))))
                rgb=cv2.cvtColor(view,cv2.COLOR_BGR2RGB)
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                if not result.face_landmarks:tracks.append(np.full((478,3),np.nan))
                else:
                    if args.face_crop:
                        tracks.append(np.array([[l.x*(x1-x0)+x0,l.y*(y1-y0)+y0,l.z*(x1-x0)] for l in result.face_landmarks[0]]))
                    else:tracks.append(np.array([[l.x*frame.shape[1],l.y*frame.shape[0],l.z*frame.shape[1]] for l in result.face_landmarks[0]]))
                times.append(i/fps);i+=1
                if i%100==0:print('frames',i,flush=True)
            cap.release();np.savez_compressed(args.output,landmarks=tracks,timestamps=times,fps=fps)
            print(args.output,'missing',int(np.isnan(tracks).any(axis=(1,2)).sum()),'frames',i,flush=True)
            return
        root=Path('data/gallery');work=root/'portraits_crop';work.mkdir(exist_ok=True)
        images={name:root/(name+'.jpg') for name in ['rembrandt','young_woman','jfk','eleanor','obama']}
        images.update({name:Path('proposal_revision/artwork')/(name+'.jpg') for name in ['mona_lisa','van_gogh']})
        for name,path in images.items():
            original=cv2.imread(str(path));h,w=original.shape[:2]
            initial_path=root/'portraits'/(name+'_landmarks.npy')
            if initial_path.exists():
                initial=np.load(initial_path)[:,:2]*(h/512)
            else:
                first=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(original,cv2.COLOR_BGR2RGB)))
                if not first.face_landmarks:raise ValueError('No face in '+name)
                initial=np.array([[l.x*w,l.y*h] for l in first.face_landmarks[0]])
            lo=initial.min(axis=0);hi=initial.max(axis=0)
            crop_width=(hi[0]-lo[0])*2.05;crop_height=crop_width*1.25
            x=(hi[0]+lo[0]-crop_width)/2;y=lo[1]-.25*(hi[1]-lo[1])
            x=max(0,min(x,w-crop_width));y=max(0,min(y,h-crop_height))
            x0,y0,x1,y1=map(int,[x,y,min(w,x+crop_width),min(h,y+crop_height)])
            frame=cv2.resize(original[y0:y1,x0:x1],(448,560),interpolation=cv2.INTER_AREA)
            (work/(name+'_crop.json')).write_text(json.dumps(dict(source=str(path),box=[x0,y0,x1,y1],output_size=[448,560])))
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
            if not result.face_landmarks:print(name,'NO FACE',flush=True);continue
            points=np.array([[l.x*frame.shape[1],l.y*frame.shape[0],l.z*frame.shape[1]] for l in result.face_landmarks[0]])
            np.save(work/(name+'_landmarks.npy'),points);cv2.imwrite(str(work/(name+'.png')),frame)
            for idx in [61,40,37,0,267,270,291,91,84,17,314,321,78,80,82,13,312,310,308,88,87,14,317,318,172,150,152,377,379,365]:
                q=tuple(np.round(points[idx,:2]).astype(int));cv2.circle(frame,q,1,(0,255,0),-1)
            cv2.imwrite(str(work/(name+'_annotation.png')),frame);print(name,'annotated',flush=True)

if __name__=='__main__':main()
