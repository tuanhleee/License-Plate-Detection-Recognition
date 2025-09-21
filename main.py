from ultralytics import YOLO
import os
import cv2
import re
from fast_plate_ocr import LicensePlateRecognizer
from collections import defaultdict, Counter


model = YOLO("/home/tuanh/Licence3/projet/plate_number/runs/detect/train_yolo_nano/weights/best.pt")
model_text = LicensePlateRecognizer("cct-xs-v1-global-model")

video_path = "https://manifest.googlevideo.com/api/manifest/hls_playlist/expire/1753479742/ei/3qWDaPCGNK6gpt8Pk9C8qAg/ip/2402:800:6170:3f38:b56e:1128:e5f5:465e/id/CHd0z44hTQc.4/itag/96/source/yt_live_broadcast/requiressl/yes/ratebypass/yes/live/1/sgoap/gir%3Dyes%3Bitag%3D140/sgovp/gir%3Dyes%3Bitag%3D137/rqh/1/hls_chunk_host/rr1---sn-8pxuuxa-i5oek.googlevideo.com/xpc/EgVo2aDSNQ%3D%3D/playlist_duration/30/manifest_duration/30/bui/AY1jyLPHRKJj3Ly-bX5PsqBGKENIz9ML0tVT3gCuzvOdW-NUQehT5-PvkB-qgO0Mj62aBC5ninVYyaij/spc/l3OVKQ1j2tnx1HUoHmvJ22bwAbcecLD4rNm1El1C8shXEh7ShWXyZST9ApCC/vprv/1/playlist_type/DVR/initcwndbps/2337500/met/1753458147,/mh/Pt/mm/44/mn/sn-8pxuuxa-i5oek/ms/lva/mv/m/mvi/1/pl/48/rms/lva,lva/dover/11/pacing/0/keepalive/yes/fexp/51355912,51542235/mt/1753457803/sparams/expire,ei,ip,id,itag,source,requiressl,ratebypass,live,sgoap,sgovp,rqh,xpc,playlist_duration,manifest_duration,bui,spc,vprv,playlist_type/sig/AJfQdSswRAIgCJ9DHPPK5EMvqtAy0se2hjKDH_eHFf82XxmfF64cjS8CICiZE_p3T4vsacSHC4U9SF7VjDAzqcU1U4xTVtM2mhM3/lsparams/hls_chunk_host,initcwndbps,met,mh,mm,mn,ms,mv,mvi,pl,rms/lsig/APaTxxMwRAIgNZhn786oE0mSpNyCb4bDdY5VHCJImcfhAB8hAbjLn2sCIGzZl4JO_0U_VXCyxDmaRCWbiqGoFmwEGczZNwFCFUMS/playlist/index.m3u8"
cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


fourcc = cv2.VideoWriter_fourcc(*'mp4v')


output_txt = open("/home/tuanh/Licence3/projet/plate_number/plates.txt", "w")

frame_count = 0
ocr_buffer = defaultdict(list)         
confirmed_plates = {}                 
confirmed_plates_values = set()
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    results = model.track(source=frame, persist=True)

    for r in results:
        if r.boxes.id is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if track_id in confirmed_plates:
                final_plate = confirmed_plates[track_id]
                cv2.putText(frame, final_plate, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 255, 255), 2)
                continue

            crop = frame[y1:y2, x1:x2]
            plate_text = model_text.run(crop)

            if plate_text:
                text = plate_text[0]
                clean_text = re.sub(r'[^A-Z0-9]', '', text)
                ocr_buffer[track_id].append(clean_text)
                if len(ocr_buffer[track_id]) >= 7:
                    most_common, count = Counter(ocr_buffer[track_id]).most_common(1)[0]
                    if count >=4  and most_common not in confirmed_plates_values:
                        confirmed_plates[track_id] = most_common
                        confirmed_plates_values.add(most_common)
                        print(f"Final Track {track_id}: {most_common}")
                        output_txt.write(f"TrackID: {track_id} - Plate: {clean_text}\n")


    out.write(frame)
    cv2.imshow("Detected Plates", frame)
    if cv2.waitKey(1) == 27:
         break

cap.release()
out.release()
output_txt.close()
cv2.destroyAllWindows()
