import os
import cv2
import time
import uuid
import json
import base64
import tempfile
import asyncio
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import supervision as sv

app = FastAPI()

# Allow CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = tempfile.gettempdir()
model = YOLO("yolov8m.pt") # Using medium model for better accuracy on difficult poses (like backs)

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.mp4")
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    return {"file_id": file_id}

@app.get("/classes")
def get_classes():
    return {"classes": list(model.names.values())}

@app.websocket("/ws/process/{file_id}")
async def process_video(websocket: WebSocket, file_id: str):
    await websocket.accept()
    
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.mp4")
    if not os.path.exists(file_path):
        await websocket.send_json({"error": "File not found"})
        await websocket.close()
        return

    try:
        # Wait for configuration from client
        config_data = await websocket.receive_text()
        config = json.loads(config_data)

        # Parse config
        confidence_threshold = config.get("confidence_threshold", 0.35)
        min_area = config.get("min_area", 800)
        motion_threshold = config.get("motion_threshold", 500)
        keepalive_seconds = config.get("keepalive_seconds", 5)
        counting_mode = config.get("counting_mode", "Frame-Based (Whole Frame)")
        enable_line_counting = counting_mode == "Line-Based (Virtual Line)"
        max_missing_seconds = config.get("max_missing_seconds", 30)
        line_orientation = config.get("line_orientation", "Horizontal")
        line_position = config.get("line_position", 50)
        
        selected_classes = config.get("selected_classes", ["person"])
        selected_class_ids = [k for k, v in model.names.items() if v in selected_classes] if selected_classes else None

        cap = cv2.VideoCapture(file_path)
        video_fps = max(1, int(cap.get(cv2.CAP_PROP_FPS)))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_seconds = int(total_frames / video_fps) if video_fps > 0 else 0

        # ByteTrack requires a high framerate to match bounding boxes across frames.
        # If we skip too many frames, the Intersection Over Union (IOU) drops to 0 and IDs reset.
        process_every = 1 if enable_line_counting else 2

        box_annotator = sv.BoundingBoxAnnotator(thickness=2)
        label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.5)

        # Tune ByteTrack: lower activation threshold, larger buffer (e.g. 150 frames = ~5 seconds)
        tracker = sv.ByteTrack(
            track_activation_threshold=0.3,
            lost_track_buffer=150,
            minimum_matching_threshold=0.85,
            frame_rate=30
        )

        line_zone = None
        line_zone_annotator = None

        all_seen_ids = set()
        id_last_seen = {}
        pending_exits = {}
        confirmed_exits = set()
        entered_count = 0
        exited_count = 0

        prev_gray = None
        second_count = 0
        processed_count = 0
        skipped_count = 0
        prev_frame_time = 0
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            current_video_second = int(frame_count / video_fps) if video_fps > 0 else 0

            if frame_count % process_every != 0:
                continue

            second_count += 1
            height, width, _ = frame.shape

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                motion_score = int(np.sum(thresh) / 255)
            else:
                motion_score = motion_threshold + 1

            prev_gray = gray

            has_motion = motion_score >= motion_threshold
            is_keepalive = (second_count % keepalive_seconds == 0)
            should_process = has_motion or is_keepalive

            if not should_process:
                skipped_count += 1
                await websocket.send_json({
                    "type": "skip",
                    "metrics": {
                        "video_second": current_video_second,
                        "total_seconds": total_seconds,
                        "motion_score": motion_score,
                        "frames_skipped": skipped_count
                    }
                })
                # Yield control to event loop
                await asyncio.sleep(0.001)
                continue

            processed_count += 1

            if enable_line_counting and line_zone is None:
                if line_orientation == "Horizontal":
                    y = int(height * (line_position / 100.0))
                    start = sv.Point(0, y)
                    end = sv.Point(width, y)
                else:
                    x = int(width * (line_position / 100.0))
                    start = sv.Point(x, 0)
                    end = sv.Point(x, height)
                line_zone = sv.LineZone(start=start, end=end)
                line_zone_annotator = sv.LineZoneAnnotator(thickness=2, text_thickness=2, text_scale=0.5)

            new_frame_time = time.time()
            fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time > 0 else 0
            prev_frame_time = new_frame_time

            frame_resized = cv2.resize(frame, (640, 360))
            results = model(frame_resized, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)

            if len(detections) > 0:
                scale_x = width / 640
                scale_y = height / 360
                detections.xyxy[:, [0, 2]] *= scale_x
                detections.xyxy[:, [1, 3]] *= scale_y

            if selected_class_ids is not None:
                mask = np.isin(detections.class_id, selected_class_ids)
                detections = detections[mask]

            detections = detections[detections.confidence > confidence_threshold]

            if len(detections) > 0:
                areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * (detections.xyxy[:, 3] - detections.xyxy[:, 1])
                detections = detections[areas > min_area]

            detections = tracker.update_with_detections(detections)

            if not enable_line_counting:
                current_ids = set(detections.tracker_id) if len(detections) > 0 else set()
                for tid in current_ids:
                    id_last_seen[tid] = current_video_second

                new_entries = current_ids - all_seen_ids
                if new_entries:
                    all_seen_ids.update(new_entries)
                    entered_count += len(new_entries)

                for tid in list(pending_exits.keys()):
                    if tid in current_ids:
                        del pending_exits[tid]

                for tid in list(all_seen_ids):
                    if tid not in current_ids and tid not in pending_exits:
                        pending_exits[tid] = current_video_second

                for tid in list(pending_exits.keys()):
                    seconds_missing = current_video_second - pending_exits[tid]
                    if seconds_missing >= max_missing_seconds:
                        if tid not in confirmed_exits:
                            confirmed_exits.add(tid)
                            exited_count += 1
                        all_seen_ids.discard(tid)
                        del pending_exits[tid]
            else:
                if line_zone is not None:
                    line_zone.trigger(detections=detections)
                    entered_count = line_zone.in_count
                    exited_count = line_zone.out_count

            objects_in_frame = len(detections)
            labels = []
            if objects_in_frame > 0:
                labels = [f"#{t_id} {model.names[c_id]} {conf:.2f}" for c_id, t_id, conf in zip(detections.class_id, detections.tracker_id, detections.confidence)]

            annotated_frame = frame.copy()
            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            
            if enable_line_counting and line_zone is not None:
                annotated_frame = line_zone_annotator.annotate(frame=annotated_frame, line_counter=line_zone)

            # Convert to base64 jpeg
            _, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            frame_b64 = base64.b64encode(buffer).decode('utf-8')

            metrics = {
                "video_second": current_video_second,
                "total_seconds": total_seconds,
                "objects_in_frame": objects_in_frame,
                "fps": int(fps),
                "total_unique": entered_count,
                "total_entered": entered_count,
                "total_exited": exited_count,
                "motion_score": motion_score,
                "frames_skipped": skipped_count,
                "frames_processed": processed_count
            }

            await websocket.send_json({
                "type": "frame",
                "image": f"data:image/jpeg;base64,{frame_b64}",
                "metrics": metrics
            })
            
            # Avoid blocking the event loop
            await asyncio.sleep(0.001)

        cap.release()
        await websocket.send_json({"type": "done"})
        await websocket.close()
        
        # Cleanup
        try:
            os.remove(file_path)
        except Exception:
            pass

    except WebSocketDisconnect:
        print(f"Client disconnected from {file_id}")
