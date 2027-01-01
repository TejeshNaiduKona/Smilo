import sys

import cv2

from vision import FacePipeline, Tracker, annotate

FRAME_SKIP = 2
WINDOW = "Emotion Detection"


def main():
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("Cannot open webcam. Check camera permissions and other apps.", file=sys.stderr)
            return 1
        pipeline = FacePipeline()
        frame_count = 0
        tracker = Tracker()
        faces = []
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                print("Cannot read webcam frame. Check the camera connection.", file=sys.stderr)
                return 1
            if frame_count % FRAME_SKIP == 0:
                faces = pipeline.detect(frame, tracker)
            frame_count += 1
            annotate(frame, faces)
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        return 0
    except cv2.error as error:
        print(f"OpenCV camera or display error: {error}", file=sys.stderr)
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
