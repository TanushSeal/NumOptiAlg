import os
import cv2

RAW_PHOTOS_DIR = "cat_photos_raw"
OUTPUT_DIR = "cat_faces"
DETECTOR_FILE = "detectors/haarcascade_frontalcatface_extended.xml"
FACE_SIZE = 100
IMAGES_PER_CAT = 10
NUMBER_OF_CATS = 40
WORKING_WIDTH = 400


def write_pgm(path, image):
    height, width = image.shape
    with open(path, "wb") as file:
        file.write(f"P5\n{width} {height}\n255\n".encode())
        file.write(image.tobytes())


def find_cat_face(photo, detector):
    scale = WORKING_WIDTH / photo.shape[1]
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = detector.detectMultiScale(small, scaleFactor=1.05, minNeighbors=3, minSize=(60, 60))
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    face = small[y:y + h, x:x + w]
    return cv2.resize(face, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)


detector = cv2.CascadeClassifier(DETECTOR_FILE)
cats_saved = 0

for cat in sorted(os.listdir(RAW_PHOTOS_DIR)):
    if cats_saved == NUMBER_OF_CATS:
        break

    faces = []
    for photo_name in sorted(os.listdir(os.path.join(RAW_PHOTOS_DIR, cat))):
        photo = cv2.imread(os.path.join(RAW_PHOTOS_DIR, cat, photo_name), cv2.IMREAD_GRAYSCALE)
        if photo is None:
            continue
        face = find_cat_face(photo, detector)
        if face is not None:
            faces.append(face)
        if len(faces) == IMAGES_PER_CAT:
            break

    if len(faces) < IMAGES_PER_CAT:
        print(f"Skipping cat {cat}: only found {len(faces)} faces")
        continue

    cat_dir = os.path.join(OUTPUT_DIR, f"cat{cat}")
    os.makedirs(cat_dir, exist_ok=True)
    for i, face in enumerate(faces):
        write_pgm(os.path.join(cat_dir, f"{i + 1}.pgm"), face)
    cats_saved += 1
    print(f"Saved cat {cat}")

print(f"{cats_saved} cats saved in '{OUTPUT_DIR}/'")
