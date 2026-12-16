import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

HUMAN_DIR = "att_faces"
CAT_DIR = "cat_faces"
OUTPUT_DIR = "output_new_faces"
SIZE = 92
K = 50
TEST_IMAGE_NAME = "10.pgm"
NUMBER_OF_NEW_FACES = 8

rng = np.random.default_rng(0)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def read_pgm(path):
    with open(path, "rb") as file:
        assert file.readline().strip() == b"P5"
        width, height = [int(value) for value in file.readline().split()]
        assert int(file.readline()) == 255
        pixels = np.frombuffer(file.read(), dtype=np.uint8)
    return pixels.reshape(height, width)


def crop_human_to_square(image):
    return image[10:10 + SIZE, :]


def shrink_cat_to_size(image):
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def normalise(image):
    vector = image.flatten().astype(float)
    return (vector - vector.mean()) / vector.std()


def to_image(vector):
    return vector.reshape(SIZE, SIZE)


def load_training_faces(dataset_dir, make_square):
    faces = []
    for person in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, person)
        if not os.path.isdir(person_dir):
            continue
        for image_name in sorted(os.listdir(person_dir)):
            if image_name != TEST_IMAGE_NAME:
                faces.append(normalise(make_square(read_pgm(os.path.join(person_dir, image_name)))))
    return np.array(faces)


def build_face_space(faces):
    # The same steps as eigenfaces.py: average face, subtract it,
    # eigenvectors of the small matrix L = A^T A, turn them into eigenfaces.
    average_face = faces.mean(axis=0)
    A = (faces - average_face).T
    L = A.T @ A
    eigenvalues, eigenvectors_of_L = np.linalg.eigh(L)
    order = np.argsort(eigenvalues)[::-1][:K]
    eigenfaces = []
    for i in order:
        eigenface = A @ eigenvectors_of_L[:, i]
        eigenfaces.append(eigenface / np.linalg.norm(eigenface))
    return average_face, np.array(eigenfaces)


def make_new_faces(training_faces, name, filename):
    # Step 1: Build the face space, exactly as before

    average_face, eigenfaces = build_face_space(training_faces)

    # Step 2: Find the weights of every training face

    training_weights = np.array([eigenfaces @ (face - average_face) for face in training_faces])

    # Step 3: Measure how much each weight varies across the training faces

    weight_spread = training_weights.std(axis=0)

    # Step 4: Invent new weights: random numbers with the same spread as the real ones

    new_weights = rng.normal(0, 1, size=(NUMBER_OF_NEW_FACES, K)) * weight_spread

    # Step 5: Rebuild a face from each set of invented weights

    new_faces = [average_face + eigenfaces.T @ weights for weights in new_weights]

    # Step 6: Find the closest real training face, to check the new faces are not copies

    closest_real_faces = []
    for face in new_faces:
        distances = [np.linalg.norm(face - real_face) for real_face in training_faces]
        closest_real_faces.append(training_faces[int(np.argmin(distances))])

    figure, axes = plt.subplots(2, NUMBER_OF_NEW_FACES, figsize=(1.9 * NUMBER_OF_NEW_FACES, 4.6))
    for i in range(NUMBER_OF_NEW_FACES):
        axes[0, i].imshow(to_image(new_faces[i]), cmap="gray")
        axes[0, i].set_title(f"New face {i + 1}", fontsize=9)
        axes[1, i].imshow(to_image(closest_real_faces[i]), cmap="gray")
        axes[1, i].set_title("Closest real face", fontsize=9)
    for axis in axes.flatten():
        axis.axis("off")
    figure.suptitle(f"New faces from the {name} face space ({K} eigenfaces)")
    figure.tight_layout()
    figure.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close(figure)
    print(f"Saved {NUMBER_OF_NEW_FACES} new {name} faces to '{OUTPUT_DIR}/{filename}'")


human_faces = load_training_faces(HUMAN_DIR, crop_human_to_square)
cat_faces = load_training_faces(CAT_DIR, shrink_cat_to_size)

make_new_faces(human_faces, "human", "1_new_human_faces.png")
make_new_faces(cat_faces, "cat", "2_new_cat_faces.png")
make_new_faces(np.vstack([human_faces, cat_faces]), "shared human + cat", "3_new_shared_faces.png")
