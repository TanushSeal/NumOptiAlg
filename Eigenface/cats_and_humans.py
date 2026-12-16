import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

HUMAN_DIR = "att_faces"
CAT_DIR = "cat_faces"
RAW_CAT_PHOTOS_DIR = "cat_photos_raw"
DETECTOR_FILE = "detectors/haarcascade_frontalcatface_extended.xml"
OUTPUT_DIR = "output_cats_and_humans"
SIZE = 92
K = 50
TEST_IMAGE_NAME = "10.pgm"
NUMBER_OF_BACKGROUND_PATCHES = 400

HUMAN_COLOR = "#257de0"
CAT_COLOR = "#f47230"
BACKGROUND_COLOR = "#00b894"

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
    # Give every image mean 0 and standard deviation 1, so that brightness and
    # contrast cannot tell humans and cats apart: only the shape of the face can.
    vector = image.flatten().astype(float)
    return (vector - vector.mean()) / vector.std()


def to_image(vector):
    return vector.reshape(SIZE, SIZE)


def load_dataset(dataset_dir, make_square):
    training, training_labels, test, test_labels = [], [], [], []
    for person in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, person)
        if not os.path.isdir(person_dir):
            continue
        for image_name in sorted(os.listdir(person_dir)):
            face = normalise(make_square(read_pgm(os.path.join(person_dir, image_name))))
            if image_name == TEST_IMAGE_NAME:
                test.append(face)
                test_labels.append(person)
            else:
                training.append(face)
                training_labels.append(person)
    return np.array(training), training_labels, np.array(test), test_labels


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


def project(face, face_space):
    average_face, eigenfaces = face_space
    return eigenfaces @ (face - average_face)


def reconstruct(face, face_space):
    average_face, eigenfaces = face_space
    weights = project(face, face_space)
    return average_face + eigenfaces.T @ weights


def distance_from_face_space(face, face_space):
    error = face - reconstruct(face, face_space)
    return np.sqrt(np.mean(error ** 2))


def save_image_grid(images, titles, filename, columns):
    rows = int(np.ceil(len(images) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(1.9 * columns, 2.2 * rows))
    for axis in np.array(axes).flatten():
        axis.axis("off")
    for axis, image, title in zip(np.array(axes).flatten(), images, titles):
        axis.imshow(image, cmap="gray")
        axis.set_title(title, fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close(figure)


def cut_background_patches():
    detector = cv2.CascadeClassifier(DETECTOR_FILE)
    photo_paths = []
    for cat in sorted(os.listdir(RAW_CAT_PHOTOS_DIR)):
        for photo_name in sorted(os.listdir(os.path.join(RAW_CAT_PHOTOS_DIR, cat))):
            photo_paths.append(os.path.join(RAW_CAT_PHOTOS_DIR, cat, photo_name))
    rng.shuffle(photo_paths)

    patches = []
    for path in photo_paths:
        photo = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        scale = 400 / photo.shape[1]
        photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        faces = detector.detectMultiScale(photo, scaleFactor=1.05, minNeighbors=3, minSize=(60, 60))
        if len(faces) == 0:
            continue
        face_x, face_y, face_w, face_h = max(faces, key=lambda face: face[2] * face[3])

        for attempt in range(20):
            size = int(rng.integers(60, 140))
            x = int(rng.integers(0, photo.shape[1] - size))
            y = int(rng.integers(0, photo.shape[0] - size))
            overlaps_face = x < face_x + face_w and face_x < x + size and y < face_y + face_h and face_y < y + size
            if not overlaps_face:
                patches.append(normalise(cv2.resize(photo[y:y + size, x:x + size], (SIZE, SIZE))))
                break

        if len(patches) == NUMBER_OF_BACKGROUND_PATCHES:
            break
    return np.array(patches)


# Step 1: Load both datasets at the same size (92 x 92) and normalise every image

human_training, human_training_labels, human_test, human_test_labels = load_dataset(HUMAN_DIR, crop_human_to_square)
cat_training, cat_training_labels, cat_test, cat_test_labels = load_dataset(CAT_DIR, shrink_cat_to_size)
background_patches = cut_background_patches()

print(f"Humans:     {len(human_training)} training, {len(human_test)} test")
print(f"Cats:       {len(cat_training)} training, {len(cat_test)} test")
print(f"Background: {len(background_patches)} patches cut from the cat photos, away from the cat's face")


# Step 2: Build a human face space and a cat face space

human_space = build_face_space(human_training)
cat_space = build_face_space(cat_training)

save_image_grid(
    [to_image(human_space[0])] + [to_image(e) for e in human_space[1][:4]]
    + [to_image(cat_space[0])] + [to_image(e) for e in cat_space[1][:4]],
    ["Average human"] + [f"Human eigenface {i + 1}" for i in range(4)]
    + ["Average cat"] + [f"Cat eigenface {i + 1}" for i in range(4)],
    "0_two_face_spaces.png",
    columns=5,
)


# Experiment A: Rebuild each species with the OTHER species' eigenfaces

images, titles = [], []
for i in range(6):
    cat = cat_test[i]
    images += [to_image(cat), to_image(reconstruct(cat, cat_space)), to_image(reconstruct(cat, human_space))]
    titles += ["Cat (test)", "With cat eigenfaces", "With HUMAN eigenfaces"]
for i in range(6):
    human = human_test[i]
    images += [to_image(human), to_image(reconstruct(human, human_space)), to_image(reconstruct(human, cat_space))]
    titles += ["Human (test)", "With human eigenfaces", "With CAT eigenfaces"]

save_image_grid(images, titles, "A_cross_species_reconstruction.png", columns=6)

print()
print("Experiment A: average reconstruction error (lower = the face space explains the image better)")
print(f"  Human test faces with human eigenfaces: {np.mean([distance_from_face_space(f, human_space) for f in human_test]):.3f}")
print(f"  Human test faces with cat eigenfaces:   {np.mean([distance_from_face_space(f, cat_space) for f in human_test]):.3f}")
print(f"  Cat test faces with cat eigenfaces:     {np.mean([distance_from_face_space(f, cat_space) for f in cat_test]):.3f}")
print(f"  Cat test faces with human eigenfaces:   {np.mean([distance_from_face_space(f, human_space) for f in cat_test]):.3f}")


# Experiment B: "Is this a face?" - distance from the HUMAN face space
#               Only images the human face space has never seen are scored.

human_scores = np.array([distance_from_face_space(f, human_space) for f in human_test])
cat_scores = np.array([distance_from_face_space(f, human_space) for f in np.vstack([cat_training, cat_test])])
background_scores = np.array([distance_from_face_space(f, human_space) for f in background_patches])

figure, axis = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 1, 41)
axis.hist(human_scores, bins=bins, density=True, color=HUMAN_COLOR, alpha=0.7, edgecolor="white", label=f"Unseen human faces ({len(human_scores)})")
axis.hist(cat_scores, bins=bins, density=True, color=CAT_COLOR, alpha=0.7, edgecolor="white", label=f"Cat faces ({len(cat_scores)})")
axis.hist(background_scores, bins=bins, density=True, color=BACKGROUND_COLOR, alpha=0.7, edgecolor="white", label=f"Background patches ({len(background_scores)})")
axis.set_xlabel("Distance from the human face space (RMS reconstruction error)")
axis.set_ylabel("Share of images (density)")
axis.set_title(f"How well do {K} human eigenfaces explain each kind of image?")
axis.spines[["top", "right"]].set_visible(False)
axis.legend(frameon=False)
figure.tight_layout()
figure.savefig(os.path.join(OUTPUT_DIR, "B_is_this_a_face_histogram.png"))
plt.close(figure)

images, titles = [], []
for name, group, scores in [("Human", human_test, human_scores), ("Cat", cat_test, cat_scores[-len(cat_test):]), ("Background", background_patches, background_scores)]:
    for i in range(4):
        images += [to_image(group[i]), to_image(reconstruct(group[i], human_space))]
        titles += [name, f"Rebuilt, error {scores[i]:.2f}"]
save_image_grid(images, titles, "B_is_this_a_face_examples.png", columns=8)

threshold = np.percentile(human_scores, 95)
print()
print("Experiment B: distance from the human face space")
print(f"  Unseen humans:      median {np.median(human_scores):.3f}  (range {human_scores.min():.3f} - {human_scores.max():.3f})")
print(f"  Cats:               median {np.median(cat_scores):.3f}  (range {cat_scores.min():.3f} - {cat_scores.max():.3f})")
print(f"  Background patches: median {np.median(background_scores):.3f}  (range {background_scores.min():.3f} - {background_scores.max():.3f})")
print(f"  Rule 'it is a human face if the error is below {threshold:.3f}' (keeps 95% of humans) accepts:")
print(f"    {np.mean(cat_scores < threshold) * 100:.1f}% of cats, {np.mean(background_scores < threshold) * 100:.1f}% of background patches")


# Experiment C: One shared face space for humans AND cats

shared_space = build_face_space(np.vstack([human_training, cat_training]))

figure, axis = plt.subplots(figsize=(4, 4.4))
axis.imshow(to_image(shared_space[0]), cmap="gray")
axis.set_title(f"Average face\n{len(human_training)} humans + {len(cat_training)} cats", fontsize=11)
axis.axis("off")
figure.tight_layout()
figure.savefig(os.path.join(OUTPUT_DIR, "C_shared_average_face.png"))
plt.close(figure)

all_humans = np.vstack([human_training, human_test])
all_cats = np.vstack([cat_training, cat_test])
human_weights = np.array([project(f, shared_space) for f in all_humans])
cat_weights = np.array([project(f, shared_space) for f in all_cats])

save_image_grid(
    [to_image(shared_space[0])] + [to_image(e) for e in shared_space[1][:9]],
    ["Shared average"] + [f"Shared eigenface {i + 1}" for i in range(9)],
    "C_shared_eigenfaces.png",
    columns=5,
)

figure, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(human_weights[:, 0], human_weights[:, 1], s=14, color=HUMAN_COLOR, alpha=0.7, edgecolors="white", linewidths=0.5, label="Humans")
axes[0].scatter(cat_weights[:, 0], cat_weights[:, 1], s=14, color=CAT_COLOR, alpha=0.7, edgecolors="white", linewidths=0.5, label="Cats")
axes[0].set_xlabel("Weight on shared eigenface 1")
axes[0].set_ylabel("Weight on shared eigenface 2")
axes[0].set_title("Every image, placed by its first two weights")
axes[0].legend(frameon=False)

bins = np.linspace(min(human_weights[:, 0].min(), cat_weights[:, 0].min()), max(human_weights[:, 0].max(), cat_weights[:, 0].max()), 41)
axes[1].hist(human_weights[:, 0], bins=bins, color=HUMAN_COLOR, alpha=0.7, edgecolor="white", label="Humans")
axes[1].hist(cat_weights[:, 0], bins=bins, color=CAT_COLOR, alpha=0.7, edgecolor="white", label="Cats")
axes[1].set_xlabel("Weight on shared eigenface 1")
axes[1].set_ylabel("Number of images")
axes[1].set_title("Eigenface 1 alone")
axes[1].legend(frameon=False)
for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(os.path.join(OUTPUT_DIR, "C_shared_face_space.png"))
plt.close(figure)


def best_single_threshold_accuracy(human_values, cat_values):
    best = 0
    for threshold in np.concatenate([human_values, cat_values]):
        humans_below = np.mean(human_values <= threshold)
        cats_above = np.mean(cat_values > threshold)
        accuracy = (humans_below * len(human_values) + cats_above * len(cat_values)) / (len(human_values) + len(cat_values))
        best = max(best, accuracy, 1 - accuracy)
    return best


print()
print("Experiment C: one face space for both species")
for k in range(5):
    accuracy = best_single_threshold_accuracy(human_weights[:, k], cat_weights[:, k])
    print(f"  Telling human from cat using only the weight on eigenface {k + 1}: best accuracy {accuracy * 100:.1f}%")


# Experiment C, continued: recognise all 80 individuals (40 people + 40 cats) in the shared face space,
#                          exactly like Step 9 of eigenfaces.py: nearest training face by Euclidean distance

shared_training_labels = human_training_labels + cat_training_labels
shared_training_weights = np.vstack([human_weights[:len(human_training)], cat_weights[:len(cat_training)]])
shared_test_faces = np.vstack([human_test, cat_test])
shared_test_labels = human_test_labels + cat_test_labels

correct_identity = {"human": 0, "cat": 0}
correct_species = {"human": 0, "cat": 0}
for test_face, true_label in zip(shared_test_faces, shared_test_labels):
    test_weights = project(test_face, shared_space)
    distances = [np.linalg.norm(test_weights - weights) for weights in shared_training_weights]
    predicted_label = shared_training_labels[int(np.argmin(distances))]

    species = "cat" if true_label.startswith("cat") else "human"
    predicted_species = "cat" if predicted_label.startswith("cat") else "human"
    correct_identity[species] += predicted_label == true_label
    correct_species[species] += predicted_species == species
    if predicted_label != true_label:
        print(f"  Mistake: {true_label} was recognised as {predicted_label}")

print(f"  Identity accuracy, humans: {correct_identity['human']}/{len(human_test)}")
print(f"  Identity accuracy, cats:   {correct_identity['cat']}/{len(cat_test)}")
print(f"  Identity accuracy, all:    {sum(correct_identity.values())}/{len(shared_test_faces)} = {sum(correct_identity.values()) / len(shared_test_faces) * 100:.1f}%")
print(f"  Species accuracy (was the nearest face the right species?): {sum(correct_species.values())}/{len(shared_test_faces)}")

print()
print(f"Figures saved in '{OUTPUT_DIR}/'")
