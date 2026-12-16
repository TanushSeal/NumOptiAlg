import os
import sys
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = sys.argv[1] if len(sys.argv) > 1 else "att_faces"
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "output"
TEST_IMAGE_NAME = "10.pgm"
NUMBER_OF_EIGENFACES_TO_KEEP = 50


def read_pgm(path):
    with open(path, "rb") as file:
        magic_number = file.readline().strip()
        assert magic_number == b"P5"
        width, height = [int(value) for value in file.readline().split()]
        max_value = int(file.readline())
        assert max_value == 255
        pixels = np.frombuffer(file.read(), dtype=np.uint8)
    return pixels.reshape(height, width)


def image_to_vector(image):
    return image.flatten().astype(float)


def vector_to_image(vector):
    return vector.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)


def save_image_grid(images, titles, filename, columns=5, true_brightness=False):
    rows = int(np.ceil(len(images) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2.6 * rows))
    for axis in np.array(axes).flatten():
        axis.axis("off")
    for axis, image, title in zip(np.array(axes).flatten(), images, titles):
        axis.imshow(image, cmap="gray", vmin=0 if true_brightness else None, vmax=255 if true_brightness else None)
        axis.set_title(title, fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close(figure)


os.makedirs(OUTPUT_DIR, exist_ok=True)


# Step 1: Load the faces and split them into a training set and a test set
#         (one image per person, 10.pgm, is held out for testing)

training_faces = []
training_labels = []
test_faces = []
test_labels = []

for person in sorted(os.listdir(DATASET_DIR)):
    person_dir = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    for image_name in sorted(os.listdir(person_dir)):
        face = image_to_vector(read_pgm(os.path.join(person_dir, image_name)))
        if image_name == TEST_IMAGE_NAME:
            test_faces.append(face)
            test_labels.append(person)
        else:
            training_faces.append(face)
            training_labels.append(person)

IMAGE_HEIGHT, IMAGE_WIDTH = read_pgm(os.path.join(DATASET_DIR, person, TEST_IMAGE_NAME)).shape

training_faces = np.array(training_faces)
test_faces = np.array(test_faces)

number_of_training_faces, number_of_pixels = training_faces.shape
print(f"Training faces: {number_of_training_faces}")
print(f"Test faces:     {len(test_faces)}")
print(f"Pixels per face: {number_of_pixels}")


# Step 2: Compute the average face

average_face = np.zeros(number_of_pixels)
for face in training_faces:
    average_face += face
average_face /= number_of_training_faces

save_image_grid([vector_to_image(average_face)], ["Average face"], "1_average_face.png", columns=1)


# Step 3: Subtract the average face from every training face

centered_faces = np.zeros_like(training_faces)
for i in range(number_of_training_faces):
    centered_faces[i] = training_faces[i] - average_face

A = centered_faces.T


# Step 4: Compute the small matrix L = A^T A instead of the huge covariance C = A A^T
#         C would be (pixels x pixels) = 10304 x 10304
#         L is only (faces x faces)   =   360 x 360
#         If v is an eigenvector of L, then A v is an eigenvector of C with the same eigenvalue

L = A.T @ A
print(f"Size of A: {A.shape},  size of L = A^T A: {L.shape}")


# Step 5: Find the eigenvalues and eigenvectors of L, sorted from largest to smallest

eigenvalues, eigenvectors_of_L = np.linalg.eigh(L)

order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors_of_L = eigenvectors_of_L[:, order]


# Step 6: Turn the eigenvectors of L into eigenfaces (eigenvectors of C) and normalise them

eigenfaces = []
for i in range(number_of_training_faces):
    eigenface = A @ eigenvectors_of_L[:, i]
    eigenface = eigenface / np.linalg.norm(eigenface)
    eigenfaces.append(eigenface)
eigenfaces = np.array(eigenfaces)

save_image_grid(
    [vector_to_image(eigenfaces[i]) for i in range(20)],
    [f"Eigenface {i + 1}" for i in range(20)],
    "2_eigenfaces.png",
)


# Step 7: Keep only the most important eigenfaces

explained_variance = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance)

K = NUMBER_OF_EIGENFACES_TO_KEEP
top_eigenfaces = eigenfaces[:K]
print(f"Keeping {K} eigenfaces, which explain {cumulative_variance[K - 1] * 100:.1f}% of the variance")

figure, axis = plt.subplots(figsize=(7, 4))
axis.plot(np.arange(1, len(cumulative_variance) + 1), cumulative_variance * 100)
axis.axvline(K, color="red", linestyle="--", label=f"K = {K}")
axis.set_xlabel("Number of eigenfaces")
axis.set_ylabel("Variance explained (%)")
axis.legend()
figure.tight_layout()
figure.savefig(os.path.join(OUTPUT_DIR, "3_variance_explained.png"))
plt.close(figure)


# Step 8: Describe every training face by its weights (its coordinates in "face space")

def project_onto_face_space(face):
    weights = np.zeros(K)
    for k in range(K):
        weights[k] = np.dot(top_eigenfaces[k], face - average_face)
    return weights


def reconstruct_from_weights(weights):
    face = average_face.copy()
    for k in range(K):
        face += weights[k] * top_eigenfaces[k]
    return face


training_weights = np.array([project_onto_face_space(face) for face in training_faces])


# Step 9: Recognise each test face by finding the training face with the closest weights

correct = 0
predictions = []
mistakes = []
for i, (test_face, true_label) in enumerate(zip(test_faces, test_labels)):
    test_weights = project_onto_face_space(test_face)

    distances = []
    for weights in training_weights:
        distances.append(np.linalg.norm(test_weights - weights))

    closest = int(np.argmin(distances))
    predicted_label = training_labels[closest]
    predictions.append(closest)

    if predicted_label == true_label:
        correct += 1
    else:
        print(f"  Mistake: {true_label} was recognised as {predicted_label}")
        same_person = [j for j in range(number_of_training_faces) if training_labels[j] == true_label]
        closest_same_person = min(same_person, key=lambda j: distances[j])
        mistakes.append((i, closest, closest_same_person, distances[closest], distances[closest_same_person]))

accuracy = correct / len(test_faces)
print(f"Recognition accuracy: {correct}/{len(test_faces)} = {accuracy * 100:.1f}%")


# Step 10: Visualise the results

images = []
titles = []
for i in range(8):
    test_face = test_faces[i]
    reconstruction = reconstruct_from_weights(project_onto_face_space(test_face))
    match = training_faces[predictions[i]]
    images += [vector_to_image(test_face), vector_to_image(reconstruction), vector_to_image(match)]
    titles += [f"Test: {test_labels[i]}", f"Reconstructed (K={K})", f"Match: {training_labels[predictions[i]]}"]

save_image_grid(images, titles, "4_test_results.png", columns=6)

images = []
titles = []
for i, wrong_match, right_match, wrong_distance, right_distance in mistakes:
    reconstruction = reconstruct_from_weights(project_onto_face_space(test_faces[i]))
    images += [vector_to_image(test_faces[i]), vector_to_image(reconstruction),
               vector_to_image(training_faces[wrong_match]), vector_to_image(training_faces[right_match])]
    titles += [f"Test: {test_labels[i]}", f"Reconstructed (K={K})",
               f"Wrong match: {training_labels[wrong_match]}\ndistance {wrong_distance:.0f}",
               f"Closest {test_labels[i]}\ndistance {right_distance:.0f}"]

if mistakes:
    save_image_grid(images, titles, "5_mistakes.png", columns=4, true_brightness=True)

print(f"Figures saved in '{OUTPUT_DIR}/'")
