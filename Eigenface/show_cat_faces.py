import os
import numpy as np
import matplotlib.pyplot as plt

CAT_DIR = "cat_faces"
OUTPUT_FILE = "output_cats/0_prepared_cat_faces.png"
NUMBER_OF_CATS_TO_SHOW = 12
IMAGES_PER_CAT = 10


def read_pgm(path):
    with open(path, "rb") as file:
        assert file.readline().strip() == b"P5"
        width, height = [int(value) for value in file.readline().split()]
        assert int(file.readline()) == 255
        pixels = np.frombuffer(file.read(), dtype=np.uint8)
    return pixels.reshape(height, width)


cats = sorted(os.listdir(CAT_DIR))[:NUMBER_OF_CATS_TO_SHOW]

figure, axes = plt.subplots(len(cats), IMAGES_PER_CAT, figsize=(1.3 * IMAGES_PER_CAT, 1.4 * len(cats)))
for row, cat in enumerate(cats):
    for column in range(IMAGES_PER_CAT):
        axis = axes[row, column]
        axis.imshow(read_pgm(os.path.join(CAT_DIR, cat, f"{column + 1}.pgm")), cmap="gray", vmin=0, vmax=255)
        axis.set_xticks([])
        axis.set_yticks([])
        if column == IMAGES_PER_CAT - 1:
            for spine in axis.spines.values():
                spine.set_edgecolor("#f47230")
                spine.set_linewidth(3)
        else:
            for spine in axis.spines.values():
                spine.set_visible(False)
        if row == 0:
            axis.set_title("test" if column == IMAGES_PER_CAT - 1 else f"{column + 1}.pgm", fontsize=9)
    axes[row, 0].set_ylabel(cat, fontsize=9, rotation=0, ha="right", va="center")

figure.suptitle(f"Prepared cat faces: first {len(cats)} of {len(os.listdir(CAT_DIR))} cats (100 x 100, greyscale)\nOrange frame = 10.pgm, held out for testing")
figure.tight_layout()
figure.savefig(OUTPUT_FILE)
print(f"Saved '{OUTPUT_FILE}'")
