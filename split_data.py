import os
from sklearn.model_selection import train_test_split
import random

# --- Configuration ---
# Set the root directory where you combined all your 'real' and 'fake' folders.
ROOT_DATA_DIR = "C:/Users/abdul/OneDrive - National University of Sciences & Technology/Desktop/EnvSDD-main/EnvSDD-main/selected"
VAL_SIZE = 0.22  # Using your original 22% validation size
RANDOM_SEED = 42  # For reproducible splits


def create_random_split(root_dir, val_size, seed):
    """
    Collects all file paths, creates labels, and performs a random, stratified split.
    """
    all_files = []
    all_labels = []

    # Get file paths and labels
    for class_name in ['real', 'fake']:
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"Warning: Directory not found: {class_dir}")
            continue

        label = 0 if class_name == 'real' else 1

        # Collect full paths for all files in this class directory
        files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)
                 if f.endswith(('.wav', '.flac', '.mp3'))]  # Check for common audio extensions

        all_files.extend(files)
        all_labels.extend([label] * len(files))

    if not all_files:
        raise RuntimeError(f"No audio files found in {root_dir}. Check the path and file extensions.")

    print(f"Found a total of {len(all_files)} audio files.")

    # Perform a stratified split
    # 'stratify=all_labels' ensures the ratio of 'real' to 'fake' is the same
    # in both the training and validation sets.
    train_files, val_files, train_labels, val_labels = train_test_split(
        all_files,
        all_labels,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=all_labels
    )

    print(f"--- Split Results ---")
    print(f"Training Samples: {len(train_files)}")
    print(f"Validation Samples: {len(val_files)}")
    print(f"Train Real/Fake Ratio: {sum(train_labels)}/{len(train_labels) - sum(train_labels)}")
    print(f"Val Real/Fake Ratio: {sum(val_labels)}/{len(val_labels) - sum(val_labels)}")

    return train_files, val_files


def save_file_list(file_list, filename):
    """Saves the list of file paths to a text file."""
    with open(filename, 'w') as f:
        for file_path in file_list:
            f.write(file_path + '\n')
    print(f"Saved file paths to: {filename}")


if __name__ == "__main__":
    train_files, val_files = create_random_split(ROOT_DATA_DIR, VAL_SIZE, RANDOM_SEED)

    # Save the new file lists for use in your PyTorch DataLoader setup
    save_file_list(train_files, "new_train_files.txt")
    save_file_list(val_files, "new_val_files.txt")