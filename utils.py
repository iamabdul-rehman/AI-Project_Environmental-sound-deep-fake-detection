import torch
import os
import shutil  # <-- Added for file copying


def save_checkpoint(state, is_best, out_dir='results', filename='checkpoint.pt'):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)

    # Save the regular checkpoint (contains all keys: epoch, model_state_dict, etc.)
    torch.save(state, path)

    # FIX: If it is the best model, save the *full* state dictionary
    # OR, better yet, copy the already saved file.
    if is_best:
        best_path = os.path.join(out_dir, 'best_model.pt')
        # Use shutil.copyfile to ensure 'best_model.pt' is an identical copy
        # of the current full checkpoint, containing 'model_state_dict'.
        shutil.copyfile(path, best_path)
        print(f"⭐ New best model saved to {best_path}")


def load_model_weights(model, path, device='cpu'):
    # This function is fine and handles both cases (full dict or raw weights)
    # but the fix above makes test_validation.py use the first case.
    state = torch.load(path, map_location=device)

    # handle both full checkpoint and raw state_dict
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)
    return model