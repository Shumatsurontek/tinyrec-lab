"""Script de test pour vérifier que le dataset se charge correctement."""
from data_loaders.sudoku import SudokuDataset


def test_dataset() -> None:
    print("Testing Sudoku dataset loader...")
    print("=" * 60)
    
    try:
        ds = SudokuDataset(split='train', max_samples=10)
        print(f"✓ Dataset loaded successfully: {len(ds)} samples")
        
        sample = ds[0]
        print(f"✓ Sample shape - x: {sample['x'].shape}, y: {sample['y'].shape}")
        print(f"✓ Sample x (first 10 values): {sample['x'][:10].tolist()}")
        print(f"✓ Sample y (rating class): {sample['y'].item()}")
        print("=" * 60)
        print("✓ All tests passed!")
        
    except RuntimeError as e:
        print("✗ Failed to load dataset")
        print("=" * 60)
        print(str(e))
        print("=" * 60)
        print("\nPlease run: uv run huggingface-cli login")
        print("Then paste your Hugging Face token.")
        print("\nGet a token at: https://huggingface.co/settings/tokens")
        return
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        raise


if __name__ == '__main__':
    test_dataset()

