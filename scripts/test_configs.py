"""Test script for loading and validating configuration files."""

from pathlib import Path
from src.config import load_config, print_config

def test_config_file(config_path: str):
    """Load and display a config file."""
    print(f"\n{'='*70}")
    print(f"Loading: {config_path}")
    print('='*70)

    try:
        config = load_config(config_path)
        print(f"✅ Config loaded successfully!")

        # Validate
        errors = config.validate()
        if errors:
            print(f"❌ Validation errors:")
            for err in errors:
                print(f"  - {err}")
        else:
            print(f"✅ Config is valid!")

        # Print config details
        print(f"\nModel: {config.model.name}")
        print(f"Connector type: {config.connectors.type}")
        print(f"Connector strategy: {config.connectors.strategy}")
        print(f"Skip distance: {config.connectors.skip_distance}")
        print(f"Dataset: {config.data.dataset}")
        print(f"Learning rate: {config.training.learning_rate}")
        print(f"Batch size: {config.training.batch_size}")
        print(f"Epochs: {config.training.epochs}")

        # Show connector details
        if config.connectors.strategy == "uniform":
            cfg = config.connectors.config
            if config.connectors.type == "lora":
                print(f"  LoRA rank: {cfg.rank}, alpha: {cfg.alpha}")
            elif config.connectors.type == "ffn":
                print(f"  FFN hidden_dim: {cfg.hidden_dim}, use_glu: {cfg.use_glu}")
            elif config.connectors.type == "transformer":
                print(f"  Transformer heads: {cfg.num_heads}, has_ffn: {cfg.has_ffn}")
        elif config.connectors.strategy == "mixed":
            print(f"  Mixed strategy with {len(config.connectors.layers)} layer ranges:")
            for layer_range in config.connectors.layers:
                print(f"    Layers {layer_range.start}-{layer_range.end}: {layer_range.type}")

        return True
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Test all example config files."""
    configs_dir = Path("configs/experiments")
    config_files = sorted(configs_dir.glob("aya_*.yaml"))

    print("\n" + "="*70)
    print("Testing all example configuration files")
    print("="*70)

    results = {}
    for config_file in config_files:
        success = test_config_file(str(config_file))
        results[config_file.name] = success

    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    for name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {name}")

    total = len(results)
    passed = sum(results.values())
    print(f"\nTotal: {passed}/{total} configs passed")

    if passed == total:
        print("\n🎉 All configurations are valid!")
    else:
        print(f"\n⚠️  {total - passed} configuration(s) failed")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
