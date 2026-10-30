#!/usr/bin/env python3
"""
Generate a simple test GGUF model for the upscaler library.
"""
import gguf
import numpy as np
import os


def create_test_model(output_path):
    """Create a minimal test model for testing."""
    writer = gguf.GGUFWriter(output_path, "test-upscaler")

    # Add metadata
    writer.add_uint32("upscaler.scale_factor", 2)
    writer.add_uint32("upscaler.input_channels", 3)
    writer.add_uint32("upscaler.output_channels", 3)
    writer.add_string("general.architecture", "custom")

    # Add a dummy tensor (1x1 conv for identity)
    # Shape: [out_channels, in_channels, kH, kW] = [3, 3, 1, 1]
    weight = np.eye(3, dtype=np.float32).reshape(3, 3, 1, 1)
    writer.add_tensor("conv.weight", weight)

    # Bias
    bias = np.zeros(3, dtype=np.float32)
    writer.add_tensor("conv.bias", bias)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Test model created at {output_path}")


if __name__ == "__main__":
    import sys
    output = sys.argv[1] if len(sys.argv) > 1 else "test_model.gguf"
    create_test_model(output)