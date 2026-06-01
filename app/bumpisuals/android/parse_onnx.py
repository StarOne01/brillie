import onnx
import sys

try:
    model = onnx.load("../assets/models/best.onnx")
    print("Inputs:")
    for input in model.graph.input:
        print(f"  Name: {input.name}")
        shape = [dim.dim_value for dim in input.type.tensor_type.shape.dim]
        print(f"  Shape: {shape}")
        
    print("\nOutputs:")
    for output in model.graph.output:
        print(f"  Name: {output.name}")
        shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
        print(f"  Shape: {shape}")
except Exception as e:
    print(f"Failed to load ONNX model: {e}")
