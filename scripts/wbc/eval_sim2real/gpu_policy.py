"""Batched deployment actors on the same CUDA stream as MuJoCo Warp."""

import numpy as np
import onnx
import onnxruntime as ort
import torch


class OnnxActor:
  def __init__(self, path, groups, count, device):
    if "CUDAExecutionProvider" not in ort.get_available_providers():
      raise RuntimeError(
        "CUDA ONNX Runtime is missing. Run uv sync --locked or use --device cpu."
      )
    model = onnx.load(path)
    if [v.name for v in model.graph.input] != list(groups):
      raise ValueError("ONNX inputs differ from deployment metadata")
    # The exported MLP concatenates, splits and normalizes on the last axis.
    # Add a batch dimension in memory only. The robot still uses 1D vectors.
    for value in (*model.graph.input, *model.graph.output):
      dims = value.type.tensor_type.shape.dim
      if len(dims) != 1:
        raise ValueError("Expected unbatched ONNX vectors from scripts.wbc.export")
      dims.insert(0, onnx.TensorShapeProto.Dimension(dim_value=count))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    provider = {
      "device_id": device.index,
      "user_compute_stream": str(torch.cuda.current_stream(device).cuda_stream),
      "use_tf32": 0,
      "enable_cuda_graph": 1,
    }
    self.session = ort.InferenceSession(
      model.SerializeToString(),
      options,
      providers=[("CUDAExecutionProvider", provider)],
    )
    if self.session.get_providers()[0] != "CUDAExecutionProvider":
      raise RuntimeError(
        "ONNX CUDA initialization failed. Check CUDA or use --device cpu."
      )
    self.binding = self.session.io_binding()
    self.inputs = {}
    for item in self.session.get_inputs():
      x = torch.empty(item.shape, device=device, dtype=torch.float32)
      self.inputs[item.name] = x
      self.binding.bind_input(
        item.name, "cuda", device.index, np.float32, x.shape, x.data_ptr()
      )
    self.action = torch.empty(
      self.session.get_outputs()[0].shape, device=device, dtype=torch.float32
    )
    self.binding.bind_output(
      "action",
      "cuda",
      device.index,
      np.float32,
      self.action.shape,
      self.action.data_ptr(),
    )
    self.options = ort.RunOptions()
    self.options.add_run_config_entry("disable_synchronize_execution_providers", "1")

  def stage(self, obs):
    for key, x in self.inputs.items():
      x.copy_(obs[key])

  def run(self):
    self.session.run_with_iobinding(self.binding, self.options)
