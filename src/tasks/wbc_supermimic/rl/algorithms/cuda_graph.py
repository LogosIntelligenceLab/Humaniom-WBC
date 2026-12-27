"""Record fixed-shape learner updates without capturing replay sampling."""

import torch


class CapturedUpdate:
  def __init__(self, update):
    self.update = update
    self.graph = None
    self._warmup = 3

  def __call__(self, batch):
    if self._warmup:
      # Warm up compilation and optimizer state on the stream used for capture.
      if self._warmup == 3:
        self._stream = torch.cuda.Stream(device=batch.device or batch["state"].device)
      current = torch.cuda.current_stream(self._stream.device)
      self._stream.wait_stream(current)
      with torch.cuda.stream(self._stream):
        result = self.update(batch)
      current.wait_stream(self._stream)
      self._warmup -= 1
      return result

    if self.graph is None:
      self._batch = batch.clone()
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=self._stream):
        self._result = self.update(self._batch)
    else:
      self._batch.update_(batch)
    # Capture records the update but does not execute it. Replay once per call.
    self.graph.replay()
    return self._result
