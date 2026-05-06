import torch


class NegativeLogSumCriterion(torch.nn.Module):
    def __init__(self) -> None:
        super(NegativeLogSumCriterion, self).__init__()

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        clamped_tensor = torch.clamp(input_tensor, min=0.01)
        log_tensor = torch.log(clamped_tensor)
        sum_log = torch.sum(log_tensor)
        return -sum_log
