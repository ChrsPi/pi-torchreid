import torch
import torch.nn as nn


class CrossEntropyLoss(nn.Module):
    r"""Cross entropy loss with label smoothing regularizer.

    Reference:
        Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR 2016.

    With label smoothing, the label :math:`y` for a class is computed by

    .. math::
        \begin{equation}
        (1 - \eps) \times y + \frac{\eps}{K},
        \end{equation}

    where :math:`K` denotes the number of classes and :math:`\eps` is a weight. When
    :math:`\eps = 0`, the loss function reduces to the normal cross entropy.

    Args:
        num_classes (int): number of classes. Not used, :math:`K` is the width of the predictions.
        eps (float, optional): weight. Default is 0.1.
        use_gpu (bool, optional): not used, the loss is computed on the device of its inputs.
        label_smooth (bool, optional): whether to apply label smoothing. Default is True.
    """

    def __init__(
        self,
        num_classes: int,
        eps: float = 0.1,
        use_gpu: bool = True,
        label_smooth: bool = True,
    ) -> None:
        super().__init__()
        self.eps = eps if label_smooth else 0.0

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs (torch.Tensor): prediction matrix (before softmax) with
                shape (batch_size, num_classes).
            targets (torch.LongTensor): ground truth labels with shape (batch_size).
                Each position contains the label index.
        """
        if inputs.dtype in (torch.float16, torch.bfloat16):
            inputs = inputs.float()  # on CUDA, cross_entropy rounds log-probabilities to the input dtype
        return nn.functional.cross_entropy(inputs, targets, label_smoothing=self.eps)
