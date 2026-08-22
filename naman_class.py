"""
Shared code for the "naman" class extension: a linear probe trained on top of
a frozen ImageNet backbone's penultimate features, appended as a 1001st output.

Used by both train_naman_classifier.py (which trains the probe) and app.py
(which loads it for inference). Kept in one place so the two never drift.
"""

import torch
import torch.nn as nn


class AugmentedFC(nn.Module):
    """Drop-in replacement for a model's final `fc` layer. Wraps the original
    (frozen) classifier head and appends one extra logit computed by a small
    trainable linear "naman" head sharing the same input features — so the
    model's own forward() naturally returns [*original_1000_logits, naman_logit]
    with no hooks, no shared mutable state, and no thread-safety concerns
    under Flask's threaded=True.
    """

    def __init__(self, original_fc, naman_head):
        super().__init__()
        self.original_fc = original_fc
        self.naman_head = naman_head

    def forward(self, features):
        orig_logits = self.original_fc(features)
        naman_logit = self.naman_head(features)
        return torch.cat([orig_logits, naman_logit], dim=1)


def attach_naman_head(model, feature_dim, head_state_dict=None, device="cpu"):
    """Replace model.fc with an AugmentedFC exposing a 1001st "naman" class.
    Returns the naman_head module so its params can be addressed separately
    (e.g. for training, or to freeze at inference time)."""
    naman_head = nn.Linear(feature_dim, 1)
    if head_state_dict is not None:
        naman_head.load_state_dict(head_state_dict)
    naman_head.to(device)

    original_fc = model.fc
    model.fc = AugmentedFC(original_fc, naman_head)
    return naman_head
