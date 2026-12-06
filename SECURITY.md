# Security

This is research software and has not undergone a formal security review.

The training and export scripts load PyTorch checkpoints, which can execute arbitrary code through pickle. Load checkpoints only from sources you trust. No checkpoints are distributed with this repository.

Please do not attach simulation fields, checkpoints or credentials to public issues. To report a suspected exposure of restricted material, contact the repository owner privately.
