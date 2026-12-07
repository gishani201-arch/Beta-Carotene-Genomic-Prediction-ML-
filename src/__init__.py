# Pre-initialize PyTorch to prevent OpenMP DLL conflicts on Windows
try:
    import torch
except Exception:
    pass
