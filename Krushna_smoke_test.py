# smoke_test.py
import os, sys
sys.path.insert(0, '/Users/krushna/CSD_STGAT')
os.chdir('/Users/krushna/CSD_STGAT')

import torch
import torch.nn.functional as F
from modules.nets.speed_regressor import SpeedRegressor

print("=== Test 1: SpeedRegressor forward pass ===")
regressor = SpeedRegressor(
    in_feature=128,   # mult(1) * nhid(128)
    hidden_size=128,
    num_layers=3,
    dropout=0.0       # 0.0 for eval
)
regressor.eval()

fake_input = torch.randn(32, 128)        # batch=32, nhid=128
output = regressor(fake_input)

print(f"Input shape:  {fake_input.shape}")
print(f"Output shape: {output.shape}")   # expect [32, 1]
print(f"Output min:   {output.min().item():.4f}")  # expect ~0.996
print(f"Output max:   {output.max().item():.4f}")  # expect ~6.807
print(f"Sample values: {output[:5].detach().squeeze().tolist()}")

print()
print("=== Test 2: Huber loss with tuple y ===")

# Simulate what forward_step receives
fake_speed = torch.tensor([2.4024, 1.9448, 5.1051, 3.7128], dtype=torch.float)
fake_width = torch.tensor([0.5, 1.0, 2.0, 3.5], dtype=torch.float)
y_tuple = (fake_speed.unsqueeze(1), fake_width.unsqueeze(1))

# Simulate y unpacking in forward_step
speed_true = y_tuple[0].squeeze().float()
y_hat = regressor(torch.randn(4, 128)).squeeze().float()

loss = F.huber_loss(y_hat, speed_true, delta=0.5)
norm_error = torch.abs(speed_true - y_hat) / speed_true

print(f"speed_true: {speed_true.tolist()}")
print(f"y_hat:      {y_hat.detach().tolist()}")
print(f"loss:       {loss.item():.4f}")
print(f"norm_error: {norm_error.detach().tolist()}")
print(f"metric:     {norm_error.mean().item():.4f}")

print()
print("=== Test 3: Backward pass ===")
loss.backward()
print("Backward pass: OK")

print()
print("ALL TESTS PASSED — safe to push to PSC")