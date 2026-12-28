"""Small PyTorch training workload for an NVIDIA worker."""
import torch

torch.manual_seed(42)
print(torch.cuda.get_device_name(0))
x = torch.randn(8192, 256, device='cuda')
y = x @ torch.randn(256, 16, device='cuda')
model = torch.nn.Linear(256, 16, device='cuda')
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
for epoch in range(100):
    optimizer.zero_grad()
    loss = (model(x) - y).square().mean()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f'epoch={epoch} mse={loss.item():.6f}')
