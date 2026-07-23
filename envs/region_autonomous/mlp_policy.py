from __future__ import annotations

import torch


class RegionAutonomousMLP(torch.nn.Module):
    def __init__(self, grid_shape: tuple[int, int, int] = (6, 16, 16), robot_dim: int = 38) -> None:
        super().__init__()
        input_dim = int(torch.tensor(grid_shape).prod().item()) + robot_dim
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 6),
            torch.nn.Tanh(),
        )

    def forward(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        grid = observation["grid"]
        robot = observation["robot"]
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
            robot = robot.unsqueeze(0)
        features = torch.cat((grid.flatten(start_dim=1), robot.flatten(start_dim=1)), dim=1)
        return self.network(features)


class SharedRegionRepairMLP(torch.nn.Module):
    """Shared encoder with separate normal-region and residual-repair heads."""

    def __init__(self, grid_shape: tuple[int, int, int] = (6, 16, 16), robot_dim: int = 38) -> None:
        super().__init__()
        input_dim = int(torch.tensor(grid_shape).prod().item()) + robot_dim
        self.trunk = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
        )
        self.region_head = torch.nn.Sequential(torch.nn.Linear(128, 6), torch.nn.Tanh())
        self.repair_head = torch.nn.Sequential(torch.nn.Linear(128, 6), torch.nn.Tanh())

    def forward(self, observation: dict[str, torch.Tensor], *, repair: bool = False) -> torch.Tensor:
        grid = observation["grid"]
        robot = observation["robot"]
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
            robot = robot.unsqueeze(0)
        features = torch.cat((grid.flatten(start_dim=1), robot.flatten(start_dim=1)), dim=1)
        latent = self.trunk(features)
        return self.repair_head(latent) if repair else self.region_head(latent)
