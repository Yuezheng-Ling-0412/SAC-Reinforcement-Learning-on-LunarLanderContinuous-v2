import random
import gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F
import time


class PolicyNetContinuous(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNetContinuous, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x))
        dist = Normal(mu, std)
        normal_sample = dist.rsample()  # 重采样
        action = torch.tanh(normal_sample)
        return action

class SAC_test:
    def __init__(self, state_dim, hidden_dim, action_dim, device):
        self.actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim).to(device)  # 策略网络
        self.device = device

    def take_action(self, state):
        with torch.no_grad():
            state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
            action = self.actor(state)[0]
            return action.squeeze().detach().cpu().numpy()


hidden_dim = 256
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
env_name = 'LunarLanderContinuous-v2'
env = gym.make(env_name)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

agent_test = SAC_test(state_dim, hidden_dim, action_dim, device)
agent_test.actor.load_state_dict(torch.load("SAC_LunarLander_Actor.pth", map_location=torch.device("cpu")))

for episode in range(10):
    state = env.reset()
    done = False
    total_reward = 0
    while not done:
        env.render()
        action = agent_test.take_action(state)
        state, reward, done, _ = env.step(action)
        total_reward += reward
        time.sleep(0.01)
    print(f"Episode {episode + 1}: Total Reward = {total_reward}")
env.close()