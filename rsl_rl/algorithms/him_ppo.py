# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import HIMActorCritic, DisturberNetwork
from rsl_rl.storage import HIMRolloutStorage

class HIMPPO:
    actor_critic: HIMActorCritic
    def __init__(self,
                 actor_critic,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 use_spo=False,
                 # H-infinity parameters
                 use_hinf=False,
                 hinf_eta=1.0,
                 hinf_lambda_init=0.1,
                 hinf_lambda_lr=0.01,
                 hinf_lambda_max=10.0,
                 hinf_disturber_lr=1e-3,
                 hinf_disturber_clip=0.2,
                 hinf_max_force=100.0,
                 hinf_cost_gamma=0.99,
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        # Exclude estimator parameters — the estimator has its own optimizer
        estimator_params = set(self.actor_critic.estimator.parameters())
        self.policy_params = [p for p in self.actor_critic.parameters() if p not in estimator_params]
        self.optimizer = optim.Adam(self.policy_params, lr=learning_rate)
        self.transition = HIMRolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.use_spo = use_spo

        # H-infinity adversarial training
        self.use_hinf = use_hinf
        if self.use_hinf:
            self.hinf_eta = hinf_eta
            self.hinf_lambda = hinf_lambda_init
            self.hinf_lambda_lr = hinf_lambda_lr
            self.hinf_lambda_max = hinf_lambda_max
            self.hinf_disturber_clip = hinf_disturber_clip
            self.hinf_max_force = hinf_max_force
            self.hinf_cost_gamma = hinf_cost_gamma

            # Disturber uses privileged obs as input (same as critic)
            num_disturber_obs = self.actor_critic.critic[0].in_features
            self.disturber = DisturberNetwork(
                num_obs=num_disturber_obs,
                hidden_dims=[128, 64],
                max_force=hinf_max_force,
            ).to(self.device)
            self.disturber_optimizer = optim.Adam(self.disturber.parameters(), lr=hinf_disturber_lr)

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        self.storage = HIMRolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device)

    def test_mode(self):
        self.actor_critic.eval()
        if self.use_hinf:
            self.disturber.eval()

    def train_mode(self):
        self.actor_critic.train()
        if self.use_hinf:
            self.disturber.train()

    def act(self, obs, critic_obs):
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs

        # H-infinity: generate disturbance forces
        if self.use_hinf:
            self.transition.disturbance_forces = self.disturber.act(critic_obs).detach()
            self.transition.disturber_log_prob = self.disturber.get_log_prob(self.transition.disturbance_forces).detach()
            self.transition.cost_values = self.actor_critic.evaluate_cost(critic_obs).detach()

        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs):
        self.transition.next_critic_observations = next_critic_obs.clone()
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # H-infinity: compute costs from task rewards
        if self.use_hinf and 'task_rewards' in infos:
            task_rewards = infos['task_rewards'].to(self.device)
            # Cost = R_task_max - R_task (per step)
            self.transition.costs = (self.task_reward_max - task_rewards).clamp(min=0)

        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs):
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

        # Store last cost values for H-inf next_cost_values computation
        if self.use_hinf:
            last_cost_values = self.actor_critic.evaluate_cost(last_critic_obs).detach()
            self.storage._last_cost_values = last_cost_values.squeeze(-1)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_estimation_loss = 0
        mean_swap_loss = 0
        mean_entropy = 0
        mean_kl = 0
        mean_grad_norm = 0
        mean_ratio_deviation = 0
        mean_hinf_loss = 0
        mean_disturber_loss = 0
        mean_cost_value_loss = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
                (obs_batch, critic_obs_batch, actions_batch, next_critic_obs_batch,
                 target_values_batch, advantages_batch, returns_batch,
                 old_actions_log_prob_batch, old_mu_batch, old_sigma_batch,
                 costs_batch, disturbance_forces_batch, cost_values_batch,
                 next_cost_values_batch, old_disturber_log_prob_batch) = batch

                self.actor_critic.act(obs_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(critic_obs_batch)
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                kl_per_sample = None
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl_per_sample = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl_per_sample)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

                        mean_kl += kl_mean.item()

                #Estimator Update
                estimation_loss, swap_loss = self.actor_critic.estimator.update(obs_batch, next_critic_obs_batch)

                # Surrogate loss
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                advantages = torch.squeeze(advantages_batch)

                if self.use_spo:
                    # SPO: smooth quadratic penalty instead of hard clipping
                    surrogate_loss = -(
                        advantages * ratio -
                        torch.abs(advantages) * torch.pow(ratio - 1, 2) / (2 * self.clip_param)
                    ).mean()
                else:
                    surrogate = -advantages * ratio
                    surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                  1.0 + self.clip_param)
                    surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                # H-infinity: add constraint loss and cost value loss
                hinf_loss_val = 0.0
                cost_value_loss_val = 0.0
                if self.use_hinf:
                    # Cost value function loss (train V^cost)
                    cost_value_pred = self.actor_critic.evaluate_cost(critic_obs_batch)
                    cost_value_loss = (cost_value_pred - costs_batch.detach()).pow(2).mean()
                    cost_value_loss_val = cost_value_loss.item()

                    # L^Hinf = E[eta * ||d(s)||_2 - C(s) + V^cost(s) - V^cost(s')]
                    force_norms = disturbance_forces_batch.detach().norm(dim=-1, keepdim=True)
                    l_hinf = (self.hinf_eta * force_norms - costs_batch.detach()
                              + cost_values_batch.detach() - next_cost_values_batch.detach()).mean()
                    hinf_loss_val = l_hinf.item()

                    # Actor wants L^Hinf > 0, so we add lambda * L^Hinf to the maximization
                    # Since we minimize loss, subtract lambda * L^Hinf
                    loss = loss - self.hinf_lambda * l_hinf + self.value_loss_coef * cost_value_loss

                # Gradient step (actor + critic + cost_critic)
                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.policy_params, self.max_grad_norm)
                self.optimizer.step()

                # H-infinity: update disturber
                disturber_loss_val = 0.0
                if self.use_hinf:
                    # Disturber objective: maximize E[C(s) - eta * ||d(s)||_2]
                    # Using importance sampling with clipping
                    self.disturber(critic_obs_batch.detach())
                    new_disturber_log_prob = self.disturber.get_log_prob(disturbance_forces_batch.detach())
                    disturber_ratio = torch.exp(new_disturber_log_prob - torch.squeeze(old_disturber_log_prob_batch))

                    disturber_advantage = (costs_batch.detach() - self.hinf_eta * force_norms).squeeze()
                    disturber_surr = disturber_advantage * disturber_ratio
                    disturber_surr_clipped = disturber_advantage * torch.clamp(
                        disturber_ratio, 1.0 - self.hinf_disturber_clip, 1.0 + self.hinf_disturber_clip)
                    # Disturber maximizes, so we negate for minimization
                    disturber_loss = -torch.min(disturber_surr, disturber_surr_clipped).mean()
                    disturber_loss_val = disturber_loss.item()

                    self.disturber_optimizer.zero_grad()
                    disturber_loss.backward()
                    nn.utils.clip_grad_norm_(self.disturber.parameters(), self.max_grad_norm)
                    self.disturber_optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_estimation_loss += estimation_loss
                mean_swap_loss += swap_loss
                mean_entropy += entropy_batch.mean().item()
                mean_grad_norm += grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
                mean_ratio_deviation += torch.abs(ratio - 1).mean().item()
                mean_hinf_loss += hinf_loss_val
                mean_disturber_loss += disturber_loss_val
                mean_cost_value_loss += cost_value_loss_val

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_estimation_loss /= num_updates
        mean_swap_loss /= num_updates
        mean_entropy /= num_updates
        if self.desired_kl is not None and self.schedule == 'adaptive':
            mean_kl /= num_updates
        mean_grad_norm /= num_updates
        mean_ratio_deviation /= num_updates
        mean_hinf_loss /= num_updates
        mean_disturber_loss /= num_updates
        mean_cost_value_loss /= num_updates

        # H-infinity: update lambda and eta via dual gradient descent
        if self.use_hinf:
            # lambda update: lambda = lambda - alpha * L^Hinf
            # If L^Hinf > 0 (constraint satisfied), decrease lambda; if < 0, increase
            self.hinf_lambda = max(0.0, min(self.hinf_lambda_max,
                                            self.hinf_lambda - self.hinf_lambda_lr * mean_hinf_loss))

            # eta EMA update: eta = 0.9 * eta + 0.1 * (sum_costs / sum_force_norms)
            total_costs = self.storage.costs.sum().item()
            total_force_norms = self.storage.disturbance_forces.norm(dim=-1).sum().item()
            if total_force_norms > 1e-8:
                self.hinf_eta = 0.9 * self.hinf_eta + 0.1 * (total_costs / total_force_norms)

        self.storage.clear()

        return (mean_value_loss, mean_surrogate_loss, mean_estimation_loss, mean_swap_loss,
                mean_entropy, mean_kl, mean_grad_norm, mean_ratio_deviation,
                mean_hinf_loss, mean_disturber_loss, mean_cost_value_loss)
