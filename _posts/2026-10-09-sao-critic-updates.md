---
layout: post
title: "In-Sample Bias in SAO's Critic Updates"
date: 2026-10-09 17:40:00 +0800
description: "Why a lower critic loss on the current rollout batch does not necessarily mean better value estimates for the actor."
thumbnail: /assets/img/blog/sao-critic-hero.jpg
og_image: /assets/img/blog/sao-critic-hero.jpg
tags: [Reinforcement Learning, LLM, PPO, Critic]
categories: [Research Notes]
related_posts: false
math: true
citation: true
toc:
  sidebar: left
---

<figure class="post-hero-art">
  <img src="{{ '/assets/img/blog/sao-critic-hero.jpg' | relative_url }}" alt="Overhead watercolor study contrasting a straight undisturbed channel with an inward-coiling terracotta spiral basin">
</figure>

Value-estimation error and critic lag are well-known bottlenecks in long-horizon LLM reinforcement learning, motivating a line of value-optimization studies such as VinePPO ([Kazemnejad et al., 2024](#ref-vineppo)), VC-PPO ([Yuan et al., 2025](#ref-vc-ppo)), and VAPO ([Yue et al., 2025](#ref-vapo)). Single-Rollout Asynchronous Optimization (SAO; [Hou et al., 2026](#ref-sao)), used in the agentic RL pipeline of GLM-5.2, likewise attributes part of actor-critic instability to inaccurate value estimates and the resulting noisy advantages. Under its “Faster Value Update than Policy” design, the critic takes $$K > 1$$ gradient updates per policy update ($$K = 2$$ in its experiments) so that the value network can adapt to the current policy before its estimates are used to compute advantages.

That motivation naturally suggests a critic-first ordering on each rollout batch: update the critic $$K$$ times on the newly collected trajectories, then run an additional forward pass with the updated critic on those same trajectories to form advantages for the actor. Examining this critic-first ordering on a fixed batch shows that lowering the empirical critic loss does not produce better value estimates on the very trajectories just fitted.

## Old values vs. post-update values in PPO

<figure>
  <img class="diagram-light" src="{{ '/assets/img/blog/ppo-independent-updates.png' | relative_url }}" alt="PPO data flow: old actor rollout, critic forward pass, independent actor and critic updates, and new actor rollout." style="width: 100%; height: auto;">
  <figcaption>A schematic PPO training pipeline, omitting details outside the scope of this discussion.</figcaption>
</figure>

In the standard PPO data flow ([Schulman et al., 2017](#ref-ppo)) shown above, the old actor generates a batch of trajectories and the critic runs a single forward pass on them before any parameter update. The resulting pre-update predictions $$V_{\phi_{\mathrm{old}}}(s_t)$$ serve both to construct regression targets for the critic and to compute advantages for the actor; the actor and critic updates then proceed independently from those cached values.

Under the critic-first ordering, one instead updates $$\phi_{\mathrm{old}} \to \phi_{\mathrm{new}}$$ on the batch first and re-evaluates $$V_{\phi_{\mathrm{new}}}(s_t)$$ on the same trajectories before updating the actor. Intuitively, $$V_{\phi_{\mathrm{new}}}$$ might look more accurate because the critic has already lowered its loss on this batch. To see why that intuition breaks down, we need to look at what the critic loss actually estimates.

## What the critic loss actually targets

Let $$s_t$$ denote the token prefix (prompt plus preceding tokens) before action $$a_t$$. For a Monte Carlo target, the realized discounted return from step $$t$$ is

$$
G_t := \sum_{k=t}^{T-1}\gamma^{k-t} r_k,
$$

while the quantity we want the critic to predict is its conditional expectation,

$$
V^\pi(s_t) := \mathbb{E}_\pi[G_t \mid s_t].
$$

For square-integrable returns, the conditional expectation is the $$L^2$$ projection characterized by

$$
V^\pi(s_t)
= \underset{v \in \mathbb{R}}{\arg\min}\;
\mathbb{E}_\pi\!\left[(G_t - v)^2 \mid s_t\right],
$$

which motivates the population critic objective

$$
\mathcal{L}_{\mathrm{Critic}}(\phi)
:= \mathbb{E}_\pi\!\left[(G_t - V_\phi(s_t))^2\right].
$$

Crucially, $$V^\pi(s_t)$$ is recovered by minimizing the **expected** squared error over the conditional distribution of continuations from $$s_t$$. Any finite rollout batch, however, provides only realized sample paths rather than that expectation.

## In-sample fitting vs. unbiased advantage estimation

Repeatedly updating the critic on a fixed rollout batch drives down the empirical MSE on those realized returns, which can pull $$V_{\phi_{\mathrm{new}}}$$ away from $$V^\pi$$ rather than toward it. Consider the undiscounted terminal-reward Monte Carlo setting ($$\lambda = 1$$, $$\gamma = 1$$, zero intermediate rewards, and terminal reward $$R$$), where $$G_t = R$$ at every position along a trajectory. A sufficiently expressive critic trained on that batch minimizes empirical MSE by interpolating

$$
V_{\phi_{\mathrm{new}}}(s_t) \approx R
$$

at every sampled prefix $$s_t$$. Yet the realized outcome $$R$$ of a single continuation is not the conditional expected reward $$\mathbb{E}_\pi[R \mid s_t]$$; memorizing the realization does not estimate the true value function.

Reusing $$V_{\phi_{\mathrm{new}}}$$ to compute advantages on the same batch creates two tightly linked failure modes:

- **Advantage collapse.** As already pointed out in the GAE paper ([Schulman et al., 2015](#ref-gae)), which explicitly computes advantages using pre-update value estimates, overfitting the current batch shrinks the TD residual $$\delta_t = r_t + \gamma V_{\phi_{\mathrm{new}}}(s_{t+1}) - V_{\phi_{\mathrm{new}}}(s_t)$$—and likewise the Monte Carlo residual $$R - V_{\phi_{\mathrm{new}}}(s_t)$$—systematically toward zero, attenuating the policy-gradient signal.
- **Loss of baseline unbiasedness.** A state-value baseline $$b(s_t)$$ leaves the expected policy gradient unbiased because $$\mathbb{E}_\pi[b(s_t)\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_t] = b(s_t)\,\mathbb{E}_\pi[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_t] = 0$$ ([Williams, 1992](#ref-reinforce); [Sutton et al., 1999](#ref-sutton-pg)), which requires $$b(s_t)$$ to depend only on the prefix $$s_t$$. Once $$\phi_{\mathrm{new}}$$ has been updated using the current trajectory's realized return $$G_t$$, $$V_{\phi_{\mathrm{new}}}(s_t)$$ depends on the sampled continuation $$a_{t:T-1}$$ of that very trajectory, introducing correlation with the score function and biasing the gradient estimate—the same leakage pitfall analyzed for action-dependent baselines ([Tucker et al., 2018](#ref-tucker-mirage)).

A lower critic loss on the current batch therefore measures in-sample fit rather than accuracy of conditional-expectation estimates. Without fresh rollouts, using the updated critic to score the very trajectories it just fitted trades genuine value estimation for in-sample leakage; aligning the critic with the updated policy instead requires updating it for subsequent rollouts (e.g., via an actor-then-critic update order as in PACT; [Fu et al., 2026](#ref-pact)).

## References

1. <span id="ref-vineppo"></span>Amirhossein Kazemnejad et al. **VinePPO: Refining Credit Assignment in RL Training of LLMs.** 2024. [arXiv:2410.01679](https://arxiv.org/abs/2410.01679).

2. <span id="ref-vc-ppo"></span>Yufeng Yuan et al. **What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret.** 2025. [arXiv:2503.01491](https://arxiv.org/abs/2503.01491).

3. <span id="ref-vapo"></span>Yu Yue et al. **VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks.** 2025. [arXiv:2504.05118](https://arxiv.org/abs/2504.05118).

4. <span id="ref-sao"></span>Zhenyu Hou, Yujiang Li, Jie Tang, and Yuxiao Dong. **Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning.** 2026. [arXiv:2607.07508](https://arxiv.org/abs/2607.07508).

5. <span id="ref-ppo"></span>John Schulman et al. **Proximal Policy Optimization Algorithms.** 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

6. <span id="ref-gae"></span>John Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** 2015. [arXiv:1506.02438](https://arxiv.org/abs/1506.02438).

7. <span id="ref-reinforce"></span>Ronald J. Williams. **Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.** _Machine Learning_, 8, 229–256, 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696).

8. <span id="ref-sutton-pg"></span>Richard S. Sutton, David McAllester, Satinder Singh, and Yishay Mansour. **Policy Gradient Methods for Reinforcement Learning with Function Approximation.** _Advances in Neural Information Processing Systems (NeurIPS)_, 12, 1057–1063, 1999. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html).

9. <span id="ref-tucker-mirage"></span>George Tucker et al. **The Mirage of Action-Dependent Baselines in Reinforcement Learning.** 2018. [arXiv:1802.10031](https://arxiv.org/abs/1802.10031).

10. <span id="ref-pact"></span>Jiayan Fu et al. **PACT: From Credit Assignment to Critic Alignment.** 2026. [arXiv:2609.26355](https://arxiv.org/abs/2609.26355).
