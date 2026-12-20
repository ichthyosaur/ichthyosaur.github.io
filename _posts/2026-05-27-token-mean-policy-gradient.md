---
layout: post
title: "Token-Mean Aggregation Is Asymptotically Unbiased"
date: 2026-05-27 12:00:00 +0800
description: "How the law of large numbers explains the asymptotic unbiasedness of token-mean aggregation, up to a positive gradient scale."
thumbnail: /assets/img/blog/token-mean-hero.jpg
og_image: /assets/img/blog/token-mean-hero.jpg
tags: [Reinforcement Learning, LLM, DAPO, GRPO]
categories: [Research Notes]
related_posts: false
math: true
citation: true
toc:
  sidebar: left
---

<figure class="post-hero-art">
  <img src="{{ '/assets/img/blog/token-mean-hero.jpg' | relative_url }}" alt="Isometric watercolor illustration of unequal-height stone columns balanced on a level fulcrum beam">
</figure>

In LLM reinforcement learning, token-averaged surrogate losses inherited from PPO ([Schulman et al., 2017](#ref-ppo)) typically choose between two reductions, a distinction that became acute in long-chain-of-thought reasoning with large rollout-length dispersion ([DeepSeek-AI, 2025](#ref-deepseek-r1)). The original GRPO objective uses `seq-mean-token-mean`: it averages token losses within each response first and then averages across responses ([Shao et al., 2024](#ref-grpo), Section 4.1). DAPO instead uses batch-level `token-mean`, summing token losses across all responses in the batch and dividing by the total number of tokens ([Yu et al., 2025](#ref-dapo), Section 3.3).

Because the total token count is random, a random denominator looks biased at first glance. Dividing numerator and denominator by the number of rollouts $$N$$, however, rewrites `token-mean` as the ratio of two i.i.d. sample averages. The law of large numbers then collapses this ratio to the expected policy gradient divided by the expected response length—a deterministic positive scalar that leaves the update direction intact. By contrast, placing the random factor $$1/L$$ inside the sample average converges to an expectation of ratios, which tilts the update direction whenever response length correlates with gradient contribution.

## Setup and the true policy gradient

Fix a prompt $$x$$ and policy parameter $$\theta$$. A sampled response $$\tau = (a_1, \dots, a_L)$$ of length $$L = \lvert\tau\rvert \ge 1$$ (including termination) has probability

$$
p_\theta(\tau \mid x) = \prod_{t=1}^{L} \pi_\theta(a_t \mid s_t),
$$

where $$s_t$$ denotes the prompt together with the preceding tokens. Our objective is the expected sequence reward

$$
J_x(\theta) := \mathbb{E}_{\tau \sim p_\theta(\cdot \mid x)}[R(\tau)],
$$

where the reward has no explicit dependence on $$\theta$$. Under standard conditions allowing differentiation under the expectation ([Williams, 1992](#ref-reinforce)), the score-function identity yields

$$
\begin{aligned}
\nabla_\theta J_x(\theta)
&= \sum_\tau R(\tau)\nabla_\theta p_\theta(\tau \mid x) \\
&= \mathbb{E}\!\left[R(\tau)\nabla_\theta \log p_\theta(\tau \mid x)\right] \\
&= \mathbb{E}\!\left[R(\tau)\sum_{t=1}^{L}\nabla_\theta \log \pi_\theta(a_t \mid s_t)\right].
\end{aligned}
$$

Here and below, $$\mathbb{E}$$ denotes expectation under $$\tau \sim p_\theta(\cdot \mid x)$$ at fixed $$\theta$$. For any baseline $$b(x)$$ depending only on the prompt—as in REINFORCE with a prompt baseline or RLOO ([Ahmadian et al., 2024](#ref-rloo))—$$\mathbb{E}[\nabla_\theta \log p_\theta(\tau \mid x)] = 0$$, so subtracting $$b(x)$$ leaves the expected gradient unchanged. Writing $$A(\tau) := R(\tau) - b(x)$$—treated as a stop-gradient weight in an unclipped on-policy surrogate—and defining the total token-gradient contribution of $$\tau$$ as

$$
S(\tau) := A(\tau)\sum_{t=1}^{L}\nabla_\theta \log \pi_\theta(a_t \mid s_t),
$$

we obtain

$$
\nabla_\theta J_x(\theta) = \mathbb{E}[S(\tau)].
$$

Notice that the true policy gradient naturally sums over all action tokens in a trajectory, with no $$1/L$$ factor attached to individual responses.

## Asymptotic unbiasedness of token-mean

Sample $$N$$ i.i.d. rollouts $$\tau_1, \dots, \tau_N$$ from $$p_\theta(\cdot \mid x)$$, and write $$S_i := S(\tau_i)$$ and $$L_i := L(\tau_i) \ge 1$$. Letting

$$
\bar{S}_N := \frac{1}{N}\sum_{i=1}^{N} S_i,
\qquad
\bar{L}_N := \frac{1}{N}\sum_{i=1}^{N} L_i,
$$

the batch-level `token-mean` estimator takes the form

$$
\widehat{g}_{\mathrm{TM}}
:= \frac{\sum_{i=1}^{N} S_i}{\sum_{i=1}^{N} L_i}
= \frac{\bar{S}_N}{\bar{L}_N}.
$$

Even on a finite realized batch, $$\widehat{g}_{\mathrm{TM}} = \bar{L}_N^{-1}\bar{S}_N$$ points in the exact same direction as the unbiased sample mean $$\bar{S}_N$$: it rescales the batch as a whole rather than reweighting responses against one another. In the large-sample limit, the random scalar $$\bar{L}_N^{-1}$$ concentrates around a deterministic constant.

**Theorem.** If $$\mathbb{E}[S] = \nabla_\theta J_x(\theta)$$, $$\mathbb{E}\|S\| < \infty$$, and $$\mathbb{E}[L] < \infty$$, then

$$
\widehat{g}_{\mathrm{TM}}
\xrightarrow{\mathrm{a.s.}}
\frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta).
$$

If moreover $$\mathbb{E}\|S\|^2 < \infty$$, then expectation and limit commute:

$$
\lim_{N \to \infty}\mathbb{E}[\widehat{g}_{\mathrm{TM}}]
= \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta).
$$

_Proof._ By the strong law of large numbers, $$\bar{S}_N \xrightarrow{\mathrm{a.s.}} \mathbb{E}[S] = \nabla_\theta J_x(\theta)$$ and $$\bar{L}_N \xrightarrow{\mathrm{a.s.}} \mathbb{E}[L] \ge 1$$. Continuity of division at a strictly positive denominator immediately gives $$\widehat{g}_{\mathrm{TM}} = \bar{S}_N / \bar{L}_N \xrightarrow{\mathrm{a.s.}} \nabla_\theta J_x(\theta)/\mathbb{E}[L]$$. (The weak law and Slutsky's theorem yield the corresponding convergence-in-probability statement; see [van der Vaart, 1998](#ref-van-der-vaart), Chapter 2.)

For convergence of expectations, $$L_i \ge 1$$ implies $$\bar{L}_N \ge 1$$, so the triangle inequality and Cauchy–Schwarz give

$$
\|\widehat{g}_{\mathrm{TM}}\|^2
= \frac{\|\bar{S}_N\|^2}{\bar{L}_N^2}
\le \left(\frac{1}{N}\sum_{i=1}^{N}\|S_i\|\right)^2
\le \frac{1}{N}\sum_{i=1}^{N}\|S_i\|^2.
$$

Taking expectations yields $$\sup_{N \ge 1}\mathbb{E}[\|\widehat{g}_{\mathrm{TM}}\|^2] \le \mathbb{E}[\|S\|^2] < \infty$$. Uniformly bounded second moments imply that $$\{\widehat{g}_{\mathrm{TM}}\}_{N \ge 1}$$ is uniformly integrable, allowing us to pass the limit inside the expectation and conclude that $$\lim_{N \to \infty}\mathbb{E}[\widehat{g}_{\mathrm{TM}}] = \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta)$$. $$\square$$

## Comparison with sequence-mean-token-mean and batch scope

Averaging token gradients within each response first yields

$$
\widehat{g}_{\mathrm{SM}} := \frac{1}{N}\sum_{i=1}^{N}\frac{S_i}{L_i}
\xrightarrow{\mathrm{a.s.}}
\mathbb{E}\!\left[\frac{S}{L}\right].
$$

Because $$\widehat{g}_{\mathrm{SM}}$$ is a simple average of i.i.d. terms, its exact expectation for every $$N \ge 1$$ decomposes via covariance as

$$
\mathbb{E}[\widehat{g}_{\mathrm{SM}}]
= \mathbb{E}\!\left[\frac{S}{L}\right]
= \mathbb{E}\!\left[\frac{1}{L}\right]\nabla_\theta J_x(\theta) + \mathrm{Cov}\!\left(S,\; \frac{1}{L}\right).
$$

The first term is a positive scalar multiple of the true gradient, whereas $$\mathrm{Cov}(S, 1/L)$$ is a permanent $$\Theta(1)$$ bias vector that does not vanish as $$N$$ grows. Whenever length and gradient contribution covary, $$\widehat{g}_{\mathrm{SM}}$$ shifts the limiting update direction—the response-length bias analyzed in Dr. GRPO ([Liu et al., 2025](#ref-dr-grpo), Section 3.1), and a key motivation behind sequence-level policy-optimization formulations such as GSPO ([Zheng et al., 2025](#ref-gspo)).

Two consequences follow directly for multi-prompt training. First, when optimizing $$J(\theta) := \mathbb{E}_{x \sim \mathcal{D}}[J_x(\theta)]$$ over i.i.d. prompt-response pairs $$(x_i, \tau_i)$$ with a single batch-wide token denominator, the theorem and proof go through verbatim and yield $$\frac{1}{\mathbb{E}_{x,\tau}[L]}\nabla_\theta J(\theta)$$; normalizing each prompt group separately before averaging across prompts instead converges to $$\mathbb{E}_x[\nabla_\theta J_x(\theta)/\mathbb{E}[L \mid x]]$$, reweighting prompts by inverse expected length. Second, because $$\mathbb{E}_\theta[L]$$ varies with $$\theta$$ across training steps, $$1/\mathbb{E}_\theta[L]$$ acts as a policy-dependent step-size scalar rather than differentiating $$J_x(\theta)/\mathbb{E}_\theta[L]$$.

## References

1. <span id="ref-ppo"></span>John Schulman et al. **Proximal Policy Optimization Algorithms.** 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

2. <span id="ref-deepseek-r1"></span>DeepSeek-AI. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** 2025. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).

3. <span id="ref-grpo"></span>Zhihong Shao et al. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.** 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

4. <span id="ref-dapo"></span>Qiying Yu et al. **DAPO: An Open-Source LLM Reinforcement Learning System at Scale.** 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).

5. <span id="ref-reinforce"></span>Ronald J. Williams. **Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.** _Machine Learning_, 8, 229–256, 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696).

6. <span id="ref-rloo"></span>Arash Ahmadian et al. **Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs.** 2024. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740).

7. <span id="ref-van-der-vaart"></span>A. W. van der Vaart. **Asymptotic Statistics.** Cambridge University Press, 1998. [doi:10.1017/CBO9780511802256](https://doi.org/10.1017/CBO9780511802256).

8. <span id="ref-dr-grpo"></span>Zichen Liu et al. **Understanding R1-Zero-Like Training: A Critical Perspective.** 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).

9. <span id="ref-gspo"></span>Chujie Zheng et al. **Group Sequence Policy Optimization.** 2025. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071).
