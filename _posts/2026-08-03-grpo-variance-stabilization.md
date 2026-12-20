---
layout: post
title: "A Variance-Stabilizing Perspective on GRPO Advantage Normalization"
date: 2026-08-03 12:00:00 +0800
description: "Connecting GRPO's standard-deviation normalization to a minimax variance-stabilizing transformation of binary success rates."
thumbnail: /assets/img/blog/grpo-variance-hero.jpg
og_image: /assets/img/blog/grpo-variance-hero.jpg
tags: [Reinforcement Learning, LLM, GRPO]
categories: [Research Notes]
related_posts: false
math: true
citation: true
toc:
  sidebar: left
---

<figure class="post-hero-art">
  <img src="{{ '/assets/img/blog/grpo-variance-hero.jpg' | relative_url }}" alt="Architectural watercolor elevation illustrating variance stabilization from a curved dome to a level horizon">
</figure>

In critic-free LLM reinforcement learning, RLOO ([Ahmadian et al., 2024](#ref-rloo)) and DeepSeek-V3.2 ([DeepSeek-AI, 2025b](#ref-deepseek-v32), Section 3.1) center rollout rewards around a group baseline without dividing by the reward standard deviation, staying directly aligned with REINFORCE ([Williams, 1992](#ref-reinforce)). For a fixed group size $$G > 1$$, RLOO's leave-one-out centering simply rescales group-mean centering by $$G/(G-1)$$. Original GRPO ([Shao et al., 2024](#ref-deepseekmath), Section 4.1.2) goes one step further and divides by the group standard deviation—a design choice re-examined across subsequent group-based methods such as Dr. GRPO ([Liu et al., 2025](#ref-dr-grpo)), which removes it as a source of prompt-level difficulty bias, and GSPO ([Zheng et al., 2025](#ref-gspo)).

Yet normalized GRPO remains a standard baseline. While replacing the linear expected success-rate objective $$\max_\theta \mathbb{E}_{x \sim \mathcal{D}}[p_\theta(x)]$$ with a monotonically transformed objective $$\max_\theta \mathbb{E}_{x \sim \mathcal{D}}[f(p_\theta(x))]$$ alters the relative weighting across prompts, GRPO's division by standard deviation singles out a specific transformation: under binary rewards in the large-group limit, it follows the gradient of the unique minimax variance-stabilizing transformation of the empirical success rate.

## Binary rewards and asymptotic estimation noise

Fix a prompt $$x$$ and write $$p := p_\theta(x) \in (0, 1)$$ for the policy's success probability on $$x$$, as in verifiable-reward reasoning RL ([DeepSeek-AI, 2025a](#ref-deepseek-r1)). Sampling $$G$$ independent rollouts yields binary rewards

$$
R_1, \dots, R_G \overset{\mathrm{iid}}{\sim} \mathrm{Bernoulli}(p),
\qquad
\hat{p}_G := \frac{1}{G}\sum_{i=1}^{G} R_i.
$$

For any transformation $$f$$ differentiable at $$p$$, the delta method ([van der Vaart, 1998](#ref-delta-method), Chapter 3) gives

$$
\sqrt{G}\bigl(f(\hat{p}_G) - f(p)\bigr)
\xrightarrow{d}
\mathcal{N}\!\left(0,\; V_f(p)\right),
\qquad
V_f(p) := p(1-p)[f'(p)]^2.
$$

The asymptotic variance coefficient $$V_f(p)$$ measures the local estimation noise of the plug-in score $$f(\hat{p}_G)$$ on the $$G^{-1/2}$$ scale. Where $$V_f(p)$$ is large, estimating the transformed score from finite rollouts is comparatively noisy.

## Minimax variance stabilization

To minimize the worst-case asymptotic noise across success probabilities while ruling out trivial rescaling and preserving monotone ordering, consider

$$
\min_f \sup_{0 < p < 1} p(1-p)[f'(p)]^2
\qquad
\text{subject to}
\qquad
f(0) = 0,\quad f(1) = 1,\quad f'(p) \ge 0,
$$

over functions $$f : [0, 1] \to \mathbb{R}$$ that are absolutely continuous on $$[0, 1]$$ and differentiable on $$(0, 1)$$ (allowing integrable endpoint singularities in $$f'$$).

**Proposition.** Over all such transformations,

$$
\sup_{0 < p < 1} V_f(p) \ge \frac{1}{\pi^2},
$$

with equality attained by the normalized arcsine-square-root transformation

$$
f_\star(p) := \frac{2}{\pi}\arcsin\sqrt{p},
$$

which achieves constant asymptotic variance $$V_{f_\star}(p) = \frac{1}{\pi^2}$$ for all $$p \in (0, 1)$$.

_Proof._ Let $$M := \sup_{0 < p < 1} p(1-p)[f'(p)]^2$$. If $$M < \infty$$, then $$0 \le f'(p) \le \sqrt{M / [p(1-p)]}$$ on $$(0, 1)$$. Integrating over $$[0, 1]$$ gives

$$
1 = f(1) - f(0) = \int_0^1 f'(p)\,dp
\le \sqrt{M}\int_0^1 \frac{dp}{\sqrt{p(1-p)}}
= \pi\sqrt{M},
$$

and therefore $$M \ge 1/\pi^2$$. Setting $$f_\star'(p) = \frac{1}{\pi\sqrt{p(1-p)}}$$ with $$f_\star(0) = 0$$ integrates directly to $$f_\star(p) = \frac{2}{\pi}\arcsin\sqrt{p}$$, satisfies $$f_\star(1) = 1$$, and yields $$V_{f_\star}(p) = 1/\pi^2$$ throughout $$(0, 1)$$, recovering the classical arcsine-square-root transformation for binomial proportions ([Anscombe, 1948](#ref-anscombe)). $$\square$$

## Population limit of normalized GRPO

Consider now the normalized GRPO advantage from [Shao et al. (2024)](#ref-deepseekmath):

$$
A_i^{\mathrm{GRPO}} := \frac{R_i - \bar{R}_G}{\sigma_G},
\qquad
\bar{R}_G := \hat{p}_G,
\qquad
\sigma_G^2 := \frac{1}{G}\sum_{j=1}^{G}(R_j - \bar{R}_G)^2,
$$

with $$A_i^{\mathrm{GRPO}} := 0$$ whenever $$\sigma_G = 0$$. For binary rewards, $$\sigma_G^2 = \hat{p}_G(1 - \hat{p}_G)$$, and for any fixed $$p \in (0, 1)$$ the probability of an all-equal group vanishes exponentially as $$G \to \infty$$ (using $$G - 1$$ in the sample variance has the same limit). By the weak law of large numbers and Slutsky's theorem, for each fixed rollout index $$i$$,

$$
A_i^{\mathrm{GRPO}} - \frac{R_i - p}{\sqrt{p(1-p)}} \xrightarrow{\Pr} 0.
$$

Evaluating the corresponding unclipped on-policy surrogate—treating advantages as stop-gradient weights—and using $$\mathbb{E}_{\tau \sim \pi_\theta(\cdot \mid x)}[\nabla_\theta \log \pi_\theta(\tau \mid x)] = 0$$ to eliminate the constant $$p$$ term, the population-normalized update on prompt $$x$$ is

$$
\begin{aligned}
g_\infty(x)
&:= \mathbb{E}_{\tau \sim \pi_\theta(\cdot \mid x)}\!\left[
  \frac{R - p}{\sqrt{p(1-p)}}\,\nabla_\theta \log \pi_\theta(\tau \mid x)
\right] \\
&= \frac{\mathbb{E}_{\tau \sim \pi_\theta(\cdot \mid x)}\!\left[R\,\nabla_\theta \log \pi_\theta(\tau \mid x)\right]}{\sqrt{p(1-p)}} \\
&= \frac{\nabla_\theta p_\theta(x)}{\sqrt{p_\theta(x)(1-p_\theta(x))}} \\
&= \pi\,\nabla_\theta f_\star(p_\theta(x)).
\end{aligned}
$$

Averaging over a fixed prompt distribution $$x \sim \mathcal{D}$$ (under standard conditions for differentiating under the expectation) gives

$$
\mathbb{E}_{x \sim \mathcal{D}}[g_\infty(x)]
= \pi\,\nabla_\theta \mathbb{E}_{x \sim \mathcal{D}}\!\left[f_\star(p_\theta(x))\right].
$$

Up to the constant factor $$\pi$$, normalized GRPO in the binary-reward population limit is exact gradient ascent on the minimax variance-stabilized objective $$\mathbb{E}_{x \sim \mathcal{D}}[f_\star(p_\theta(x))]$$. The tradeoff is transparent: equalizing the plug-in value estimator's asymptotic variance $$V_{f_\star}(p)$$ across interior success rates introduces the Jacobian factor $$1/\sqrt{p(1-p)}$$, upweighting prompts near $$p \in \{0, 1\}$$ relative to the linear pass@1 objective—precisely the difficulty-bias reweighting identified by [Liu et al. (2025)](#ref-dr-grpo). Because $$V_f(p)$$ governs the pointwise delta-method variance of $$f(\hat{p}_G)$$ on $$(0, 1)$$, actual policy-gradient variance and finite-group behavior near the boundaries still depend on score norms, zero-variance groups—often filtered in practice via dynamic sampling ([Yu et al., 2025](#ref-dapo))—and denominator smoothing.

## References

1. <span id="ref-rloo"></span>Arash Ahmadian et al. **Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs.** 2024. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740).

2. <span id="ref-deepseek-v32"></span>DeepSeek-AI. **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models.** 2025b. [arXiv:2512.02556](https://arxiv.org/abs/2512.02556).

3. <span id="ref-reinforce"></span>Ronald J. Williams. **Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.** _Machine Learning_, 8, 229–256, 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696).

4. <span id="ref-deepseekmath"></span>Zhihong Shao et al. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.** 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

5. <span id="ref-dr-grpo"></span>Zichen Liu et al. **Understanding R1-Zero-Like Training: A Critical Perspective.** 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).

6. <span id="ref-gspo"></span>Chujie Zheng et al. **Group Sequence Policy Optimization.** 2025. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071).

7. <span id="ref-deepseek-r1"></span>DeepSeek-AI. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** 2025a. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).

8. <span id="ref-delta-method"></span>A. W. van der Vaart. **Asymptotic Statistics.** Cambridge University Press, 1998. [doi:10.1017/CBO9780511802256](https://doi.org/10.1017/CBO9780511802256).

9. <span id="ref-anscombe"></span>F. J. Anscombe. **The Transformation of Poisson, Binomial and Negative-Binomial Data.** _Biometrika_, 35, 246–254, 1948. [doi:10.1093/biomet/35.3-4.246](https://doi.org/10.1093/biomet/35.3-4.246).

10. <span id="ref-dapo"></span>Qiying Yu et al. **DAPO: An Open-Source LLM Reinforcement Learning System at Scale.** 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).
