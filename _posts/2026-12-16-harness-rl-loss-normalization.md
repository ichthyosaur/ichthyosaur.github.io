---
layout: post
title: "Loss Normalization in Harness RL: An Asymptotic Policy Gradient Theorem on DAGs"
date: 2026-12-16 23:27:00 +0800
description: "Modeling Harness RL rollouts as random token-level DAGs to prove asymptotic unbiasedness of batch-wide token-mean and decompose the permanent biases of rollout- and segment-level normalizations."
thumbnail: /assets/img/blog/harness-rl-hero.jpg
og_image: /assets/img/blog/harness-rl-hero.jpg
tags: [Reinforcement Learning, LLM, Agentic RL, DAPO, GRPO]
categories: [Research Notes]
related_posts: false
math: true
citation: true
toc:
  sidebar: left
---

<figure class="post-hero-art">
  <img src="{{ '/assets/img/blog/harness-rl-hero.jpg' | relative_url }}" alt="Architectural watercolor illustration of a branching and re-merging directed acyclic graph">
</figure>

In single-chain LLM reinforcement learning, each rollout produces a single token sequence, so loss normalization comes down to choosing between original GRPO's `seq-mean-token-mean` ([Shao et al., 2024](#ref-grpo)) and DAPO's batch-wide `token-mean` ([Yu et al., 2025](#ref-dapo)). In **Harness RL**, where the training backend connects to an external agent harness through a proxy, a single rollout dynamically produces multiple discrete `segments` whose count and individual lengths are both random variables. Normalization correspondingly splits across segment-level, rollout-level, and batch-wide token-level granularities.

Existing systems diverge sharply on this choice. CompactionRL ([Li et al., 2026](#ref-compaction-rl)) adopts batch-wide `token-mean` under PPO ([Schulman et al., 2017](#ref-ppo)); Agent Lightning v1.0 ([He et al., 2026](#ref-agent-lightning)) and `slime` use `rollout-level token-mean`; and several multi-agent workflows retain segment-level `seq-mean-token-mean` ([Zeng et al., 2026](#ref-marl-workflows)), reporting that when multiple roles share weights, shorter-output roles dominate gradient updates. Although these reductions look like minor differences in averaging order, they optimize genuinely inequivalent objectives in the policy-gradient sense.

## Formulating Harness RL as a Token-Level DAG

To analyze these reductions uniformly, we abstract each action-token generation event in a rollout as a node $$v$$ (paired with any environment or tool observation $$o_v$$ triggered immediately after $$v$$, with $$o_v$$ empty on ordinary generation steps) and represent direct contextual data dependency by a directed edge $$u \to v$$. Within a single `segment`, consecutive tokens form a simple directed chain. In real Harness RL, however, new segments and cross-segment dependencies arise well beyond multi-turn tool and search calls ([Jin et al., 2025](#ref-search-r1)): context compaction near the context limit (calling the model to summarize before continuing in a fresh context), retokenization breaks when an external harness rewrites message templates, folds prior outputs, or dynamically adds or removes tools, fork-join execution where a parent agent spawns subagents in isolated contexts before merging their results, planner-executor separation with independent memory reads and writes, and evaluator-optimizer or multi-agent review-and-retry loops.

Crucially, a node $$v$$ denotes a **specific token-generation event** rather than a static agent role or workflow module. Whenever a directed edge $$u \to v$$ exists, generating $$v$$ conditioned on the output of $$u$$ or on environment feedback triggered by $$u$$, which physically enforces strict timestamp ordering $$t(u) < t(v)$$. Because timestamps strictly increase along every directed edge, no directed cycle can occur: even iterative revision or failure-retry loops unfold in time as acyclic sequences of new generation events. Combined with a finite token budget per rollout, every Harness rollout induces a random finite directed acyclic graph $$G = (V, E)$$.

Fix a prompt $$x$$ and shared policy parameter $$\theta$$. A rollout $$\tau$$ induces a random finite DAG $$G = (V, E)$$, where each node $$v \in V$$ carries an action token $$a_v$$, its causal prefix context $$s_v$$, and an environment observation $$o_v$$ with no explicit dependence on $$\theta$$. The total effective length of the rollout is the node count $$L(\tau) := \lvert V\rvert \ge 1$$, the terminal reward is $$R(\tau)$$, and the optimization objective is

$$
J_x(\theta) := \mathbb{E}_{\tau \sim p_\theta(\cdot \mid x)}[R(\tau)].
$$

The $$M$$ segments intercepted by the training proxy correspond to a disjoint partition of the node set, $$V = \bigsqcup_{m=1}^{M} C_m$$.

<figure class="gf-figure" id="fig-harness-dag">
  <div class="gf-head">
    <div class="gf-head-text">
      <div class="gf-title">Token-level DAG gradient weighting</div>
      <div class="gf-sub">One batch with a short chain (<em>τ</em><sub>1</sub>) and a fork–join compaction DAG (<em>τ</em><sub>2</sub>). Hover any segment to trace its causal path.</div>
    </div>
    <div class="gf-segbar" role="group" aria-label="Loss normalization mode">
      <button type="button" class="gf-segbtn is-active" data-norm-mode="tm" aria-pressed="true"><span class="gf-swatch is-teal"></span>token-mean</button>
      <button type="button" class="gf-segbtn" data-norm-mode="rollout" aria-pressed="false"><span class="gf-swatch is-ochre"></span>rollout-level</button>
      <button type="button" class="gf-segbtn" data-norm-mode="seg" aria-pressed="false"><span class="gf-swatch is-crimson"></span>seq-mean-token-mean</button>
    </div>
  </div>
  <div class="gf-dag-wrap">
    <svg class="gf-dag-svg" viewBox="0 0 760 326" role="img" aria-label="Token-level DAG of two Harness RL rollouts showing per-token weights under three loss normalizations"></svg>
  </div>
  <div class="gf-inspect" data-dag-inspect></div>
  <figcaption class="gf-caption">
    Figure 1: Per-token gradient weights relative to the batch average (1.00×) across two rollouts (33 tokens, 7 proxy-intercepted segments). Switching normalization redistributes weight across rollouts or across segments within the same rollout.
  </figcaption>
</figure>

## Asymptotic Policy Gradient Theorem on DAGs

The core intuition is elementary. Once a Harness rollout is written as a token-level DAG $$G = (V, E)$$, batch-wide `token-mean` has a random denominator—even the graph topology and node count $$\lvert V\rvert$$ are random—so unbiasedness is not obvious at first glance. Dividing numerator and denominator by the rollout count $$N$$, however, rewrites the estimator as the ratio of two i.i.d. sample averages. The law of large numbers collapses this ratio to the expected policy gradient divided by the expected total length, differing only by a positive scalar that preserves direction. By contrast, placing random factors $$1/L$$, $$1/\lvert C_m\rvert$$, or $$1/M$$ inside the sum produces an expectation of ratios, tilting the update direction whenever length or segmentation correlates with gradient contribution.

### DAG score function and rollout gradient contributions

Any realized rollout $$\tau$$ induces a finite acyclic graph $$G = (V, E)$$, which admits a valid topological ordering $$v_1, \dots, v_L$$ (satisfying $$u \to v \in E \implies u$$ precedes $$v$$, where $$L = \lvert V\rvert$$). Although $$G$$ and $$L$$ are themselves random, whether generation continues or terminates at each step is encoded in the sampled action tokens (such as end-of-sequence or tool-call markers) and the $$\theta$$-independent environment transition kernel $$p_{\mathrm{env}}$$. Applying the chain rule along this topological ordering yields

$$
p_\theta(\tau \mid x) = \prod_{k=1}^{L} \pi_\theta(a_{v_k} \mid s_{v_k})\, p_{\mathrm{env}}(o_{v_k} \mid \mathcal{H}_{v_k}, a_{v_k}),
$$

where $$\mathcal{H}_{v_k}$$ denotes the history preceding $$a_{v_k}$$. Because concurrent branches are conditionally independent given their shared ancestors, the joint probability is invariant to the particular topological order chosen. Taking logarithms and differentiating with respect to $$\theta$$ eliminates every environment factor, giving the DAG score function

$$
\nabla_\theta \log p_\theta(\tau \mid x) = \sum_{v \in V} \nabla_\theta \log \pi_\theta(a_v \mid s_v).
$$

Under standard conditions allowing differentiation under the expectation, the score-function estimator ([Williams, 1992](#ref-reinforce))—generalized to stochastic computation graphs ([Schulman et al., 2015](#ref-scg))—gives the policy gradient on the DAG:

$$
\nabla_\theta J_x(\theta)
= \sum_\tau R(\tau)\nabla_\theta p_\theta(\tau \mid x)
= \mathbb{E}\!\left[R(\tau)\nabla_\theta \log p_\theta(\tau \mid x)\right]
= \mathbb{E}\!\left[R(\tau)\sum_{v \in V}\nabla_\theta \log \pi_\theta(a_v \mid s_v)\right].
$$

Furthermore, whether node $$v$$ is triggered is completely determined by its causal history. For any baseline $$b(s_v)$$ depending only on $$s_v$$, the identity $$\mathbb{E}[\nabla_\theta \log \pi_\theta(a_v \mid s_v) \mid s_v] = 0$$ and the tower property ensure zero expected gradient contribution. More generally, for any unbiased node-level advantage estimator $$A_v$$ (such as $$A_v = R(\tau) - b(s_v)$$ or exact step-wise causal advantages; [Fu et al., 2026](#ref-pact)), defining the rollout's total gradient contribution as

$$
S(\tau) := \sum_{v \in V} A_v \nabla_\theta \log \pi_\theta(a_v \mid s_v)
$$

gives

$$
\nabla_\theta J_x(\theta) = \mathbb{E}[S(\tau)].
$$

The true policy gradient thus sums directly over all action nodes in the DAG, with no division by the segment count $$M$$ or segment lengths $$\lvert C_m\rvert$$.

Now sample $$N$$ i.i.d. rollouts $$\tau_1, \dots, \tau_N$$ at fixed $$\theta$$, and write $$S_i := S(\tau_i)$$ and $$L_i := L(\tau_i) = \lvert V_i\rvert \ge 1$$. Batch-wide `token-mean` sums over all action nodes across all rollouts and divides by the total node count:

$$
\widehat{g}_{\mathrm{TM}}
:= \frac{\sum_{i=1}^{N}\sum_{v \in V_i} A_{i,v}\nabla_\theta \log \pi_\theta(a_{i,v} \mid s_{i,v})}{\sum_{i=1}^{N}\lvert V_i\rvert}
= \frac{\sum_{i=1}^{N} S_i}{\sum_{i=1}^{N} L_i}.
$$

### Asymptotic policy gradient theorem

**Theorem (Asymptotic Policy Gradient Theorem on DAGs).** If the rollout gradient contribution $$S(\tau)$$ and total effective length $$L(\tau) = \lvert V\rvert \ge 1$$ satisfy $$\mathbb{E}[S] = \nabla_\theta J_x(\theta)$$, $$\mathbb{E}\lVert S\rVert < \infty$$, and $$\mathbb{E}[L] < \infty$$, then the batch-wide `token-mean` estimator satisfies

$$
\widehat{g}_{\mathrm{TM}} \xrightarrow{\mathrm{a.s.}} \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta).
$$

If moreover $$\mathbb{E}\lVert S\rVert^2 < \infty$$, then the expected update converges as well:

$$
\lim_{N \to \infty}\mathbb{E}[\widehat{g}_{\mathrm{TM}}] = \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta).
$$

_Proof._ Set $$\bar{S}_N := \frac{1}{N}\sum_{i=1}^{N} S_i$$ and $$\bar{L}_N := \frac{1}{N}\sum_{i=1}^{N} L_i$$, so that $$\widehat{g}_{\mathrm{TM}} = \bar{S}_N / \bar{L}_N$$. On any realized finite batch, $$\widehat{g}_{\mathrm{TM}} = \bar{L}_N^{-1}\bar{S}_N$$ already points in the exact same direction as the unbiased sample mean $$\bar{S}_N$$. As $$N \to \infty$$, the strong law of large numbers yields

$$
\bar{S}_N \xrightarrow{\mathrm{a.s.}} \mathbb{E}[S] = \nabla_\theta J_x(\theta),
\qquad
\bar{L}_N \xrightarrow{\mathrm{a.s.}} \mathbb{E}[L] \ge 1.
$$

Continuity of division at a strictly positive denominator immediately gives $$\widehat{g}_{\mathrm{TM}} \xrightarrow{\mathrm{a.s.}} \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta)$$ (see [van der Vaart, 1998](#ref-van-der-vaart), Chapter 2).

For convergence in expectation, $$L_i \ge 1$$ implies $$\bar{L}_N \ge 1$$, so the triangle inequality and Cauchy–Schwarz yield

$$
\lVert\widehat{g}_{\mathrm{TM}}\rVert^2
= \frac{\lVert\bar{S}_N\rVert^2}{\bar{L}_N^2}
\le \left(\frac{1}{N}\sum_{i=1}^{N}\lVert S_i\rVert\right)^2
\le \frac{1}{N}\sum_{i=1}^{N}\lVert S_i\rVert^2.
$$

Taking expectations gives $$\sup_{N \ge 1}\mathbb{E}[\lVert\widehat{g}_{\mathrm{TM}}\rVert^2] \le \mathbb{E}[\lVert S\rVert^2] < \infty$$. Uniformly bounded second moments imply that $$\{\widehat{g}_{\mathrm{TM}}\}_{N \ge 1}$$ is uniformly integrable, allowing us to exchange the limit and expectation to obtain $$\lim_{N \to \infty}\mathbb{E}[\widehat{g}_{\mathrm{TM}}] = \frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta)$$. $$\square$$

### Corollaries and alternative normalizations

Two corollaries follow immediately. First, when $$G$$ degenerates to a simple directed path $$1 \to 2 \to \dots \to L$$, the theorem recovers the asymptotic unbiasedness of DAPO's single-chain `token-mean` as a special case. Second, when optimizing over a prompt distribution $$x \sim \mathcal{D}$$ with $$J(\theta) := \mathbb{E}_x[J_x(\theta)]$$, treating $$(x_i, \tau_i)$$ as i.i.d. pairs preserves the theorem and proof verbatim, so batch-wide `token-mean` still converges to $$\frac{1}{\mathbb{E}[L]}\nabla_\theta J(\theta)$$. Normalizing by length within each prompt group before averaging across prompts instead converges to $$\mathbb{E}_x[\nabla_\theta J_x(\theta)/\mathbb{E}[L \mid x]]$$, altering the relative weighting of prompts.

For direct comparison, let the $$i$$-th rollout's node set be partitioned into intercepted segments $$V_i = \bigsqcup_{m=1}^{M_i} C_{i,m}$$, with segment gradient sums $$S_{i,m} := \sum_{v \in C_{i,m}} A_{i,v}\nabla_\theta \log \pi_\theta(a_{i,v} \mid s_{i,v})$$. By the strong law of large numbers, `rollout-level token-mean` (Agent Lightning v1.0, Eq. 16) converges to

$$
\widehat{g}_{\mathrm{Rollout}} := \frac{1}{N}\sum_{i=1}^{N}\frac{S_i}{L_i} \xrightarrow{\mathrm{a.s.}} \mathbb{E}\!\left[\frac{S}{L}\right],
$$

segment-level `seq-mean-token-mean` (Agent Lightning v1.0, Eq. 15) converges to

$$
\widehat{g}_{\mathrm{Seg}}
:= \frac{\frac{1}{N}\sum_{i=1}^{N}\sum_{m=1}^{M_i}\frac{S_{i,m}}{\lvert C_{i,m}\rvert}}{\frac{1}{N}\sum_{i=1}^{N} M_i}
\xrightarrow{\mathrm{a.s.}}
\frac{\mathbb{E}\!\left[\sum_{m=1}^{M}\frac{S_m}{\lvert C_m\rvert}\right]}{\mathbb{E}[M]},
$$

and normalizing by segment count converges to

$$
\widehat{g}_{\mathrm{DivM}} := \frac{1}{N}\sum_{i=1}^{N}\frac{S_i}{M_i} \xrightarrow{\mathrm{a.s.}} \mathbb{E}\!\left[\frac{S}{M}\right].
$$

The contrast is stark. Both $$\widehat{g}_{\mathrm{Seg}}$$ and $$\widehat{g}_{\mathrm{DivM}}$$ depend explicitly on the partition $$\{C_m\}$$: even when the underlying probabilistic DAG $$G = (V, E)$$ is completely unchanged, merely altering how retokenization slices segments changes the limiting gradient. Even $$\widehat{g}_{\mathrm{Rollout}}$$, which avoids partition dependence, generally satisfies $$\mathbb{E}[S/L] \neq \mathbb{E}[S]/\mathbb{E}[L]$$ whenever $$S$$ and $$L$$ covary, simply lifting single-chain GRPO's length bias ([Liu et al., 2025](#ref-dr-grpo)) from the segment level to the rollout level.

<div style="overflow-x: auto;">
<table class="hrl-compare-table">
  <thead>
    <tr>
      <th>Normalization</th>
      <th>Systems</th>
      <th>Asymptotic Limit</th>
      <th>Partition Invariant?</th>
      <th>Directional Bias</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>token-mean</code></td>
      <td>CompactionRL, DAPO</td>
      <td>$$\frac{1}{\mathbb{E}[L]}\nabla_\theta J_x(\theta)$$</td>
      <td>Yes</td>
      <td>$$O(1/N) \to 0$$</td>
    </tr>
    <tr>
      <td><code>rollout-level</code></td>
      <td>Agent Lightning, <code>slime</code></td>
      <td>$$\mathbb{E}[S / L]$$</td>
      <td>Yes</td>
      <td>$$\Theta(1)$$ (length bias)</td>
    </tr>
    <tr>
      <td><code>seq-mean-token-mean</code></td>
      <td>Multi-agent workflows, GRPO</td>
      <td>$$\frac{1}{\mathbb{E}[M]}\mathbb{E}\!\left[\sum_m \frac{S_m}{\lvert C_m\rvert}\right]$$</td>
      <td>No</td>
      <td>$$\Theta(1)$$ (role capture + length)</td>
    </tr>
    <tr>
      <td><code>div-M</code></td>
      <td>Segment-count averaging</td>
      <td>$$\mathbb{E}[S / M]$$</td>
      <td>No</td>
      <td>$$\Theta(1)$$ (split-count bias)</td>
    </tr>
  </tbody>
</table>
</div>

## Quantitative Bias Analysis Across Normalizations

Having established that batch-wide `token-mean` is asymptotically unbiased while the alternative normalizations converge to biased limits, we now quantify the magnitude and structure of each bias.

### Batch-wide token-mean

To compute the finite-sample bias of batch-wide `token-mean`, write $$\mu_S := \mathbb{E}[S] = \nabla_\theta J_x(\theta)$$, $$\mu_L := \mathbb{E}[L] \ge 1$$, and centered fluctuations $$\Delta S := \bar{S}_N - \mu_S$$ and $$\Delta L := \bar{L}_N - \mu_L$$. For i.i.d. sample averages,

$$
\mathbb{E}[\Delta S] = 0, \quad
\mathbb{E}[\Delta L] = 0, \quad
\mathbb{E}[(\Delta L)^2] = \frac{\mathrm{Var}(L)}{N}, \quad
\mathbb{E}[\Delta S\,\Delta L] = \frac{\mathrm{Cov}(S, L)}{N}.
$$

Using the algebraic identity $$\frac{1}{1+\epsilon} = 1 - \epsilon + \epsilon^2 - \epsilon^3 + \frac{\epsilon^4}{1+\epsilon}$$ with $$\epsilon := \Delta L / \mu_L$$, expanding $$\widehat{g}_{\mathrm{TM}} = (\mu_S + \Delta S)/(\mu_L(1+\epsilon))$$ gives

$$
\widehat{g}_{\mathrm{TM}}
= \frac{\mu_S}{\mu_L}
+ \frac{1}{\mu_L}\left(\Delta S - \frac{\mu_S}{\mu_L}\Delta L\right)
+ \frac{\mu_S(\Delta L)^2}{\mu_L^3}
- \frac{\Delta S\,\Delta L}{\mu_L^2}
+ r_N,
$$

with remainder

$$
r_N = \frac{\Delta S(\Delta L)^2}{\mu_L^3}
- \frac{\mu_S(\Delta L)^3}{\mu_L^4}
- \frac{\Delta S(\Delta L)^3}{\mu_L^4}
+ \frac{(\mu_S + \Delta S)(\Delta L)^4}{\mu_L^4 \bar{L}_N}.
$$

Because $$\bar{L}_N \ge 1$$, the denominator of the fourth-order term is bounded strictly away from zero. Under standard finite higher-moment conditions (e.g., bounded context length), the expectations of both the cubic central-moment terms and the fourth-order remainder are $$O(N^{-2})$$. Taking expectations eliminates the zero-mean first-order term and yields

$$
\mathbb{E}[\widehat{g}_{\mathrm{TM}}]
= \frac{1}{\mu_L}\left(1 + \frac{\mathrm{Var}(L)}{N\mu_L^2}\right)\nabla_\theta J_x(\theta)
- \frac{1}{N\mu_L^2}\,\mathrm{Cov}(S, L)
+ O(N^{-2}).
$$

The $$\mathrm{Var}(L)$$ term multiplies $$\nabla_\theta J_x(\theta)$$ and therefore remains strictly parallel to the true gradient, slightly rescaling the step size. Directional deflection comes solely from the component $$\mathrm{Cov}_\perp(S, L)$$ orthogonal to $$\nabla_\theta J_x(\theta)$$. Whenever $$\nabla_\theta J_x(\theta) \neq 0$$, the angle between the expected finite-batch update and the true policy gradient satisfies

$$
\Delta\theta\!\left(\mathbb{E}[\widehat{g}_{\mathrm{TM}}],\, \nabla_\theta J_x(\theta)\right)
= \frac{\lVert\mathrm{Cov}_\perp(S, L)\rVert}{N\,\mu_L\,\lVert\nabla_\theta J_x(\theta)\rVert}
+ O(N^{-2}),
$$

so the directional bias of batch-wide `token-mean` decays at rate $$O(1/N)$$.

### Rollout-level token-mean

Because $$\widehat{g}_{\mathrm{Rollout}} = \frac{1}{N}\sum_{i=1}^{N} S_i / L_i$$ is an arithmetic average of i.i.d. terms, its exact expectation is independent of $$N$$ for all $$N \ge 1$$ and admits the exact covariance decomposition

$$
\mathbb{E}[\widehat{g}_{\mathrm{Rollout}}]
= \mathbb{E}\!\left[\frac{S}{L}\right]
= \mathbb{E}\!\left[\frac{1}{L}\right]\nabla_\theta J_x(\theta) + \mathrm{Cov}\!\left(S,\; \frac{1}{L}\right).
$$

While $$\mathbb{E}[1/L]\nabla_\theta J_x(\theta)$$ is a positive scalar multiple of the true gradient, $$\mathrm{Cov}(S, 1/L)$$ is a permanent $$\Theta(1)$$ bias vector that increasing $$N$$ cannot attenuate. Substituting the second-order expansion $$\frac{1}{L} \approx \frac{1}{\mu_L} - \frac{L - \mu_L}{\mu_L^2} + \frac{(L - \mu_L)^2}{\mu_L^3}$$ around $$\mu_L$$ gives

$$
\mathbb{E}[\widehat{g}_{\mathrm{Rollout}}]
\approx \frac{1}{\mu_L}\left(1 + \frac{\mathrm{Var}(L)}{\mu_L^2}\right)\nabla_\theta J_x(\theta)
- \frac{1}{\mu_L^2}\,\mathrm{Cov}(S, L).
$$

Comparing term by term against $$\mathbb{E}[\widehat{g}_{\mathrm{TM}}]$$, batch-wide `token-mean` suppresses the second-order bias by $$1/N$$, whereas `rollout-level token-mean` stays permanently frozen at the $$N = 1$$ bias level—roughly $$N$$ times larger in directional error at leading order. Worse still, the exact decomposition immediately yields the necessary and sufficient condition for gradient reversal: whenever

$$
\left\langle \mathrm{Cov}\!\left(S,\; \frac{1}{L}\right),\; \nabla_\theta J_x(\theta) \right\rangle
< -\,\mathbb{E}\!\left[\frac{1}{L}\right]\lVert\nabla_\theta J_x(\theta)\rVert^2,
$$

we have $$\langle \mathbb{E}[\widehat{g}_{\mathrm{Rollout}}],\, \nabla_\theta J_x(\theta) \rangle < 0$$, meaning the angular error exceeds $$90^\circ$$ and the expected update points strictly downhill.

<figure class="gf-figure" id="fig-bias-explorer">
  <div class="gf-head">
    <div class="gf-head-text">
      <div class="gf-title">Finite-batch directional bias &amp; gradient reversal</div>
      <div class="gf-sub">Exact binomial expectation on a two-type rollout mixture with true policy gradient ∇<sub><em>θ</em></sub><em>J</em> = (1, 0).</div>
    </div>
    <div class="gf-segbar" role="group" aria-label="Preset regimes">
      <button type="button" class="gf-segbtn" data-preset="mild" aria-pressed="false">Mild skew</button>
      <button type="button" class="gf-segbtn is-active" data-preset="skew" aria-pressed="true">Heavy length gap</button>
      <button type="button" class="gf-segbtn" data-preset="reversal" aria-pressed="false"><span class="gf-swatch is-crimson"></span>Reversal</button>
    </div>
  </div>
  <div class="gf-explorer-grid">
    <svg class="gf-compass-svg" viewBox="0 0 296 232" role="img" aria-label="2D vector compass comparing expected gradient direction of token-mean and rollout-level normalizations"></svg>
    <svg class="gf-curve-svg" viewBox="0 0 392 232" role="img" aria-label="Angular error versus batch size N showing O(1/N) decay for token-mean and constant bias for rollout-level"></svg>
  </div>
  <div class="gf-controls">
    <label class="gf-control">
      <span class="gf-control-row"><span>Batch size <em>N</em></span><output data-val="N">16</output></span>
      <input class="gf-range" type="range" data-param="N" min="1" max="64" step="1" value="16">
    </label>
    <label class="gf-control">
      <span class="gf-control-row"><span>Length ratio <em>L</em><sub>long</sub> / <em>L</em><sub>short</sub></span><output data-val="r">5.0×</output></span>
      <input class="gf-range" type="range" data-param="r" min="1.5" max="8.0" step="0.5" value="5.0">
    </label>
    <label class="gf-control">
      <span class="gf-control-row"><span>Reward–length skew <em>α</em></span><output data-val="alpha">1.25</output></span>
      <input class="gf-range" type="range" data-param="alpha" min="0" max="2.2" step="0.05" value="1.25">
    </label>
  </div>
  <div class="gf-inspect gf-inspect-metrics">
    <span>Δθ<sub>TM</sub> <strong class="gf-val-tm" data-read="tm">—</strong></span>
    <span>Δθ<sub>Rollout</sub> <strong class="gf-val-rollout" data-read="rollout">—</strong></span>
    <span class="gf-status-text" data-read="status"></span>
  </div>
  <figcaption class="gf-caption">
    Figure 2: Short rollout (<em>L</em> = 1, <em>s</em> = (1 − <em>α</em>, 0.65)) and long rollout (<em>L</em> = <em>r</em>, <em>s</em> = (1 + <em>α</em>, −0.65)) sampled with equal probability. Drag <em>α</em> past (<em>r</em> + 1)/(<em>r</em> − 1) — or click <em>Reversal</em> — to watch <code>rollout-level</code> cross 90° while <code>token-mean</code> decays at <em>O</em>(1/<em>N</em>).
  </figcaption>
</figure>

### Segment-level seq-mean-token-mean

Finally, for segment-level `seq-mean-token-mean` (Eq. 15), let $$\mu_M := \mathbb{E}[M]$$. Using $$S = \sum_{m=1}^{M} S_m$$, we split the numerator sum $$\sum_{m=1}^{M} S_m / \lvert C_m\rvert$$ into a rollout-average segment-length term $$L / M$$ and a within-rollout deviation term:

$$
\sum_{m=1}^{M}\frac{S_m}{\lvert C_m\rvert}
= \frac{M}{L}\,S + \sum_{m=1}^{M} S_m\!\left(\frac{1}{\lvert C_m\rvert} - \frac{M}{L}\right).
$$

Taking expectations and dividing by $$\mu_M$$ yields the exact three-term asymptotic decomposition

$$
\lim_{N \to \infty}\widehat{g}_{\mathrm{Seg}}
= \frac{1}{\mu_M}\mathbb{E}\!\left[\frac{M}{L}\right]\nabla_\theta J_x(\theta)
+ \frac{1}{\mu_M}\mathrm{Cov}\!\left(S,\; \frac{M}{L}\right)
+ \frac{1}{\mu_M}\mathbb{E}\!\left[\sum_{m=1}^{M} S_m\!\left(\frac{1}{\lvert C_m\rvert} - \frac{M}{L}\right)\right].
$$

This decomposition exposes both sources of $$\Theta(1)$$ bias in `seq-mean-token-mean`. The first term is a positive scalar multiple of the true policy gradient. The second term, $$\frac{1}{\mu_M}\mathrm{Cov}(S, M/L)$$, captures cross-rollout bias, compounding segment-count amplification (at fixed $$L$$, splitting a rollout into more segments increases its weight) with total-length suppression (at fixed $$M$$, longer rollouts receive smaller weight).

The third term captures within-rollout segment-length imbalance: even if every rollout had identical total length $$L$$ and identical segment count $$M$$, unequal segment lengths within a rollout assign positive excess weight to short segments ($$\lvert C_m\rvert < L / M$$) while downweighting long segments ($$\lvert C_m\rvert > L / M$$). This directly explains the _shared-policy role capture_ observed in multi-agent RL with shared parameters ([Zeng et al., 2026](#ref-marl-workflows)): when short-output planner or evaluator roles share weights $$\theta$$ with long-output solver roles, segment-level averaging hands the shorter roles gradient weight far exceeding their token share, pulling shared parameters toward their output distribution and degrading solver learning.

## References

1. <span id="ref-grpo"></span>Zhihong Shao et al. **DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.** 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

2. <span id="ref-dapo"></span>Qiying Yu et al. **DAPO: An Open-Source LLM Reinforcement Learning System at Scale.** 2025. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).

3. <span id="ref-compaction-rl"></span>Yujiang Li et al. **CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents.** 2026. [arXiv:2607.05378](https://arxiv.org/abs/2607.05378).

4. <span id="ref-ppo"></span>John Schulman et al. **Proximal Policy Optimization Algorithms.** 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

5. <span id="ref-agent-lightning"></span>Zhiyuan He et al. **Agent Lightning v1.0: Towards Harnessed Agentic RL.** 2026. [arXiv:2608.17528](https://arxiv.org/abs/2608.17528).

6. <span id="ref-marl-workflows"></span>Yifan Zeng et al. **When Does Multi-Agent RL Improve LLM Workflows? Workflow, Scale, and Policy-Sharing Tradeoffs.** 2026. [arXiv:2605.24202](https://arxiv.org/abs/2605.24202).

7. <span id="ref-search-r1"></span>Bowen Jin et al. **Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** 2025. [arXiv:2503.09516](https://arxiv.org/abs/2503.09516).

8. <span id="ref-reinforce"></span>Ronald J. Williams. **Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.** _Machine Learning_, 8, 229–256, 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696).

9. <span id="ref-scg"></span>John Schulman, Nicolas Heess, Theophane Weber, and Pieter Abbeel. **Gradient Estimation Using Stochastic Computation Graphs.** 2015. [arXiv:1506.05254](https://arxiv.org/abs/1506.05254).

10. <span id="ref-pact"></span>Jiayan Fu et al. **PACT: From Credit Assignment to Critic Alignment.** 2026. [arXiv:2609.26355](https://arxiv.org/abs/2609.26355).

11. <span id="ref-van-der-vaart"></span>A. W. van der Vaart. **Asymptotic Statistics.** Cambridge University Press, 1998. [doi:10.1017/CBO9780511802256](https://doi.org/10.1017/CBO9780511802256).

12. <span id="ref-dr-grpo"></span>Zichen Liu et al. **Understanding R1-Zero-Like Training: A Critical Perspective.** 2025. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).

<script defer src="{{ '/assets/js/harness-rl-figures.js' | relative_url }}"></script>
