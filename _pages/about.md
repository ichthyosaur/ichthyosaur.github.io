---
layout: about
title: About
permalink: /
subtitle: "<strong>School of Mathematical Sciences, Peking University</strong>"

profile:
  align: right
  image: jiayan-fu-avatar.jpg
  image_circular: false
  more_info: >
    <div class="profile-socials">
      <a href="mailto:fujiayan@live.com" title="Email" aria-label="Email"><i class="fa-solid fa-envelope"></i> Email</a>
      <a href="https://github.com/ichthyosaur" title="GitHub" aria-label="GitHub" target="_blank" rel="external nofollow noopener"><i class="fa-brands fa-github"></i> GitHub</a>
      <a href="https://x.com/EclipsePKU" title="X" aria-label="X" target="_blank" rel="external nofollow noopener"><i class="fa-brands fa-x-twitter"></i> X</a>
      <a href="https://www.zhihu.com/people/itk-75" title="Zhihu" aria-label="Zhihu" target="_blank" rel="external nofollow noopener"><i class="fa-brands fa-zhihu zhihu-icon"></i> Zhihu</a>
    </div>

selected_papers: false
social: false
announcements:
  enabled: false
latest_posts:
  enabled: false
---

I am a master's student in Big Data at the School of Mathematical Sciences, Peking <span class="nowrap-emblem">University<img class="inline-emblem" src="{{ '/assets/img/pku-seal.svg' | relative_url }}" alt="Peking University seal"></span>, advised by [Dongyan Zhao](https://www.wict.pku.edu.cn/zhaodongyan/). Before joining PKU, I earned a bachelor's degree in Mathematics.

My research interests include Large Language Models and Reinforcement Learning, particularly understanding the mathematical mechanisms behind reinforcement learning for large language models through probability theory. Before shifting my focus to AI, my main interests in mathematics were analysis and probability theory.

My recent work mainly focuses on credit assignment in long-horizon tasks.

I am always happy to discuss research ideas in reinforcement learning for LLMs. You can reach me at [fujiayan@live.com](mailto:fujiayan@live.com).

<div class="research-pills" aria-label="Research interests">
  <span class="research-pill">Agentic RL</span>
  <span class="research-pill">Credit Assignment</span>
  <span class="research-pill">LLM Post-Training</span>
  <span class="research-pill">Probability &amp; RL Theory</span>
</div>

<div class="about-details" markdown="1">

<h2 id="selected-publications">Selected Papers</h2>

<div class="site-card featured-paper-card" markdown="1">

{% include selected_papers.liquid %}

<figure class="featured-paper-figure">
  <img class="diagram-light" src="{{ '/assets/img/publications/pact-ppo-workflow.png' | relative_url }}" alt="PPO and PACT training workflows compared." loading="lazy">
</figure>

<ul class="paper-highlights">
  <li><strong>Axiomatic token-level credit:</strong> Completeness, Prefix Consistency, and Neutrality uniquely characterize token-level credit, unifying OPD, RLOO, and GAE.</li>
  <li><strong>Credit sparsity &amp; critic error:</strong> Under bounded outcome rewards, token credit is approximately sparse and intermediate critic errors can rival the underlying credit signal.</li>
  <li><strong>Policy Aligned Critic Training (PACT):</strong> An Actor-then-Critic update order with importance-sampling correction keeps the critic aligned with the updated policy.</li>
</ul>

<div class="benchmark-grid" aria-label="PACT benchmark results">
  <div class="benchmark-panel">
    <div class="benchmark-title">Agentic Math <span class="benchmark-sub">(4-bench avg)</span></div>
    <div class="benchmark-row is-highlight">
      <span class="benchmark-label">PACT</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 91%;"></div></div>
      <span class="benchmark-val">72.87%</span>
    </div>
    <div class="benchmark-row">
      <span class="benchmark-label">GRPO</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 80%;"></div></div>
      <span class="benchmark-val">64.07%</span>
    </div>
    <div class="benchmark-row">
      <span class="benchmark-label">PPO</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 74.6%;"></div></div>
      <span class="benchmark-val">59.71%</span>
    </div>
  </div>
  <div class="benchmark-panel">
    <div class="benchmark-title">SWE-bench Verified <span class="benchmark-sub">(pass rate)</span></div>
    <div class="benchmark-row is-highlight">
      <span class="benchmark-label">PACT</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 90%;"></div></div>
      <span class="benchmark-val">67.4%</span>
    </div>
    <div class="benchmark-row">
      <span class="benchmark-label">GRPO</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 87.3%;"></div></div>
      <span class="benchmark-val">65.4%</span>
    </div>
    <div class="benchmark-row">
      <span class="benchmark-label">PPO</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 86.8%;"></div></div>
      <span class="benchmark-val">65.0%</span>
    </div>
    <div class="benchmark-row">
      <span class="benchmark-label">SAO</span>
      <div class="benchmark-track"><div class="benchmark-fill" style="width: 84.9%;"></div></div>
      <span class="benchmark-val">63.6%</span>
    </div>
  </div>
</div>

</div>

## Selected Blogs

<div class="selected-blogs-grid">
  <a class="site-card blog-teaser-card" href="{% post_url 2026-12-16-harness-rl-loss-normalization %}">
    <div class="blog-teaser-media is-artwork">
      <img src="{{ '/assets/img/blog/harness-rl-hero.jpg' | relative_url }}" alt="Architectural watercolor illustration of a Harness RL token-level DAG" loading="lazy">
    </div>
    <div class="blog-teaser-body">
      <div class="blog-teaser-date">December 16, 2026</div>
      <div class="blog-teaser-title">Loss Normalization in Harness RL: An Asymptotic Policy Gradient Theorem on DAGs</div>
      <p class="blog-teaser-desc">Batch-wide token-mean stays asymptotically unbiased on random token DAGs, whereas rollout- and segment-level normalizations carry permanent bias.</p>
    </div>
  </a>

  <a class="site-card blog-teaser-card" href="{% post_url 2026-10-09-sao-critic-updates %}">
    <div class="blog-teaser-media is-artwork">
      <img src="{{ '/assets/img/blog/sao-critic-hero.jpg' | relative_url }}" alt="Watercolor study contrasting an independent channel with an inward-coiling spiral" loading="lazy">
    </div>
    <div class="blog-teaser-body">
      <div class="blog-teaser-date">October 9, 2026</div>
      <div class="blog-teaser-title">In-Sample Bias in SAO's Critic Updates</div>
      <p class="blog-teaser-desc">Why lowering critic loss on the current rollout batch introduces in-sample leakage and does not yield better value estimates for the actor.</p>
    </div>
  </a>
</div>

## Experience

<div class="site-card experience-card">
  <div class="experience-header">
    <div class="experience-heading">
      <img src="{{ '/assets/img/rednote-icon.ico' | relative_url }}" alt="RedNote logo" width="18" height="18">
      <strong>Foundation Model Algorithm Intern · RedNote, AllSpark</strong>
    </div>
    <span class="experience-date">April 2026 – Present</span>
  </div>
  <p class="experience-desc">My work mainly focuses on agentic reinforcement learning, especially its algorithms.</p>
</div>

</div>
