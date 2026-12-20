---
layout: page
title: Blog
permalink: /blog/
nav: true
nav_order: 1
---

{% if site.posts.size > 0 %}

<ul class="post-list blog-card-list">
  {% for post in site.posts %}
    {% assign read_time = post.content | number_of_words | divided_by: 200 | plus: 1 %}
    <li class="site-card blog-list-card">
      <div class="blog-row-grid{% if post.thumbnail %} has-thumb{% endif %}">
        <div class="blog-row-content">
          <p class="post-meta blog-card-meta">
            <span>{{ post.date | date: "%B %d, %Y" }}</span>
            <span class="meta-dot">&middot;</span>
            <span>{{ read_time }} min read</span>
          </p>
          <h2 class="blog-card-title"><a class="post-title" href="{{ post.url | relative_url }}">{{ post.title }}</a></h2>
          {% if post.description %}<p class="blog-card-desc">{{ post.description }}</p>{% endif %}
          {% if post.tags.size > 0 %}
            <div class="blog-tag-pills">
              {% for tag in post.tags %}
                <a class="blog-tag-pill" href="{{ tag | slugify | prepend: '/blog/tag/' | relative_url }}"># {{ tag }}</a>
              {% endfor %}
            </div>
          {% endif %}
        </div>
        {% if post.thumbnail %}
          <a class="blog-row-thumb" href="{{ post.url | relative_url }}" aria-label="{{ post.title }}">
            <img src="{{ post.thumbnail | relative_url }}" alt="{{ post.title }}" loading="lazy">
          </a>
        {% endif %}
      </div>
    </li>
  {% endfor %}
</ul>
{% else %}
No posts yet.
{% endif %}
