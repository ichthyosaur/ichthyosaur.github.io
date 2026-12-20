---
layout: page
title: Blog
permalink: /blog/
nav: true
nav_order: 1
---

{% if site.posts.size > 0 %}

<ul class="post-list">
  {% for post in site.posts %}
    <li>
      <h2><a class="post-title" href="{{ post.url | relative_url }}">{{ post.title }}</a></h2>
      <p class="post-meta">
        {{ post.date | date: "%B %d, %Y" }}
        {% if post.tags.size > 0 %}
          &nbsp;&middot;&nbsp;
          {% for tag in post.tags %}
            <a href="{{ tag | slugify | prepend: '/blog/tag/' | relative_url }}"><i class="fa-solid fa-hashtag fa-sm"></i> {{ tag }}</a>
            {%- unless forloop.last %}&nbsp;{% endunless -%}
          {% endfor %}
        {% endif %}
      </p>
      {% if post.description %}<p>{{ post.description }}</p>{% endif %}
    </li>
  {% endfor %}
</ul>
<p class="rss-subscribe">
  <a href="{{ '/feed.xml' | relative_url }}"><i class="fa-solid fa-rss fa-sm"></i> RSS Feed</a>
</p>
{% else %}
No posts yet.
{% endif %}
