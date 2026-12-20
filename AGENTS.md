# Agent Guidelines for al-folio (v1.x)

**This file is the authoritative entry point for coding agents working in this repo.** Read it before making any change. It is intentionally short and tool-neutral; it links to the one place each longer-form fact lives.

`al-folio` v1.x is a **thin Jekyll starter, not a theme**. This repo owns starter wiring, example content, docs, and cross-plugin tests. All runtime — layouts, includes, Sass, Liquid tags, filters, feature JS — lives in versioned gems published under [`al-org-dev`](https://github.com/al-org-dev).

## Route your change

Find your change on the left; edit only what is on the right.

| Your change                                                                                                              | Goes in                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Dependency pin, plugin activation, feature flag                                                                          | this repo: `Gemfile` **and** `_config.yml` (both — see below)                                                 |
| Example/demo content, bibliography, data files                                                                           | this repo: `_pages`, `_posts`, `_projects`, `_news`, `_teachings`, `_books`, `_data`                          |
| Documentation                                                                                                            | this repo: `docs/` (long-form) or this file (agent rules)                                                     |
| Cross-plugin integration test, visual parity test                                                                        | this repo: `test/integration_*.sh`, `test/visual/`                                                            |
| Plugin catalog metadata                                                                                                  | this repo: `_data/featured_plugins.yml`                                                                       |
| A layout, include, or Sass partial                                                                                       | the owning gem — start with `al_folio_core`                                                                   |
| A Liquid tag or filter, or what a tag renders                                                                            | the gem that registers it — see the [delegation table](docs/ARCHITECTURE.md#wrapper-to-tag-to-gem-delegation) |
| Feature behavior (search, math, charts, comments, cookies, icons, CV, distill, analytics, images, newsletter, citations) | that feature's gem — see [`docs/BOUNDARIES.md`](docs/BOUNDARIES.md)                                           |
| Component/unit test for gem-owned behavior                                                                               | the owning gem, not here                                                                                      |
| A feature with no existing owner                                                                                         | open a plugin proposal issue first, then a standalone plugin repo                                             |

[`docs/BOUNDARIES.md`](docs/BOUNDARIES.md) is the authoritative area-to-gem table. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) explains how the pieces connect.

## Stop sign

**If your change would create any of these paths in this repo, it belongs in a gem instead:**

```
_layouts/   _includes/   _sass/   _scripts/   assets/tailwind/   tailwind.config.js   assets/webfonts/
```

`npm run lint:style-contract` fails CI when any of them exists here, and it also rejects `build:css` / `build:tailwind` npm scripts. Do not add a starter-local Tailwind or CSS build pipeline.

This restriction applies to **this repo only**. A user's own site created from this template _may_ legally shadow gem-owned files — see [local overrides: your site vs. this repo](docs/ARCHITECTURE.md#local-overrides-your-site-vs-this-repo).

## Three failures that produce no error message

Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#failure-modes-that-produce-no-error-message) for the full explanation. The short version:

1. **Features fail silently.** A feature renders only when its gem is loaded _and_ its flag is on _and_ the page opts in. Otherwise the Liquid tag emits an empty string — no warning, no error.
2. **`Gemfile` and `_config.yml` are two lists that must agree.** A plugin in only one of them is inert. Adding or removing a plugin means editing both. Repo dirs use hyphens (`al-folio-core`); gem/plugin ids use underscores (`al_folio_core`).
3. **This repo's effective baseurl is `/al-folio`.** `_config.yml` already sets it, so a plain `bundle exec jekyll build` is correct — that is what `deploy.yml`, `broken-links-site.yml` and `axe.yml` run. Passing `--baseurl /al-folio` is redundant but harmless; blanking the baseurl out is what renders the site unstyled with broken links. Dev server is at `http://localhost:4000/al-folio/`.

## Validated local command set

Run from the repo root, in this order:

```bash
bundle install
npm ci
npm run lint:prettier
npm run lint:style-contract
bundle exec jekyll build --baseurl /al-folio
bash test/integration_comments.sh
bash test/integration_plugin_toggles.sh
bash test/integration_distill.sh
bash test/integration_bootstrap_compat.sh
bash test/integration_upgrade_cli.sh
bash test/integration_css_minify.sh
bash test/integration_new_plugins.sh
npx playwright install chromium webkit
npm run test:visual
bundle exec al-folio upgrade audit
bundle exec al-folio upgrade overrides audit
bundle exec al-folio upgrade report
docker compose up -d
curl -fsS http://127.0.0.1:8080/al-folio/ >/dev/null
docker compose logs --tail=80
docker compose down
```

All seven `test/integration_*.sh` scripts are gated by `unit-tests.yml`; run the ones your change touches. Docker note: v1 uses `/srv/jekyll/bin/entry_point.sh` and serves from container-local `/tmp/_site` to avoid host bind-mount write deadlocks.

## Before you open a PR

- Keep starter work here; route runtime behavior to the owning plugin repo.
- Run `npm run lint:prettier` (Prettier with `@shopify/prettier-plugin-liquid`, `printWidth: 150`). `npx prettier . --write` fixes formatting.
- Keep docs aligned with v1 ownership, and keep each fact in one place — link rather than restate.
- If you create or keep local overrides of plugin-owned files, run `bundle exec al-folio upgrade overrides audit` and commit `.al-folio-overrides.yml` after review.

## Further reading

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — how the starter and gems fit together, silent failure modes, the v1 config contract, local overrides.
- [`docs/BOUNDARIES.md`](docs/BOUNDARIES.md) — authoritative area-to-gem ownership table and PR triage playbook.
- [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) — contributor workflow and agent tooling.
- [`docs/README.md`](docs/README.md) — index of all user and maintainer guides.
- `.agents/skills/al-folio-bootstrap/SKILL.md` — new-site setup workflow.
- `.agents/skills/al-folio-v1-migration/SKILL.md` — customized-fork migration and override drift auditing.
- `.codex/skills` and `.claude/skills` are symlinks to `.agents/skills` for agent-specific discovery.

## Personal publication conventions

- Permanently hold the draft "Beyond the MDP Formalism: A Martingale View of LLM Generation" in `local/held-posts/2026-09-27-martingale-view-of-llm-generation.md` (gitignored). Do not publish, stage, commit, push, or restore it to `_posts` unless the user explicitly authorizes publishing this specific article. Generic requests to push or publish do not lift this hold.

- Keep publication entries in `_bibliography/papers.bib`. Add a paper to homepage Selected Publications (`selected = {true}`) only when the user explicitly requests it; otherwise use `selected = {false}`.
- Mark corresponding authors with `†` appended to their BibTeX family names. Explain `* Equal contribution · † Corresponding authors` once on the Publications page, not in each entry or on the homepage. Mark equal contributors with `*` appended to their BibTeX family names only when the user specifies which authors contributed equally.
- Display Jiayan Fu in bold without an underline. Keep full author lists and readable spacing; do not reserve an empty thumbnail column for papers without previews.

## Website visual & interactive diagram style (Anthropic × Goodfire)

Default to a restrained **Anthropic Research × Goodfire Research** editorial aesthetic across the entire site, static figures, and interactive blog visualizations:

- **Full-site warm paper & dual-accent palette**:
  - Light mode: warm archival off-white canvas (`#f9faf5`), deep cool-charcoal ink (`#1d272a`), muted slate metadata (`#687275`), crisp `1px` hairlines (`#deded8` / `#e3e7e6`), warm neutral code background (`#f0f0eb`).
  - Dual accent split: restrained deep slate-blue (`#2f6fa8`) for body links; Goodfire burnt terracotta (`#c4650d`) for active navbar underlines, TOC active indicators, and focal emphasis.
  - Dark mode: calibrated warm-charcoal palette (`#181a1b` canvas, `#202325` surface, `#e8ecef` ink, `#2e3437` hairlines, `#6ba5d8` links, `#e8963e` terracotta accent).
- **Editorial framing hierarchy**:
  - Homepage highlights (`Selected Papers`, `Selected Blogs`, `Experience`): clean elevated white cards (`#ffffff`, `1px solid #deded8`, subtle radius, zero drop shadows).
  - `/blog/` and `/publications/` index lists: borderless editorial rows separated by `1px` hairlines (`#deded8`), no outer card boxes.
  - Blog interactive figures: breathe directly on the page canvas (`background: transparent; border: 0`) using soft, borderless flat tinted bands (`#f1f6f4`, `#f7f2e7`, `#f8eff2`, `#f5f5f1` in light mode; subtle 4–9% alpha washes in dark mode).
- **Typography**: `Source Serif 4` for headings, titles, and math symbols; `Inter` for body and UI; `JetBrains Mono` with `tabular-nums` for readouts, ticks, and uppercase tracked eyebrows (`9.5px`, `letter-spacing: 0.09em`). Use muted italic `Figure N: ...` captions below figures.
- **Interactive instrument UX (Goodfire pattern)**:
  - Use crisp `1px`-bordered segmented controls (`border-radius: 3px`) with `7×7px` colored square swatches (`■`) instead of chunky pill buttons.
  - Limit diagram semantic accents to at most 3 low-to-medium saturation tones: sage-teal (`#239b80`) for unbiased/baseline, burnt ochre (`#c4650d`) for secondary/moderate bias, and crimson/rose (`#c44839` / `#b53768`) for failure/reversal.
  - Include curated one-click regime presets alongside minimal hairline sliders (`1.5px` track, small square charcoal thumb), hover/focus causal isolation (dimming unrelated nodes/paths to ~15–22% opacity), and a clean left-bordered inspector line. Prefer exact closed-form or finite-support calculations over synthetic curves.
- **Anti-clutter & mandatory visual verification**:
  - Never use neon/rainbow palettes, CSS gradients, glowing shadows, decorative emojis inside diagrams, or bulky boxed legends (prefer direct inline curve labels).
  - Never place competing labels on the same horizontal edge of a narrow SVG node/box; center titles above, values below, and dedicate a separate metadata column.
  - Before reporting any new or edited visual/interactive figure or layout change as done, render it on the local Jekyll server and visually inspect a screenshot to confirm zero overlapping text, clipping, or dark-mode contrast issues.
