(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /* =========================================================================
   * Figure 1: Goodfire-inspired Token-Level DAG & Gradient Weighting
   * ========================================================================= */
  function initDagFigure() {
    const root = document.getElementById("fig-harness-dag");
    if (!root) return;

    const svg = root.querySelector("svg.gf-dag-svg");
    const buttons = Array.from(root.querySelectorAll("[data-norm-mode]"));
    const inspectOut = root.querySelector("[data-dag-inspect]");

    // Batch of 2 rollouts:
    // tau_1 (short): L1 = 9,  M1 = 2 -> Plan (3), Solve (6)
    // tau_2 (long):  L2 = 24, M2 = 5 -> Plan (3), Subagent A (8), Subagent B (7), Compact (3), Verify (3)
    const L_TOTAL = 33;
    const M_TOTAL = 7;
    const L1 = 9;
    const L2 = 24;

    const segments = [
      { id: "c11", rollout: 1, label: "Plan", count: 3, x0: 162, y: 68, dx: 20, parents: [], children: ["c12"] },
      { id: "c12", rollout: 1, label: "Solve", count: 6, x0: 274, y: 68, dx: 20, parents: ["c11"], children: [] },

      { id: "c21", rollout: 2, label: "Plan", count: 3, x0: 162, y: 222, dx: 20, parents: [], children: ["c22", "c23"] },
      { id: "c22", rollout: 2, label: "Subagent A", count: 8, x0: 274, y: 170, dx: 20, parents: ["c21"], children: ["c24"] },
      { id: "c23", rollout: 2, label: "Subagent B", count: 7, x0: 274, y: 274, dx: 20, parents: ["c21"], children: ["c24"] },
      { id: "c24", rollout: 2, label: "Compact", count: 3, x0: 506, y: 222, dx: 20, parents: ["c22", "c23"], children: ["c25"] },
      { id: "c25", rollout: 2, label: "Verify", count: 3, x0: 618, y: 222, dx: 20, parents: ["c24"], children: [] },
    ];

    const segById = Object.fromEntries(segments.map((s) => [s.id, s]));

    function relWeight(seg, mode) {
      if (mode === "tm") return 1.0;
      if (mode === "rollout") {
        const Li = seg.rollout === 1 ? L1 : L2;
        return L_TOTAL / (2 * Li);
      }
      return L_TOTAL / (M_TOTAL * seg.count);
    }

    function batchSharePct(seg, mode) {
      if (mode === "tm") return (seg.count / L_TOTAL) * 100;
      if (mode === "rollout") {
        const Li = seg.rollout === 1 ? L1 : L2;
        return (seg.count / (2 * Li)) * 100;
      }
      return (1 / M_TOTAL) * 100;
    }

    const modeDefaultNotes = {
      tm: "All 33 action tokens share uniform weight (1.00×). Hover any segment to inspect its causal path and gradient share.",
      rollout: "Short rollout τ₁ tokens are amplified to 1.83× while long DAG τ₂ tokens drop to 0.69× (2.67× skew).",
      seg: "Short 3-token segments (Plan, Compact, Verify) jump to 1.57× while 8-token Subagent A drops to 0.59× — shared-policy role capture.",
    };

    const defs = el("defs");
    function makeArrow(id, cls) {
      const m = el("marker", {
        id,
        viewBox: "0 0 8 8",
        refX: "7",
        refY: "4",
        markerWidth: "5.5",
        markerHeight: "5.5",
        orient: "auto",
      });
      m.appendChild(el("path", { d: "M 1 1.5 L 6.8 4 L 1 6.5 z", class: cls }));
      defs.appendChild(m);
    }
    makeArrow("gf-arr-teal", "gf-arr-teal");
    makeArrow("gf-arr-ochre", "gf-arr-ochre");
    makeArrow("gf-arr-crimson", "gf-arr-crimson");
    makeArrow("gf-arr-muted", "gf-arr-muted");
    svg.appendChild(defs);

    // Column eyebrows (Goodfire style: clean tracked uppercase above bands)
    svg.appendChild(el("text", { x: 16, y: 14, class: "gf-col-eyebrow" }, "ROLLOUT"));
    svg.appendChild(el("text", { x: 144, y: 14, class: "gf-col-eyebrow" }, "TOKEN-LEVEL DAG & INTERCEPTED SEGMENTS"));
    svg.appendChild(el("text", { x: 744, y: 14, "text-anchor": "end", class: "gf-col-eyebrow" }, "ROLLOUT SHARE"));

    // Soft flat horizontal bands (Goodfire subcircuit-multiplexing style, zero border)
    const band1 = el("rect", { x: 0, y: 24, width: 760, height: 88, rx: 4, class: "gf-band gf-band-1" });
    const band2 = el("rect", { x: 0, y: 124, width: 760, height: 196, rx: 4, class: "gf-band gf-band-2" });
    svg.appendChild(band1);
    svg.appendChild(band2);

    // Left lane headers
    const r1Title = el("text", { x: 16, y: 58, class: "gf-lane-title" }, "Rollout τ₁");
    const r1Sub = el("text", { x: 16, y: 74, class: "gf-lane-sub" }, "Short chain");
    const r1Meta = el("text", { x: 16, y: 90, class: "gf-lane-mono" }, "L₁ = 9 · M₁ = 2");
    svg.appendChild(r1Title);
    svg.appendChild(r1Sub);
    svg.appendChild(r1Meta);

    const r2Title = el("text", { x: 16, y: 208, class: "gf-lane-title" }, "Rollout τ₂");
    const r2Sub = el("text", { x: 16, y: 224, class: "gf-lane-sub" }, "Fork–join + compact");
    const r2Meta = el("text", { x: 16, y: 240, class: "gf-lane-mono" }, "L₂ = 24 · M₂ = 5");
    svg.appendChild(r2Title);
    svg.appendChild(r2Sub);
    svg.appendChild(r2Meta);

    // Right-side rollout share summaries
    const share1Val = el("text", { x: 744, y: 66, "text-anchor": "end", class: "gf-share-val" }, "27.3%");
    const share1Sub = el("text", { x: 744, y: 81, "text-anchor": "end", class: "gf-share-sub" }, "of batch grad");
    svg.appendChild(share1Val);
    svg.appendChild(share1Sub);

    const share2Val = el("text", { x: 744, y: 220, "text-anchor": "end", class: "gf-share-val" }, "72.7%");
    const share2Sub = el("text", { x: 744, y: 235, "text-anchor": "end", class: "gf-share-sub" }, "of batch grad");
    svg.appendChild(share2Val);
    svg.appendChild(share2Sub);

    const padX = 14;
    const padY = 15;
    function boxOf(seg) {
      const w = (seg.count - 1) * seg.dx + padX * 2;
      return { x: seg.x0 - padX, y: seg.y - padY, w, h: padY * 2, cx: seg.x0 - padX + w / 2 };
    }

    // Sweeping dashed/solid Bezier edges between segments
    const edgeList = [
      ["c11", "c12"],
      ["c21", "c22"],
      ["c21", "c23"],
      ["c22", "c24"],
      ["c23", "c24"],
      ["c24", "c25"],
    ];

    const edgesLayer = el("g", { class: "gf-edges" });
    const edgeViews = [];
    for (const [fromId, toId] of edgeList) {
      const a = boxOf(segById[fromId]);
      const b = boxOf(segById[toId]);
      const sx = a.x + a.w + 2;
      const sy = segById[fromId].y;
      const ex = b.x - 4;
      const ey = segById[toId].y;
      const mx = (sx + ex) / 2;
      const path = el("path", {
        d: `M ${sx} ${sy} C ${mx} ${sy}, ${mx} ${ey}, ${ex} ${ey}`,
        class: "gf-edge",
        "marker-end": "url(#gf-arr-teal)",
      });
      edgesLayer.appendChild(path);
      edgeViews.push({ fromId, toId, rollout: segById[fromId].rollout, path });
    }
    svg.appendChild(edgesLayer);

    // Render segments
    const segViews = [];
    for (const seg of segments) {
      const b = boxOf(seg);
      const g = el("g", { class: "gf-seg", "data-seg-id": seg.id });

      const rect = el("rect", {
        x: b.x,
        y: b.y,
        width: b.w,
        height: b.h,
        rx: 5,
        class: "gf-seg-frame",
      });
      g.appendChild(rect);

      if (seg.count > 1) {
        g.appendChild(
          el("line", {
            x1: seg.x0,
            y1: seg.y,
            x2: seg.x0 + (seg.count - 1) * seg.dx,
            y2: seg.y,
            class: "gf-intra-line",
          })
        );
      }

      // Clean centered title above
      const title = el("text", { x: b.cx, y: b.y - 7, "text-anchor": "middle", class: "gf-seg-name" }, seg.label);
      g.appendChild(title);

      // Clean centered weight readout below (plain crisp tabular mono, no bulky pill!)
      const wLabel = el("text", { x: b.cx, y: b.y + b.h + 13, "text-anchor": "middle", class: "gf-seg-weight" }, "1.00×");
      g.appendChild(wLabel);

      const dots = [];
      for (let k = 0; k < seg.count; k++) {
        const dot = el("circle", {
          cx: seg.x0 + k * seg.dx,
          cy: seg.y,
          r: 4.6,
          class: "gf-node",
        });
        g.appendChild(dot);
        dots.push(dot);
      }

      svg.appendChild(g);
      segViews.push({ seg, g, rect, title, wLabel, dots });
    }

    let currentMode = "tm";
    let hoveredId = null;

    function getCausalSet(startId) {
      const set = new Set([startId]);
      const up = [startId];
      while (up.length) {
        const cur = segById[up.pop()];
        for (const p of cur.parents) {
          if (!set.has(p)) {
            set.add(p);
            up.push(p);
          }
        }
      }
      const down = [startId];
      while (down.length) {
        const cur = segById[down.pop()];
        for (const c of cur.children) {
          if (!set.has(c)) {
            set.add(c);
            down.push(c);
          }
        }
      }
      return set;
    }

    function render() {
      for (const btn of buttons) {
        const active = btn.dataset.normMode === currentMode;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      }

      // Band tint state
      band1.setAttribute("class", `gf-band gf-band-1 is-${currentMode}`);
      band2.setAttribute("class", `gf-band gf-band-2 is-${currentMode}`);

      // Rollout gradient share
      if (currentMode === "tm") {
        share1Val.textContent = "27.3%";
        share2Val.textContent = "72.7%";
      } else if (currentMode === "rollout") {
        share1Val.textContent = "50.0%";
        share2Val.textContent = "50.0%";
      } else {
        share1Val.textContent = "28.6%";
        share2Val.textContent = "71.4%";
      }

      const causal = hoveredId ? getCausalSet(hoveredId) : null;

      for (const { seg, g, rect, wLabel, dots } of segViews) {
        const w = relWeight(seg, currentMode);
        wLabel.textContent = `${w.toFixed(2)}×`;

        const r = Math.max(3.4, Math.min(6.4, 4.6 * Math.pow(w, 0.52)));
        let tone = "teal";
        if (currentMode === "rollout") {
          tone = w > 1.1 ? "ochre" : "muted";
        } else if (currentMode === "seg") {
          tone = w > 1.2 ? "crimson" : "muted";
        }

        const dimmed = causal && !causal.has(seg.id);
        const focused = hoveredId === seg.id;
        g.style.opacity = dimmed ? "0.22" : "1";

        rect.setAttribute("class", `gf-seg-frame is-${tone}${focused ? " is-focused" : ""}`);
        wLabel.setAttribute("class", `gf-seg-weight is-${tone}`);
        for (const dot of dots) {
          dot.setAttribute("r", r.toFixed(2));
          dot.setAttribute("class", `gf-node is-${tone}`);
        }
      }

      for (const { fromId, toId, rollout, path } of edgeViews) {
        const inCausal = !causal || (causal.has(fromId) && causal.has(toId));
        let tone = "teal";
        if (currentMode === "rollout") tone = rollout === 1 ? "ochre" : "muted";
        if (currentMode === "seg") tone = "crimson";

        path.setAttribute("class", `gf-edge is-${tone}${currentMode !== "tm" ? " is-dashed" : ""}`);
        path.setAttribute("marker-end", `url(#gf-arr-${tone})`);
        path.style.opacity = inCausal ? (tone === "muted" ? "0.45" : "0.85") : "0.14";
      }

      if (inspectOut) {
        if (hoveredId) {
          const s = segById[hoveredId];
          const w = relWeight(s, currentMode);
          const pct = batchSharePct(s, currentMode);
          inspectOut.innerHTML =
            `<strong>${s.label}</strong> (τ<sub>${s.rollout}</sub>, ${s.count} tokens) — ` +
            `per-token weight <strong>${w.toFixed(2)}×</strong> · ` +
            `accounts for <strong>${pct.toFixed(1)}%</strong> of total batch gradient ` +
            `<span class="gf-inspect-dim">(true token share: ${((s.count / L_TOTAL) * 100).toFixed(1)}%)</span>`;
        } else {
          inspectOut.textContent = modeDefaultNotes[currentMode];
        }
      }
    }

    for (const btn of buttons) {
      btn.addEventListener("click", () => {
        currentMode = btn.dataset.normMode;
        render();
      });
    }

    for (const { seg, g } of segViews) {
      g.addEventListener("mouseenter", () => {
        hoveredId = seg.id;
        render();
      });
      g.addEventListener("mouseleave", () => {
        hoveredId = null;
        render();
      });
    }

    render();
  }

  /* =========================================================================
   * Figure 2: Goodfire-inspired Exact Finite-Batch Bias & Reversal Instrument
   * ========================================================================= */
  function initBiasExplorer() {
    const root = document.getElementById("fig-bias-explorer");
    if (!root) return;

    const compassSvg = root.querySelector("svg.gf-compass-svg");
    const curveSvg = root.querySelector("svg.gf-curve-svg");
    const presets = Array.from(root.querySelectorAll("[data-preset]"));

    const sliderN = root.querySelector('input[data-param="N"]');
    const sliderR = root.querySelector('input[data-param="r"]');
    const sliderAlpha = root.querySelector('input[data-param="alpha"]');

    const valN = root.querySelector('[data-val="N"]');
    const valR = root.querySelector('[data-val="r"]');
    const valAlpha = root.querySelector('[data-val="alpha"]');

    const readTm = root.querySelector('[data-read="tm"]');
    const readRollout = root.querySelector('[data-read="rollout"]');
    const readStatus = root.querySelector('[data-read="status"]');

    const PRESET_MAP = {
      mild: { N: 16, r: 3.0, alpha: 0.7 },
      skew: { N: 16, r: 5.0, alpha: 1.25 },
      reversal: { N: 16, r: 5.0, alpha: 1.95 },
    };

    const BETA = 0.65;
    const MAX_N = 64;

    const logFact = [0];
    for (let i = 1; i <= MAX_N; i++) logFact[i] = logFact[i - 1] + Math.log(i);

    function exactTokenMeanExpected(N, r, alpha) {
      let gx = 0;
      let gy = 0;
      const s1x = 1 - alpha;
      const s1y = BETA;
      const s2x = 1 + alpha;
      const s2y = -BETA;
      const logHalfN = -N * Math.LN2;

      for (let k = 0; k <= N; k++) {
        const p = Math.exp(logFact[N] - logFact[k] - logFact[N - k] + logHalfN);
        const denom = k + (N - k) * r;
        gx += (p * (k * s1x + (N - k) * s2x)) / denom;
        gy += (p * (k * s1y + (N - k) * s2y)) / denom;
      }
      return { x: gx, y: gy };
    }

    function angleDeg(vec) {
      return (Math.atan2(Math.abs(vec.y), vec.x) * 180) / Math.PI;
    }

    // Compass SVG (viewBox 0 0 296 232)
    const cx = 148;
    const cy = 122;
    const R_CIRCLE = 72;

    const cDefs = el("defs");
    function addMarker(id, cls) {
      const m = el("marker", {
        id,
        viewBox: "0 0 10 10",
        refX: "8",
        refY: "5",
        markerWidth: "6",
        markerHeight: "6",
        orient: "auto",
      });
      m.appendChild(el("path", { d: "M 1 2 L 8.5 5 L 1 8 z", class: cls }));
      cDefs.appendChild(m);
    }
    addMarker("gf-m-true", "gf-marker-true");
    addMarker("gf-m-tm", "gf-marker-tm");
    addMarker("gf-m-ochre", "gf-marker-ochre");
    addMarker("gf-m-crimson", "gf-marker-crimson");
    compassSvg.appendChild(cDefs);

    const reversalHalf = el("path", {
      d: `M ${cx} ${cy - R_CIRCLE} A ${R_CIRCLE} ${R_CIRCLE} 0 0 0 ${cx} ${cy + R_CIRCLE} Z`,
      class: "gf-reversal-zone",
    });
    compassSvg.appendChild(reversalHalf);

    compassSvg.appendChild(el("circle", { cx, cy, r: R_CIRCLE, class: "gf-compass-ring" }));
    compassSvg.appendChild(el("circle", { cx, cy, r: R_CIRCLE * 0.5, class: "gf-compass-inner" }));
    compassSvg.appendChild(el("line", { x1: cx, y1: cy - R_CIRCLE - 8, x2: cx, y2: cy + R_CIRCLE + 8, class: "gf-axis-dash" }));
    compassSvg.appendChild(el("line", { x1: cx - R_CIRCLE - 8, y1: cy, x2: cx + R_CIRCLE + 8, y2: cy, class: "gf-axis-hair" }));

    compassSvg.appendChild(el("text", { x: cx + 8, y: 22, class: "gf-axis-note" }, "ASCENT"));
    const revLabel = el("text", { x: cx - 8, y: 22, "text-anchor": "end", class: "gf-axis-note" }, "REVERSAL (>90°)");
    compassSvg.appendChild(revLabel);

    compassSvg.appendChild(
      el("line", {
        x1: cx,
        y1: cy,
        x2: cx + R_CIRCLE + 2,
        y2: cy,
        class: "gf-vec-true",
        "marker-end": "url(#gf-m-true)",
      })
    );
    compassSvg.appendChild(el("text", { x: cx + R_CIRCLE + 10, y: cy + 4, class: "gf-lbl-true" }, "∇J"));

    const vecRollout = el("line", { x1: cx, y1: cy, x2: cx, y2: cy, class: "gf-vec-ochre" });
    const vecTm = el("line", { x1: cx, y1: cy, x2: cx, y2: cy, class: "gf-vec-tm", "marker-end": "url(#gf-m-tm)" });
    const lblRollout = el("text", { x: cx, y: cy, class: "gf-lbl-ochre" }, "Rollout");
    const lblTm = el("text", { x: cx, y: cy, class: "gf-lbl-tm" }, "TM");

    compassSvg.appendChild(vecRollout);
    compassSvg.appendChild(vecTm);
    compassSvg.appendChild(lblRollout);
    compassSvg.appendChild(lblTm);
    compassSvg.appendChild(el("circle", { cx, cy, r: 3, class: "gf-origin" }));

    // Curve SVG (viewBox 0 0 392 232)
    const padL = 44;
    const padR = 16;
    const padT = 22;
    const padB = 34;
    const plotW = 392 - padL - padR;
    const plotH = 232 - padT - padB;

    const xOfN = (n) => padL + ((n - 1) / (MAX_N - 1)) * plotW;
    const yOfDeg = (deg, maxDeg) => padT + plotH - (Math.min(deg, maxDeg) / maxDeg) * plotH;

    const gridG = el("g");
    curveSvg.appendChild(gridG);

    curveSvg.appendChild(el("line", { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH, class: "gf-plot-axis" }));
    curveSvg.appendChild(el("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, class: "gf-plot-axis" }));

    for (const tick of [1, 16, 32, 48, 64]) {
      const tx = xOfN(tick);
      curveSvg.appendChild(el("line", { x1: tx, y1: padT + plotH, x2: tx, y2: padT + plotH + 4, class: "gf-plot-axis" }));
      curveSvg.appendChild(el("text", { x: tx, y: padT + plotH + 16, "text-anchor": "middle", class: "gf-tick" }, String(tick)));
    }
    curveSvg.appendChild(el("text", { x: padL + plotW / 2, y: 226, "text-anchor": "middle", class: "gf-axis-title" }, "Batch size N"));
    curveSvg.appendChild(
      el(
        "text",
        {
          x: 12,
          y: padT + plotH / 2,
          "text-anchor": "middle",
          transform: `rotate(-90 12 ${padT + plotH / 2})`,
          class: "gf-axis-title",
        },
        "Angular error Δθ"
      )
    );

    const threshLine = el("line", { x1: padL, y1: padT, x2: padL + plotW, y2: padT, class: "gf-thresh-line" });
    const threshLabel = el("text", { x: padL + 6, y: padT, class: "gf-thresh-lbl" }, "90° reversal");
    curveSvg.appendChild(threshLine);
    curveSvg.appendChild(threshLabel);

    const areaTm = el("path", { d: "", class: "gf-area-tm" });
    const lineRollout = el("line", { x1: padL, y1: padT, x2: padL + plotW, y2: padT, class: "gf-curve-ochre" });
    const pathTm = el("path", { d: "", class: "gf-curve-tm" });
    const cursorLine = el("line", { x1: padL, y1: padT, x2: padL, y2: padT + plotH, class: "gf-cursor" });
    const dotRollout = el("circle", { cx: padL, cy: padT, r: 4, class: "gf-dot-ochre" });
    const dotTm = el("circle", { cx: padL, cy: padT, r: 4, class: "gf-dot-tm" });

    const inlineRollout = el("text", { x: padL + plotW - 4, y: padT, "text-anchor": "end", class: "gf-inline-ochre" }, "rollout-level Θ(1)");
    const inlineTm = el("text", { x: padL + plotW - 4, y: padT, "text-anchor": "end", class: "gf-inline-tm" }, "token-mean O(1/N)");

    curveSvg.appendChild(areaTm);
    curveSvg.appendChild(lineRollout);
    curveSvg.appendChild(pathTm);
    curveSvg.appendChild(cursorLine);
    curveSvg.appendChild(dotRollout);
    curveSvg.appendChild(dotTm);
    curveSvg.appendChild(inlineRollout);
    curveSvg.appendChild(inlineTm);

    function syncPresetButtons(N, r, alpha) {
      for (const btn of presets) {
        const p = PRESET_MAP[btn.dataset.preset];
        const match = p && p.N === N && Math.abs(p.r - r) < 0.01 && Math.abs(p.alpha - alpha) < 0.01;
        btn.classList.toggle("is-active", match);
        btn.setAttribute("aria-pressed", String(match));
      }
    }

    function update() {
      const N = Number(sliderN.value);
      const r = Number(sliderR.value);
      const alpha = Number(sliderAlpha.value);

      valN.textContent = String(N);
      valR.textContent = `${r.toFixed(1)}×`;
      valAlpha.textContent = alpha.toFixed(2);
      syncPresetButtons(N, r, alpha);

      const pts = [];
      for (let n = 1; n <= MAX_N; n++) {
        const g = exactTokenMeanExpected(n, r, alpha);
        pts.push({ n, g, deg: angleDeg(g) });
      }

      const rolloutVec = pts[0].g;
      const rolloutDeg = pts[0].deg;
      const curTm = pts[N - 1];
      const isReversal = rolloutDeg > 90;

      function placeVec(lineEl, lblEl, vec, extraRad, isRev) {
        const norm = Math.hypot(vec.x, vec.y) || 1;
        const ux = vec.x / norm;
        const uy = -vec.y / norm;
        const len = R_CIRCLE - 5;
        lineEl.setAttribute("x2", (cx + ux * len).toFixed(1));
        lineEl.setAttribute("y2", (cy + uy * len).toFixed(1));

        const ang = Math.atan2(uy, ux) + extraRad;
        const lx = cx + Math.cos(ang) * (R_CIRCLE + 15);
        const ly = cy + Math.sin(ang) * (R_CIRCLE + 15) + 4;
        lblEl.setAttribute("x", lx.toFixed(1));
        lblEl.setAttribute("y", ly.toFixed(1));
        lblEl.setAttribute("text-anchor", Math.cos(ang) < -0.25 ? "end" : Math.cos(ang) > 0.25 ? "start" : "middle");

        if (isRev !== undefined) {
          lineEl.setAttribute("class", isRev ? "gf-vec-crimson" : "gf-vec-ochre");
          lineEl.setAttribute("marker-end", isRev ? "url(#gf-m-crimson)" : "url(#gf-m-ochre)");
          lblEl.setAttribute("class", isRev ? "gf-lbl-crimson" : "gf-lbl-ochre");
        }
      }

      const sepClose = Math.abs(rolloutDeg - curTm.deg) < 16;
      const tmNearAxis = curTm.deg < 14;
      placeVec(vecRollout, lblRollout, rolloutVec, sepClose ? -0.15 : 0, isReversal);
      placeVec(vecTm, lblTm, curTm.g, sepClose ? 0.25 : tmNearAxis ? -0.22 : 0);

      reversalHalf.classList.toggle("is-active", isReversal);
      revLabel.classList.toggle("is-active", isReversal);

      const maxDeg = rolloutDeg > 82 ? 180 : 90;
      const yTicks = maxDeg === 180 ? [0, 45, 90, 135, 180] : [0, 30, 60, 90];

      while (gridG.firstChild) gridG.removeChild(gridG.firstChild);
      for (const deg of yTicks) {
        const y = yOfDeg(deg, maxDeg);
        if (deg > 0) {
          gridG.appendChild(el("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, class: "gf-grid" }));
        }
        gridG.appendChild(el("text", { x: padL - 7, y: y + 3.5, "text-anchor": "end", class: "gf-tick" }, `${deg}°`));
      }

      const y90 = yOfDeg(90, maxDeg);
      threshLine.setAttribute("y1", y90.toFixed(1));
      threshLine.setAttribute("y2", y90.toFixed(1));
      threshLine.style.opacity = maxDeg === 180 ? "1" : "0";
      threshLabel.setAttribute("y", (y90 - 5).toFixed(1));
      threshLabel.style.opacity = maxDeg === 180 ? "1" : "0";

      const yRoll = yOfDeg(rolloutDeg, maxDeg);
      lineRollout.setAttribute("y1", yRoll.toFixed(1));
      lineRollout.setAttribute("y2", yRoll.toFixed(1));
      lineRollout.setAttribute("class", isReversal ? "gf-curve-crimson" : "gf-curve-ochre");

      const d = pts.map((p, idx) => `${idx === 0 ? "M" : "L"} ${xOfN(p.n).toFixed(1)} ${yOfDeg(p.deg, maxDeg).toFixed(1)}`).join(" ");
      pathTm.setAttribute("d", d);
      areaTm.setAttribute(
        "d",
        `${d} L ${xOfN(MAX_N).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${xOfN(1).toFixed(1)} ${(padT + plotH).toFixed(1)} Z`
      );

      const cxN = xOfN(N);
      const cyTm = yOfDeg(curTm.deg, maxDeg);
      cursorLine.setAttribute("x1", cxN.toFixed(1));
      cursorLine.setAttribute("x2", cxN.toFixed(1));
      dotRollout.setAttribute("cx", cxN.toFixed(1));
      dotRollout.setAttribute("cy", yRoll.toFixed(1));
      dotRollout.setAttribute("class", isReversal ? "gf-dot-crimson" : "gf-dot-ochre");
      dotTm.setAttribute("cx", cxN.toFixed(1));
      dotTm.setAttribute("cy", cyTm.toFixed(1));

      const rollLblY = yRoll < padT + 18 ? yRoll + 14 : yRoll - 7;
      inlineRollout.setAttribute("y", rollLblY.toFixed(1));
      inlineRollout.setAttribute("class", isReversal ? "gf-inline-crimson" : "gf-inline-ochre");

      const endTmY = yOfDeg(pts[MAX_N - 1].deg, maxDeg);
      inlineTm.setAttribute("y", Math.min(padT + plotH - 8, endTmY - 8).toFixed(1));

      readTm.textContent = `${curTm.deg.toFixed(1)}°`;
      readRollout.textContent = `${rolloutDeg.toFixed(1)}°`;
      readRollout.classList.toggle("is-reversal", isReversal);
      if (readStatus) {
        readStatus.textContent = isReversal
          ? "Gradient reversal: rollout-level points strictly downhill (⟨E[g], ∇J⟩ < 0)."
          : `At N = ${N}, batch-wide token-mean cuts angular error by ${(rolloutDeg / Math.max(curTm.deg, 0.05)).toFixed(1)}×.`;
        readStatus.classList.toggle("is-reversal", isReversal);
      }
    }

    for (const btn of presets) {
      btn.addEventListener("click", () => {
        const p = PRESET_MAP[btn.dataset.preset];
        if (!p) return;
        sliderN.value = String(p.N);
        sliderR.value = String(p.r);
        sliderAlpha.value = String(p.alpha);
        update();
      });
    }

    for (const s of [sliderN, sliderR, sliderAlpha]) {
      s.addEventListener("input", update);
    }
    update();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      initDagFigure();
      initBiasExplorer();
    });
  } else {
    initDagFigure();
    initBiasExplorer();
  }
})();
