(function() {
  const root = document.getElementById("{{DOM_ID}}");
  if (!root) return;
  const svgMount = document.getElementById("{{DOM_ID}}_svg_mount");
  const dataMap = {{CONTACTS_JSON}};
  const scene = {{SCENE_JSON}};
  let currentCid = "{{DEFAULT_CID}}";

  function applyImpedanceLegend(mountEl) {
    const leg = mountEl.querySelector('g[transform="translate(18, 458)"]');
    if (!leg) return;
    const rects = Array.from(leg.querySelectorAll("rect"));
    const texts = Array.from(leg.querySelectorAll("text"));
    const circles = Array.from(leg.querySelectorAll("circle"));
    circles.forEach(c => c.setAttribute("display", "none"));

    const i18n = scene.i18n || {};
    const isCvd = Boolean(scene.colorblind_safe);
    if (rects[0] && texts[0]) {
      rects[0].setAttribute("fill", "#E2E8F0");
      rects[0].setAttribute("stroke", "#64748B");
      texts[0].setAttribute("fill", "#1E293B");
      texts[0].textContent = i18n.leg_nom || "Nominal (250–3kΩ)";
    }
    if (rects[1] && texts[1]) {
      rects[1].setAttribute("x", "138");
      rects[1].setAttribute("fill", "#FDE68A");
      rects[1].setAttribute("stroke", isCvd ? "#CA8A04" : "#D97706");
      texts[1].setAttribute("x", "157");
      texts[1].setAttribute("fill", isCvd ? "#713F12" : "#78350F");
      texts[1].textContent = i18n.leg_elev || "Elevated (3–4kΩ)";
    }
    if (rects[2] && texts[2]) {
      rects[2].setAttribute("x", "272");
      rects[2].setAttribute("fill", isCvd ? "#D55E00" : "#E11D48");
      rects[2].setAttribute("stroke", isCvd ? "#9A3412" : "#881337");
      texts[2].setAttribute("x", "291");
      texts[2].setAttribute("fill", isCvd ? "#9A3412" : "#9F1239");
      texts[2].textContent = i18n.leg_crit || "Short / High (>4kΩ)";
    }
    if (texts[3]) {
      texts[3].setAttribute("display", "none");
    }
  }

  if (svgMount) {
    svgMount.innerHTML = {{SVG_JSON}};

    svgMount.querySelectorAll('[data-role="zcog-marker"]').forEach(el => {
      el.setAttribute("display", "none");
    });
    svgMount.querySelectorAll('[data-role="theta-vector"]').forEach(el => {
      el.setAttribute("display", "none");
    });

    svgMount.querySelectorAll("[data-level-tick]").forEach(tick => {
      const lvl = tick.getAttribute("data-level-tick");
      const lcfg = scene.levels ? scene.levels[lvl] : null;
      const lineEl = tick.querySelector("line");
      const circEl = tick.querySelector("circle");
      const elLbl = tick.querySelector(".mcr-level-lbl");
      const elMm = tick.querySelector(".mcr-level-mm");
      if (lineEl) lineEl.setAttribute("stroke", "#475569");
      if (circEl) {
        circEl.setAttribute("fill", "#0F172A");
        circEl.setAttribute("r", "3");
      }
      if (elMm) elMm.setAttribute("fill", "#64748B");
      if (lcfg) {
        if (elLbl) elLbl.textContent = lcfg.label;
        if (elMm) elMm.textContent = lcfg.mm;
      }
    });

    svgMount.querySelectorAll("[data-stim-level]").forEach(stg => {
      const lvl = stg.getAttribute("data-stim-level");
      const scfg = scene.stim_levels ? scene.stim_levels[lvl] : null;
      if (scfg) {
        stg.removeAttribute("display");
        const lineEl = stg.querySelector("line");
        const rect = stg.querySelector(".mcr-stim-rect");
        const txt = stg.querySelector(".mcr-stim-text");
        if (scene.colorblind_safe) {
          if (lineEl) lineEl.setAttribute("stroke", "#0072B2");
          if (rect) {
            rect.setAttribute("fill", "#E0F2FE");
            rect.setAttribute("stroke", "#0072B2");
          }
          if (txt) txt.setAttribute("fill", "#0369A1");
        }
        if (rect) {
          const rx = parseFloat(rect.getAttribute("x") || "242");
          rect.setAttribute("width", String(scfg.box_w));
          if (txt) txt.setAttribute("x", String(rx + scfg.box_w * 0.5));
        }
        if (txt) txt.textContent = scfg.text;
      } else {
        stg.setAttribute("display", "none");
      }
    });

    svgMount.querySelectorAll("[data-wheel-title]").forEach(wt => {
      const w = wt.getAttribute("data-wheel-title");
      if (scene.wheel_titles && scene.wheel_titles[w]) {
        wt.textContent = scene.wheel_titles[w];
      }
    });

    svgMount.querySelectorAll(".mcr-contact-node").forEach(g => {
      const cid = g.getAttribute("data-contact");
      const shape = g.querySelector(".mcr-contact-shape");
      const lbl = g.querySelector(".mcr-contact-lbl");
      const sub = g.querySelector(".mcr-contact-sub");
      const d = dataMap[cid];
      if (d && d.is_measured) {
        g.removeAttribute("data-passive");
        g.setAttribute("opacity", "1");
        if (shape) {
          shape.setAttribute("fill", d.surface_hex);
          shape.setAttribute("stroke", d.stroke_col);
          shape.setAttribute("stroke-width", d.stroke_w);
        }
        if (lbl) {
          lbl.setAttribute("fill", d.txt_col);
          lbl.setAttribute("dy", d.ohm_compact ? "0" : "6.5");
          lbl.textContent = d.svg_label;
        }
        if (sub) {
          sub.setAttribute("fill", d.txt_col);
          sub.textContent = d.ohm_compact;
        }
      } else {
        const p = scene.passive_labels ? scene.passive_labels[cid] : null;
        g.setAttribute("data-passive", "1");
        g.setAttribute("opacity", "0.88");
        if (shape && p) {
          shape.setAttribute("fill", p.metal_grad);
          shape.setAttribute("stroke", "#94A3B8");
          shape.setAttribute("stroke-width", "1.3");
        }
        if (lbl && p) {
          lbl.setAttribute("fill", "#475569");
          lbl.setAttribute("dy", p.sub_label ? "0" : "6.5");
          lbl.textContent = p.hemi_label;
        }
        if (sub && p) {
          sub.setAttribute("fill", "#64748B");
          sub.textContent = p.sub_label;
        }
      }
    });

    applyImpedanceLegend(svgMount);
  }

  function selectContact(cid) {
    const d = dataMap[cid];
    if (!d) return;
    root.querySelectorAll(".mcr-contact-node").forEach(n => {
      if (n.getAttribute("data-contact") === cid) {
        n.classList.add("mcr-active");
      } else {
        n.classList.remove("mcr-active");
      }
    });

    const elCid = document.getElementById("{{DOM_ID}}_cid");
    const elSub = document.getElementById("{{DOM_ID}}_sub");
    const elBadge = document.getElementById("{{DOM_ID}}_badge");
    const elOhm = document.getElementById("{{DOM_ID}}_ohm");
    const elDelta = document.getElementById("{{DOM_ID}}_delta");
    const elBipolar = document.getElementById("{{DOM_ID}}_bipolar");
    const elTherapy = document.getElementById("{{DOM_ID}}_therapy");

    const i18n = scene.i18n || {};
    if (elCid) elCid.textContent = (i18n.contact_prefix || "Contact ") + d.hemi_label;
    if (elSub) elSub.textContent = d.subtitle_str;
    if (elBadge) {
      elBadge.textContent = d.zone_badge;
      elBadge.className = "mcr-insp-badge " + d.badge_cls;
    }
    if (elOhm) elOhm.textContent = d.ohm_full;
    if (elDelta) elDelta.textContent = d.delta_str;
    if (elBipolar) elBipolar.textContent = d.bipolar_str;
    if (elTherapy) elTherapy.textContent = d.therapy_str;
  }

  root.querySelectorAll(".mcr-contact-node").forEach(n => {
    const cid = n.getAttribute("data-contact");
    if (!cid || !dataMap[cid]) return;
    n.addEventListener("mouseenter", () => selectContact(cid));
    n.addEventListener("click", () => selectContact(cid));
  });

  if (currentCid && dataMap[currentCid]) {
    selectContact(currentCid);
  }
})();
