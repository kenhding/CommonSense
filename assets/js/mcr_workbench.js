(function() {
  const root = document.getElementById("{{DOM_ID}}");
  if (!root) return;
  const svgMount = document.getElementById("{{DOM_ID}}_svg_mount");
  const algoViews = {{ALGO_VIEWS_JSON}};
  let activeAlgo = "{{DEFAULT_ALGO}}";
  let dataMap = (algoViews[activeAlgo] && algoViews[activeAlgo].contacts) ? algoViews[activeAlgo].contacts : {{CONTACTS_JSON}};
  const scene = {{SCENE_JSON}};
  let currentCid = "{{DEFAULT_CID}}";
  const ORD_SFX = {1: "st", 2: "nd", 3: "rd"};

  function fmtOrdRank(n) {
    const num = Number(n);
    return String(num) + (ORD_SFX[num] || "th");
  }

  function setOrdinalText(el, rawStr, isSvg) {
    if (!el) return;
    const txt = String(rawStr === undefined || rawStr === null ? "" : rawStr);
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
    const parts = txt.split(/(\b\d+(?:st|nd|rd|th)\b)/g);
    let needResetDy = false;
    parts.forEach(part => {
      if (!part) return;
      const m = part.match(/^(\d+)(st|nd|rd|th)$/);
      if (m) {
        if (isSvg && needResetDy) {
          const pre = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
          pre.setAttribute("dy", "2.6");
          pre.textContent = m[1];
          el.appendChild(pre);
        } else {
          el.appendChild(document.createTextNode(m[1]));
        }
        if (isSvg) {
          const tsp = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
          tsp.setAttribute("dy", "-2.6");
          tsp.setAttribute("font-size", "75%");
          tsp.textContent = m[2];
          el.appendChild(tsp);
          needResetDy = true;
        } else {
          const sup = document.createElement("sup");
          sup.textContent = m[2];
          el.appendChild(sup);
        }
      } else if (isSvg && needResetDy) {
        const rest = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
        rest.setAttribute("dy", "2.6");
        rest.textContent = part;
        el.appendChild(rest);
        needResetDy = false;
      } else {
        el.appendChild(document.createTextNode(part));
      }
    });
  }

  function renderSvgScene(cMap, zcogCfg, thetaCfg) {
    if (!svgMount) return;
    svgMount.querySelectorAll(".mcr-contact-node").forEach(g => {
      const cid = g.getAttribute("data-contact");
      const shape = g.querySelector(".mcr-contact-shape");
      const lbl = g.querySelector(".mcr-contact-lbl");
      const sub = g.querySelector(".mcr-contact-sub");
      const d = cMap[cid];
      if (d) {
        g.removeAttribute("data-passive");
        g.setAttribute("opacity", "1");
        if (shape) {
          shape.setAttribute("fill", d.surface_hex);
          shape.setAttribute("stroke", d.stroke_col);
          shape.setAttribute("stroke-width", d.stroke_w);
        }
        if (lbl) {
          lbl.setAttribute("fill", d.txt_col);
          lbl.textContent = d.badge_label;
        }
        if (sub) {
          sub.setAttribute("fill", d.txt_col);
          setOrdinalText(sub, d.score_label, true);
        }
      } else {
        const p = scene.passive_labels ? scene.passive_labels[cid] : null;
        g.setAttribute("data-passive", "1");
        g.setAttribute("opacity", "0.92");
        if (shape && p) {
          shape.setAttribute("fill", p.metal_grad);
          shape.setAttribute("stroke", "#94A3B8");
          shape.setAttribute("stroke-width", "1.3");
        }
        if (lbl && p) {
          lbl.setAttribute("fill", "#475569");
          lbl.textContent = p.hemi_label;
        }
        if (sub && p) {
          sub.setAttribute("fill", "#64748B");
          setOrdinalText(sub, p.sub_label, true);
        }
      }
    });

    const zcogGroup = svgMount.querySelector('[data-role="zcog-marker"]');
    if (zcogGroup && zcogCfg) {
      if (zcogCfg.valid === false) {
        zcogGroup.setAttribute("display", "none");
      } else {
        zcogGroup.removeAttribute("display");
        zcogGroup.setAttribute("transform", "translate(0, " + zcogCfg.y + ")");
        const halo = zcogGroup.querySelector('[data-role="zcog-halo"]');
        const dot = zcogGroup.querySelector('[data-role="zcog-dot"]');
        const callout = zcogGroup.querySelector('[data-role="zcog-callout"]');
        const leader = zcogGroup.querySelector('[data-role="zcog-leader"]');
        const ztxt = zcogGroup.querySelector('[data-role="zcog-text"]');
        const bx = (zcogCfg.x !== undefined) ? zcogCfg.x : 230.0;
        const dyBox = Number(zcogCfg.dy_box || 0);
        if (halo) halo.setAttribute("cx", String(bx));
        if (dot) dot.setAttribute("cx", String(bx));
        if (callout) callout.setAttribute("transform", "translate(0, " + dyBox + ")");
        if (leader) leader.setAttribute("points", bx + ",0 236.0," + dyBox + " 242.0," + dyBox);
        if (ztxt) ztxt.textContent = zcogCfg.text;
      }
    }

    svgMount.querySelectorAll('[data-role="theta-vector"]').forEach(tv => {
      if (thetaCfg && thetaCfg.valid) {
        tv.removeAttribute("display");
        const cx = tv.getAttribute("data-cx") || "486.0";
        const cy = tv.getAttribute("data-cy") || "166.0";
        tv.setAttribute("transform", "rotate(" + (-thetaCfg.deg) + ", " + cx + ", " + cy + ")");
      } else {
        tv.setAttribute("display", "none");
      }
    });
  }

  if (svgMount) {
    svgMount.innerHTML = {{SVG_JSON}};

    svgMount.querySelectorAll("[data-level-tick]").forEach(tick => {
      const lvl = tick.getAttribute("data-level-tick");
      const lcfg = scene.levels ? scene.levels[lvl] : null;
      if (lcfg) {
        const elLbl = tick.querySelector(".mcr-level-lbl");
        const elMm = tick.querySelector(".mcr-level-mm");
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

    const leg = svgMount.querySelector('g[transform="translate(18, 458)"]');
    if (leg) {
      const rects = Array.from(leg.querySelectorAll("rect"));
      const texts = Array.from(leg.querySelectorAll("text"));
      if (texts[0]) setOrdinalText(texts[0], texts[0].textContent, true);
      if (texts[1]) setOrdinalText(texts[1], texts[1].textContent, true);
      if (scene.colorblind_safe) {
        if (rects[0]) {
          rects[0].setAttribute("fill", "#D55E00");
          rects[0].setAttribute("stroke", "#9A3412");
        }
        if (rects[1]) {
          rects[1].setAttribute("stroke", "#CA8A04");
        }
        if (texts[1]) {
          texts[1].setAttribute("fill", "#713F12");
        }
        if (rects[3]) {
          rects[3].setAttribute("fill", "#E0F2FE");
          rects[3].setAttribute("stroke", "#0072B2");
        }
        if (texts[4]) texts[4].setAttribute("fill", "#0369A1");
        if (texts[5]) texts[5].setAttribute("fill", "#0369A1");
      }
    }

    svgMount.querySelectorAll("[data-wheel-title]").forEach(wt => {
      const w = wt.getAttribute("data-wheel-title");
      if (scene.wheel_titles && scene.wheel_titles[w]) {
        wt.textContent = scene.wheel_titles[w];
      }
    });

    renderSvgScene(dataMap, scene.zcog, scene.theta);
  }

  function selectContact(cid) {
    const d = dataMap[cid];
    if (!d) return;
    currentCid = cid;
    root.querySelectorAll(".mcr-contact-node").forEach(n => {
      if (n.getAttribute("data-contact") === cid) {
        n.classList.add("mcr-active");
      } else {
        n.classList.remove("mcr-active");
      }
    });
    root.querySelectorAll(".mcr-matrix-btn").forEach(mb => {
      if (mb.getAttribute("data-matrix-contact") === cid) {
        mb.classList.add("mcr-active");
      } else {
        mb.classList.remove("mcr-active");
      }
    });
    const elCid = document.getElementById("{{DOM_ID}}_cid");
    const elCluster = document.getElementById("{{DOM_ID}}_cluster");
    const elRank = document.getElementById("{{DOM_ID}}_rank");
    const elMethodRanks = document.getElementById("{{DOM_ID}}_method_ranks");
    const elRelVal = document.getElementById("{{DOM_ID}}_rel_val");
    const elRelBar = document.getElementById("{{DOM_ID}}_rel_bar");
    const elFooofVal = document.getElementById("{{DOM_ID}}_fooof_val");
    const elFooofBar = document.getElementById("{{DOM_ID}}_fooof_bar");
    const elRawVal = document.getElementById("{{DOM_ID}}_raw_val");
    const elRawBar = document.getElementById("{{DOM_ID}}_raw_bar");
    const elShift = document.getElementById("{{DOM_ID}}_shift");
    const elClin = document.getElementById("{{DOM_ID}}_clin");
    const elRet = document.getElementById("{{DOM_ID}}_ret");
    const elImp = document.getElementById("{{DOM_ID}}_imp");
    const elBurst = document.getElementById("{{DOM_ID}}_burst");
    const elLzc = document.getElementById("{{DOM_ID}}_lzc");

    const i18n = scene.i18n || {};
    const algoLbl = (algoViews[activeAlgo] && algoViews[activeAlgo].label) ? algoViews[activeAlgo].label : "Method Agreement";
    if (elCid) elCid.textContent = (i18n.contact_prefix || "Contact ") + d.hemi_label;
    if (elCluster) elCluster.textContent = d.cluster + " · " + algoLbl;
    if (elRank) setOrdinalText(elRank, d.rank_badge_txt || (d.rank ? fmtOrdRank(d.rank) : (i18n.no_consensus || "—")), false);
    if (elMethodRanks) setOrdinalText(elMethodRanks, d.per_method_ranks_str || "", false);
    if (d.rel_pct === null || d.rel_pct === undefined) {
      if (elRelVal) elRelVal.textContent = i18n.see_method_ranks || "—";
      if (elRelBar) {
        elRelBar.style.width = "0%";
        elRelBar.style.background = d.fill_hex;
      }
    } else {
      const relNum = Number(d.rel_pct);
      if (elRelVal) elRelVal.textContent = relNum.toFixed(1) + "%";
      if (elRelBar) {
        elRelBar.style.width = Math.min(100, Math.max(0, relNum)) + "%";
        elRelBar.style.background = d.fill_hex;
      }
    }
    const fooofNum = Number(d.fooof_rel_pct || 0);
    if (elFooofVal) elFooofVal.textContent = fooofNum.toFixed(1) + "%";
    if (elFooofBar) elFooofBar.style.width = Math.min(100, Math.max(0, fooofNum)) + "%";
    const rawNum = Number(d.raw_rel_pct || 0);
    if (elRawVal) elRawVal.textContent = rawNum.toFixed(1) + "%";
    if (elRawBar) elRawBar.style.width = Math.min(100, Math.max(0, rawNum)) + "%";
    if (elShift) {
      if (d.raw_rank === null || d.raw_rank === undefined || d.rank_shift === null || d.rank_shift === undefined) {
        elShift.textContent = i18n.not_assessable || "Not assessable";
      } else if (d.rank_shift !== 0) {
        const shiftSfx = " (" + (d.rank_shift > 0 ? "+" : "") + d.rank_shift + ")";
        setOrdinalText(elShift, (i18n.raw_prefix || "Raw ") + fmtOrdRank(d.raw_rank) + shiftSfx, false);
      } else {
        elShift.textContent = i18n.no_rank_shift || "No 1/f rank shift (0)";
      }
      elShift.title = elShift.textContent;
    }
    if (elClin) {
      elClin.textContent = d.clinical_str || (i18n.passive || "Passive");
      elClin.title = elClin.textContent;
    }
    if (elRet) {
      elRet.textContent = d.return_str || "—";
      elRet.title = elRet.textContent;
    }
    if (elImp) {
      elImp.textContent = d.monopolar_ohm_str || "—";
      elImp.title = elImp.textContent;
    }
    if (elBurst) {
      const stabTxt = (d.stability_pct === null || d.stability_pct === undefined)
        ? (i18n.not_assessable || "Not assessable")
        : (Number(d.stability_pct).toFixed(0) + "%");
      elBurst.textContent = Number(d.burst_long_pct || 0).toFixed(1) + "% · " + (i18n.stab_abbr || "Stab") + " " + stabTxt;
      elBurst.title = elBurst.textContent;
    }
    if (elLzc) {
      elLzc.textContent = "LZC " + Number(d.lzc || 0).toFixed(3) + " · χ=" + Number(d.exponent || 0).toFixed(2);
      elLzc.title = elLzc.textContent;
    }
  }

  function setAlgoView(algoKey) {
    const av = algoViews[algoKey];
    if (!av || av.available === false) return;
    activeAlgo = algoKey;
    dataMap = av.contacts;
    root.querySelectorAll(".mcr-algo-btn").forEach(btn => {
      if (btn.getAttribute("data-algo") === algoKey) {
        btn.classList.add("mcr-algo-active");
        btn.setAttribute("aria-pressed", "true");
      } else {
        btn.classList.remove("mcr-algo-active");
        btn.setAttribute("aria-pressed", "false");
      }
    });
    renderSvgScene(dataMap, av.zcog, av.theta);
    const pillBar = root.querySelector(".mcr-pill-bar");
    if (pillBar && av.ordered_cids) {
      const pills = Array.from(pillBar.querySelectorAll(".mcr-pill"));
      const pillByCid = {};
      pills.forEach(p => {
        const pcid = p.getAttribute("data-contact");
        pillByCid[pcid] = p;
        if (dataMap[pcid] && dataMap[pcid].pill_label) {
          setOrdinalText(p, dataMap[pcid].pill_label, false);
        }
      });
      av.ordered_cids.forEach(ocid => {
        if (pillByCid[ocid]) pillBar.appendChild(pillByCid[ocid]);
      });
    }
    selectContact(av.top1 || currentCid);
  }

  root.querySelectorAll(".mcr-contact-node").forEach(n => {
    const cid = n.getAttribute("data-contact");
    n.addEventListener("mouseenter", () => selectContact(cid));
    n.addEventListener("click", () => selectContact(cid));
  });

  const enabledAlgoBtns = Array.from(root.querySelectorAll(".mcr-algo-btn")).filter(
    b => b.getAttribute("aria-disabled") !== "true" && !b.disabled
  );

  root.querySelectorAll(".mcr-algo-btn").forEach(btn => {
    const ak = btn.getAttribute("data-algo");
    btn.addEventListener("click", () => {
      if (btn.getAttribute("aria-disabled") === "true" || btn.disabled) return;
      setAlgoView(ak);
    });
    btn.addEventListener("keydown", ev => {
      if (enabledAlgoBtns.length === 0) return;
      const idx = enabledAlgoBtns.indexOf(btn);
      if (idx === -1) return;
      if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
        ev.preventDefault();
        const nextBtn = enabledAlgoBtns[(idx + 1) % enabledAlgoBtns.length];
        nextBtn.focus();
        setAlgoView(nextBtn.getAttribute("data-algo"));
      } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
        ev.preventDefault();
        const prevBtn = enabledAlgoBtns[(idx + enabledAlgoBtns.length - 1) % enabledAlgoBtns.length];
        prevBtn.focus();
        setAlgoView(prevBtn.getAttribute("data-algo"));
      }
    });
  });

  root.querySelectorAll(".mcr-matrix-btn").forEach(mb => {
    const mk = mb.getAttribute("data-matrix-method");
    const mcid = mb.getAttribute("data-matrix-contact");
    mb.addEventListener("click", () => {
      if (mk && algoViews[mk] && algoViews[mk].available !== false) {
        setAlgoView(mk);
      }
      if (mcid) {
        selectContact(mcid);
      }
    });
  });

  selectContact("{{DEFAULT_CID}}");
})();
