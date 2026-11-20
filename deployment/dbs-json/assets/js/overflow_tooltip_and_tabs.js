(function() {
  const rootWin = (window.parent && window.parent !== window) ? window.parent : window;
  const rootDoc = rootWin.document;
  function isSegChannelBtnActive(btn) {
    if (!btn || !btn.getAttribute) return false;
    if (btn.hasAttribute('data-selected')) return true;
    if (btn.getAttribute('aria-checked') === 'true') return true;
    if (btn.getAttribute('aria-pressed') === 'true') return true;
    const k = String(btn.getAttribute('kind') || '');
    const t = String(btn.getAttribute('data-testid') || '');
    return k.indexOf('Active') !== -1 || t.indexOf('Active') !== -1;
  }

  function isReducedMotionPreferred() {
    try {
      return Boolean(
        rootWin.matchMedia
        && rootWin.matchMedia('(prefers-reduced-motion: reduce)').matches
      );
    } catch (_err) {
      return false;
    }
  }

  function extractStKeyToken(el) {
    if (!el || !el.closest) return '';
    const kc = el.closest('[class*="st-key-"]');
    if (!kc || !kc.classList) return '';
    for (let i = 0; kc.classList.length > i; i++) {
      const cls = String(kc.classList[i] || '');
      if (cls.indexOf('st-key-') === 0) return cls;
    }
    return '';
  }

  function snapshotPanelPlots(panelBox) {
    if (!panelBox || !panelBox.querySelectorAll) {
      return {
        keys: '',
        keyList: [],
        allSvgReady: false,
        hasStale: false,
        liveCount: 0
      };
    }
    const hasStale = Boolean(panelBox.querySelector('[data-stale="true"]'));
    const rawPlots = panelBox.querySelectorAll('.js-plotly-plot');
    if (!rawPlots || rawPlots.length === 0) {
      return {
        keys: '',
        keyList: [],
        allSvgReady: false,
        hasStale: hasStale,
        liveCount: 0
      };
    }
    const parts = [];
    let allReady = true;
    let liveCount = 0;
    for (let i = 0; rawPlots.length > i; i++) {
      const p = rawPlots[i];
      if (p.closest && p.closest('.dbs-ghost-plot-shield-group')) continue;
      if (p.closest && p.closest('[hidden]')) continue;
      if (p.closest && p.closest('[data-stale="true"]')) {
        allReady = false;
        continue;
      }
      const r = p.getBoundingClientRect ? p.getBoundingClientRect() : null;
      if (r && (10 > r.width || 10 > r.height)) continue;
      liveCount += 1;
      if (!p.querySelector('svg.main-svg')) allReady = false;
      const keyTok = extractStKeyToken(p);
      parts.push(keyTok || String(i));
    }
    if (liveCount === 0) {
      return {
        keys: '',
        keyList: [],
        allSvgReady: false,
        hasStale: hasStale,
        liveCount: 0
      };
    }
    return {
      keys: parts.join('|'),
      keyList: parts,
      allSvgReady: allReady,
      hasStale: hasStale,
      liveCount: liveCount
    };
  }

  function createGhostPlotShield(panelBox) {
    if (!panelBox || !panelBox.querySelectorAll) {
      return null;
    }
    const reduceSpatial = isReducedMotionPreferred();
    const existingGroup = panelBox.querySelector(
      '.dbs-ghost-plot-shield-group:not(.dbs-ghost-dissolving)'
    );
    if (existingGroup) {
      return existingGroup;
    }
    const staleGroups = panelBox.querySelectorAll('.dbs-ghost-plot-shield-group');
    for (let s = 0; staleGroups.length > s; s++) {
      staleGroups[s].remove();
    }
    const charts = panelBox.querySelectorAll('[data-testid="stPlotlyChart"]');
    if (!charts || charts.length === 0) return null;
    const pRect = panelBox.getBoundingClientRect();
    if (10 > pRect.width || 10 > pRect.height) return null;
    const group = rootDoc.createElement('div');
    group.className = 'dbs-ghost-plot-shield-group';
    let clonedCount = 0;
    for (let i = 0; charts.length > i; i++) {
      const chartEl = charts[i];
      if (chartEl.closest && chartEl.closest('.dbs-ghost-plot-shield-group')) {
        continue;
      }
      if (chartEl.closest && chartEl.closest('[hidden]')) continue;
      const plotNode = chartEl.querySelector('.js-plotly-plot');
      if (!plotNode || !plotNode.querySelector('svg.main-svg')) continue;
      const cRect = chartEl.getBoundingClientRect();
      if (10 > cRect.width || 10 > cRect.height) continue;
      const shield = rootDoc.createElement('div');
      shield.className = 'dbs-ghost-plot-shield';
      shield.style.top = Math.round(cRect.top - pRect.top) + 'px';
      shield.style.left = Math.round(cRect.left - pRect.left) + 'px';
      shield.style.width = Math.round(cRect.width) + 'px';
      shield.style.height = Math.round(cRect.height) + 'px';
      const inner = rootDoc.createElement('div');
      inner.className = 'dbs-ghost-plot-inner';
      const clone = plotNode.cloneNode(true);
      const mbs = clone.querySelectorAll('.modebar-container');
      for (let m = 0; mbs.length > m; m++) {
        mbs[m].remove();
      }
      const srcCanv = plotNode.querySelectorAll('canvas');
      const dstCanv = clone.querySelectorAll('canvas');
      for (let c = 0; srcCanv.length > c && dstCanv.length > c; c++) {
        try {
          const ctx = dstCanv[c].getContext('2d');
          if (ctx && srcCanv[c].width > 0 && srcCanv[c].height > 0) {
            ctx.drawImage(srcCanv[c], 0, 0);
          }
        } catch (_err) {}
      }
      inner.appendChild(clone);
      shield.appendChild(inner);
      group.appendChild(shield);
      clonedCount += 1;
      if (inner.animate) {
        const startFrame = reduceSpatial
          ? { opacity: 1 }
          : { opacity: 1, filter: 'blur(0px)', transform: 'scale(1)' };
        const endFrame = reduceSpatial
          ? { opacity: 0.25 }
          : { opacity: 0.25, filter: 'blur(1.2px)', transform: 'scale(0.996)' };
        inner.animate(
          [startFrame, endFrame],
          {
            duration: 210,
            easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
            fill: 'forwards'
          }
        );
      } else {
        inner.style.opacity = '0.25';
      }
    }
    if (clonedCount === 0) return null;
    panelBox.appendChild(group);
    return group;
  }

  function clearPanelSwitchEntry(entry, didSwitch) {
    if (!entry) return;
    if (entry.stripBox && entry.stripBox.classList) {
      entry.stripBox.classList.remove('dbs-ch-strip-switching');
      const btns = entry.stripBox.querySelectorAll(
        'button.dbs-ch-opt-active, button.dbs-ch-opt-inactive'
      );
      for (let i = 0; btns.length > i; i++) {
        btns[i].classList.remove('dbs-ch-opt-active', 'dbs-ch-opt-inactive');
      }
    }
    const pb = entry.panelBox;
    const shieldGroup = entry.shieldGroup;
    if (!pb || !pb.classList) {
      if (shieldGroup && shieldGroup.remove) shieldGroup.remove();
      return;
    }
    pb.classList.remove('dbs-panel-switching');
    if (didSwitch) {
      const reduceSpatial = isReducedMotionPreferred();
      pb.classList.add('dbs-panel-dissolving');
      const runDissolve = function() {
        const livePlots = pb.querySelectorAll('.js-plotly-plot');
        for (let i = 0; livePlots.length > i; i++) {
          const lp = livePlots[i];
          if (lp.closest && lp.closest('.dbs-ghost-plot-shield-group')) continue;
          if (lp.closest && lp.closest('[hidden]')) continue;
          if (lp.animate) {
            const pStart = reduceSpatial
              ? { opacity: shieldGroup ? 0.35 : 0 }
              : { opacity: shieldGroup ? 0.35 : 0, transform: 'translateY(3px)' };
            const pEnd = reduceSpatial
              ? { opacity: 1 }
              : { opacity: 1, transform: 'translateY(0px)' };
            lp.animate(
              [pStart, pEnd],
              {
                duration: 380,
                easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
                fill: 'both'
              }
            );
          }
        }
        const metrics = pb.querySelectorAll('[data-testid="stMetric"]');
        for (let m = 0; metrics.length > m; m++) {
          if (metrics[m].animate) {
            metrics[m].animate(
              [{ opacity: 0.36 }, { opacity: 1 }],
              { duration: 300, easing: 'cubic-bezier(0.4, 0, 0.2, 1)' }
            );
          }
        }
        if (shieldGroup && shieldGroup.isConnected) {
          shieldGroup.classList.add('dbs-ghost-dissolving');
          if (shieldGroup.animate) {
            shieldGroup.animate(
              [{ opacity: 1 }, { opacity: 0 }],
              {
                duration: 380,
                easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
                fill: 'forwards'
              }
            );
          } else {
            shieldGroup.style.opacity = '0';
          }
        }
        setTimeout(function() {
          if (shieldGroup && shieldGroup.remove) shieldGroup.remove();
          if (pb && pb.classList) pb.classList.remove('dbs-panel-dissolving');
          if (
            pb
            && pb.style
            && !pb.classList.contains('dbs-panel-switching')
          ) {
            pb.style.minHeight = '';
          }
          clearViewportScrollPin();
        }, 405);
      };
      if (typeof rootWin.requestAnimationFrame === 'function') {
        rootWin.requestAnimationFrame(function() {
          rootWin.requestAnimationFrame(runDissolve);
        });
      } else {
        runDissolve();
      }
    } else {
      if (shieldGroup && shieldGroup.remove) shieldGroup.remove();
      pb.classList.remove('dbs-panel-dissolving');
      if (pb.style) pb.style.minHeight = '';
    }
  }

  function checkActivePanelSwitches() {
    const list = rootWin.__dbsActivePanelSwitches || [];
    if (!list.length) {
      if (rootWin.__dbsPanelSwitchTimer) {
        clearInterval(rootWin.__dbsPanelSwitchTimer);
        rootWin.__dbsPanelSwitchTimer = null;
      }
      return;
    }
    const now = Date.now();
    const keep = [];
    for (let i = 0; list.length > i; i++) {
      const entry = list[i];
      const elapsed = now - entry.startedMs;
      const expired = elapsed > 2400;
      const disconnected = Boolean(entry.panelBox && !entry.panelBox.isConnected);
      let switched = false;
      if (entry.panelBox && !disconnected) {
        const snap = snapshotPanelPlots(entry.panelBox);
        if (
          !snap.hasStale
          && snap.allSvgReady
          && snap.keys
          && snap.keys !== entry.beforeKeys
        ) {
          let anyOldStillLive = false;
          const oldList = entry.beforeKeyList || [];
          for (let a = 0; snap.keyList.length > a; a++) {
            if (oldList.indexOf(snap.keyList[a]) !== -1) {
              anyOldStillLive = true;
              break;
            }
          }
          if (!anyOldStillLive) {
            switched = true;
          }
        }
      }
      if (switched || expired || disconnected) {
        clearPanelSwitchEntry(entry, switched);
      } else {
        keep.push(entry);
      }
    }
    rootWin.__dbsActivePanelSwitches = keep;
    if (!keep.length && rootWin.__dbsPanelSwitchTimer) {
      clearInterval(rootWin.__dbsPanelSwitchTimer);
      rootWin.__dbsPanelSwitchTimer = null;
    }
  }
  rootWin.__dbsCheckActivePanelSwitches = checkActivePanelSwitches;

  function getMainScrollContainer() {
    return (
      rootDoc.querySelector('[data-testid="stMain"]')
      || rootDoc.querySelector('section.main')
      || rootDoc.querySelector('[data-testid="stAppViewContainer"]')
      || rootDoc.scrollingElement
    );
  }

  function clearViewportScrollPin() {
    rootWin.__dbsViewportScrollPin = null;
    if (rootWin.__dbsViewportScrollPinTimer) {
      clearInterval(rootWin.__dbsViewportScrollPinTimer);
      rootWin.__dbsViewportScrollPinTimer = null;
    }
  }

  function enforceViewportScrollPin() {
    const pin = rootWin.__dbsViewportScrollPin;
    if (!pin) {
      clearViewportScrollPin();
      return;
    }
    const elapsed = Date.now() - pin.startedMs;
    if (elapsed > pin.durationMs) {
      clearViewportScrollPin();
      return;
    }
    const ms = getMainScrollContainer();
    if (!ms || typeof ms.scrollTop !== 'number') return;
    if (pin.mode === 'top_zero') {
      if (ms.scrollTop > 2) {
        ms.scrollTop = 0;
      }
      return;
    }
    if (pin.mode === 'anchor_rect' && pin.anchorKeyCls) {
      const liveEl = rootDoc.querySelector('.' + pin.anchorKeyCls);
      if (liveEl && liveEl.getBoundingClientRect) {
        const r = liveEl.getBoundingClientRect();
        if (r.height > 4 && r.width > 4) {
          const drift = Math.round(r.top - pin.targetViewportTop);
          if (Math.abs(drift) > 2) {
            const nextTop = Math.round(ms.scrollTop + drift);
            ms.scrollTop = 0 > nextTop ? 0 : nextTop;
          }
          pin.savedScrollTop = Math.round(ms.scrollTop);
          return;
        }
      }
      if (Math.abs(ms.scrollTop - pin.savedScrollTop) > 2) {
        ms.scrollTop = pin.savedScrollTop;
      }
    }
  }
  rootWin.__dbsEnforceViewportScrollPin = enforceViewportScrollPin;

  function armViewportScrollPin(anchorEl, mode, durationMs) {
    const ms = getMainScrollContainer();
    const curScroll = ms && typeof ms.scrollTop === 'number'
      ? Math.round(ms.scrollTop)
      : 0;
    const keyCls = anchorEl ? extractStKeyToken(anchorEl) : '';
    const rectTop = (anchorEl && anchorEl.getBoundingClientRect)
      ? Math.round(anchorEl.getBoundingClientRect().top)
      : 0;
    rootWin.__dbsViewportScrollPin = {
      mode: mode || 'anchor_rect',
      anchorKeyCls: keyCls,
      targetViewportTop: rectTop,
      savedScrollTop: mode === 'top_zero' ? 0 : curScroll,
      startedMs: Date.now(),
      durationMs: durationMs || 2000
    };
    enforceViewportScrollPin();
    if (!rootWin.__dbsViewportScrollPinTimer) {
      rootWin.__dbsViewportScrollPinTimer = setInterval(function() {
        if (typeof rootWin.__dbsEnforceViewportScrollPin === 'function') {
          rootWin.__dbsEnforceViewportScrollPin();
        }
      }, 30);
    }
  }

  rootWin.__dbsOnSectionControlMouseDown = function(e) {
    if (!e || e.button !== 0 || !e.target || !e.target.closest) return;
    if (!e.target.closest('[class*="_ch_tabstrip"]')) {
      clearViewportScrollPin();
    }
    const sbNavBtn = e.target.closest(
      '[data-testid="stSidebar"] [class*="sidebar_active_modality_nav"] button, [data-testid="stSidebar"] [class*="sidebar-active-modality-nav"] button'
    );
    if (sbNavBtn) {
      try {
        sbNavBtn.focus({ preventScroll: true });
      } catch (_sbErr) {}
      armViewportScrollPin(null, 'top_zero', 1800);
      return;
    }
    const mainBtn = e.target.closest(
      'section[data-testid="stMain"] button[data-variant="segmented_control"], section[data-testid="stMain"] button[data-variant="pills"]'
    );
    if (!mainBtn) return;
    if (mainBtn.closest('[class*="_ch_tabstrip"]')) return;
    try {
      mainBtn.focus({ preventScroll: true });
    } catch (_mErr) {}
    const hostBox = mainBtn.closest('[class*="st-key-"]');
    if (hostBox) {
      armViewportScrollPin(hostBox, 'anchor_rect', 1600);
    }
  };

  rootWin.__dbsOnChTabMouseDown = function(e) {
    if (!e || e.button !== 0 || !e.target || !e.target.closest) return;
    const segBtn = e.target.closest(
      '[class*="_ch_tabstrip"] button[data-variant="segmented_control"]'
    );
    if (!segBtn) return;
    let scroller = segBtn.parentElement;
    let depth = 0;
    while (scroller && 6 > depth) {
      if (scroller.scrollWidth > scroller.clientWidth + 2) break;
      scroller = scroller.parentElement;
      depth += 1;
    }
    const hasScroller = Boolean(
      scroller && scroller.scrollWidth > scroller.clientWidth + 2
    );
    const savedLeft = hasScroller ? scroller.scrollLeft : 0;
    e.preventDefault();
    try {
      segBtn.focus({ preventScroll: true });
    } catch (_fErr) {}
    const stripHost = segBtn.closest('[class*="_ch_tabstrip"]');
    if (stripHost) {
      armViewportScrollPin(stripHost, 'anchor_rect', 2200);
    }
    if (hasScroller) {
      const restoreScroll = function() {
        if (Math.abs(scroller.scrollLeft - savedLeft) > 2) {
          scroller.scrollLeft = savedLeft;
        }
      };
      scroller.addEventListener(
        'scroll',
        restoreScroll,
        { once: true, passive: true }
      );
      setTimeout(function() {
        scroller.removeEventListener('scroll', restoreScroll);
        restoreScroll();
      }, 60);
    }
    if (!isSegChannelBtnActive(segBtn)) {
      const stripBox = segBtn.closest('[class*="_ch_tabstrip"]');
      const panelBox = segBtn.closest(
        '[class*="_sub_panel_box_"], [class*="_sub_panel_cfc2d_"], [class*="_sub_panel_cfc1d_"]'
      );
      if (stripBox) {
        const allBtns = stripBox.querySelectorAll(
          'button[data-variant="segmented_control"]'
        );
        for (let b = 0; allBtns.length > b; b++) {
          allBtns[b].classList.remove('dbs-ch-opt-active', 'dbs-ch-opt-inactive');
          if (allBtns[b] !== segBtn && isSegChannelBtnActive(allBtns[b])) {
            allBtns[b].classList.add('dbs-ch-opt-inactive');
          }
        }
        segBtn.classList.add('dbs-ch-opt-active');
        stripBox.classList.add('dbs-ch-strip-switching');
      }
      if (panelBox) {
        const rectH = Math.round(panelBox.getBoundingClientRect().height || 0);
        if (rectH > 120) {
          panelBox.style.minHeight = rectH + 'px';
        }
        const list = rootWin.__dbsActivePanelSwitches || [];
        let priorEntry = null;
        const filtered = [];
        for (let k = 0; list.length > k; k++) {
          if (list[k].panelBox === panelBox) {
            priorEntry = list[k];
          } else {
            filtered.push(list[k]);
          }
        }
        const liveSnap = snapshotPanelPlots(panelBox);
        const keepBeforeKeys = (
          priorEntry && priorEntry.beforeKeys
            ? priorEntry.beforeKeys
            : liveSnap.keys
        );
        const keepBeforeKeyList = (
          priorEntry && priorEntry.beforeKeyList && priorEntry.beforeKeyList.length
            ? priorEntry.beforeKeyList
            : liveSnap.keyList
        );
        const shieldGroup = createGhostPlotShield(panelBox);
        panelBox.classList.add('dbs-panel-switching');
        filtered.push({
          stripBox: stripBox,
          panelBox: panelBox,
          beforeKeys: keepBeforeKeys,
          beforeKeyList: keepBeforeKeyList,
          shieldGroup: shieldGroup,
          startedMs: Date.now()
        });
        rootWin.__dbsActivePanelSwitches = filtered;
        if (!rootWin.__dbsPanelSwitchTimer) {
          rootWin.__dbsPanelSwitchTimer = setInterval(function() {
            if (typeof rootWin.__dbsCheckActivePanelSwitches === 'function') {
              rootWin.__dbsCheckActivePanelSwitches();
            }
          }, 25);
        }
      }
    }
  };

  if (!rootWin.__dbsChTabMotionInstalledV2) {
    rootWin.__dbsChTabMotionInstalledV2 = true;
    rootDoc.addEventListener('mousedown', function(e) {
      if (typeof rootWin.__dbsOnSectionControlMouseDown === 'function') {
        rootWin.__dbsOnSectionControlMouseDown(e);
      }
      if (typeof rootWin.__dbsOnChTabMouseDown === 'function') {
        rootWin.__dbsOnChTabMouseDown(e);
      }
    }, { capture: true, passive: false });
    const cancelPinOnUserScroll = function() {
      clearViewportScrollPin();
    };
    rootDoc.addEventListener('wheel', cancelPinOnUserScroll, {
      capture: true,
      passive: true
    });
    rootDoc.addEventListener('touchmove', cancelPinOnUserScroll, {
      capture: true,
      passive: true
    });
    rootDoc.addEventListener('keydown', function(ke) {
      if (!ke) return;
      const k = String(ke.key || '');
      if (
        k === 'PageDown'
        || k === 'PageUp'
        || k === 'Home'
        || k === 'End'
        || k === 'ArrowDown'
        || k === 'ArrowUp'
        || k === ' '
      ) {
        clearViewportScrollPin();
      }
    }, { capture: true, passive: true });
    rootDoc.addEventListener('scroll', function() {
      if (typeof rootWin.__dbsEnforceViewportScrollPin === 'function') {
        rootWin.__dbsEnforceViewportScrollPin();
      }
    }, { capture: true, passive: true });
  }
  if (rootWin.__dbsOverflowTooltipInstalledV22) {
    if (typeof rootWin.__dbsScanAgGridIframes === 'function') {
      rootWin.__dbsScanAgGridIframes();
    }
    if (typeof rootWin.__dbsSyncAllNestedTabs === 'function') {
      rootWin.__dbsSyncAllNestedTabs();
    }
    if (typeof rootWin.__dbsSyncLiveFlightPayload === 'function') {
      rootWin.__dbsSyncLiveFlightPayload();
    }
    if (typeof rootWin.__dbsSyncChannelTabTooltips === 'function') {
      rootWin.__dbsSyncChannelTabTooltips();
    }
    return;
  }
  rootWin.__dbsOverflowTooltipInstalledV22 = true;
  const WIDGET_SEL = '[role="option"], [data-item-hl], [data-testid="stSelectbox"], [data-baseweb="select"], [data-testid="stTab"], [data-baseweb="tab"], [role="tab"], [data-testid="stButtonGroup"] button, button[data-variant="segmented_control"], button[data-variant="pills"], [data-testid="stSegmentedControl"] button, [data-baseweb="button-group"] button, [data-baseweb="tag"], [data-testid="stPopover"] button, [data-testid="stPopoverButton"], [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"], a.dbs-stack-outline-link, a.dbs-stack-sublink, [data-testid="stSidebar"] summary';
  const AG_CELL_SEL = '.ag-cell, .ag-header-cell, .ag-header-cell-label, .ag-header-group-cell-label, .ag-column-select-column-label, .ag-set-filter-item';
  let tipEl = rootDoc.getElementById('dbs-instant-overflow-tooltip');
  if (!tipEl) {
    tipEl = rootDoc.createElement('div');
    tipEl.id = 'dbs-instant-overflow-tooltip';
    rootDoc.body.appendChild(tipEl);
  }
  tipEl.style.cssText = [
    'position: fixed',
    'z-index: 2147483647',
    'pointer-events: none',
    'background: rgba(248, 250, 252, 0.98)',
    'backdrop-filter: blur(8px)',
    '-webkit-backdrop-filter: blur(8px)',
    'color: #1e293b',
    'padding: 6px 11px',
    'border-radius: 8px',
    'font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    'font-size: 12.5px',
    'font-weight: 500',
    'line-height: 1.4',
    'max-width: min(90vw, 560px)',
    'white-space: normal',
    'word-break: break-word',
    'box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12), 0 2px 6px rgba(15, 23, 42, 0.06)',
    'border: 1px solid #cbd5e1',
    'opacity: 0',
    'transition: opacity 0.05s ease-out',
    'display: none'
  ].join(';');
  const measureCanvas = rootDoc.createElement('canvas');
  const measureCtx = measureCanvas.getContext ? measureCanvas.getContext('2d') : null;
  let showTimer = null;
  let activeWidget = null;

  function hideTip() {
    if (showTimer) {
      clearTimeout(showTimer);
      showTimer = null;
    }
    activeWidget = null;
    tipEl.style.opacity = '0';
    tipEl.style.display = 'none';
  }

  function extractCleanHumanText(node) {
    if (!node) return '';
    try {
      const clone = node.cloneNode(true);
      if (clone.querySelectorAll) {
        const icons = clone.querySelectorAll('[data-testid="stIconMaterial"], [translate="no"]:not([data-no-i18n]), .material-symbols-rounded, svg');
        for (let k = 0; icons.length > k; k++) {
          icons[k].remove();
        }
      }
      return String(clone.innerText || clone.textContent || '').replace(/\s+/g, ' ').trim();
    } catch (e) {
      return String(node.innerText || node.textContent || '').replace(/\s+/g, ' ').trim();
    }
  }

  function isMaterialIconNode(nd) {
    if (!nd || !nd.getAttribute) return false;
    const tid = nd.getAttribute('data-testid') || '';
    if (tid === 'stIconMaterial') return true;
    if (nd.getAttribute('translate') === 'no' && !nd.hasAttribute('data-no-i18n')) return true;
    const cls = String(nd.className || '');
    if (cls.indexOf('material-symbols') !== -1) return true;
    return false;
  }

  function isElementTruncated(el, fullText, hostCell) {
    if (!el) return false;
    if (!isMaterialIconNode(el) && el.scrollWidth > el.clientWidth + 1) return true;
    const scopeCell = hostCell || el;
    if (scopeCell !== el && !isMaterialIconNode(scopeCell) && scopeCell.scrollWidth > scopeCell.clientWidth + 1) return true;
    try {
      if (scopeCell !== el && el.getBoundingClientRect && scopeCell.getBoundingClientRect) {
        const elRect = el.getBoundingClientRect();
        const scRect = scopeCell.getBoundingClientRect();
        if (elRect.width > 0 && scRect.width > 0 && elRect.right > scRect.right - 5) return true;
      }
    } catch (e) {}
    if (scopeCell && scopeCell.querySelectorAll) {
      const innerNodes = scopeCell.querySelectorAll('div, span, p');
      for (let m = 0; innerNodes.length > m; m++) {
        const nd = innerNodes[m];
        if (isMaterialIconNode(nd)) continue;
        if (nd.scrollWidth > nd.clientWidth + 1) return true;
      }
    }
    if (measureCtx && fullText) {
      try {
        const win = (el.ownerDocument && el.ownerDocument.defaultView) || rootWin;
        const styleEl = win.getComputedStyle(el);
        measureCtx.font = styleEl.font || (
          (styleEl.fontWeight || '400') + ' ' +
          (styleEl.fontSize || '14px') + ' ' +
          (styleEl.fontFamily || 'sans-serif')
        );
        const textW = measureCtx.measureText(fullText).width;
        const elW = el.clientWidth || (el.getBoundingClientRect ? el.getBoundingClientRect().width : 0);
        const elPad = (parseFloat(styleEl.paddingLeft) || 0) + (parseFloat(styleEl.paddingRight) || 0);
        let inlineIconW = 0;
        if (el.querySelectorAll) {
          const inIcons = el.querySelectorAll('[data-testid="stIconMaterial"], [translate="no"]:not([data-no-i18n]), .material-symbols-rounded, svg');
          for (let j = 0; inIcons.length > j; j++) {
            const ir = inIcons[j].getBoundingClientRect ? inIcons[j].getBoundingClientRect() : null;
            if (ir && ir.width > 0) inlineIconW += (ir.width + 4);
          }
        }
        if (elW > 0 && (textW + inlineIconW) > (elW - elPad - 2)) return true;

        if (scopeCell) {
          const styleCell = win.getComputedStyle(scopeCell);
          const cellPad = (parseFloat(styleCell.paddingLeft) || 0) + (parseFloat(styleCell.paddingRight) || 0);
          let extraUsedW = 0;
          if (scopeCell.querySelectorAll) {
            const extras = scopeCell.querySelectorAll('.ag-selection-checkbox, .ag-header-icon, .ag-header-cell-menu-button, .ag-header-cell-filter-button, .ag-cell-expand-icon, [data-testid="stIconMaterial"], [translate="no"]:not([data-no-i18n]), .material-symbols-rounded, svg');
            for (let i = 0; extras.length > i; i++) {
              const r = extras[i].getBoundingClientRect();
              if (r && r.width > 0) extraUsedW += (r.width + 6);
            }
          }
          const cellW = scopeCell.clientWidth || (scopeCell.getBoundingClientRect ? scopeCell.getBoundingClientRect().width : 0);
          const availCellW = cellW - cellPad - extraUsedW;
          if (availCellW > 0 && textW > (availCellW - 2)) return true;
        }
      } catch (err) {}
    }
    return false;
  }

  function syncChannelTabTooltips() {
    const mapStore = rootWin.__dbsChannelTabTooltips || {};
    try {
      const payloads = rootDoc.querySelectorAll('.dbs-ch-tab-tips-payload[data-dbs-ch-tips]');
      for (let p = 0; payloads.length > p; p++) {
        const rawJson = payloads[p].getAttribute('data-dbs-ch-tips') || '';
        if (!rawJson) continue;
        try {
          const parsed = JSON.parse(rawJson);
          if (parsed && typeof parsed === 'object') {
            const keys = Object.keys(parsed);
            for (let k = 0; keys.length > k; k++) {
              const keyStr = String(keys[k] || '').replace(/\s+/g, ' ').trim();
              const valStr = String(parsed[keys[k]] || '').replace(/\s+/g, ' ').trim();
              if (keyStr && valStr) {
                mapStore[keyStr] = valStr;
              }
            }
          }
        } catch (errJson) {}
      }
    } catch (errDom) {}
    rootWin.__dbsChannelTabTooltips = mapStore;
  }

  function lookupChannelTabTooltip(el, cleanTxt) {
    const keyTxt = String(cleanTxt || '').replace(/\s+/g, ' ').trim();
    if (!keyTxt) return '';
    try {
      let blk = (el && el.closest) ? el.closest('[data-testid="stVerticalBlock"]') : null;
      let hops = 0;
      while (blk && 4 > hops) {
        const localPayloads = blk.querySelectorAll('.dbs-ch-tab-tips-payload[data-dbs-ch-tips]');
        for (let i = 0; localPayloads.length > i; i++) {
          const raw = localPayloads[i].getAttribute('data-dbs-ch-tips') || '';
          if (!raw) continue;
          try {
            const parsed = JSON.parse(raw);
            if (parsed && parsed[keyTxt]) {
              return String(parsed[keyTxt]).replace(/\s+/g, ' ').trim();
            }
          } catch (eParse) {}
        }
        blk = blk.parentElement && blk.parentElement.closest
          ? blk.parentElement.closest('[data-testid="stVerticalBlock"]')
          : null;
        hops += 1;
      }
    } catch (eWalk) {}
    syncChannelTabTooltips();
    const globalMap = rootWin.__dbsChannelTabTooltips || {};
    return globalMap[keyTxt] ? String(globalMap[keyTxt]) : '';
  }

  function showTipFor(widget, fullText, ownerIframe) {
    tipEl.textContent = fullText;
    tipEl.style.display = 'block';
    const rect = widget.getBoundingClientRect();
    let offsetX = 0;
    let offsetY = 0;
    if (ownerIframe) {
      const ifRect = ownerIframe.getBoundingClientRect();
      offsetX = ifRect.left;
      offsetY = ifRect.top;
    }
    const tipRect = tipEl.getBoundingClientRect();
    let top = offsetY + rect.bottom + 6;
    if (top + tipRect.height > rootWin.innerHeight - 8) {
      top = Math.max(8, offsetY + rect.top - tipRect.height - 6);
    }
    let left = offsetX + rect.left;
    if (left + tipRect.width > rootWin.innerWidth - 12) {
      left = Math.max(8, rootWin.innerWidth - tipRect.width - 12);
    }
    tipEl.style.top = Math.round(top) + 'px';
    tipEl.style.left = Math.round(left) + 'px';
    tipEl.style.opacity = '1';
  }

  function handleRootWidgetEvent(e) {
    if (!e.target) return;
    if (e.target.tagName === 'IFRAME') {
      bindIframeDoc(e.target);
      return;
    }
    if (!e.target.closest) return;

    // 1. Priority check: Dropdown option inside stSelectboxVirtualDropdown or listbox
    const optEl = e.target.closest('[role="option"]');
    if (optEl) {
      if (optEl.hasAttribute('title')) {
        const oTitle = optEl.getAttribute('title');
        if (oTitle && !optEl.getAttribute('data-dbs-w-tip')) {
          optEl.setAttribute('data-dbs-w-tip', oTitle);
        }
        optEl.removeAttribute('title');
      }
      const hlEl = optEl.querySelector('[data-item-hl]') || optEl;
      const fullText = (
        optEl.getAttribute('data-dbs-w-tip') ||
        optEl.getAttribute('textValue') ||
        hlEl.innerText ||
        hlEl.textContent ||
        ''
      ).replace(/\s+/g, ' ').trim();
      const dropBox = optEl.closest('[data-testid="stSelectboxVirtualDropdown"], [role="listbox"]');
      let optTruncated = (
        isElementTruncated(hlEl, fullText, optEl) ||
        isElementTruncated(optEl, fullText, dropBox || optEl)
      );
      if (!optTruncated && dropBox && measureCtx && fullText) {
        try {
          const styleHl = rootWin.getComputedStyle(hlEl);
          measureCtx.font = styleHl.font || ((styleHl.fontWeight || '400') + ' ' + (styleHl.fontSize || '14px') + ' ' + (styleHl.fontFamily || 'sans-serif'));
          const tW = measureCtx.measureText(fullText).width;
          const boxW = (dropBox.clientWidth || dropBox.getBoundingClientRect().width || 0) - 28;
          if (boxW > 0 && tW > boxW) optTruncated = true;
        } catch (err) {}
      }
      const mappedOptTip = lookupChannelTabTooltip(optEl, fullText);
      const hasRichOptTip = Boolean(mappedOptTip && mappedOptTip !== fullText);
      if ((!optTruncated && !hasRichOptTip) || !fullText) {
        hideTip();
        return;
      }
      const optTipDisplay = hasRichOptTip ? mappedOptTip : fullText;
      if (activeWidget === optEl && tipEl.style.display === 'block') return;
      if (showTimer) clearTimeout(showTimer);
      activeWidget = optEl;
      showTimer = setTimeout(function() {
        showTipFor(optEl, optTipDisplay, null);
      }, 20);
      return;
    }

    // 1b. Sidebar Stacked Modality & Sub-Section Jump Links
    const stackLink = e.target.closest('a.dbs-stack-outline-link, a.dbs-stack-sublink');
    if (stackLink) {
      if (stackLink.hasAttribute('title')) {
        const sTitle = stackLink.getAttribute('title');
        if (sTitle && !stackLink.getAttribute('data-dbs-w-tip')) {
          stackLink.setAttribute('data-dbs-w-tip', sTitle);
        }
        stackLink.removeAttribute('title');
      }
      const lblSpan = stackLink.querySelector('.dbs-stack-outline-lbl, .dbs-stack-sublink-lbl');
      const lblTxt = lblSpan ? String(lblSpan.textContent || '').replace(/\s+/g, ' ').trim() : '';
      const rawFullTip = String(
        stackLink.getAttribute('data-dbs-w-tip') || lblTxt
      ).replace(/\s+/g, ' ').trim();
      const stackTrunc = Boolean(
        lblSpan && (
          lblSpan.scrollWidth > lblSpan.clientWidth + 1 ||
          isElementTruncated(lblSpan, lblTxt, lblSpan)
        )
      );
      const stackExpanded = Boolean(rawFullTip && lblTxt && rawFullTip !== lblTxt);
      if ((!stackTrunc && !stackExpanded) || !rawFullTip) {
        hideTip();
        return;
      }
      const stackTipDisplay = rawFullTip.replace(/^#\d+\s*(?:\u00b7|-)?\s*/, '');
      if (activeWidget === stackLink && tipEl.style.display === 'block') return;
      if (showTimer) clearTimeout(showTimer);
      activeWidget = stackLink;
      showTimer = setTimeout(function() {
        showTipFor(stackLink, stackTipDisplay, null);
      }, 20);
      return;
    }

    // 2. Closed Selectbox / Multiselect / Button / Tab / Pill tag
    const widget = e.target.closest(WIDGET_SEL);
    if (!widget) {
      hideTip();
      return;
    }
    if (widget.hasAttribute('title')) {
      widget.removeAttribute('title');
    }
    const inpEl = widget.querySelector ? widget.querySelector('input') : null;
    const inpVal = (inpEl && inpEl.value) ? String(inpEl.value).replace(/\s+/g, ' ').trim() : '';
    let isTruncated = (!isMaterialIconNode(widget) && widget.scrollWidth > widget.clientWidth + 1);
    if (inpEl && inpEl.scrollWidth > inpEl.clientWidth + 1) {
      isTruncated = true;
    }
    const nodes = widget.querySelectorAll('div, span, p');
    for (let i = 0; nodes.length > i; i++) {
      const n = nodes[i];
      if (n.hasAttribute('title')) n.removeAttribute('title');
      if (isMaterialIconNode(n)) continue;
      if (!isTruncated && n.scrollWidth > n.clientWidth + 1) {
        isTruncated = true;
      }
    }
    const mdEl = widget.querySelector ? widget.querySelector('[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"]') : null;
    const mdTxt = mdEl ? extractCleanHumanText(mdEl) : '';
    const domTxt = (inpVal || mdTxt || extractCleanHumanText(widget)).replace(/\s+/g, ' ').trim();
    if (!isTruncated && domTxt) {
      if (inpEl && inpVal) {
        isTruncated = isElementTruncated(inpEl, inpVal, widget);
      } else if (mdEl && mdTxt) {
        isTruncated = isElementTruncated(mdEl, mdTxt, widget);
      } else {
        isTruncated = isElementTruncated(widget, domTxt, widget);
      }
    }
    const isChannelTabCandidate = Boolean(
      (widget.matches && widget.matches('[data-testid="stTab"], [data-baseweb="tab"], [role="tab"]')) ||
      (widget.closest && widget.closest('[class*="_ch_tabstrip"], [data-testid="stSelectbox"], [data-baseweb="select"]'))
    );
    const mappedTip = (isChannelTabCandidate && domTxt) ? lookupChannelTabTooltip(widget, domTxt) : '';
    const hasRichTip = Boolean(mappedTip && mappedTip !== domTxt);
    if ((!isTruncated && !hasRichTip) || !domTxt) {
      hideTip();
      return;
    }
    const tipDisplayTxt = hasRichTip ? mappedTip : domTxt;
    if (activeWidget === widget && tipEl.style.display === 'block') return;
    if (showTimer) clearTimeout(showTimer);
    activeWidget = widget;
    showTimer = setTimeout(function() {
      showTipFor(widget, tipDisplayTxt, null);
    }, 25);
  }

  rootDoc.addEventListener('pointerover', handleRootWidgetEvent, { capture: true, passive: true });
  rootDoc.addEventListener('mouseover', handleRootWidgetEvent, { passive: true });
  rootDoc.addEventListener('mousemove', handleRootWidgetEvent, { passive: true });

  rootDoc.addEventListener('mouseout', function(e) {
    if (!activeWidget) return;
    const rel = e.relatedTarget;
    if (!rel || (activeWidget.contains && !activeWidget.contains(rel))) {
      hideTip();
    }
  }, { passive: true });
  rootDoc.addEventListener('mousedown', hideTip, { passive: true });
  rootDoc.addEventListener('wheel', hideTip, { passive: true });
  rootDoc.addEventListener('keydown', hideTip, { passive: true });

  rootWin.__dbsAgHeaderTooltips = Object.assign({
    "Rank": "Monopolar contact priority ranked by the selected projection method (normalized Beta Score %). #1 is the primary candidate contact when resolved.",
    "Contact": "Physical electrode contact on this lead (0, 1A–1C, 2A–2C, 3 or 0, 1, 2, 3 matching all Percept JSON channel names).",
    "Beta Score & Tier": "Normalized pseudo-monopolar score (100% = strongest contact on lead) and candidate tier: Primary Hotspot (>70%), Moderate (40–70%), or Low (\u003c40%).",
    "Per-Method Ranks (Euc · Str · Bus)": "Individual monopolar contact rank and relative score (%) from each of the 3 published projection methods: Behnke Inverse-Square 1/d² (2025), Strelow Distance 1/d (2022), and Busch Vertical×Ring (2023; 1A–2C only).",
    "Reliability & Fit Check": "Actionable clinical reliability check combining contact monopolar impedance (flags >4,000 Ω High / Open or \u003c250 Ω short), 4s Sliding-Window Stability (≥75% = steady hotspot vs \u003c50% = brief burst spike), 1/f impedance bias correction, and Step 1C FOOOF fit quality.",
    "Active Therapy & Return": "Active stimulation cathode (Cathode − in mA) and electrical return path (Case + Monopolar vs. Bipolar Return Anode +) from the Percept JSON.",
    "Impedance (Case Ω)": "Physical Case-to-Contact monopolar impedance (Ω) from SessionImpedance.Monopolar. Flags open/high impedance (>4,000 Ω High / Open) or short circuits (\u003c250 Ω).",
    "FOOOF Periodic (%)": "Relative monopolar score using pure FOOOF periodic power (1/f floor subtracted).",
    "Raw Band (%)": "Relative monopolar score using uncorrected raw band power (includes 1/f impedance floor).",
    "1/f Bias Shift": "Rank change caused by removing 1/f contact-impedance bias via FOOOF.",
    "Top-2 Window Stability (%)": "Percentage of 4-second sliding windows where this contact ranked in the Top 2 (≥75% = steady beta source; \u003c50% = driven by brief transient bursts).",
    "LZC Complexity": "Projected Lempel-Ziv Complexity (lower = more regular synchronized oscillations).",
    "1/f Exponent (χ)": "Projected FOOOF aperiodic 1/f^χ background slope exponent.",
    "Bipolar Pair": "Recorded differential sensing pair on this hemisphere lead.",
    "Survey Pass": "Sequential Survey pass in which this bipolar pair was recorded (Pass 1 Rings, Pass 2 Horiz Segments, Pass 3 Vert Segments).",
    "Fit Diagnosis & Action": "Automatic FOOOF spectral fit quality diagnosis: flags any pair with low model R² (\u003c 0.80) or extreme 1/f slope χ so you can select and refit it in Step 1C above.",
    "FOOOF R²": "Variance explained (R²) of the FOOOF model fit (≥0.85 indicates a high-fidelity model fit).",
    "Dominant Beta Peak": "Center frequency (Hz) and peak height (dB above 1/f^χ) of the dominant Gaussian peak inside the target band.",
    "Periodic Beta Power": "Mean oscillatory Beta power above the 1/f^χ background inside the target band (the feature F_b passed into Step 2).",
    "Adjacent Pair A": "First bipolar ring pair recorded simultaneously in Pass 1.",
    "Adjacent Pair B": "Adjacent bipolar ring pair sharing the middle contact in the same pass.",
    "Shared Contact": "Physical ring contact shared by Pair A and Pair B.",
    "Zero-Lag r": "Pearson correlation r between bandpassed signals (negative r \u003c= -0.20 indicates polarity inversion across the shared contact).",
    "Phase Lag Δφ (°)": "Mean instantaneous Hilbert phase difference Δφ in degrees (|Δφ| >= 115° indicates ~180° dipole phase reversal).",
    "180° Dipole Phase Reversal": "Indicates whether a focal dipole source sits directly at the shared middle contact.",
    "Recording": "Chronological recording index within the loaded session(s).",
    "Date Time": "Recording or patient event timestamp from the Percept JSON file.",
    "Event ID": "Unique patient event identifier type recorded by the patient programmer.",
    "Event Name": "Patient-logged clinical event label (e.g., Medikament, Gut beweglich, Schlecht beweglich, Dyskinesia).",
    "Sense ID": "Active sensing configuration or hemisphere channel associated with the logged event.",
    "Frequency Snapshot": "Indicates whether an out-of-clinic LFP Frequency Snapshot PSD spectrum was captured at this event.",
    "Source File": "Originating Percept JSON file in multi-file longitudinal sessions.",
    "Channel": "Bipolar sensing electrode channel(s) recorded in this session.",
    "Duration (s)": "Total recorded time-domain duration in seconds.",
    "Sample Rate (Hz)": "Hardware ADC sampling frequency (typically 250 Hz for BrainSense Time Domain).",
    "HPF (Hz)": "On-chip hardware High-Pass Filter cutoff frequency (HighPassFilterInHertz) active during recording.",
    "Integrity": "Packet completeness, stimulation-switch blanking gaps, and SQC artifact status.",
    "Euclidean # (%)": "Contact rank and relative score (%) using Behnke Inverse-Square 3D Midpoint Projection (2025).",
    "Behnke # (%)": "Contact rank and relative score (%) using Behnke Inverse-Square 3D Midpoint Projection (2025).",
    "Strelow # (%)": "Contact rank and relative score (%) using Strelow Weighted Endpoint Distance Projection (2022).",
    "Busch # (%)": "Contact rank and relative score (%) using Busch Frequency-Resolved Vertical-Pair × Flanking-Ring Projection (2023; 1A–2C only).",
    "Muller Ring # (%)": "Ring-level rank and relative score (%) using Muller Pattern-Based Ring Projection (2025; Rings 0–3).",
    "Behnke Ring (Exp.) # (%)": "Ring-level rank and relative score (%) using experimental Behnke-derived normalized inverse-square midpoint projection (01, 12, 23; Rings 0–3; clinical validation not established).",
    "Pair Code": "Internal canonical electrode pair code.",
    "Fit Config": "Active FOOOF fit configuration for this bipolar pair (Global Baseline vs. Custom Channel Override).",
    "Type": "Bipolar channel geometry type (Hardware Ring, Directional Segment, or Reconstructed Virtual Ring).",
    "FOOOF Periodic Power (lin)": "Mean linear oscillatory Beta power above the 1/f^χ background inside the target frequency band.",
    "FOOOF Periodic (dB > 1/f)": "Mean periodic Beta power in decibels (dB) above the 1/f^χ aperiodic floor.",
    "FOOOF Peak CF (Hz)": "Center frequency (Hz) of the dominant fitted Gaussian Beta peak.",
    "FOOOF Peak PW (dB)": "Peak height (log10 power / dB above 1/f^χ) of the dominant fitted Gaussian Beta peak.",
    "Raw Band Power (lin)": "Uncorrected total band power (includes both periodic oscillation and 1/f contact-impedance floor).",
    "1/f Offset (b)": "FOOOF aperiodic broadband offset parameter b.",
    "FOOOF MAE": "Mean Absolute Error of the FOOOF spectral fit across the fitted frequency range.",
    "FOOOF BIC": "Bayesian Information Criterion (BIC) of the selected FOOOF peak model.",
    "BF_01 (Null/Peak)": "Bayes factor comparing the null aperiodic-only model against the periodic peak model.",
    "Burst Rate (/min)": "Number of beta bursts exceeding the 75th-percentile threshold per minute.",
    "Pass Timestamp": "Recording timestamp of the survey pass containing this bipolar channel.",
    "Hardware SQC": "Medtronic hardware Signal Quality Check status (OK vs. artifact flagged)."
  }, rootWin.__dbsAgHeaderTooltips || {});

  function lookupAgHeaderTooltip(hdrName) {
    if (!hdrName) return '';
    const map = rootWin.__dbsAgHeaderTooltips || {};
    if (map[hdrName]) return map[hdrName];
    if (hdrName.indexOf('Bursts >') === 0) {
      return 'Projected percentage of recording spent in prolonged pathological beta bursts.';
    }
    return '';
  }

  function decorateAgGridHeaders(iDoc) {
    if (!iDoc || !iDoc.querySelectorAll) return;
    const hdrCells = iDoc.querySelectorAll('.ag-header-cell');
    for (let i = 0; hdrCells.length > i; i++) {
      const hc = hdrCells[i];
      const oldQs = hc.querySelectorAll('.dbs-ag-hdr-q');
      for (let k = 0; oldQs.length > k; k++) {
        oldQs[k].remove();
      }
      const txtEl = hc.querySelector('.ag-header-cell-text');
      const hdrName = txtEl ? (txtEl.innerText || txtEl.textContent || '').replace(/\s+/g, ' ').trim() : '';
      let rawTip = (hc.getAttribute('title') || '').trim();
      if (rawTip) {
        hc.setAttribute('data-dbs-hdr-tip', rawTip);
        hc.removeAttribute('title');
      }
      const titledNodes = hc.querySelectorAll('[title]');
      for (let j = 0; titledNodes.length > j; j++) {
        const tn = titledNodes[j];
        const tVal = (tn.getAttribute('title') || '').trim();
        const curTip = (hc.getAttribute('data-dbs-hdr-tip') || '').trim();
        if (tVal && (!curTip || curTip === hdrName)) {
          hc.setAttribute('data-dbs-hdr-tip', tVal);
        }
        tn.removeAttribute('title');
      }
      const existingTip = (hc.getAttribute('data-dbs-hdr-tip') || '').trim();
      if (!existingTip || existingTip === hdrName) {
        const mappedTip = lookupAgHeaderTooltip(hdrName);
        if (mappedTip) {
          hc.setAttribute('data-dbs-hdr-tip', mappedTip);
        }
      }
    }
    const bodyTitled = iDoc.querySelectorAll('.ag-cell[title], .ag-cell [title]');
    for (let b = 0; bodyTitled.length > b; b++) {
      const bn = bodyTitled[b];
      const bt = (bn.getAttribute('title') || '').trim();
      const hostC = bn.closest('.ag-cell') || bn;
      if (bt && hostC && !hostC.getAttribute('data-dbs-cell-tip')) {
        hostC.setAttribute('data-dbs-cell-tip', bt);
      }
      bn.removeAttribute('title');
    }
  }

  function handleAgGridEvent(e, ifr, isImmediateClick) {
    if (!e.target || !e.target.closest) return;
    if (e.target.closest('.ag-selection-checkbox, .ag-checkbox-input-wrapper, .ag-header-cell-resize')) {
      hideTip();
      return;
    }
    const cell = e.target.closest(AG_CELL_SEL);
    if (!cell) {
      hideTip();
      return;
    }
    const titleHost = cell.closest('[title]') || cell.querySelector('[title]');
    if (titleHost && titleHost.getAttribute) {
      const tAttr = (titleHost.getAttribute('title') || '').trim();
      if (tAttr && !cell.getAttribute('data-dbs-cell-tip')) {
        cell.setAttribute('data-dbs-cell-tip', tAttr);
      }
      titleHost.removeAttribute('title');
    }
    if (cell.hasAttribute && cell.hasAttribute('title')) {
      const cAttr = (cell.getAttribute('title') || '').trim();
      if (cAttr && !cell.getAttribute('data-dbs-cell-tip')) {
        cell.setAttribute('data-dbs-cell-tip', cAttr);
      }
      cell.removeAttribute('title');
    }
    const hdrCell = cell.closest('.ag-header-cell');
    if (hdrCell) {
      const hdrTxtEl = hdrCell.querySelector('.ag-header-cell-text') || cell;
      const hdrName = (hdrTxtEl.innerText || hdrTxtEl.textContent || '').replace(/\s+/g, ' ').trim();
      const hdrTip = (hdrCell.getAttribute('data-dbs-hdr-tip') || lookupAgHeaderTooltip(hdrName) || '').trim();
      if (hdrName) {
        const tipMsg = (hdrTip && hdrTip !== hdrName)
          ? (hdrTip.indexOf(hdrName) === 0 ? hdrTip : (hdrName + ' — ' + hdrTip))
          : hdrName;
        if (!isImmediateClick && activeWidget === hdrCell && tipEl.style.display === 'block') return;
        if (showTimer) clearTimeout(showTimer);
        activeWidget = hdrCell;
        if (isImmediateClick) {
          showTipFor(hdrCell, tipMsg, ifr);
        } else {
          showTimer = setTimeout(function() {
            showTipFor(hdrCell, tipMsg, ifr);
          }, 20);
        }
        return;
      }
    }
    const textEl = cell.querySelector('.ag-cell-value, .ag-header-cell-text, .ag-group-value') || cell;
    const domText = (textEl.innerText || textEl.textContent || '').replace(/\s+/g, ' ').trim();
    const savedTip = (cell.getAttribute('data-dbs-cell-tip') || '').trim();
    const fullText = (savedTip && savedTip.length >= domText.length) ? savedTip : domText;
    if (!fullText) {
      hideTip();
      return;
    }
    const truncated = (
      (savedTip && domText && savedTip !== domText) ||
      isElementTruncated(textEl, fullText, cell) ||
      isElementTruncated(cell, fullText, cell)
    );
    if (!truncated) {
      hideTip();
      return;
    }
    if (!isImmediateClick && activeWidget === cell && tipEl.style.display === 'block') return;
    if (showTimer) clearTimeout(showTimer);
    activeWidget = cell;
    if (isImmediateClick) {
      showTipFor(cell, fullText, ifr);
    } else {
      showTimer = setTimeout(function() {
        showTipFor(cell, fullText, ifr);
      }, 20);
    }
  }

  function ensureAgGridReady(ifr) {
    try {
      if (!ifr || !ifr.isConnected) return;
      if (!ifr.title || ifr.title.indexOf('agGrid') === -1) return;
      const iDoc = ifr.contentDocument || (ifr.contentWindow && ifr.contentWindow.document);
      if (!iDoc || !iDoc.documentElement || iDoc.readyState !== 'complete') return;
      const rootEl = iDoc.getElementById('root');
      if (!rootEl) return;
      const gridCont = iDoc.getElementById('gridContainer');
      if (gridCont) {
        gridCont.style.setProperty('width', '100%', 'important');
        if (ifr.clientWidth > 0 && iDoc.documentElement.dataset.dbsAgInitialResizeSent !== '1') {
          iDoc.documentElement.dataset.dbsAgInitialResizeSent = '1';
          if (ifr.contentWindow) {
            ifr.contentWindow.dispatchEvent(new Event('resize'));
          }
        }
        return;
      }
      const retries = parseInt(iDoc.documentElement.dataset.dbsReadyRetryCount || '0', 10);
      if (retries >= 3) return;
      iDoc.documentElement.dataset.dbsReadyRetryCount = String(retries + 1);
      if (iDoc.head) {
        const s = iDoc.createElement('script');
        s.textContent = 'try{window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:componentReady",apiVersion:1},"*");}catch(e){}';
        iDoc.head.appendChild(s);
        s.remove();
      }
    } catch (err) {}
  }

  function scheduleAgGridRecovery(ifr) {
    if (!ifr || !ifr.title || ifr.title.indexOf('agGrid') === -1) return;
    setTimeout(function() { ensureAgGridReady(ifr); }, 260);
    setTimeout(function() { ensureAgGridReady(ifr); }, 700);
    setTimeout(function() { ensureAgGridReady(ifr); }, 1500);
  }

  function bindIframeDoc(ifr) {
    try {
      const iDoc = ifr.contentDocument || (ifr.contentWindow && ifr.contentWindow.document);
      if (!iDoc || !iDoc.documentElement || !iDoc.body) return;
      if (iDoc.location && iDoc.location.href === 'about:blank' && !iDoc.body.children.length) return;
      decorateAgGridHeaders(iDoc);
      const gridCont = iDoc.getElementById('gridContainer');
      if (gridCont) {
        gridCont.style.setProperty('width', '100%', 'important');
        if (ifr.clientWidth > 0 && iDoc.documentElement.dataset.dbsAgInitialResizeSent !== '1') {
          iDoc.documentElement.dataset.dbsAgInitialResizeSent = '1';
          if (ifr.contentWindow) {
            ifr.contentWindow.dispatchEvent(new Event('resize'));
          }
        }
      } else if (ifr.title && ifr.title.indexOf('agGrid') !== -1 && iDoc.documentElement.dataset.dbsRecoveryScheduled !== '1') {
        iDoc.documentElement.dataset.dbsRecoveryScheduled = '1';
        scheduleAgGridRecovery(ifr);
      }
      if (iDoc.documentElement.dataset.dbsAgTooltipBound === '11') return;
      iDoc.documentElement.dataset.dbsAgTooltipBound = '11';

      let stEl = iDoc.getElementById('dbs-hide-native-ag-tip');
      if (iDoc.head && !stEl) {
        stEl = iDoc.createElement('style');
        stEl.id = 'dbs-hide-native-ag-tip';
        iDoc.head.appendChild(stEl);
      }
      if (stEl) {
        stEl.textContent = [
          '.ag-tooltip { display: none !important; }',
          'html, body, #root { width: 100% !important; min-width: 100% !important; margin: 0 !important; padding: 0 !important; }',
          '#gridContainer { width: 100% !important; min-width: 100% !important; }',
          '.ag-cell-label-container, .ag-right-aligned-header .ag-cell-label-container { flex-direction: row-reverse !important; justify-content: space-between !important; }',
          '.ag-header-cell-label, .ag-right-aligned-header .ag-header-cell-label { flex-direction: row !important; justify-content: flex-start !important; text-align: left !important; flex: 1 1 auto !important; overflow: hidden !important; min-width: 0 !important; }',
          '.ag-right-aligned-cell { text-align: left !important; justify-content: flex-start !important; }',
          '.ag-cell-wrapper { width: 100% !important; min-width: 0 !important; overflow: hidden !important; }',
          '.ag-cell-value, .ag-group-value, .ag-header-cell-text { overflow: hidden !important; text-overflow: ellipsis !important; white-space: nowrap !important; min-width: 0 !important; display: block !important; text-align: left !important; }'
        ].join('\n');
      }

      const hdrObs = new MutationObserver(function() {
        decorateAgGridHeaders(iDoc);
      });
      hdrObs.observe(iDoc.body, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['title']
      });
      setTimeout(function() { decorateAgGridHeaders(iDoc); }, 100);
      setTimeout(function() { decorateAgGridHeaders(iDoc); }, 350);

      iDoc.addEventListener('pointerover', function(e) {
        handleAgGridEvent(e, ifr, false);
      }, { passive: true });

      iDoc.addEventListener('mouseover', function(e) {
        handleAgGridEvent(e, ifr, false);
      }, { passive: true });

      iDoc.addEventListener('mousemove', function(e) {
        handleAgGridEvent(e, ifr, false);
      }, { passive: true });

      iDoc.addEventListener('mousedown', function(e) {
        handleAgGridEvent(e, ifr, true);
      }, { passive: true });

      iDoc.addEventListener('click', function(e) {
        handleAgGridEvent(e, ifr, true);
      }, { passive: true });

      iDoc.addEventListener('focusin', function(e) {
        handleAgGridEvent(e, ifr, true);
      }, { passive: true });

      iDoc.addEventListener('mouseout', function(e) {
        if (!activeWidget) return;
        const rel = e.relatedTarget;
        if (!rel || (activeWidget.contains && !activeWidget.contains(rel))) {
          hideTip();
        }
      }, { passive: true });

      iDoc.addEventListener('wheel', hideTip, { passive: true });
      iDoc.addEventListener('scroll', hideTip, { capture: true, passive: true });
      iDoc.addEventListener('keydown', hideTip, { passive: true });
    } catch (err) {}
  }

  let agGridIntersectionObs = null;
  if (typeof IntersectionObserver !== 'undefined') {
    agGridIntersectionObs = new IntersectionObserver(function(entries) {
      for (let k = 0; entries.length > k; k++) {
        if (entries[k].isIntersecting) {
          const ifr = entries[k].target;
          bindIframeDoc(ifr);
          ensureAgGridReady(ifr);
        }
      }
    }, { rootMargin: '320px 0px' });
  }

  function scanIframes() {
    const iframes = rootDoc.querySelectorAll('iframe');
    for (let i = 0; iframes.length > i; i++) {
      const ifr = iframes[i];
      if (!ifr.dataset.dbsLoadListenerAttached) {
        ifr.dataset.dbsLoadListenerAttached = '1';
        ifr.addEventListener('load', function() {
          bindIframeDoc(ifr);
          scheduleAgGridRecovery(ifr);
          setTimeout(function() { bindIframeDoc(ifr); }, 150);
        });
        if (agGridIntersectionObs && ifr.title && ifr.title.indexOf('agGrid') !== -1) {
          agGridIntersectionObs.observe(ifr);
        }
        if (typeof ResizeObserver !== 'undefined') {
          let lastW = 0;
          const ro = new ResizeObserver(function(entries) {
            for (let j = 0; entries.length > j; j++) {
              const w = entries[j].contentRect ? entries[j].contentRect.width : ifr.clientWidth;
              if (w > 0 && Math.abs(w - lastW) > 4) {
                lastW = w;
                bindIframeDoc(ifr);
                ensureAgGridReady(ifr);
                try {
                  if (ifr.contentWindow) {
                    ifr.contentWindow.dispatchEvent(new Event('resize'));
                  }
                } catch (e) {}
              }
            }
          });
          ro.observe(ifr);
        }
      }
      bindIframeDoc(ifr);
    }
  }

  rootWin.__dbsSyncedSubTabState = rootWin.__dbsSyncedSubTabState || {};
  rootWin.__dbsModalityChannelState = rootWin.__dbsModalityChannelState || {};
  let isProgrammaticTabSync = false;

  function normalizeTabLabel(btn) {
    if (!btn) return '';
    let raw = (btn.innerText || btn.textContent || '').replace(/\s+/g, ' ').trim().toLowerCase();
    const pIdx = raw.indexOf('(');
    if (pIdx > 0) {
      raw = raw.substring(0, pIdx).trim();
    }
    return raw;
  }

  function normalizeChannelTabLabel(btn) {
    if (!btn) return '';
    return (btn.innerText || btn.textContent || '').replace(/\s+/g, ' ').trim().toLowerCase();
  }

  function getModalityScopeKey(el) {
    if (!el || !el.closest) return '__default_modality__';
    const modBox = el.closest('[class*="st-key-_mod_panel_box_"]');
    if (!modBox || !modBox.className) return '__default_modality__';
    const m = String(modBox.className).match(/st-key-_mod_panel_box_[A-Za-z0-9_-]+/);
    return m ? m[0] : '__default_modality__';
  }

  function isChannelTabList(tabList) {
    if (!tabList || !tabList.closest) return false;
    if (tabList.closest('[data-baseweb="tab-panel"], [role="tabpanel"]')) return false;
    const btns = tabList.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
    if (!btns || 2 > btns.length) return false;
    for (let i = 0; btns.length > i; i++) {
      if (btns[i].querySelector && btns[i].querySelector('[data-testid="stIconMaterial"]')) continue;
      const txt = extractCleanHumanText(btns[i]).toLowerCase();
      if (txt.indexOf('|') !== -1) return true;
      if (
        txt.indexOf('\u00b7') !== -1 &&
        !/^(?:step|schritt|\u6b65\u9aa4|tab)\s*\d/i.test(txt) &&
        (
          /(?:^|\s)(?:rec|aufn|\u8bb0\u5f55|ch|kanal|\u901a\u9053|pass)\s*#?\d/i.test(txt) ||
          /\b(?:zero|one|two|three|eight|nine|ten|eleven)_/i.test(txt) ||
          /(?:^|\s)(?:10|11|[0-389])[abc]?-(?:10|11|[0-389])[abc]?(?:\s|$)/i.test(txt)
        )
      ) {
        return true;
      }
    }
    const sig = Array.prototype.map.call(btns, normalizeChannelTabLabel).join('||');
    if (!sig) return false;
    const modKey = getModalityScopeKey(tabList);
    const allLists = rootDoc.querySelectorAll('[data-baseweb="tab-list"], [role="tablist"]');
    let matches = 0;
    for (let j = 0; allLists.length > j; j++) {
      const other = allLists[j];
      if (other.closest && other.closest('[data-baseweb="tab-panel"], [role="tabpanel"]')) continue;
      if (getModalityScopeKey(other) !== modKey) continue;
      const oBtns = other.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
      if (!oBtns || oBtns.length !== btns.length) continue;
      if (Array.prototype.map.call(oBtns, normalizeChannelTabLabel).join('||') === sig) {
        matches++;
        if (matches >= 2) return true;
      }
    }
    return false;
  }

  function getNestedTabGroupSig(tabList) {
    if (!tabList || !tabList.closest) return '';
    const parentPanel = tabList.closest('[data-baseweb="tab-panel"], [role="tabpanel"]');
    if (!parentPanel) return '';
    const btns = tabList.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
    if (!btns || 2 > btns.length) return '';
    const b0 = normalizeTabLabel(btns[0]);
    const b1 = normalizeTabLabel(btns[1]);
    if (!b0 || !b1) return '';
    return b0 + '||' + b1;
  }

  function triggerPlotlyResize() {
    try {
      rootWin.dispatchEvent(new Event('resize'));
    } catch (err) {}
  }

  function syncModalityChannelTabs() {
    if (isProgrammaticTabSync) return false;
    const ms = getMainScrollContainer();
    const savedMainTop = (ms && typeof ms.scrollTop === 'number')
      ? ms.scrollTop
      : null;
    const modState = rootWin.__dbsModalityChannelState || {};
    const allTabLists = rootDoc.querySelectorAll('[data-baseweb="tab-list"], [role="tablist"]');
    let didSwitch = false;
    for (let i = 0; allTabLists.length > i; i++) {
      const tl = allTabLists[i];
      if (!isChannelTabList(tl)) continue;
      const modKey = getModalityScopeKey(tl);
      const desired = modState[modKey];
      if (!desired || !desired.normLabel) continue;
      const btns = tl.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
      if (!btns || 2 > btns.length) continue;
      let targetBtn = null;
      for (let j = 0; btns.length > j; j++) {
        if (normalizeChannelTabLabel(btns[j]) === desired.normLabel) {
          targetBtn = btns[j];
          break;
        }
      }
      if (targetBtn && targetBtn.getAttribute('aria-selected') !== 'true') {
        isProgrammaticTabSync = true;
        try {
          targetBtn.click();
          didSwitch = true;
        } catch (err) {}
        isProgrammaticTabSync = false;
      }
    }
    if (
      didSwitch
      && ms
      && savedMainTop !== null
      && Math.abs(ms.scrollTop - savedMainTop) > 2
    ) {
      ms.scrollTop = savedMainTop;
    }
    return didSwitch;
  }

  function syncAllNestedTabs() {
    if (isProgrammaticTabSync) return;
    const ms = getMainScrollContainer();
    const savedMainTop = (ms && typeof ms.scrollTop === 'number')
      ? ms.scrollTop
      : null;
    let didSwitchAny = syncModalityChannelTabs();
    const stateMap = rootWin.__dbsSyncedSubTabState || {};
    const allTabLists = rootDoc.querySelectorAll('[data-baseweb="tab-list"], [role="tablist"]');
    for (let i = 0; allTabLists.length > i; i++) {
      const tl = allTabLists[i];
      const sig = getNestedTabGroupSig(tl);
      if (!sig) continue;
      const desired = stateMap[sig];
      if (!desired) continue;
      const btns = tl.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
      if (!btns || 2 > btns.length) continue;
      let targetBtn = null;
      if (desired.normLabel) {
        for (let j = 0; btns.length > j; j++) {
          if (normalizeTabLabel(btns[j]) === desired.normLabel) {
            targetBtn = btns[j];
            break;
          }
        }
      }
      if (!targetBtn && typeof desired.index === 'number' && btns.length > desired.index && desired.index >= 0) {
        targetBtn = btns[desired.index];
      }
      if (targetBtn && targetBtn.getAttribute('aria-selected') !== 'true') {
        isProgrammaticTabSync = true;
        try {
          targetBtn.click();
          didSwitchAny = true;
        } catch (err) {}
        isProgrammaticTabSync = false;
      }
    }
    if (
      didSwitchAny
      && ms
      && savedMainTop !== null
      && Math.abs(ms.scrollTop - savedMainTop) > 2
    ) {
      ms.scrollTop = savedMainTop;
    }
    if (didSwitchAny) {
      setTimeout(triggerPlotlyResize, 20);
      setTimeout(triggerPlotlyResize, 90);
    }
  }

  function handleSidebarJumpClick(e) {
    if (!e || !e.target || !e.target.closest) return;
    const anchorLink = e.target.closest('a.dbs-stack-outline-link, a.dbs-stack-sublink');
    if (!anchorLink) return;
    clearViewportScrollPin();
    const href = anchorLink.getAttribute('href') || '';
    if (href.charAt(0) === '#' && href.length > 1) {
      e.preventDefault();
      const targetEl = rootDoc.getElementById(href.substring(1));
      if (targetEl && targetEl.scrollIntoView) {
        targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        try {
          rootWin.history.replaceState(null, '', href);
        } catch (err) {}
      }
    }
  }

  function extractStKeySuffix(el, prefix) {
    if (!el || !el.classList) return '';
    for (let i = 0; el.classList.length > i; i++) {
      const cls = el.classList[i];
      if (cls.indexOf(prefix) === 0) {
        return cls.substring(prefix.length);
      }
    }
    return '';
  }

  function handleSidebarOptimisticRemove(e) {
    if (!e || !e.target || !e.target.closest) return;
    const modBtnWrap = e.target.closest('[class*="st-key-_sb_stack_rm_"]');
    if (modBtnWrap && e.target.closest('button')) {
      const slugM = extractStKeySuffix(modBtnWrap, 'st-key-_sb_stack_rm_');
      const modGrp = modBtnWrap.closest('[class*="st-key-_sb_mod_grp_"]');
      const stackBox = modBtnWrap.closest('.st-key-_sb_stack_rows_box');
      const mainSlug = slugM ? slugM.replace(/-/g, '_') : '';
      const mainModBox = mainSlug
        ? rootDoc.querySelector('.st-key-_mod_panel_box_' + mainSlug)
        : null;
      const scheduleFrame = rootWin.requestAnimationFrame || function(fn) { setTimeout(fn, 0); };
      scheduleFrame(function() {
        if (modGrp) modGrp.classList.add('dbs-optimistic-removing');
        if (mainModBox) mainModBox.classList.add('dbs-optimistic-removing');
        if (stackBox) {
          const remGrps = stackBox.querySelectorAll(
            '[class*="st-key-_sb_mod_grp_"]:not(.dbs-optimistic-removing)'
          );
          let idx = 1;
          for (let i = 0; remGrps.length > i; i++) {
            const numEl = remGrps[i].querySelector('.dbs-stack-outline-num');
            if (numEl) numEl.textContent = String(idx++);
          }
          const badgeEl = rootDoc.querySelector('[data-dbs-stack-badge="1"]');
          if (badgeEl && badgeEl.textContent) {
            badgeEl.textContent = badgeEl.textContent.replace(
              /\d+/,
              String(remGrps.length)
            );
          }
          if (remGrps.length === 0) {
            stackBox.classList.add('dbs-optimistic-removing');
          }
        }
      });
      return;
    }

    const subBtnWrap = e.target.closest('[class*="st-key-_sb_sub_rm_"]');
    if (subBtnWrap && e.target.closest('button')) {
      const ancSafe = extractStKeySuffix(subBtnWrap, 'st-key-_sb_sub_rm_');
      const subRow = subBtnWrap.closest('[class*="st-key-_sb_sub_row_"]');
      const subListBox = subBtnWrap.closest('[class*="st-key-_sb_sublist_box_"]');
      const singlePageBox = subBtnWrap.closest('.st-key-_sb_single_page_box');
      const mainSubBox = ancSafe
        ? rootDoc.querySelector('.st-key-_sub_panel_box_' + ancSafe)
        : null;
      const scheduleFrame = rootWin.requestAnimationFrame || function(fn) { setTimeout(fn, 0); };
      scheduleFrame(function() {
        if (subRow) subRow.classList.add('dbs-optimistic-removing');
        if (mainSubBox) mainSubBox.classList.add('dbs-optimistic-removing');
        if (subListBox) {
          const remRows = subListBox.querySelectorAll(
            '[class*="st-key-_sb_sub_row_"]:not(.dbs-optimistic-removing)'
          );
          if (remRows.length === 0) {
            subListBox.classList.add('dbs-optimistic-removing');
            if (singlePageBox) {
              singlePageBox.classList.add('dbs-optimistic-removing');
            }
          }
        }
      });
    }
  }

  function handleTabInteraction(e) {
    if (isProgrammaticTabSync) return;
    if (e && e.isTrusted === false) return;
    if (!e || !e.target || !e.target.closest) return;
    const tabBtn = e.target.closest('[data-baseweb="tab"], [role="tab"]');
    if (!tabBtn) return;
    const tabList = tabBtn.closest('[data-baseweb="tab-list"], [role="tablist"]');
    if (!tabList) return;
    const btns = tabList.querySelectorAll('[data-baseweb="tab"], [role="tab"]');
    let targetForRecord = tabBtn;
    if (e.type === 'keyup') {
      for (let k = 0; btns.length > k; k++) {
        if (btns[k].getAttribute('aria-selected') === 'true') {
          targetForRecord = btns[k];
          break;
        }
      }
    }
    let clickedIdx = 0;
    for (let i = 0; btns.length > i; i++) {
      if (btns[i] === targetForRecord) {
        clickedIdx = i;
        break;
      }
    }
    if (isChannelTabList(tabList)) {
      const modKey = getModalityScopeKey(tabList);
      rootWin.__dbsModalityChannelState = rootWin.__dbsModalityChannelState || {};
      rootWin.__dbsModalityChannelState[modKey] = {
        index: clickedIdx,
        normLabel: normalizeChannelTabLabel(targetForRecord)
      };
    } else {
      const sig = getNestedTabGroupSig(tabList);
      if (sig) {
        rootWin.__dbsSyncedSubTabState = rootWin.__dbsSyncedSubTabState || {};
        rootWin.__dbsSyncedSubTabState[sig] = {
          index: clickedIdx,
          normLabel: normalizeTabLabel(targetForRecord)
        };
      }
    }
    setTimeout(syncAllNestedTabs, 0);
    setTimeout(syncAllNestedTabs, 25);
    setTimeout(syncAllNestedTabs, 80);
    setTimeout(triggerPlotlyResize, 35);
    setTimeout(triggerPlotlyResize, 120);
  }

  rootWin.__dbsSessionStartMs = rootWin.__dbsSessionStartMs || Date.now();
  rootWin.__dbsClientEvents = rootWin.__dbsClientEvents || [];
  rootWin.__dbsServerFlightSnapshot = rootWin.__dbsServerFlightSnapshot || {};
  rootWin.__dbsServerPhaseState = rootWin.__dbsServerPhaseState || {
    highest_sidebar_rerun: 0,
    highest_complete_rerun: 0
  };
  rootWin.__dbsComputingSinceMs = rootWin.__dbsComputingSinceMs || 0;
  rootWin.__dbsLongTaskStats = rootWin.__dbsLongTaskStats || {
    count: 0,
    total_ms: 0,
    max_ms: 0,
    recent_over_100ms: []
  };
  if (!rootWin.__dbsLongTaskObserverInstalled && typeof rootWin.PerformanceObserver === 'function') {
    rootWin.__dbsLongTaskObserverInstalled = true;
    try {
      const ltObs = new rootWin.PerformanceObserver(function(list) {
        const entries = list.getEntries ? list.getEntries() : [];
        const stats = rootWin.__dbsLongTaskStats;
        for (let i = 0; entries.length > i; i++) {
          const dur = Math.round(entries[i].duration || 0);
          stats.count += 1;
          stats.total_ms += dur;
          if (dur > stats.max_ms) {
            stats.max_ms = dur;
          }
          if (dur >= 100) {
            stats.recent_over_100ms.push({
              t_rel_s: Math.round((Date.now() - rootWin.__dbsSessionStartMs) / 10) / 100,
              duration_ms: dur
            });
            while (stats.recent_over_100ms.length > 15) {
              stats.recent_over_100ms.shift();
            }
          }
        }
      });
      ltObs.observe({ entryTypes: ['longtask'] });
    } catch (errLt) {}
  }

  function sanitizeTraceWidgetLabel(rawTxt) {
    if (!rawTxt) return '';
    let s = String(rawTxt).replace(/\s+/g, ' ').trim();
    s = s.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, '[REDACTED_EMAIL]');
    s = s.replace(/\b[A-Za-z]:[\\\/][^\s:•,()\[\]"'|—–]+/g, '[REDACTED_PATH]');
    s = s.replace(/(^|[\s:•,(\["'|—–])(?:~\/|\/[A-Za-z0-9_.-]+\/)[^\s:•,()\[\]"'|—–]*/g, '$1[REDACTED_PATH]');
    s = s.replace(/\s*\(\d+\)\s*(?=\.(?:json|dbs_session)(?![A-Za-z0-9_]))/gi, '');
    s = s.replace(/[A-Za-z0-9_\u0080-\uFFFF][^•|:,;—–()\[\]"']{0,95}?\.(?:json|dbs_session)(?![A-Za-z0-9_])/gi, '[SESSION_JSON]');
    s = s.replace(/\.[A-Za-z0-9_\u0080-\uFFFF-]+\.(?:json|dbs_session)(?![A-Za-z0-9_])/gi, '[SESSION_JSON]');
    if (s.length > 120) {
      s = s.substring(0, 120);
    }
    return s;
  }

  function findNearestStKeyClass(el) {
    let cur = el;
    let depth = 0;
    while (cur && 7 > depth) {
      if (cur.classList) {
        for (let i = 0; cur.classList.length > i; i++) {
          const c = cur.classList[i];
          if (c.indexOf('st-key-') === 0) {
            return c.substring(7);
          }
        }
      }
      cur = cur.parentElement;
      depth++;
    }
    return '';
  }

  function syncLiveFlightPayload() {
    try {
      const nodes = rootDoc.querySelectorAll('[data-dbs-flight-payload]');
      if (!nodes || !nodes.length) return;
      let maxSidebarRerun = 0;
      let maxCompleteRerun = 0;
      let latestSnap = null;
      for (let i = 0; nodes.length > i; i++) {
        const raw = nodes[i].getAttribute('data-dbs-flight-payload') || '';
        if (!raw) continue;
        try {
          const parsed = JSON.parse(raw);
          if (parsed && typeof parsed === 'object') {
            const rNum = Number(parsed.total_reruns || 0);
            const ph = String(parsed.snapshot_phase || 'rerun_complete');
            if (ph === 'sidebar_start' && rNum > maxSidebarRerun) {
              maxSidebarRerun = rNum;
            }
            if (ph === 'rerun_complete' && rNum > maxCompleteRerun) {
              maxCompleteRerun = rNum;
            }
            if (!latestSnap || rNum > Number(latestSnap.total_reruns || 0) || (rNum === Number(latestSnap.total_reruns || 0) && ph === 'rerun_complete')) {
              latestSnap = parsed;
            }
          }
        } catch (errItem) {}
      }
      if (latestSnap) {
        rootWin.__dbsServerFlightSnapshot = latestSnap;
      }
      rootWin.__dbsServerPhaseState = {
        highest_sidebar_rerun: maxSidebarRerun,
        highest_complete_rerun: maxCompleteRerun
      };
    } catch (err) {}
    const bannersNow = collectActiveLoadingBanners();
    if (bannersNow.length > 0) {
      if (!rootWin.__dbsComputingSinceMs) {
        rootWin.__dbsComputingSinceMs = Date.now();
      }
    } else {
      rootWin.__dbsComputingSinceMs = 0;
    }
  }

  function recordClientUiEvent(e) {
    if (isProgrammaticTabSync) return;
    if (e && e.isTrusted === false) return;
    if (!e || !e.target || !e.target.closest) return;
    if (e.target.closest('[data-dbs-export-trace="1"]')) return;
    if (e.target.closest('input[type="text"], textarea, [data-testid="stFileUploader"]')) return;
    const optCtrl = e.target.closest('[role="option"]');
    const tagCtrl = optCtrl ? null : e.target.closest('[data-baseweb="tag"], [data-tag]');
    const ctrl = optCtrl || tagCtrl || e.target.closest(
      '[role="tab"], [data-baseweb="tab"], summary, button, a.dbs-stack-outline-link, a.dbs-stack-sublink, [role="switch"], [data-testid="stCheckbox"] label'
    );
    if (!ctrl) return;
    let kind = 'control';
    let lbl = '';
    const roleAttr = ctrl.getAttribute('role') || '';
    const tagNm = (ctrl.tagName || '').toLowerCase();
    if (optCtrl) {
      kind = 'option';
      const listScope = (ctrl.closest && ctrl.closest('[role="listbox"], [data-testid="stMultiSelectDropdown"], [data-testid="stSelectboxVirtualDropdown"]')) || ctrl.parentElement;
      let optIdx = -1;
      if (listScope && listScope.querySelectorAll) {
        const opts = listScope.querySelectorAll('[role="option"]');
        for (let i = 0; opts.length > i; i++) {
          if (opts[i] === ctrl) {
            optIdx = i;
            break;
          }
        }
      }
      lbl = optIdx >= 0 ? ('option#' + String(optIdx)) : 'option_selected';
    } else if (tagCtrl) {
      kind = 'multiselect_tag';
      const tagScope = (ctrl.closest && ctrl.closest('[data-testid="stMultiSelectTagsContainer"], [data-baseweb="select"]')) || ctrl.parentElement;
      let tagIdx = -1;
      if (tagScope && tagScope.querySelectorAll) {
        const tags = tagScope.querySelectorAll('[data-baseweb="tag"], [data-tag]');
        for (let i = 0; tags.length > i; i++) {
          if (tags[i] === ctrl) {
            tagIdx = i;
            break;
          }
        }
      }
      lbl = tagIdx >= 0 ? ('tag#' + String(tagIdx)) : 'tag_interaction';
    } else {
      if (roleAttr === 'tab' || ctrl.getAttribute('data-baseweb') === 'tab') {
        kind = 'tab';
      } else if (tagNm === 'summary') {
        kind = 'expander';
      } else if (roleAttr === 'switch') {
        kind = 'toggle';
      } else if (tagNm === 'a') {
        kind = 'sidebar_jump';
      } else if (tagNm === 'button') {
        kind = 'button';
      }
      lbl = sanitizeTraceWidgetLabel(extractCleanHumanText(ctrl));
    }
    const stKey = sanitizeTraceWidgetLabel(findNearestStKeyClass(ctrl));
    const evBuf = rootWin.__dbsClientEvents || [];
    evBuf.push({
      t_rel_s: Math.round((Date.now() - rootWin.__dbsSessionStartMs) / 10) / 100,
      kind: kind,
      st_key: stKey,
      label: lbl
    });
    while (evBuf.length > 80) {
      evBuf.shift();
    }
    rootWin.__dbsClientEvents = evBuf;
  }

  function collectActiveLoadingBanners() {
    const out = [];
    try {
      const cards = rootDoc.querySelectorAll('.dbs-clinical-loading-card');
      for (let c = 0; cards.length > c; c++) {
        const cTxt = sanitizeTraceWidgetLabel(extractCleanHumanText(cards[c]));
        if (cTxt) out.push(cTxt);
      }
      const alerts = rootDoc.querySelectorAll('[data-testid="stAlert"], [data-testid="stSpinner"], [data-testid="stStatusWidget"]');
      for (let i = 0; alerts.length > i; i++) {
        const txt = sanitizeTraceWidgetLabel(extractCleanHumanText(alerts[i]));
        if (!txt) continue;
        if (
          txt.indexOf('Loading & computing') !== -1 ||
          txt.indexOf('Loading & rendering') !== -1 ||
          alerts[i].getAttribute('data-testid') === 'stSpinner' ||
          alerts[i].getAttribute('data-testid') === 'stStatusWidget'
        ) {
          out.push(txt);
        }
      }
    } catch (err) {}
    return out;
  }

  function isInsideHiddenTabPanel(el) {
    if (!el || !el.closest) return false;
    const tpSel = '[data-testid="stTabPanel"], [role="tabpanel"], [data-baseweb="tab-panel"]';
    let cur = el.closest(tpSel);
    let hops = 0;
    while (cur && 6 > hops) {
      if (cur.hidden || cur.hasAttribute('hidden')) return true;
      try {
        const cs = rootWin.getComputedStyle(cur);
        if (cs && cs.display === 'none') return true;
      } catch (eTab) {}
      cur = (cur.parentElement && cur.parentElement.closest)
        ? cur.parentElement.closest(tpSel)
        : null;
      hops += 1;
    }
    return false;
  }

  function collectDomAndIframeDiagnostics(isComputing, computingElapsedS) {
    const iframeItems = [];
    let hiddenExpanderIframes = 0;
    let hiddenTabIframes = 0;
    let zeroSizeIframes = 0;
    let zeroSizeCustomIframes = 0;
    try {
      const iframes = rootDoc.querySelectorAll('iframe');
      for (let i = 0; iframes.length > i; i++) {
        const f = iframes[i];
        const rawTitle = String(f.getAttribute('title') || 'iframe').replace(/[^A-Za-z0-9_.-]/g, '').substring(0, 48) || 'iframe';
        const tid = String(f.getAttribute('data-testid') || '');
        const cls = String(f.className || '');
        const isCustomComp = Boolean(
          tid === 'stCustomComponentV1' ||
          cls.indexOf('stCustomComponent') !== -1 ||
          rawTitle.toLowerCase().indexOf('aggrid') !== -1
        );
        const rect = f.getBoundingClientRect ? f.getBoundingClientRect() : { width: 0, height: 0 };
        const w = Math.round(rect.width || 0);
        const h = Math.round(rect.height || 0);
        const inClosedExpander = Boolean(f.closest && f.closest('details:not([open])'));
        const inInactiveTab = isInsideHiddenTabPanel(f);
        const isZeroSize = Boolean(1 > w || 1 > h);
        if (isCustomComp && inClosedExpander) hiddenExpanderIframes += 1;
        if (isCustomComp && inInactiveTab) hiddenTabIframes += 1;
        if (isZeroSize) zeroSizeIframes += 1;
        if (isCustomComp && isZeroSize) zeroSizeCustomIframes += 1;
        let docReady = false;
        try {
          docReady = Boolean(f.contentDocument && f.contentDocument.readyState === 'complete');
        } catch (errCross) {
          docReady = true;
        }
        iframeItems.push({
          component: rawTitle,
          is_custom_component: isCustomComp,
          width: w,
          height: h,
          inside_closed_expander: inClosedExpander,
          inside_inactive_tab: inInactiveTab,
          zero_size: isZeroSize,
          doc_ready: docReady
        });
      }
    } catch (errIf) {}

    let plotlyCharts = 0;
    let webglCanvases = 0;
    let plotlySvgShapes = 0;
    try {
      plotlyCharts = rootDoc.querySelectorAll('.js-plotly-plot').length;
      webglCanvases = rootDoc.querySelectorAll('.js-plotly-plot canvas').length;
      plotlySvgShapes = rootDoc.querySelectorAll('.js-plotly-plot .shapelayer path, .js-plotly-plot .layer-above path, .js-plotly-plot .layer-below path').length;
    } catch (errDom) {}

    const phaseState = rootWin.__dbsServerPhaseState || { highest_sidebar_rerun: 0, highest_complete_rerun: 0 };
    const pythonRerunInFlight = Boolean(phaseState.highest_sidebar_rerun > phaseState.highest_complete_rerun);
    const hasHiddenMountHazard = Boolean(hiddenExpanderIframes > 0 || hiddenTabIframes > 0);
    let stallClass = 'idle';
    if (isComputing && (hasHiddenMountHazard || (zeroSizeCustomIframes > 0 && !pythonRerunInFlight))) {
      stallClass = 'frontend_hidden_iframe_mount_hazard';
    } else if (isComputing && !pythonRerunInFlight && computingElapsedS >= 2.0) {
      stallClass = 'frontend_render_or_component_stall';
    } else if (isComputing && pythonRerunInFlight) {
      stallClass = 'backend_python_computing';
    } else if (isComputing) {
      stallClass = 'transient_transition';
    } else if (hasHiddenMountHazard) {
      stallClass = 'latent_hidden_iframe_hazard';
    }

    return {
      stall_classification: stallClass,
      mount_hazard_detected: hasHiddenMountHazard,
      python_rerun_in_flight: pythonRerunInFlight,
      highest_sidebar_rerun: phaseState.highest_sidebar_rerun,
      highest_complete_rerun: phaseState.highest_complete_rerun,
      iframe_count: iframeItems.length,
      hidden_expander_iframes_count: hiddenExpanderIframes,
      hidden_tab_iframes_count: hiddenTabIframes,
      zero_size_iframes_count: zeroSizeIframes,
      zero_size_custom_iframes_count: zeroSizeCustomIframes,
      iframes: iframeItems.slice(0, 24),
      plotly_charts_count: plotlyCharts,
      webgl_canvases_count: webglCanvases,
      plotly_svg_shapes_count: plotlySvgShapes,
      main_thread_longtasks: rootWin.__dbsLongTaskStats || { count: 0, total_ms: 0, max_ms: 0, recent_over_100ms: [] }
    };
  }

  function sanitizeTraceEventsForExport(rawList) {
    const out = [];
    if (!rawList || !rawList.length) return out;
    const startIdx = rawList.length > 80 ? (rawList.length - 80) : 0;
    for (let i = startIdx; rawList.length > i; i++) {
      const ev = rawList[i];
      if (!ev || typeof ev !== 'object') continue;
      const evKind = String(ev.kind || 'control');
      const rawLbl = String(ev.label || '');
      let safeLbl = '';
      if (evKind === 'option') {
        safeLbl = /^option(?:#\d+|_selected)$/.test(rawLbl) ? rawLbl : 'option_selected';
      } else if (evKind === 'multiselect_tag') {
        safeLbl = /^tag(?:#\d+|_interaction)$/.test(rawLbl) ? rawLbl : 'tag_interaction';
      } else {
        safeLbl = sanitizeTraceWidgetLabel(rawLbl);
      }
      out.push({
        t_rel_s: Number(ev.t_rel_s || 0),
        kind: sanitizeTraceWidgetLabel(evKind),
        st_key: sanitizeTraceWidgetLabel(String(ev.st_key || '')),
        label: safeLbl
      });
    }
    return out;
  }

  function buildLiveTracePayload() {
    syncLiveFlightPayload();
    const activeBanners = collectActiveLoadingBanners();
    const isComputing = activeBanners.length > 0;
    const computingElapsedS = (isComputing && rootWin.__dbsComputingSinceMs)
      ? Math.round((Date.now() - rootWin.__dbsComputingSinceMs) / 10) / 100
      : 0;
    const domDiag = collectDomAndIframeDiagnostics(isComputing, computingElapsedS);
    return {
      schema: 'commonsense_live_trace_v1',
      exported_at_utc: new Date().toISOString(),
      zero_phi_attestation: true,
      client_runtime: {
        is_computing_now: isComputing,
        computing_elapsed_s: computingElapsedS,
        active_computing_banners: activeBanners,
        dom_and_iframe_diagnostics: domDiag,
        viewport: [rootWin.innerWidth || 0, rootWin.innerHeight || 0],
        recent_ui_events: sanitizeTraceEventsForExport(rootWin.__dbsClientEvents || [])
      },
      server_snapshot: rootWin.__dbsServerFlightSnapshot || {}
    };
  }
  rootWin.__dbsBuildLiveTracePayload = buildLiveTracePayload;
  rootWin.__dbsSanitizeTraceWidgetLabel = sanitizeTraceWidgetLabel;
  rootWin.__dbsRecordClientUiEvent = recordClientUiEvent;

  function handleLiveTraceExportClick(e) {
    if (!e || !e.target || !e.target.closest) return;
    const expBtn = e.target.closest('[data-dbs-export-trace="1"]');
    if (!expBtn) return;
    e.preventDefault();
    e.stopPropagation();
    const payload = buildLiveTracePayload();
    try {
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: 'application/json;charset=utf-8'
      });
      const url = (rootWin.URL || URL).createObjectURL(blob);
      const dl = rootDoc.createElement('a');
      dl.href = url;
      dl.download = 'CommonSense_Live_Activity_Trace.json';
      dl.style.display = 'none';
      rootDoc.body.appendChild(dl);
      dl.click();
      dl.remove();
      setTimeout(function() {
        try {
          (rootWin.URL || URL).revokeObjectURL(url);
        } catch (err) {}
      }, 1500);
    } catch (err) {}
  }

  function isStackAdderFull(adder) {
    if (!adder) return false;
    const stateEl = adder.querySelector('.dbs-stack-adder-state');
    if (stateEl) {
      const ph = stateEl.getAttribute('data-dbs-add-ph');
      if (ph && adder.style) {
        const cleanPh = String(ph).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
        adder.style.setProperty('--dbs-add-stack-ph', "'+ " + cleanPh + "'");
      }
      if (stateEl.getAttribute('data-dbs-stack-full') === '1') return true;
    }
    if (!rootWin.getComputedStyle) return false;
    const cs = rootWin.getComputedStyle(adder);
    if (!cs) return false;
    const flag = String(cs.getPropertyValue('--dbs-stack-adder-full') || '').trim();
    if (flag === '1') return true;
    return cs.opacity === '0' && cs.pointerEvents === 'none';
  }

  function syncCollapsedStackAdder() {
    const rmBtns = rootDoc.querySelectorAll(
      '.st-key-_sb_stack_rows_box [data-testid="stButton"] button'
    );
    for (let r = 0; rmBtns.length > r; r++) {
      if (rmBtns[r].getAttribute('tabindex') !== '-1') {
        rmBtns[r].setAttribute('tabindex', '-1');
        rmBtns[r].tabIndex = -1;
      }
    }
    const adder = rootDoc.querySelector('.st-key-_sb_stack_adder_partial');
    if (!adder) return;
    const isFull = isStackAdderFull(adder);
    const focusables = adder.querySelectorAll(
      'input, button, a, [tabindex], [role="button"], [role="combobox"]'
    );
    if (isFull) {
      const links = rootDoc.querySelectorAll(
        '.st-key-_sb_stack_rows_box a.dbs-stack-outline-link'
      );
      const topContainer = rootDoc.querySelector('.st-key-data_summary');
      const topTags = topContainer
        ? topContainer.querySelectorAll('[data-tag], span[data-baseweb="tag"]')
        : [];
      const nowMs = Date.now();
      let fullSince = Number(adder.getAttribute('data-dbs-full-since') || 0);
      if (!fullSince) {
        fullSince = nowMs;
        adder.setAttribute('data-dbs-full-since', String(fullSince));
      }
      if (
        (topContainer && links.length > topTags.length && 300 > (nowMs - fullSince))
        || 150 > (nowMs - fullSince)
      ) {
        setTimeout(syncCollapsedStackAdder, 40);
        return;
      }
      adder.setAttribute('data-dbs-adder-collapsed', '1');
      const active = rootDoc.activeElement;
      if (active && adder.contains(active)) {
        let targetFocus = null;
        if (links && links.length > 0) {
          const idx = links.length > 1 ? 1 : 0;
          targetFocus = links[idx];
        }
        if (!targetFocus) {
          const det = adder.closest('details');
          targetFocus = det ? det.querySelector('summary') : null;
        }
        if (targetFocus && typeof targetFocus.focus === 'function') {
          try {
            targetFocus.focus({ preventScroll: true });
          } catch (_err) {
            targetFocus.focus();
          }
        }
      }
      adder.inert = true;
      adder.setAttribute('inert', '');
      adder.setAttribute('aria-hidden', 'true');
      for (let i = 0; focusables.length > i; i++) {
        const el = focusables[i];
        if (!el.hasAttribute('data-dbs-prev-tabindex')) {
          const prevTi = el.getAttribute('tabindex');
          el.setAttribute('data-dbs-prev-tabindex', prevTi === null ? '__none__' : prevTi);
        }
        el.setAttribute('tabindex', '-1');
        el.tabIndex = -1;
      }
    } else if (
      adder.getAttribute('data-dbs-adder-collapsed') === '1'
      || adder.hasAttribute('inert')
      || adder.hasAttribute('data-dbs-full-since')
    ) {
      adder.removeAttribute('data-dbs-adder-collapsed');
      adder.removeAttribute('data-dbs-full-since');
      adder.inert = false;
      adder.removeAttribute('inert');
      adder.removeAttribute('aria-hidden');
      for (let i = 0; focusables.length > i; i++) {
        const el = focusables[i];
        if (el.hasAttribute('data-dbs-prev-tabindex')) {
          const prev = el.getAttribute('data-dbs-prev-tabindex');
          el.removeAttribute('data-dbs-prev-tabindex');
          if (prev === '__none__') {
            el.removeAttribute('tabindex');
          } else if (prev !== null) {
            el.setAttribute('tabindex', prev);
          }
        }
      }
    }
  }

  rootDoc.addEventListener('click', handleLiveTraceExportClick, { capture: true });
  rootDoc.addEventListener('click', recordClientUiEvent, { capture: true, passive: true });
  rootDoc.addEventListener('click', handleSidebarJumpClick, { capture: true });
  rootDoc.addEventListener('click', handleSidebarOptimisticRemove, {
    capture: false,
    passive: true
  });
  rootDoc.addEventListener('mousedown', handleTabInteraction, { capture: true, passive: true });
  rootDoc.addEventListener('click', handleTabInteraction, { capture: true, passive: true });
  rootDoc.addEventListener('keyup', handleTabInteraction, { capture: true, passive: true });

  rootWin.__dbsSyncAllNestedTabs = syncAllNestedTabs;
  rootWin.__dbsSyncModalityChannelTabs = syncModalityChannelTabs;
  rootWin.__dbsScanAgGridIframes = scanIframes;
  rootWin.__dbsSyncLiveFlightPayload = syncLiveFlightPayload;
  rootWin.__dbsSyncChannelTabTooltips = syncChannelTabTooltips;
  rootWin.__dbsSyncCollapsedStackAdder = syncCollapsedStackAdder;
  scanIframes();
  syncAllNestedTabs();
  syncLiveFlightPayload();
  syncChannelTabTooltips();
  syncCollapsedStackAdder();
  const obs = new MutationObserver(function() {
    if (typeof rootWin.__dbsEnforceViewportScrollPin === 'function') {
      rootWin.__dbsEnforceViewportScrollPin();
    }
    if (typeof rootWin.__dbsCheckActivePanelSwitches === 'function') {
      rootWin.__dbsCheckActivePanelSwitches();
    }
    scanIframes();
    syncAllNestedTabs();
    syncLiveFlightPayload();
    syncChannelTabTooltips();
    syncCollapsedStackAdder();
  });
  obs.observe(rootDoc.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['aria-selected', 'hidden']
  });
  setInterval(function() {
    scanIframes();
    syncCollapsedStackAdder();
  }, 700);
})();
