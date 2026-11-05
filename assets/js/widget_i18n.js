(function() {
  const root = window.parent || window;
  const doc = root.document;
  const labels = __DBS_WIDGET_I18N__;
  root.__dbsWidgetLabels = labels;
  root.__dbsWidgetOriginals = root.__dbsWidgetOriginals || new WeakMap();
  root.__dbsWidgetAttributes = root.__dbsWidgetAttributes || new WeakMap();
  function translateNodeText(rawText, current) {
    if (Object.prototype.hasOwnProperty.call(current, rawText)) {
      return current[rawText];
    }
    if (rawText.endsWith(' per file') && current['{0} per file']) {
      return current['{0} per file'].replace(
        '{0}',
        rawText.slice(0, rawText.length - ' per file'.length)
      );
    }
    return null;
  }
  function translateChrome() {
    const current = root.__dbsWidgetLabels;
    const selector = (
      '[data-baseweb="popover"], [role="listbox"], ' +
      '[data-testid="stFileUploaderDropzone"]'
    );
    doc.querySelectorAll(selector).forEach(function(menu) {
      const walker = doc.createTreeWalker(menu, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const parent = node.parentElement;
        if (parent && parent.closest('[data-testid="stFileUploaderFile"]')) {
          continue;
        }
        const text = node.nodeValue.trim();
        if (!text) continue;
        const saved = root.__dbsWidgetOriginals.get(node);
        let orig = (
          saved && typeof saved === 'object' && saved.last === text
            ? saved.orig
            : null
        );
        if (!orig && translateNodeText(text, current) !== null) {
          orig = text;
        }
        if (!orig) {
          if (saved) root.__dbsWidgetOriginals.delete(node);
          continue;
        }
        const localized = translateNodeText(orig, current);
        if (localized !== null) {
          root.__dbsWidgetOriginals.set(node, {orig: orig, last: localized});
          if (text !== localized) {
            node.nodeValue = node.nodeValue.replace(text, localized);
          }
        }
      }
    });
    doc.querySelectorAll('[data-testid="stSelectbox"] [aria-label], [data-testid="stMultiSelect"] [aria-label]').forEach(function(element) {
      const text = element.getAttribute('aria-label');
      const saved = root.__dbsWidgetAttributes.get(element);
      const original = saved && saved.rendered === text ? saved.original : text;
      let localized = current[original];
      ['Remove ', 'Help for '].forEach(function(prefix) {
        if (original.startsWith(prefix)) {
          const template = current[prefix + '{0}'];
          if (template) localized = template.replace('{0}', original.slice(prefix.length));
        }
      });
      if (localized) {
        root.__dbsWidgetAttributes.set(element, {original: original, rendered: localized});
        if (text !== localized) element.setAttribute('aria-label', localized);
      }
    });
  }
  if (!root.__dbsWidgetChromeObserver) {
    let pending = false;
    root.__dbsWidgetChromeObserver = new MutationObserver(function() {
      if (pending) return;
      pending = true;
      root.requestAnimationFrame(function() { pending = false; translateChrome(); });
    });
    root.__dbsWidgetChromeObserver.observe(doc.body, {
      childList: true, subtree: true, characterData: true,
      attributes: true, attributeFilter: ['aria-label']
    });
  }
  translateChrome();
})();
