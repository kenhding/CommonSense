function(valA, valB) {
  function classify(v) {
    if (v === null || v === undefined) {
      return { cat: 2, num: 0, str: '' };
    }
    if (typeof v === 'number') {
      if (isNaN(v) || !isFinite(v)) {
        return { cat: 2, num: 0, str: '' };
      }
      return { cat: 0, num: v, str: String(v) };
    }
    var s = String(v).trim();
    if (
      s === '' ||
      s === '—' ||
      s === 'N/A' ||
      s === 'NaN' ||
      s === 'nan'
    ) {
      return { cat: 2, num: 0, str: '' };
    }
    if (/^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$/.test(s)) {
      var n = Number(s.replace(/,/g, ''));
      if (!isNaN(n) && isFinite(n)) {
        return { cat: 0, num: n, str: s };
      }
    }
    return { cat: 1, num: 0, str: s };
  }

  var a = classify(valA);
  var b = classify(valB);
  if (a.cat !== b.cat) {
    return a.cat < b.cat ? -1 : 1;
  }
  if (a.cat === 2) {
    return 0;
  }
  if (a.cat === 0) {
    if (a.num < b.num) return -1;
    if (a.num > b.num) return 1;
    return a.str < b.str ? -1 : (a.str > b.str ? 1 : 0);
  }
  var lc = a.str.localeCompare(b.str, undefined, {
    numeric: true,
    sensitivity: 'base'
  });
  if (lc !== 0) {
    return lc < 0 ? -1 : 1;
  }
  return a.str < b.str ? -1 : (a.str > b.str ? 1 : 0);
}
