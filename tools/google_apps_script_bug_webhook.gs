/**
 * CommonSense — Zero-PHI Bug Report Relay (Google Apps Script -> GitHub Issues)
 *
 * Deployed as a free Google Apps Script Web App (`Execute as: Me`, `Access: Anyone`).
 * Keeps your Fine-Grained GitHub Token 100% private inside Google's encrypted
 * `Script Properties` store (`Project Settings -> Script Properties`):
 *
 *   - `GITHUB_TOKEN`   : Fine-grained PAT (`Issues: Read and write` ONLY on 1 repo)
 *   - `GITHUB_REPO`    : e.g. `kenhding/CommonSense` (or a private diagnostics repo)
 *   - `FALLBACK_EMAIL` : e.g. `Hao.ding@acm.org` (used if GitHub API is unreachable)
 */

var MAX_PAYLOAD_BYTES = 262144;
var MAX_GITHUB_BODY_CHARS = 62000;
var MAX_REQUESTS_PER_MINUTE = 12;
var EXPECTED_SCHEMA = "commonsense_bug_report_v1";

function _jsonResponse(payloadObj) {
  return ContentService
    .createTextOutput(JSON.stringify(payloadObj))
    .setMimeType(ContentService.MimeType.JSON);
}

function _checkRateLimit() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(2000)) {
    return false;
  }
  try {
    var cache = CacheService.getScriptCache();
    var bucket = "cs_rate_" + Math.floor(Date.now() / 60000);
    var current = parseInt(cache.get(bucket) || "0", 10);
    if (current >= MAX_REQUESTS_PER_MINUTE) {
      return false;
    }
    cache.put(bucket, String(current + 1), 90);
    return true;
  } finally {
    lock.releaseLock();
  }
}

function _cleanInlineMetaToken(val, maxLen) {
  var limit = maxLen || 64;
  var s = String(val == null ? "" : val);
  // Strip URLs, backticks, newlines, control chars, and Markdown/HTML metacharacters.
  s = s.replace(/https?:\/\/\S+/gi, "");
  s = s.replace(/[\x00-\x1F\x7F`\r\n<>[\]()@!#|\\]/g, " ");
  s = s.replace(/\s+/g, " ").trim();
  return s.substring(0, limit);
}

function _safeFromCodePoint(cp) {
  if (isNaN(cp) || cp < 1 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
    return "\uFFFD";
  }
  return String.fromCodePoint(cp);
}

function _decodeHtmlCharRefs(str) {
  return String(str || "")
    .replace(/&#x([0-9a-fA-F]{1,6});?/g, function (_, hex) {
      return _safeFromCodePoint(parseInt(hex, 16));
    })
    .replace(/&#([0-9]{1,7});?/g, function (_, dec) {
      return _safeFromCodePoint(parseInt(dec, 10));
    })
    .replace(/&(colon|tab|newline);/gi, function (_, name) {
      var low = name.toLowerCase();
      if (low === "colon") return ":";
      if (low === "tab") return "\t";
      return "\n";
    });
}

function _isDangerousLinkScheme(rawDest) {
  var s = String(rawDest || "").trim();
  if (s.charAt(0) === "<" && s.indexOf(">") > 0) {
    s = s.substring(1, s.indexOf(">"));
  } else {
    s = s.replace(/\s+(?:"[^"]*"|'[^']*'|\([^)]*\))\s*$/, "");
  }
  s = _decodeHtmlCharRefs(s).replace(/[\x00-\x20\x7F]+/g, "");
  return /^(?:javascript|vbscript|data|file|blob):/i.test(s);
}

function _sanitizeHtmlOutsideCode(proseSegment) {
  var text = String(proseSegment || "");
  // 1. Strip dangerous CommonMark angle-bracket autolinks (<javascript:...>, <data:...>, etc.) completely,
  //    and disarm http(s)/mailto/protocol autolinks (<https://...>) into escaped angle brackets.
  text = text.replace(/<([^>\s]+)>/g, function(match, inner) {
    if (_isDangerousLinkScheme(inner)) {
      return "";
    }
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(inner)) {
      return "&lt;" + inner + "&gt;";
    }
    return match;
  });

  // 2. Temporarily shield exact attribute-free structural tags emitted by format_github_issue_markdown().
  var safeTags = [];
  text = text.replace(/<(?:\/?(?:details|summary|strong|code)|details[ \t]+open)>/gi, function(tag) {
    var idx = safeTags.length;
    safeTags.push(tag);
    return "\x00SAFE_TAG_" + idx + "\x00";
  });

  // 3. Fixed-point loop strip of ALL remaining HTML tags/comments (handles nested <<img >img ...>
  //    and quoted '>' inside attributes like <img alt=">" src="...">, plus <picture>, <source>,
  //    <video>, <audio>, <a>, <svg>, <script>, etc.).
  var tagRe = /<(?:!--[\s\S]*?--|\/?[a-zA-Z!?](?:"[^"]*"|'[^']*'|[^>"'])*)>/g;
  var prev;
  do {
    prev = text;
    text = text.replace(tagRe, "");
  } while (text !== prev);

  // 4. Escape any residual stray '<' or non-blockquote '>' so malformed HTML can never reconstruct.
  text = text.replace(/</g, "&lt;");
  text = text.replace(/^([ \t]*(?:>[ \t]*)+)|>/gm, function(m, quotePrefix) {
    return quotePrefix ? quotePrefix : "&gt;";
  });

  // 5. Restore verified attribute-free structural tags.
  text = text.replace(/\x00SAFE_TAG_(\d+)\x00/g, function(_, idxStr) {
    return safeTags[parseInt(idxStr, 10)] || "";
  });
  return text;
}

function _isMarkdownEscaped(text, index) {
  var backslashes = 0;
  var pos = index - 1;
  while (pos >= 0 && text.charAt(pos) === "\\") {
    backslashes++;
    pos--;
  }
  return (backslashes % 2) === 1;
}

function _findClosingBacktickRun(str, openPos, tickCount) {
  var needle = "`".repeat(tickCount);
  var paraBreakRe = /\r?\n[ \t]*\r?\n/;
  var paraBreak = str.substring(openPos + tickCount).search(paraBreakRe);
  var limit = paraBreak === -1 ? str.length : (openPos + tickCount + paraBreak);
  var searchFrom = openPos + tickCount;
  while (searchFrom < limit) {
    var cand = str.indexOf(needle, searchFrom);
    if (cand === -1 || cand >= limit) return -1;
    var afterTicks = cand + tickCount;
    if (str.charAt(cand - 1) !== "`" && str.charAt(afterTicks) !== "`") {
      return cand;
    }
    while (afterTicks < limit && str.charAt(afterTicks) === "`") {
      afterTicks++;
    }
    searchFrom = afterTicks;
  }
  return -1;
}

function _scanBalancedBracket(str, openPos) {
  if (str.charAt(openPos) !== "[") return -1;
  var depth = 0;
  var i = openPos;
  while (i < str.length) {
    var ch = str.charAt(i);
    if (ch === "\\") {
      i += 2;
      continue;
    }
    if (ch === "`" && !_isMarkdownEscaped(str, i)) {
      var ticks = 0;
      while (i + ticks < str.length && str.charAt(i + ticks) === "`") ticks++;
      var closeRun = _findClosingBacktickRun(str, i, ticks);
      if (closeRun !== -1) {
        i = closeRun + ticks;
        continue;
      }
      i += ticks;
      continue;
    }
    if (ch === "[") {
      depth++;
    } else if (ch === "]") {
      depth--;
      if (depth === 0) return i;
    }
    i++;
  }
  return -1;
}

function _scanLinkParenDest(str, openParenPos) {
  if (str.charAt(openParenPos) !== "(") return -1;
  var depth = 0;
  var i = openParenPos;
  while (i < str.length) {
    var ch = str.charAt(i);
    if (ch === "\\") {
      i += 2;
      continue;
    }
    if (ch === "(") {
      depth++;
    } else if (ch === ")") {
      depth--;
      if (depth === 0) return i;
    } else if (ch === "\n") {
      var rest = str.substring(openParenPos + 1, i);
      if (rest.trim().length > 0) return -1;
    }
    i++;
  }
  return -1;
}

function _isDisallowedLinkDest(rawDest) {
  if (_isDangerousLinkScheme(rawDest)) return true;
  var s = String(rawDest || "").trim();
  if (s.charAt(0) === "<" && s.indexOf(">") > 0) {
    s = s.substring(1, s.indexOf(">")).trim();
  } else {
    s = s.replace(/\s+(?:"[^"]*"|'[^']*'|\([^)]*\))\s*$/, "").trim();
  }
  s = _decodeHtmlCharRefs(s).replace(/[\x00-\x20\x7F]+/g, "");
  if (!s) return true;
  return !/^https?:\/\//i.test(s);
}

function _flushProseBuffer(proseBuf) {
  if (!proseBuf) return "";
  var cleaned = _sanitizeHtmlOutsideCode(proseBuf);
  // Wrap bare GitHub @mentions on non-indented prose lines so issues never ping external users,
  // while leaving 4-space/tab indented code lines untouched. Any backtick inside proseBuf is
  // guaranteed escaped or unmatched (genuine inline code spans bypass proseBuf).
  return cleaned.replace(/^([^\r\n]*)/gm, function(line) {
    if (/^(?: {4,}|\t)/.test(line)) {
      return line;
    }
    return line.replace(
      /(^|[^a-zA-Z0-9_])@([a-zA-Z0-9](?:[a-zA-Z0-9]|-(?=[a-zA-Z0-9])){0,38})\b(`?)/g,
      function(_, pre, user, postTick) {
        var leftPad = pre === "`" ? " " : "";
        var rightPad = postTick === "`" ? " " : "";
        return pre + leftPad + "`@" + user + "`" + rightPad + postTick;
      }
    );
  });
}

function _sanitizeMarkdownProseChunk(chunk) {
  var out = "";
  var proseBuf = "";
  var i = 0;
  var refDefAtLineStartRe = /^(?:[ \t]*>[ \t]*)*[ \t]{0,3}\[[^\][\r\n]+\]:[ \t]*(?:\r?\n(?:[ \t]*>[ \t]*)?[ \t]*)?\S+[^\r\n]*/;
  var asciiPunctRe = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/;
  while (i < chunk.length) {
    // At line start (guaranteed outside inline code spans), strip single-line or multiline
    // CommonMark link reference definitions (`[id]: url`, `[id]:\n url`, `> [id]: url`).
    if (i === 0 || chunk.charAt(i - 1) === "\n") {
      var refMatch = chunk.substring(i).match(refDefAtLineStartRe);
      if (refMatch) {
        i += refMatch[0].length;
        continue;
      }
    }
    // CommonMark backslash escape: an escaped ASCII punctuation character (such as `\` + `` ` ``)
    // is literal prose and can never open an inline code span.
    if (chunk.charAt(i) === "\\") {
      var nextCh = chunk.charAt(i + 1);
      if (nextCh && asciiPunctRe.test(nextCh)) {
        proseBuf += "\\" + nextCh;
        i += 2;
        continue;
      }
      proseBuf += "\\";
      i += 1;
      continue;
    }
    // CommonMark image token ![alt](dest) or ![alt][ref] or ![alt] — parsed BEFORE
    // any backtick code span inside `alt` or `dest` can split the token.
    if (chunk.charAt(i) === "!" && chunk.charAt(i + 1) === "[") {
      var altEnd = _scanBalancedBracket(chunk, i + 1);
      if (altEnd !== -1) {
        var nextIdx = altEnd + 1;
        if (chunk.charAt(nextIdx) === "(") {
          var destEnd = _scanLinkParenDest(chunk, nextIdx);
          if (destEnd !== -1) {
            proseBuf += "[image-removed]";
            i = destEnd + 1;
            continue;
          }
        }
        var wsMatch = chunk.substring(nextIdx).match(/^[ \t]*\r?\n?[ \t]*\[/);
        if (wsMatch) {
          var refOpen = nextIdx + wsMatch[0].length - 1;
          var refEnd = _scanBalancedBracket(chunk, refOpen);
          if (refEnd !== -1) {
            proseBuf += "[image-removed]";
            i = refEnd + 1;
            continue;
          }
        }
        proseBuf += "[image-removed]";
        i = nextIdx;
        continue;
      }
    }
    // Genuine unescaped inline code span (`...` or ``...``) outside image syntax: preserve verbatim.
    if (chunk.charAt(i) === "`" && !_isMarkdownEscaped(chunk, i)) {
      var tickCount = 0;
      while (i + tickCount < chunk.length && chunk.charAt(i + tickCount) === "`") {
        tickCount++;
      }
      var foundClose = _findClosingBacktickRun(chunk, i, tickCount);
      if (foundClose !== -1) {
        out += _flushProseBuffer(proseBuf);
        proseBuf = "";
        out += chunk.substring(i, foundClose + tickCount);
        i = foundClose + tickCount;
        continue;
      }
      proseBuf += "`".repeat(tickCount);
      i += tickCount;
      continue;
    }
    // Standard inline link [label](dest): disarm dangerous or non-https?:// destinations
    // even when obfuscated with HTML character references or embedded tabs/newlines.
    if (chunk.charAt(i) === "[") {
      var lblEnd = _scanBalancedBracket(chunk, i);
      if (lblEnd !== -1 && chunk.charAt(lblEnd + 1) === "(") {
        var pEnd = _scanLinkParenDest(chunk, lblEnd + 1);
        if (pEnd !== -1) {
          var rawDest = chunk.substring(lblEnd + 2, pEnd);
          if (_isDisallowedLinkDest(rawDest)) {
            proseBuf += chunk.substring(i + 1, lblEnd);
            i = pEnd + 1;
            continue;
          }
        }
      }
    }
    proseBuf += chunk.charAt(i);
    i++;
  }
  out += _flushProseBuffer(proseBuf);
  return out;
}

function _parseFenceLineInfo(rawLine) {
  var stripped = rawLine.replace(/\r?\n$/, "");
  var bqDepth = 0;
  var rest = stripped;
  while (true) {
    var mBq = rest.match(/^ {0,3}> ?/);
    if (!mBq) break;
    bqDepth++;
    rest = rest.substring(mBq[0].length);
  }
  return { bqDepth: bqDepth, rest: rest };
}

function _sanitizeUntrustedMarkdown(rawStr) {
  var text = String(rawStr || "");
  if (!text) return "";
  // Parse fenced code blocks strictly following CommonMark §4.5:
  // - Opening fence allows <=3 leading spaces (`^ {0,3}`), >=3 backticks or tildes,
  //   and backtick fence info strings CANNOT contain any backtick character.
  // - Closing fence requires matching blockquote depth, <=3 leading spaces,
  //   >= opening fence length of the identical fence char, and optional trailing spaces/tabs only.
  var lines = text.match(/[^\r\n]*(?:\r?\n|$)/g) || [];
  if (lines.length > 0 && lines[lines.length - 1] === "") {
    lines.pop();
  }
  var outParts = [];
  var proseBuf = "";
  var idx = 0;
  while (idx < lines.length) {
    var info = _parseFenceLineInfo(lines[idx]);
    var openMatch = info.rest.match(/^ {0,3}(`{3,}|~{3,})([^\r\n]*)$/);
    var validOpen = false;
    var fenceChar = "";
    var fenceLen = 0;
    if (openMatch) {
      fenceChar = openMatch[1].charAt(0);
      fenceLen = openMatch[1].length;
      var infoStr = openMatch[2];
      if (fenceChar !== "`" || infoStr.indexOf("`") === -1) {
        validOpen = true;
      }
    }
    if (!validOpen) {
      proseBuf += lines[idx];
      idx++;
      continue;
    }
    if (proseBuf) {
      outParts.push(_sanitizeMarkdownProseChunk(proseBuf));
      proseBuf = "";
    }
    var fenceBlock = lines[idx];
    idx++;
    while (idx < lines.length) {
      var nextInfo = _parseFenceLineInfo(lines[idx]);
      if (nextInfo.bqDepth < info.bqDepth) {
        break;
      }
      fenceBlock += lines[idx];
      if (nextInfo.bqDepth === info.bqDepth) {
        var closeMatch = nextInfo.rest.match(/^ {0,3}(`{3,}|~{3,})[ \t]*$/);
        if (
          closeMatch &&
          closeMatch[1].charAt(0) === fenceChar &&
          closeMatch[1].length >= fenceLen
        ) {
          idx++;
          break;
        }
      }
      idx++;
    }
    outParts.push(fenceBlock);
  }
  if (proseBuf) {
    outParts.push(_sanitizeMarkdownProseChunk(proseBuf));
  }
  return outParts.join("");
}

function _githubRequest(url, method, token, bodyObj) {
  var options = {
    method: method,
    muteHttpExceptions: true,
    headers: {
      "Authorization": "Bearer " + token,
      "Accept": "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "CommonSense-GAS-BugRelay/1.0"
    }
  };
  if (bodyObj) {
    options.contentType = "application/json";
    options.payload = JSON.stringify(bodyObj);
  }
  return UrlFetchApp.fetch(url, options);
}

function _findExistingOpenIssue(repo, token, reportId) {
  var url = "https://api.github.com/repos/" + repo + "/issues?state=open&per_page=50";
  var resp = _githubRequest(url, "get", token, null);
  if (resp.getResponseCode() !== 200) {
    return null;
  }
  var items = JSON.parse(resp.getContentText() || "[]");
  var tag = "[" + reportId + "]";
  for (var i = 0; i < items.length; i++) {
    var it = items[i];
    if (!it.pull_request && it.title && it.title.indexOf(tag) !== -1) {
      return it;
    }
  }
  return null;
}

function doPost(e) {
  try {
    if (!_checkRateLimit()) {
      return _jsonResponse({ ok: false, error: "Rate limit exceeded; please retry shortly." });
    }
    if (!e || !e.postData || !e.postData.contents) {
      return _jsonResponse({ ok: false, error: "Empty request payload." });
    }
    var rawText = String(e.postData.contents);
    if (rawText.length > MAX_PAYLOAD_BYTES) {
      return _jsonResponse({
        ok: false,
        error: "1-Click bug report was not sent because the diagnostic payload exceeds the relay size limit. Please use 'Report via Email App' or 'Download Diagnostic (.json)' and email the file instead."
      });
    }

    var report = JSON.parse(rawText);
    var reportId = String(report.report_id || "");
    if (report.schema !== EXPECTED_SCHEMA || !/^ERR-[0-9A-F]{6,12}$/.test(reportId)) {
      return _jsonResponse({ ok: false, error: "Invalid CommonSense diagnostic schema." });
    }

    var props = PropertiesService.getScriptProperties();
    var token = (props.getProperty("GITHUB_TOKEN") || "").trim();
    var repo = (props.getProperty("GITHUB_REPO") || "kenhding/CommonSense").trim();
    var fallbackEmail = (props.getProperty("FALLBACK_EMAIL") || "Hao.ding@acm.org").trim();

    var safeReportId = _cleanInlineMetaToken(reportId, 16);
    var panel = _cleanInlineMetaToken(report.panel || "Application", 80) || "Application";
    var excType = _cleanInlineMetaToken((report.exception && report.exception.type) || "Exception", 60) || "Exception";
    var safeVer = _cleanInlineMetaToken(report.app_version || "0.2.0", 32) || "0.2.0";
    var safeMode = _cleanInlineMetaToken(report.execution_mode || "unknown", 32) || "unknown";
    var env = report.environment || {};
    var safeOs = _cleanInlineMetaToken(env.os || "?", 32) || "?";
    var safeArch = _cleanInlineMetaToken(env.arch || "", 32);
    var safePy = _cleanInlineMetaToken(env.python || "?", 32) || "?";
    var osDisplay = safeArch ? (safeOs + " " + safeArch) : safeOs;

    var title = _sanitizeUntrustedMarkdown("[" + safeReportId + "] " + panel + ": " + excType);
    var markdownBody = _sanitizeUntrustedMarkdown(String(report.markdown_body || rawText));
    if (markdownBody.length > MAX_GITHUB_BODY_CHARS) {
      markdownBody = markdownBody.substring(0, MAX_GITHUB_BODY_CHARS) + "\n\n_(Truncated to fit GitHub Issue limit)_";
    }

    if (token && repo.indexOf("/") !== -1) {
      var existing = _findExistingOpenIssue(repo, token, safeReportId);
      if (existing && existing.number) {
        var safeNote = report.reporter_note
          ? _sanitizeUntrustedMarkdown(
              String(report.reporter_note).replace(/[\r\n]+/g, " ").trim().substring(0, 240)
            )
          : "";
        var rawCommentBody = [
          "### Additional Anonymous Occurrence (`" + safeReportId + "`)",
          "- **Version / Mode:** `v" + safeVer + "` (`" + safeMode + "`)",
          "- **OS / Python:** `" + osDisplay + "` · Python `" + safePy + "`",
          safeNote ? ("- **Reporter Note:** " + safeNote) : ""
        ].filter(Boolean).join("\n");
        var commentBody = _sanitizeUntrustedMarkdown(rawCommentBody);

        var cResp = _githubRequest(
          "https://api.github.com/repos/" + repo + "/issues/" + existing.number + "/comments",
          "post",
          token,
          { body: commentBody }
        );
        if (cResp.getResponseCode() >= 200 && cResp.getResponseCode() < 300) {
          return _jsonResponse({
            ok: true,
            issue_number: existing.number,
            deduplicated: true
          });
        }
      } else {
        var createResp = _githubRequest(
          "https://api.github.com/repos/" + repo + "/issues",
          "post",
          token,
          {
            title: title,
            body: markdownBody,
            labels: ["bug"]
          }
        );
        if (createResp.getResponseCode() === 422 || createResp.getResponseCode() === 403) {
          // Retry without labels if repository lacks the "bug" label.
          createResp = _githubRequest(
            "https://api.github.com/repos/" + repo + "/issues",
            "post",
            token,
            { title: title, body: markdownBody }
          );
        }
        if (createResp.getResponseCode() >= 200 && createResp.getResponseCode() < 300) {
          var created = JSON.parse(createResp.getContentText() || "{}");
          return _jsonResponse({
            ok: true,
            issue_number: created.number || null,
            deduplicated: false
          });
        }
      }
    }

    // Automatic email safety net if GITHUB_TOKEN is unset or GitHub API is down.
    if (fallbackEmail) {
      MailApp.sendEmail({
        to: fallbackEmail,
        subject: "[CommonSense Bug " + safeReportId + "] " + panel + " (" + excType + ")",
        body: markdownBody
      });
      return _jsonResponse({ ok: true, emailed_fallback: true });
    }

    return _jsonResponse({ ok: false, error: "Relay is missing GITHUB_TOKEN and FALLBACK_EMAIL." });
  } catch (err) {
    return _jsonResponse({ ok: false, error: "Relay error: " + String(err).substring(0, 120) });
  }
}

/**
 * Run this function ONCE inside the Google Apps Script editor (`Run -> testWebhookSetup`)
 * to authorize `UrlFetchApp` + `MailApp` permissions and verify your GitHub token!
 */
function testWebhookSetup() {
  var props = PropertiesService.getScriptProperties();
  var token = (props.getProperty("GITHUB_TOKEN") || "").trim();
  var repo = (props.getProperty("GITHUB_REPO") || "kenhding/CommonSense").trim();
  var fallbackEmail = (props.getProperty("FALLBACK_EMAIL") || "Hao.ding@acm.org").trim();

  Logger.log("Configured GITHUB_REPO = " + repo);
  Logger.log("Configured FALLBACK_EMAIL = " + fallbackEmail);
  Logger.log("Remaining daily Google email quota = " + MailApp.getRemainingDailyQuota());

  if (!token) {
    Logger.log("WARNING: GITHUB_TOKEN is empty in Project Settings -> Script Properties. Relay will use MailApp email fallback.");
    return;
  }
  var resp = _githubRequest("https://api.github.com/repos/" + repo, "get", token, null);
  Logger.log("GitHub repo check HTTP status = " + resp.getResponseCode());
  if (resp.getResponseCode() === 200) {
    Logger.log("SUCCESS: Fine-grained GitHub token verified for " + repo + "!");
  } else {
    Logger.log("ERROR from GitHub API: " + resp.getContentText());
  }
}
