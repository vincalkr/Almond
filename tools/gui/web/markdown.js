// tools/gui/web/markdown.js — Safe zero-dependency Markdown + syntax highlighter + unified diff renderer.

import { t } from "./i18n.js";

const _ARTIFACT_EXT_RE = /\.(html?|svg|png|jpe?g|webp|gif|bmp|ico|md|markdown|pdf|json|css|m?js|tsx?|jsx|py|sh|ya?ml|toml|xml|sql|csv|txt|log)$/i;
const _PLAIN_PATH_RE = /(^|[\s(>])((?:file:\/\/|\/|~\/|\.\.?\/)[^\s`<>()[\]"',;]+\.(?:html?|svg|png|jpe?g|webp|gif|bmp|ico|md|markdown|pdf|json|css|m?js|tsx?|jsx|py|sh|ya?ml|toml|xml|sql|csv|txt|log)(?:#L\d+(?:-L?\d+)?)?)(?=[\s).,;:!?<]|$)/gi;
const _PLAIN_URL_RE = /(^|[\s(*_>])(https?:\/\/[^\s<>"'`()[\]]+(?:\([^\s<>"'`()[\]]*\)[^\s<>"'`()[\]]*)*)/gi;

function _autolinkPlainUrls(text, hold) {
  return text.replace(_PLAIN_URL_RE, (full, prefix, rawUrl) => {
    let url = rawUrl;
    let tail = "";
    while (url.length > 0 && /[.,;:!?]$/.test(url)) {
      tail = url.slice(-1) + tail;
      url = url.slice(0, -1);
    }
    const decoded = url.replace(/&amp;/g, "&");
    const safe = safeUrl(decoded);
    if (!safe || !/^https?:\/\/[^/\s]+/i.test(safe)) return full;
    return `${prefix}${hold(`<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${escapeHtml(decoded)}</a>`)}${tail}`;
  });
}

function extractPreviewablePath(raw, allowRelative = false) {
  let s = String(raw || "").trim();
  if (!s || /^https?:\/\//i.test(s) || /^mailto:/i.test(s)) return "";
  if (/^file:\/\//i.test(s)) {
    s = s.replace(/^file:\/\//i, "");
    try {
      s = decodeURIComponent(s);
    } catch {
      return "";
    }
    if (/^\/[A-Za-z]:[\\/]/.test(s)) s = s.slice(1);
  }
  s = s.replace(/#L\d+(?:-L?\d+)?$/i, "");
  if (!s || /[\r\n<>*?|"]/.test(s)) return "";
  const isAbsOrRel = /^(?:\/|~\/|\.\.?\/|[A-Za-z]:[\\/])/.test(s);
  if (!isAbsOrRel && !(allowRelative && !/^[a-z]+:/i.test(s))) return "";
  if (!_ARTIFACT_EXT_RE.test(s)) return "";
  return s;
}

function artifactBasename(p) {
  const s = String(p || "");
  const idx = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
  return idx >= 0 && idx < s.length - 1 ? s.slice(idx + 1) : s;
}

export function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(url) {
  const s = String(url || "").trim();
  if (/^(https?:\/\/|file:\/\/|mailto:)/i.test(s)) return s;
  return "";
}

const KW_MAP = {
  py: /\b(def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|async|await|yield|lambda|pass|break|continue|raise|True|False|None|and|or|not|in|is)\b/g,
  js: /\b(function|const|let|var|return|import|from|export|default|class|extends|new|if|else|for|while|switch|case|break|continue|try|catch|finally|throw|async|await|true|false|null|undefined|typeof|instanceof|this)\b/g,
  c: /\b(int|long|short|char|float|double|void|bool|const|static|struct|enum|union|typedef|return|if|else|for|while|do|switch|case|break|continue|sizeof|nullptr|NULL|true|false|auto|template|typename|class|public|private|protected|namespace|using|include|define|__global__|__device__|__shared__|hipLaunchKernelGGL)\b/g,
  sh: /\b(if|then|elif|else|fi|for|in|do|done|while|case|esac|function|return|export|local|echo|cd|exit|set|unset|source)\b/g,
  go: /\b(func|package|import|type|struct|interface|return|if|else|for|range|switch|case|default|defer|go|chan|select|var|const|true|false|nil|map|make|len)\b/g,
  rs: /\b(fn|let|mut|pub|struct|enum|impl|trait|use|mod|return|if|else|for|in|while|loop|match|async|await|true|false|self|Self|Option|Result|Some|None|Ok|Err)\b/g,
  sql: /\b(SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|INDEX|JOIN|LEFT|RIGHT|INNER|ON|GROUP|BY|ORDER|LIMIT|AS|AND|OR|NOT|NULL|PRIMARY|KEY|DISTINCT)\b/gi,
};

function normLang(lang) {
  const l = (lang || "").toLowerCase().trim();
  if (["python", "py"].includes(l)) return "py";
  if (["js", "javascript", "ts", "typescript", "jsx", "tsx", "mjs"].includes(l)) return "js";
  if (["c", "cpp", "c++", "h", "hpp", "hip", "cuda"].includes(l)) return "c";
  if (["sh", "bash", "zsh", "shell"].includes(l)) return "sh";
  if (["go", "golang"].includes(l)) return "go";
  if (["rs", "rust"].includes(l)) return "rs";
  if (["sql"].includes(l)) return "sql";
  if (["json"].includes(l)) return "json";
  if (["diff", "patch"].includes(l)) return "diff";
  return "";
}

export function highlightCode(raw, lang) {
  const kind = normLang(lang);
  if (kind === "diff") return renderUnifiedDiff(raw);
  const esc = escapeHtml(raw);
  if (!kind) return esc;

  // Tokenize comments & strings first via placeholder map so keywords don't match inside them
  const stash = [];
  const hold = (cls, txt) => {
    const id = `\x00T${stash.length}\x00`;
    stash.push(`<span class="${cls}">${txt}</span>`);
    return id;
  };

  let out = esc;
  if (kind === "py" || kind === "sh") {
    out = out.replace(/(#[^\n]*)/g, (m) => hold("tok-cmt", m));
  } else if (kind === "c" || kind === "js" || kind === "go" || kind === "rs") {
    out = out.replace(/(\/\*[\s\S]*?\*\/|\/\/[^\n]*)/g, (m) => hold("tok-cmt", m));
  } else if (kind === "sql") {
    out = out.replace(/(--[^\n]*)/g, (m) => hold("tok-cmt", m));
  }

  out = out.replace(/(&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;|&#39;(?:\\.|[^&]|&(?!#39;))*?&#39;|`[^`]*`)/g,
    (m) => hold("tok-str", m));

  if (kind === "json") {
    out = out.replace(/\b(true|false|null)\b/g, `<span class="tok-kw">$1</span>`);
    out = out.replace(/\b(-?\d+(?:\.\d+)?)\b/g, `<span class="tok-num">$1</span>`);
  } else {
    const kwRe = KW_MAP[kind];
    if (kwRe) out = out.replace(kwRe, `<span class="tok-kw">$1</span>`);
    out = out.replace(/\b(\d+(?:\.\d+)?)\b/g, `<span class="tok-num">$1</span>`);
    out = out.replace(/\b([A-Za-z_]\w*)(?=\()/g, `<span class="tok-fn">$1</span>`);
  }

  return out.replace(/\x00T(\d+)\x00/g, (_, i) => stash[Number(i)]);
}

function renderInline(raw) {
  // Code spans first (protected from bold/italic/links)
  const stash = [];
  const hold = (html) => {
    const id = `\x00I${stash.length}\x00`;
    stash.push(html);
    return id;
  };
  const label = () => escapeHtml(t("tool_preview"));
  let s = String(raw ?? "");
  s = s.replace(/`([^`\n]+)`/g, (_, code) => {
    const trimmed = code.trim();
    if (/^https?:\/\/[^\s<>"]+$/i.test(trimmed)) {
      const safe = safeUrl(trimmed);
      if (safe) {
        return hold(`<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer"><code>${escapeHtml(trimmed)}</code></a>`);
      }
    }
    const p = extractPreviewablePath(code, false);
    if (p) {
      const ep = escapeHtml(p);
      const name = escapeHtml(artifactBasename(p));
      const lbl = label();
      const tip = `${ep} — ${lbl}`;
      return hold(
        `<span class="md-art-ref">` +
        `<code class="md-art-path" data-preview-path="${ep}" title="${tip}">${name}</code>` +
        `<button type="button" class="tool-preview-btn md-art-preview-btn" data-preview-path="${ep}" title="${tip}">👁 ${lbl}</button>` +
        `</span>`
      );
    }
    return hold(`<code>${escapeHtml(code)}</code>`);
  });
  s = escapeHtml(s);
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, text, url) => {
    const rawUrl = url.replace(/&amp;/g, "&");
    const artPath = extractPreviewablePath(rawUrl, true);
    if (artPath) {
      const ep = escapeHtml(artPath);
      const lbl = label();
      const tip = `${ep} — ${lbl}`;
      return hold(`<a href="#" class="md-art-link" data-preview-path="${ep}" title="${tip}">${text} <span class="md-art-eye" aria-hidden="true">👁</span></a>`);
    }
    const safe = safeUrl(rawUrl);
    if (!safe) return `${text} (${url})`;
    return hold(`<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${text}</a>`);
  });
  s = s.replace(_PLAIN_PATH_RE, (full, prefix, pathTxt) => {
    const rawPath = pathTxt.replace(/&amp;/g, "&");
    const artPath = extractPreviewablePath(rawPath, false);
    if (!artPath) return full;
    const ep = escapeHtml(artPath);
    const name = escapeHtml(artifactBasename(artPath));
    const lbl = label();
    const tip = `${ep} — ${lbl}`;
    return `${prefix}${hold(`<a href="#" class="md-art-link" data-preview-path="${ep}" title="${tip}">${name} <span class="md-art-eye" aria-hidden="true">👁</span></a>`)}`;
  });
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
  s = s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
  s = _autolinkPlainUrls(s, hold);
  return s.replace(/\x00I(\d+)\x00/g, (_, i) => stash[Number(i)]);
}

export function renderUnifiedDiff(diffStr) {
  const lines = String(diffStr || "").split("\n");
  return `<div class="udiff">${lines.map((ln) => {
    let cls = "udiff-line";
    if (ln.startsWith("+++") || ln.startsWith("---") || ln.startsWith("diff ") || ln.startsWith("index ")) cls += " udiff-meta";
    else if (ln.startsWith("@@")) cls += " udiff-hunk";
    else if (ln.startsWith("+")) cls += " udiff-add";
    else if (ln.startsWith("-")) cls += " udiff-del";
    return `<div class="${cls}">${escapeHtml(ln || " ")}</div>`;
  }).join("")}</div>`;
}

export function renderMarkdown(md) {
  const src = String(md ?? "").replace(/\r\n/g, "\n");
  if (!src) return "";

  // Extract fenced code blocks
  const blocks = [];
  const placeholder = src.replace(/```([^\n`]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const id = `\x00B${blocks.length}\x00`;
    blocks.push({ lang: lang.trim(), code: code.replace(/\n$/, "") });
    return `\n${id}\n`;
  });

  const lines = placeholder.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const ln = lines[i];
    const trimmed = ln.trim();
    if (!trimmed) { i++; continue; }

    // Fenced code block placeholder
    const bm = trimmed.match(/^\x00B(\d+)\x00$/);
    if (bm) {
      const b = blocks[Number(bm[1])];
      const langLabel = escapeHtml(b.lang || "text");
      const rawB64 = btoa(unescape(encodeURIComponent(b.code)));
      out.push(
        `<div class="code-block">` +
        `<div class="code-head"><span>${langLabel}</span>` +
        `<button class="msg-action-btn" data-copy-b64="${rawB64}">Copy</button></div>` +
        `<pre><code class="hljs">${highlightCode(b.code, b.lang)}</code></pre></div>`
      );
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      out.push("<hr>");
      i++;
      continue;
    }

    // Headings
    const hm = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${renderInline(hm[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // GFM Table
    if (trimmed.includes("|") && i + 1 < lines.length && /^\|?[\s:|\-]+\|[\s:|\-]+\|?$/.test(lines[i + 1].trim())) {
      const splitRow = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const head = splitRow(trimmed);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitRow(lines[i]));
        i++;
      }
      out.push(
        `<div class="md-table-wrap"><table><thead><tr>${head.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead>` +
        `<tbody>${rows.map((r) => `<tr>${head.map((_, ci) => `<td>${renderInline(r[ci] || "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
      );
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const bq = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        bq.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${renderMarkdown(bq.join("\n"))}</blockquote>`);
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        let item = lines[i].trim().replace(/^[-*+]\s+/, "");
        if (/^\[x\]\s+/i.test(item)) item = "☑ " + item.slice(4);
        else if (/^\[\s\]\s+/.test(item)) item = "☐ " + item.slice(4);
        items.push(`<li>${renderInline(item)}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Paragraph (collect until blank or block starter)
    const para = [ln];
    i++;
    while (i < lines.length) {
      const nxt = lines[i].trim();
      if (!nxt || /^\x00B\d+\x00$/.test(nxt) || /^(#{1,6}\s|>|[-*+]\s|\d+\.\s|-{3,}$|\*{3,}$)/.test(nxt)) break;
      para.push(lines[i]);
      i++;
    }
    out.push(`<p>${para.map(renderInline).join("<br>")}</p>`);
  }

  return `<div class="md">${out.join("")}</div>`;
}

const _USER_REF_RE = /^\[Reference artifact(?: from session "([^"]*)")?:\s*`?([^\n`]+?)`?(?:\s+\((\d+(?:[.,]\d+)?\s*(?:B|KB|MB|GB|KiB|MiB|GiB))\))?\s+—\s+[^\n]+\](?:\n+|$)/;
const _USER_FILE_RE = /^([^\n`<>:]{1,200}\.[A-Za-z0-9]{1,12}):\n```\n([\s\S]*?)\n```(?:\n+|$)/;

function _fmtShortBytes(n) {
  const v = Number(n) || 0;
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${(v / (1024 * 1024)).toFixed(1)} MB`;
}

function _renderRefChip(rawPath, sizeLabel = "", sourceChat = "") {
  const ep = escapeHtml(rawPath);
  const name = escapeHtml(artifactBasename(rawPath));
  const tipParts = [rawPath];
  if (sourceChat) tipParts.push(sourceChat);
  if (sizeLabel) tipParts.push(sizeLabel);
  tipParts.push(t("tool_preview"));
  const tip = escapeHtml(tipParts.join(" · "));
  const metaParts = [];
  if (sourceChat) metaParts.push(`${t("art_ref_badge")} · ${sourceChat}`);
  if (sizeLabel) metaParts.push(sizeLabel);
  const meta = metaParts.length
    ? `<span class="msg-user-ref-meta" title="${escapeHtml(sourceChat || "")}">${escapeHtml(metaParts.join(" · "))}</span>`
    : "";
  return (
    `<button type="button" class="msg-user-ref-chip" data-preview-path="${ep}" title="${tip}">` +
    `<span aria-hidden="true">📄</span>` +
    `<span class="msg-user-ref-name">${name}</span>` +
    `${meta}</button>`
  );
}

function _renderInlineUserPaths(text) {
  const stash = [];
  const hold = (html) => {
    const id = `\x00U${stash.length}\x00`;
    stash.push(html);
    return id;
  };
  const label = () => escapeHtml(t("tool_preview"));
  let s = String(text ?? "");
  s = s.replace(/`([^`\n]+)`/g, (full, code) => {
    const p = extractPreviewablePath(code, false);
    if (!p) return full;
    const ep = escapeHtml(p);
    const name = escapeHtml(artifactBasename(p));
    const tip = `${ep} — ${label()}`;
    return hold(`<a href="#" class="msg-user-inline-ref" data-preview-path="${ep}" title="${tip}">📄 ${name}</a>`);
  });
  s = escapeHtml(s);
  s = s.replace(_PLAIN_PATH_RE, (full, prefix, pathTxt) => {
    const rawPath = pathTxt.replace(/&amp;/g, "&");
    const artPath = extractPreviewablePath(rawPath, false);
    if (!artPath) return full;
    const ep = escapeHtml(artPath);
    const name = escapeHtml(artifactBasename(artPath));
    const tip = `${ep} — ${label()}`;
    return `${prefix}${hold(`<a href="#" class="msg-user-inline-ref" data-preview-path="${ep}" title="${tip}">📄 ${name}</a>`)}`;
  });
  s = _autolinkPlainUrls(s, hold);
  return s.replace(/\x00U(\d+)\x00/g, (_, i) => stash[Number(i)]);
}

export function renderUserText(raw) {
  let rest = String(raw ?? "").replace(/\r\n/g, "\n");
  if (!rest) return "";
  const chips = [];
  while (rest) {
    const rm = rest.match(_USER_REF_RE);
    if (rm) {
      chips.push(_renderRefChip(rm[2].trim(), rm[3] || "", rm[1] || ""));
      rest = rest.slice(rm[0].length);
      continue;
    }
    const fm = rest.match(_USER_FILE_RE);
    if (fm) {
      const fname = fm[1].trim();
      const body = fm[2];
      const innerRef = body.trim().match(_USER_REF_RE);
      if (innerRef) {
        chips.push(_renderRefChip(innerRef[2].trim(), innerRef[3] || "", innerRef[1] || ""));
      } else {
        chips.push(
          `<details class="msg-user-file">` +
          `<summary><span aria-hidden="true">📄</span>` +
          `<span class="msg-user-ref-name">${escapeHtml(fname)}</span>` +
          `<span class="msg-user-ref-meta">${escapeHtml(_fmtShortBytes(body.length))}</span></summary>` +
          `<pre>${escapeHtml(body)}</pre>` +
          `</details>`
        );
      }
      rest = rest.slice(fm[0].length);
      continue;
    }
    break;
  }
  const attsHtml = chips.length ? `<div class="msg-user-atts">${chips.join("")}</div>` : "";
  const bodyHtml = rest ? `<div class="msg-user-text">${_renderInlineUserPaths(rest)}</div>` : "";
  return `${attsHtml}${bodyHtml}`;
}
