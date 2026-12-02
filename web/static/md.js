/* Лёгкий безопасный рендерер Markdown для ответов модели (без внешних библиотек, работает офлайн).
 * Поддерживает: блоки кода (с кнопкой «Копировать»), таблицы, вложенные списки, заголовки, цитаты, ссылки http(s),
 * **жирный**, *курсив*, ~~зачёркнутый~~, `код`, формулы LaTeX (\( \), \[ \], $$ $$, $…$) в виде читаемого текста.
 * Весь пользовательский текст экранируется; HTML из модели никогда не вставляется как есть.
 * Код внутри блоков НЕ обрабатывается (в отличие от прежней версии: x**2 + y**2 больше не превращается в жирный). */
(function (root) {
  "use strict";

  var ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) { return ESC[c]; }); }

  var GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", varepsilon: "ε", zeta: "ζ", eta: "η", theta: "θ", vartheta: "ϑ",
    kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ", phi: "φ", varphi: "φ", chi: "χ", psi: "ψ", omega: "ω",
    Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ", Pi: "Π", Sigma: "Σ", Phi: "Φ", Psi: "Ψ", Omega: "Ω" };
  var SYMS = { cdot: "·", times: "×", div: "÷", pm: "±", mp: "∓", leq: "≤", le: "≤", geq: "≥", ge: "≥", neq: "≠", ne: "≠", approx: "≈", sim: "∼",
    equiv: "≡", infty: "∞", rightarrow: "→", to: "→", Rightarrow: "⇒", leftarrow: "←", Leftarrow: "⇐", leftrightarrow: "↔", degree: "°", circ: "°",
    sum: "Σ", prod: "Π", int: "∫", partial: "∂", nabla: "∇", ldots: "…", cdots: "⋯", dots: "…", quad: " ", qquad: "  ", propto: "∝",
    ll: "≪", gg: "≫", angle: "∠", perp: "⊥", parallel: "∥", in: "∈", cup: "∪", cap: "∩", forall: "∀", exists: "∃", sin: "sin", cos: "cos",
    tan: "tan", log: "log", ln: "ln", exp: "exp", lim: "lim", min: "min", max: "max" };
  var SUP = { "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "+": "⁺", "-": "⁻", "−": "⁻",
    "=": "⁼", "(": "⁽", ")": "⁾", "n": "ⁿ", "i": "ⁱ" };
  var SUB = { "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉", "+": "₊", "-": "₋", "=": "₌",
    "(": "₍", ")": "₎", "a": "ₐ", "e": "ₑ", "o": "ₒ", "x": "ₓ", "i": "ᵢ", "j": "ⱼ", "n": "ₙ", "m": "ₘ", "k": "ₖ", "t": "ₜ" };

  function mapChars(s, table) {
    var out = "";
    for (var i = 0; i < s.length; i++) {
      var r = table[s[i]];
      if (r === undefined) return null;
      out += r;
    }
    return out;
  }

  /* LaTeX → читаемый текст (без MathJax: приложение работает офлайн). */
  function texToText(src) {
    var s = String(src == null ? "" : src);
    s = s.replace(/\\(?:text|mathrm|mathbf|mathit|operatorname|textbf|mathbb|mathcal|boldsymbol)\s*\{([^{}]*)\}/g, "$1");
    s = s.replace(/\^\{([^{}]*)\}/g, function (_, a) { var r = mapChars(a, SUP); return r === null ? "^(" + a + ")" : r; });
    s = s.replace(/\^([0-9A-Za-z+\-])/g, function (_, a) { var r = mapChars(a, SUP); return r === null ? "^" + a : r; });
    s = s.replace(/_\{([^{}]*)\}/g, function (_, a) { var r = mapChars(a, SUB); return r === null ? "_(" + a + ")" : r; });
    s = s.replace(/_([0-9A-Za-z])/g, function (_, a) { var r = mapChars(a, SUB); return r === null ? "_" + a : r; });
    var SIMPLE = /^[\w.,·⁰¹²³⁴⁵⁶⁷⁸⁹₀-₉ₐₑₒₓᵢⱼₙₘₖₜ]+$/;
    for (var i = 0; i < 5; i++) {
      s = s.replace(/\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, function (_, a, b) {
        return (SIMPLE.test(a) ? a : "(" + a + ")") + "/" + (SIMPLE.test(b) ? b : "(" + b + ")");
      });
    }
    s = s.replace(/\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}/g, "$1√($2)").replace(/\\sqrt\s*\{([^{}]*)\}/g, "√($1)");
    s = s.replace(/\\(?:left|right|bigl|bigr|Bigl|Bigr|big|Big)\b\s*/g, "");
    s = s.replace(/\\([A-Za-z]+)/g, function (m, n) { return GREEK[n] || SYMS[n] || n; });
    s = s.replace(/\\[,;:! ]/g, " ").replace(/\\\\/g, " ").replace(/\\([%_&#$])/g, "$1");
    s = s.replace(/[{}]/g, "");
    return s.replace(/\s+/g, " ").trim();
  }

  function mathSpan(tex, block) {
    return '<span class="math' + (block ? " block" : "") + '">' + esc(texToText(tex)) + "</span>";
  }

  /* Строчные элементы. Код и формулы «прячутся» в токены, чтобы разметка не трогала их содержимое. */
  function inline(raw) {
    var keep = [];
    function hold(html) { keep.push(html); return "\u0000" + (keep.length - 1) + "\u0001"; }
    var s = String(raw == null ? "" : raw);
    s = s.replace(/`([^`\n]+)`/g, function (_, c) { return hold("<code>" + esc(c) + "</code>"); });
    s = s.replace(/\\\((.+?)\\\)/g, function (_, t) { return hold(mathSpan(t)); });
    // $…$ считаем формулой только если внутри есть \ ^ или _ (чтобы не ломать суммы вида «$5 и $10»)
    s = s.replace(/\$([^$\n]*[\\^_][^$\n]*)\$/g, function (_, t) { return hold(mathSpan(t)); });
    s = esc(s);
    s = s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, function (_, t, u) {
      return hold('<a href="' + u + '" target="_blank" rel="noopener noreferrer">' + t + "</a>");
    });
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<b>$1</b>").replace(/__([^_\n]+?)__/g, "<b>$1</b>");
    s = s.replace(/(^|[\s(])\*([^\s*][^*\n]*?)\*(?=$|[\s).,;:!?])/g, "$1<i>$2</i>");
    s = s.replace(/~~([^~\n]+?)~~/g, "<s>$1</s>");
    s = s.replace(/\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]/g, '<span class="cite">[$1]</span>');
    for (var i = 0; i < 3 && /\u0000\d+\u0001/.test(s); i++) {
      s = s.replace(/\u0000(\d+)\u0001/g, function (_, k) { return keep[+k]; });
    }
    return s;
  }

  function codeBlock(lang, code) {
    return '<div class="code"><div class="ch"><span>' + esc(lang || "код") +
      '</span><button type="button" class="cp" data-copy="code">Копировать</button></div><pre><code>' + esc(code) + "</code></pre></div>";
  }

  var LIST = /^(\s*)([-*+•]|(\d{1,3})[.)])\s+(.*)$/;
  var TOKEN = /^\u0002(\d+)\u0003$/;
  var SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

  function splitRow(l) {
    var s = l.trim();
    if (s.charAt(0) === "|") s = s.slice(1);
    if (s.charAt(s.length - 1) === "|") s = s.slice(0, -1);
    return s.split("|").map(function (c) { return c.trim(); });
  }

  function buildList(items) {
    var html = "", st = [];
    items.forEach(function (it) {
      while (st.length && it.indent < st[st.length - 1].indent) html += "</li></" + (st.pop().ordered ? "ol" : "ul") + ">";
      if (!st.length || it.indent > st[st.length - 1].indent) {
        html += "<" + (it.ordered ? "ol" + (it.num > 1 && !st.length ? ' start="' + it.num + '"' : "") : "ul") + "><li>" + it.text;
        st.push({ ordered: it.ordered, indent: it.indent });
      } else html += "</li><li>" + it.text;
    });
    while (st.length) html += "</li></" + (st.pop().ordered ? "ol" : "ul") + ">";
    return html;
  }

  function render(src) {
    var text = String(src == null ? "" : src).replace(/\r\n?/g, "\n");
    var blocks = [];
    function stash(html) { blocks.push(html); return "\n\u0002" + (blocks.length - 1) + "\u0003\n"; }
    // 1. Блоки кода (незакрытый блок во время стриминга тоже считается кодом до конца текста), затем display-формулы
    text = text.replace(/```([\w+#.\-]*)[^\S\n]*\n([\s\S]*?)(?:```|$)/g, function (_, lang, code) { return stash(codeBlock(lang, code.replace(/\n$/, ""))); });
    text = text.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, function (_, a, b) { return stash('<div class="mathwrap">' + mathSpan(a || b, true) + "</div>"); });

    var lines = text.split("\n"), out = [], i = 0;
    function isBlockStart(k) {
      var l = lines[k];
      return TOKEN.test(l.trim()) || /^#{1,6}\s+\S/.test(l) || /^\s*>/.test(l) || LIST.test(l) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(l) ||
        (l.indexOf("|") >= 0 && k + 1 < lines.length && lines[k + 1].indexOf("|") >= 0 && SEP.test(lines[k + 1]));
    }
    while (i < lines.length) {
      var l = lines[i], m;
      if (!l.trim()) { i++; continue; }
      if ((m = TOKEN.exec(l.trim()))) { out.push(blocks[+m[1]]); i++; continue; }
      if ((m = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(l))) {
        var n = Math.min(m[1].length + 2, 6);
        out.push("<h" + n + ">" + inline(m[2]) + "</h" + n + ">"); i++; continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.push("<hr>"); i++; continue; }
      if (/^\s*>/.test(l)) {
        var q = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) { q.push(lines[i].replace(/^\s*>\s?/, "")); i++; }
        out.push("<blockquote>" + render(q.join("\n")) + "</blockquote>"); continue;
      }
      if (l.indexOf("|") >= 0 && i + 1 < lines.length && lines[i + 1].indexOf("|") >= 0 && SEP.test(lines[i + 1])) {
        var head = splitRow(l), rows = [];
        i += 2;
        while (i < lines.length && lines[i].trim() && lines[i].indexOf("|") >= 0 && !TOKEN.test(lines[i].trim())) { rows.push(splitRow(lines[i])); i++; }
        var t = '<div class="tw"><table><thead><tr>' + head.map(function (c) { return "<th>" + inline(c) + "</th>"; }).join("") + "</tr></thead><tbody>";
        rows.forEach(function (r) {
          t += "<tr>" + head.map(function (_, k) { return "<td>" + inline(r[k] || "") + "</td>"; }).join("") + "</tr>";
        });
        out.push(t + "</tbody></table></div>"); continue;
      }
      if ((m = LIST.exec(l))) {
        var items = [];
        while (i < lines.length) {
          var lm = LIST.exec(lines[i]);
          if (lm) {
            items.push({ indent: lm[1].replace(/\t/g, "    ").length, ordered: /\d/.test(lm[2]), num: lm[3] ? +lm[3] : 1, text: inline(lm[4]) });
            i++;
          } else if (!lines[i].trim()) {
            var k = i + 1;
            while (k < lines.length && !lines[k].trim()) k++;
            if (k < lines.length && LIST.test(lines[k]) && items.length) i = k; else break;
          } else if (/^\s{2,}\S/.test(lines[i]) && !TOKEN.test(lines[i].trim()) && items.length) {
            items[items.length - 1].text += "<br>" + inline(lines[i].trim()); i++;
          } else break;
        }
        out.push(buildList(items)); continue;
      }
      var para = [];
      while (i < lines.length && lines[i].trim() && (para.length === 0 || !isBlockStart(i))) { para.push(inline(lines[i])); i++; }
      out.push("<p>" + para.join("<br>") + "</p>");
    }
    return out.join("");
  }

  var api = { render: render, inline: inline, esc: esc, texToText: texToText };
  root.MD = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
