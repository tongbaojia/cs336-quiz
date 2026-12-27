/* CS336 Companion — content block renderer.
   A lecture section has `blocks: []`, each block is an object with ONE shape:
     { h: "subheading" }
     { p: "html paragraph; inline <code>x</code> and \(tex\) allowed" }
     { list: ["item html", ...], ordered?: true }
     { callout: "html", kind: "key|insight|pitfall|connection|note", title?: "Label" }
     { code: "source", lang?: "python" }
     { math: "block tex (no $$)" }
     { table: { head: ["A","B"], rows: [["1","2"], ...] } }
     { quote: "html", cite?: "source" }
     { chart: "name" }   an interactive graph from charts.js, drawn by mountCharts()
     { anim: "name" }    a step-by-step animation from anims.js, drawn by mountAnims()
*/
(function () {
  "use strict";
  const esc = window.CS336.esc;

  const CALLOUT_LABEL = {
    key: "Key idea", insight: "Insight", pitfall: "Pitfall / gotcha",
    connection: "Connection", note: "Note",
  };
  const CALLOUT_LABEL_ZH = {
    key: "核心要点", insight: "洞见", pitfall: "常见误区", connection: "关联", note: "说明",
  };

  function renderBlock(b, labels) {
    if (b == null) return "";
    if (b.h != null) return `<h3 class="b-h">${b.h}</h3>`;
    if (b.p != null) return `<p class="b-p">${b.p}</p>`;
    if (b.list != null) {
      const tag = b.ordered ? "ol" : "ul";
      const cls = b.ordered ? "b-ol" : "b-ul";
      const items = b.list.map(x => `<li class="b-li">${x}</li>`).join("");
      return `<${tag} class="${cls}">${items}</${tag}>`;
    }
    if (b.callout != null) {
      const kind = b.kind || "key";
      const label = b.title || labels[kind] || labels.note;
      return `<div class="callout ${kind}"><div class="cl-title">${esc(label)}</div>${b.callout}</div>`;
    }
    if (b.code != null) {
      const lang = b.lang || "text";
      return `<div class="b-code"><div class="lang">${esc(lang)}</div><pre>${esc(b.code)}</pre></div>`;
    }
    if (b.math != null) {
      return `<div class="b-math">\\[${esc(b.math)}\\]</div>`;
    }
    if (b.table != null) {
      const head = (b.table.head || []).map(h => `<th>${h}</th>`).join("");
      const rows = (b.table.rows || []).map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("");
      return `<div class="b-table"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
    }
    if (b.chart != null) return `<figure class="b-chart" data-chart="${esc(b.chart)}"></figure>`;
    if (b.anim != null) return `<figure class="b-chart b-anim" data-anim="${esc(b.anim)}"></figure>`;
    if (b.quote != null) {
      const cite = b.cite ? `<span class="cite">— ${b.cite}</span>` : "";
      return `<blockquote class="b-quote">${b.quote}${cite}</blockquote>`;
    }
    return "";
  }

  function renderBlocks(blocks, zh) {
    const labels = zh ? CALLOUT_LABEL_ZH : CALLOUT_LABEL;
    return (blocks || []).map(b => renderBlock(b, labels)).join("");
  }

  // A row of choice buttons for a graph or an animation; pick(value) runs when one is chosen.
  let choices = 0;
  function choiceGroup(c, pick) {
    const group = document.createElement("fieldset"), legend = document.createElement("legend"), name = `choice-${++choices}`;
    group.className = "chart-choice";
    legend.textContent = c.label;
    group.append(legend);
    c.values.forEach(v => {
      const label = document.createElement("label"), input = document.createElement("input"), span = document.createElement("span");
      Object.assign(input, { type: "radio", name, checked: v === c.init });
      input.addEventListener("change", () => pick(v));
      span.textContent = c.fmt ? c.fmt(v) : v;
      label.append(input, span);
      group.append(label);
    });
    return group;
  }

  window.CS336.renderBlocks = renderBlocks;
  window.CS336.choiceGroup = choiceGroup;
})();
