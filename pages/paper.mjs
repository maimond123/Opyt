// pages/paper.mjs — a paper's PDF drawn into its card, so the page shows the real paper and its
// text can be commented on like any other source's.
//
// PDF.js (`pages/pdfjs/`, Mozilla, Apache-2.0) draws each page as a picture of the real page and
// lays the page's text over it, invisible but selectable. That text sits inside the card's
// `.body`, so `comments.js` finds, highlights and places comments on it exactly as it does on an
// abstract: nothing about a comment knows it is on a PDF. Every page's text is laid out at once,
// so a comment on page 14 finds its passage before anyone scrolls there; the pictures are drawn as
// they come near. If anything here fails, the card keeps the browser's own PDF frame it came with.
import * as pdfjs from "./pdf.min.mjs";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdf.worker.min.mjs", import.meta.url).href;
const RATIO = window.devicePixelRatio || 1;
const soon = new IntersectionObserver((seen) => {
  for (const e of seen) {
    if (!e.isIntersecting) continue;
    soon.unobserve(e.target);
    e.target.draw();
  }
}, { rootMargin: "1500px 0px" });

for (const box of document.querySelectorAll(".pdf-doc[data-src]")) show(box).catch(() => {});

async function show(box) {
  const doc = await pdfjs.getDocument({ url: box.dataset.src, isEvalSupported: false }).promise;
  const pages = [];
  for (let n = 1; n <= doc.numPages; n++) pages.push(await doc.getPage(n));
  let width = 0, timer;
  async function lay() {
    const w = box.clientWidth;
    if (!w || w === width) return;
    width = w;
    const drawn = pages.map((p) => sheet(p, w));
    await Promise.all(drawn.map((d) => d.text));
    const all = document.createElement("div");
    all.className = "pdf-pages";
    all.append(...drawn.map((d) => d.div));
    box.replaceChildren(all);
    box.classList.add("drawn");
    drawn.forEach((d) => soon.observe(d.div));
    // the source's text just changed: comments find their passages in it again
    document.dispatchEvent(new CustomEvent("opyt:text"));
  }
  await lay();
  new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(lay, 250); }).observe(box);
}

// One page at the card's width: its text now, its picture when `draw` is called.
function sheet(p, w) {
  const scale = w / p.getViewport({ scale: 1 }).width, viewport = p.getViewport({ scale });
  const div = document.createElement("div"), canvas = document.createElement("canvas");
  const layer = document.createElement("div");
  div.className = "pdf-page";
  div.style.cssText = `width:${viewport.width}px;height:${viewport.height}px;` +
    `--scale-factor:${scale};--total-scale-factor:${scale};--scale-round-x:1px;--scale-round-y:1px`;
  layer.className = "textLayer";
  div.append(canvas, layer);
  div.draw = () => {
    canvas.width = Math.floor(viewport.width * RATIO);
    canvas.height = Math.floor(viewport.height * RATIO);
    p.render({ canvas, canvasContext: canvas.getContext("2d"), viewport,
               transform: RATIO === 1 ? null : [RATIO, 0, 0, RATIO, 0, 0] });
  };
  const text = new pdfjs.TextLayer({ textContentSource: p.streamTextContent(), container: layer,
                                     viewport }).render();
  return { div, text };
}
