/* Animations for Lecture 17 (Multimodal Models). See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;

  // ---------- 1. patchtokens: ViT image -> patches -> vectors -> tokens ----------
  ANIMS.patchtokens = {
    title: "ViT patchifying: cutting an image into a token sequence",
    note: "Worked on a 336×336 RGB image (338,688 values), as in CLIP ViT-L/14@336px, with transformer width d = 1,024. The grid shows a schematic slice; the counts below compute the full 336×336 image at the chosen patch size P.",
    controls: [{ key: "P", label: "Patch size P", values: [28, 14], init: 14, fmt: p => `${p}×${p}` }],
    size: narrow => narrow ? [340, 404] : [680, 304],
    steps({ P }, narrow) {
      const side = 336 / P, N = side * side, patchDim = 3 * P * P, d = 1024;
      const attn = N * N, projTotal = N * d;
      const g = P === 14 ? 4 : 2; // schematic grid: 4x4 for P=14, 2x2 for P=28
      const fmt = n => n.toLocaleString("en-US");
      const COLORS = ["c1", "c2", "c3", "c4"];

      const say = [
        "A 336×336 RGB image holds 112,896 pixels (338,688 numbers). Feeding pixels directly into self-attention would require 12.7 billion pairs, and one pixel carries almost no meaning.",
        `Slice the image into non-overlapping ${P}×${P} patches: ${side}×${side} = ${N} patches. ` +
          (P === 14 ? "Halving P from 28 to 14 multiplies the patch count by 4×." : "Try P = 14 to see how halving the patch size multiplies tokens by 4×."),
        `Flatten each ${P}×${P}×3 patch into a vector of ${fmt(patchDim)} numbers. Every patch becomes one slot in a 1D sequence of length ${N}.`,
        `Multiply every patch vector by one learned matrix E (${d}×${fmt(patchDim)}) and add a position embedding. Total numbers: ${N}×${d} = ${fmt(projTotal)} (more than the 338,688 raw values, so nothing has to be lost).`,
        `All ${N} tokens enter a bidirectional transformer (no causal mask): every patch attends to every other, giving ${N}² = ${fmt(attn)} attention pairs` +
          (P === 14 ? " (16× more than P = 28's 20,736)." : " (16× fewer than P = 14's 331,776)."),
      ];

      // Layout constants
      const W = narrow ? 340 : 680;
      const imgS = narrow ? 104 : 132;
      const imgX = narrow ? 22 : 24;
      const imgY = narrow ? 48 : 66;
      const cell = imgS / g;

      // Sequence slots (4 colored patches + ellipsis + last patch)
      const seqN = 4;
      const tokW = narrow ? 48 : 62;
      const tokH = narrow ? 42 : 46;
      const tokGap = narrow ? 6 : 10;
      const seqX = narrow ? 16 : 216;
      const seqY = narrow ? 196 : 108;
      const lastX = seqX + seqN * (tokW + tokGap) + (narrow ? 28 : 34);

      const sumY = narrow ? 358 : 264;

      return say.map((caption, t) => {
        const items = [];
        const stage = ["1. Raw image", "2. Slice into patches", "3. Flatten to vectors", "4. Linear project + pos", "5. Bidirectional ViT"][t];
        items.push(text("stage", W / 2, 16, stage, { cls: "strong", size: 14 }));

        // Left: image or patch grid
        if (t === 0) {
          items.push(box("img", imgX, imgY, imgS, imgS, "plain", "336×336\nRGB", { sub: "112,896 px", size: 13 }));
        } else {
          items.push(text("glbl", imgX + imgS / 2, imgY - 12, `${side}×${side} = ${N} patches`, { size: 11.5 }));
          for (let r = 0; r < g; r++) {
            for (let c = 0; c < g; c++) {
              const idx = r * g + c;
              const isHead = idx < 4;
              const isLast = idx === g * g - 1;
              const cls = isHead ? COLORS[idx] : isLast ? "c4" : "off";
              const lbl = isHead ? `p${idx}` : isLast ? (narrow ? `${N - 1}` : `p${N - 1}`) : "";
              items.push(box(`g${idx}`, imgX + c * cell + 1, imgY + r * cell + 1, cell - 2, cell - 2, cls, lbl, { size: 11 }));
            }
          }
        }

        // Right/middle stats on narrow step 0 & 1
        if (t === 0) {
          const rx = narrow ? 148 : 216, ry = narrow ? 62 : 96, rw = narrow ? 176 : 420, rh = narrow ? 78 : 74;
          items.push(box("rawinfo", rx, ry, rw, rh, "ghost",
            narrow ? "338,688 values\n12.7B pixel pairs" : "336 × 336 × 3 = 338,688 numbers",
            { sub: narrow ? "too long for attention" : "112,896² ≈ 12.7 billion pixel attention pairs", size: narrow ? 12 : 13 }));
        }
        if (t === 1) {
          const rx = narrow ? 148 : 216, ry = narrow ? 62 : 96, rw = narrow ? 176 : 420, rh = narrow ? 78 : 74;
          items.push(box("cutinfo", rx, ry, rw, rh, "c1",
            narrow ? `${P}×${P}×3 patch\n= ${fmt(patchDim)} floats` : `Each ${P}×${P}×3 patch = ${fmt(patchDim)} floats`,
            { sub: `${side} × ${side} = ${N} patches total`, size: narrow ? 12 : 13 }));
        }

        // Steps 2, 3, 4: sequence of tokens gliding out of patches
        if (t >= 2) {
          const headLbl = t === 2 ? `Flattened vectors (dim ${fmt(patchDim)})`
            : t === 3 ? `Projected tokens z_i = E·x_i + pos_i (dim ${d})`
            : `All ${N} tokens attend bidirectionally`;
          items.push(text("shdr", narrow ? W / 2 : seqX + 216, seqY - 18, headLbl, { cls: "strong", size: 12 }));

          if (!narrow) {
            items.push(line("arr", imgX + imgS + 8, imgY + imgS / 2, seqX - 10, seqY + tokH / 2, { head: "end" }));
          } else {
            items.push(line("arr", imgX + imgS / 2, imgY + imgS + 6, imgX + imgS / 2, seqY - 30, { head: "end" }));
            // Show projection formula pill beside grid on narrow
            items.push(box("npill", 146, imgY + 14, 178, 72, t === 4 ? "c2" : "plain",
              t === 2 ? `x_i ∈ R^${fmt(patchDim)}` : t === 3 ? `E: ${d} × ${fmt(patchDim)}` : `${N}² = ${fmt(attn)}`,
              { sub: t === 2 ? "raw patch floats" : t === 3 ? `→ ${fmt(projTotal)} total` : "attention pairs", size: 12 }));
          }

          for (let i = 0; i < seqN; i++) {
            const tx = seqX + i * (tokW + tokGap);
            const cls = (t === 4 ? "solid " : "") + COLORS[i];
            const txt = t === 2 ? `x${i}` : `z${i}`;
            const sub = t === 2 ? String(patchDim) : t === 3 ? `+pos${i}` : String(d);
            items.push(box(`tok${i}`, tx, seqY, tokW, tokH, cls, txt, { sub, size: 12, from: `g${i}` }));
          }

          items.push(text("dots", seqX + seqN * (tokW + tokGap) + (narrow ? 11 : 13), seqY + tokH / 2, "…", { cls: "strong", size: 15 }));
          items.push(box("tokL", lastX, seqY, tokW, tokH, (t === 4 ? "solid " : "") + "c4",
            t === 2 ? `x${N - 1}` : `z${N - 1}`,
            { sub: t === 2 ? String(patchDim) : t === 3 ? `+pos` : String(d), size: 11.5, from: `g${g * g - 1}` }));

          if (t === 3 && !narrow) {
            items.push(box("projbar", seqX, seqY + tokH + 18, 434, 34, "plain",
              `E (${d}×${fmt(patchDim)}) → ${N}×${d} = ${fmt(projTotal)} numbers > 338,688 raw RGB`, { size: 12 }));
          }

          if (t === 4) {
            // Bidirectional arcs over tokens + transformer encoder box below
            const arcY = seqY + tokH + 6;
            const vitY = seqY + tokH + (narrow ? 34 : 38);
            const vitW = narrow ? 308 : 434;
            const vitX = seqX;
            items.push(box("vit", vitX, vitY, vitW, 40, "c2", "Transformer Encoder (bidirectional)", { sub: `no causal mask · ${N}² = ${fmt(attn)} pairs`, size: 12 }));
            for (let i = 0; i < seqN; i++) {
              const cx = seqX + i * (tokW + tokGap) + tokW / 2;
              items.push(line(`a${i}`, cx, arcY, cx, vitY - 2, { head: "both", cls: COLORS[i] }));
            }
            items.push(line("aL", lastX + tokW / 2, arcY, lastX + tokW / 2, vitY - 2, { head: "both", cls: "c4" }));
          }
        }

        // Bottom summary bar
        const summary = t === 0 ? "336×336×3 = 338,688 values"
          : t === 1 ? `P = ${P}: ${side}×${side} = ${N} patches (${fmt(patchDim)} floats each)`
          : t === 2 ? `Sequence length N = ${N} (vs 112,896 pixels)`
          : t === 3 ? `${N} tokens × ${d} dims = ${fmt(projTotal)} floats`
          : `P = ${P} → ${N} tokens, ${fmt(attn)} attention pairs`;
        items.push(box("sum", narrow ? 16 : 24, sumY, narrow ? 308 : 632, 30, t === 4 ? "c1" : "off", summary, { size: narrow ? 12 : 12.5 }));
        return { say: caption, items };
      });
    },
  };

  // ---------- 2. contrast: CLIP softmax vs SigLIP independent sigmoid ----------
  ANIMS.contrast = {
    title: "CLIP vs. SigLIP: coupled softmaxes against independent pairs",
    note: "Four image-caption pairs (N = 4) split across two devices (2 pairs each). Real runs use N = 32,768. In SigLIP, rotating caption blocks lets each device score the remaining negatives without ever holding the full N×N matrix.",
    controls: [{ key: "mode", label: "Loss", values: ["clip", "siglip"], init: "siglip", fmt: m => m === "clip" ? "CLIP (softmax)" : "SigLIP (sigmoid)" }],
    size: narrow => narrow ? [340, 446] : [680, 326],
    steps({ mode }, narrow) {
      const isSig = mode === "siglip";
      const W = narrow ? 340 : 680;
      const say = isSig ? [
        "Encode 4 images and 4 captions, normalize to unit length, and form cosine similarities S_ij. Diagonal cells (green) are true pairs; off-diagonal cells are negatives.",
        "SigLIP turns every cell into its own binary yes/no question: z_ij = +1 on the diagonal, −1 elsewhere. There is no row or column softmax, so all 16 cells are scored independently.",
        "With N = 32,768, negatives outnumber positives 32,767 to 1. A starting bias of b = −10 says 'no' to everything, which cuts the starting loss per image from 22,713 (b = 0) to 11.5.",
        "Split across 2 devices (2 pairs each). In pass 1, Device 0 scores its local 2×2 block (I1–2 × T1–2) and Device 1 scores its own (I3–4 × T3–4). Neither needs the other's data yet.",
        "In pass 2, caption blocks swap between devices so each scores its off-diagonal 2×2 block and adds it to the sum. No device ever holds the full N×N matrix.",
      ] : [
        "Encode 4 images and 4 captions, normalize to unit length, and form cosine similarities S_ij / τ. Diagonal cells (green) are true pairs; off-diagonal cells are negatives.",
        "CLIP runs a 4-way softmax across every row (image picks its caption) and every column (caption picks its image): 2N = 8 coupled classification tasks.",
        "Every probability depends on all N entries in its row or column. Changing N changes the task itself: guessing costs ln 4 = 1.4 nats here and ln 32,768 = 10.4 nats in CLIP. Small batches make it too easy.",
        "Split across 2 devices (2 pairs each). Because row and column softmaxes need all 4 captions and all 4 images before any loss exists, devices must first gather the embeddings from each other.",
        "Each device then computes full rows and columns to normalize its softmaxes. It has to hold every embedding in the batch, so a larger batch costs memory and communication on every device.",
      ];

      // 4x4 matrix geometry
      const cs = narrow ? 38 : 42;
      const gap = 4;
      const matW = 4 * cs + 3 * gap;
      const mx = narrow ? Math.round((W - matW) / 2) + 14 : 56;
      const my = narrow ? 56 : 64;
      const cx = j => mx + j * (cs + gap);
      const cy = i => my + i * (cs + gap);

      // Right/bottom explanation panel
      const px = narrow ? 16 : mx + matW + 34;
      const py = narrow ? my + matW + 24 : 58;
      const pw = narrow ? 308 : W - px - 20;

      // Sample cosine similarities (high on diagonal)
      const S = [
        ["0.82", "0.11", "0.05", "0.09"],
        ["0.14", "0.79", "0.08", "0.04"],
        ["0.06", "0.12", "0.85", "0.10"],
        ["0.07", "0.03", "0.13", "0.81"],
      ];

      return say.map((caption, t) => {
        const items = [];
        const stage = t === 0 ? "1. N×N similarity matrix"
          : t === 1 ? (isSig ? "2. Independent pairwise sigmoids" : "2. Coupled row & column softmaxes")
          : t === 2 ? (isSig ? "3. Bias b = −10 tames the negatives" : "3. Loss changes with batch size N")
          : t === 3 ? (isSig ? "4. Split across 2 devices: pass 1 (local)" : "4. Split across 2 devices: needs all-gather")
          : (isSig ? "5. Pass 2: rotate captions, sum blocks" : "5. Every softmax spans the whole batch");
        items.push(text("stage", W / 2, 16, stage, { cls: "strong", size: 14 }));

        // Row & col headers
        for (let i = 0; i < 4; i++) {
          const rCls = t >= 3 ? (i < 2 ? "strong c1" : "strong c2") : "strong";
          items.push(text(`r${i}`, mx - 16, cy(i) + cs / 2, `I${i + 1}`, { cls: rCls, size: 12 }));
          const cCls = t >= 3 ? (i < 2 ? "strong c1" : "strong c2") : "strong";
          items.push(text(`c${i}`, cx(i) + cs / 2, my - 14, `T${i + 1}`, { cls: cCls, size: 12 }));
        }

        // Matrix cells
        for (let i = 0; i < 4; i++) {
          for (let j = 0; j < 4; j++) {
            const diag = i === j;
            let cls = diag ? "c4" : "plain";
            let lbl = S[i][j];
            if (t === 1) {
              if (isSig) {
                cls = diag ? "solid c4" : "c3";
                lbl = diag ? "+1" : "−1";
              } else {
                if (i === 0 && j === 0) cls = "solid c4";
                else if (i === 0) cls = "c1";
                else if (j === 0) cls = "c2";
                else cls = "off";
              }
            } else if (t === 2) {
              if (isSig) {
                cls = diag ? "solid c4" : "off";
                lbl = diag ? "+1" : "−1";
              } else {
                const inSmall = i < 2 && j < 2;
                cls = inSmall ? (diag ? "solid c4" : "c1") : "ghost";
                lbl = inSmall ? S[i][j] : "";
              }
            } else if (t === 3) {
              if (isSig) {
                const d0 = i < 2 && j < 2, d1 = i >= 2 && j >= 2;
                cls = d0 ? (diag ? "solid c1" : "c1") : d1 ? (diag ? "solid c2" : "c2") : "ghost";
                lbl = (d0 || d1) ? (diag ? "+1" : "−1") : "";
              } else {
                cls = diag ? "c4" : "c1";
              }
            } else if (t === 4) {
              if (isSig) {
                const off0 = i < 2 && j >= 2, off1 = i >= 2 && j < 2;
                cls = off0 ? "solid c1" : off1 ? "solid c2" : (diag ? "c4" : "off");
                lbl = (off0 || off1) ? "−1" : (diag ? "✓" : "✓");
              } else {
                cls = diag ? "solid c4" : "c1";
              }
            }
            items.push(box(`m${i}.${j}`, cx(j), cy(i), cs, cs, cls, lbl, { size: 11.5, r: 3 }));
          }
        }

        // Right/bottom detail panel
        if (t === 0) {
          items.push(box("p0", px, py + 12, pw, 88, "plain",
            isSig ? "S_ij = v_iᵀ t_j\n4 matches, 12 negatives" : "S_ij = v_iᵀ t_j / τ\n4 matches, 12 negatives",
            { sub: "diagonal = true image-caption pairs", size: 12.5 }));
        } else if (t === 1) {
          if (isSig) {
            items.push(box("p1", px, py + 8, pw, 54, "c3", "16 independent binary losses", { sub: "−log σ(z_ij · (a·S_ij + b)) per cell", size: 12 }));
            items.push(box("p2", px, py + 74, pw, 48, "c4", "No row or column sum", { sub: "each cell needs only one image & one caption", size: 12 }));
          } else {
            items.push(box("p1", px, py + 8, pw, 50, "c1", "4 row softmaxes (image → caption)", { sub: "row 1 sums over T1, T2, T3, T4", size: 12 }));
            items.push(box("p2", px, py + 70, pw, 50, "c2", "4 col softmaxes (caption → image)", { sub: "col 1 sums over I1, I2, I3, I4", size: 12 }));
          }
        } else if (t === 2) {
          if (isSig) {
            items.push(text("ph", px + pw / 2, py + 6, "Init loss per image at N = 32,768", { cls: "strong", size: 12.5 }));
            items.push(box("b0", px, py + 22, pw, 44, "off", "b = 0:  0.69 + 22,712 = 22,713", { sub: "99.997% of gradient is saying 'no'", size: 11.5 }));
            items.push(box("b10", px, py + 76, pw, 46, "c4", "b = −10:  10.0 + 1.5 = 11.5", { sub: "starts at 'no', so matches drive the first steps", size: 11.5 }));
          } else {
            items.push(text("ph", px + pw / 2, py + 6, "Batch size changes the task", { cls: "strong", size: 12.5 }));
            items.push(box("n2", px, py + 22, pw, 44, "c1", "Small batch (N = 2): 1 negative", { sub: "random guess = ln 2 = 0.69 nats (too easy)", size: 11.5 }));
            items.push(box("n32k", px, py + 76, pw, 46, "c4", "CLIP (N = 32,768): 32,767 negatives", { sub: "random guess = ln 32,768 = 10.4 nats", size: 11.5 }));
          }
        } else if (t >= 3) {
          // Device boxes showing caption blocks moving!
          const dw = narrow ? 144 : Math.floor((pw - 18) / 2);
          const d0x = px, d1x = px + dw + (narrow ? 20 : 18);
          const dy = py + 16;
          items.push(box("dev0", d0x, dy, dw, 96, "ghost", "", { r: 4 }));
          items.push(box("dev1", d1x, dy, dw, 96, "ghost", "", { r: 4 }));
          items.push(text("dl0", d0x + dw / 2, dy - 8, "Device 0 (I1, I2)", { cls: "strong c1", size: 11.5 }));
          items.push(text("dl1", d1x + dw / 2, dy - 8, "Device 1 (I3, I4)", { cls: "strong c2", size: 11.5 }));

          if (isSig) {
            // Local images stay; caption blocks T1-2 and T3-4 glide between devices in step 4!
            const t12x = t === 3 ? d0x + 10 : d1x + 10;
            const t34x = t === 3 ? d1x + 10 : d0x + 10;
            items.push(box("blkA", t12x, dy + 14, dw - 20, 34, "solid c1", "T1, T2", { size: 12 }));
            items.push(box("blkB", t34x, dy + 14, dw - 20, 34, "solid c2", "T3, T4", { size: 12 }));
            items.push(box("sum0", d0x + 10, dy + 56, dw - 20, 30, "c1", t === 3 ? "diag 2×2" : "+ off-diag 2×2", { size: 11.5 }));
            items.push(box("sum1", d1x + 10, dy + 56, dw - 20, 30, "c2", t === 3 ? "diag 2×2" : "+ off-diag 2×2", { size: 11.5 }));
            if (t === 4) {
              items.push(line("swap", d0x + dw - 4, dy + 31, d1x + 4, dy + 31, { head: "both", cls: "c3", bend: -14 }));
            }
          } else {
            items.push(box("all0", d0x + 10, dy + 14, dw - 20, 34, "c1", t === 3 ? "gather T1..4" : "rows 1–2 (full)", { size: 11.5 }));
            items.push(box("all1", d1x + 10, dy + 14, dw - 20, 34, "c2", t === 3 ? "gather T1..4" : "rows 3–4 (full)", { size: 11.5 }));
            items.push(box("mem0", d0x + 10, dy + 56, dw - 20, 30, "off", t === 3 ? "wait for sync" : "full softmax", { size: 11.5 }));
            items.push(box("mem1", d1x + 10, dy + 56, dw - 20, 30, "off", t === 3 ? "wait for sync" : "full softmax", { size: 11.5 }));
            if (t === 3) {
              items.push(line("ag", d0x + dw - 4, dy + 31, d1x + 4, dy + 31, { head: "both", cls: "c1", dash: true }));
            }
          }
        }

        // Bottom summary bar
        const sumY = narrow ? 404 : 280;
        const summary = isSig
          ? (t < 3 ? "SigLIP: N² independent sigmoid losses (b = −10)"
            : (narrow ? "SigLIP: block ring · 32K enough, works <16K" : "SigLIP: block ring → 32K batch is enough, works below 16K"))
          : (t < 3 ? "CLIP: 2N coupled softmaxes over the full batch"
            : (narrow ? "CLIP: all-gather needed · trained at 32K" : "CLIP: all-gather required, works best with large batches (32K used)"));
        items.push(box("sum", narrow ? 16 : 24, sumY, narrow ? 308 : 632, 30, isSig ? "c4" : "c1", summary, { size: narrow ? 11.5 : 12.5 }));
        return { say: caption, items };
      });
    },
  };

  // ---------- 3. tiling: AnyRes crops + overview vs Native resolution + 2x2 merge ----------
  ANIMS.tiling = {
    title: "High-res images: AnyRes crops vs. native 2×2 patch merging",
    note: "Worked on a 768×768 image. AnyRes uses a fixed SigLIP SO400M/14 encoder (384×384 views, 27×27 = 729 tokens each). Native resolution uses Qwen3-VL (2D RoPE ViT, P = 16, 2×2 merge → 32×32 px per token); Qwen2-VL uses P = 14 (28×28 px per token).",
    controls: [{ key: "method", label: "Strategy", values: ["anyres", "native"], init: "anyres", fmt: m => m === "anyres" ? "AnyRes (tiles)" : "Native + 2×2 merge" }],
    size: narrow => narrow ? [340, 444] : [680, 326],
    steps({ method }, narrow) {
      const isAny = method === "anyres";
      const W = narrow ? 340 : 680;
      const say = isAny ? [
        "Start with a 768×768 image. Shrinking it to CLIP's 336×336 leaves 19% of the pixels, and small text turns into blur.",
        "AnyRes keeps the encoder fixed at 384×384 and cuts the 768×768 image into 2×2 = 4 crops at full resolution. This size fits exactly, so no pixel is lost.",
        "Crops alone lose global layout across tile edges, so AnyRes adds 1 downsized 384×384 overview of the full image: 5 views total.",
        "The SigLIP SO400M/14 encoder processes all 5 views independently. Each 384×384 view produces 27×27 = 729 patch tokens.",
        "Joining all views gives (1 + 4) × 729 = 3,645 tokens. The detail survives, at a steep cost in context. Beyond 9 crops, LLaVA-OneVision shrinks the grids to stay at 7,290.",
      ] : [
        "Start with the same 768×768 image. Instead of forcing fixed 384×384 tiles, Qwen2-VL and Qwen3-VL give the ViT 2D RoPE so it reads any resolution directly.",
        "Keep the 768×768 image whole. There are no crop borders and no second pass for an overview.",
        "With Qwen3-VL's P = 16 patches, the ViT slices 768×768 into a 48×48 grid of 2,304 patches (shown as a 4×4 zoom of adjacent patches).",
        "Before entering the LM, a small MLP merges every 2×2 group of 4 patches into 1 visual token covering 32×32 pixels: 2,304 ÷ 4 = 576 tokens.",
        "Add start and end markers: 576 + 2 = 578 tokens, 6.3× fewer than AnyRes's 3,645 for the same image. (At 224×224 with P = 14, Qwen2-VL takes 64 + 2 = 66 tokens.)",
      ];

      const TILES = ["c1", "c2", "c3", "c4"];
      const ox = narrow ? 26 : 36;
      const oy = narrow ? 50 : 66;
      const imgS = narrow ? 116 : 144;
      const half = imgS / 2;

      // Right/bottom workspace
      const rx = narrow ? 16 : 244;
      const ry = narrow ? 204 : 62;
      const rw = narrow ? 308 : 410;

      const sumY = narrow ? 398 : 278;

      return say.map((caption, t) => {
        const items = [];
        const stage = t === 0 ? "1. Input: 768×768 image"
          : isAny
            ? ["", "2. Cut into 2×2 crops (384×384)", "3. Add 1 downsized overview", "4. Encode 5 views (729 each)", "5. Concatenate: 3,645 tokens"][t]
            : ["", "2. Keep whole (2D RoPE ViT)", "3. Slice into 48×48 patches (P=16)", "4. Merge every 2×2 → 1 token", "5. Add markers: 578 tokens"][t];
        items.push(text("stage", W / 2, 16, stage, { cls: "strong", size: 14 }));

        if (isAny) {
          // Left: image splitting into 2x2 crops
          if (t === 0) {
            items.push(box("orig", ox, oy, imgS, imgS, "plain", "768×768", { sub: "589,824 px", size: 13 }));
            items.push(box("clipref", narrow ? 164 : rx, narrow ? oy + 18 : ry + 26, narrow ? 160 : rw, 74, "off",
              narrow ? "Fixed 336×336\nloses 81% px" : "Fixed 336×336 resize drops 81% of pixels",
              { sub: narrow ? "small text blurs" : "small print becomes unreadable", size: 12 }));
          } else {
            const sep = t >= 1 ? 6 : 0;
            for (let i = 0; i < 4; i++) {
              const r = Math.floor(i / 2), c = i % 2;
              const tw = half - sep / 2;
              const tx = ox + c * (tw + sep);
              const ty = oy + r * (tw + sep);
              items.push(box(`tile${i}`, tx, ty, tw, tw, TILES[i], `Crop ${i + 1}`, { sub: "384²", size: 11, from: t === 1 ? "orig" : undefined }));
            }
          }

          if (t === 1) {
            items.push(box("info1", narrow ? 164 : rx, narrow ? oy + 14 : ry + 28, narrow ? 160 : rw, 84, "c1",
              narrow ? "4 crops × 384²\nno pixels lost" : "2×2 grid of 384×384 crops",
              { sub: narrow ? "matches SigLIP" : "each tile matches SigLIP's fixed input size", size: 12 }));
          }

          if (t >= 2) {
            // Overview tile
            const ovS = narrow ? 62 : 76;
            const ovX = narrow ? 204 : rx + 8;
            const ovY = narrow ? oy + 26 : ry + 34;
            items.push(box("ov", ovX, ovY, ovS, ovS, "plain", "Overview", { sub: "384²", size: 11, from: "tile0" }));
            if (t === 2) {
              if (!narrow) {
                items.push(box("info2", ovX + ovS + 20, ovY, rw - ovS - 32, ovS, "c4",
                  "1 overview + 4 crops = 5 views", { sub: "overview links objects split across tiles", size: 12 }));
              } else {
                items.push(box("info2", rx, ry + 16, rw, 54, "c4", "1 overview + 4 crops = 5 views", { sub: "keeps global layout across tile borders", size: 12 }));
              }
            }
          }

          if (t >= 3) {
            // 5 token strips (overview + 4 crops)
            const views = [
              { id: "vov", cls: "plain", lbl: "Overview", from: "ov" },
              { id: "v0", cls: "c1", lbl: "Crop 1", from: "tile0" },
              { id: "v1", cls: "c2", lbl: "Crop 2", from: "tile1" },
              { id: "v2", cls: "c3", lbl: "Crop 3", from: "tile2" },
              { id: "v3", cls: "c4", lbl: "Crop 4", from: "tile3" },
            ];
            if (t === 3) {
              const bx = narrow ? 16 : rx + 106;
              const bw = narrow ? 308 : rw - 110;
              const by0 = narrow ? ry : ry + 4;
              const bh = 28, bg = 5;
              views.forEach((v, i) => {
                items.push(box(v.id, bx, by0 + i * (bh + bg), bw, bh, v.cls, `${v.lbl}: 27×27 = 729 tokens`, { size: 11.5, from: v.from }));
              });
            } else {
              // Step 4: concatenated bar + comparison against Native 578
              const bx = narrow ? 16 : rx + 106;
              const bw = narrow ? 308 : rw - 110;
              const segW = Math.floor((bw - 8) / 5);
              const by = narrow ? ry + 10 : ry + 18;
              items.push(text("cttl", bx + bw / 2, by - 12, "AnyRes sequence: 5 × 729 = 3,645 tokens", { cls: "strong", size: 12 }));
              views.forEach((v, i) => {
                items.push(box(v.id, bx + i * (segW + 2), by, segW, 38, i === 0 ? "plain" : "solid " + v.cls, "729", { size: 11.5 }));
              });
              // Comparison bar
              const cy2 = by + 68;
              items.push(text("cmplbl", bx, cy2 - 12, "Native + 2×2 merge, same 768×768 image:", { a: "start", size: 11.5 }));
              const natW = Math.max(48, Math.round(bw * 578 / 3645));
              items.push(box("natcmp", bx, cy2, natW, 30, "c4", "578", { size: 11.5 }));
              items.push(text("cmptxt", bx + natW + 10, cy2 + 15, "578 tokens (6.3× shorter)", { a: "start", cls: "strong c4", size: 12 }));
            }
          }
        } else {
          // Native resolution + 2x2 merge
          if (t <= 1) {
            items.push(box("orig", ox, oy, imgS, imgS, t === 1 ? "c4" : "plain", "768×768",
              { sub: t === 0 ? "589,824 px" : "whole image", size: 13 }));
            items.push(box("ninfo", narrow ? 164 : rx, narrow ? oy + 14 : ry + 26, narrow ? 160 : rw, 84, t === 1 ? "c4" : "off",
              t === 0
                ? (narrow ? "2D RoPE ViT\nany H × W" : "2D RoPE lets the ViT read any resolution")
                : (narrow ? "No crops,\nno overview" : "No tile splits or duplicate overview"),
              { sub: t === 0 ? "no fixed 384×384 box" : "aspect ratio stays intact", size: 12 }));
          } else {
            // Left: 4x4 patch zoom (4 color-coded 2x2 blocks)
            const cell = imgS / 4;
            items.push(text("zlbl", ox + imgS / 2, oy - 12, "4×4 patch zoom (of 48×48)", { size: 11.5 }));
            for (let r = 0; r < 4; r++) {
              for (let c = 0; c < 4; c++) {
                const blk = Math.floor(r / 2) * 2 + Math.floor(c / 2);
                items.push(box(`p${r}.${c}`, ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2,
                  TILES[blk], `${r * 4 + c}`, { size: 11, r: 2, from: t === 2 ? "orig" : undefined }));
              }
            }

            if (t === 2) {
              items.push(box("pinfo", narrow ? 164 : rx, narrow ? oy + 14 : ry + 24, narrow ? 160 : rw, 88, "c2",
                narrow ? "P = 16:\n48×48 = 2,304" : "P = 16 → 48×48 = 2,304 patch tokens",
                { sub: narrow ? "inside ViT" : "color groups show each 2×2 neighbor block", size: 12 }));
            }

            if (t >= 3) {
              // Merged 2x2 tokens gliding from the 4 colored quadrants!
              const ms = narrow ? 48 : 56;
              const mgx = narrow ? 196 : rx + 20;
              const mgy = narrow ? oy + 8 : ry + 22;
              if (!narrow) {
                items.push(line("marr", ox + imgS + 10, oy + imgS / 2, mgx - 10, mgy + ms, { head: "end" }));
              } else {
                items.push(line("marr", ox + imgS + 6, oy + imgS / 2, mgx - 8, mgy + ms, { head: "end" }));
              }
              items.push(text("mlbl", mgx + ms + 3, mgy - 12, "2×2 MLP merge (÷4)", { cls: "strong", size: 11.5 }));
              for (let b = 0; b < 4; b++) {
                const br = Math.floor(b / 2), bc = b % 2;
                items.push(box(`m${b}`, mgx + bc * (ms + 6), mgy + br * (ms + 6), ms, ms,
                  "solid " + TILES[b], `T${b}`, { sub: "32² px", size: 11.5, from: `p${br * 2}.${bc * 2}` }));
              }
              if (t === 3 && !narrow) {
                items.push(box("mstat", mgx + 2 * ms + 24, mgy + 16, rw - 2 * ms - 50, 82, "c4",
                  "2,304 ÷ 4 = 576 tokens", { sub: "each token = 2×2 patches = 32×32 px", size: 12.5 }));
              } else if (t === 3 && narrow) {
                items.push(box("mstat", rx, ry + 24, rw, 54, "c4", "2,304 ÷ 4 = 576 visual tokens", { sub: "1 token = 2×2 patches = 32×32 pixels", size: 12 }));
              }
            }

            if (t === 4) {
              // Sequence with <start> + 576 + <end> = 578 vs AnyRes 3,645
              const bx = narrow ? 16 : rx + 156;
              const bw = narrow ? 308 : rw - 160;
              const by = narrow ? ry + 14 : ry + 14;
              items.push(text("fttl", bx + bw / 2, by - 12, "Final LM sequence: 576 + 2 = 578 tokens", { cls: "strong", size: 12 }));
              const mw = 48;
              items.push(box("ms", bx, by, mw, 34, "plain", "<vis>", { size: 11 }));
              items.push(box("mb", bx + mw + 4, by, bw - 2 * mw - 8, 34, "solid c4", "576 merged tokens", { size: 12 }));
              items.push(box("me", bx + bw - mw, by, mw, 34, "plain", "</vis>", { size: 11 }));

              const cy2 = by + 62;
              items.push(text("acmp", bx, cy2 - 12, "Compare on 768×768:", { a: "start", size: 11.5 }));
              items.push(box("barA", bx, cy2, bw, 22, "c1", "AnyRes: 3,645 tokens", { size: 11.5 }));
              const natW = Math.max(82, Math.round(bw * 578 / 3645));
              items.push(box("barN", bx, cy2 + 28, natW, 22, "solid c4", "578", { size: 11.5 }));
              items.push(text("barNt", bx + natW + 8, cy2 + 39, "Native: 6.3× fewer", { a: "start", cls: "strong c4", size: 11.5 }));
            }
          }
        }

        const summary = isAny
          ? (narrow ? "AnyRes: 729 × (1 + 4) = 3,645 tokens" : "AnyRes: N = 729 × (1 + crops) = 3,645 for 2×2 crops")
          : (narrow ? "Native: (768 / 32)² + 2 = 578 tokens" : "Native: N = (H / 32)(W / 32) + 2 = 578 for 768×768");
        items.push(box("sum", narrow ? 16 : 24, sumY, narrow ? 308 : 632, 30, isAny ? "c1" : "c4", summary, { size: narrow ? 11.5 : 12.5 }));
        return { say: caption, items };
      });
    },
  };

  // ---------- 4. mrope: 3D position IDs (T, H, W) + blocked vs interleaved bands ----------
  ANIMS.mrope = {
    title: "M-RoPE: 3D positions for images, and interleaved frequency bands",
    note: "Prompt of two words, a 2×3 merged image grid, and the next word. The bands show 12 of the 64 RoPE pairs of a 128-dim head. Qwen2-VL (θ = 10⁶) assigns 16 time, 24 height and 24 width pairs in blocks. Qwen3-VL (θ = 5×10⁶) interleaves 24, 20 and 20; its four slowest pairs all go to time.",
    controls: [{ key: "layout", label: "RoPE pairs", values: ["blocked", "interleaved"], init: "interleaved", fmt: v => v === "blocked" ? "Qwen2-VL (blocked)" : "Qwen3-VL (interleaved)" }],
    size: narrow => narrow ? [340, 386] : [680, 326],
    steps({ layout }, narrow) {
      const isInter = layout === "interleaved";
      const W = narrow ? 340 : 680;
      const say = [
        "Every token gets a 3D position triple (t, h, w). For text tokens all three equal the 1D index, (0,0,0) and (1,1,1), which is exactly standard 1D RoPE.",
        "A 2×3 merged image grid arrives at index 2 (single frame: t = 2). Rows get h = 2, 3 and columns get w = 2, 3, 4. Vertical neighbors differ by Δh = 1 instead of jumping a whole row.",
        "The next word starts at max(id) + 1 = 5, getting (5,5,5) instead of 8. On a 32×32 image, M-RoPE consumes only 32 position IDs instead of 1,024, which helps on inputs longer than those seen in training.",
        isInter
          ? "Each head has 64 RoPE pairs rotating at θ^(−k/64) from fast (left) to slow (right). Qwen3-VL deals them out like cards, t, h, w, t, h, w, so every axis spans nearly the full range."
          : "Each head has 64 RoPE pairs rotating at θ^(−k/64) from fast (left) to slow (right). Qwen2-VL assigns them in three contiguous blocks: 16 time, 24 height, 24 width.",
        isInter
          ? "Interleaving gives time, height and width both fast pairs (λ of 6 to 10 positions, for close neighbors) and slow pairs (λ of 7 to 25 million, for long range)."
          : "Blocked bands starve two axes: time wraps after 160 steps (no slow pairs), while width's fastest pair turns only 0.0002 rad/step (λ ≥ 35,000), making a 40-column image nearly flat.",
      ];

      // Sequence layout (steps 0..2)
      const topY = narrow ? 50 : 62;
      const tw = narrow ? 56 : 74;
      const th = narrow ? 46 : 52;
      const gw = narrow ? 58 : 74;
      const gh = narrow ? 38 : 44;

      const sumY = narrow ? 344 : 280;

      // 12 representative RoPE pairs for steps 3..4
      const BLOCKED = ["T", "T", "T", "H", "H", "H", "H", "W", "W", "W", "W", "W"];
      const INTER = ["T", "H", "W", "T", "H", "W", "T", "H", "W", "T", "H", "W"];
      const AXIS_CLS = { T: "solid c1", H: "solid c2", W: "solid c3" };

      return say.map((caption, t) => {
        const items = [];
        const stage = [
          "1. Text tokens: t = h = w (1D RoPE)",
          "2. 2×3 image grid: 2D spatial IDs",
          "3. Next word resumes at max + 1",
          isInter ? "4. Interleaved RoPE pairs (Qwen3-VL)" : "4. Blocked RoPE pairs (Qwen2-VL)",
          isInter ? "5. Every axis gets fast & slow bands" : "5. Blocked bands distort T and W",
        ][t];
        items.push(text("stage", W / 2, 16, stage, { cls: "strong", size: 14 }));

        if (t <= 2) {
          // Draw prompt text tokens
          const x0 = narrow ? 16 : 24;
          items.push(box("txt0", x0, topY + (narrow ? 0 : 22), tw, th, "plain", "See", { sub: "(0,0,0)", size: 12 }));
          items.push(box("txt1", x0 + tw + 8, topY + (narrow ? 0 : 22), tw, th, "plain", "this", { sub: "(1,1,1)", size: 12 }));
          items.push(text("tlbl", x0 + tw + 4, topY - 12 + (narrow ? 0 : 22), "Text (t=h=w)", { size: 11.5 }));

          if (t === 0) {
            const bx = narrow ? 16 : 210, by = narrow ? topY + th + 28 : topY + 18, bw = narrow ? 308 : 440;
            items.push(box("note0", bx, by, bw, 68, "c4",
              narrow ? "t = h = w → identical to 1D RoPE" : "When t = h = w, M-RoPE equals plain 1D RoPE",
              { sub: "a pretrained language model keeps working unchanged", size: 12 }));
          }

          if (t >= 1) {
            // 2x3 image grid
            const ggap = 6;
            const gridW = 3 * gw + 2 * ggap;
            const gx = narrow ? Math.round((W - gridW) / 2) : 214;
            const gy = narrow ? topY + th + 34 : topY + 2;
            items.push(text("glbl", gx + gridW / 2, gy - 12,
              narrow ? "2×3 image (t=2, h∈{2,3}, w∈{2..4})" : "2×3 image grid (t = 2, h ∈ {2,3}, w ∈ {2,3,4})",
              { cls: "strong c2", size: 11.5 }));
            for (let r = 0; r < 2; r++) {
              for (let c = 0; c < 3; c++) {
                const hId = 2 + r, wId = 2 + c;
                const isMax = r === 1 && c === 2;
                const isVpair = c === 0 && t === 1;
                const cls = t === 2 && isMax ? "solid c3" : isVpair ? "c2" : "c4";
                items.push(box(`im${r}.${c}`, gx + c * (gw + ggap), gy + r * (gh + ggap), gw, gh, cls,
                  `(2,${hId},${wId})`, { sub: `r${r} c${c}`, size: 11 }));
              }
            }
            if (t === 1) {
              // Highlight vertical neighbor delta h = 1
              const lx = gx + gw / 2;
              items.push(line("dh", lx, gy + gh + 1, lx, gy + gh + ggap - 1, { cls: "c2", wide: true }));
              const bx = narrow ? 16 : 476, by = narrow ? gy + 2 * gh + 28 : gy + 8, bw = narrow ? 308 : 180;
              items.push(box("dnote", bx, by, bw, 70, "c2",
                narrow ? "Vertical neighbors: Δh = 1 (not 3)" : "Vertical Δh = 1",
                { sub: narrow ? "horizontal neighbors: Δw = 1" : "1D flatten jumps a full row", size: 11.5 }));
            }
          }

          if (t === 2) {
            // Next text token ("cat")
            const nx = narrow ? 228 : 492;
            const ny = narrow ? topY : topY + 22;
            items.push(box("txt2", nx, ny, narrow ? 96 : 86, th, "solid c1", "cat", { sub: "(5,5,5)", size: 12, from: "im1.2" }));
            items.push(text("nlbl", nx + (narrow ? 48 : 43), ny - 12, "max(4) + 1", { cls: "strong c1", size: 11.5 }));

            const cx = narrow ? 16 : 214, cy = narrow ? topY + th + 34 + 2 * gh + 28 : topY + 2 * gh + 36;
            const cw = narrow ? 308 : 440;
            items.push(box("cmp", cx, cy, cw, 58, "plain",
              narrow ? "M-RoPE: +3 IDs (32×32 → +32)\n1D flat: +6 IDs (32×32 → +1,024)" : "2×3 image uses 3 IDs vs 6 in 1D  ·  32×32 image uses 32 vs 1,024",
              { sub: "saves position budget for long contexts", size: 11.5 }));
          }
        } else {
          // Steps 3 & 4: RoPE frequency bands (12 representative pairs from fast left to slow right)
          const seq = isInter ? INTER : BLOCKED;
          const lblW = narrow ? 0 : 82;
          const sx0 = narrow ? 14 : 34;
          const totalW = narrow ? 312 : 612;
          const pgap = narrow ? 2 : 5;
          const availW = totalW - lblW;
          const pw = Math.floor((availW - 11 * pgap) / 12);
          const barW = 12 * pw + 11 * pgap;
          const trX = narrow ? Math.round((W - barW) / 2) : sx0 + lblW;
          const by = narrow ? 62 : 70;
          const bh = 38;

          if (!narrow) {
            items.push(text("plbl", sx0, by + bh / 2, "64 pairs", { a: "start", cls: "strong", size: 12 }));
          }
          items.push(text("fl", trX, by - 14, "← Fast (pair 0, λ = 6.3)", { a: "start", size: 11.5 }));
          items.push(text("fr", trX + barW, by - 14, isInter ? "Slow (pair 63, λ = 25M) →" : "Slow (pair 63, λ = 5M) →", { a: "end", size: 11.5 }));

          seq.forEach((ax, k) => {
            items.push(box(`pair${k}`, trX + k * (pw + pgap), by, pw, bh, AXIS_CLS[ax], ax, { size: 12, r: 3 }));
          });

          // Axis coverage bars below (aligned pixel-for-pixel with the 12 pairs above!)
          const rows = [
            { k: "T", name: "Time (T)", cls: "c1", bRange: [0, 3], bTxt: "λ = 6.3 – 160 (wraps >160)", iTxt: "λ = 6.3 – 25M (local + long video)" },
            { k: "H", name: "Height (H)", cls: "c2", bRange: [3, 7], bTxt: "λ = 199 – 28K (no fast)", iTxt: "λ = 8.0 – 7.4M (local + global)" },
            { k: "W", name: "Width (W)", cls: "c3", bRange: [7, 12], bTxt: "λ = 35K – 5M (0.0002 rad/step)", iTxt: "λ = 10 – 9.4M (sharp columns)" },
          ];
          const ry0 = by + bh + (narrow ? 22 : 24);
          const rh = narrow ? 48 : 34;
          const rgap = narrow ? 10 : 10;

          rows.forEach((r, idx) => {
            const y = ry0 + idx * (rh + rgap);
            const x1 = isInter ? trX : trX + r.bRange[0] * (pw + pgap);
            const x2 = isInter ? trX + barW : trX + r.bRange[1] * (pw + pgap) - pgap;
            if (narrow) {
              items.push(text(`al${idx}`, trX, y + 8, r.name, { a: "start", cls: `strong ${r.cls}`, size: 12 }));
              const trackY = y + 18;
              items.push(box(`tr${idx}`, trX, trackY, barW, 24, "ghost", "", { r: 3 }));
              items.push(box(`sp${idx}`, x1, trackY, x2 - x1, 24, r.cls,
                t === 4 ? (isInter ? ["6 – 25M", "8 – 7.4M", "10 – 9.4M"][idx] : ["6–160", "199–28K", "35K–5M"][idx]) : r.k, { size: 11, r: 3 }));
              if (t === 4) {
                const noteTxt = isInter ? "fast + slow ✓" : ["wraps!", "no fast", "almost flat!"][idx];
                items.push(text(`an${idx}`, trX + barW, y + 8, noteTxt, { a: "end", cls: r.cls, size: 11.5 }));
              }
            } else {
              items.push(text(`al${idx}`, sx0, y + rh / 2, r.name, { a: "start", cls: `strong ${r.cls}`, size: 12 }));
              items.push(box(`tr${idx}`, trX, y, barW, rh, "ghost", "", { r: 3 }));
              items.push(box(`sp${idx}`, x1, y, x2 - x1, rh, r.cls,
                isInter ? (t === 4 ? r.iTxt : "spans fast → slow") : (t === 4 ? ["6.3–160", "199–28K", "35K–5M"][idx] : r.k),
                { size: 11.5, r: 3 }));
              if (!isInter && t === 4) {
                const warn = ["wraps past 160 steps", "no fast local pairs", "0.0002 rad/step → blind"][idx];
                const onRight = idx < 2;
                const wx = onRight ? x2 + 10 : x1 - 10;
                items.push(text(`aw${idx}`, wx, y + rh / 2, warn, { a: onRight ? "start" : "end", cls: `strong ${r.cls}`, size: 11.5 }));
              }
            }
          });
        }

        const summary = t <= 2
          ? (narrow ? "Text: (i,i,i) · Image: 2D grid · Next: max+1" : "M-RoPE: text uses (i,i,i); images use 2D grid; next word = max + 1")
          : (isInter
            ? (narrow ? "Qwen3-VL [T,H,W,…]: fast & slow for all axes" : "Qwen3-VL interleaved [T,H,W,…]: every axis gets fast & slow frequencies")
            : (narrow ? "Qwen2-VL [16T,24H,24W]: T wraps, W is flat" : "Qwen2-VL blocked [16 T, 24 H, 24 W]: T lacks slow, W lacks fast"));
        items.push(box("sum", narrow ? 16 : 24, sumY, narrow ? 308 : 632, 30, t >= 3 && !isInter ? "c1" : "c4", summary, { size: narrow ? 11.5 : 12.5 }));
        return { say: caption, items };
      });
    },
  };
})();
