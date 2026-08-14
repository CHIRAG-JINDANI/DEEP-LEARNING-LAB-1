import json, base64

with open('/home/claude/mnist_bench/results.json') as f:
    R = json.load(f)

with open('/home/claude/mnist_bench/grid_b64.txt') as f:
    GRID_B64 = f.read()

COLORS = {"PyTorch": "#f5b656", "ONNX Runtime": "#4fd8e8", "TensorFlow": "#9c7bff"}
FW_ORDER = ["PyTorch", "ONNX Runtime", "TensorFlow"]

def svg_bar_chart(section, y_label, chart_id, width=900, height=320):
    means = {fw: R[section][fw]["mean_ms"] for fw in FW_ORDER}
    stds = {fw: R[section][fw]["std_ms"] for fw in FW_ORDER}
    max_val = max(means[fw] + stds[fw] for fw in FW_ORDER) * 1.18

    pad_left, pad_right, pad_top, pad_bottom = 70, 30, 30, 60
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    n = len(FW_ORDER)
    bar_slot = plot_w / n
    bar_w = bar_slot * 0.42

    def y_pix(v):
        return pad_top + plot_h - (v / max_val) * plot_h

    svg = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" font-family="monospace">']

    # gridlines + y-axis labels
    n_ticks = 5
    for i in range(n_ticks + 1):
        val = max_val * i / n_ticks
        yp = y_pix(val)
        svg.append(f'<line x1="{pad_left}" y1="{yp:.1f}" x2="{width-pad_right}" y2="{yp:.1f}" stroke="#1a2130" stroke-width="1"/>')
        svg.append(f'<text x="{pad_left-10}" y="{yp+4:.1f}" fill="#8b93a7" font-size="11" text-anchor="end">{val:.2f}</text>')

    svg.append(f'<text x="18" y="{pad_top+plot_h/2:.1f}" fill="#8b93a7" font-size="11" text-anchor="middle" transform="rotate(-90 18 {pad_top+plot_h/2:.1f})">{y_label}</text>')

    for idx, fw in enumerate(FW_ORDER):
        slot_x = pad_left + idx * bar_slot
        bar_x = slot_x + (bar_slot - bar_w) / 2
        mean = means[fw]
        std = stds[fw]
        bar_top = y_pix(mean)
        bar_h = plot_h + pad_top - bar_top
        color = COLORS[fw]

        svg.append(f'<rect x="{bar_x:.1f}" y="{bar_top:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="1.5" rx="5"/>')

        # error bar (std dev)
        err_top = y_pix(mean + std)
        err_bot = y_pix(max(mean - std, 0))
        cx = bar_x + bar_w / 2
        svg.append(f'<line x1="{cx:.1f}" y1="{err_top:.1f}" x2="{cx:.1f}" y2="{err_bot:.1f}" stroke="#e7ebf3" stroke-width="1.2" opacity="0.6"/>')
        svg.append(f'<line x1="{cx-6:.1f}" y1="{err_top:.1f}" x2="{cx+6:.1f}" y2="{err_top:.1f}" stroke="#e7ebf3" stroke-width="1.2" opacity="0.6"/>')
        svg.append(f'<line x1="{cx-6:.1f}" y1="{err_bot:.1f}" x2="{cx+6:.1f}" y2="{err_bot:.1f}" stroke="#e7ebf3" stroke-width="1.2" opacity="0.6"/>')

        # value label above bar
        svg.append(f'<text x="{cx:.1f}" y="{bar_top-10:.1f}" fill="#e7ebf3" font-size="13" font-weight="700" text-anchor="middle">{mean:.3f}ms</text>')

        # framework label below axis
        svg.append(f'<text x="{cx:.1f}" y="{height-pad_bottom+22:.1f}" fill="{color}" font-size="12.5" text-anchor="middle" font-weight="600">{fw}</text>')

    # axis line
    svg.append(f'<line x1="{pad_left}" y1="{pad_top+plot_h}" x2="{width-pad_right}" y2="{pad_top+plot_h}" stroke="#232c3d" stroke-width="1.5"/>')

    svg.append('</svg>')
    return "\n".join(svg)

def build_table(section):
    rows = []
    for fw in FW_ORDER:
        s = R[section][fw]
        rows.append(f'''<tr>
      <td><span class="fw-dot" style="background:{COLORS[fw]}"></span>{fw}</td>
      <td class="num">{s["mean_ms"]:.3f}</td>
      <td class="num">{s["median_ms"]:.3f}</td>
      <td class="num">{s["std_ms"]:.3f}</td>
      <td class="num">{s["min_ms"]:.3f}</td>
      <td class="num">{s["max_ms"]:.3f}</td>
    </tr>''')
    return f'''<thead><tr><th>Framework</th><th class="num">Mean (ms)</th><th class="num">Median (ms)</th><th class="num">Std dev</th><th class="num">Min</th><th class="num">Max</th></tr></thead><tbody>{"".join(rows)}</tbody>'''

def build_speedup_cards():
    color_class = {"PyTorch": "amber", "ONNX Runtime": "cyan", "TensorFlow": "violet"}
    cards = []
    for fw in FW_ORDER:
        single = R["single_image"][fw]["mean_ms"]
        batch = R["batch"][fw]["mean_ms"]
        speedup = single / batch
        cards.append(f'''<div class="speedup-card">
      <div class="fw-name">{fw}</div>
      <div class="big {color_class[fw]}">{speedup:.2f}&times;</div>
      <div class="note">{single:.2f}ms looped &rarr; {batch:.2f}ms batched</div>
    </div>''')
    return "\n".join(cards)

single_chart_svg = svg_bar_chart("single_image", "ms per 10-image pass", "singleChart")
batch_chart_svg = svg_bar_chart("batch", "ms per batch call", "batchChart")
single_table = build_table("single_image")
batch_table = build_table("batch")
speedup_cards = build_speedup_cards()

html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MNIST Inference Benchmark — PyTorch vs ONNX Runtime vs TensorFlow</title>
<style>
  :root{{
    --bg: #0a0e17;
    --bg-panel: #10151f;
    --bg-panel-2: #141a26;
    --line: #232c3d;
    --text: #e7ebf3;
    --text-dim: #8b93a7;
    --cyan: #4fd8e8;
    --violet: #9c7bff;
    --amber: #f5b656;
    --mono: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
    --sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
  }}
  *{{ box-sizing:border-box; }}
  body{{
    margin:0; background:var(--bg); color:var(--text);
    font-family:var(--sans);
    background-image:
      radial-gradient(circle at 15% 10%, rgba(156,123,255,0.08), transparent 40%),
      radial-gradient(circle at 85% 0%, rgba(79,216,232,0.07), transparent 40%);
  }}
  .wrap{{ max-width:1080px; margin:0 auto; padding:56px 24px 100px; }}
  header{{ margin-bottom:48px; }}
  .eyebrow{{
    font-family:var(--mono); font-size:12px; letter-spacing:0.14em; text-transform:uppercase;
    color:var(--cyan); margin-bottom:14px;
  }}
  h1{{ font-size:clamp(28px,4vw,42px); line-height:1.15; margin:0 0 14px; font-weight:700; letter-spacing:-0.01em; }}
  h1 span{{ color:var(--text-dim); font-weight:500; }}
  .sub{{ color:var(--text-dim); font-size:15px; max-width:640px; line-height:1.6; }}

  .meta-row{{ display:flex; flex-wrap:wrap; gap:10px; margin-top:28px; }}
  .pill{{
    font-family:var(--mono); font-size:12px; padding:7px 12px; border-radius:100px;
    border:1px solid var(--line); background:var(--bg-panel); color:var(--text-dim);
  }}
  .pill b{{ color:var(--text); font-weight:600; }}

  section{{ margin-top:64px; }}
  .section-head{{ display:flex; align-items:baseline; gap:12px; margin-bottom:6px; }}
  .section-num{{ font-family:var(--mono); color:var(--violet); font-size:13px; }}
  h2{{ font-size:22px; margin:0; font-weight:650; }}
  .section-desc{{ color:var(--text-dim); font-size:14px; margin:10px 0 28px; max-width:680px; line-height:1.6; }}

  .panel{{
    background:var(--bg-panel); border:1px solid var(--line); border-radius:14px;
    padding:28px; margin-bottom:20px;
  }}

  img.grid-img{{ width:100%; height:auto; border-radius:10px; display:block; }}

  table{{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
  th, td{{ text-align:left; padding:10px 12px; border-bottom:1px solid var(--line); }}
  th{{ color:var(--text-dim); font-weight:600; font-family:var(--mono); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }}
  td.num{{ font-family:var(--mono); text-align:right; }}
  th.num{{ text-align:right; }}
  tr:last-child td{{ border-bottom:none; }}
  .fw-dot{{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px; }}

  .callout{{
    border-left:2px solid var(--cyan); padding:4px 0 4px 18px; color:var(--text-dim);
    font-size:14px; line-height:1.7; margin-top:18px;
  }}
  .callout b{{ color:var(--text); }}

  .speedup-grid{{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin-top:8px; }}
  @media (max-width:760px){{ .speedup-grid{{ grid-template-columns:1fr; }} }}
  .speedup-card{{ background:var(--bg-panel-2); border:1px solid var(--line); border-radius:12px; padding:20px; }}
  .speedup-card .fw-name{{ font-family:var(--mono); font-size:12px; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.05em; }}
  .speedup-card .big{{ font-size:30px; font-weight:700; margin-top:6px; }}
  .speedup-card .big.cyan{{ color:var(--cyan); }}
  .speedup-card .big.violet{{ color:var(--violet); }}
  .speedup-card .big.amber{{ color:var(--amber); }}
  .speedup-card .note{{ font-size:12px; color:var(--text-dim); margin-top:6px; }}

  .java-note{{
    background:linear-gradient(135deg, rgba(156,123,255,0.09), rgba(79,216,232,0.06));
    border:1px solid var(--line); border-radius:14px; padding:24px 28px;
  }}
  .java-note code{{ font-family:var(--mono); background:var(--bg); padding:2px 6px; border-radius:4px; font-size:12.5px; color:var(--cyan); }}

  footer{{ margin-top:70px; color:var(--text-dim); font-size:12px; font-family:var(--mono); border-top:1px solid var(--line); padding-top:20px; }}
</style>
</head>
<body>
<div class="wrap">

  <header>
    <div class="eyebrow">Inference Benchmark Report</div>
    <h1>MNIST digit recognition <span>— PyTorch, ONNX Runtime &amp; TensorFlow</span></h1>
    <p class="sub">Same CNN, same weights, three runtimes. Trained once in PyTorch, weight-transferred into an identical Keras/TensorFlow graph, and exported to ONNX — then benchmarked on the real MNIST test set, on CPU, in this environment.</p>
    <div class="meta-row">
      <div class="pill">Model: <b>Conv(16)&rarr;Conv(32)&rarr;FC(128)&rarr;FC(10)</b></div>
      <div class="pill">Test accuracy: <b>97.2%</b></div>
      <div class="pill">Images benchmarked: <b>10</b> (real MNIST test set, one per digit)</div>
      <div class="pill">Runs averaged: <b>50</b> (+5 warmup)</div>
      <div class="pill">Hardware: <b>CPU only</b></div>
    </div>
  </header>

  <section>
    <div class="section-head"><span class="section-num">00</span><h2>The 10 test images</h2></div>
    <p class="section-desc">One real MNIST test-set image per digit (0&ndash;9), correctly classified by all three frameworks. These exact 10 images are what every timing number below is measured on.</p>
    <div class="panel">
      <img class="grid-img" src="data:image/png;base64,{GRID_B64}" alt="10 MNIST sample digits used for benchmarking">
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">01</span><h2>Single-image inference</h2></div>
    <p class="section-desc">Each framework runs all 10 images one at a time, in a loop — mimicking a real-time system handling requests as they arrive. Timed per full 10-image pass, averaged over 50 passes.</p>
    <div class="panel">{single_chart_svg}</div>
    <div class="panel"><table>{single_table}</table></div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">02</span><h2>Cumulative batch inference</h2></div>
    <p class="section-desc">All 10 images passed as one batched tensor in a single forward call — the throughput-oriented pattern used for offline scoring or bulk jobs. Timed per batch call, averaged over 50 calls.</p>
    <div class="panel">{batch_chart_svg}</div>
    <div class="panel"><table>{batch_table}</table></div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">03</span><h2>Batching speedup</h2></div>
    <p class="section-desc">How much each framework benefits from batching all 10 images together instead of looping one at a time.</p>
    <div class="speedup-grid">{speedup_cards}</div>
    <div class="callout">
      <b>ONNX Runtime</b> is fastest in both modes — its graph is statically optimized (operator fusion, no Python-object overhead per call) which matters most at this tiny scale. <b>TensorFlow's</b> single-image loop is slowest because each <code>tf.function</code> call carries Python/dispatch overhead that batching amortizes away entirely — its batch time drops ~5.6&times;. <b>PyTorch's</b> eager-mode overhead is fairly flat per call, so it gains the least from batching at this size.
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">04</span><h2>Java: DL4J &amp; DJL</h2></div>
    <p class="section-desc">The exact ONNX model exported above (<code style="font-family:var(--mono);color:var(--cyan);">model.onnx</code>) is the input to both Java runtimes. Code is provided separately as a message — run it locally and paste the timing numbers back to regenerate this section with real Java data.</p>
    <div class="java-note">
      This report currently reflects Python-side measurements only. DL4J and DJL benchmark code (matching the same 50-run / single-vs-batch structure) is provided as a follow-up message — Maven Central isn't reachable from this sandbox, so those numbers have to come from your machine.
    </div>
  </section>

  <footer>
    generated locally &middot; real MNIST test set (mnielsen/neural-networks-and-deep-learning mirror) &middot; torch 2.2.2+cu121 (cpu) &middot; onnxruntime 1.24.4 &middot; tensorflow-cpu 2.21.0 &middot; charts are inline SVG, no external resources
  </footer>
</div>
</body>
</html>
'''

with open('/mnt/user-data/outputs/mnist_inference_benchmark.html', 'w') as f:
    f.write(html)

print("Wrote", len(html), "bytes, fully self-contained")
