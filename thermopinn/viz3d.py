"""Interactive 3D view of a block: heat shown as a rotatable volume, with a time slider."""

import numpy as np


def _cube_edges():
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(corners[a] - corners[b]).sum() == 1]
    xs, ys, zs = [], [], []
    for a, b in pairs:
        for c, lst in zip(zip(corners[a], corners[b]), (xs, ys, zs)):
            lst += [c[0], c[1], None]
    return xs, ys, zs


def block_figure(x, taus, network, reference, stride=2, title="3D block: temperature theta"):
    """
    x: grid positions, taus: times, network and reference: arrays [t, z, y, x] (same shape).
    Returns a plotly Figure: network | reference | absolute error, one time slider for all three.
    The temperature colour range follows the peak at each time (shown on the slider); the error range is fixed.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xs = x[::stride]
    Z, Y, X = np.meshgrid(xs, xs, xs, indexing="ij")
    X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()
    sub = (slice(None),) + (slice(None, None, stride),) * 3
    net, ref = network[sub], reference[sub]
    err = np.abs(net - ref)
    peak = ref.reshape(len(taus), -1).max(1)
    emax = float(err.max())
    flat = lambda a, k: a[k].ravel()
    opacity = [[0, 0], [0.04, 0.0], [0.3, 0.25], [1, 0.85]]

    def vol(vals, cmax, scale, name, bar_x, show_bar=True):
        return go.Volume(x=X, y=Y, z=Z, value=vals, isomin=0.0, isomax=cmax, opacityscale=opacity, surface_count=40,
                         colorscale=scale, cmin=0.0, cmax=cmax, showscale=show_bar, name=name,
                         colorbar=dict(x=bar_x, len=0.55, thickness=12, title=dict(text=name)))

    fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3],
                        subplot_titles=("Network", "Finite difference", "Absolute error"), horizontal_spacing=0.02)
    fig.add_trace(vol(flat(net, 0), peak[0], "Inferno", "theta", 0.31, False), 1, 1)
    fig.add_trace(vol(flat(ref, 0), peak[0], "Inferno", "theta", 0.655), 1, 2)
    fig.add_trace(vol(flat(err, 0), emax, "Viridis", "error", 1.0), 1, 3)
    ex, ey, ez = _cube_edges()
    for col in (1, 2, 3):
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="gray", width=3), hoverinfo="skip",
                                   showlegend=False), 1, col)

    def scale(k):
        return dict(isomin=0.0, isomax=float(peak[k]), cmin=0.0, cmax=float(peak[k]))

    fig.frames = [go.Frame(name=str(k), traces=[0, 1, 2],
                           data=[go.Volume(value=flat(net, k), **scale(k)), go.Volume(value=flat(ref, k), **scale(k)),
                                 go.Volume(value=flat(err, k))]) for k in range(len(taus))]
    steps = [dict(method="animate", label=f"{t:.3f} (peak {peak[k]:.2f})",
                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
             for k, t in enumerate(taus)]
    play = dict(type="buttons", direction="left", x=0.02, y=-0.02, showactive=False, buttons=[
        dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True,
                                                               transition=dict(duration=0))]),
        dict(label="Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])
    axis = dict(range=[0, 1], title="", showbackground=False, gridcolor="rgba(128,128,128,0.35)")
    scene = dict(xaxis=dict(axis, title="x"), yaxis=dict(axis, title="y"), zaxis=dict(axis, title="z"),
                 aspectmode="cube", camera=dict(eye=dict(x=1.7, y=1.7, z=1.1)))
    fig.update_layout(title=title, height=560, margin=dict(l=0, r=0, t=70, b=0), scene=scene, scene2=scene, scene3=scene,
                      updatemenus=[play],
                      sliders=[dict(active=0, steps=steps, x=0.15, len=0.8, y=-0.02, currentvalue=dict(prefix="tau = "))])
    return fig


def save_block_html(fig, path):
    """Standalone HTML with plotly.js included, so it opens offline."""
    fig.write_html(path, include_plotlyjs=True, full_html=True, auto_play=False)
    return path


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ThermoPINN cube</title>
<style>
:root{--bg:#fff;--fg:#1f2937;--mute:#6b7280;--line:#d1d5db;--acc:#c2410c}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:16px max(16px,env(safe-area-inset-left))}
h1{font-size:22px;margin:8px 0 2px} p.sub{margin:0 0 14px;color:var(--mute)}
.controls{display:flex;flex-wrap:wrap;gap:12px 20px;align-items:end;padding:12px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
label{display:flex;flex-direction:column;font-size:12px;color:var(--mute);gap:3px}
select,input[type=number]{font:inherit;color:var(--fg);padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:#fff;min-width:0}
input[type=number]{width:110px}
#info{margin:10px 0;color:var(--mute);font-size:13px}
.plots{display:flex;flex-wrap:wrap;gap:8px}.plots>div{flex:1 1 380px;min-width:0;height:430px}
.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:8px 0}
.bar input[type=range]{flex:1 1 300px;min-width:0}
button{font:inherit;padding:6px 14px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--fg);cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
#now{font-weight:600} small{color:var(--mute)}
</style></head><body><main>
<h1>Cube heated at its centre</h1>
<p class="sub">Heat starts in a small hot core. All six faces are held at room temperature. Drag to rotate, scroll to zoom.</p>
<div class="controls">
<label>Material<select id="mat"></select></label>
<label>Cube side (mm)<input id="side" type="number" min="1" step="1" value="__SIDE__"></label>
<label>Core temperature (°C)<input id="thot" type="number" step="1" value="__THOT__"></label>
<label>Room temperature (°C)<input id="tamb" type="number" step="1" value="__TAMB__"></label>
</div>
<div id="info"></div>
<div class="plots"><div id="p1"></div><div id="p2"></div><div id="p3"></div></div>
<div class="bar"><button id="play">Play</button><input id="t" type="range" min="0" max="0" value="0"><span id="now"></span></div>
<small>Left: the neural network. Middle: the exact answer (sine series). Right: how far apart they are. The temperature colour range follows the hottest point at each time; the error range is fixed.
Only conduction inside a solid is modelled (no heat source after the start, no convection).</small>
<script>__PLOTLY__</script>
<script>
const D = __DATA__;
const f32 = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
const NET = f32(D.net), REF = f32(D.ref), n = D.n, nt = D.tau.length, M = n*n*n;
const xs = D.x, X = [], Y = [], Z = [];
for (let iz=0; iz<n; iz++) for (let iy=0; iy<n; iy++) for (let ix=0; ix<n; ix++) { X.push(xs[ix]); Y.push(xs[iy]); Z.push(xs[iz]); }
const $ = id => document.getElementById(id);
D.mats.forEach((m, i) => { const o = document.createElement('option'); o.value = i; o.textContent = m.name; if (m.name === D.defaultMat) o.selected = true; $('mat').appendChild(o); });
let k = 0, timer = null, busy = false;
let emax = 0; for (let i = 0; i < NET.length; i++) emax = Math.max(emax, Math.abs(NET[i] - REF[i]));
const peak = new Float32Array(nt);
for (let t = 0; t < nt; t++) { let p = 0; for (let i = t*M; i < (t+1)*M; i++) p = Math.max(p, REF[i]); peak[t] = p; }
const edges = (() => { const c = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]], e = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]], o = {x:[],y:[],z:[]};
  e.forEach(([a,b]) => { o.x.push(c[a][0], c[b][0], null); o.y.push(c[a][1], c[b][1], null); o.z.push(c[a][2], c[b][2], null); }); return o; })();
const op = [[0,0],[0.04,0],[0.3,0.25],[1,0.85]];
const INFERNO = ['#000004','#1b0c41','#4a0c6b','#781c6d','#a52c60','#cf4446','#ed6925','#fb9b06','#f7d13d','#fcffa4'].map((c, i) => [i/9, c]);
const scene = { xaxis:{range:[0,1],title:'x (mm)'}, yaxis:{range:[0,1],title:'y (mm)'}, zaxis:{range:[0,1],title:'z (mm)'}, aspectmode:'cube', camera:{eye:{x:1.7,y:1.7,z:1.1}} };
function st() { const m = D.mats[+$('mat').value], L = +$('side').value/1000, Th = +$('thot').value, Ta = +$('tamb').value;
  return { m, L, Th, Ta, dT: Th - Ta, unit: L*L/(m.k/(m.rho*m.cp)) }; }
function fmt(s) { return s < 120 ? s.toFixed(s < 10 ? 2 : 1) + ' s' : s < 7200 ? (s/60).toFixed(1) + ' min' : (s/3600).toFixed(2) + ' h'; }
function ticks(S) { const v = [0, 0.25, 0.5, 0.75, 1].map(f => f*S.L*1000); return { tickvals:[0,0.25,0.5,0.75,1], ticktext: v.map(a => a.toFixed(0)) }; }
function trace(name, scale, bar) { return { type:'volume', x:X, y:Y, z:Z, value:new Float32Array(M), isomin:0, isomax:1, cmin:0, cmax:1, opacityscale:op, surface:{ count:40 },
  colorscale:scale, showscale:true, name:name, colorbar:{ title:{text:bar}, len:0.6, thickness:12 } }; }
const outline = { type:'scatter3d', mode:'lines', x:edges.x, y:edges.y, z:edges.z, line:{ color:'#6b7280', width:3 }, hoverinfo:'skip', showlegend:false };
['p1','p2','p3'].forEach((id, i) => Plotly.newPlot(id, [trace(['Network','Exact','Error'][i], i < 2 ? INFERNO : 'Viridis', i < 2 ? '°C' : '°C error'), outline],
  { title:{ text:['Network','Exact answer','Difference'][i], font:{ size:15 } }, margin:{ l:0, r:0, t:36, b:0 }, scene:JSON.parse(JSON.stringify(scene)), paper_bgcolor:'#fff' }, { responsive:true, displaylogo:false }));
let syncing = false;
['p1','p2','p3'].forEach(id => $(id).on('plotly_relayout', e => { const cam = e['scene.camera']; if (!cam || syncing) return; syncing = true;
  Promise.all(['p1','p2','p3'].filter(o => o !== id).map(o => Plotly.relayout(o, { 'scene.camera': cam }))).then(() => syncing = false); }));
function draw() {
  const S = st(); if (!(S.L > 0) || !isFinite(S.dT)) return;
  const a = k*M, v1 = new Float32Array(M), v2 = new Float32Array(M), v3 = new Float32Array(M), pk = peak[k]*S.dT + S.Ta;
  for (let i = 0; i < M; i++) { v1[i] = S.Ta + NET[a+i]*S.dT; v2[i] = S.Ta + REF[a+i]*S.dT; v3[i] = Math.abs(NET[a+i] - REF[a+i])*S.dT; }
  const t = ticks(S), tmp = { isomin:[S.Ta], isomax:[pk], cmin:[S.Ta], cmax:[pk] };
  Plotly.restyle('p1', Object.assign({ value:[v1] }, tmp), [0]); Plotly.restyle('p2', Object.assign({ value:[v2] }, tmp), [0]);
  Plotly.restyle('p3', { value:[v3], isomin:[0], isomax:[emax*Math.abs(S.dT)], cmin:[0], cmax:[emax*Math.abs(S.dT)] }, [0]);
  ['p1','p2','p3'].forEach(id => Plotly.relayout(id, { 'scene.xaxis.tickvals':t.tickvals, 'scene.xaxis.ticktext':t.ticktext, 'scene.yaxis.tickvals':t.tickvals, 'scene.yaxis.ticktext':t.ticktext,
    'scene.zaxis.tickvals':t.tickvals, 'scene.zaxis.ticktext':t.ticktext }));
  const c = (n >> 1)*n*n + (n >> 1)*n + (n >> 1);
  $('now').textContent = 't = ' + fmt(D.tau[k]*S.unit) + '   centre ' + (S.Ta + REF[a+c]*S.dT).toFixed(1) + ' °C (network ' + (S.Ta + NET[a+c]*S.dT).toFixed(1) + ')   hottest ' + pk.toFixed(1) + ' °C';
  $('info').textContent = S.m.name + ': conductivity ' + S.m.k + ' W/m·K, density ' + S.m.rho + ' kg/m³, specific heat ' + S.m.cp + ' J/kg·K, diffusivity ' + (S.m.k/(S.m.rho*S.m.cp)).toExponential(2)
    + ' m²/s.  This run covers the first ' + fmt(D.tau[nt-1]*S.unit) + ' for a ' + (S.L*1000).toFixed(0) + ' mm cube.';
}
const sl = $('t'); sl.max = nt - 1;
sl.oninput = () => { k = +sl.value; draw(); };
['mat','side','thot','tamb'].forEach(id => $(id).oninput = draw);
$('play').onclick = () => { if (timer) { clearInterval(timer); timer = null; $('play').textContent = 'Play'; return; }
  $('play').textContent = 'Pause'; timer = setInterval(() => { k = (k + 1) % nt; sl.value = k; draw(); }, 260); };
setTimeout(draw, 50);
</script></main></body></html>
"""


def material_page(path, x, taus, network, reference, materials, side_mm=100.0, t_core=300.0, t_room=25.0, default="Steel",
                  exclude=("Water", "Air")):
    """
    Standalone HTML page for a cube heated at its centre, all faces at room temperature.
    network, reference: scaled temperature [t, z, y, x]. The page turns them into degrees C and real time for the chosen
    material, cube size and temperatures, so one trained network serves every solid. Needs no Python or internet.
    """
    import base64
    import json
    import plotly.offline

    mats = [dict(name=k, k=v["k"], rho=v["rho"], cp=v["cp"]) for k, v in materials.items() if k not in exclude]
    enc = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()
    data = dict(n=len(x), x=[float(v) for v in x], tau=[float(v) for v in taus], net=enc(network), ref=enc(reference),
                mats=mats, defaultMat=default)
    html = (_PAGE.replace("__PLOTLY__", plotly.offline.get_plotlyjs()).replace("__DATA__", json.dumps(data))
            .replace("__SIDE__", f"{side_mm:g}").replace("__THOT__", f"{t_core:g}").replace("__TAMB__", f"{t_room:g}"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
