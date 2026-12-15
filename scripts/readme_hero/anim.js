// The README hero animation: lays out the frame at ?t= (seconds); with no ?t=
// gives the resting still. scripts/render_readme_hero.py renders it.
const T = 6.8, S = 230/512, NX = 71*S, NY = 458*S;
const q = document.querySelector('.quill'), w = document.querySelector('.wrote');
const xs = [...document.querySelectorAll('.x')], ss = xs.map(x => x.querySelector('.s'));
const ease = p => p<.5 ? 2*p*p : 1-Math.pow(-2*p+2,2)/2;
const clamp = p => Math.max(0, Math.min(1, p));
const lerp = (a,b,p) => a+(b-a)*p;
const t = parseFloat(new URLSearchParams(location.search).get('t') ?? '5.8');
// geometry
const wr = w.getBoundingClientRect(), r = document.createRange(), tn = w.firstChild;
r.setStart(tn, tn.length-1); r.setEnd(tn, tn.length); const per = r.getBoundingClientRect();
const base = per.bottom - per.height*0.2, wx0 = wr.left + 2, wx1 = per.right + 1;
const rest = [wx1, base];
const strikes = xs.map(x => { const b = x.getBoundingClientRect(); return [b.left-3, b.right+3, b.top + b.height*0.55]; });
// timeline: [start,end,kind,data]
const segs = [];
let c = 0.15;
const move = (from, to, d) => { segs.push([c, c+d, 'move', from, to]); c += d; };
let pos = rest;
strikes.forEach((st, i) => {
  move(pos, [st[0], st[2]], i ? 0.28 : 0.5);
  segs.push([c, c+0.42+0.08*i, 'strike', i, st]); c += 0.42+0.08*i;
  pos = [st[1], st[2]];
});
move(pos, [wx0, base], 0.4);
const wStart = c, wEnd = c + 1.9; segs.push([wStart, wEnd, 'write']); c = wEnd;
const fadeStart = T - 0.5;
// state
let nib = rest, tilt = 0;
ss.forEach(s => s.style.clipPath = 'inset(0 100% 0 0)'); xs.forEach(x => x.style.color = 'rgba(255,255,255,.55)');
w.style.webkitMaskImage = 'linear-gradient(90deg,#000 -20px,transparent 0px)';
for (const sg of segs) {
  const [a, b, k] = sg; if (t < a) break;
  const p = clamp((t-a)/(b-a));
  if (k === 'move') { const e = ease(p); nib = [lerp(sg[3][0], sg[4][0], e), lerp(sg[3][1], sg[4][1], e) - 22*Math.sin(Math.PI*p)]; tilt = -6*Math.sin(Math.PI*p); }
  if (k === 'strike') { const st = sg[4], e = ease(p); ss[sg[3]].style.clipPath = `inset(0 ${(1-e)*100}% 0 0)`; xs[sg[3]].style.color = `rgba(255,255,255,${lerp(.55,.3,e)})`; nib = [lerp(st[0], st[1], e), st[2] + 2*Math.sin(e*9)]; tilt = 3*Math.sin(e*12); }
  if (k === 'write') { const e = p<1 ? p - 0.04*Math.sin(p*2*Math.PI*3) : 1; const x = lerp(wx0, wx1, e);
    w.style.webkitMaskImage = `linear-gradient(90deg,#000 ${x-wr.left-6}px,transparent ${x-wr.left+2}px)`;
    nib = [x, base + 3*Math.sin(e*55) - 4*Math.abs(Math.sin(e*17))]; tilt = 4*Math.sin(e*31); }
}
if (t >= wEnd) { nib = rest; tilt = 0; }
const fade = clamp((t - fadeStart)/0.45);
w.style.opacity = 1-fade; ss.forEach(s => s.style.opacity = 1-fade); if (fade>0) xs.forEach(x => x.style.color = `rgba(255,255,255,${lerp(.3,.55,fade)})`);
q.style.left = (nib[0] - NX) + 'px'; q.style.top = (nib[1] - NY) + 'px';
const topY = strikes[0][2], lean = 26*clamp((base - nib[1])/(base - topY));
q.style.transform = `rotate(${tilt + lean}deg)`;
