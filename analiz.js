// Kombin fotoğrafından parçaları bulur. Her şey telefonda çalışır; fotoğraf hiçbir yere gönderilmez.
// 1) segformer_b2_clothes: üst, alt, elbise, ayakkabı, atkı, şapka bölgelerini ayırır.
// 2) Üst bölgede ortası ile yanları farklı renkteyse içteki ve dıştaki katmanı ayırır.
// 3) CLIP: her parçanın türünü (kazak, gömlek, kaban…) bulur ve dolaptaki parçalarla eşleştirmek için vektör çıkarır.
const TJS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const CLIP = 'Xenova/clip-vit-base-patch32';
let T = null, seg = null, proc = null, vis = null, ETK = null;

export const hazirMi = () => !!vis;

export async function hazirla(ilerleme, secenek = {}) {
  if (vis) return;
  T = secenek.T || await import(TJS);
  if (T.env) { T.env.allowLocalModels = false; if (secenek.cacheDir) T.env.cacheDir = secenek.cacheDir; }
  const dosya = {};
  const cb = p => {
    if (p.status !== 'progress' || !p.total) return;
    dosya[p.name + '/' + p.file] = [p.loaded, p.total];
    let a = 0, b = 0; for (const [x, y] of Object.values(dosya)) { a += x; b += y; }
    if (ilerleme) ilerleme(a / b, b);
  };
  const etk = secenek.etiketler || fetch('etiketler.json').then(r => { if (!r.ok) throw new Error('etiketler.json'); return r.json(); });
  [ETK, seg, proc, vis] = await Promise.all([
    etk,
    T.pipeline('image-segmentation', 'Xenova/segformer_b2_clothes', { dtype: 'q8', progress_callback: cb }),
    T.AutoProcessor.from_pretrained(CLIP, { progress_callback: cb }),
    T.CLIPVisionModelWithProjection.from_pretrained(CLIP, { dtype: 'q4', progress_callback: cb }),
  ]);
  for (const e of ETK.etiketler) e.vec = vektorCoz(e.v);
}

/* ---------- vektörler ---------- */
export function vektorKodla(v) {
  let m = 0; for (const x of v) m = Math.max(m, Math.abs(x));
  const q = Int8Array.from(v, x => Math.round(x / (m || 1) * 127));
  let s = ''; const u = new Uint8Array(q.buffer); for (const b of u) s += String.fromCharCode(b);
  return btoa(s);
}
export function vektorCoz(b64) {
  const s = atob(b64), q = new Int8Array(s.length);
  for (let i = 0; i < s.length; i++) q[i] = (s.charCodeAt(i) << 24) >> 24;
  return normal(Float32Array.from(q));
}
function normal(v) { let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) || 1; return Float32Array.from(v, x => x / s); }
export function benzerlik(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

/* ---------- renk ---------- */
function lab(r, g, b) {
  const f = c => { c /= 255; return c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92; };
  const R = f(r), G = f(g), B = f(b);
  let x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047, y = R * 0.2126 + G * 0.7152 + B * 0.0722, z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
  const h = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  x = h(x); y = h(y); z = h(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}
const dE = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const hexLab = h => { const n = parseInt(h.slice(1).padEnd(6, h.slice(1)).slice(0, 6), 16); return h.length === 4 ? lab(...[...h.slice(1)].map(c => parseInt(c + c, 16))) : lab(n >> 16, (n >> 8) & 255, n & 255); };
// Fotoğrafta görünen tonlar (ışık ve gölge yüzünden düz renkten biraz farklı)
const PALET = [
  ['siyah', ['#1c1c1e', '#2b2b2e', '#111']], ['beyaz', ['#f4f4f2', '#e6e7e6', '#dfe2e6']], ['krem', ['#ece2cc', '#e3d6bb']],
  ['bej', ['#cdb492', '#bfa47e', '#d8c3a2']], ['gri', ['#8e8e94', '#6e6f74', '#b2b2b6', '#55565b']], ['lacivert', ['#1f2a4a', '#2a3658', '#263049']],
  ['kot', ['#4d6f9c', '#5b7ea8', '#3e5d86', '#6f8cb0', '#93abc6']], ['mavi', ['#8cbfe8', '#6fa8dc', '#3f7fd0']], ['kahve', ['#6b4630', '#7a5136', '#4f3324', '#8b5e3c']],
  ['haki', ['#6f6e45', '#7b7a4a', '#5d5c3a', '#8a8558']], ['yesil', ['#3f8a5c', '#4f9a6c', '#2f6b47', '#79b38a']], ['bordo', ['#6e1f2f', '#7d2335', '#5a1a27']],
  ['kirmizi', ['#c93636', '#d43d3d', '#b02a2a']], ['pembe', ['#f0a5bd', '#e88aa9', '#f6c3d2']], ['lila', ['#b39bdc', '#9c86c9', '#c9b8ea']],
  ['sari', ['#f0cb45', '#e6b82e']], ['turuncu', ['#ea8638', '#d9732a']],
].flatMap(([id, hs]) => hs.map(h => [id, hexLab(h)]));
function enYakinRenk(L) { let b = null, d = 1e9; for (const [id, p] of PALET) { const x = dE(L, p); if (x < d) { d = x; b = id; } } return b; }
function ortanca(arr) { if (!arr.length) return null; const k = i => arr.map(x => x[i]).sort((a, b) => a - b)[arr.length >> 1]; return [k(0), k(1), k(2)]; }

/* ---------- maske yardımcıları ---------- */
function alan(m) { let n = 0; for (let i = 0; i < m.length; i++) n += m[i]; return n; }
function kutu(m, W, H) {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return x1 < 0 ? null : { x0, y0, x1, y1, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}
function asindir(m, W, H) { // kenardaki pikselleri at (renk ölçümü için)
  const o = new Uint8Array(m.length);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; if (m[i] && m[i - 1] && m[i + 1] && m[i - W] && m[i + W]) o[i] = 1; }
  return alan(o) > alan(m) * 0.25 ? o : m;
}
function pikseller(img, m, sec = () => true, en = 5000) {
  const { data, width: W, channels: c } = img, n = alan(m), adim = Math.max(1, Math.floor(n / en)), out = [];
  let k = 0;
  for (let i = 0; i < m.length; i++) if (m[i] && (k++ % adim === 0) && sec(i % W, (i / W) | 0)) out.push(lab(data[i * c], data[i * c + 1], data[i * c + 2]));
  return out;
}
function renkBul(img, m) {
  const p = pikseller(img, asindir(m, img.width, img.height));
  const med = ortanca(p); if (!med) return { renk: 'gri', lab: [50, 0, 0] };
  const uzak = p.filter(x => dE(x, med) > 32).length / p.length;
  return { renk: uzak > 0.33 ? 'desen' : enYakinRenk(med), lab: med };
}

/* ---------- kırpma ---------- */
function kirp(img, m, kenar = 400) {
  const W = img.width, H = img.height, b = kutu(m, W, H), { data, channels: c } = img;
  const p = Math.round(Math.max(b.w, b.h) * 0.06), S = Math.max(b.w, b.h) + 2 * p;
  const ox = b.x0 - Math.round((S - b.w) / 2), oy = b.y0 - Math.round((S - b.h) / 2);
  const k = Math.min(1, kenar / S), Z = Math.max(8, Math.round(S * k));
  const out = new Uint8ClampedArray(Z * Z * 3).fill(255);
  for (let y = 0; y < Z; y++) for (let x = 0; x < Z; x++) {
    const sx = ox + Math.floor(x / k), sy = oy + Math.floor(y / k);
    if (sx < 0 || sy < 0 || sx >= W || sy >= H) continue;
    const i = sy * W + sx; if (!m[i]) continue;
    const o = (y * Z + x) * 3; out[o] = data[i * c]; out[o + 1] = data[i * c + 1]; out[o + 2] = data[i * c + 2];
  }
  return new T.RawImage(out, Z, Z, 3);
}
async function vektor(kesit) {
  const { image_embeds } = await vis(await proc(kesit));
  return normal(image_embeds.data);
}
function siniflandir(v, katlar) {
  const L = ETK.etiketler.filter(e => katlar.includes(e.kat)).map(e => [e, 100 * benzerlik(v, e.vec)]);
  const mx = Math.max(...L.map(x => x[1])), ex = L.map(([e, s]) => [e, Math.exp(s - mx)]), top = ex.reduce((a, x) => a + x[1], 0);
  return ex.map(([e, s]) => ({ e, p: s / top })).sort((a, b) => b.p - a.p);
}

/* ---------- üstte iç ve dış katman ---------- */
function katmanAyir(img, U, yuz) {
  const W = img.width, H = img.height, b = kutu(U, W, H); if (!b) return null;
  let cx = 0, n = 0;
  if (yuz) { for (let i = 0; i < yuz.length; i++) if (yuz[i]) { cx += i % W; n++; } }
  if (n < 50 || cx / n < b.x0 || cx / n > b.x1) { cx = 0; n = 0; for (let i = 0; i < U.length; i++) if (U[i]) { cx += i % W; n++; } }
  cx /= n;
  const ya = b.y0 + b.h * 0.12, yb = b.y0 + b.h * 0.92;
  const orta = pikseller(img, U, (x, y) => y > ya && y < yb && Math.abs(x - cx) <= b.w * 0.09);
  const sol = pikseller(img, U, (x, y) => y > ya && y < yb && x < cx - b.w * 0.24);
  const sag = pikseller(img, U, (x, y) => y > ya && y < yb && x > cx + b.w * 0.24);
  if (orta.length < 40 || sol.length < 40 || sag.length < 40) return null;
  const O = ortanca(orta), S1 = ortanca(sol), S2 = ortanca(sag);
  if (dE(S1, S2) > 18 || dE(O, S1) < 20 || dE(O, S2) < 20) return null;
  // Çizgili ya da desenli tek parçada yanlar da kendi içinde karışıktır: katman sayma
  const karisik = (p, m) => p.filter(x => dE(x, m) > 30).length / p.length > 0.35;
  if (karisik(sol, S1) || karisik(sag, S2) || karisik(orta, O)) return null;
  const Y = S1.map((x, i) => (x + S2[i]) / 2);
  let bant = 0;
  for (let k = 0; k < 3; k++) {
    const y0 = ya + (yb - ya) * k / 3, y1 = ya + (yb - ya) * (k + 1) / 3;
    const p = pikseller(img, U, (x, y) => y >= y0 && y < y1 && Math.abs(x - cx) <= b.w * 0.09, 800);
    if (p.length > 10 && dE(ortanca(p), Y) > 16) bant++;
  }
  if (bant < 2) return null;
  const ic = new Uint8Array(U.length), dis = new Uint8Array(U.length), { data, channels: c } = img;
  for (let i = 0; i < U.length; i++) {
    if (!U[i]) continue;
    const x = i % W, L = lab(data[i * c], data[i * c + 1], data[i * c + 2]);
    if (Math.abs(x - cx) <= b.w * 0.3 && dE(L, O) < dE(L, Y)) ic[i] = 1; else dis[i] = 1;
  }
  if (alan(ic) < alan(U) * 0.05 || alan(dis) < alan(U) * 0.2) return null;
  return { ic, dis };
}

/* ---------- ana işlem ---------- */
// img: transformers.js RawImage. Dönen her parça: {kat, ad, sicak, stil, renk, vektor, kesit, secenek, guven}
export async function cozumle(img, durum) {
  if (!vis) throw new Error('Model hazır değil');
  if (Math.max(img.width, img.height) > 768) { const k = 768 / Math.max(img.width, img.height); img = await img.resize(Math.round(img.width * k), Math.round(img.height * k)); }
  if (img.channels !== 3) img = img.rgb();
  const W = img.width, H = img.height, N = W * H;
  durum && durum('Parçalar ayrılıyor');
  const sonuc = await seg(img), M = {};
  for (const o of sonuc) { const d = o.mask.data, m = new Uint8Array(N); for (let i = 0; i < N; i++) m[i] = d[i] > 127 ? 1 : 0; M[o.label] = m; }
  const bos = new Uint8Array(N), ver = k => M[k] || bos, birles = (...a) => { const m = new Uint8Array(N); for (const x of a) for (let i = 0; i < N; i++) m[i] |= x[i]; return m; };
  const esik = N * 0.004, adaylar = [];
  const alt = alan(ver('Pants')) >= alan(ver('Skirt')) ? ver('Pants') : ver('Skirt');
  let elbise = ver('Dress');
  if (alan(elbise) > esik) {
    // Pantolon ya da etekle birlikte görünen "elbise" çoğunlukla uzun bir kaban ya da trençkottur
    if (alan(alt) > esik * 3) adaylar.push({ m: elbise, katlar: ['dis'] });
    else adaylar.push({ m: elbise, katlar: ['elbise'] });
  }
  const U = ver('Upper-clothes');
  if (alan(U) > esik) {
    const kat = katmanAyir(img, U, M.Face);
    if (kat) adaylar.push({ m: kat.dis, katlar: ['dis'], tum: U, katmanli: true }, { m: kat.ic, katlar: ['ust'] });
    else adaylar.push({ m: U, katlar: ['ust', 'dis'], tek: true });
  }
  if (alan(alt) > esik) adaylar.push({ m: alt, katlar: ['alt'] });
  const ayak = birles(ver('Left-shoe'), ver('Right-shoe'));
  if (alan(ayak) > N * 0.0015) adaylar.push({ m: ayak, katlar: ['ayak'] });
  if (alan(ver('Scarf')) > N * 0.002) adaylar.push({ m: ver('Scarf'), katlar: ['aks'], ipucu: ['Atkı', 'Şal'] });
  if (alan(ver('Hat')) > N * 0.0015) adaylar.push({ m: ver('Hat'), katlar: ['aks'], ipucu: ['Bere', 'Şapka'] });

  const parcalar = [];
  let i = 0;
  for (const a of adaylar) {
    durum && durum(`Parçalar tanınıyor (${++i}/${adaylar.length})`);
    const kesit = kirp(img, a.tum || a.m), v = await vektor(kesit);
    let s = siniflandir(v, a.katlar);
    if (a.tek) { // tek üst parça: önce üst mü dış giyim mi, olasılıkları toplayarak karar ver
      const t = k => s.filter(x => x.e.kat === k).reduce((a, x) => a + x.p, 0);
      const k = t('dis') > t('ust') ? 'dis' : 'ust';
      s = s.filter(x => x.e.kat === k).concat(s.filter(x => x.e.kat !== k));
    }
    if (a.ipucu) s = s.filter(x => a.ipucu.includes(x.e.ad)).concat(s.filter(x => !a.ipucu.includes(x.e.ad)));
    if (a.katmanli) {
      // Dış katmanın kesiti tüm üst bölgedir; içteki katmanı beyaza boyayıp yalnız dışı göster
      const yalniz = kirp(img, a.m);
      parcalar.push(parca(s, v, yalniz, renkBul(img, a.m).renk));
      continue;
    }
    parcalar.push(parca(s, v, kesit, renkBul(img, a.m).renk));
  }
  return { parcalar, boyut: [W, H] };
}
function parca(s, v, kesit, renk) {
  const e = s[0].e;
  return { kat: e.kat, ad: e.ad, sicak: e.sicak, stil: e.stil, renk, vektor: v, kesit, guven: s[0].p, secenek: s.slice(0, 4).map(x => ({ kat: x.e.kat, ad: x.e.ad, sicak: x.e.sicak, stil: x.e.stil, p: x.p })) };
}

// Tuvalden alınan RGBA pikselleri modele verilecek resme çevirir
export function resim(rgba, w, h) { return new T.RawImage(rgba, w, h, 4); }
