// Kıyafet türü etiketlerinin CLIP metin vektörlerini bir kez hesaplar ve etiketler.json'a yazar.
// Telefon yalnız görüntü modelini indirir; metin modeli gerekmez.
// Çalıştırma: npm i @huggingface/transformers@3.8.1 && node araclar/etiketler.mjs
import { AutoTokenizer, CLIPTextModelWithProjection } from '@huggingface/transformers';
import { writeFileSync } from 'node:fs';

// [kat, Türkçe ad, kalınlık 1-3, stiller, İngilizce tanım(lar)]
const E = [
 ['ust','Tişört',1,['gunluk'],['a short sleeve t-shirt']],
 ['ust','Uzun kollu tişört',1,['gunluk'],['a long sleeve t-shirt','a long sleeve jersey top']],
 ['ust','Gömlek',1,['is','sik'],['a button-up shirt','a collared shirt']],
 ['ust','Bluz',1,['is','sik'],['a woman\'s blouse','a silky blouse']],
 ['ust','Atlet',1,['gunluk'],['a tank top','a sleeveless top']],
 ['ust','Kazak',3,['gunluk','is'],['a chunky knitted wool sweater','a thick knit jumper']],
 ['ust','İnce triko',2,['is','gunluk'],['a thin fine-knit sweater','a lightweight knit top']],
 ['ust','Balıkçı yaka kazak',3,['is','gunluk'],['a turtleneck sweater']],
 ['ust','Sweatshirt',2,['gunluk','spor'],['a crewneck sweatshirt']],
 ['ust','Kapüşonlu sweatshirt',2,['gunluk','spor'],['a hoodie','a hooded sweatshirt']],
 ['dis','Hırka',2,['gunluk','is'],['an open knit cardigan','a cardigan']],
 ['dis','Ceket',1,['is','sik'],['a light jacket']],
 ['dis','Blazer ceket',2,['is','sik'],['a tailored blazer','a suit jacket']],
 ['dis','Kot ceket',2,['gunluk'],['a denim jacket']],
 ['dis','Deri ceket',2,['gunluk','sik'],['a leather jacket','a biker jacket']],
 ['dis','Trençkot',2,['is','sik'],['a trench coat']],
 ['dis','Kaban',3,['is','sik'],['a long wool coat','a wool overcoat']],
 ['dis','Şişme mont',3,['gunluk'],['a puffer jacket','a quilted down jacket']],
 ['dis','Mont',3,['gunluk'],['a winter parka','a padded winter jacket']],
 ['alt','Kot pantolon',2,['gunluk','is'],['blue jeans','denim jeans']],
 ['alt','Kumaş pantolon',2,['is','sik'],['tailored trousers','dress pants']],
 ['alt','Bol paça pantolon',1,['is','gunluk'],['wide-leg trousers','palazzo pants']],
 ['alt','Eşofman altı',2,['spor','gunluk'],['sweatpants','jogger pants']],
 ['alt','Tayt',1,['spor','gunluk'],['leggings']],
 ['alt','Etek',1,['is','sik'],['a knee-length skirt','a pleated skirt']],
 ['alt','Uzun etek',1,['is','gunluk'],['a long maxi skirt']],
 ['alt','Mini etek',1,['gunluk'],['a mini skirt']],
 ['alt','Şort',1,['gunluk'],['shorts']],
 ['elbise','Elbise',1,['sik','is'],['a dress']],
 ['elbise','Triko elbise',3,['is','gunluk'],['a knitted sweater dress']],
 ['elbise','Uzun elbise',1,['gunluk','sik'],['a long maxi dress']],
 ['elbise','Tulum',2,['gunluk','is'],['a jumpsuit','overalls']],
 ['ayak','Spor ayakkabı',2,['gunluk','spor','is'],['sneakers','trainers']],
 ['ayak','Bot',3,['gunluk','is'],['ankle boots']],
 ['ayak','Çizme',3,['gunluk','sik'],['knee-high boots','tall boots']],
 ['ayak','Topuklu ayakkabı',1,['sik','is'],['high heel shoes','pumps']],
 ['ayak','Babet',1,['is','sik'],['ballet flats']],
 ['ayak','Loafer',2,['is','sik'],['loafers']],
 ['ayak','Sandalet',1,['gunluk'],['sandals']],
 ['aks','Atkı',3,['gunluk','is'],['a knitted scarf','a winter scarf']],
 ['aks','Şal',2,['is','sik'],['a shawl','a silk scarf']],
 ['aks','Bere',3,['gunluk'],['a beanie','a knit hat']],
 ['aks','Şapka',1,['gunluk'],['a hat','a cap']],
];
const SABLON = ['a photo of {}.', 'a cropped photo of {}.', 'a product photo of {}.', 'a photo of a person wearing {}.'];
const M = 'Xenova/clip-vit-base-patch32';
const tok = await AutoTokenizer.from_pretrained(M);
const model = await CLIPTextModelWithProjection.from_pretrained(M, { dtype: 'fp32' });
const nor = a => { const s = Math.hypot(...a); return a.map(x => x / s); };
const kodla = v => { const m = Math.max(...v.map(Math.abs)); return Buffer.from(Int8Array.from(v, x => Math.round(x / m * 127)).buffer).toString('base64'); };
const out = [];
for (const [kat, ad, sicak, stil, enler] of E) {
  const cumle = enler.flatMap(e => SABLON.map(s => s.replace('{}', e)));
  const { text_embeds } = await model(tok(cumle, { padding: true, truncation: true }));
  const d = text_embeds.dims[1], top = new Array(d).fill(0);
  for (let i = 0; i < cumle.length; i++) nor([...text_embeds.data.slice(i * d, (i + 1) * d)]).forEach((x, j) => top[j] += x);
  out.push({ kat, ad, sicak, stil, v: kodla(nor(top)) });
}
writeFileSync(new URL('../etiketler.json', import.meta.url), JSON.stringify({ model: M, etiketler: out }));
console.log(out.length, 'etiket yazıldı');
