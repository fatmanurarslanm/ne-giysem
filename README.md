# Bugün ne giysem

Hava durumuna ve döngü takvimine göre kombin öneren, telefonda çalışan kişisel dolap uygulaması.

- Ev ve iş yerinin saatlik havası [Open-Meteo](https://open-meteo.com/) üzerinden alınır.
- Dolap, kombinler, döngü kayıtları ve fotoğraflar yalnızca telefonda (localStorage ve IndexedDB) saklanır; sunucuya hiçbir şey gönderilmez.
- iPhone'da Safari ile açıp **Paylaş → Ana Ekrana Ekle** dersen kendi simgesiyle, tam ekran açılır.
- **Kombin fotoğrafı ekle:** üzerindeki kıyafetlerin göründüğü fotoğraftan üst, alt, içteki ve dıştaki katman, elbise, ayakkabı, atkı ve şapka telefonda ayrılır, türü ve rengi bulunur, dolaptaki aynı parçayla eşleştirilir ve o gün giyilenlere yazılır. Kullanılan modeller ([segformer_b2_clothes](https://huggingface.co/Xenova/segformer_b2_clothes) ve [CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32), [transformers.js](https://huggingface.co/docs/transformers.js) ile) ilk seferde bir kez iner (~95 MB) ve fotoğraf hiçbir yere gönderilmez. Tür etiketlerinin metin vektörleri `araclar/etiketler.mjs` ile önceden hesaplanıp `etiketler.json`'a yazılır.
