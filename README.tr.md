🇬🇧 [English](README.md) · 🇹🇷 Türkçe

[![DOI](https://zenodo.org/badge/github/1478973780.svg)](https://doi.org/10.5281/zenodo.24710276)

# Deniz boğazı kesintilerine karşı bir güvence olarak Türkiye kara köprüsü

**Kızıldeniz rotası veya Hürmüz Boğazı kesintiye uğradığında Türkiye üzerinden geçen bir kara köprüsünün ne kadar değerli olduğunu ve bu değeri hangi karar politikalarının yakaladığını ölçen kod ve türetilmiş veri.**

IMF PortWatch günlük geçiş sayılarından 2019–2026 dönemine ait 45 boğaz kesintisinden oluşan bir olay kütüphanesi kuruyor, kesintilerin ne kadar sürdüğünü tahmin ediyor ve gerçek kesintilerden üretilen takvimlerde üç karar problemini değerlendiriyoruz: bekleyen veya rota değiştiren tek sevkiyat, kapasitesi sınırlı bir kara köprüsüne (Kalkınma Yolu veya Orta Koridor) sahip düzenli hat servisi ve boş konteyner ağı. Ayarlanmış kurallar, model öngörülü kontrol (MPC), pekiştirmeli öğrenme (RL), tam bilgi sınırları ve kesin dinamik programlama karşılaştırılıyor.

![Çalışmada karşılaştırılan rotalar](assets/demo.png)

*Çalışmada karşılaştırılan rotalar (şematik, ölçeksiz): Kızıldeniz kesintisinde yük bekleyebilir, Ümit Burnu'ndan dolaşabilir veya Türkiye üzerinden bir kara köprüsü kullanabilir. Kalkınma Yolu Hürmüz Boğazı'nın açık olmasını gerektirir; Orta Koridor iki denizden de kaçınır.*

## Özet

| | |
|---|---|
| **Problem** | Kızıldeniz ve Hürmüz kesintilerinde kapasitesi sınırlı Türkiye kara köprüsünün değeri ve bu değeri yakalayan politikalar |
| **Yöntem** | Günlük geçişlerden olay kütüphanesi, Kaplan–Meier sağkalım analizi, birlikte kaydırılmış gerçek kesinti takvimlerinde benzetim; zaman aşımı, durdurma ve kapasite payı kuralları, MPC, stokastik MPC, PPO, LP tam bilgi sınırları, küçük örnekte kesin dinamik programlama |
| **Simülasyon / donanım** | Python benzetimcileri (Gymnasium ortamları), yalnızca CPU; takvim taramalarında çoklu işlem |
| **Makale** | Hazırlanıyor (hakem sürecinde) |

### Sistem mimarisi

![Sistem mimarisi](assets/architecture.png)

Günlük geçişlerden olay kütüphanesi çıkar; olaylar sağkalım analizini (tek sevkiyat) ve birlikte kaydırılmış takvimleri (hat servisi ve boş konteyner ağı) besler; liman ihracatı ağın talebini verir.

### Akış şeması (nasıl çalışır)

```mermaid
flowchart TD
  A["IMF PortWatch günlük geçişler<br/>(scripts/download_portwatch.py)"] --> B["Olay kütüphanesi<br/>(lb/events3.py)"]
  B --> C["Sağkalım analizi<br/>(lb/survival.py)"]
  B --> D["Birlikte kaydırılmış takvimler<br/>(lb/calendars2.py)"]
  C --> E["Tek sevkiyat: bekle veya dolaş<br/>(lb/single3.py)"]
  D --> F["Hat servisi + kara köprüsü<br/>(lb/lb_map2.py, lb/overlap_axis.py)"]
  D --> G["Boş konteyner ağı<br/>(lb_v3/run_all_v3.sh)"]
  P["PortWatch liman ihracatı"] --> G
  F --> H{"Kural LP sınırına<br/>yakın mı?"}
  G --> I["MPC, stokastik MPC, RL,<br/>kesin DP (lb_dp/ecr_dp.py)"]
  E --> J["Şekiller ve tablolar"]
  H --> J
  I --> J
```

## Seçilmiş sonuçlar

### Sonuç 1: Olay kütüphanesi belgelenmiş kesintileri yakalıyor

Babülmendep, Süveyş ve Hürmüz'deki günlük geçişler ve yakalanan olaylar (gölgeli). *Ever Given* kapanması (2021), Kızıldeniz krizi (2024'ten itibaren) ve Hürmüz kapanması (2026'dan itibaren) keskin düşüşler olarak görünüyor; kontrol edilen altı belgelenmiş olayın hepsi yakalanıyor.

![Geçiş serileri](plots/result_1.png)

### Sonuç 2: Kesinti süresi

45 olaydan hâlâ süren pay (Kaplan–Meier) ve geçen süreye göre ortalama kalan süre. Olayların %58'i 7 günden, %31'i 30 günden uzun sürüyor; beklemek yalnızca kısa şoklarda kazandırıyor.

![Sağkalım](plots/result_2.png)

### Sonuç 3: Kara köprüsünün değeri

Kapasite payı kuralının her zaman Ümit Burnu'ndan dolaşmaya göre tasarrufu; servise ayrılan kapasite, koridor ve ek maliyete göre. Haftada 500–1.000 TEU'da %5'in altında, 3.000–5.000 TEU'da %7–20, 15.000 TEU'da %45'e kadar; kara köprüsü Ümit Burnu'ndan pahalıysa hiç kullanılmıyor.

![Değer haritası](plots/result_3.png)

### Sonuç 4: Birbiriyle ilişkili boğaz riski

Hürmüz kapanmaları Kızıldeniz kesintileriyle çakıştıkça Kalkınma Yolu değer kaybediyor, Orta Koridor etkilenmiyor. Kullanılan maliyet tahminleriyle Kalkınma Yolu, yaklaşık %31–36'lık çakışmanın altında daha fazla tasarruf sağlıyor.

![Çakışma](plots/result_4.png)

### Sonuç 5: Boş konteyner ağı

MPC ayarlanmış bir baz stok kuralını yaklaşık %4 iyileştiriyor, stokastik MPC %0,4–0,9 ekliyor, MPC'nin üstüne RL ise %0,04–0,17 ekliyor.

![Ağ](plots/result_5.png)

*Tüm şekiller `plots/` klasöründe.*

## Kurulum

### Gereksinimler

Linux veya macOS, Python 3.11 veya üstü (3.14 ile test edildi), yalnızca CPU. RL eğitimleri ve takvim taramaları birden çok çekirdek kullanır ve saatler sürer; diğer adımlar dakikalar sürer.

### Adımlar

```bash
git clone https://github.com/GulogluHaktan/turkiye-land-bridge-chokepoints.git
cd turkiye-land-bridge-chokepoints
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_install.py
python scripts/download_portwatch.py --end 2026-11-22   # ham PortWatch verisi realdata/ klasörüne
```

Ham IMF PortWatch verisi burada yeniden dağıtılmıyor (IMF kullanım koşulları). İndirme betiği PortWatch'ın açık servislerini sorgular; boğaz servisi hata dönerse daha sonra tekrar deneyin ya da günlük boğaz geçişi CSV'sini [portwatch.imf.org](https://portwatch.imf.org) adresinden `realdata/chokepoints_daily.csv` olarak indirin. Veriye "Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)" şeklinde atıf yapın.

## Kullanım

Kesin dinamik programlama kontrolü indirilmiş veri gerektirmez ve tek başına çalışır:

```bash
cd lb_dp && LBC=0.12 python ecr_dp.py
```

Beklenen çıktı (son satırlar, kara köprüsü maliyeti 0.12; `lb_dp/ecr_dp_lb012.log` dosyasından):

```
optimal                                discounted    82.692 (+0.00% vs optimal) | average/week 0.4135 (+0.00%)
tuned dual-index rule                  discounted    86.126 (+4.15% vs optimal) | average/week 0.4303 (+4.07%)
MPC (8-week fluid LP, tuned safety)    discounted    83.403 (+0.86% vs optimal) | average/week 0.4165 (+0.74%)
share of the rule-optimal gap closed by MPC: discounted 79%, average 82%
```

Takvimlerin hızlı kontrolü (repodaki türetilmiş olay kütüphanesini kullanır):

```bash
python lb/calendars2.py
```

Beklenen çıktı:

```
real record (documented Hormuz): RS 1066 d, HZ 264 d, overlap 24.8% of RS days
joint shifted calendars: overlap mean 24.8% of RS days; RS days mean 1066
v3 Hormuz set: real overlap 30.8%, shifted overlap 30.8%
```

## Sonuçları yeniden üretme

`lb/` ve `lb_v3/` içindeki betikler kendi klasörlerindeki dosyaları okuyup yazar, bu yüzden oradan çalıştırın. Şekiller `figures/figs/` klasörüne yazılır.

| Şekil | Komut |
|---|---|
| Sonuç 1 (geçiş serileri), olay zaman çizelgesi, tasarruf ısı haritası | `cd lb && python events3.py && python lb_map2.py && python capshare_nowait.py && python make_figs5.py` |
| Sonuç 2 (sağkalım), Sonuç 3 (değer haritası) | `cd lb && python events3.py && python single3.py && python lb_map2.py && python make_figs4.py` |
| Sonuç 4 (çakışma) | `cd lb && python overlap_axis.py && python fig_overlap.py` |
| Sonuç 5 (ağ) | `cd lb_v3 && sh run_all_v3.sh && python fig_ecr.py` |
| Hat servisi politika karşılaştırması | `cd lb && python liner_fix2.py && python fig_liner.py` |
| Kesin DP kontrolü | `cd lb_dp && LBC=0.12 python ecr_dp.py; LBC=0.25 python ecr_dp.py` |

Betiklerin yanındaki `.log` dosyaları makalede raporlanan koşuların çıktılarıdır. Yeni bir indirme çalışmadakinden (son tarih 22 Kasım 2026) daha fazla gün içerir; sayıları yeniden üretmek için `--end 2026-11-22` kullanın.

## Proje yapısı

```
turkiye-land-bridge-chokepoints/
├── assets/         # README görselleri (rota şeması, mimari şeması)
├── figures/        # betiklerin yazdığı şekiller (git'te yok)
├── lb/             # olay kütüphanesi, sağkalım analizi, tek sevkiyat, hat servisi modeli, kara köprüsü değer haritası
├── lb_v3/          # boş konteyner ağı, son takvim ve olay kütüphanesiyle MPC, stokastik MPC ve RL
├── lb_dp/          # tek limanlı örnek için kesin dinamik programlama
├── plots/          # bu README'deki sonuç şekilleri
├── realdata/       # ham PortWatch verisi (indirilir, git'te yok)
├── scripts/        # veri indirme, kurulum kontrolü, şema çizimi
├── requirements.txt
├── README.md
└── README.tr.md
```

Repodaki türetilmiş veri: olay kütüphaneleri (`lb/event_library_*.csv`, son sürüm `event_library_v3.csv`) ve tek sevkiyat sonuçları (`lb/single*_*.csv`). Eğitilmiş modeller ve büyük ara sonuçlar (`*.pkl`, `results_*`) dahil değil; betikler bunları yeniden üretir.

## Atıf, lisans, iletişim

```bibtex
@misc{landbridge2026,
  title  = {The T{\"u}rkiye land bridge as a hedge against maritime chokepoint disruptions},
  author = {{\c C}etino{\u g}lu, Hakan and {\"O}zkurt, Cem and K{\"u}{\c c}{\"u}kler, Kutay and Karsl{\i}o{\u g}lu, Murat and G{\"u}lo{\u g}lu, Haktan Yusuf},
  year   = {2026},
  doi    = {10.5281/zenodo.24710276},
  note   = {Code and derived data, https://github.com/GulogluHaktan/turkiye-land-bridge-chokepoints}
}
```

Lisans: kod [MIT Lisansı](LICENSE) altındadır. MIT Lisansı IMF PortWatch verisini kapsamaz. Veri: IMF PortWatch, [IMF kullanım koşullarına](https://www.imf.org/external/terms.htm) tabidir.
İletişim: lütfen bu repoda bir issue açın.
