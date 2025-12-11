# **BIL 470/570 Proje Durum Raporu (8. Hafta)**

## **Gelişmiş Duygu Analizi ile Çok Modelli Hisse Senedi Tahmini**

**Takım Üyeleri:**

* Yunus Emre Özçelik (221401001)  
* Ömer Talha Akbulut (221401005)  
* Mehmet Ali USLU (221101043)

**Tarih:** 10/11/2025

### **1\. Özet**

Bu proje, çok modlu veri kaynaklarını (sayısal piyasa verileri: fiyat, hacim, teknik göstergeler ve metinsel veriler: finansal haberler) birleştirerek büyük teknoloji hisselerinin (AAPL, MSFT, NVDA) günlük fiyat yönünü (Yukarı/Aşağı) tahmin etmeyi amaçlamaktadır. Hisse senedi piyasası tahmini, finansal verilerin oynak ve gürültülü doğası nedeniyle karmaşık bir görevdir. Geleneksel yöntemler genellikle sadece geçmiş fiyat verilerine dayanır ve kamuoyu duyarlılığının ve son dakika haberlerinin önemli etkisini göz ardı eder. Hem nicel piyasa verilerini hem de nitel haber duyarlılığını entegre ederek daha sağlam bir tahmin modeli oluşturmayı hedefliyoruz.

Yaklaşımımız, finansal haberlerden nüanslı duygu çıkarmak için gelişmiş Doğal Dil İşleme modeli FinBERT’i ek parametreler(positive\_word, negatif\_word, vb.) ile kullanarak, finansal haberler üzerinde duygu analizi yapıp bu analizler ile finansal verileri de göz önünde bulundurarak hisse fiyatlarının yönünü tahmin etmektir.

### **2\. Mevcut Proje Durumu**

Şu anda, veri toplama aşaması tamamlanmıştır. Hedef şirketler için 2022-2023 yılları arasındaki tarihsel fiyat verilerini ve kapsamlı bir finansal haber külliyatını başarıyla topladık.

Geçtiğimiz ay boyunca birincil odak noktamız, finansal duygu analizindeki yaygın "tarafsızlık yanlılığının" (neutrality bias) üstesinden gelmek için sağlam bir NLP hattı geliştirmekti. Şirket takma adlarını, rakip bahslerini ve güçlü finansal anahtar kelimeleri dikkate alarak duygu sinyali kalitesini önemli ölçüde artıran özel bir "FinBERT" modeli uyguladık. Proje şimdi modeller ile boru hattı oluşturmak için model eğitimi aşamasına geçiyor.

### **3\. Veri Toplama ve Ön İşleme Durumu**

Veri edinimi planlanan tüm modlarda tamamlanmıştır. Aşağıdaki veri setlerini başarıyla temizledik ve doğruladık:

| Modalite | Kaynak | Durum | Detaylar |
| :---- | :---- | :---- | :---- |
| **Piyasa Verileri** | Yahoo Finance API | Tamamlandı | AAPL, MSFT, NVDA için günlük OHLCV verileri (2022-Günümüz). Teknik göstergeler (RSI, MACD, Bollinger Bantları) oluşturuldu. VIX (Volatilite Endeksi) ve S\&P 500 temel verileri birleştirme için hazır. |
| **Metin Verileri** | https://huggingface.co/datasets/benstaf/FNSPID-filtered-nasdaq-100 | Tamamlandı | Binlerce haber makalesi arasından belirli hisselerin (AAPL, MSFT, NVDA) haberleri ayıklandı. İlk temizlik (URL'lerin, fazladan boşlukların kaldırılması) yapıldı. |

### 

### **4\. Keşifsel Veri Analizi (EDA) Bulguları**

Çok modlu verilerimizin özelliklerini anlamak ve potansiyel zorlukları belirlemek için kapsamlı bir EDA gerçekleştirdik.

#### **4.1. Piyasa Verileri Analizi**

* **Teknik Göstergeler:** Fiyat hareketlerini karakterize etmek için çeşitli teknik analiz göstergeleri hesaplanmıştır. Trend analizi için 5, 10 ve 20 günlük hareketli ortalamalar (MA), momentum ölçümü için 14 günlük Göreceli Güç Endeksi (RSI), trend değişimlerini tespit etmek için MACD göstergesi ve volatilite analizi için 20 günlük Bollinger Bantları kullanılmıştır. Ek olarak, 5 günlük volatilite, hacim değişim oranı ve günlük fiyat aralığı (yüksek-düşük/düşük) gibi türevlenmiş özellikler eklenmiştir.  
* **Hedef Değişken:** İkili sınıflandırma problemi olarak, ertesi gün kapanış fiyatının yükseleceği (1) veya düşeceği (0) tahmin edilmeye çalışılmıştır. Veri setinde sınıf dengesi kontrol edilmiş, üç hisse senedi için yükselme oranları %48-52 aralığında dengeli bir dağılım göstermiştir.  
* **Veri Ön İşleme:** Teknik göstergelerin hesaplanması için gereken gecikmeler nedeniyle ilk 20-30 günlük veriler eksik değer (NaN) içermektedir. Bu satırlar çıkarılarak nihai veri seti yaklaşık 1,286 gözlem ile oluşturulmuştur. Hafta sonu ve resmi tatil günleri otomatik olarak elenmiştir.  
* **Zaman Bazlı Özellikler:** Periyodik piyasa davranışlarını yakalamak için haftanın günü ve ayın günü bilgileri kategorik özellikler olarak eklenmiştir. Bu özellikler, literatürde belirtilen "Pazartesi etkisi" gibi anomalilerin test edilmesine olanak sağlamaktadır.

#### **4.2. Metin Verileri ve Duygu Analizi**

* **"Tarafsızlık Tuzağı":** Standart FinBERT kullanılarak yapılan ilk analiz, haber başlıklarının %30 civarında "Tarafsız" (Neutral) olarak sınıflandırıldığını ortaya koydu. Bu yüksek gürültü-sinyal oranı, model performansını muhtemelen düşürecektir.  
* **Anahtar Kelime Sıklığı:** Pozitif/negatif etiketli makalelerin sıklık analizi, belirli yüksek etkili fiillerin (örneğin, "soars" (fırlar), "plunges" (çakılır), "beats" (beklentiyi aşar)) fiyat hareketinin güçlü göstergeleri olduğunu, ancak çevreleyen metin kuru bir dille yazılmışsa temel model tarafından bazen kaçırıldığını gösterdi. Bu, "Anahtar Kelime Güçlendirme" (Keyword Boosting) stratejimizi doğrudan motive etti.  
* **Varlık Belirsizliği:** Bir rakibin, hedef hissemizden de bahseden bir makalenin ana konusu olduğu çok sayıda örnek bulduk (örneğin, "Google'ın yeni yapay zeka aracı Microsoft'un hakimiyetini tehdit ediyor"). Saf bir model, ifadeye bağlı olarak bunu Google için negatif ancak Microsoft için pozitif veya tam tersi olarak sınıflandırabilir. Bu, "Hedef Odaklı" (Target-Aware) düzeltme ihtiyacımızı doğruladı.

### **5\. Metodoloji Vurgusu: Gelişmiş Duygu Özelliği Mühendisliği**

EDA bulgularımıza dayanarak, özel bir **Hedef Odaklı Dengeli Duygu Analizcisi** geliştirdik. Python hattımızda uygulanan temel iyileştirmeler şunlardır:

1. **Anahtar Kelime Güçlendirme (Keyword Boosting):** POSITIVE\_WORDS(Güçlü Pozitif \- örn. 'beat', 'soar', 'upgrade') ve NEGATIVE\_WORDS(Güçlü Negatif \- örn. 'miss', 'plunge', 'lawsuit') finansal terim kümeleri tanımladık. Modelin temel olasılık skorları, metindeki bu yüksek etkili anahtar kelimelerin yoğunluğuna göre mikro düzeyde ayarlanır.  
2. **Hedef Farkındalığı (Target-Awareness):** Model artık haberin *kimin* hakkında olduğunu ayırt ediyor.  
   * Rakip bahslerini tespit eder (örn. MSFT'ye rakip olarak 'Google').  
   * Rakiplerden yoğun bir şekilde bahsedilirken hedef şirket yoksa duygu skorları cezalandırılır, böylece genel sektör haberlerinden \-kaynaklanan "yanlış pozitif" duygular önlenir.  
3. **Veri Birleştirme (Dataset Merge):** En son olarak finansal veriler ile duygu analizi verilerini model eğitimi için tek tabloda birleştirdik.

**Çıktı:** Ham metin verileri ve finansal veriler tarih baz alınarak, finansal göstergeler (RSI, MA\_5, Volatilite, vb.), Sentiment\_Skoru, Yükselecek\_Mi dahil olmak üzere birçok özellik içeren zengin bir günlük özellik setine dönüştürülmüştür.

### **6\. Modelleme Stratejisi**

Çok modlu verilerimizin farklı doğalarını (tablosal ve sıralı) ele almak için özel olarak seçilen karşılaştırılacak modellerimizi kesinleştirdik.

| Model | Seçim Gerekçesi |
| :---- | :---- |
| **Lojistik Regresyon** | **Temel (Baseline).** Karmaşık modellerin gerçekten değer katıp katmadığını doğrulamak için basit, yorumlanabilir bir kıyaslama noktası oluşturmak için gereklidir. |
| **Random Forest / XGBoost** | **Tablosal Güç.** Bu topluluk (ensemble) yöntemleri, tablosal veriler için endüstri standartlarıdır. Teknik göstergeler arasındaki doğrusal olmayan etkileşimleri (örneğin, RSI \> 70 VE Duygu Negatif) etkili bir şekilde ele alırlar ve bireysel özelliklerdeki gürültüye karşı dayanıklıdırlar. |
| **LSTM (Uzun Kısa Süreli Bellek)** | **Sıralı Yetenek.** Standart ML modellerinin aksine, LSTM'ler zamansal bağımlılıkları yakalayabilir. Hisse senedi fiyatları, sonraki günün tahmini için geçmiş 5-10 günlük duygu ve fiyat hareketleri dizisinin önemli olduğu, doğası gereği zaman serisi verileridir. |
| **Karar Ağacı** | **Yorumlanabilirlik.** Teknik analizde sıklıkla kullanılan basit "Eğer-O Zaman" kurallarını (örn. "RSI \> 80 ise SAT") görselleştirmek ve yakalamak için mükemmel bir ara modeldir. Özellik önemini anlamamıza yardımcı olur. |

