Çok Modlu Hisse Senedi Fiyat Tahmini: Finansal Haberlerin ve Teknik Analizin Entegrasyonu

Mehmet Ali Uslu  
*Bilgisayar Mühendisliği (3. Sınıf)*   
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
Ankara, Türkiye  
mehmetaliuslu28@gmail.com

Ömer Talha Akbulut  
*Yapay Zeka Mühendisliği (3. sınıf)*  
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
*Ankara, Türkiye*  
oakbulut@etu.edu.tr

Yunus Emre Özçelik  
*Yapay Zeka Mühendisliği (3. sınıf)*  
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
*Ankara, Türkiye*  
line 5: email address or ORCID

 

***Abstract*****— Finansal piyasaların karmaşık ve gürültülü yapısı, hisse senedi fiyat tahminini yapay zeka alanındaki en zorlu problemlerden biri haline getirmektedir. Geleneksel teknik analiz yöntemleri yalnızca geçmiş fiyat hareketlerine odaklanırken, piyasa dinamikleri üzerinde belirleyici etkisi olan yatırımcı psikolojisini ve haber akışını göz ardı etmektedir. Bu çalışmada, S\&P 500 endeksinde yer alan Apple (AAPL), Microsoft (MSFT) ve Nvidia (NVDA) hisse senetlerinin bir sonraki günkü fiyat yönünü (Artış/Azalış) tahmin etmek amacıyla çok modlu (multi-modal) bir makine öğrenmesi hattı geliştirilmiştir. Proje kapsamında, Yahoo Finance üzerinden alınan tarihsel fiyat verileri ile Hugging Face kütüphanesinden temin edilen finansal haber metinleri birleştirilmiştir. Metin verileri, finansal alan için özelleştirilmiş FinBERT modeli kullanılarak duygu analizine tabi tutulmuş ve sayısal özniteliklere dönüştürülmüştür.**

***Elde edilen hibrit veri seti üzerinde Lojistik Regresyon (Baseline), Random Forest, XGBoost ve Uzun Kısa Süreli Bellek (LSTM) modelleri eğitilmiştir. Deneysel sonuçlar, sınırlı veri setlerinde topluluk (ensemble) öğrenme yöntemlerinin, karmaşık derin öğrenme mimarilerine kıyasla daha başarılı olduğunu göstermiştir. NVDA hissesi için Random Forest modeli ile %60.34 doğruluk oranına ulaşılmış, buna karşın LSTM modeli veri yetersizliği ve gürültü nedeniyle %29.31 doğruluk ile düşük performans sergilemiştir. Çalışma, haber kaynaklı duygu verisinin teknik indikatörlerle birleştirilmesinin tahmin başarısına katkısını ortaya koymaktadır.***

***Anahtar Kelimeler: Hisse Senedi Tahmini, FinBERT, Duygu Analizi, Random Forest, LSTM.***

1. # Giris

Ekonomik kararların rasyonelliğini savunan "Etkin Piyasa Hipotezi"ne karşın, Davranışsal Finans teorileri, yatırımcıların duygusal tepkilerinin ve haber akışının piyasa fiyatlarını doğrudan etkilediğini savunur. Özellikle sosyal medya ve dijital haberleşmenin hız kazandığı günümüzde, bir hisse senedi hakkında çıkan olumlu veya olumsuz bir haber, saniyeler içinde fiyatlara yansıyabilmektedir. Bu durum, yalnızca matematiksel indikatörlere (RSI, MACD vb.) dayalı modellerin yetersiz kalmasına neden olmaktadır.

Bu projenin temel amacı, Nicel (Sayısal) borsa verileri ile Nitel (Metinsel) haber verilerini birleştiren hibrit bir model geliştirmektir. Proje kapsamında şu sorulara yanıt aranmıştır: 

1. Finansal haber metinlerinden çıkarılan duygu skorları (sentiment scores), hisse yönü tahmininde anlamlı bir öznitelik midir?  
2. Geleneksel makine öğrenmesi modelleri (Random Forest) ile derin öğrenme modelleri (LSTM) karşılaştırıldığında hangi finansal zaman serilerinde daha başarılıdır?

Raporun ilerleyen bölümlerinde; literatür taraması, kullanılan veri setleri ve ön işleme adımları, geliştirilen modellerin metodolojisi ve elde edilen deneysel sonuçların tartışılması sunulacaktır.

2. # Lıteratur Taraması

Hisse senedi tahmininde literatür, istatistiksel modellerden derin öğrenme modellerine doğru evrilmiştir.

1. ## *Duygu Analizi ve Piyasa Tahmini*

Bollen, Mao ve Zeng (2011), "Twitter mood predicts the stock market" adlı çalışmalarında, Twitter (X) üzerindeki kolektif duygu durumunun Dow Jones Endeksi ile yüksek korelasyon gösterdiğini ve tahmin doğruluğunu %86.7'ye kadar çıkarabildiğini belirtmişlerdir. Bu çalışma, metinsel verinin piyasa tahminindeki gücünü kanıtlayan öncü makalelerden biridir.

2. ## *Derin Öğrenme Yaklaşımları* 

Selvin ve arkadaşları (2017), "Stock Price Prediction Using LSTM, RNN and CNN-Sliding Windows Model" başlıklı çalışmalarında, hisse senedi verilerinin zaman serisi doğasına en uygun mimarinin LSTM (Long Short-Term Memory) olduğunu savunmuşlardır. LSTM ağlarının, fiyat hareketlerindeki uzun vadeli bağımlılıkları yakalama yeteneği vurgulanmıştır.

3. ## *Finansal Özelleşmiş Dil Modelleri* 

Güncel literatürde (Araci, 2019), genel amaçlı dil modelleri (BERT) yerine, finansal metinlerle eğitilmiş FinBERT gibi modellerin finansal duygu analizinde daha yüksek başarı (F1-Score) sağladığı gösterilmiştir. Projemizde bu güncel yaklaşım benimsenerek, haber metinleri FinBERT ile vektörleştirilmiştir.

3. # Veri Seti ve Ön İşleme

Projede kullanılan veri seti iki ana kaynaktan derlenmiş ve 2022-2023 yıllarını kapsayan bir zaman aralığında işlenmiştir.

1. ## *Veri Kaynakları* 

   1) ### *Finansal Veriler (Yahoo Finance):* Finansal Veriler (Yahoo Finance): yfinance kütüphanesi kullanılarak AAPL, MSFT ve NVDA hisselerinin günlük Açılış (Open), Yüksek (High), Düşük (Low), Kapanış (Close) ve Hacim (Volume) verileri çekilmiştir.

      2) ### *Metinsel Veriler (Hugging Face):* Proje başlangıcında planlanan NewsAPI yerine, daha temiz ve etiketlenmiş veri sunduğu için Hugging Face üzerindeki benstaf/FNSPID-filtered-nasdaq-100 veri seti kullanılmıştır. Bu veri seti, ilgili hisseler için filtrelenmiş binlerce finansal haber başlığı içermektedir.

   2. ## *Öznitelik Mühendisliği (Feature Engineering)* 

Ham veriler doğrudan modellere verilemeyeceği için aşağıdaki dönüşümler uygulanmıştır:

1) ### *Teknik İndikatörler:* Fiyat Verileri kullanılarak Python ile şu göstergeler hesaplanmıştır:

* RSI(14): Aşırı alım/satım bölgelerinin tespiti  
* MACD: Trend takibi  
* Bollinger Bantları: Volatilite ölçümü  
* Hareketli Ortalamalar (SMA\_50, SMA\_200): Uzun vadeli trend yönü.

  2) ### *Duygu Analizi (Sentiment Extraction):* Haber metinleri FinBERT modeline verilmiştir. Her haber için “Pozifit”, “Negatif” veya “Nötr” olasıkları çıkarılmış ve bu olasılıklar ağırlıklı bir sentiment skoruna dönüştürülmüştür.

  3. ## *Hedef Değişken (Labeling)*

Problem bir sınıfladırma (classification) problemi olarak kurgulanmıştır. 

* Target \=1 : Eğer (Yarının Kapanışı) \> (Bugünün Kapanışı) ise (Yükseliş)  
* Target \=0 : Aksi durumda (Düşüş).

*Tablo 1: FinBERT Modeli Tarafından Skorlanan Örnek Haber Başlıkları*

| Tarih | Haber Başlığı (Özet) | FinBERT Skoru | Duygu Yönü |
| :---- | :---- | :---- | :---- |
| 12.05.2023 | *NVDA announces record-breaking AI chip sales...* | **0.94** | Pozitif |
| 15.06.2023 | *Regulatory concerns rise over AI safety...* | **\-0.76** | Negatif |
| 20.07.2023 | *Microsoft to hold press conference next week.* | **0.05** | Nötr |

4. # Metodoloji

Veri seti zaman serisi bütünlüğünü korumak adına karıştırılmadan %80 eğitim ve %20 test olarak ayrılmıştır26. Kullanılan modeller:

* **Logistic Regression (Baseline):** Referans noktası olarak kullanılmıştır27.  
* **Random Forest:** Gürültüye dirençli olması ve aşırı öğrenme riskinin düşük olması nedeniyle seçilmiştir ($n\\\_estimators=100$) 28.  
* **XGBoost:** Hata odaklı öğrenen güçlü bir algoritma olduğu için tercih edilmiştir29.  
* **LSTM:** Son 10 günün (window size) fiyat ve duygu verilerini kullanarak zamansal bağımlılıkları yakalamak için tasarlanmıştır30.

5. # Deneysel Sonuçlar

Modeller 12.12.2025 tarihinde test edilmiştir31.

A. Performans Tablosu

Elde edilen doğruluk (Accuracy) ve F1-Score değerleri Tablo I'de sunulmuştur.

**Tablo I: Model Performans Karşılaştırması** 32

| Hisse | Model | Accuracy | F1-Score |
| :---- | :---- | :---- | :---- |
| **NVDA** | Logistic Regression | 0.5172 | 0.5172 |
|  | **Random Forest** | **0.6034** | **0.6933** |
|  | XGBoost | 0.4655 | 0.6076 |
|  | LSTM | 0.2931 | 0.1633 |
| **MSFT** | Logistic Regression | 0.4310 | 0.4407 |
|  | **Random Forest** | **0.5172** | **0.5333** |
|  | LSTM | 0.4310 | 0.4590 |
| **AAPL** | Logistic Regression | 0.5517 | 0.6750 |
|  | **Random Forest** | **0.5862** | **0.6571** |
|  | LSTM | 0.5000 | 0.5246 |

B. Tartışma

En başarılı sonuçları NVDA hissesinde %60.34 doğruluk ile Random Forest vermiştir33. LSTM modeli ise veri yetersizliği (yaklaşık 500 gün) ve gürültüye duyarlılık nedeniyle özellikle NVDA hissesinde %29.31 gibi düşük bir performans sergilemiştir.

6. # Sonuç

Bu çalışma, hisse senedi tahmininde metin madenciliği ve teknik analizin entegrasyonunun önemini göstermiştir. Bulgular, sınırlı veri setlerinde iyi yapılandırılmış Random Forest modellerinin karmaşık LSTM modellerinden daha başarılı olduğunu ortaya koymaktadır. FinBERT kaynaklı duygu skorları, teknik analizin yetersiz kaldığı noktalarda modele katkı sağlamıştır.

##### REFERENCES

\[1\] J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," *Journal of Computational Science*, vol. 2, no. 1, pp. 1-8, 2011\. \[2\] S. Selvin et al., "Stock Price Prediction Using LSTM, RNN and CNN-Sliding Windows Model," in *IEEE International Conference*, 2017\. \[3\] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," *arXiv preprint arXiv:1908.10063*, 2019\. \[4\] Hugging Face Datasets, "FNSPID-filtered-nasdaq-100," 2024\. \[5\] Yahoo Finance API Documentation.

